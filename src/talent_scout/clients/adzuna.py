"""Adzuna jobs API client (httpx). Independent of LangChain and LangGraph.

Endpoint: GET https://api.adzuna.com/v1/api/jobs/{country}/search/{page}
Auth:     ``app_id`` and ``app_key`` query parameters (the only documented method).

SALARY RULE. Adzuna's documentation does not state the currency or period of
``salary_min`` / ``salary_max``, so this client never infers them. By default a
posting's salary is left unavailable (all salary fields None) and the result
reports how many were withheld. A caller who accepts an explicit assumption can
pass ``salary_currency`` and ``salary_period``; that assumption is then reported
in ``AdzunaSearchResult.assumptions`` so it can reach the final brief.
``salary_is_predicted`` is always preserved, and an unknown value is treated as
predicted so an estimate is never shown as an advertised salary.

REQUEST BUDGET. Adzuna's test keys allow very few calls, so every client carries a hard budget of
HTTP requests (at most ``ADZUNA_MAX_REQUESTS_CEILING``, i.e. 8). One slot is taken, under a lock,
immediately before EACH outbound attempt: a retry takes its own slot and a request that fails still
counts. When the budget is gone the next attempt raises ``AdzunaBudgetExceeded`` before any request
is made, so the budget can never be exceeded, even by concurrent callers. A new client (a new run)
starts with a full budget.

CREDENTIAL SAFETY. Credentials must travel in the query string, and httpx logs
request URLs. They are therefore held as ``SecretStr``, added to the request only
at the moment it is sent (so they are not local variables in any traceback frame),
masked in httpx's log while our request is in flight, and never put in an
exception message or chained exception.
"""

import html
import logging
import math
import re
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import httpx
from pydantic import SecretStr, ValidationError

from talent_scout.config import ADZUNA_MAX_REQUESTS_CEILING, ConfigError, Settings
from talent_scout.schemas import JobPosting, SalaryPeriod

logger = logging.getLogger(__name__)

BASE_URL = "https://api.adzuna.com/v1/api/jobs"
SOURCE_NAME = "Adzuna"
DEFAULT_RESULTS_PER_PAGE = 20  # the value used in Adzuna's own examples
RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})

# Optional search filters, in two tiers.
#
# DOCUMENTED: these appear in the examples on https://developer.adzuna.com/docs/search
# (alongside what, where, results_per_page and content-type, which search() always handles).
# UNVERIFIED: Adzuna's full parameter list lives in its JavaScript-rendered interactive
# reference, which could not be read when this client was written. These names are taken
# from that reference as commonly used, but are NOT confirmed against readable documentation.
# They are rejected unless the client is built with allow_unverified_filters=True.
DOCUMENTED_FILTERS = frozenset({"what_exclude", "sort_by", "salary_min", "full_time", "permanent"})
UNVERIFIED_FILTERS = frozenset(
    {
        "what_and", "what_phrase", "what_or", "title_only", "distance", "category",
        "sort_direction", "salary_max", "salary_include_unknown", "part_time",
        "contract", "company", "max_days_old",
    }
)  # fmt: skip


# ------------------------------------------------------------- credential safety

_CREDENTIAL_IN_URL = re.compile(r"(?i)\b(app_id|app_key)=[^&\s\"']+")


def redact(text: str) -> str:
    """Mask app_id / app_key values wherever they appear as URL query parameters."""
    return _CREDENTIAL_IN_URL.sub(r"\1=***", text)


class _RedactingFilter(logging.Filter):
    """Masks credentials in httpx's request log line. Leaves every other record untouched."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:  # malformed record: not ours to fix, and never break logging
            return True
        redacted = redact(message)
        if redacted != message:
            record.msg, record.args = redacted, ()
        return True


_redaction_filter = _RedactingFilter()
_redaction_lock = threading.Lock()
_redaction_users = 0


@contextmanager
def _redacted_httpx_logs() -> Iterator[None]:
    """Install the redaction filter on the 'httpx' logger only while a request is in flight.

    Importing this module changes no logging state. The filter is added when the first
    request starts and removed when the last one finishes, including on errors.
    """
    global _redaction_users
    httpx_logger = logging.getLogger("httpx")
    with _redaction_lock:
        if _redaction_users == 0:
            httpx_logger.addFilter(_redaction_filter)
        _redaction_users += 1
    try:
        yield
    finally:
        with _redaction_lock:
            _redaction_users -= 1
            if _redaction_users == 0:
                httpx_logger.removeFilter(_redaction_filter)


# ------------------------------------------------------------------------ errors


class AdzunaError(Exception):
    """Base class for every error raised by this client."""


class AdzunaHTTPError(AdzunaError):
    """Adzuna answered with an error status."""

    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code


class AdzunaRateLimitError(AdzunaHTTPError):
    """HTTP 429 that persisted after all retries."""

    def __init__(self, message: str, retry_after: float | None = None):
        super().__init__(429, message)
        self.retry_after = retry_after


class AdzunaTransportError(AdzunaError):
    """Timeout or connection failure that persisted after all retries."""


class AdzunaResponseError(AdzunaError):
    """Adzuna answered 2xx but the body was not the expected JSON."""


class AdzunaBudgetExceeded(AdzunaError):
    """The run's request budget is used up. Raised BEFORE any request, so nothing was sent."""


# ------------------------------------------------------------------------ result


@dataclass(frozen=True)
class AdzunaSearchResult:
    """One page of results. ``assumptions`` and ``limitations`` are ready to add to the run notes."""

    postings: list[JobPosting]
    total_count: int | None  # Adzuna's total matches for the query; None if not reported
    page: int
    skipped_results: int = 0  # raw results dropped because they were malformed
    salaries_withheld: int = 0  # postings whose salary was dropped (currency/period unknown)
    salaries_invalid: int = 0  # postings whose salary range was contradictory (min > max)
    assumptions: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)


# ------------------------------------------------------------------------ client


class AdzunaClient:
    def __init__(
        self,
        app_id: str,
        app_key: str | SecretStr,
        *,
        country: str = "gb",
        http_client: httpx.Client | None = None,
        timeout: float = 10.0,
        max_retries: int = 3,
        backoff_base: float = 0.5,
        backoff_max: float = 8.0,
        max_requests: int = ADZUNA_MAX_REQUESTS_CEILING,
        allow_unverified_filters: bool = False,
        salary_currency: str | None = None,
        salary_period: SalaryPeriod | str | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        key = app_key.get_secret_value() if isinstance(app_key, SecretStr) else app_key
        if not (app_id or "").strip() or not (key or "").strip():
            raise ConfigError(
                "Adzuna credentials are required: set ADZUNA_APP_ID and ADZUNA_APP_KEY "
                "(copy .env.example to .env and fill them in)."
            )
        if max_retries < 0:
            raise ValueError("max_retries cannot be negative")
        if isinstance(max_requests, bool) or not 1 <= max_requests <= ADZUNA_MAX_REQUESTS_CEILING:
            raise ValueError(
                f"max_requests must be between 1 and {ADZUNA_MAX_REQUESTS_CEILING}, got {max_requests!r}"
            )
        if (salary_currency is None) != (salary_period is None):
            raise ValueError("salary_currency and salary_period must be given together or not at all")

        self._app_id = SecretStr(app_id.strip())
        self._app_key = SecretStr(key.strip())
        self._country = self._check_country(country)
        self._timeout = timeout
        self._max_retries = max_retries
        self._backoff_base = backoff_base
        self._backoff_max = backoff_max
        self._max_requests = max_requests
        self._requests_used = 0
        self._budget_lock = threading.Lock()
        self._allow_unverified_filters = allow_unverified_filters
        self._sleep = sleep
        self._http = http_client if http_client is not None else httpx.Client()
        self._owns_http = http_client is None

        self._salary_currency: str | None = None
        self._salary_period: SalaryPeriod | None = None
        if salary_currency is not None:
            currency = salary_currency.strip().upper()
            if not re.fullmatch(r"[A-Z]{3}", currency):
                raise ValueError(f"salary_currency must be a 3-letter ISO 4217 code, got {salary_currency!r}")
            self._salary_currency = currency
            self._salary_period = SalaryPeriod(salary_period)

    @classmethod
    def from_settings(cls, settings: Settings, **kwargs: Any) -> "AdzunaClient":
        """Build a client from application settings; raises ConfigError if credentials are missing."""
        settings.require_adzuna()
        kwargs.setdefault("max_requests", settings.adzuna_max_requests)
        return cls(
            settings.adzuna_app_id,  # type: ignore[arg-type]  # non-None after require_adzuna()
            settings.adzuna_app_key,  # type: ignore[arg-type]
            country=settings.adzuna_country,
            **kwargs,
        )

    # ----------------------------------------------------------------- request budget

    @property
    def max_requests(self) -> int:
        return self._max_requests

    @property
    def requests_used(self) -> int:
        """HTTP requests attempted so far by this client, retries and failures included."""
        with self._budget_lock:
            return self._requests_used

    @property
    def requests_remaining(self) -> int:
        with self._budget_lock:
            return self._max_requests - self._requests_used

    def _reserve_request(self) -> None:
        """Take one slot of the budget, or raise. Called immediately before every HTTP attempt.

        Check and increment happen under one lock, so concurrent callers cannot slip past the limit.
        """
        with self._budget_lock:
            if self._requests_used >= self._max_requests:
                raise AdzunaBudgetExceeded(
                    f"Adzuna request budget exhausted: all {self._max_requests} HTTP requests allowed for "
                    "this run are used (retries and failed requests count). No further request will be made."
                )
            self._requests_used += 1

    def __repr__(self) -> str:  # never include credentials
        return f"AdzunaClient(country={self._country!r})"

    def close(self) -> None:
        if self._owns_http:
            self._http.close()

    def __enter__(self) -> "AdzunaClient":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # ------------------------------------------------------------------ public API

    def search(
        self,
        what: str,
        where: str | None = None,
        *,
        page: int = 1,
        results_per_page: int = DEFAULT_RESULTS_PER_PAGE,
        country: str | None = None,
        filters: Mapping[str, str | int | bool | None] | None = None,
    ) -> AdzunaSearchResult:
        """Fetch one page of postings.

        ``filters`` accepts DOCUMENTED_FILTERS (and UNVERIFIED_FILTERS if the client was built
        with ``allow_unverified_filters=True``). ``True`` is sent as ``1``; ``False``/``None``
        are omitted.
        """
        what = (what or "").strip()
        if not what:
            raise ValueError("'what' (the search keyword) cannot be empty")
        if page < 1 or results_per_page < 1:
            raise ValueError("page and results_per_page must be at least 1")
        country_code = self._check_country(country) if country else self._country

        params: dict[str, str] = {
            "results_per_page": str(results_per_page),
            "what": what,
            "content-type": "application/json",
        }
        if where and where.strip():
            params["where"] = where.strip()
        params.update(self._filter_params(filters))

        response = self._request(f"{BASE_URL}/{country_code}/search/{page}", params)
        return self._normalise(self._parse_json(response), page)

    # --------------------------------------------------------------------- HTTP

    def _credentials(self) -> dict[str, str]:
        """Built at the call site so credentials are never held in a local variable."""
        return {"app_id": self._app_id.get_secret_value(), "app_key": self._app_key.get_secret_value()}

    def _request(self, url: str, params: dict[str, str]) -> httpx.Response:
        attempts = self._max_retries + 1
        for attempt in range(attempts):
            retry_after: float | None = None
            self._reserve_request()  # the budget is spent here, immediately before the request
            try:
                with _redacted_httpx_logs():
                    response = self._http.get(
                        url,
                        params={**params, **self._credentials()},
                        headers={"Accept": "application/json"},
                        timeout=self._timeout,
                    )
            except httpx.TimeoutException:
                error: AdzunaError = AdzunaTransportError(
                    f"Adzuna request timed out (attempt {attempt + 1} of {attempts})"
                )
            except httpx.TransportError as exc:
                # Use only the exception type: its text can contain the request URL.
                error = AdzunaTransportError(
                    f"Could not reach Adzuna: {type(exc).__name__} (attempt {attempt + 1} of {attempts})"
                )
            else:
                if 200 <= response.status_code < 300:
                    return response
                retry_after = self._retry_after(response)
                error = self._http_error(response, retry_after, attempt + 1, attempts)
                if response.status_code not in RETRYABLE_STATUS:
                    raise error

            if attempt == attempts - 1:
                raise error  # raised outside any except block, so no chained httpx exception
            delay = self._delay(attempt, retry_after)
            logger.warning("Adzuna request failed (%s); retrying in %.1fs", type(error).__name__, delay)
            self._sleep(delay)
        raise AssertionError("unreachable")  # pragma: no cover

    def _delay(self, attempt: int, retry_after: float | None) -> float:
        wanted = retry_after if retry_after is not None else self._backoff_base * (2**attempt)
        return min(self._backoff_max, max(0.0, wanted))

    @staticmethod
    def _retry_after(response: httpx.Response) -> float | None:
        try:
            return float(response.headers["Retry-After"])  # seconds form only
        except (KeyError, ValueError):
            return None

    def _http_error(
        self, response: httpx.Response, retry_after: float | None, attempt: int, attempts: int
    ) -> AdzunaHTTPError:
        status = response.status_code
        suffix = f" (attempt {attempt} of {attempts})"
        if status == 429:
            return AdzunaRateLimitError(f"Adzuna rate limit exceeded (HTTP 429){suffix}", retry_after)
        detail = f": {self._safe_snippet(response)}" if response.text.strip() else ""
        hint = " Check ADZUNA_APP_ID and ADZUNA_APP_KEY." if status in (401, 403) else ""
        return AdzunaHTTPError(status, f"Adzuna returned HTTP {status}{detail}.{hint}{suffix}")

    def _safe_snippet(self, response: httpx.Response, limit: int = 200) -> str:
        text = " ".join(response.text.split())[:limit]
        for secret in (self._app_key, self._app_id):
            text = text.replace(secret.get_secret_value(), "***")
        return redact(text)

    @staticmethod
    def _parse_json(response: httpx.Response) -> dict[str, Any]:
        try:
            payload = response.json()
            valid_json = True
        except ValueError:
            payload, valid_json = None, False
        if not valid_json:
            # Raised outside the except block on purpose: the JSONDecodeError holds the raw
            # response body, so it must not be attached as __context__.
            raise AdzunaResponseError("Adzuna returned a response that is not valid JSON")
        if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
            raise AdzunaResponseError(
                "Unexpected Adzuna response: expected a JSON object with a 'results' list"
            )
        return payload

    # ------------------------------------------------------------ request helpers

    @staticmethod
    def _check_country(country: str) -> str:
        code = (country or "").strip().lower()
        if not re.fullmatch(r"[a-z]{2}", code):
            raise ValueError(f"country must be a two-letter code such as 'gb' or 'us', got {country!r}")
        return code

    def _filter_params(self, filters: Mapping[str, str | int | bool | None] | None) -> dict[str, str]:
        params: dict[str, str] = {}
        for name, value in (filters or {}).items():
            if name in UNVERIFIED_FILTERS and not self._allow_unverified_filters:
                raise ValueError(
                    f"Filter {name!r} is not verified against Adzuna's readable documentation. "
                    "Build the client with allow_unverified_filters=True to use it."
                )
            if name not in DOCUMENTED_FILTERS and name not in UNVERIFIED_FILTERS:
                raise ValueError(
                    f"Unsupported Adzuna filter {name!r}. Documented filters: "
                    f"{', '.join(sorted(DOCUMENTED_FILTERS))}. Unverified (opt-in): "
                    f"{', '.join(sorted(UNVERIFIED_FILTERS))}."
                )
            if value is None or value is False:
                continue
            params[name] = "1" if value is True else str(value)
        return params

    # ------------------------------------------------------------- normalisation

    def _normalise(self, payload: dict[str, Any], page: int) -> AdzunaSearchResult:
        raw_results: list[Any] = payload["results"]
        postings: list[JobPosting] = []
        skipped = withheld = invalid = 0
        for raw in raw_results:
            built = self._to_posting(raw)
            if built is None:
                skipped += 1
                continue
            posting, salary_withheld, salary_invalid = built
            postings.append(posting)
            withheld += salary_withheld
            invalid += salary_invalid

        total = _to_count(payload.get("count"))
        assumptions: list[str] = []
        limitations: list[str] = []
        if total is None:
            limitations.append(
                "Adzuna did not report a total match count, so market volume reflects only the fetched postings."
            )
        if skipped:
            limitations.append(
                f"{skipped} of {len(raw_results)} Adzuna results were skipped because "
                "id, title or redirect_url was missing or invalid."
            )
        if withheld:
            limitations.append(
                f"{withheld} posting(s) carried salary figures that were not used: Adzuna's documentation "
                "does not state the salary currency or period, and none was supplied."
            )
        if invalid:
            limitations.append(
                f"{invalid} posting(s) had contradictory salary figures (minimum above maximum) that were ignored."
            )
        if self._salary_currency and any(p.has_salary for p in postings):
            assumptions.append(
                f"Adzuna salary figures are assumed to be {self._salary_currency} per "
                f"{self._salary_period.value}; Adzuna's documentation does not state this."  # type: ignore[union-attr]
            )
        return AdzunaSearchResult(
            postings=postings,
            total_count=total,
            page=page,
            skipped_results=skipped,
            salaries_withheld=withheld,
            salaries_invalid=invalid,
            assumptions=assumptions,
            limitations=limitations,
        )

    def _to_posting(self, raw: Any) -> tuple[JobPosting, bool, bool] | None:
        """Return (posting, salary_withheld, salary_invalid), or None if the result is unusable."""
        if not isinstance(raw, dict):
            logger.warning("Skipping Adzuna result that is not an object")
            return None

        job_id = raw.get("id")
        title = _clean_text(raw.get("title"))
        url = raw.get("redirect_url")
        id_ok = isinstance(job_id, (str, int)) and not isinstance(job_id, bool) and str(job_id).strip()
        if not (id_ok and title and isinstance(url, str) and url.strip()):
            logger.warning("Skipping malformed Adzuna result (id=%.60r)", job_id)  # %r: API data is untrusted
            return None

        salary: dict[str, Any] = {}
        withheld = invalid = False
        low, high = _positive_number(raw.get("salary_min")), _positive_number(raw.get("salary_max"))
        if low is not None and high is not None and low > high:
            logger.warning("Ignoring contradictory salary range on Adzuna result %.60r", job_id)
            low = high = None
            invalid = True
        if low is not None or high is not None:
            if self._salary_currency is None or self._salary_period is None:
                withheld = True
            else:
                flag = _to_flag(raw.get("salary_is_predicted"))
                salary = {
                    "salary_min": low,
                    "salary_max": high,
                    "salary_currency": self._salary_currency,
                    "salary_period": self._salary_period,
                    "salary_is_predicted": True if flag is None else flag,  # unknown -> not advertised
                }

        try:
            posting = JobPosting(
                job_id=str(job_id).strip(),
                title=title,
                employer=_clean_text(_nested(raw, "company", "display_name")),
                location=_clean_text(_nested(raw, "location", "display_name")),
                description=_clean_text(raw.get("description")) or "",
                posted_at=_parse_datetime(raw.get("created")),
                source_url=url.strip(),
                source_name=SOURCE_NAME,
                **salary,
            )
        except ValidationError:
            logger.warning("Skipping Adzuna result that failed validation (id=%.60r)", job_id)
            return None
        return posting, withheld, invalid


# ------------------------------------------------------------ value-level helpers

_TAG = re.compile(r"<[^>]+>")


def _clean_text(value: Any) -> str | None:
    """Strip HTML tags (Adzuna wraps matched keywords in <strong>) and tidy whitespace."""
    if not isinstance(value, str):
        return None
    text = " ".join(html.unescape(_TAG.sub("", value)).split())
    return text or None


def _nested(raw: dict[str, Any], key: str, subkey: str) -> Any:
    inner = raw.get(key)
    return inner.get(subkey) if isinstance(inner, dict) else None


def _positive_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def _to_flag(value: Any) -> bool | None:
    """Parse salary_is_predicted (documented example shows 0; real values may be 0/1 or strings)."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str) and value.strip().lower() in {"0", "1", "true", "false"}:
        return value.strip().lower() in {"1", "true"}
    return None


def _to_count(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        count = int(value)
    except (TypeError, ValueError):
        return None
    return count if count >= 0 else None


def _parse_datetime(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value.strip())
    except ValueError:
        return None
