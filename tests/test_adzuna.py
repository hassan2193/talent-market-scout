"""Adzuna client tests. All HTTP is mocked with respx; nothing touches the network."""

import logging
import traceback

import httpx
import pytest

from talent_scout.clients.adzuna import (
    DOCUMENTED_FILTERS,
    UNVERIFIED_FILTERS,
    AdzunaClient,
    AdzunaError,
    AdzunaHTTPError,
    AdzunaRateLimitError,
    AdzunaResponseError,
    AdzunaTransportError,
)
from talent_scout.config import ConfigError, Settings
from talent_scout.schemas import JobPosting, SalaryPeriod

APP_ID = "test-app-id-123"
APP_KEY = "test-app-key-SECRET-456"
SEARCH_URL = "https://api.adzuna.com/v1/api/jobs/gb/search/1"


def raw_job(**overrides):
    job = {
        "id": "129698749",
        "title": "Senior Data Engineer",
        "description": "Build pipelines with Python and SQL.",
        "created": "2026-12-01T09:30:00Z",
        "redirect_url": "https://www.adzuna.co.uk/jobs/land/ad/129698749",
        "company": {"display_name": "Acme Ltd"},
        "location": {"display_name": "London, UK", "area": ["UK", "London"]},
        "salary_min": 60000,
        "salary_max": 75000,
        "salary_is_predicted": 0,
    }
    job.update(overrides)
    return job


def body(*jobs, count=1):
    payload = {"results": list(jobs)}
    if count is not None:
        payload["count"] = count
    return payload


@pytest.fixture
def sleeps():
    return []


@pytest.fixture
def client(sleeps):
    with AdzunaClient(APP_ID, APP_KEY, sleep=sleeps.append) as c:
        yield c


@pytest.fixture
def route(respx_mock):
    return respx_mock.get(SEARCH_URL)


def assert_no_credentials(*texts):
    for text in texts:
        assert APP_ID not in text and APP_KEY not in text, text


# -------------------------------------------------------------------- success


def test_successful_search_returns_normalised_postings_and_total(client, route):
    route.respond(200, json=body(raw_job(), count=312))
    result = client.search("data engineer", "London", results_per_page=20)

    assert result.total_count == 312
    assert result.page == 1
    [p] = result.postings
    assert isinstance(p, JobPosting)
    assert p.job_id == "129698749"
    assert p.title == "Senior Data Engineer"
    assert p.employer == "Acme Ltd"
    assert p.location == "London, UK"
    assert p.description == "Build pipelines with Python and SQL."
    assert p.posted_at.year == 2026 and p.posted_at.month == 12
    assert str(p.source_url) == "https://www.adzuna.co.uk/jobs/land/ad/129698749"
    assert p.source_name == "Adzuna"


def test_request_shape(client, route):
    route.respond(200, json=body())
    client.search("data engineer", "London", page=1, results_per_page=15)

    request = route.calls.last.request
    params = request.url.params
    assert params["what"] == "data engineer"
    assert params["where"] == "London"
    assert params["results_per_page"] == "15"
    assert params["app_id"] == APP_ID and params["app_key"] == APP_KEY
    assert request.headers["accept"] == "application/json"


def test_page_and_country_are_in_the_path(client, respx_mock):
    r = respx_mock.get("https://api.adzuna.com/v1/api/jobs/us/search/3").respond(200, json=body())
    client.search("nurse", page=3, country="US")
    assert r.called
    assert "where" not in r.calls.last.request.url.params


def test_multiple_postings(client, route):
    route.respond(200, json=body(raw_job(id="1"), raw_job(id="2", title="Data Engineer"), raw_job(id=3), count=3))
    result = client.search("data engineer")
    assert [p.job_id for p in result.postings] == ["1", "2", "3"]


def test_documented_filters_are_sent_and_booleans_become_1(client, route):
    route.respond(200, json=body())
    client.search(
        "dev",
        filters={"full_time": True, "permanent": False, "salary_min": 50000, "what_exclude": "java", "sort_by": "salary"},
    )
    params = route.calls.last.request.url.params
    assert params["full_time"] == "1"
    assert params["salary_min"] == "50000"
    assert params["what_exclude"] == "java"
    assert params["sort_by"] == "salary"
    assert "permanent" not in params


def test_documented_and_unverified_filters_are_disjoint_and_never_include_credentials():
    assert DOCUMENTED_FILTERS.isdisjoint(UNVERIFIED_FILTERS)
    assert not ({"app_id", "app_key"} & (DOCUMENTED_FILTERS | UNVERIFIED_FILTERS))


@pytest.mark.parametrize("name", sorted(UNVERIFIED_FILTERS))
def test_unverified_filters_are_rejected_by_default(client, route, name):
    with pytest.raises(ValueError, match="not verified"):
        client.search("x", filters={name: "1"})
    assert route.call_count == 0


def test_unverified_filters_work_only_with_explicit_opt_in(sleeps, route):
    route.respond(200, json=body())
    with AdzunaClient(APP_ID, APP_KEY, allow_unverified_filters=True, sleep=sleeps.append) as c:
        c.search("x", filters={"max_days_old": 30, "category": "it-jobs"})
    params = route.calls.last.request.url.params
    assert params["max_days_old"] == "30" and params["category"] == "it-jobs"


# ------------------------------------------------------------- missing fields


def test_missing_optional_fields(client, route):
    route.respond(200, json=body({"id": "9", "title": "Analyst", "redirect_url": "https://example.com/9"}))
    [p] = client.search("analyst").postings
    assert p.employer is None and p.location is None
    assert p.description == "" and p.posted_at is None
    assert not p.has_salary


def test_null_and_wrong_typed_optionals_are_tolerated(client, route):
    job = raw_job(company=None, location="London", description=None, created="not-a-date")
    route.respond(200, json=body(job))
    [p] = client.search("x").postings
    assert p.employer is None and p.location is None and p.posted_at is None


def test_html_highlighting_is_stripped(client, route):
    route.respond(200, json=body(raw_job(title="Senior <strong>Data</strong> Engineer", description="Uses <strong>Python</strong> &amp; SQL")))
    [p] = client.search("data").postings
    assert p.title == "Senior Data Engineer"
    assert p.description == "Uses Python & SQL"


def test_malformed_results_are_skipped_and_counted(client, route):
    route.respond(
        200,
        json=body(
            raw_job(id="ok"),
            raw_job(id=None),
            raw_job(id="no-title", title=""),
            raw_job(id="no-url", redirect_url=None),
            raw_job(id="bad-url", redirect_url="not a url"),
            "not an object",
            count=6,
        ),
    )
    result = client.search("x")
    assert [p.job_id for p in result.postings] == ["ok"]
    assert result.skipped_results == 5
    assert any("5 of 6" in lim for lim in result.limitations)


def test_missing_total_count_is_none_with_a_limitation(client, route):
    route.respond(200, json=body(raw_job(), count=None))
    result = client.search("x")
    assert result.total_count is None
    assert any("total match count" in lim for lim in result.limitations)


def test_total_count_given_as_string_is_parsed(client, route):
    route.respond(200, json={"count": "123", "results": []})
    assert client.search("x").total_count == 123


# --------------------------------------------------------------------- salary


def test_missing_salary_stays_missing(client, route):
    route.respond(200, json=body(raw_job(salary_min=None, salary_max=None, salary_is_predicted=None)))
    result = client.search("x")
    [p] = result.postings
    assert not p.has_salary
    assert p.salary_currency is None and p.salary_period is None
    assert result.salaries_withheld == 0
    assert not any("salary" in lim for lim in result.limitations)


def test_salary_is_withheld_by_default_because_currency_and_period_are_undocumented(client, route):
    route.respond(200, json=body(raw_job(), raw_job(id="2", salary_min=None, salary_max=None), count=2))
    result = client.search("x")
    assert all(not p.has_salary for p in result.postings)
    assert all(p.salary_currency is None and p.salary_period is None for p in result.postings)
    assert result.salaries_withheld == 1
    assert any("currency or period" in lim for lim in result.limitations)
    assert result.assumptions == []


def test_salary_with_explicit_assumption_is_labelled_and_reported(sleeps, route):
    route.respond(200, json=body(raw_job()))
    with AdzunaClient(APP_ID, APP_KEY, salary_currency="gbp", salary_period="year", sleep=sleeps.append) as c:
        result = c.search("x")
    [p] = result.postings
    assert (p.salary_min, p.salary_max) == (60000, 75000)
    assert p.salary_currency == "GBP" and p.salary_period is SalaryPeriod.YEAR
    assert p.salary_is_predicted is False
    assert result.salaries_withheld == 0
    assert any("assumed" in a and "GBP per year" in a for a in result.assumptions)


@pytest.mark.parametrize("flag", [1, "1", True, "true"])
def test_predicted_salary_is_flagged(sleeps, route, flag):
    route.respond(200, json=body(raw_job(salary_is_predicted=flag)))
    with AdzunaClient(APP_ID, APP_KEY, salary_currency="GBP", salary_period="year", sleep=sleeps.append) as c:
        [p] = c.search("x").postings
    assert p.salary_is_predicted is True


@pytest.mark.parametrize("flag", [0, "0", False])
def test_advertised_salary_is_not_flagged(sleeps, route, flag):
    route.respond(200, json=body(raw_job(salary_is_predicted=flag)))
    with AdzunaClient(APP_ID, APP_KEY, salary_currency="GBP", salary_period="year", sleep=sleeps.append) as c:
        [p] = c.search("x").postings
    assert p.salary_is_predicted is False


@pytest.mark.parametrize("flag", [None, "maybe", 2])
def test_unknown_prediction_flag_is_treated_as_predicted(sleeps, route, flag):
    job = raw_job()
    job["salary_is_predicted"] = flag
    route.respond(200, json=body(job))
    with AdzunaClient(APP_ID, APP_KEY, salary_currency="GBP", salary_period="year", sleep=sleeps.append) as c:
        [p] = c.search("x").postings
    assert p.salary_is_predicted is True


@pytest.mark.parametrize(
    "low, high",
    [(0, 0), (-5, None), ("abc", None), (80000, 50000), ("NaN", None), (None, "inf")],
)
def test_unusable_salary_values_never_become_salary(sleeps, route, low, high):
    route.respond(200, json=body(raw_job(salary_min=low, salary_max=high)))
    with AdzunaClient(APP_ID, APP_KEY, salary_currency="GBP", salary_period="year", sleep=sleeps.append) as c:
        [p] = c.search("x").postings
    assert not p.has_salary


def test_contradictory_salary_range_is_reported_not_silently_dropped(sleeps, route):
    route.respond(200, json=body(raw_job(salary_min=80000, salary_max=50000)))
    with AdzunaClient(APP_ID, APP_KEY, salary_currency="GBP", salary_period="year", sleep=sleeps.append) as c:
        result = c.search("x")
    assert not result.postings[0].has_salary
    assert result.salaries_invalid == 1
    assert any("contradictory" in lim for lim in result.limitations)


def test_default_client_never_labels_a_salary_with_currency_or_period(client, route):
    """The salary rule: with no explicit assumption, no posting ever carries a currency or period."""
    route.respond(200, json=body(*[raw_job(id=str(i), salary_is_predicted=i % 2) for i in range(6)], count=6))
    for p in client.search("x").postings:
        assert (p.salary_min, p.salary_max, p.salary_currency, p.salary_period) == (None, None, None, None)
        assert p.salary_is_predicted is False  # meaningless without a salary, never set


def test_salary_currency_and_period_must_be_given_together():
    with pytest.raises(ValueError):
        AdzunaClient(APP_ID, APP_KEY, salary_currency="GBP")
    with pytest.raises(ValueError):
        AdzunaClient(APP_ID, APP_KEY, salary_currency="pounds", salary_period="year")


# ------------------------------------------------------------ bad responses


def test_invalid_json_raises_without_retrying(client, route):
    route.respond(200, text="<html>not json</html>")
    with pytest.raises(AdzunaResponseError, match="not valid JSON"):
        client.search("x")
    assert route.call_count == 1


@pytest.mark.parametrize("payload", [[], "text", {"exception": "oops"}, {"results": "nope"}])
def test_unexpected_json_structure_raises(client, route, payload):
    route.respond(200, json=payload)
    with pytest.raises(AdzunaResponseError, match="results"):
        client.search("x")


def test_json_null_and_empty_body_raise(client, route):
    route.respond(200, content=b"null")
    with pytest.raises(AdzunaResponseError, match="results"):
        client.search("x")
    route.respond(200, content=b"")
    with pytest.raises(AdzunaResponseError, match="not valid JSON"):
        client.search("x")


def test_empty_results_is_a_valid_response(client, route):
    route.respond(200, json={"count": 0, "results": []})
    result = client.search("x")
    assert result.postings == [] and result.total_count == 0


# --------------------------------------------------------------- HTTP errors


def test_429_is_retried_with_backoff_then_raises(client, route, sleeps):
    route.respond(429, text="Too many requests")
    with pytest.raises(AdzunaRateLimitError) as exc:
        client.search("x")
    assert route.call_count == 4  # first try + 3 retries
    assert sleeps == [0.5, 1.0, 2.0]
    assert exc.value.status_code == 429
    assert isinstance(exc.value, AdzunaHTTPError) and isinstance(exc.value, AdzunaError)


def test_429_honours_retry_after_but_stays_bounded(sleeps, route):
    route.respond(429, headers={"Retry-After": "3"})
    with AdzunaClient(APP_ID, APP_KEY, max_retries=2, backoff_max=5.0, sleep=sleeps.append) as c:
        with pytest.raises(AdzunaRateLimitError) as exc:
            c.search("x")
    assert sleeps == [3.0, 3.0]
    assert exc.value.retry_after == 3.0

    sleeps.clear()
    route.respond(429, headers={"Retry-After": "9999"})
    with AdzunaClient(APP_ID, APP_KEY, max_retries=1, backoff_max=5.0, sleep=sleeps.append) as c:
        with pytest.raises(AdzunaRateLimitError):
            c.search("x")
    assert sleeps == [5.0]


def test_429_then_success_recovers(client, route, sleeps):
    route.side_effect = [httpx.Response(429), httpx.Response(200, json=body(raw_job()))]
    assert len(client.search("x").postings) == 1
    assert route.call_count == 2 and len(sleeps) == 1


def test_500_is_retried_then_raises(client, route, sleeps):
    route.respond(500, text="Internal Server Error")
    with pytest.raises(AdzunaHTTPError) as exc:
        client.search("x")
    assert not isinstance(exc.value, AdzunaRateLimitError)
    assert exc.value.status_code == 500
    assert "HTTP 500" in str(exc.value)
    assert route.call_count == 4 and len(sleeps) == 3


def test_500_then_success_recovers(client, route):
    route.side_effect = [httpx.Response(503), httpx.Response(200, json=body(raw_job()))]
    assert len(client.search("x").postings) == 1


@pytest.mark.parametrize("status", [400, 401, 403, 404])
def test_client_errors_are_not_retried(client, route, sleeps, status):
    route.respond(status, json={"exception": "nope"})
    with pytest.raises(AdzunaHTTPError) as exc:
        client.search("x")
    assert exc.value.status_code == status
    assert route.call_count == 1 and sleeps == []


def test_auth_failure_hints_at_env_vars_without_values(client, route):
    route.respond(401, text="AUTH_FAIL")
    with pytest.raises(AdzunaHTTPError, match="ADZUNA_APP_KEY") as exc:
        client.search("x")
    assert_no_credentials(str(exc.value))


def test_retries_can_be_disabled(sleeps, route):
    route.respond(500)
    with AdzunaClient(APP_ID, APP_KEY, max_retries=0, sleep=sleeps.append) as c:
        with pytest.raises(AdzunaHTTPError):
            c.search("x")
    assert route.call_count == 1 and sleeps == []


# ------------------------------------------------------------ transport errors


def test_timeout_is_retried_then_raises(client, route, sleeps):
    route.side_effect = httpx.ReadTimeout("timed out")
    with pytest.raises(AdzunaTransportError, match="timed out"):
        client.search("x")
    assert route.call_count == 4 and len(sleeps) == 3


def test_connection_error_is_retried_then_raises(client, route):
    route.side_effect = httpx.ConnectError("boom")
    with pytest.raises(AdzunaTransportError, match="ConnectError"):
        client.search("x")
    assert route.call_count == 4


def test_timeout_then_success_recovers(client, route):
    route.side_effect = [httpx.ConnectTimeout("t"), httpx.Response(200, json=body(raw_job()))]
    assert len(client.search("x").postings) == 1


# -------------------------------------------------------------- credentials


def test_missing_credentials_from_settings_raises_a_clear_error():
    with pytest.raises(ConfigError, match="ADZUNA_APP_ID.*ADZUNA_APP_KEY"):
        AdzunaClient.from_settings(Settings.from_env({}))


def test_placeholder_credentials_from_settings_are_rejected():
    settings = Settings.from_env({"ADZUNA_APP_ID": "your-adzuna-app-id-here", "ADZUNA_APP_KEY": "your-adzuna-app-key-here"})
    with pytest.raises(ConfigError):
        AdzunaClient.from_settings(settings)


@pytest.mark.parametrize("app_id, app_key", [("", APP_KEY), (APP_ID, ""), ("  ", "  ")])
def test_blank_credentials_passed_directly_are_rejected(app_id, app_key):
    with pytest.raises(ConfigError, match="ADZUNA_APP_ID"):
        AdzunaClient(app_id, app_key)


def test_from_settings_uses_configured_credentials_and_country(respx_mock):
    settings = Settings.from_env({"ADZUNA_APP_ID": APP_ID, "ADZUNA_APP_KEY": APP_KEY, "ADZUNA_COUNTRY": "us"})
    r = respx_mock.get("https://api.adzuna.com/v1/api/jobs/us/search/1").respond(200, json=body())
    with AdzunaClient.from_settings(settings) as c:
        c.search("x")
    assert r.calls.last.request.url.params["app_id"] == APP_ID


def test_credentials_never_appear_in_any_error_message(client, route, respx_mock):
    hostile_body = f"bad request for app_id={APP_ID}&app_key={APP_KEY} (key {APP_KEY})"
    scenarios = [
        httpx.Response(401, text=hostile_body),
        httpx.Response(429, text=hostile_body),
        httpx.Response(500, text=hostile_body),
        httpx.Response(200, text=hostile_body),  # invalid JSON
        httpx.ConnectError(f"cannot connect to {SEARCH_URL}?app_id={APP_ID}&app_key={APP_KEY}"),
        httpx.ReadTimeout(f"timeout on {SEARCH_URL}?app_id={APP_ID}&app_key={APP_KEY}"),
    ]
    for scenario in scenarios:
        route.side_effect = scenario
        with pytest.raises(AdzunaError) as exc:
            client.search("x")
        rendered = "".join(traceback.format_exception(exc.value))
        # Tools such as pytest --showlocals print every local variable. Check the client's own
        # frames only: the test frame holds the hostile payloads on purpose.
        tb = traceback.TracebackException.from_exception(exc.value, capture_locals=True)
        client_locals = [
            value
            for frame in tb.stack
            if frame.filename.replace("\\", "/").endswith("clients/adzuna.py")
            for value in (frame.locals or {}).values()
        ]
        assert client_locals, "expected to inspect the client's frames"
        assert_no_credentials(str(exc.value), repr(exc.value), rendered, *client_locals)
        assert exc.value.__cause__ is None and exc.value.__context__ is None


def test_client_repr_and_attributes_hide_credentials(client):
    assert_no_credentials(repr(client), str(client), repr(vars(client)))


def test_httpx_request_logs_are_redacted(client, route, caplog):
    route.respond(200, json=body())
    with caplog.at_level(logging.DEBUG):
        client.search("x")
    request_logs = [r for r in caplog.records if r.name == "httpx"]
    assert request_logs, "expected httpx to log the request"
    assert "app_id=***" in caplog.text  # the URL is still logged, just masked
    assert_no_credentials(caplog.text)


def test_redaction_filter_is_scoped_to_our_requests(client, route):
    httpx_logger = logging.getLogger("httpx")
    assert httpx_logger.filters == []  # importing the client module installs nothing

    route.respond(200, json=body())
    client.search("x")
    assert httpx_logger.filters == []  # removed after a successful request

    route.side_effect = httpx.ConnectError("boom")
    with pytest.raises(AdzunaTransportError):
        client.search("x")
    assert httpx_logger.filters == []  # and after a failed one


def test_redaction_leaves_unrelated_httpx_log_lines_alone(client, route, caplog):
    route.respond(200, json=body())
    with caplog.at_level(logging.INFO, logger="httpx"):
        client.search("x")
        logging.getLogger("httpx").info("other request /search?page=1&q=python")
    assert "other request /search?page=1&q=python" in caplog.text


# ------------------------------------------------------------ argument checks


@pytest.mark.parametrize(
    "kwargs",
    [{"what": ""}, {"what": "  "}, {"what": "x", "page": 0}, {"what": "x", "results_per_page": 0}, {"what": "x", "country": "gbr"}],
)
def test_invalid_arguments_raise_before_any_request(client, route, kwargs):
    with pytest.raises(ValueError):
        client.search(**kwargs)
    assert route.call_count == 0


def test_unsupported_filters_are_rejected_including_credential_overrides(client, route):
    for bad in ({"colour": "red"}, {"app_key": "evil"}, {"app_id": "evil"}):
        with pytest.raises(ValueError, match="Unsupported Adzuna filter"):
            client.search("x", filters=bad)
    assert route.call_count == 0


def test_injected_http_client_is_used_and_not_closed(route):
    http = httpx.Client()
    route.respond(200, json=body(raw_job()))
    with AdzunaClient(APP_ID, APP_KEY, http_client=http) as c:
        c.search("x")
    assert not http.is_closed
    http.close()
