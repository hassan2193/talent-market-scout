"""fetch_jobs node: Claude chooses the searches by emitting tool calls; we validate, run and merge them.

The flow of one fetch attempt:

  1. The model is bound to the Adzuna ``@tool`` (``bind_tools``) and shown the search plan.
  2. It answers with an ``AIMessage`` whose ``tool_calls`` say which searches to run. This node
     NEVER calls AdzunaClient itself and never lets the model write postings: postings can only
     come from executing a tool call.
  3. Every call is checked BEFORE it runs: known tool name, arguments valid for the tool's schema,
     location and country exactly as planned, page and page size within the plan, a query built
     from one of the plan's title variants, and not a repeat. Rejected calls become ``errors``.
  4. Accepted calls run through the registered tool. Results are re-parsed into ``JobPosting``,
     then de-duplicated, checked for relevance and for the recency window. Every discard is
     counted and reported; nothing is dropped silently.
  5. The node returns a partial state update, including one ``search_log`` entry per call.
"""

import re
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import urlsplit

from langchain_core.tools import BaseTool
from pydantic import ValidationError

from talent_scout.clients.adzuna import redact
from talent_scout.llm import ToolCallingLLM
from talent_scout.nodes.intake import new_items
from talent_scout.prompts import fetch_messages
from talent_scout.schemas import JobPosting
from talent_scout.state import DEFAULT_MAX_FETCH_RETRIES, ScoutState, SearchPlan

MAX_TOOL_CALLS_PER_ATTEMPT = 6

_TOKEN = re.compile(r"[a-z0-9+#]+")


# ---------------------------------------------------------------- decisions the router uses


def enough_postings(state: ScoutState) -> bool:
    """True once the unique relevant postings reach the plan's minimum."""
    plan = state.get("search_plan")
    return plan is not None and len(state.get("postings", [])) >= plan["min_postings"]


def retries_remaining(state: ScoutState) -> bool:
    """True while another fetch is allowed.

    The first fetch is attempt 1 (``fetch_attempts == 1`` afterwards). With the default of 2
    retries, attempts 2 and 3 are allowed, so there are never more than 3 fetches in total.
    Never true once the run's Adzuna request budget is spent: there is nothing left to search with.
    """
    if state.get("search_plan") is None or state.get("search_budget_exhausted"):
        return False
    return state.get("fetch_attempts", 0) <= state.get("max_fetch_retries", DEFAULT_MAX_FETCH_RETRIES)


# --------------------------------------------------------------------------- small helpers


def _tokens(text: str) -> set[str]:
    """Lower-case word tokens with naive plural folding, so 'Analysts' matches 'Analyst'."""
    return {t[:-1] if len(t) > 3 and t.endswith("s") else t for t in _TOKEN.findall(text.lower())}


def _norm(text: str | None) -> str:
    return " ".join(_TOKEN.findall((text or "").lower()))


def matches_a_variant(text: str, variants: list[str]) -> bool:
    """True if all the words of some title variant appear in ``text`` (in any order)."""
    words = _tokens(text)
    return any((needed := _tokens(v)) and needed <= words for v in variants)


def canonical_url(url: str) -> str:
    """Host and path only. Adzuna's tracking query strings differ between searches for one job."""
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.netloc.lower()}{parts.path.rstrip('/')}"


def posting_keys(posting: JobPosting) -> set[str]:
    """Identities of a posting: its source id first, its canonical URL as the fallback."""
    return {
        f"id:{posting.source_name.lower()}:{posting.job_id}",
        f"url:{canonical_url(str(posting.source_url))}",
    }


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _query_key(what: Any, where: Any, country: Any, page: Any) -> tuple[str, str, str, Any]:
    return (_norm(str(what)), _norm(None if where is None else str(where)), str(country or "").lower(), page)


def _summarise(exc: ValidationError) -> str:
    """Field names and reasons only, never the rejected values."""
    parts = [
        f"{'.'.join(str(p) for p in err['loc']) or 'arguments'}: {err['msg']}" for err in exc.errors()
    ]
    return "; ".join(parts)[:300]


def validate_tool_call(
    call: Any, tools: dict[str, BaseTool], plan: SearchPlan
) -> tuple[dict[str, Any] | None, str | None]:
    """Check one model-requested call before anything runs.

    Returns ``(arguments, None)`` when it may run (with ``where`` and ``country`` filled in from
    the plan if omitted), or ``(None, reason)`` when it must not.
    """
    if not isinstance(call, dict):
        return None, "the tool call was not an object"
    name = call.get("name")
    if name not in tools:
        return None, f"unknown tool {name!r} (available: {', '.join(tools)})"
    raw_args = call.get("args")
    if not isinstance(raw_args, dict):
        return None, f"arguments for {name!r} were not a JSON object"
    schema = tools[name].args_schema
    try:
        args = schema.model_validate(raw_args).model_dump()  # type: ignore[union-attr]
    except ValidationError as exc:
        return None, f"invalid arguments for {name!r}: {_summarise(exc)}"

    plan_where = plan.get("where")
    if args["where"] is None:
        args["where"] = plan_where
    elif _norm(args["where"]) != _norm(plan_where):
        return None, (
            f"location {args['where']!r} differs from the plan's {plan_where!r}; "
            "the searched location cannot change"
        )
    if args["country"] is None:
        args["country"] = plan["country"]
    elif args["country"].lower() != plan["country"].lower():
        return None, f"country {args['country']!r} differs from the plan's {plan['country']!r}"
    args["country"] = args["country"].lower()

    if args["page"] > plan["max_pages"]:
        return None, f"page {args['page']} is beyond the plan's limit of {plan['max_pages']}"
    if args["results_per_page"] > plan["results_per_page"]:
        return None, (
            f"results_per_page {args['results_per_page']} exceeds the plan's {plan['results_per_page']}"
        )
    if not matches_a_variant(args["what"], plan["title_variants"]):
        return None, f"query {args['what']!r} does not contain any of the plan's title variants"
    return args, None


# ------------------------------------------------------------------------------ the node


def make_fetch_jobs_node(
    llm: ToolCallingLLM,
    search_tool: BaseTool,
    *,
    max_tool_calls: int = MAX_TOOL_CALLS_PER_ATTEMPT,
    clock: Callable[[], datetime] = _utc_now,
) -> Callable[[ScoutState], dict[str, Any]]:
    """Build the fetch node.

    llm:         anything with ``bind_tools`` (Claude, or a fake in tests).
    search_tool: the Adzuna ``@tool`` (see tools/adzuna_tool.py).
    clock:       injected so the recency window is testable.
    """
    tools = {search_tool.name: search_tool}
    # No tool_choice, whichever provider is in use: Claude Sonnet 5.5 does not support forced tool
    # use, so the prompt tells the model to call the tool and a missing call is recorded as an error.
    # (Gemini's default AUTO mode behaves the same way.)
    model = llm.bind_tools([search_tool])

    def fetch_jobs(state: ScoutState) -> dict[str, Any]:
        attempt = state.get("fetch_attempts", 0) + 1
        max_attempts = state.get("max_fetch_retries", DEFAULT_MAX_FETCH_RETRIES) + 1
        plan = state.get("search_plan")
        request = state.get("hiring_request")
        prefix = f"Fetch attempt {attempt}"

        if plan is None or request is None:
            return {
                "fetch_attempts": attempt,
                "errors": new_items(
                    state.get("errors", []),
                    [f"{prefix}: cannot fetch postings without a hiring request and a search plan."],
                ),
            }

        if state.get("search_budget_exhausted"):
            # Defensive: the router never sends us here once the budget is spent, but a direct call must not search.
            return {"fetch_attempts": attempt, "search_budget_exhausted": True}

        search_log = state.get("search_log", [])
        already_run = {_query_key(e["what"], e["where"], e["country"], e["page"]) for e in search_log if e.get("ok")}
        response = model.invoke(fetch_messages(request, plan, attempt, max_attempts, search_log, max_tool_calls))

        errors: list[str] = []
        limitations: list[str] = []
        entries: list[dict[str, Any]] = []

        # What the model actually asked for: only genuine tool calls count.
        requested = list(getattr(response, "tool_calls", None) or [])
        for bad in getattr(response, "invalid_tool_calls", None) or []:
            reason = str(bad.get("error") or "the arguments were not valid JSON")[:200]
            errors.append(f"{prefix}: the model produced a malformed tool call ({bad.get('name')!r}): {reason}")
        if not requested:
            errors.append(f"{prefix}: the model made no valid tool call, so no postings were fetched.")
        if len(requested) > max_tool_calls:
            limitations.append(
                f"{prefix}: the model requested {len(requested)} searches; only the first "
                f"{max_tool_calls} were run."
            )
            requested = requested[:max_tool_calls]

        accepted: list[JobPosting] = list(state.get("postings", []))
        seen: set[str] = set().union(*(posting_keys(p) for p in accepted)) if accepted else set()
        known_totals: list[int] = []
        counts = dict(malformed=0, duplicates=0, irrelevant=0, too_old=0, undated=0,
                      salaries=0, no_total=0, repeats=0)  # fmt: skip
        now = clock()
        window = timedelta(days=plan["max_days_old"]) if "max_days_old" in plan else None
        batch_seen: set[tuple[str, str, str, Any]] = set()
        # The run's Adzuna request budget, as reported by the tool after each search.
        used = int(state.get("adzuna_requests_used", 0))
        budget_max: int | None = None
        exhausted = False
        skipped_for_budget = 0

        for call in requested:
            args, problem = validate_tool_call(call, tools, plan)
            if args is None:
                errors.append(f"{prefix}: a tool call was rejected before running: {problem}.")
                continue
            key = _query_key(args["what"], args["where"], args["country"], args["page"])
            if key in already_run or key in batch_seen:
                counts["repeats"] += 1
                continue
            batch_seen.add(key)
            if exhausted:  # the budget ran out earlier in this attempt: make no further search
                skipped_for_budget += 1
                continue

            try:
                result = tools[call["name"]].invoke(args)
            except Exception as exc:  # noqa: BLE001 - the tool boundary: one bad call must not stop the run
                result = {"ok": False, "error": {"type": type(exc).__name__, "message": redact(str(exc))[:200]}}

            entry: dict[str, Any] = {
                "attempt": attempt, "what": args["what"], "where": args["where"],
                "country": args["country"], "page": args["page"],
                "results_per_page": args["results_per_page"], "ok": False, "total_count": None,
                "returned": 0, "malformed": 0, "duplicates": 0, "irrelevant": 0, "too_old": 0,
                "new_unique": 0, "salaries_withheld": 0, "salaries_invalid": 0, "error": None,
                # For the report's Search activity section. ``None`` means "not recorded", never 0.
                "raw_returned": None, "http_requests": None, "requests_used_after": None,
                "requests_max": None, "budget_exhausted_after": None,
            }  # fmt: skip
            blocked_by_budget = False
            if isinstance(result, dict):
                if isinstance(result.get("requests_used"), int):
                    used = max(used, result["requests_used"])
                    entry["requests_used_after"] = result["requests_used"]
                if isinstance(result.get("requests_max"), int):
                    budget_max = result["requests_max"]
                    entry["requests_max"] = result["requests_max"]
                if isinstance(result.get("http_requests"), int) and not isinstance(result["http_requests"], bool):
                    entry["http_requests"] = max(result["http_requests"], 0)
                if isinstance(result.get("requests_remaining"), int):
                    entry["budget_exhausted_after"] = result["requests_remaining"] <= 0
                    if result["requests_remaining"] <= 0:
                        exhausted = True
                error_detail = result.get("error")
                if isinstance(error_detail, dict) and error_detail.get("type") == "AdzunaBudgetExceeded":
                    exhausted = blocked_by_budget = True

            if not isinstance(result, dict) or not result.get("ok") or not isinstance(result.get("postings"), list):
                detail = result.get("error") if isinstance(result, dict) else None
                message = (
                    f"{detail.get('type')}: {redact(str(detail.get('message')))}"
                    if isinstance(detail, dict)
                    else "the tool returned an unexpected result"
                )
                entry["error"] = message[:300]
                entries.append(entry)
                if not blocked_by_budget:  # a budget stop is reported as a limitation below, not as an API failure
                    errors.append(f"{prefix}: Adzuna search for {args['what']!r} (page {args['page']}) failed: {message[:300]}")
                continue

            entry["ok"] = True
            total = result.get("total_count")
            if isinstance(total, int) and not isinstance(total, bool) and total >= 0:
                entry["total_count"] = total
                known_totals.append(total)
            else:
                counts["no_total"] += 1
            # Raw per-query counts of results that carried salary figures we did not use. They are
            # kept in the log so the analysis can report them honestly (before de-duplication).
            entry["salaries_withheld"] = int(result.get("salaries_withheld") or 0)
            entry["salaries_invalid"] = int(result.get("salaries_invalid") or 0)
            counts["salaries"] += entry["salaries_withheld"] + entry["salaries_invalid"]
            skipped = int(result.get("skipped_results") or 0)
            entry["malformed"] += skipped
            entry["returned"] = len(result["postings"])
            # Everything Adzuna sent on this page: the results that parsed plus those the client skipped as
            # malformed. Recorded on its own so the report can check that the per-reason counts add up to it.
            entry["raw_returned"] = entry["returned"] + skipped

            for raw in result["postings"]:
                try:
                    posting = JobPosting.model_validate(raw)
                except ValidationError:
                    entry["malformed"] += 1  # counted and reported, never dropped silently
                    continue
                keys = posting_keys(posting)
                if keys & seen:
                    entry["duplicates"] += 1
                    continue
                if not matches_a_variant(posting.title, plan["title_variants"]):
                    entry["irrelevant"] += 1
                    continue
                if window is not None:
                    if posting.posted_at is None:
                        counts["undated"] += 1  # cannot be judged; kept
                    else:
                        posted = posting.posted_at if posting.posted_at.tzinfo else posting.posted_at.replace(tzinfo=timezone.utc)
                        if now - posted > window:
                            entry["too_old"] += 1
                            continue
                seen |= keys
                accepted.append(posting)
                entry["new_unique"] += 1

            for field in ("malformed", "duplicates", "irrelevant", "too_old"):
                counts[field] += entry[field]
            entries.append(entry)

        # ---- one aggregated note per kind of discard, so nothing disappears quietly ----
        if counts["malformed"]:
            limitations.append(f"{prefix}: {counts['malformed']} result(s) were malformed (missing id, title or URL) and skipped.")
        if counts["irrelevant"]:
            limitations.append(f"{prefix}: {counts['irrelevant']} result(s) matched none of the title variants and were excluded as not relevant.")
        if counts["too_old"]:
            limitations.append(
                f"{prefix}: {counts['too_old']} result(s) older than {plan['max_days_old']} days were excluded; "
                "total_matching_postings still counts postings of every date."
            )
        if counts["undated"]:
            limitations.append(f"{prefix}: {counts['undated']} posting(s) had no posting date, so the recency window could not be checked.")
        if counts["salaries"]:
            limitations.append(
                f"{prefix}: salary figures on {counts['salaries']} posting(s) were not used: Adzuna does not document "
                "the salary currency or period."
            )
        if counts["no_total"]:
            limitations.append(f"{prefix}: Adzuna reported no total match count for {counts['no_total']} search(es).")
        if counts["repeats"]:
            limitations.append(f"{prefix}: {counts['repeats']} repeated search(es) were skipped.")
        if exhausted:
            cap = f" of {budget_max}" if budget_max is not None else ""
            skipped_note = f" {skipped_for_budget} planned search(es) were not run." if skipped_for_budget else ""
            limitations.append(
                f"Adzuna request budget exhausted ({used}{cap} HTTP requests used; retries and failed requests count). "
                f"No further searches were made, so the analysis uses the {len(accepted)} unique relevant "
                f"posting(s) already collected and may under-represent the market.{skipped_note}"
            )
        if len(accepted) < plan["min_postings"] and attempt >= max_attempts and not exhausted:
            limitations.append(
                f"Only {len(accepted)} unique relevant posting(s) were found after {attempt} fetch attempt(s), "
                f"fewer than the {plan['min_postings']} wanted; the analysis continues with what is available."
            )

        previous_total = state.get("total_matching_postings")
        candidates = [t for t in [previous_total, *known_totals] if t is not None]
        updates: dict[str, Any] = {
            "postings": accepted,
            "total_matching_postings": max(candidates) if candidates else None,
            "fetch_attempts": attempt,
            "adzuna_requests_used": used,
        }
        if exhausted:
            updates["search_budget_exhausted"] = True
        if skipped_for_budget:
            updates["searches_not_run_for_budget"] = int(state.get("searches_not_run_for_budget", 0)) + skipped_for_budget
        if entries:
            updates["search_log"] = entries
        if fresh := new_items(state.get("errors", []), errors):
            updates["errors"] = fresh
        if fresh := new_items(state.get("limitations", []), limitations):
            updates["limitations"] = fresh
        return updates

    return fetch_jobs
