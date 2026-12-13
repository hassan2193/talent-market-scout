"""The report's search trail: what the run asked Adzuna and what became of every answer.

Built from data the run already recorded: ``search_log`` (one entry per executed search, written by
fetch_jobs) plus the run's request counters. Nothing here estimates or infers a figure:

  * A count that was not recorded stays ``None`` ("not recorded"); it is never turned into 0.
  * Duplicate, irrelevant, out-of-date and malformed counts are copied from the log as measured.
  * The one derivation allowed is for entries written before ``raw_returned`` existed. Every result a
    search returned lands in exactly one bucket (malformed, duplicate, irrelevant, out of date or
    retained), so the raw count of such an entry is exactly the sum of its buckets.
  * Adzuna's total match count and the number of postings analysed are kept as two separate numbers.
"""

from collections.abc import Mapping, Sequence
from typing import Any

from talent_scout.clients.adzuna import redact
from talent_scout.schemas import SearchActivity, SearchRecord

ERROR_LIMIT = 300

_BUCKETS = ("malformed", "duplicates", "irrelevant", "too_old", "new_unique")


def _count(value: Any) -> int | None:
    """A recorded non-negative whole number, or None. (bool is not a count.)"""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _positive(value: Any, default: int) -> int:
    count = _count(value)
    return count if count else default


def _record(number: int, entry: Mapping[str, Any]) -> SearchRecord:
    ok = bool(entry.get("ok"))
    buckets = {name: _count(entry.get(name)) for name in _BUCKETS}
    raw = _count(entry.get("raw_returned"))
    if ok and raw is None and all(value is not None for value in buckets.values()):
        raw = sum(value for value in buckets.values() if value is not None)  # exact: see the module note

    error = entry.get("error")
    return SearchRecord(
        number=number,
        attempt=_positive(entry.get("attempt"), 1),
        keyword=str(entry.get("what") or ""),
        location=(str(entry["where"]) if entry.get("where") else None),
        country=str(entry.get("country") or ""),
        page=_positive(entry.get("page"), 1),
        results_requested=_count(entry.get("results_per_page")) or None,
        succeeded=ok,
        error=None if ok or not error else redact(str(error))[:ERROR_LIMIT],
        api_total_count=_count(entry.get("total_count")) if ok else None,
        raw_results_returned=raw if ok else None,
        malformed_skipped=buckets["malformed"] if ok else None,
        duplicates_removed=buckets["duplicates"] if ok else None,
        irrelevant_removed=buckets["irrelevant"] if ok else None,
        out_of_date_removed=buckets["too_old"] if ok else None,
        unique_relevant_retained=buckets["new_unique"] if ok else None,
        http_requests=_count(entry.get("http_requests")),
        budget_exhausted_after=entry["budget_exhausted_after"] if isinstance(entry.get("budget_exhausted_after"), bool) else None,
    )


def build_search_activity(
    search_log: Sequence[Mapping[str, Any]],
    *,
    requests_used: int | None,
    budget_exhausted: bool,
    searches_not_run_for_budget: int,
    unique_postings_analysed: int,
    api_total_matching_postings: int | None,
    fetch_attempts: int,
) -> SearchActivity | None:
    """The structured search trail, or None if the run never tried to search at all."""
    if not search_log and fetch_attempts <= 0:
        return None

    records = [_record(number, entry) for number, entry in enumerate(search_log, start=1)]
    succeeded = [r for r in records if r.succeeded]

    def total(field: str) -> int:
        return sum(getattr(r, field) or 0 for r in succeeded)

    known = [r.http_requests for r in records]
    if requests_used is None and records and all(value is not None for value in known):
        requests_used = sum(value for value in known if value is not None)  # the sum of recorded values, not a guess

    budgets = [entry["requests_max"] for entry in search_log if _count(entry.get("requests_max"))]
    return SearchActivity(
        searches=records,
        searches_succeeded=len(succeeded),
        searches_failed=len(records) - len(succeeded),
        searches_not_run_for_budget=max(searches_not_run_for_budget, 0),
        http_requests_used=_count(requests_used),
        http_request_budget=max(budgets) if budgets else None,
        budget_exhausted=budget_exhausted,
        raw_results_returned=total("raw_results_returned"),
        malformed_skipped=total("malformed_skipped"),
        duplicates_removed=total("duplicates_removed"),
        irrelevant_removed=total("irrelevant_removed"),
        out_of_date_removed=total("out_of_date_removed"),
        unique_relevant_retained=total("unique_relevant_retained"),
        api_total_matching_postings=api_total_matching_postings,
        unique_postings_analysed=unique_postings_analysed,
        all_searches_reconcile=all(r.reconciles is not False for r in succeeded),
    )


def unreconciled_searches(activity: SearchActivity) -> list[int]:
    """Numbers of the searches whose per-result counts do not add up to their raw result count."""
    return [r.number for r in activity.searches if r.reconciles is False]
