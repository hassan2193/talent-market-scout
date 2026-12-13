"""LangGraph state shared across nodes.

Only ``user_request`` exists at the start of a run; every other key is filled in
as the graph progresses, so each is ``NotRequired``. Nodes return *partial*
updates (just the keys they changed) and LangGraph merges them into the state.

Merge rule: a returned key overwrites the old value (the default), EXCEPT for
``assumptions``, ``limitations``, ``errors`` and ``search_log``. Several nodes (and several
fetch attempts) add to those lists, so they use ``operator.add`` as a reducer: a node
returns only its new items and they are appended. Without it, a later node would silently
overwrite an earlier node's notes.
"""

import operator
from typing import Annotated, Any, NotRequired, TypedDict

from talent_scout.schemas import HiringRequest, JobPosting, MarketAnalysis, MarketBrief

DEFAULT_MAX_FETCH_RETRIES = 2  # retries AFTER the first fetch, so at most 3 fetch attempts
DEFAULT_MAX_CLARIFICATION_ROUNDS = 2


class SearchPlan(TypedDict):
    """How to search for postings. Built by plan_search, widened by broaden_search.

    Geography (``where`` and ``country``) is fixed at planning time and never widened later.
    """

    title_variants: list[str]  # standalone queries; the requested role is always first
    keywords: list[str]  # optional terms the model may add to a title variant
    country: str  # Adzuna market, two letters. Always set (see plan_search for the default rule)
    results_per_page: int
    max_pages: int  # deepest page the model may request for any one query
    target_postings: int  # how many unique relevant postings we would like
    min_postings: int  # fewer than this triggers broadening (a clear, configurable threshold)
    where: NotRequired[str]  # the requested location, verbatim; absent if none was given
    max_days_old: NotRequired[int]  # recency window; absent means any date


class ScoutState(TypedDict):
    # --- input ---
    user_request: str  # the requester's free text; the only key present at the start

    # --- understanding the request (intake / clarify) ---
    hiring_request: NotRequired[HiringRequest]
    # Both lists are cumulative across rounds and aligned by index. A question is
    # "pending" while len(answers) < len(questions). A skipped answer is stored as "".
    clarification_questions: NotRequired[list[str]]
    clarification_answers: NotRequired[list[str]]
    clarification_rounds: NotRequired[int]  # rounds completed; stops endless questioning
    max_clarification_rounds: NotRequired[int]

    # --- planning and fetching (plan_search / fetch_jobs / broaden_search) ---
    search_plan: NotRequired[SearchPlan]
    # Unique, relevant postings accumulated over every fetch attempt. This is what gets analysed.
    postings: NotRequired[list[JobPosting]]
    # The largest total any single query reported (queries overlap, so totals are not summed).
    # A lower bound on how many matching postings exist; kept apart from len(postings).
    # None = the API never said.
    total_matching_postings: NotRequired[int | None]
    fetch_attempts: NotRequired[int]  # completed fetches; the first fetch makes this 1
    max_fetch_retries: NotRequired[int]
    # The Adzuna HTTP-request budget for the run (retries and failures count). Once it is spent the
    # run stops searching and goes on to analysis with the postings it has.
    adzuna_requests_used: NotRequired[int]
    search_budget_exhausted: NotRequired[bool]
    searches_not_run_for_budget: NotRequired[int]  # searches asked for but skipped once the budget was spent
    # One entry per executed search call (plain dicts, so they checkpoint cleanly): which query
    # ran, what the API said it matched, and how many results were kept or discarded and why.
    search_log: NotRequired[Annotated[list[dict[str, Any]], operator.add]]

    # --- outputs (analyze / brief) ---
    # Skills Claude extracted for each analysed posting: posting id -> canonical skill names,
    # each skill at most once per posting. The record behind every skill count.
    posting_skills: NotRequired[dict[str, list[str]]]
    market_analysis: NotRequired[MarketAnalysis]
    market_brief: NotRequired[MarketBrief]

    # --- run notes: appended to by any node (reducer: operator.add) ---
    assumptions: NotRequired[Annotated[list[str], operator.add]]
    limitations: NotRequired[Annotated[list[str], operator.add]]
    errors: NotRequired[Annotated[list[str], operator.add]]


def new_state(
    user_request: str,
    max_fetch_retries: int = DEFAULT_MAX_FETCH_RETRIES,
    max_clarification_rounds: int = DEFAULT_MAX_CLARIFICATION_ROUNDS,
) -> ScoutState:
    """Initial state for a run, with the counters and note lists set explicitly."""
    return {
        "user_request": user_request,
        "clarification_rounds": 0,
        "max_clarification_rounds": max_clarification_rounds,
        "fetch_attempts": 0,
        "max_fetch_retries": max_fetch_retries,
        "assumptions": [],
        "limitations": [],
        "errors": [],
    }
