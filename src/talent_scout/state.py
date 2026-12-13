"""LangGraph state shared across nodes.

Only ``user_request`` exists at the start of a run; every other key is filled in
as the graph progresses, so each is ``NotRequired``. Nodes return *partial*
updates (just the keys they changed) and LangGraph merges them into the state.

Merge rule: a returned key overwrites the old value (the default), EXCEPT for
``assumptions``, ``limitations`` and ``errors``. Several nodes add notes to
those lists, so they use ``operator.add`` as a reducer: a node returns only its
new items and they are appended. Without it, a later node would silently
overwrite an earlier node's notes.
"""

import operator
from typing import Annotated, NotRequired, TypedDict

from talent_scout.schemas import HiringRequest, JobPosting, MarketAnalysis, MarketBrief

DEFAULT_MAX_FETCH_RETRIES = 2


class SearchPlan(TypedDict):
    """How to query the jobs API. Field names mirror ``AdzunaClient.search``."""

    what: str
    country: str
    results_per_page: int
    max_pages: int
    where: NotRequired[str]
    filters: NotRequired[dict[str, str | int | bool]]


class ScoutState(TypedDict):
    # --- input ---
    user_request: str  # the requester's free text; the only key present at the start

    # --- understanding the request (intake / clarify) ---
    hiring_request: NotRequired[HiringRequest]
    clarification_questions: NotRequired[list[str]]
    clarification_answers: NotRequired[list[str]]  # same order as the questions
    search_plan: NotRequired[SearchPlan]

    # --- fetching (fetch_jobs) ---
    postings: NotRequired[list[JobPosting]]  # replaced on retry, not appended
    total_matching_postings: NotRequired[int | None]  # None = API did not say
    fetch_attempts: NotRequired[int]
    max_fetch_retries: NotRequired[int]

    # --- outputs (analyze / brief) ---
    market_analysis: NotRequired[MarketAnalysis]
    market_brief: NotRequired[MarketBrief]

    # --- run notes: appended to by any node (reducer: operator.add) ---
    assumptions: NotRequired[Annotated[list[str], operator.add]]
    limitations: NotRequired[Annotated[list[str], operator.add]]
    errors: NotRequired[Annotated[list[str], operator.add]]


def new_state(
    user_request: str, max_fetch_retries: int = DEFAULT_MAX_FETCH_RETRIES
) -> ScoutState:
    """Initial state for a run, with the counters and note lists set explicitly."""
    return {
        "user_request": user_request,
        "fetch_attempts": 0,
        "max_fetch_retries": max_fetch_retries,
        "assumptions": [],
        "limitations": [],
        "errors": [],
    }
