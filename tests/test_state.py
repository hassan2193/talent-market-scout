import operator
from typing import Annotated, NotRequired, get_args, get_origin, get_type_hints

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from talent_scout.graph import checkpoint_serializer
from talent_scout.schemas import HiringRequest, JobPosting, MarketAnalysis, MarketBrief
from talent_scout.state import (
    DEFAULT_MAX_CLARIFICATION_ROUNDS,
    DEFAULT_MAX_FETCH_RETRIES,
    ScoutState,
    SearchPlan,
    new_state,
)

EXPECTED_KEYS = {
    "user_request", "hiring_request", "clarification_questions", "clarification_answers",
    "clarification_rounds", "max_clarification_rounds", "search_plan", "search_log", "postings", "total_matching_postings", "fetch_attempts", "max_fetch_retries",
    "adzuna_requests_used", "search_budget_exhausted", "searches_not_run_for_budget",
    "posting_skills", "market_analysis", "market_brief", "assumptions", "limitations", "errors",
}  # fmt: skip


def unwrap(hint):
    """NotRequired[X] -> X (keeping Annotated metadata)."""
    return get_args(hint)[0] if get_origin(hint) is NotRequired else hint


def test_state_has_every_workflow_field_and_only_user_request_is_required():
    assert set(ScoutState.__annotations__) == EXPECTED_KEYS
    assert ScoutState.__required_keys__ == {"user_request"}
    assert ScoutState.__optional_keys__ == EXPECTED_KEYS - {"user_request"}


def test_state_reuses_the_existing_pydantic_models():
    hints = {k: unwrap(v) for k, v in get_type_hints(ScoutState, include_extras=True).items()}
    assert hints["hiring_request"] is HiringRequest
    assert hints["market_analysis"] is MarketAnalysis
    assert hints["market_brief"] is MarketBrief
    assert hints["postings"] == list[JobPosting]
    assert hints["total_matching_postings"] == int | None


def test_only_the_append_only_lists_have_a_reducer():
    hints = {k: unwrap(v) for k, v in get_type_hints(ScoutState, include_extras=True).items()}
    reduced = {k for k, v in hints.items() if get_origin(v) is Annotated}
    assert reduced == {"assumptions", "limitations", "errors", "search_log"}
    for key in reduced:
        assert get_args(hints[key])[1] is operator.add
    # Postings and the plan are replaced wholesale by the node that owns them: no reducer.
    assert get_origin(hints["postings"]) is not Annotated and get_origin(hints["search_plan"]) is None


def test_minimal_and_full_state_construction():
    minimal: ScoutState = {"user_request": "I need a data engineer"}
    assert minimal["user_request"]

    plan: SearchPlan = {
        "title_variants": ["Data Engineer", "Analytics Engineer"],
        "keywords": ["spark"],
        "country": "gb",
        "results_per_page": 20,
        "max_pages": 1,
        "target_postings": 30,
        "min_postings": 10,
    }
    full: ScoutState = {
        "user_request": "x",
        "hiring_request": HiringRequest(role="Data Engineer"),
        "search_plan": {**plan, "where": "London", "max_days_old": 90},
        "postings": [],
        "total_matching_postings": None,
        "search_log": [{"attempt": 1, "what": "Data Engineer", "ok": True}],
    }
    assert full["search_plan"]["where"] == "London"
    assert set(SearchPlan.__required_keys__) == {
        "title_variants", "keywords", "country", "results_per_page", "max_pages",
        "target_postings", "min_postings",
    }  # fmt: skip
    assert set(SearchPlan.__optional_keys__) == {"where", "max_days_old"}


def test_new_state_sets_counters_and_empty_note_lists():
    s = new_state("hire a nurse")
    assert s == {
        "user_request": "hire a nurse",
        "clarification_rounds": 0,
        "max_clarification_rounds": DEFAULT_MAX_CLARIFICATION_ROUNDS,
        "fetch_attempts": 0,
        "max_fetch_retries": DEFAULT_MAX_FETCH_RETRIES,
        "assumptions": [], "limitations": [], "errors": [],
    }  # fmt: skip
    assert new_state("x", max_fetch_retries=5)["max_fetch_retries"] == 5
    assert new_state("x", max_clarification_rounds=3)["max_clarification_rounds"] == 3


# --- behaviour inside a real LangGraph graph (throwaway graph, not the project's graph.py) ---


def build_test_graph(checkpointer=None):
    def intake(state: ScoutState):
        return {
            "hiring_request": HiringRequest(role="Data Engineer", location="London"),
            "assumptions": ["intake assumption"],
        }

    def fetch(state: ScoutState):
        return {
            "fetch_attempts": state["fetch_attempts"] + 1,
            "total_matching_postings": 42,
            "limitations": ["fetch limitation"],
            "assumptions": ["fetch assumption"],
        }

    def analyze(state: ScoutState):
        return {"errors": ["analyze error"]}  # touches nothing else

    g = StateGraph(ScoutState)
    for name, fn in (("intake", intake), ("fetch", fetch), ("analyze", analyze)):
        g.add_node(name, fn)
    g.add_edge(START, "intake")
    g.add_edge("intake", "fetch")
    g.add_edge("fetch", "analyze")
    g.add_edge("analyze", END)
    return g.compile(checkpointer=checkpointer)


def test_partial_updates_merge_and_note_lists_append():
    result = build_test_graph().invoke(new_state("hire a data engineer"))

    assert result["user_request"] == "hire a data engineer"  # untouched by nodes
    assert result["hiring_request"].role == "Data Engineer"  # set by one node
    assert result["fetch_attempts"] == 1  # overwritten (no reducer)
    assert result["total_matching_postings"] == 42
    assert result["assumptions"] == ["intake assumption", "fetch assumption"]  # appended, not overwritten
    assert result["limitations"] == ["fetch limitation"]
    assert result["errors"] == ["analyze error"]


def test_graph_runs_from_the_minimal_state_without_initialised_lists():
    def note(state: ScoutState):
        return {"limitations": ["first"]}

    g = StateGraph(ScoutState)
    g.add_node("note", note)
    g.add_edge(START, "note")
    g.add_edge("note", END)
    result = g.compile().invoke({"user_request": "x"})
    assert result["limitations"] == ["first"]


def test_interrupt_and_resume_keeps_state_and_does_not_duplicate_notes():
    def intake(state: ScoutState):
        return {"assumptions": ["from intake"]}

    def clarify(state: ScoutState):
        answer = interrupt("Which city?")  # the node re-runs from the top on resume
        return {
            "clarification_questions": ["Which city?"],
            "clarification_answers": [answer],
            "limitations": ["from clarify"],
        }

    g = StateGraph(ScoutState)
    g.add_node("intake", intake)
    g.add_node("clarify", clarify)
    g.add_edge(START, "intake")
    g.add_edge("intake", "clarify")
    g.add_edge("clarify", END)
    graph = g.compile(checkpointer=InMemorySaver(serde=checkpoint_serializer()))
    config = {"configurable": {"thread_id": "hitl"}}

    paused = graph.invoke(new_state("x"), config)
    assert paused["__interrupt__"][0].value == "Which city?"
    assert paused["assumptions"] == ["from intake"]

    final = graph.invoke(Command(resume="London"), config)
    assert final["clarification_answers"] == ["London"]
    assert final["assumptions"] == ["from intake"]  # not appended a second time
    assert final["limitations"] == ["from clarify"]


def test_state_with_pydantic_models_survives_checkpointing():
    graph = build_test_graph(InMemorySaver(serde=checkpoint_serializer()))
    config = {"configurable": {"thread_id": "t1"}}
    graph.invoke(new_state("x"), config)

    saved = graph.get_state(config).values
    assert isinstance(saved["hiring_request"], HiringRequest)
    assert saved["hiring_request"].location == "London"
