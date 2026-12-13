"""Graph-level tests: routing, interrupt/resume, thread isolation, loop limits, checkpointing.

Every test injects a FakeLLM, so no API key and no network are involved.
"""

import itertools
import json
import logging
from datetime import date

import pytest
from langgraph.types import Command

from talent_scout.config import ConfigError, Settings
from talent_scout.graph import (
    build_graph,
    checkpoint_serializer,
    has_pending_questions,
    interrupt_payload,
    route_after_clarify,
    route_after_intake,
    thread_config,
)
from talent_scout.schemas import (
    CompensationStats,
    DemandVolume,
    EmployerDemand,
    HiringRequest,
    MarketAnalysis,
    RecencyBucket,
    SkillExtractionStats,
    SkillFrequency,
)
from talent_scout.state import new_state
from tests.fakes import (
    AMBIGUOUS,
    CLEAR,
    DISCIPLINE_Q,
    LOCATION_Q,
    FakeLLM,
    assessment,
    build_test_graph,
    clarification,
)
from tests.test_schemas import make_brief, posting


pytestmark = pytest.mark.usefixtures("adzuna_echo")  # every run in this module talks to a mocked Adzuna


def start(graph, text, thread="t1", **state_overrides):
    return graph.invoke(new_state(text, **state_overrides), thread_config(thread))


def resume(graph, answers, thread="t1"):
    return graph.invoke(Command(resume=answers), thread_config(thread))


def snapshot(graph, thread="t1"):
    return graph.get_state(thread_config(thread))


# ---------------------------------------------------------------- 1. clear request


def test_clear_request_skips_clarification():
    llm = FakeLLM(intake=[CLEAR])
    graph = build_test_graph(llm)

    result = start(graph, "Data Analyst, Bangalore")

    assert interrupt_payload(result) is None
    assert result["hiring_request"].role == "Data Analyst"
    assert result["hiring_request"].location == "Bangalore"
    assert result["clarification_questions"] == []
    assert any("seniority" in a for a in result["assumptions"])  # optional gaps become assumptions
    assert snapshot(graph).next == ()  # the run finished
    assert (llm.intake_calls, llm.clarify_calls) == (1, 0)


# --------------------------------------------------- 2-3. ambiguous request, payload


def test_ambiguous_request_pauses_with_useful_questions():
    llm = FakeLLM(intake=[AMBIGUOUS])
    graph = build_test_graph(llm)

    result = start(graph, "Engineer, Texas")

    payload = interrupt_payload(result)
    assert payload is not None
    assert payload["type"] == "clarification"
    assert 1 <= len(payload["questions"]) <= 3
    assert payload["questions"] == [DISCIPLINE_Q, LOCATION_Q]
    assert payload["original_request"] == "Engineer, Texas"
    assert payload["current_interpretation"]["role"] == "Engineer"
    assert payload["current_interpretation"]["location"] == "Texas"
    assert payload["round"] == 1 and payload["max_rounds"] == 2
    assert json.loads(json.dumps(payload)) == payload  # JSON serialisable
    assert snapshot(graph).next == ("clarify",)


def test_pausing_has_no_side_effects_before_the_interrupt():
    llm = FakeLLM(intake=[AMBIGUOUS])
    graph = build_test_graph(llm)
    start(graph, "Engineer, Texas")
    assert (llm.intake_calls, llm.clarify_calls) == (1, 0)  # clarify's LLM call waits for the answers


# ------------------------------------------------------------ 4. resume updates state


def test_resuming_with_answers_updates_the_hiring_request():
    llm = FakeLLM(
        intake=[AMBIGUOUS],
        clarify=[clarification("Software Engineer", location="Houston", assumptions=["Read 'software' as backend and frontend."])],
    )
    graph = build_test_graph(llm)
    start(graph, "Engineer, Texas")

    result = resume(graph, ["Software", "Houston"])

    assert interrupt_payload(result) is None
    request = result["hiring_request"]
    assert (request.role, request.location) == ("Software Engineer", "Houston")
    assert result["clarification_questions"] == [DISCIPLINE_Q, LOCATION_Q]  # preserved
    assert result["clarification_answers"] == ["Software", "Houston"]
    assert result["clarification_rounds"] == 1
    assert not any("stayed ambiguous" in lim for lim in result.get("limitations", []))  # the answers resolved it
    assert "Read 'software' as backend and frontend." in result["assumptions"]
    assert any("seniority" in a for a in result["assumptions"])
    assert (llm.intake_calls, llm.clarify_calls) == (1, 1)  # intake was not re-run on resume
    assert snapshot(graph).next == ()


def test_the_llm_sees_the_original_request_and_the_answers():
    llm = FakeLLM(intake=[AMBIGUOUS], clarify=[clarification("Software Engineer", location="Houston")])
    graph = build_test_graph(llm)
    start(graph, "Engineer, Texas")
    resume(graph, ["Software", "Houston"])

    _, human = llm.calls[type(clarification("x1"))][0]
    for expected in ("Engineer, Texas", DISCIPLINE_Q, "A1: Software", "A2: Houston", '"role": "Engineer"'):
        assert expected in human.content


def test_a_single_free_text_answer_is_accepted():
    llm = FakeLLM(intake=[AMBIGUOUS], clarify=[clarification("Software Engineer", location="Houston")])
    graph = build_test_graph(llm)
    start(graph, "Engineer, Texas")
    result = resume(graph, "Software engineers in Houston")
    assert result["clarification_answers"] == ["Software engineers in Houston", ""]
    assert result["hiring_request"].location == "Houston"


# ---------------------------------------------------- 5. same thread resumes checkpoint


def test_same_thread_id_resumes_the_existing_checkpoint():
    graph = build_test_graph(FakeLLM(intake=[AMBIGUOUS], clarify=[clarification("Software Engineer", location="Houston")]))
    start(graph, "Engineer, Texas", thread="job-42")
    paused = snapshot(graph, "job-42")
    assert paused.next == ("clarify",)
    assert paused.values["user_request"] == "Engineer, Texas"  # resumed, not restarted

    resume(graph, ["Software", "Houston"], thread="job-42")
    done = snapshot(graph, "job-42")
    assert done.next == ()
    assert done.values["user_request"] == "Engineer, Texas"
    assert done.values["hiring_request"].role == "Software Engineer"


def test_resuming_an_unknown_thread_does_not_touch_the_paused_one():
    llm = FakeLLM(intake=[AMBIGUOUS], clarify=[clarification("Software Engineer", location="Houston")])
    graph = build_test_graph(llm)
    start(graph, "Engineer, Texas", thread="real")

    try:
        resume(graph, ["Software", "Houston"], thread="typo")  # wrong thread id
    except Exception:
        pass  # whether LangGraph errors here is incidental; what matters is the next line

    assert snapshot(graph, "real").next == ("clarify",)  # still waiting for its answers
    assert llm.clarify_calls == 0


# ------------------------------------------------------------------ 6. isolation


def test_different_thread_ids_stay_isolated():
    berlin = assessment("Designer", location="Berlin", specific=False, questions=["Which kind of design?"])
    llm = FakeLLM(
        intake=[AMBIGUOUS, berlin],
        clarify=[
            clarification("Product Designer", location="Berlin"),
            clarification("Software Engineer", location="Houston"),
        ],
    )
    graph = build_test_graph(llm)

    start(graph, "Engineer, Texas", thread="A")
    start(graph, "Designer, Berlin", thread="B")
    assert snapshot(graph, "A").next == snapshot(graph, "B").next == ("clarify",)

    resume(graph, ["Product"], thread="B")  # finish B only
    assert snapshot(graph, "B").next == ()
    assert snapshot(graph, "A").next == ("clarify",)  # A untouched, still waiting
    assert snapshot(graph, "A").values["hiring_request"].role == "Engineer"

    resume(graph, ["Software", "Houston"], thread="A")
    a, b = snapshot(graph, "A").values, snapshot(graph, "B").values
    assert (a["user_request"], b["user_request"]) == ("Engineer, Texas", "Designer, Berlin")
    assert (a["hiring_request"].role, b["hiring_request"].role) == ("Software Engineer", "Product Designer")
    assert a["clarification_answers"] == ["Software", "Houston"]
    assert b["clarification_answers"] == ["Product"]


# --------------------------------------------- 7. vague answers and loop prevention


def test_blank_answers_finish_without_calling_the_llm_or_looping():
    llm = FakeLLM(intake=[AMBIGUOUS])
    graph = build_test_graph(llm)
    start(graph, "Engineer, Texas")

    result = resume(graph, ["", ""])

    assert interrupt_payload(result) is None
    assert llm.clarify_calls == 0
    assert result["clarification_answers"] == ["", ""]
    assert result["hiring_request"].role == "Engineer"  # best available interpretation kept
    assert any("stayed ambiguous" in lim for lim in result["limitations"])
    assert any("seniority" in a for a in result["assumptions"])
    assert snapshot(graph).next == ()


def test_vague_answer_does_not_erase_what_was_already_known():
    llm = FakeLLM(intake=[AMBIGUOUS], clarify=[clarification("Engineer", ambiguous=True)])  # location left null
    graph = build_test_graph(llm)
    start(graph, "Engineer, Texas")

    result = resume(graph, ["not sure", "any"])

    assert result["hiring_request"].location == "Texas"  # kept
    assert any("stayed ambiguous" in lim for lim in result["limitations"])  # ...and recorded


def test_repeating_the_same_follow_up_is_not_asked_twice():
    llm = FakeLLM(
        intake=[AMBIGUOUS],
        clarify=[clarification("Engineer", ambiguous=True, follow_ups=[DISCIPLINE_Q])],  # already asked
    )
    graph = build_test_graph(llm)
    start(graph, "Engineer, Texas")
    result = resume(graph, ["not sure", "not sure"])
    assert interrupt_payload(result) is None
    assert llm.clarify_calls == 1


@pytest.mark.parametrize("cap", [1, 2, 3])
def test_ever_ambiguous_llm_stops_at_the_round_cap(cap):
    counter = itertools.count(1)
    always_ambiguous = lambda messages: clarification(  # noqa: E731
        "Engineer", location="Texas", ambiguous=True, follow_ups=[f"Follow-up {next(counter)}?"]
    )
    llm = FakeLLM(intake=[AMBIGUOUS], clarify=[always_ambiguous], repeat_last=True)
    graph = build_test_graph(llm)

    result = start(graph, "Engineer, Texas", max_clarification_rounds=cap)
    pauses = 0
    while interrupt_payload(result) is not None:
        pauses += 1
        assert pauses <= cap, "the graph asked more often than the cap allows"
        result = resume(graph, ["not sure"] * len(interrupt_payload(result)["questions"]))

    assert pauses == cap
    assert llm.clarify_calls == cap
    assert result["clarification_rounds"] == cap
    assert len(result["clarification_answers"]) == len(result["clarification_questions"])  # still aligned
    assert any(f"after {cap} clarification round" in lim for lim in result["limitations"])
    assert snapshot(graph).next == ()


def test_clarification_can_be_disabled():
    llm = FakeLLM(intake=[AMBIGUOUS])
    graph = build_test_graph(llm)
    result = start(graph, "Engineer, Texas", max_clarification_rounds=0)
    assert interrupt_payload(result) is None
    assert llm.clarify_calls == 0
    assert any("disabled" in lim for lim in result["limitations"])


def test_unknown_role_that_stays_unknown_is_reported_as_an_error():
    llm = FakeLLM(intake=[assessment(None, specific=False)])
    graph = build_test_graph(llm)
    result = start(graph, "hire someone")
    assert "role" in interrupt_payload(result)["questions"][0]
    assert interrupt_payload(result)["current_interpretation"] is None

    final = resume(graph, [""])
    assert "hiring_request" not in final
    assert final["errors"] == ["Could not identify the role to search for."]


def test_empty_request_ends_with_an_error_and_no_llm_call():
    llm = FakeLLM()
    result = start(build_test_graph(llm), "   ")
    assert result["errors"] == ["The hiring request is empty."]
    assert llm.intake_calls == 0


# ------------------------------------------------------------------ 8. credentials


def test_graph_builds_and_runs_with_no_credentials_at_all(monkeypatch):
    for name in ("ANTHROPIC_API_KEY", "ADZUNA_APP_ID", "ADZUNA_APP_KEY"):
        monkeypatch.delenv(name, raising=False)
    result = start(build_test_graph(FakeLLM(intake=[CLEAR])), "Data Analyst, Bangalore")
    assert result["hiring_request"].role == "Data Analyst"


def test_building_without_an_llm_needs_the_chosen_providers_key_and_says_so():
    with pytest.raises(ConfigError, match="GOOGLE_API_KEY"):  # Google is the default provider
        build_graph(settings=Settings.from_env({}))
    with pytest.raises(ConfigError, match="ANTHROPIC_API_KEY"):
        build_graph(settings=Settings.from_env({"LLM_PROVIDER": "anthropic"}))


# ------------------------------------------------------------- 9. checkpointing


def test_models_survive_checkpointing_without_serializer_warnings(caplog):
    graph = build_test_graph(FakeLLM(intake=[AMBIGUOUS], clarify=[clarification("Software Engineer", location="Houston")]))
    with caplog.at_level(logging.WARNING):
        start(graph, "Engineer, Texas")
        at_pause = snapshot(graph).values["hiring_request"]
        resume(graph, ["Software", "Houston"])
        at_end = snapshot(graph).values["hiring_request"]

    assert isinstance(at_pause, HiringRequest) and at_pause == AMBIGUOUS.hiring_request
    assert isinstance(at_end, HiringRequest) and at_end.location == "Houston"
    assert not [r for r in caplog.records if "unregistered" in r.getMessage()], caplog.text


@pytest.mark.parametrize(
    "factory",
    [
        lambda: HiringRequest(role="Data Engineer", location="London", seniority="senior", work_arrangement="hybrid", currency="gbp"),
        lambda: posting(salary_min=50000, salary_max=60000, salary_currency="GBP", salary_period="year", posted_at="2026-12-01T09:30:00Z"),
        lambda: make_brief(),
        lambda: MarketAnalysis(
            demand=DemandVolume(
                postings_analysed=4, postings_with_dates=4, earliest_posted=date(2026, 12, 1), latest_posted=date(2026, 12, 10),
                recency_as_of=date(2026, 12, 13), distinct_employers=2,
                recency=[RecencyBucket(label="0-7 days", postings_count=3), RecencyBucket(label="8-30 days", postings_count=1)],
            ),
            compensation=CompensationStats(sample_size=0, source_figures_withheld=7, unavailable_reason="not documented"),
            top_skills=[SkillFrequency(skill="SQL", postings_count=2, share_of_postings=0.5, evidence_posting_ids=["a", "b"])],
            top_employers=[EmployerDemand(employer="Acme", postings_count=3)],
            skill_extraction=SkillExtractionStats(batches_total=2, batches_failed=1, postings_covered=2),
        ),
    ],
    ids=["HiringRequest", "JobPosting", "MarketBrief", "MarketAnalysis"],
)
def test_every_schema_model_round_trips_through_the_checkpoint_serializer(factory, caplog):
    serde = checkpoint_serializer()
    original = factory()
    with caplog.at_level(logging.WARNING):
        restored = serde.loads_typed(serde.dumps_typed(original))
    assert restored == original
    assert not [r for r in caplog.records if "unregistered" in r.getMessage()], caplog.text


# --------------------------------------------------------------------- routing


def test_routers_and_pending_helper():
    base = new_state("x")
    assert not has_pending_questions(base)
    asked = {**base, "clarification_questions": ["Q1?", "Q2?"], "clarification_answers": []}
    assert has_pending_questions(asked)
    assert route_after_intake(asked) == "ask" and route_after_clarify(asked) == "ask_again"

    # Clarification is over. With a hiring request the run plans a search; without one it stops.
    answered = {**asked, "clarification_answers": ["a", "b"]}
    assert route_after_intake(answered) == route_after_clarify(answered) == "stop"
    with_request = {**answered, "hiring_request": HiringRequest(role="Engineer")}
    assert route_after_intake(with_request) == route_after_clarify(with_request) == "plan"
    assert route_after_intake({**base, "hiring_request": HiringRequest(role="Engineer")}) == "plan"
    assert route_after_intake(base) == "stop"

    exhausted = {**asked, "clarification_rounds": 2, "hiring_request": HiringRequest(role="Engineer")}
    assert route_after_intake(exhausted) == route_after_clarify(exhausted) == "plan"  # cap reached: carry on


def test_graph_shape():
    drawn = build_test_graph(FakeLLM()).get_graph()
    assert {
        "__start__", "intake", "clarify", "plan_search", "fetch_jobs", "broaden_search",
        "analyze", "brief", "__end__",
    } <= set(drawn.nodes)  # fmt: skip
    edges = {(e.source, e.target) for e in drawn.edges}
    assert ("__start__", "intake") in edges
    assert {
        ("intake", "clarify"), ("intake", "plan_search"), ("intake", "__end__"),
        ("clarify", "clarify"), ("clarify", "plan_search"), ("clarify", "__end__"),
        ("plan_search", "fetch_jobs"),
        ("fetch_jobs", "broaden_search"), ("fetch_jobs", "analyze"),
        ("broaden_search", "fetch_jobs"),
        ("analyze", "brief"), ("brief", "__end__"),
    } <= edges  # fmt: skip
    assert ("fetch_jobs", "__end__") not in edges  # analysis always runs, enough postings or not


def test_building_without_a_search_client_needs_the_adzuna_credentials_and_says_so():
    with pytest.raises(ConfigError, match="ADZUNA_APP_ID"):
        build_graph(FakeLLM(), settings=Settings.from_env({}))
