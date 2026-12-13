import pytest

from talent_scout.nodes.intake import (
    FALLBACK_ROLE_QUESTION,
    clean_questions,
    describe_gaps,
    make_intake_node,
    new_items,
)
from talent_scout.schemas import HiringRequest
from talent_scout.state import new_state
from tests.fakes import AMBIGUOUS, CLEAR, FakeLLM, assessment


def run_intake(llm, text="x", **state_overrides):
    return make_intake_node(llm)({**new_state(text), **state_overrides})


def test_clear_request_is_returned_without_questions():
    llm = FakeLLM(intake=[CLEAR])
    updates = run_intake(llm, "Data Analyst, Bangalore")
    assert updates["hiring_request"].role == "Data Analyst"
    assert updates["hiring_request"].location == "Bangalore"
    assert updates["clarification_questions"] == []
    assert llm.intake_calls == 1


def test_missing_optional_fields_become_assumptions_not_questions():
    updates = run_intake(FakeLLM(intake=[CLEAR]), "Data Analyst, Bangalore")
    text = " ".join(updates["assumptions"])
    assert "seniority" in text and "work arrangement" in text
    assert "location" not in text  # location was given
    assert "limitations" not in updates


def test_ambiguous_request_returns_the_questions_and_withholds_gap_assumptions():
    updates = run_intake(FakeLLM(intake=[AMBIGUOUS]), "Engineer, Texas")
    assert 1 <= len(updates["clarification_questions"]) <= 3
    assert updates["clarification_answers"] == []
    assert updates["hiring_request"].role == "Engineer"
    assert "assumptions" not in updates  # recorded once the request is final, in clarify


def test_more_than_three_questions_are_capped_and_tidied():
    noisy = assessment(
        "Engineer", specific=False,
        questions=["Q one?", "  Q  two? ", "q one?", "", "Q three?", "Q four?"],
    )  # fmt: skip
    updates = run_intake(FakeLLM(intake=[noisy]))
    assert updates["clarification_questions"] == ["Q one?", "Q two?", "Q three?"]


def test_unidentifiable_role_asks_the_fallback_question():
    updates = run_intake(FakeLLM(intake=[assessment(None, specific=False)]), "hire someone")
    assert updates["clarification_questions"] == [FALLBACK_ROLE_QUESTION]
    assert "hiring_request" not in updates


def test_unspecific_verdict_without_questions_proceeds_with_a_limitation():
    updates = run_intake(FakeLLM(intake=[assessment("Engineer", specific=False)]))
    assert updates["clarification_questions"] == []
    assert any("under-specified" in lim for lim in updates["limitations"])


def test_clarification_disabled_proceeds_and_says_so():
    updates = run_intake(FakeLLM(intake=[AMBIGUOUS]), "Engineer, Texas", max_clarification_rounds=0)
    assert updates["clarification_questions"] == []
    assert any("disabled" in lim for lim in updates["limitations"])
    assert updates["hiring_request"].role == "Engineer"


def test_llm_assumptions_are_kept_and_not_duplicated():
    llm = FakeLLM(intake=[assessment("Data Analyst", location="Bangalore", assumptions=["Read Bangalore as Bengaluru."])])
    updates = run_intake(llm, assumptions=["Read Bangalore as Bengaluru."])
    assert "Read Bangalore as Bengaluru." not in updates["assumptions"]


def test_empty_request_is_an_error_and_never_calls_the_llm():
    llm = FakeLLM()
    updates = run_intake(llm, "   ")
    assert updates == {"errors": ["The hiring request is empty."]}
    assert llm.intake_calls == 0


def test_llm_failures_are_not_swallowed():
    def boom(messages):
        raise RuntimeError("model unavailable")

    with pytest.raises(RuntimeError, match="model unavailable"):
        run_intake(FakeLLM(intake=[boom]))


def test_structured_output_uses_the_json_schema_method():
    llm = FakeLLM(intake=[CLEAR])
    make_intake_node(llm)
    assert llm.structured_kwargs[type(CLEAR)] == {"method": "json_schema"}


def test_prompt_contains_the_request_and_the_guidance():
    llm = FakeLLM(intake=[CLEAR])
    run_intake(llm, "Data Analyst, Bangalore")
    system, human = llm.calls[type(CLEAR)][0]
    assert "Engineer, Texas" in system.content  # the worked example
    assert "Do NOT ask about seniority" in system.content
    assert "Data Analyst, Bangalore" in human.content


def test_node_returns_a_partial_update_only():
    updates = run_intake(FakeLLM(intake=[CLEAR]))
    assert set(updates) <= {
        "hiring_request", "clarification_questions", "clarification_answers",
        "assumptions", "limitations", "errors",
    }  # fmt: skip


# ------------------------------------------------------------------------ helpers


def test_clean_questions():
    assert clean_questions(["A?", "a?", " B? ", "", "C?", "D?"]) == ["A?", "B?", "C?"]
    assert clean_questions([]) == []


def test_new_items_filters_existing_and_repeats():
    assert new_items(["a"], ["a", "b", "b", "", "c"]) == ["b", "c"]


def test_describe_gaps_follows_the_request():
    assert describe_gaps(None) == []
    full = HiringRequest(role="x1", location="L", seniority="senior", work_arrangement="remote", currency="GBP")
    assert describe_gaps(full) == []
    assert len(describe_gaps(HiringRequest(role="x1"))) == 4
