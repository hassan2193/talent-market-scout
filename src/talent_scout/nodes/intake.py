"""Intake node: turn the free-text request into a HiringRequest and decide whether to ask questions.

One Claude structured-output call does the interpretation. The decision to *route* to
clarification is made by plain code from that result, so it is easy to test and explain.
"""

from collections.abc import Callable, Iterable
from typing import Any

from pydantic import BaseModel, Field

from talent_scout.llm import StructuredOutputLLM, structured_output
from talent_scout.prompts import intake_messages
from talent_scout.schemas import HiringRequest
from talent_scout.state import DEFAULT_MAX_CLARIFICATION_ROUNDS, ScoutState

MAX_QUESTIONS = 3
FALLBACK_ROLE_QUESTION = "What job title or role are you hiring for?"

# Assumptions recorded for optional fields the requester never gave.
_GAP_ASSUMPTIONS = {
    "location": "No location was given; the search is not narrowed to a specific place.",
    "seniority": "No seniority was given; postings of all levels are included.",
    "work_arrangement": "No work arrangement was given; onsite, hybrid and remote postings are all included.",
    "currency": "No currency was given; salary figures, if any, are not converted.",
}


class IntakeAssessment(BaseModel):
    """What Claude returns for the intake step (the structured-output schema)."""

    hiring_request: HiringRequest | None = Field(
        default=None,
        description="The request as stated. Null only if no role can be identified at all.",
    )
    is_specific_enough: bool = Field(
        description="True if a job search would already be meaningful without more detail."
    )
    clarification_questions: list[str] = Field(
        default_factory=list,
        description="1-3 short questions, only when is_specific_enough is false; otherwise empty.",
    )
    assumptions: list[str] = Field(
        default_factory=list, description="How ambiguous wording was interpreted."
    )


# ----------------------------------------------------------- helpers shared with clarify


def clean_questions(questions: Iterable[str], limit: int = MAX_QUESTIONS) -> list[str]:
    """Tidy whitespace, drop blanks and case-insensitive duplicates, keep at most ``limit``."""
    seen: set[str] = set()
    cleaned: list[str] = []
    for question in questions:
        text = " ".join(str(question).split())
        if text and text.lower() not in seen:
            seen.add(text.lower())
            cleaned.append(text)
    return cleaned[:limit]


def new_items(existing: Iterable[str], candidates: Iterable[str]) -> list[str]:
    """Candidates not already in ``existing`` (and not repeated). Nodes return only these,
    because the assumptions/limitations/errors reducers append whatever a node returns."""
    seen = set(existing)
    fresh: list[str] = []
    for item in candidates:
        if item and item not in seen:
            seen.add(item)
            fresh.append(item)
    return fresh


def describe_gaps(request: HiringRequest | None) -> list[str]:
    """One assumption per optional field still unspecified."""
    if request is None:
        return []
    return [_GAP_ASSUMPTIONS[name] for name in request.missing_fields()]


# --------------------------------------------------------------------------- the node


def make_intake_node(llm: StructuredOutputLLM) -> Callable[[ScoutState], dict[str, Any]]:
    """Build the intake node around an injected LLM (real Claude, or a fake in tests)."""
    assess = structured_output(llm, IntakeAssessment)

    def intake(state: ScoutState) -> dict[str, Any]:
        text = (state.get("user_request") or "").strip()
        if not text:
            return {"errors": ["The hiring request is empty."]}

        result: IntakeAssessment = assess.invoke(intake_messages(text))
        request = result.hiring_request
        existing = state.get("assumptions", [])
        max_rounds = state.get("max_clarification_rounds", DEFAULT_MAX_CLARIFICATION_ROUNDS)

        questions = clean_questions(result.clarification_questions)
        if request is None and not questions:
            questions = [FALLBACK_ROLE_QUESTION]
        needs_clarification = request is None or (not result.is_specific_enough and bool(questions))

        updates: dict[str, Any] = {}
        if request is not None:
            updates["hiring_request"] = request

        if needs_clarification and max_rounds > 0:
            # Ask. Gap assumptions wait until the request is final (clarify records them).
            updates["clarification_questions"] = questions
            updates["clarification_answers"] = []
            if fresh := new_items(existing, result.assumptions):
                updates["assumptions"] = fresh
            return updates

        # Proceed without asking.
        notes = list(result.assumptions) + describe_gaps(request)
        limitations: list[str] = []
        if needs_clarification:
            limitations.append("Clarification is disabled; proceeding with the best available interpretation.")
        elif not result.is_specific_enough:
            limitations.append(
                "The request looked under-specified but no useful clarification question could be "
                "formed; proceeding with the best available interpretation."
            )
        updates["clarification_questions"] = []
        updates["clarification_answers"] = []
        if fresh := new_items(existing, notes):
            updates["assumptions"] = fresh
        if limitations:
            updates["limitations"] = new_items(state.get("limitations", []), limitations)
        if request is None:
            updates["errors"] = ["Could not identify the role to search for."]
        return updates

    return intake
