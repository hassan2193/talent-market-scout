"""Clarify node: human-in-the-loop questions.

Flow of one round:
  1. Build a JSON payload (pure: no side effects) and pause with ``interrupt()``.
  2. When the graph is resumed with ``Command(resume=answers)``, LangGraph re-runs this node
     from the top and ``interrupt()`` now returns the answers. That is why nothing above the
     ``interrupt()`` call may have side effects (no LLM call, no writes).
  3. Ask Claude to update the HiringRequest from the original request plus the answers.
  4. Either ask follow-up questions (the router sends us round again) or finish.

Endless questioning is prevented twice: here (no follow-ups once the round cap is reached)
and in the router. When the request is still ambiguous at the cap, the run carries on and the
ambiguity is recorded as a limitation, with the optional gaps recorded as assumptions.
"""

from collections.abc import Callable
from typing import Any

from langgraph.types import interrupt
from pydantic import BaseModel, Field

from talent_scout.llm import StructuredOutputLLM, structured_output
from talent_scout.nodes.intake import (
    FALLBACK_ROLE_QUESTION,
    clean_questions,
    describe_gaps,
    new_items,
)
from talent_scout.prompts import clarify_messages
from talent_scout.schemas import HiringRequest
from talent_scout.state import DEFAULT_MAX_CLARIFICATION_ROUNDS, ScoutState


class ClarificationResult(BaseModel):
    """What Claude returns for the clarify step (the structured-output schema)."""

    hiring_request: HiringRequest | None = Field(
        default=None,
        description="The full updated request. Null only if no role can be identified at all.",
    )
    still_ambiguous: bool = Field(
        description="True only if a job search would still not be meaningful."
    )
    follow_up_questions: list[str] = Field(
        default_factory=list,
        description="1-3 new questions, only when still_ambiguous is true; otherwise empty.",
    )
    assumptions: list[str] = Field(
        default_factory=list, description="Assumptions made where answers were vague."
    )


# ----------------------------------------------------------------------------- helpers


def build_interrupt_payload(
    user_request: str,
    request: HiringRequest | None,
    pending_questions: list[str],
    round_number: int,
    max_rounds: int,
) -> dict[str, Any]:
    """What the human sees. Plain JSON types only, so any checkpointer or UI can carry it."""
    return {
        "type": "clarification",
        "round": round_number,
        "max_rounds": max_rounds,
        "original_request": user_request,
        "current_interpretation": request.model_dump(mode="json") if request else None,
        "missing_fields": request.missing_fields() if request else ["role"],
        "questions": list(pending_questions),
        "instructions": "Answer each question in order. Leave an answer blank to skip it.",
    }


def normalise_answers(reply: Any, expected: int) -> list[str]:
    """Turn whatever the human sent back into exactly ``expected`` strings.

    Accepts one string or a list. Missing answers become "" (skipped); surplus answers are
    joined onto the last one so nothing the user typed is lost.
    """
    if reply is None:
        items: list[str] = []
    elif isinstance(reply, str):
        items = [reply]
    elif isinstance(reply, (list, tuple)):
        items = ["" if item is None else str(item) for item in reply]
    else:
        items = [str(reply)]
    items = [" ".join(item.split()) for item in items]
    if expected > 0 and len(items) > expected:
        items = items[: expected - 1] + [" ".join(items[expected - 1 :])]
    return (items + [""] * expected)[:expected]


def merge_request(previous: HiringRequest | None, update: HiringRequest | None) -> HiringRequest | None:
    """Overlay the LLM's non-null fields on the previous request.

    A vague answer therefore cannot erase something we already knew.
    """
    if update is None:
        return previous
    if previous is None:
        return update
    changes = {key: value for key, value in update.model_dump().items() if value is not None}
    return HiringRequest.model_validate({**previous.model_dump(), **changes})


# ------------------------------------------------------------------------------ the node


def make_clarify_node(llm: StructuredOutputLLM) -> Callable[[ScoutState], dict[str, Any]]:
    """Build the clarify node around an injected LLM (real Claude, or a fake in tests)."""
    update_request = structured_output(llm, ClarificationResult)

    def clarify(state: ScoutState) -> dict[str, Any]:
        questions = list(state.get("clarification_questions", []))
        answers = list(state.get("clarification_answers", []))
        pending = questions[len(answers) :]
        request = state.get("hiring_request")
        round_number = state.get("clarification_rounds", 0) + 1
        max_rounds = state.get("max_clarification_rounds", DEFAULT_MAX_CLARIFICATION_ROUNDS)

        # Everything above only reads state. This is the pause point.
        reply = interrupt(
            build_interrupt_payload(state["user_request"], request, pending, round_number, max_rounds)
        )

        # ---- resumed: the code below runs once, after the human has answered ----
        new_answers = normalise_answers(reply, len(pending))
        all_answers = answers + new_answers
        updates: dict[str, Any] = {
            "clarification_answers": all_answers,
            "clarification_rounds": round_number,
        }
        notes: list[str] = []
        follow_ups: list[str] = []

        if not any(answer for answer in new_answers):
            # Nothing usable was said: keep what we have and do not ask again (that could loop).
            ambiguous, open_points = True, pending
        else:
            result: ClarificationResult = update_request.invoke(
                clarify_messages(state["user_request"], request, questions[: len(all_answers)], all_answers)
            )
            request = merge_request(request, result.hiring_request)
            notes += result.assumptions
            ambiguous = result.still_ambiguous or request is None
            if ambiguous:
                already_asked = {question.lower() for question in questions}
                follow_ups = [
                    q for q in clean_questions(result.follow_up_questions) if q.lower() not in already_asked
                ]
                if request is None and not follow_ups and FALLBACK_ROLE_QUESTION.lower() not in already_asked:
                    follow_ups = [FALLBACK_ROLE_QUESTION]
            open_points = follow_ups

        if request is not None:
            updates["hiring_request"] = request

        if ambiguous and follow_ups and round_number < max_rounds:
            updates["clarification_questions"] = questions + follow_ups  # router will loop back
        else:
            notes += describe_gaps(request)
            if ambiguous:
                updates["limitations"] = new_items(
                    state.get("limitations", []),
                    [
                        f"The request stayed ambiguous after {round_number} clarification round(s) "
                        f"(unresolved: {'; '.join(open_points) or 'details not provided'}); "
                        "proceeding with the best available interpretation."
                    ],
                )
            if request is None:
                updates["errors"] = ["Could not identify the role to search for."]

        if fresh := new_items(state.get("assumptions", []), notes):
            updates["assumptions"] = fresh
        return updates

    return clarify
