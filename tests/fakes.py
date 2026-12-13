"""Test doubles: a fake LLM that returns queued, pre-built Pydantic results. No network, no keys."""

from collections import deque
from typing import Any

from langchain_core.runnables import RunnableLambda

from talent_scout.nodes.clarify import ClarificationResult
from talent_scout.nodes.intake import IntakeAssessment
from talent_scout.schemas import HiringRequest


class FakeLLM:
    """Stands in for ChatAnthropic. ``with_structured_output(schema)`` returns a runnable that
    pops the next queued response for that schema.

    A queued item is either a ready result or a callable ``messages -> result`` (for responses
    that depend on the prompt). ``repeat_last=True`` keeps returning the final item forever.
    ``calls[schema]`` records the messages of every call, so tests can see what was sent.
    """

    def __init__(self, intake: Any = (), clarify: Any = (), *, repeat_last: bool = False) -> None:
        self._queues = {IntakeAssessment: deque(intake), ClarificationResult: deque(clarify)}
        self._repeat_last = repeat_last
        self.calls: dict[type, list[Any]] = {IntakeAssessment: [], ClarificationResult: []}

    def with_structured_output(self, schema: type, **kwargs: Any) -> RunnableLambda:
        return RunnableLambda(lambda messages: self._respond(schema, messages))

    def _respond(self, schema: type, messages: Any) -> Any:
        self.calls[schema].append(messages)
        queue = self._queues[schema]
        if not queue:
            raise AssertionError(f"unexpected extra {schema.__name__} call")
        item = queue[0] if (self._repeat_last and len(queue) == 1) else queue.popleft()
        return item(messages) if callable(item) else item

    @property
    def intake_calls(self) -> int:
        return len(self.calls[IntakeAssessment])

    @property
    def clarify_calls(self) -> int:
        return len(self.calls[ClarificationResult])


def assessment(
    role: str | None = None,
    *,
    specific: bool = True,
    questions: tuple[str, ...] | list[str] = (),
    assumptions: tuple[str, ...] | list[str] = (),
    **fields: Any,
) -> IntakeAssessment:
    request = HiringRequest(role=role, **fields) if role else None
    return IntakeAssessment(
        hiring_request=request,
        is_specific_enough=specific,
        clarification_questions=list(questions),
        assumptions=list(assumptions),
    )


def clarification(
    role: str | None = None,
    *,
    ambiguous: bool = False,
    follow_ups: tuple[str, ...] | list[str] = (),
    assumptions: tuple[str, ...] | list[str] = (),
    **fields: Any,
) -> ClarificationResult:
    request = HiringRequest(role=role, **fields) if role else None
    return ClarificationResult(
        hiring_request=request,
        still_ambiguous=ambiguous,
        follow_up_questions=list(follow_ups),
        assumptions=list(assumptions),
    )


CLEAR = assessment("Data Analyst", location="Bangalore")

DISCIPLINE_Q = "Which engineering discipline do you need (for example software, civil, electrical)?"
LOCATION_Q = "Do you mean a specific city in Texas, or the whole state?"
AMBIGUOUS = assessment(
    "Engineer", location="Texas", specific=False, questions=[DISCIPLINE_Q, LOCATION_Q]
)
