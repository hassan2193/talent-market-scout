"""Test doubles: a fake chat model and helpers. No network, no API keys.

``FakeLLM`` plays the part of ``ChatAnthropic``. It has the two methods the graph uses:

  * ``with_structured_output(schema, **kwargs)`` -> returns queued Pydantic results (intake,
    clarify, search-plan and broadening steps);
  * ``bind_tools(tools, **kwargs)`` -> returns a runnable that answers with a real
    ``AIMessage`` carrying ``tool_calls``, exactly what the fetch node reads from Claude.

The search stages have defaults (a plain plan, and a model that searches the first untried title
variant), so tests about intake or clarification need not script them.
"""

import json
from collections import deque
from collections.abc import Callable
from datetime import datetime, timezone
from itertools import count
from typing import Any

import httpx
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from talent_scout.clients.adzuna import AdzunaClient
from talent_scout.config import Settings
from talent_scout.graph import build_graph
from talent_scout.nodes.broaden_search import BroadeningDraft
from talent_scout.nodes.clarify import ClarificationResult
from talent_scout.nodes.intake import IntakeAssessment
from talent_scout.nodes.plan_search import SearchPlanDraft
from talent_scout.schemas import HiringRequest
from talent_scout.state import ScoutState, SearchPlan, new_state
from talent_scout.tools.adzuna_tool import TOOL_NAME
from tests.conftest import SEARCH_HOST, SEARCH_PATH_PATTERN

API_ID = "test-app-id-123"
API_KEY = "test-app-key-SECRET-456"
FIXED_NOW = datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc)
_TOOLS = "tools"  # the key under which bind_tools() calls are scripted and recorded


class FakeLLM:
    """Stands in for ChatAnthropic.

    A queued item is either a ready result or a callable ``messages -> result`` (for answers that
    depend on the prompt). ``repeat_last=True`` keeps returning the final item forever.
    ``calls[key]`` records the messages of every call, so tests can see what was sent.
    """

    def __init__(
        self,
        intake: Any = (),
        clarify: Any = (),
        plan: Any = None,
        broaden: Any = (),
        tools: Any = None,
        *,
        repeat_last: bool = False,
    ) -> None:
        self._queues: dict[Any, deque] = {
            IntakeAssessment: deque(intake),
            ClarificationResult: deque(clarify),
            SearchPlanDraft: deque([plan_draft()] if plan is None else plan),
            BroadeningDraft: deque(broaden),
            _TOOLS: deque([follow_plan()] if tools is None else tools),
        }
        # Unscripted search stages fall back to a default that repeats forever.
        self._repeat = {SearchPlanDraft: plan is None, _TOOLS: tools is None}
        self._repeat_last = repeat_last
        self.calls: dict[Any, list[Any]] = {key: [] for key in self._queues}
        self.structured_kwargs: dict[type, dict[str, Any]] = {}
        self.bound_tools: list[list[str]] = []
        self.bind_kwargs: list[dict[str, Any]] = []

    # --- the interface the nodes use -------------------------------------------------

    def with_structured_output(self, schema: type, **kwargs: Any) -> RunnableLambda:
        self.structured_kwargs[schema] = kwargs
        return RunnableLambda(lambda messages: self._respond(schema, messages))

    def bind_tools(self, tools: Any, **kwargs: Any) -> RunnableLambda:
        self.bound_tools.append([t.name for t in tools])
        self.bind_kwargs.append(kwargs)
        return RunnableLambda(lambda messages: self._respond(_TOOLS, messages))

    def _respond(self, key: Any, messages: Any) -> Any:
        self.calls[key].append(messages)
        queue = self._queues[key]
        if not queue:
            name = key if isinstance(key, str) else key.__name__
            raise AssertionError(f"unexpected extra {name} call")
        keep = len(queue) == 1 and (self._repeat_last or self._repeat.get(key, False))
        item = queue[0] if keep else queue.popleft()
        return item(messages) if callable(item) else item

    # --- call counters ---------------------------------------------------------------

    @property
    def intake_calls(self) -> int:
        return len(self.calls[IntakeAssessment])

    @property
    def clarify_calls(self) -> int:
        return len(self.calls[ClarificationResult])

    @property
    def plan_calls(self) -> int:
        return len(self.calls[SearchPlanDraft])

    @property
    def broaden_calls(self) -> int:
        return len(self.calls[BroadeningDraft])

    @property
    def tool_model_calls(self) -> int:
        return len(self.calls[_TOOLS])

    @property
    def tool_prompts(self) -> list[Any]:
        """The messages the model was given at each fetch attempt."""
        return self.calls[_TOOLS]


# ------------------------------------------------------- structured-output result builders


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


def plan_draft(
    variants: tuple[str, ...] | list[str] = (),
    keywords: tuple[str, ...] | list[str] = (),
    country: str | None = None,
    days: int | None = 90,
    per_page: int | None = 20,
    target: int | None = 30,
    assumptions: tuple[str, ...] | list[str] = (),
) -> SearchPlanDraft:
    return SearchPlanDraft(
        title_variants=list(variants),
        keywords=list(keywords),
        country_code=country,
        max_days_old=days,
        results_per_page=per_page,
        target_postings=target,
        assumptions=list(assumptions),
    )


def broadening(
    titles: tuple[str, ...] | list[str] = (),
    keywords: tuple[str, ...] | list[str] = (),
    assumptions: tuple[str, ...] | list[str] = (),
) -> BroadeningDraft:
    return BroadeningDraft(
        additional_title_variants=list(titles),
        additional_keywords=list(keywords),
        assumptions=list(assumptions),
    )


# ------------------------------------------------------------------- tool-calling helpers

_call_ids = count(1)


def tool_call(what: str, *, name: str = TOOL_NAME, **args: Any) -> dict[str, Any]:
    """One entry of ``AIMessage.tool_calls``, as Claude would produce it."""
    return {"name": name, "args": {"what": what, **args}, "id": f"call_{next(_call_ids)}", "type": "tool_call"}


def ai_calls(*calls: dict[str, Any], invalid: tuple[dict[str, Any], ...] = (), content: str = "") -> AIMessage:
    """An assistant message that asks for tool calls (and nothing else)."""
    return AIMessage(content=content, tool_calls=list(calls), invalid_tool_calls=list(invalid))


def invalid_call(args: str, *, name: str = TOOL_NAME, error: str = "arguments were not valid JSON") -> dict[str, Any]:
    return {"type": "invalid_tool_call", "name": name, "args": args, "id": f"bad_{next(_call_ids)}", "error": error}


def _section(messages: Any, header: str) -> Any:
    text = messages[-1].content
    start = text.index(header) + len(header)
    value, _ = json.JSONDecoder().raw_decode(text[start:].lstrip())
    return value


def plan_from_messages(messages: Any) -> dict[str, Any]:
    """The search plan JSON that the fetch prompt shows the model."""
    return _section(messages, "Search plan (JSON):")


def queries_run_from_messages(messages: Any) -> list[dict[str, Any]]:
    return _section(messages, "Queries already run (JSON):")


def follow_plan(variants: int = 1, *, page: int = 1, per_page: int | None = None) -> Callable[[Any], AIMessage]:
    """A model that does what the prompt says: searches the first ``variants`` title variants
    it has not already run, with the plan's location, country and page size."""

    def respond(messages: Any) -> AIMessage:
        plan = plan_from_messages(messages)
        done = {(q["what"] or "").lower() for q in queries_run_from_messages(messages)}
        todo = [t for t in plan["title_variants"] if t.lower() not in done][:variants]
        calls = []
        for title in todo:
            args: dict[str, Any] = {
                "page": page,
                "results_per_page": per_page or plan["results_per_page"],
                "country": plan["country"],
            }
            if "where" in plan:
                args["where"] = plan["where"]
            calls.append(tool_call(title, **args))
        return ai_calls(*calls)

    return respond


# ------------------------------------------------------------------- state and graph helpers


def make_plan(**overrides: Any) -> SearchPlan:
    plan: dict[str, Any] = {
        "title_variants": ["Data Analyst"],
        "keywords": [],
        "country": "in",
        "results_per_page": 20,
        "max_pages": 2,
        "target_postings": 30,
        "min_postings": 3,
        "where": "Bangalore",
        "max_days_old": 90,
    }
    plan.update(overrides)
    return {k: v for k, v in plan.items() if v is not None}  # type: ignore[return-value]


def search_state(**overrides: Any) -> ScoutState:
    """A state as it looks when plan_search has just run."""
    state: dict[str, Any] = dict(new_state("Data Analyst, Bangalore"))
    state["hiring_request"] = HiringRequest(role="Data Analyst", location="Bangalore")
    state["search_plan"] = make_plan()
    state.update(overrides)
    return state  # type: ignore[return-value]


def raw_posting(job_id: str, title: str = "Data Analyst", **overrides: Any) -> dict[str, Any]:
    """One result as Adzuna's API returns it."""
    job = {
        "id": job_id,
        "title": title,
        "description": "Work with SQL and dashboards.",
        "created": "2026-12-10T09:00:00Z",
        "redirect_url": f"https://www.adzuna.example/jobs/land/ad/{job_id}",
        "company": {"display_name": f"Employer {job_id}"},
        "location": {"display_name": "Bangalore, India"},
    }
    job.update(overrides)
    return job


def serve_adzuna(
    respx_mock: Any,
    results: dict[Any, list[dict[str, Any]]] | None = None,
    *,
    total: int | None = 100,
) -> Any:
    """Mock Adzuna with canned answers. ``results`` maps a ``what`` string (or a
    ``(what, page)`` pair) to the raw postings returned; anything else returns no results.
    ``total=None`` leaves ``count`` out of the response."""
    results = results or {}

    def handler(request: httpx.Request) -> httpx.Response:
        what = request.url.params.get("what", "")
        page = int(request.url.path.rsplit("/", 1)[-1])
        body: dict[str, Any] = {"results": results.get((what, page), results.get(what, []))}
        if total is not None:
            body["count"] = total
        return httpx.Response(200, json=body)

    return respx_mock.get(host=SEARCH_HOST, path__regex=SEARCH_PATH_PATTERN).mock(side_effect=handler)


def make_client(**kwargs: Any) -> AdzunaClient:
    """An Adzuna client with fake credentials, no retries and no real sleeping."""
    kwargs.setdefault("max_retries", 0)
    kwargs.setdefault("sleep", lambda seconds: None)
    return AdzunaClient(API_ID, API_KEY, **kwargs)


def build_test_graph(llm: FakeLLM, **kwargs: Any):
    """build_graph with everything injected: fake model, fake-credential client, fixed clock."""
    kwargs.setdefault("search_client", make_client())
    kwargs.setdefault("settings", Settings.from_env({}))
    kwargs.setdefault("min_postings", 3)
    kwargs.setdefault("clock", lambda: FIXED_NOW)
    return build_graph(llm, **kwargs)


CLEAR = assessment("Data Analyst", location="Bangalore")

DISCIPLINE_Q = "Which engineering discipline do you need (for example software, civil, electrical)?"
LOCATION_Q = "Do you mean a specific city in Texas, or the whole state?"
AMBIGUOUS = assessment(
    "Engineer", location="Texas", specific=False, questions=[DISCIPLINE_Q, LOCATION_Q]
)
