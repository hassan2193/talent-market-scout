"""StateGraph construction: nodes, edges, routing, checkpointer and interrupts.

    START -> intake --ask--> clarify --ask_again--> clarify ...
               |                |
              plan             plan          (stop: no hiring request could be formed -> END)
               v                v
            plan_search <-------+
               v
            fetch_jobs <---------------------------+
               v                                    |
         route_after_fetch --broaden--> broaden_search
               |
        enough / exhausted      (both continue with whatever postings were collected)
               v
            analyze --> brief --> END
"""

from collections.abc import Callable
from datetime import datetime
from enum import Enum
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel

from talent_scout import schemas
from talent_scout.clients.adzuna import AdzunaClient
from talent_scout.config import Settings, get_settings
from talent_scout.llm import ChatLLM, build_chat_model
from talent_scout.nodes.analyze import DEFAULT_SKILL_BATCH_SIZE, make_analyze_node
from talent_scout.nodes.brief import make_brief_node
from talent_scout.nodes.broaden_search import make_broaden_search_node
from talent_scout.nodes.clarify import make_clarify_node
from talent_scout.nodes.fetch_jobs import (
    MAX_TOOL_CALLS_PER_ATTEMPT,
    enough_postings,
    make_fetch_jobs_node,
    retries_remaining,
)
from talent_scout.nodes.intake import make_intake_node
from talent_scout.nodes.plan_search import DEFAULT_MIN_POSTINGS, make_plan_search_node
from talent_scout.state import DEFAULT_MAX_CLARIFICATION_ROUNDS, ScoutState
from talent_scout.tools.adzuna_tool import make_adzuna_search_tool

# ------------------------------------------------------------------------------ routing


def has_pending_questions(state: ScoutState) -> bool:
    """True while some clarification question has no answer yet."""
    return len(state.get("clarification_questions", [])) > len(state.get("clarification_answers", []))


def _should_ask(state: ScoutState) -> bool:
    rounds = state.get("clarification_rounds", 0)
    cap = state.get("max_clarification_rounds", DEFAULT_MAX_CLARIFICATION_ROUNDS)
    return has_pending_questions(state) and rounds < cap


def _next_after_understanding(state: ScoutState) -> str:
    """Once clarification is over: plan the search if we have a request, otherwise stop."""
    return "plan" if state.get("hiring_request") is not None else "stop"


def route_after_intake(state: ScoutState) -> str:
    """'ask' -> clarify (more detail needed, rounds remain); 'plan' -> plan_search; 'stop' -> END."""
    return "ask" if _should_ask(state) else _next_after_understanding(state)


def route_after_clarify(state: ScoutState) -> str:
    """'ask_again' -> another round; 'plan' -> plan_search; 'stop' -> END (role never identified)."""
    return "ask_again" if _should_ask(state) else _next_after_understanding(state)


def route_after_fetch(state: ScoutState) -> str:
    """The two questions after every fetch.

    enough_postings?     yes -> 'enough'  (go on to analysis)
    retries_remaining?   yes -> 'broaden' (widen the plan, then fetch again; never once the run's
                                  Adzuna request budget is spent: fetch_jobs flags that in the state)
                         no  -> 'exhausted' (go on to analysis with what we have; fetch_jobs has
                                already recorded the shortfall as a limitation)
    """
    if enough_postings(state):
        return "enough"
    return "broaden" if retries_remaining(state) else "exhausted"


# --------------------------------------------------------------------------- checkpointing


def checkpoint_serializer() -> JsonPlusSerializer:
    """Serializer that is allowed to restore our own models (and nothing else custom).

    Checkpoints store state as bytes. LangGraph warns that restoring a type it was not told
    about "will be blocked in a future version", so every model and enum defined in
    ``talent_scout.schemas`` is registered here, derived automatically so new models are covered.
    """
    allowed = [
        (cls.__module__, cls.__name__)
        for cls in vars(schemas).values()
        if isinstance(cls, type)
        and issubclass(cls, (BaseModel, Enum))
        and cls.__module__ == schemas.__name__
        and not cls.__name__.startswith("_")
    ]
    return JsonPlusSerializer(allowed_msgpack_modules=allowed)


# ------------------------------------------------------------------------------- the graph


def build_graph(
    llm: ChatLLM | None = None,
    *,
    search_client: AdzunaClient | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    settings: Settings | None = None,
    min_postings: int = DEFAULT_MIN_POSTINGS,
    max_tool_calls: int = MAX_TOOL_CALLS_PER_ATTEMPT,
    skill_batch_size: int = DEFAULT_SKILL_BATCH_SIZE,
    clock: Callable[[], datetime] | None = None,
) -> CompiledStateGraph:
    """Assemble and compile the graph. Every external dependency can be injected.

    llm:           anything with ``with_structured_output`` and ``bind_tools`` (tests pass a fake).
                   When omitted, Claude is built from settings and needs ANTHROPIC_API_KEY.
    search_client: the AdzunaClient behind the search tool. When omitted, one is built from
                   settings and needs ADZUNA_APP_ID / ADZUNA_APP_KEY.
    checkpointer:  where paused runs are stored. Defaults to in-memory. ``interrupt()`` needs one.
    settings:      supplies the default Adzuna market and any client built here.
    min_postings:  unique relevant postings needed before the search counts as sufficient.
    max_tool_calls: search calls the model may make per fetch attempt.
    skill_batch_size: postings per skill-extraction request (1 to 200; smaller is safer).
    clock:         "now" for the recency window and recency bands (tests inject a fixed time).
    """
    settings = settings if settings is not None else get_settings()
    if llm is None:
        llm = build_chat_model(settings)
    if search_client is None:
        search_client = AdzunaClient.from_settings(settings)
    search_tool = make_adzuna_search_tool(search_client)

    fetch_kwargs: dict[str, Any] = {"max_tool_calls": max_tool_calls}
    analyze_kwargs: dict[str, Any] = {"batch_size": skill_batch_size}
    if clock is not None:
        fetch_kwargs["clock"] = clock
        analyze_kwargs["clock"] = clock

    graph = StateGraph(ScoutState)
    graph.add_node("intake", make_intake_node(llm))
    graph.add_node("clarify", make_clarify_node(llm))
    graph.add_node(
        "plan_search",
        make_plan_search_node(llm, default_country=settings.adzuna_country, min_postings=min_postings),
    )
    graph.add_node("fetch_jobs", make_fetch_jobs_node(llm, search_tool, **fetch_kwargs))
    graph.add_node("broaden_search", make_broaden_search_node(llm))
    graph.add_node("analyze", make_analyze_node(llm, **analyze_kwargs))
    graph.add_node("brief", make_brief_node(llm))

    graph.add_edge(START, "intake")
    graph.add_conditional_edges(
        "intake", route_after_intake, {"ask": "clarify", "plan": "plan_search", "stop": END}
    )
    graph.add_conditional_edges(
        "clarify",
        route_after_clarify,
        {"ask_again": "clarify", "plan": "plan_search", "stop": END},
    )
    graph.add_edge("plan_search", "fetch_jobs")
    graph.add_conditional_edges(
        "fetch_jobs",
        route_after_fetch,
        {"enough": "analyze", "broaden": "broaden_search", "exhausted": "analyze"},
    )
    graph.add_edge("broaden_search", "fetch_jobs")
    graph.add_edge("analyze", "brief")
    graph.add_edge("brief", END)

    if checkpointer is None:
        checkpointer = InMemorySaver(serde=checkpoint_serializer())
    return graph.compile(checkpointer=checkpointer)


# ---- helpers for whoever drives the graph (tests now, the CLI later) ----


def thread_config(thread_id: str) -> dict[str, Any]:
    """The config that ties a run to its checkpoint. Use the SAME one to start and to resume."""
    return {"configurable": {"thread_id": thread_id}}


def interrupt_payload(result: dict[str, Any]) -> dict[str, Any] | None:
    """The clarification payload if ``invoke`` stopped at an interrupt, else None."""
    interrupts = result.get("__interrupt__")
    return interrupts[0].value if interrupts else None
