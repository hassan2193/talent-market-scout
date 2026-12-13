"""StateGraph construction: nodes, edges, routing, checkpointer and interrupts.

    START -> intake --(ask)--> clarify --(ask_again)--> clarify ...
                 \\                  \\
                  (skip)             (done)
                    v                  v
                   END                END

Both exits currently end the run. Search planning and fetching will attach there next.
"""

from enum import Enum
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel

from talent_scout import schemas
from talent_scout.config import Settings, get_settings
from talent_scout.llm import StructuredOutputLLM, build_chat_model
from talent_scout.nodes.clarify import make_clarify_node
from talent_scout.nodes.intake import make_intake_node
from talent_scout.state import DEFAULT_MAX_CLARIFICATION_ROUNDS, ScoutState


def has_pending_questions(state: ScoutState) -> bool:
    """True while some clarification question has no answer yet."""
    return len(state.get("clarification_questions", [])) > len(state.get("clarification_answers", []))


def _should_ask(state: ScoutState) -> bool:
    rounds = state.get("clarification_rounds", 0)
    cap = state.get("max_clarification_rounds", DEFAULT_MAX_CLARIFICATION_ROUNDS)
    return has_pending_questions(state) and rounds < cap


def route_after_intake(state: ScoutState) -> str:
    """'ask' -> go to clarify (the request needs more detail and rounds remain); 'skip' -> end."""
    return "ask" if _should_ask(state) else "skip"


def route_after_clarify(state: ScoutState) -> str:
    """'ask_again' -> another round (still ambiguous, follow-ups queued, rounds remain); 'done' -> end."""
    return "ask_again" if _should_ask(state) else "done"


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


def build_graph(
    llm: StructuredOutputLLM | None = None,
    *,
    checkpointer: BaseCheckpointSaver | None = None,
    settings: Settings | None = None,
) -> CompiledStateGraph:
    """Assemble and compile the graph.

    llm:          anything with ``with_structured_output`` (tests pass a fake). When omitted,
                  Claude is built from settings, which requires ANTHROPIC_API_KEY.
    checkpointer: where paused runs are stored. Defaults to in-memory. ``interrupt()`` needs one.
    settings:     used only to build Claude when ``llm`` is omitted.
    """
    if llm is None:
        llm = build_chat_model(settings or get_settings())

    graph = StateGraph(ScoutState)
    graph.add_node("intake", make_intake_node(llm))
    graph.add_node("clarify", make_clarify_node(llm))

    graph.add_edge(START, "intake")
    graph.add_conditional_edges("intake", route_after_intake, {"ask": "clarify", "skip": END})
    graph.add_conditional_edges("clarify", route_after_clarify, {"ask_again": "clarify", "done": END})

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
