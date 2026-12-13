"""Claude model construction, and the minimal interfaces the nodes need from an LLM.

Nodes depend on the Protocols below, not on ``ChatAnthropic``, so tests can inject a fake.
Nothing here runs at import time: credentials are checked only in ``build_chat_model``,
which is called when a graph is built without an injected LLM.
"""

from collections.abc import Sequence
from typing import Any, Protocol

from langchain_anthropic import ChatAnthropic
from langchain_core.runnables import Runnable
from pydantic import BaseModel

from talent_scout.config import Settings

# ChatAnthropic's default structured-output method is forced tool calling. The default model
# (Claude Sonnet 5.5) does not support forced tool choice, so that default warns and can raise
# when the model skips the tool. Anthropic's native JSON-schema output is the supported path.
STRUCTURED_OUTPUT_METHOD = "json_schema"

# A skill-extraction batch answers with a skill list per posting, which is far longer than the
# intake or planning answers. A small cap would cut the JSON off mid-way and fail the batch.
MAX_OUTPUT_TOKENS = 8192


class StructuredOutputLLM(Protocol):
    """Anything that can return a runnable producing instances of a Pydantic schema."""

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Runnable[Any, Any]: ...


class ToolCallingLLM(Protocol):
    """Anything that can bind LangChain tools and then answer with ``AIMessage.tool_calls``."""

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> Runnable[Any, Any]: ...


class ChatLLM(StructuredOutputLLM, ToolCallingLLM, Protocol):
    """What the whole graph needs: ``ChatAnthropic`` satisfies it, and so does the test fake."""


def structured_output(llm: StructuredOutputLLM, schema: type[BaseModel]) -> Runnable[Any, Any]:
    """The one place that decides how every node asks for structured output."""
    return llm.with_structured_output(schema, method=STRUCTURED_OUTPUT_METHOD)


def build_chat_model(settings: Settings) -> ChatAnthropic:
    """Create the Claude client. Raises ConfigError if ANTHROPIC_API_KEY is missing.

    Constructing the client makes no network call.
    """
    settings.require_anthropic()
    return ChatAnthropic(
        model=settings.anthropic_model,
        api_key=settings.anthropic_api_key,
        max_tokens=MAX_OUTPUT_TOKENS,
    )
