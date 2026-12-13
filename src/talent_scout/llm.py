"""Claude model construction, and the minimal interface the nodes need from an LLM.

Nodes depend on ``StructuredOutputLLM``, not on ``ChatAnthropic``, so tests can inject a
fake. Nothing here runs at import time: credentials are checked only in
``build_chat_model``, which is called when a graph is built without an injected LLM.
"""

from typing import Any, Protocol

from langchain_anthropic import ChatAnthropic
from langchain_core.runnables import Runnable

from talent_scout.config import Settings


class StructuredOutputLLM(Protocol):
    """Anything that can return a runnable producing instances of a Pydantic schema.

    ``ChatAnthropic`` satisfies this; so does the fake used in tests.
    """

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Runnable[Any, Any]: ...


def build_chat_model(settings: Settings) -> ChatAnthropic:
    """Create the Claude client. Raises ConfigError if ANTHROPIC_API_KEY is missing.

    Constructing the client makes no network call.
    """
    settings.require_anthropic()
    return ChatAnthropic(
        model=settings.anthropic_model,
        api_key=settings.anthropic_api_key,
        max_tokens=1024,
    )
