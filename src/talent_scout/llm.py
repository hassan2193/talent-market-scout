"""Language-model construction, and the minimal interfaces the nodes need from an LLM.

Nodes depend on the Protocols below, not on any vendor class, so tests can inject a fake and the
provider can be switched with ``LLM_PROVIDER`` (``google`` or ``anthropic``). Nothing here runs at
import time: credentials are checked only in ``build_chat_model``, which is called when a graph is
built without an injected LLM, and each vendor's package is imported only when that vendor is chosen.
"""

from collections.abc import Sequence
from typing import Any, Protocol

from langchain_core.runnables import Runnable
from pydantic import BaseModel

from talent_scout.config import ConfigError, Settings

# Every provider is asked for structured output the same way: the native JSON-schema method.
# (Claude Sonnet 5.5 cannot be forced to call a tool, which the default method needs; Gemini's
# json_schema method is its documented default.)
STRUCTURED_OUTPUT_METHOD = "json_schema"

# A skill-extraction batch answers with a skill list per posting, which is far longer than the
# intake or planning answers. A small cap would cut the JSON off mid-way and fail the batch.
MAX_OUTPUT_TOKENS = 8192  # Anthropic

# Gemini counts its thinking tokens against the output limit, and gemini-3.8-flash cannot switch
# thinking off, so it gets a larger budget (the model's own limit is 65,536).
GOOGLE_MAX_OUTPUT_TOKENS = 16384
# The request timeout is a setting (GEMINI_TIMEOUT_SECONDS, default 180s): the library's own default is
# no timeout at all. langchain-google-genai turns `timeout` (seconds) into the SDK's per-request
# HttpOptions.timeout (milliseconds), which the SDK also sends as the x-server-timeout header.
#
# `max_retries` is passed to the SDK as HttpRetryOptions(attempts=N), and ATTEMPTS COUNT THE FIRST
# REQUEST: 3 means at most 3 HTTP requests (1 try + 2 retries); 0 and 1 both mean a single request.
# The library's own default is 6, which can stall a CLI for many minutes on a 429.
GOOGLE_MAX_RETRIES = 3


class StructuredOutputLLM(Protocol):
    """Anything that can return a runnable producing instances of a Pydantic schema."""

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Runnable[Any, Any]: ...


class ToolCallingLLM(Protocol):
    """Anything that can bind LangChain tools and then answer with ``AIMessage.tool_calls``."""

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> Runnable[Any, Any]: ...


class ChatLLM(StructuredOutputLLM, ToolCallingLLM, Protocol):
    """What the whole graph needs: the Gemini and Claude clients satisfy it, and so does the test fake."""


def structured_output(llm: StructuredOutputLLM, schema: type[BaseModel]) -> Runnable[Any, Any]:
    """The one place that decides how every node asks for structured output."""
    return llm.with_structured_output(schema, method=STRUCTURED_OUTPUT_METHOD)


def _missing_package(settings: Settings, package: str, install: str, error: ImportError) -> ConfigError:
    return ConfigError(
        f"LLM_PROVIDER={settings.llm_provider} needs the '{package}' package, which is not installed "
        f"({error}). Install it with: {install}"
    )


def build_google_model(settings: Settings) -> ChatLLM:
    """The Gemini client. Constructing it makes no network call."""
    try:
        from talent_scout.gemini import GeminiChat
    except ImportError as exc:
        raise _missing_package(settings, "langchain-google-genai", "pip install langchain-google-genai", exc) from exc

    options: dict[str, Any] = {
        "model": settings.google_model,
        "google_api_key": settings.google_api_key,
        "max_output_tokens": GOOGLE_MAX_OUTPUT_TOKENS,
        "timeout": settings.gemini_timeout_seconds,
        "max_retries": GOOGLE_MAX_RETRIES,
    }
    if settings.google_thinking_level != "off":
        options["thinking_level"] = settings.google_thinking_level
    return GeminiChat(**options)


def build_anthropic_model(settings: Settings) -> ChatLLM:
    """The Claude client (optional extra). Constructing it makes no network call."""
    try:
        from langchain_anthropic import ChatAnthropic
    except ImportError as exc:
        raise _missing_package(settings, "langchain-anthropic", 'pip install "talent-scout[anthropic]"', exc) from exc

    return ChatAnthropic(
        model=settings.anthropic_model,
        api_key=settings.anthropic_api_key,
        max_tokens=MAX_OUTPUT_TOKENS,
    )


def build_chat_model(settings: Settings) -> ChatLLM:
    """Create the language-model client for ``settings.llm_provider``.

    Raises ConfigError if that provider's API key is missing (and only that provider's key is
    required) or its package is not installed.
    """
    settings.require_llm()
    if settings.llm_provider == "google":
        return build_google_model(settings)
    return build_anthropic_model(settings)
