"""Gemini through LangChain, with structured-output schemas trimmed to what Google documents.

Why this module exists. ``ChatGoogleGenerativeAI.with_structured_output(..., method="json_schema")``
works and returns our Pydantic objects, but it sends the Pydantic JSON schema to Google exactly as
Pydantic wrote it: with ``$ref``/``$defs``, ``pattern``, ``default`` and so on. Google's structured-
output documentation lists the keywords it supports and says nothing about several of those. (Anthropic's
SDK trims such keywords for us; this library does not.) Rather than depend on how the server treats
unlisted keywords, ``GeminiChat`` sends only the documented subset:

  * every ``$ref`` is replaced by the definition it points to (no ``$defs`` are sent);
  * only these keywords are kept: type, enum, format, properties, required, items, prefixItems,
    minItems, maxItems, minimum, maximum, additionalProperties, anyOf, title, description;
  * property NAMES are never touched, even a field that happens to be called "pattern" or "default".

Nothing is lost: every rule that was dropped (patterns, lengths, defaults) is still enforced by
Pydantic when the reply is parsed into the model.

Tool calling needs no such help: the library already converts tool schemas into Gemini function
declarations and drops the keywords Gemini does not accept.
"""

from typing import Any

from langchain_core.runnables import Runnable, RunnableLambda
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel

# The keywords Google's structured-output page lists as supported. Everything else is dropped.
SUPPORTED_KEYWORDS = frozenset(
    {
        "type", "enum", "format", "properties", "required", "items", "prefixItems",
        "minItems", "maxItems", "minimum", "maximum", "additionalProperties", "anyOf",
        "title", "description",
    }
)  # fmt: skip

_MAX_REF_DEPTH = 20  # our schemas are not recursive; this only stops a malformed one looping


def _resolve(ref: str, definitions: dict[str, Any]) -> dict[str, Any]:
    name = ref.rsplit("/", 1)[-1]
    if name not in definitions:
        raise ValueError(f"unresolvable schema reference {ref!r}")
    return definitions[name]


def _inline(node: Any, definitions: dict[str, Any], depth: int = 0) -> Any:
    """Copy of ``node`` with every {"$ref": ...} replaced by its definition."""
    if depth > _MAX_REF_DEPTH:
        raise ValueError("schema references nest too deeply (recursive schemas are not supported)")
    if isinstance(node, list):
        return [_inline(item, definitions, depth) for item in node]
    if not isinstance(node, dict):
        return node
    if "$ref" in node:
        target = _inline(_resolve(node["$ref"], definitions), definitions, depth + 1)
        extras = {k: _inline(v, definitions, depth) for k, v in node.items() if k != "$ref"}
        return {**target, **extras}  # siblings of $ref (a field's own description) win
    return {key: _inline(value, definitions, depth) for key, value in node.items()}


def _keep_supported(node: Any) -> Any:
    """Drop every keyword outside SUPPORTED_KEYWORDS, descending only into schema positions."""
    if not isinstance(node, dict):
        return node
    cleaned: dict[str, Any] = {}
    for key, value in node.items():
        if key not in SUPPORTED_KEYWORDS:
            continue
        if key == "properties" and isinstance(value, dict):
            cleaned[key] = {name: _keep_supported(sub) for name, sub in value.items()}  # names kept as-is
        elif key in ("anyOf", "prefixItems") and isinstance(value, list):
            cleaned[key] = [_keep_supported(sub) for sub in value]
        elif key in ("items", "additionalProperties") and isinstance(value, dict):
            cleaned[key] = _keep_supported(value)
        else:
            cleaned[key] = value  # enum values, "required" names, type, descriptions...
    return cleaned


def gemini_json_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """The schema as it is sent to Gemini: refs inlined, only documented keywords kept."""
    definitions = schema.get("$defs") or schema.get("definitions") or {}
    return _keep_supported(_inline({k: v for k, v in schema.items() if k not in ("$defs", "definitions")}, definitions))


class GeminiChat(ChatGoogleGenerativeAI):
    """ChatGoogleGenerativeAI whose structured output sends a trimmed schema (see module docstring)."""

    def with_structured_output(  # type: ignore[override]
        self,
        schema: dict | type,
        method: str | None = "json_schema",
        *,
        include_raw: bool = False,
        **kwargs: Any,
    ) -> Runnable[Any, Any]:
        if method == "json_schema" and not include_raw and isinstance(schema, type) and issubclass(schema, BaseModel):
            trimmed = gemini_json_schema(schema.model_json_schema())
            # Still the library's own json_schema path; it hands back the parsed JSON as a dict,
            # which Pydantic then validates (so every dropped constraint is enforced here).
            inner = super().with_structured_output(trimmed, method="json_schema", **kwargs)
            return inner | RunnableLambda(schema.model_validate)
        return super().with_structured_output(schema, method, include_raw=include_raw, **kwargs)  # type: ignore[arg-type]
