"""Provider independence: Google Gemini (the default) and Anthropic Claude.

The Gemini tests drive the REAL ``GeminiChat`` / ``ChatGoogleGenerativeAI`` classes against a mocked
Google endpoint. That needs two things, both set up by the ``gemini_api`` fixture: the SDK is told to
use plain httpx (its default is the httpx2 fork, which respx cannot see), and respx answers every
request. The suite also blocks real sockets, so a request that is not mocked fails instead of leaving
the machine. Every key below is made up.
"""

import io
import json
import re
import socket
import sys
import tomllib
from datetime import datetime, timezone
from pathlib import Path

import anthropic
import httpx
import pytest
from google.genai import errors as genai_errors
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai import chat_models as gen
from pydantic import ValidationError

import cli
from talent_scout.config import (
    DEFAULT_GOOGLE_MODEL,
    DEFAULT_PROVIDER,
    ENV_VARS,
    ConfigError,
    Settings,
)
from talent_scout.gemini import SUPPORTED_KEYWORDS, GeminiChat, gemini_json_schema
from talent_scout.llm import STRUCTURED_OUTPUT_METHOD, build_chat_model, structured_output
from talent_scout.nodes.analyze import SkillExtraction
from talent_scout.nodes.brief import BriefDraft
from talent_scout.nodes.broaden_search import BroadeningDraft
from talent_scout.nodes.clarify import ClarificationResult
from talent_scout.nodes.fetch_jobs import make_fetch_jobs_node
from talent_scout.nodes.intake import IntakeAssessment
from talent_scout.nodes.plan_search import SearchPlanDraft
from talent_scout.schemas import HiringRequest, MarketBrief
from talent_scout.tools.adzuna_tool import TOOL_NAME, make_adzuna_search_tool
from tests.fakes import (
    API_ID,
    API_KEY,
    CLEAR,
    FIXED_NOW,
    FakeLLM,
    build_test_graph,
    make_client,
    make_plan,
    raw_posting,
    search_state,
    serve_adzuna,
)
from tests.test_cli import Keyboard, make_settings, raising  # the CLI test helpers

ROOT = Path(__file__).resolve().parents[1]
GOOGLE_KEY = "fake-google-api-key-FAKEFAKEFAKE-0123"
ANTHROPIC_KEY = "sk-ant-api03-FAKEFAKEFAKEFAKEFAKEFAKE"
GOOGLE_HOST = "generativelanguage.googleapis.com"

LLM_SCHEMAS = [IntakeAssessment, ClarificationResult, SearchPlanDraft, BroadeningDraft, SkillExtraction, BriefDraft]


def google_settings(**extra) -> Settings:
    return Settings.from_env({"GOOGLE_API_KEY": GOOGLE_KEY, **extra})


# ============================================================ fixtures and Gemini wire helpers


def reply(parts):
    """A minimal generateContent response."""
    return httpx.Response(
        200,
        json={
            "candidates": [{"content": {"role": "model", "parts": parts}, "finishReason": "STOP", "index": 0}],
            "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5, "totalTokenCount": 15},
            "modelVersion": "gemini-3.8-flash",
        },
    )


def text_reply(payload) -> object:
    return reply([{"text": payload if isinstance(payload, str) else json.dumps(payload)}])


def call_reply(*calls: tuple[str, dict]) -> object:
    return reply([{"functionCall": {"name": name, "args": args}} for name, args in calls])


@pytest.fixture
def gemini_api(monkeypatch, respx_mock):
    """The Google endpoint, mocked. Returns the respx route; set ``route.mock(...)`` per test."""
    monkeypatch.setenv("GOOGLE_GENAI_HTTP_CLIENT", "httpx")
    return respx_mock.route(host=GOOGLE_HOST).mock(return_value=text_reply("ok"))


def sent_body(route) -> dict:
    return json.loads(route.calls.last.request.content)


def schema_positions(node, keywords=None):
    """Every keyword used in a schema, descending only into schema positions (never property names)."""
    keywords = set() if keywords is None else keywords
    if isinstance(node, dict):
        keywords.update(node)
        for name in ("properties",):
            for sub in (node.get(name) or {}).values():
                schema_positions(sub, keywords)
        for sub in node.get("anyOf") or []:
            schema_positions(sub, keywords)
        for name in ("items", "additionalProperties"):
            schema_positions(node.get(name), keywords)
    return keywords


# ================================================================= provider selection (config)


def test_google_is_the_default_provider_with_a_verified_model():
    s = Settings.from_env({})
    assert s.llm_provider == DEFAULT_PROVIDER == "google"
    assert s.google_model == DEFAULT_GOOGLE_MODEL == "gemini-3.8-flash"  # not the deprecated gemini-2.5-* IDs
    assert (s.llm_label, s.llm_model) == ("Google (Gemini)", "gemini-3.8-flash")
    assert s.google_thinking_level == "low" and s.google_api_key is None


@pytest.mark.parametrize("raw, expected", [("google", "google"), ("GOOGLE", "google"), (" Anthropic ", "anthropic"), ("anthropic", "anthropic")])
def test_the_provider_is_case_and_space_insensitive(raw, expected):
    assert Settings.from_env({"LLM_PROVIDER": raw}).llm_provider == expected


@pytest.mark.parametrize("bad", ["openai", "gpt", "gemini", "claude", "google,anthropic"])
def test_an_unknown_provider_is_a_clear_configuration_error(bad):
    with pytest.raises(ConfigError) as exc:
        Settings.from_env({"LLM_PROVIDER": bad})
    assert "LLM_PROVIDER" in str(exc.value) and "'google'" in str(exc.value) and "'anthropic'" in str(exc.value)


def test_each_provider_reports_its_own_model_and_label():
    s = Settings.from_env({"LLM_PROVIDER": "anthropic", "ANTHROPIC_MODEL": "claude-x", "GOOGLE_MODEL": "gemini-x"})
    assert (s.llm_label, s.llm_model) == ("Anthropic (Claude)", "claude-x")
    s = Settings.from_env({"LLM_PROVIDER": "google", "ANTHROPIC_MODEL": "claude-x", "GOOGLE_MODEL": "gemini-x"})
    assert (s.llm_label, s.llm_model) == ("Google (Gemini)", "gemini-x")


def test_google_settings_are_read_from_the_environment():
    s = Settings.from_env({"GOOGLE_API_KEY": " key-123456 ", "GOOGLE_MODEL": "gemini-3.6-flash", "GOOGLE_THINKING_LEVEL": " HIGH "})
    assert s.google_api_key.get_secret_value() == "key-123456"
    assert (s.google_model, s.google_thinking_level) == ("gemini-3.6-flash", "high")


@pytest.mark.parametrize("level", ["low", "medium", "high", "off"])
def test_thinking_levels_that_are_accepted(level):
    assert Settings.from_env({"GOOGLE_THINKING_LEVEL": level}).google_thinking_level == level


@pytest.mark.parametrize("bad", ["minimal", "max", "5"])  # 'minimal' is an error on gemini-3.8-flash, so it is refused up front
def test_thinking_levels_that_are_refused(bad):
    with pytest.raises(ConfigError, match="GOOGLE_THINKING_LEVEL"):
        Settings.from_env({"GOOGLE_THINKING_LEVEL": bad})


def test_the_google_key_is_a_secret_and_a_placeholder_is_not_a_key():
    s = google_settings()
    assert GOOGLE_KEY not in repr(s) and GOOGLE_KEY not in str(s) and GOOGLE_KEY not in s.model_dump_json()
    assert Settings.from_env({"GOOGLE_API_KEY": "your-google-api-key-here"}).google_api_key is None


# =========================================================== credentials per provider


def test_google_mode_needs_the_google_key_and_never_the_anthropic_one():
    s = Settings.from_env({"ADZUNA_APP_ID": "x", "ADZUNA_APP_KEY": "y"})
    with pytest.raises(ConfigError) as exc:
        s.require_llm()
    assert "GOOGLE_API_KEY" in str(exc.value) and "ANTHROPIC" not in str(exc.value)
    Settings.from_env({"GOOGLE_API_KEY": GOOGLE_KEY, "ADZUNA_APP_ID": "x", "ADZUNA_APP_KEY": "y"}).require_all()  # no Anthropic key: fine


def test_anthropic_mode_needs_the_anthropic_key_and_never_the_google_one():
    s = Settings.from_env({"LLM_PROVIDER": "anthropic", "GOOGLE_API_KEY": GOOGLE_KEY})  # a Google key does not help
    with pytest.raises(ConfigError) as exc:
        s.require_llm()
    assert "ANTHROPIC_API_KEY" in str(exc.value) and "GOOGLE" not in str(exc.value)
    Settings.from_env({"LLM_PROVIDER": "anthropic", "ANTHROPIC_API_KEY": ANTHROPIC_KEY, "ADZUNA_APP_ID": "x", "ADZUNA_APP_KEY": "y"}).require_all()


@pytest.mark.parametrize(
    "provider, key_name, label",
    [("google", "GOOGLE_API_KEY", "Google (Gemini) and Adzuna"), ("anthropic", "ANTHROPIC_API_KEY", "Anthropic (Claude) and Adzuna")],
)
def test_require_all_lists_the_chosen_providers_key_and_the_adzuna_credentials(provider, key_name, label):
    with pytest.raises(ConfigError) as exc:
        Settings.from_env({"LLM_PROVIDER": provider}).require_all()
    message = str(exc.value)
    assert f"Missing configuration for {label}: {key_name}, ADZUNA_APP_ID, ADZUNA_APP_KEY" in message


def test_adzuna_credentials_are_still_required_with_a_valid_google_key():
    with pytest.raises(ConfigError) as exc:
        google_settings().require_all()
    assert "ADZUNA_APP_ID, ADZUNA_APP_KEY" in str(exc.value) and "GOOGLE_API_KEY" not in str(exc.value)
    google_settings().require_google()  # the individual checks still work
    with pytest.raises(ConfigError, match="ANTHROPIC_API_KEY"):
        google_settings().require_anthropic()


def test_the_cli_validates_only_the_chosen_providers_credentials(tmp_path):
    def run(env):
        err = io.StringIO()
        code = cli.main(["x"], input_fn=lambda p: "", stdout=io.StringIO(), stderr=err, settings=Settings.from_env({"OUTPUT_DIR": str(tmp_path), **env}))
        return code, err.getvalue()

    code, err = run({})
    assert code == 2 and "GOOGLE_API_KEY" in err and "ANTHROPIC_API_KEY" not in err
    code, err = run({"LLM_PROVIDER": "anthropic"})
    assert code == 2 and "ANTHROPIC_API_KEY" in err and "GOOGLE_API_KEY" not in err
    code, err = run({"GOOGLE_API_KEY": GOOGLE_KEY})  # Google key present, Adzuna missing
    assert code == 2 and "ADZUNA_APP_ID" in err and "GOOGLE_API_KEY" not in err and "ANTHROPIC" not in err


# ============================================================== building the client (llm.py)


def test_google_mode_builds_the_gemini_client_with_the_intended_settings():
    model = build_chat_model(google_settings(GOOGLE_MODEL="gemini-3.6-flash", GOOGLE_THINKING_LEVEL="medium"))
    assert isinstance(model, GeminiChat) and isinstance(model, ChatGoogleGenerativeAI)
    assert model.model == "gemini-3.6-flash"
    assert model.max_output_tokens == 16384  # room for thinking tokens, which share the output budget
    assert model.timeout == 120.0 and model.max_retries == 3  # bounded, unlike the library defaults (none / 6)
    assert model.thinking_level == "medium"
    assert GOOGLE_KEY not in repr(model) and GOOGLE_KEY not in str(model)


def test_thinking_off_sends_no_thinking_setting():
    assert build_chat_model(google_settings(GOOGLE_THINKING_LEVEL="off")).thinking_level is None


def test_anthropic_mode_still_builds_the_claude_client():
    model = build_chat_model(Settings.from_env({"LLM_PROVIDER": "anthropic", "ANTHROPIC_API_KEY": ANTHROPIC_KEY}))
    assert isinstance(model, ChatAnthropic) and not isinstance(model, ChatGoogleGenerativeAI)
    assert model.model == "claude-sonnet-5-5" and model.max_tokens == 8192


def test_building_names_the_missing_key_of_the_chosen_provider_only():
    with pytest.raises(ConfigError, match="GOOGLE_API_KEY"):
        build_chat_model(Settings.from_env({"ANTHROPIC_API_KEY": ANTHROPIC_KEY}))  # default provider is Google
    with pytest.raises(ConfigError, match="ANTHROPIC_API_KEY"):
        build_chat_model(Settings.from_env({"LLM_PROVIDER": "anthropic", "GOOGLE_API_KEY": GOOGLE_KEY}))


def test_a_missing_vendor_package_gives_an_install_hint_not_a_traceback(monkeypatch):
    monkeypatch.setitem(sys.modules, "langchain_anthropic", None)  # makes the import fail
    with pytest.raises(ConfigError) as exc:
        build_chat_model(Settings.from_env({"LLM_PROVIDER": "anthropic", "ANTHROPIC_API_KEY": ANTHROPIC_KEY}))
    assert 'pip install "talent-scout[anthropic]"' in str(exc.value) and "langchain-anthropic" in str(exc.value)

    monkeypatch.setitem(sys.modules, "talent_scout.gemini", None)
    with pytest.raises(ConfigError, match="pip install langchain-google-genai"):
        build_chat_model(google_settings())


def test_neither_vendor_package_is_imported_until_its_provider_is_chosen():
    """llm.py must import with no vendor package, so a Gemini-only install never needs Anthropic's."""
    source = (ROOT / "src" / "talent_scout" / "llm.py").read_text(encoding="utf-8")
    top_level = [line for line in source.splitlines() if line.startswith(("import ", "from "))]
    assert not any("anthropic" in line or "google" in line for line in top_level)


# ================================================ structured output stays json_schema (Gemini)


def test_every_node_still_asks_for_json_schema_whatever_the_provider():
    assert STRUCTURED_OUTPUT_METHOD == "json_schema"
    llm = FakeLLM()
    structured_output(llm, IntakeAssessment)
    assert llm.structured_kwargs[IntakeAssessment] == {"method": "json_schema"}


@pytest.mark.parametrize("schema", LLM_SCHEMAS)
def test_the_schema_sent_to_gemini_uses_only_documented_keywords_and_no_refs(schema):
    wire = gemini_json_schema(schema.model_json_schema())
    used = schema_positions(wire)
    assert used <= SUPPORTED_KEYWORDS, sorted(used - SUPPORTED_KEYWORDS)
    text = json.dumps(wire)
    assert "$ref" not in text and "$defs" not in text
    original = schema.model_json_schema()
    assert set(wire["properties"]) == set(original["properties"]) and wire.get("required") == original.get("required")  # nothing lost


def test_the_sanitiser_inlines_refs_and_drops_only_unlisted_keywords():
    schema = {
        "$defs": {"Level": {"enum": ["a", "b"], "type": "string", "title": "Level"}},
        "type": "object",
        "properties": {
            "level": {"$ref": "#/$defs/Level", "description": "the field's own description"},
            "maybe": {"anyOf": [{"type": "string", "pattern": "^x$", "maxLength": 3}, {"type": "null"}], "default": None},
            "pattern": {"type": "string", "minLength": 2, "description": "a property that is NAMED pattern"},
            "default": {"type": "integer", "minimum": 1, "exclusiveMaximum": 9, "maximum": 8},
            "tags": {"type": "array", "items": {"type": "string", "format": "email"}, "minItems": 1, "uniqueItems": True},
        },
        "required": ["level"],
        "additionalProperties": False,
    }
    wire = gemini_json_schema(schema)
    assert wire["properties"]["level"] == {"enum": ["a", "b"], "type": "string", "title": "Level", "description": "the field's own description"}
    assert wire["properties"]["maybe"] == {"anyOf": [{"type": "string"}, {"type": "null"}]}  # pattern, maxLength, default gone
    assert set(wire["properties"]) == {"level", "maybe", "pattern", "default", "tags"}  # property NAMES survive
    assert wire["properties"]["pattern"] == {"type": "string", "description": "a property that is NAMED pattern"}
    assert wire["properties"]["default"] == {"type": "integer", "minimum": 1, "maximum": 8}
    assert wire["properties"]["tags"] == {"type": "array", "items": {"type": "string", "format": "email"}, "minItems": 1}
    assert wire["required"] == ["level"] and wire["additionalProperties"] is False and "$defs" not in wire


def test_a_recursive_or_dangling_reference_fails_clearly_instead_of_looping():
    recursive = {"$defs": {"Node": {"type": "object", "properties": {"next": {"$ref": "#/$defs/Node"}}}}, "$ref": "#/$defs/Node"}
    with pytest.raises(ValueError, match="nest too deeply"):
        gemini_json_schema(recursive)
    with pytest.raises(ValueError, match="unresolvable"):
        gemini_json_schema({"type": "object", "properties": {"x": {"$ref": "#/$defs/Missing"}}})


STRUCTURED_REPLIES = {
    IntakeAssessment: {"hiring_request": {"role": "Data Analyst", "location": "Bangalore"}, "is_specific_enough": True},
    ClarificationResult: {"hiring_request": {"role": "Software Engineer", "location": "Houston"}, "still_ambiguous": False},
    SearchPlanDraft: {"title_variants": ["Data Analyst"], "keywords": ["SQL"], "country_code": "in", "max_days_old": 90},
    BroadeningDraft: {"additional_title_variants": ["BI Analyst"]},
    SkillExtraction: {"postings": [{"posting_id": "p1", "skills": ["SQL", "Python"]}]},
    BriefDraft: {"summary": "One. Two.", "insights": [{"fact_ids": ["D1"], "finding": "f", "justification": "j"}], "outlook_rating": "Competitive"},
}


@pytest.mark.parametrize("schema", LLM_SCHEMAS)
def test_the_real_gemini_client_sends_a_json_schema_request_and_returns_our_model(gemini_api, schema):
    model = build_chat_model(google_settings())
    gemini_api.mock(return_value=text_reply(STRUCTURED_REPLIES[schema]))

    result = structured_output(model, schema).invoke([SystemMessage("be precise"), HumanMessage("the request")])

    assert isinstance(result, schema)  # a real Pydantic instance, as every node expects
    body = sent_body(gemini_api)
    config = body["generationConfig"]
    assert config["responseMimeType"] == "application/json"  # the json_schema method, not function calling
    assert "tools" not in body and "toolConfig" not in body
    assert schema_positions(config["responseJsonSchema"]) <= SUPPORTED_KEYWORDS and "$ref" not in json.dumps(config["responseJsonSchema"])
    assert body["systemInstruction"]["parts"][0]["text"] == "be precise"  # the system prompt travels as one
    assert config["maxOutputTokens"] == 16384 and config["thinkingConfig"] == {"thinking_level": "LOW"}


def test_constraints_that_were_not_sent_are_still_enforced_when_the_reply_is_parsed(gemini_api):
    """The trimmed schema has no `pattern` for the currency, so Pydantic must be the one to refuse a bad one."""
    model = build_chat_model(google_settings())
    bad = {"hiring_request": {"role": "Data Analyst", "currency": "POUNDS"}, "is_specific_enough": True}
    gemini_api.mock(return_value=text_reply(bad))
    with pytest.raises(ValidationError, match="currency"):
        structured_output(model, IntakeAssessment).invoke([HumanMessage("x")])
    assert "pattern" not in schema_positions(sent_body(gemini_api)["generationConfig"]["responseJsonSchema"])  # not sent...


def test_a_malformed_model_answer_is_an_error_not_a_silent_empty_result(gemini_api):
    model = build_chat_model(google_settings())
    gemini_api.mock(return_value=text_reply("this is not json"))
    with pytest.raises(Exception):
        structured_output(model, IntakeAssessment).invoke([HumanMessage("x")])
    gemini_api.mock(return_value=text_reply({"hiring_request": None}))  # required field missing
    with pytest.raises(ValidationError):
        structured_output(model, IntakeAssessment).invoke([HumanMessage("x")])


def test_other_structured_output_requests_pass_straight_through_to_the_library(gemini_api):
    model = build_chat_model(google_settings())
    gemini_api.mock(return_value=text_reply({"answer": 42}))
    as_dict = model.with_structured_output({"type": "object", "properties": {"answer": {"type": "integer"}}}, method="json_schema")
    assert as_dict.invoke([HumanMessage("x")]) == {"answer": 42}  # a plain dict schema is not turned into a model


# ================================================= tool binding and AIMessage.tool_calls (Gemini)


def adzuna_tool():
    return make_adzuna_search_tool(make_client())


def test_the_adzuna_tool_is_bound_with_bind_tools_and_reaches_gemini_as_a_function_declaration(gemini_api):
    model = build_chat_model(google_settings())
    gemini_api.mock(return_value=text_reply("no call"))
    model.bind_tools([adzuna_tool()]).invoke([HumanMessage("search")])

    body = sent_body(gemini_api)
    [declaration] = body["tools"][0]["functionDeclarations"]
    assert declaration["name"] == TOOL_NAME == "adzuna_search_jobs"
    assert set(declaration["parameters"]["properties"]) == {"what", "where", "country", "page", "results_per_page"}
    assert declaration["parameters"]["required"] == ["what"]
    assert "toolConfig" not in body and "tool_config" not in body  # AUTO mode: the call is not forced
    keywords = schema_positions(declaration["parameters"])  # keywords actually used, not words inside descriptions
    for unsupported in ("pattern", "maxLength", "minLength", "default", "additionalProperties", "$ref", "anyOf"):
        assert unsupported not in keywords, unsupported  # the library trims them for tools
    assert declaration["parameters"]["properties"]["where"]["nullable"] is True  # Optional becomes nullable


def test_a_gemini_function_call_comes_back_as_aimessage_tool_calls(gemini_api):
    model = build_chat_model(google_settings())
    gemini_api.mock(return_value=call_reply((TOOL_NAME, {"what": "Data Analyst", "page": 1})))
    message = model.bind_tools([adzuna_tool()]).invoke([HumanMessage("search")])

    assert isinstance(message, AIMessage) and message.invalid_tool_calls == []
    [call] = message.tool_calls
    assert call["name"] == TOOL_NAME and call["args"] == {"what": "Data Analyst", "page": 1} and call["type"] == "tool_call" and call["id"]


def test_parallel_function_calls_become_several_tool_calls(gemini_api):
    model = build_chat_model(google_settings())
    gemini_api.mock(return_value=call_reply((TOOL_NAME, {"what": "Data Analyst"}), (TOOL_NAME, {"what": "BI Analyst"})))
    message = model.bind_tools([adzuna_tool()]).invoke([HumanMessage("search")])
    assert [c["args"]["what"] for c in message.tool_calls] == ["Data Analyst", "BI Analyst"]
    assert len({c["id"] for c in message.tool_calls}) == 2  # distinct ids


def test_the_fetch_node_executes_the_function_calls_gemini_actually_made(gemini_api, respx_mock):
    adzuna = serve_adzuna(respx_mock, {"Data Analyst": [raw_posting("a1"), raw_posting("a2")]})
    gemini_api.mock(return_value=call_reply((TOOL_NAME, {"what": "Data Analyst", "results_per_page": 10})))
    node = make_fetch_jobs_node(build_chat_model(google_settings()), adzuna_tool(), clock=lambda: FIXED_NOW)

    updates = node(search_state())

    assert adzuna.call_count == 1
    params = adzuna.calls.last.request.url.params
    assert (params["what"], params["results_per_page"], params["where"]) == ("Data Analyst", "10", "Bangalore")  # the model's choice; where from the plan
    assert [p.job_id for p in updates["postings"]] == ["a1", "a2"] and updates["fetch_attempts"] == 1
    body = sent_body(gemini_api)
    assert body["tools"][0]["functionDeclarations"][0]["name"] == TOOL_NAME  # bound through bind_tools()
    assert "Search plan (JSON)" in body["contents"][0]["parts"][0]["text"]  # the model was shown the plan


def test_every_parallel_function_call_is_executed_and_validated(gemini_api, respx_mock):
    adzuna = serve_adzuna(respx_mock, {"Data Analyst": [raw_posting("a1")], "BI Analyst": [raw_posting("b1", "BI Analyst")]})
    gemini_api.mock(return_value=call_reply((TOOL_NAME, {"what": "Data Analyst"}), (TOOL_NAME, {"what": "BI Analyst"}), (TOOL_NAME, {"what": "Plumber"})))
    state = search_state(search_plan=make_plan(title_variants=["Data Analyst", "BI Analyst"]))
    updates = make_fetch_jobs_node(build_chat_model(google_settings()), adzuna_tool(), clock=lambda: FIXED_NOW)(state)

    assert adzuna.call_count == 2 and sorted(p.job_id for p in updates["postings"]) == ["a1", "b1"]
    assert any("Plumber" in e and "rejected before running" in e for e in updates["errors"])  # the same validation as before


def test_a_gemini_text_answer_without_a_function_call_is_recorded_not_searched(gemini_api, respx_mock):
    adzuna = serve_adzuna(respx_mock, {"Data Analyst": [raw_posting("a1")]})
    gemini_api.mock(return_value=text_reply("I would search for data analysts in Bangalore."))
    updates = make_fetch_jobs_node(build_chat_model(google_settings()), adzuna_tool(), clock=lambda: FIXED_NOW)(search_state())
    assert adzuna.call_count == 0 and updates["postings"] == []
    assert any("no valid tool call" in e for e in updates["errors"])


# =============================================== the whole agent on Gemini, offline, through the CLI


def fresh_postings(count=12):
    stamp = datetime.now(timezone.utc).isoformat()
    return [raw_posting(f"r{i}", "Data Analyst", created=stamp) for i in range(count)]


def scripted_gemini(request):
    """Answers each Gemini request according to the stage that made it."""
    body = json.loads(request.content)
    prompt = json.dumps(body["contents"])
    if "tools" in body:  # the fetch stage
        return call_reply((TOOL_NAME, {"what": "Data Analyst", "where": "Bangalore", "country": "in", "results_per_page": 20}))
    title = body["generationConfig"]["responseJsonSchema"]["title"]
    if title == "IntakeAssessment":
        return text_reply({"hiring_request": {"role": "Data Analyst", "location": "Bangalore"}, "is_specific_enough": True})
    if title == "SearchPlanDraft":
        return text_reply({"title_variants": ["Business Data Analyst"], "keywords": ["SQL"], "country_code": "in", "max_days_old": 90})
    if title == "SkillExtraction":
        ids = sorted(set(re.findall(r'\\"id\\": \\"(r\d+)\\"', prompt)))
        return text_reply({"postings": [{"posting_id": i, "skills": ["Postgres", "SQL"]} for i in ids]})
    if title == "BriefDraft":
        return text_reply({"summary": "Demand looks steady. SQL recurs across postings.", "insights": [{"fact_ids": ["S1"], "finding": "SQL is widely requested.", "justification": "Most postings name it."}],
                           "suggested_job_title": "Data Analyst", "recommended_skills": ["SQL"], "outlook_rating": "Competitive", "outlook_reason": "Demand looks steady, a directional proxy."})  # fmt: skip
    raise AssertionError(f"unexpected Gemini request for {title!r}")


def test_the_whole_agent_runs_on_gemini_through_the_cli_with_no_anthropic_key(gemini_api, respx_mock, tmp_path):
    serve_adzuna(respx_mock, {"Data Analyst": fresh_postings()})
    gemini_api.mock(side_effect=scripted_gemini)
    settings = Settings.from_env({"GOOGLE_API_KEY": GOOGLE_KEY, "ADZUNA_APP_ID": API_ID, "ADZUNA_APP_KEY": API_KEY, "OUTPUT_DIR": str(tmp_path / "reports")})
    out, err = io.StringIO(), io.StringIO()

    code = cli.main(["Data Analyst, Bangalore"], input_fn=lambda p: "", stdout=out, stderr=err, settings=settings, now=lambda: FIXED_NOW)  # the real graph factory

    assert code == 0 and err.getvalue() == ""
    assert "Language model: Google (Gemini), gemini-3.8-flash" in out.getvalue() and "Reports saved:" in out.getvalue()
    # intake, plan, fetch (function call), skills (12 postings = one batch) and brief: five Gemini requests
    assert gemini_api.call_count == 5
    assert all(c.request.headers["x-goog-api-key"] == GOOGLE_KEY and GOOGLE_KEY not in str(c.request.url) for c in gemini_api.calls)
    assert all("models/gemini-3.8-flash:generateContent" in str(c.request.url) for c in gemini_api.calls)
    json_path = next((tmp_path / "reports").glob("*.json"))
    brief = MarketBrief.model_validate_json(json_path.read_text(encoding="utf-8"))
    assert brief.request == HiringRequest(role="Data Analyst", location="Bangalore")
    assert brief.analysis.demand.postings_analysed == 12 and brief.analysis.compensation.sample_size == 0
    assert {s.skill for s in brief.analysis.top_skills} == {"PostgreSQL", "SQL"}  # "Postgres" was normalised
    assert brief.recommendations.suggested_salary_band is None  # the salary policy is provider-independent
    blob = out.getvalue() + err.getvalue() + json_path.read_text(encoding="utf-8")
    assert GOOGLE_KEY not in blob and API_KEY not in blob


# ============================================================ errors and the CLI (Gemini)


def run_failing(tmp_path, exc, *extra_argv):
    """Run the CLI with a fake model whose planning step raises ``exc``."""
    out, err = io.StringIO(), io.StringIO()
    llm = FakeLLM(intake=[CLEAR], plan=[raising(exc)])
    code = cli.main([*extra_argv, "Data Analyst, Bangalore"], input_fn=Keyboard(), stdout=out, stderr=err, settings=make_settings(tmp_path), graph_factory=lambda s, stack: build_test_graph(llm), now=lambda: FIXED_NOW)
    return code, out.getvalue(), err.getvalue()


@pytest.mark.parametrize(
    "exc, message",
    [
        (gen.GoogleAuthenticationError(f"401 {GOOGLE_KEY}"), "Google rejected the API key."),
        (gen.GoogleInvalidRequestError(f"400 INVALID_ARGUMENT API_KEY_INVALID {GOOGLE_KEY}"), "Google rejected the API key."),  # Google answers a bad key with 400
        (gen.GoogleInvalidRequestError("400 INVALID_ARGUMENT API key not valid. Please pass a valid API key."), "Google rejected the API key."),
        (gen.GoogleInvalidRequestError("400 INVALID_ARGUMENT something else"), "Google rejected the request as invalid."),
        (gen.GooglePermissionDeniedError("403 PERMISSION_DENIED"), "Google refused the request for this key."),
        (gen.GoogleRateLimitError("429 RESOURCE_EXHAUSTED"), "Google is rate limiting this key, or its free quota is used up."),
        (gen.GoogleModelNotFoundError("404 NOT_FOUND"), "Google does not know the configured model."),
        (gen.GoogleTimeoutError("deadline"), "The Google API did not answer in time."),
        (gen.GoogleConnectionError("no route"), "Could not reach the Google API."),
        (genai_errors.ServerError(503, {"error": {"message": "overloaded", "status": "UNAVAILABLE"}}), "The Google API is temporarily unavailable."),
        (genai_errors.APIError(418, {"error": {"message": "teapot", "status": "TEAPOT"}}), "The Google API returned an error (HTTP 418)."),
    ],
    ids=["auth", "bad-key-400", "bad-key-text", "invalid", "permission", "rate-limit", "model-missing", "timeout", "connection", "server", "other-api-error"],
)
def test_gemini_failures_give_actionable_messages_and_no_report(tmp_path, exc, message):
    code, out, err = run_failing(tmp_path, exc)
    assert code == 1 and message in err and "No report was written." in out
    assert not (tmp_path / "reports").exists()
    assert GOOGLE_KEY not in out + err  # even when the library's own message contains the key


def test_the_hints_point_at_the_right_settings(tmp_path):
    _, _, err = run_failing(tmp_path, gen.GoogleAuthenticationError("x"))
    assert "GOOGLE_API_KEY" in err and "Google AI Studio" in err
    _, _, err = run_failing(tmp_path, gen.GoogleModelNotFoundError("x"))
    assert "GOOGLE_MODEL" in err and "gemini-3.8-flash" in err


def test_anthropic_errors_are_still_explained_when_the_provider_is_google(tmp_path):
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    exc = anthropic.RateLimitError("x", response=httpx.Response(429, request=request), body=None)
    code, _, err = run_failing(tmp_path, exc)
    assert code == 1 and "Anthropic is rate limiting this key." in err


# ====================================================== dependencies and the example file


def test_the_dependency_files_make_google_core_and_anthropic_optional():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    core = " ".join(project["dependencies"])
    assert "langchain-google-genai" in core and "langchain-anthropic" not in core
    assert any("langchain-anthropic" in dep for dep in project["optional-dependencies"]["anthropic"])
    requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    assert "-e .[dev,anthropic]" in requirements  # both providers are installed for the test suite


def test_the_example_env_file_documents_every_setting_and_holds_only_placeholders():
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    values = dict(line.split("=", 1) for line in text.splitlines() if re.match(r"^[A-Z_]+=", line))
    for env_name in ENV_VARS.values():
        assert env_name in values, f"{env_name} is not documented in .env.example"
    assert values["LLM_PROVIDER"] == "google" and values["GOOGLE_MODEL"] == DEFAULT_GOOGLE_MODEL
    settings = Settings.from_env({k: v for k, v in values.items() if v})
    assert settings.llm_provider == "google"
    assert settings.google_api_key is None and settings.anthropic_api_key is None and settings.adzuna_app_key is None  # all placeholders
    assert values["GOOGLE_API_KEY"].startswith("your-") and values["GOOGLE_THINKING_LEVEL"] == "low"


def test_the_suite_blocks_real_network_access_so_a_missed_mock_cannot_reach_google():
    sock = socket.socket()
    try:
        with pytest.raises(RuntimeError, match="real network access is blocked"):
            sock.connect(("203.0.113.5", 443))  # a documentation-only address; the guard stops it before any packet
    finally:
        sock.close()
