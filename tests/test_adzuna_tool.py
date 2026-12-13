"""The Adzuna @tool: schema, structured output, error handling and credential safety."""

import json

import httpx
import pytest
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import ValidationError

from talent_scout.config import Settings
from talent_scout.llm import build_chat_model
from talent_scout.tools.adzuna_tool import TOOL_NAME, AdzunaSearchInput, make_adzuna_search_tool
from tests.fakes import API_ID, API_KEY, make_client, raw_posting

SEARCH_IN = "https://api.adzuna.com/v1/api/jobs/in/search/1"


@pytest.fixture
def tool():
    return make_adzuna_search_tool(make_client(country="gb"))


def assert_no_credentials(value):
    text = json.dumps(value, default=str) if not isinstance(value, str) else value
    assert API_ID not in text and API_KEY not in text


# --------------------------------------------------------------- tool definition


def test_it_is_a_real_langchain_tool_built_with_the_decorator(tool):
    assert isinstance(tool, StructuredTool) and isinstance(tool, BaseTool)
    assert tool.name == TOOL_NAME == "adzuna_search_jobs"
    assert tool.args_schema is AdzunaSearchInput
    assert "never invent" in tool.description.lower()
    assert "total_count" in tool.description


def test_arguments_are_typed_and_described(tool):
    props = tool.args
    assert set(props) == {"what", "where", "country", "page", "results_per_page"}
    assert all(spec.get("description") for spec in props.values())
    assert props["page"]["type"] == "integer" and props["what"]["type"] == "string"
    assert AdzunaSearchInput.model_json_schema()["required"] == ["what"]


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {"what": ""},
        {"what": "   "},
        {"what": "x" * 101},
        {"what": "Analyst", "page": 0},
        {"what": "Analyst", "page": 99},
        {"what": "Analyst", "page": "two"},
        {"what": "Analyst", "results_per_page": 0},
        {"what": "Analyst", "results_per_page": 5000},
        {"what": "Analyst", "country": "gbr"},
        {"what": "Analyst", "app_key": "smuggled"},  # unknown arguments are rejected
    ],
)
def test_invalid_arguments_are_rejected_by_the_schema(bad):
    with pytest.raises(ValidationError):
        AdzunaSearchInput.model_validate(bad)


def test_valid_arguments_are_normalised():
    args = AdzunaSearchInput.model_validate({"what": "  Data Analyst ", "where": "London", "country": "GB"})
    assert (args.what, args.where, args.page, args.results_per_page) == ("Data Analyst", "London", 1, 20)


def test_the_schema_converts_to_a_claude_tool_definition_offline():
    """Binding to the real ChatAnthropic class works with no network and no warnings."""
    model = build_chat_model(Settings.from_env({"LLM_PROVIDER": "anthropic", "ANTHROPIC_API_KEY": "sk-ant-test-not-real"}))
    bound = model.bind_tools([make_adzuna_search_tool(make_client())])
    [definition] = bound.kwargs["tools"]
    assert definition["name"] == TOOL_NAME
    assert set(definition["input_schema"]["properties"]) == {"what", "where", "country", "page", "results_per_page"}
    assert definition["input_schema"]["required"] == ["what"]
    assert bound.kwargs.get("tool_choice") is None  # not forced: the default model does not support it


# --------------------------------------------------------------------- results


def test_a_search_returns_structured_json_serialisable_results(respx_mock, tool):
    respx_mock.get(SEARCH_IN).respond(200, json={"count": 312, "results": [raw_posting("1", "Data Analyst"), raw_posting("2", "Senior Data Analyst")]})

    result = tool.invoke({"what": "Data Analyst", "where": "Bangalore", "country": "in", "page": 1, "results_per_page": 20})

    assert json.loads(json.dumps(result)) == result  # JSON-serialisable end to end
    assert result["ok"] is True and result["error"] is None
    assert result["total_count"] == 312
    assert result["query"] == {"what": "Data Analyst", "where": "Bangalore", "country": "in", "page": 1, "results_per_page": 20}
    first = result["postings"][0]
    assert first["job_id"] == "1" and first["title"] == "Data Analyst"
    assert first["employer"] == "Employer 1" and first["location"] == "Bangalore, India"
    assert first["source_url"] == "https://www.adzuna.example/jobs/land/ad/1"
    assert first["source_name"] == "Adzuna" and first["posted_at"].startswith("2026-12-10")
    assert (result["skipped_results"], result["salaries_withheld"], result["salaries_invalid"]) == (0, 0, 0)
    assert_no_credentials(result)


def test_the_arguments_reach_adzuna(respx_mock, tool):
    route = respx_mock.get("https://api.adzuna.com/v1/api/jobs/us/search/2").respond(200, json={"count": 1, "results": []})
    tool.invoke({"what": "Nurse", "where": "Texas", "country": "US", "page": 2, "results_per_page": 15})
    params = route.calls.last.request.url.params
    assert (params["what"], params["where"], params["results_per_page"]) == ("Nurse", "Texas", "15")


def test_omitting_country_uses_the_clients_default_market(respx_mock, tool):
    route = respx_mock.get("https://api.adzuna.com/v1/api/jobs/gb/search/1").respond(200, json={"results": []})
    result = tool.invoke({"what": "Nurse"})
    assert route.called and result["ok"] and result["query"]["country"] is None


def test_malformed_results_are_counted_and_explained_not_silently_dropped(respx_mock, tool):
    respx_mock.get(SEARCH_IN).respond(
        200, json={"count": 9, "results": [raw_posting("1"), raw_posting("2", title=""), raw_posting("3", redirect_url=None), "junk"]}
    )
    result = tool.invoke({"what": "Data Analyst", "country": "in"})
    assert len(result["postings"]) == 1
    assert result["skipped_results"] == 3
    assert any("3 of 4" in lim for lim in result["limitations"])


def test_withheld_salaries_are_reported_and_never_labelled(respx_mock, tool):
    respx_mock.get(SEARCH_IN).respond(200, json={"count": 1, "results": [raw_posting("1", salary_min=50000, salary_max=60000)]})
    result = tool.invoke({"what": "Data Analyst", "country": "in"})
    posting = result["postings"][0]
    assert (posting["salary_min"], posting["salary_currency"], posting["salary_period"]) == (None, None, None)
    assert result["salaries_withheld"] == 1 and any("currency or period" in lim for lim in result["limitations"])


def test_an_injected_client_with_an_explicit_salary_assumption_is_respected(respx_mock):
    client = make_client(salary_currency="GBP", salary_period="year")
    respx_mock.get(SEARCH_IN).respond(200, json={"count": 1, "results": [raw_posting("1", salary_min=50000, salary_max=60000)]})
    result = make_adzuna_search_tool(client).invoke({"what": "Data Analyst", "country": "in"})
    assert result["postings"][0]["salary_currency"] == "GBP"
    assert any("assumed" in a for a in result["assumptions"])  # the assumption travels with the data


def test_invoking_with_a_tool_call_yields_a_tool_message_with_parsable_json(respx_mock, tool):
    respx_mock.get(SEARCH_IN).respond(200, json={"count": 1, "results": [raw_posting("1")]})
    message = tool.invoke({"name": TOOL_NAME, "args": {"what": "Data Analyst", "country": "in"}, "id": "call_1", "type": "tool_call"})
    assert message.tool_call_id == "call_1"
    assert json.loads(message.content)["total_count"] == 1


# ------------------------------------------------------------- failures are data


@pytest.mark.parametrize(
    "respond, error_type, status",
    [
        (lambda r: r.respond(500, text="boom"), "AdzunaHTTPError", 500),
        (lambda r: r.respond(429, text="slow down"), "AdzunaRateLimitError", 429),
        (lambda r: r.respond(401, text=f"bad app_key={API_KEY}"), "AdzunaHTTPError", 401),
        (lambda r: setattr(r, "side_effect", httpx.ReadTimeout("t")), "AdzunaTransportError", None),
        (lambda r: r.respond(200, text="<html>not json</html>"), "AdzunaResponseError", None),
    ],
    ids=["500", "429", "401", "timeout", "bad-json"],
)
def test_adzuna_failures_come_back_as_data_without_credentials(respx_mock, tool, respond, error_type, status):
    respond(respx_mock.get(SEARCH_IN))
    result = tool.invoke({"what": "Data Analyst", "country": "in"})

    assert result["ok"] is False
    assert result["error"]["type"] == error_type and result["error"]["status_code"] == status
    assert result["postings"] == [] and result["total_count"] is None
    assert_no_credentials(result)
