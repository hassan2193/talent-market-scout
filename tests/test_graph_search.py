"""End-to-end graph tests for the search stages: plan -> fetch -> (enough? | broaden -> fetch).

The model is a fake chat model whose bind_tools() answers with real AIMessage tool_calls; Adzuna
is mocked with respx. No credentials and no network are involved.
"""

import json
import logging
import sys

import httpx
import pytest
from langchain_core.messages import AIMessage
from langgraph.types import Command

from talent_scout.graph import interrupt_payload, route_after_fetch, thread_config
from talent_scout.nodes.plan_search import SearchPlanDraft
from talent_scout.schemas import JobPosting
from talent_scout.state import new_state
from tests.fakes import (
    AMBIGUOUS,
    API_ID,
    API_KEY,
    CLEAR,
    FakeLLM,
    ai_calls,
    assessment,
    broadening,
    build_test_graph,
    clarification,
    make_client,
    plan_draft,
    raw_posting,
    search_state,
    serve_adzuna,
    tool_call,
)


def start(graph, text="Data Analyst, Bangalore", thread="t1", extra_state=None, **new_state_options):
    """Run from the start. ``extra_state`` seeds additional keys; the rest go to new_state()."""
    state = {**new_state(text, **new_state_options), **(extra_state or {})}
    return graph.invoke(state, thread_config(thread))


def snapshot(graph, thread="t1"):
    return graph.get_state(thread_config(thread))


def titled(prefix, n, title):
    return [raw_posting(f"{prefix}{i}", title) for i in range(n)]


# ------------------------------- clear and clarified requests both reach plan_search


def test_a_clear_request_goes_straight_to_plan_search_and_fetch(adzuna_echo):
    llm = FakeLLM(intake=[CLEAR], plan=[plan_draft(["Business Data Analyst"], ["SQL"], country="in")])
    graph = build_test_graph(llm)

    result = start(graph)

    assert (llm.intake_calls, llm.clarify_calls, llm.plan_calls) == (1, 0, 1)
    plan = result["search_plan"]
    assert plan["title_variants"] == ["Data Analyst", "Business Data Analyst"]
    assert (plan["where"], plan["country"]) == ("Bangalore", "in")
    assert result["fetch_attempts"] == 1 and len(result["postings"]) >= 3
    assert snapshot(graph).next == ()


def test_a_clarified_request_reaches_plan_search_with_the_clarified_request(adzuna_echo):
    llm = FakeLLM(
        intake=[AMBIGUOUS],
        clarify=[clarification("Software Engineer", location="Houston")],
        plan=[plan_draft(country="us")],
    )
    graph = build_test_graph(llm)

    paused = start(graph, "Engineer, Texas")
    assert interrupt_payload(paused) is not None
    assert llm.plan_calls == 0  # planning waits for the answers
    assert snapshot(graph).next == ("clarify",)

    result = graph.invoke(Command(resume=["Software", "Houston"]), thread_config("t1"))

    assert llm.plan_calls == 1
    _, human = llm.calls[SearchPlanDraft][0]
    assert '"role": "Software Engineer"' in human.content and '"location": "Houston"' in human.content
    assert result["search_plan"]["where"] == "Houston" and result["search_plan"]["country"] == "us"
    assert result["search_plan"]["title_variants"][0] == "Software Engineer"
    assert result["fetch_attempts"] == 1 and result["postings"]


def test_no_hiring_request_means_no_planning_and_no_fetching():
    llm = FakeLLM()
    result = start(build_test_graph(llm), "   ")
    assert llm.plan_calls == 0 and llm.tool_model_calls == 0
    assert "search_plan" not in result and "fetch_attempts" in result and result["fetch_attempts"] == 0


# ----------------------------------------------------- the model really calls the tool


def test_the_model_decides_the_searches_and_the_tool_executes_them(respx_mock):
    api = serve_adzuna(
        respx_mock,
        {"Business Intelligence Analyst": titled("b", 2, "Business Intelligence Analyst"), "Data Analyst": titled("a", 2, "Data Analyst")},
    )
    # The model chooses a different order, a smaller page size, and skips nothing the plan allows.
    chosen = ai_calls(
        tool_call("Business Intelligence Analyst", results_per_page=10),
        tool_call("Data Analyst", page=1, results_per_page=15),
    )
    llm = FakeLLM(
        intake=[CLEAR],
        plan=[plan_draft(["Business Intelligence Analyst"], country="in")],
        tools=[chosen],
    )
    client_calls = []
    client = make_client()
    original = client.search

    def spy(*args, **kwargs):
        client_calls.append(sys._getframe(1).f_code.co_name)  # who called the client?
        return original(*args, **kwargs)

    client.search = spy
    graph = build_test_graph(llm, search_client=client)

    result = start(graph)

    # 1. The model was bound to the real tool, and answered with genuine tool_calls.
    assert llm.bound_tools == [["adzuna_search_jobs"]] and llm.tool_model_calls == 1
    assert [c["name"] for c in chosen.tool_calls] == ["adzuna_search_jobs"] * 2
    # 2. The HTTP requests are exactly those tool calls, in the model's order and with its arguments.
    sent = [(c.request.url.params["what"], c.request.url.params["results_per_page"]) for c in api.calls]
    assert sent == [("Business Intelligence Analyst", "10"), ("Data Analyst", "15")]
    # 3. The client was only ever reached through the tool function, never directly by the node.
    assert client_calls == ["adzuna_search_jobs", "adzuna_search_jobs"]
    # 4. The results came back through the tool into the state.
    assert sorted(p.job_id for p in result["postings"]) == ["a0", "a1", "b0", "b1"]
    assert [e["what"] for e in result["search_log"]] == ["Business Intelligence Analyst", "Data Analyst"]


# -------------------------------------------------------- enough / broaden / give up


def test_enough_postings_ends_after_one_fetch_without_broadening(adzuna_echo):
    llm = FakeLLM(intake=[CLEAR])
    result = start(build_test_graph(llm))
    assert llm.broaden_calls == 0 and llm.tool_model_calls == 1 and result["fetch_attempts"] == 1


def test_too_few_postings_triggers_successful_broadening(respx_mock):
    serve_adzuna(
        respx_mock,
        {"Data Analyst": titled("a", 1, "Data Analyst"), "Business Data Analyst": titled("b", 3, "Business Data Analyst")},
    )
    llm = FakeLLM(
        intake=[CLEAR],
        plan=[plan_draft(country="in", assumptions=["Planned for BI-style roles."])],
        broaden=[broadening(["Business Data Analyst"], ["dashboards"], ["Added a broader BI title."])],
    )
    graph = build_test_graph(llm)

    result = start(graph)

    assert result["fetch_attempts"] == 2
    assert (llm.plan_calls, llm.broaden_calls, llm.tool_model_calls) == (1, 1, 2)
    plan = result["search_plan"]
    assert plan["title_variants"] == ["Data Analyst", "Business Data Analyst"]
    assert (plan["where"], plan["country"]) == ("Bangalore", "in")  # geography preserved
    assert plan["max_pages"] == 2  # one page deeper
    assert len(result["postings"]) == 4  # 1 from attempt 1 + 3 from attempt 2, nothing lost
    assert [e["attempt"] for e in result["search_log"]] == [1, 2]
    assert not any("fetch attempt(s), fewer than" in lim for lim in result["limitations"])  # it recovered
    assert snapshot(graph).next == ()


def test_the_run_never_makes_more_than_two_retries(respx_mock):
    serve_adzuna(respx_mock, {})  # Adzuna never has anything
    llm = FakeLLM(
        intake=[CLEAR],
        # Exactly two broadenings are scripted: a third call would raise "unexpected extra BroadeningDraft call".
        broaden=[broadening(["Reporting Analyst"]), broadening(["Insights Analyst"])],
    )
    graph = build_test_graph(llm)

    result = start(graph)

    assert result["fetch_attempts"] == 3  # the first fetch plus at most two retries
    assert (llm.broaden_calls, llm.tool_model_calls) == (2, 3)
    assert result["postings"] == []
    assert snapshot(graph).next == ()  # it stopped on its own
    assert any("after 3 fetch attempt(s)" in lim and "fewer than the 3 wanted" in lim for lim in result["limitations"])


def test_it_continues_with_what_it_has_when_retries_are_exhausted(respx_mock):
    serve_adzuna(
        respx_mock,
        {"Data Analyst": titled("a", 1, "Data Analyst"), "Reporting Analyst": titled("r", 1, "Reporting Analyst"), "Insights Analyst": titled("i", 1, "Insights Analyst")},
    )
    llm = FakeLLM(intake=[CLEAR], broaden=[broadening(["Reporting Analyst"]), broadening(["Insights Analyst"])])

    result = start(build_test_graph(llm, min_postings=5))

    assert result["fetch_attempts"] == 3 and len(result["postings"]) == 3
    assert any("Only 3 unique relevant posting(s)" in lim and "continues with what is available" in lim for lim in result["limitations"])
    assert result.get("errors", []) == []  # a shortfall is a limitation, not an error


def test_the_retry_limit_is_configurable_and_zero_disables_broadening(respx_mock):
    serve_adzuna(respx_mock, {"Data Analyst": titled("a", 1, "Data Analyst")})
    llm = FakeLLM(intake=[CLEAR])
    result = start(build_test_graph(llm), max_fetch_retries=0)
    assert result["fetch_attempts"] == 1 and llm.broaden_calls == 0
    assert any("after 1 fetch attempt(s)" in lim for lim in result["limitations"])

    llm = FakeLLM(intake=[CLEAR], broaden=[broadening(["Reporting Analyst"])])
    result = start(build_test_graph(llm), max_fetch_retries=1, thread="t2")
    assert result["fetch_attempts"] == 2 and llm.broaden_calls == 1


def test_a_failing_api_does_not_crash_the_graph(respx_mock):
    respx_mock.get(host="api.adzuna.com").mock(return_value=httpx.Response(500, text=f"down app_key={API_KEY}"))
    llm = FakeLLM(intake=[CLEAR], broaden=[broadening(["Reporting Analyst"]), broadening(["Insights Analyst"])])

    result = start(build_test_graph(llm))

    assert result["fetch_attempts"] == 3 and result["postings"] == []
    assert len(result["errors"]) >= 3 and all("failed" in e for e in result["errors"])
    assert all(e["ok"] is False for e in result["search_log"])
    blob = json.dumps(result, default=str)
    assert API_ID not in blob and API_KEY not in blob


def test_a_model_that_makes_no_tool_call_still_ends_the_loop(respx_mock):
    serve_adzuna(respx_mock)
    llm = FakeLLM(
        intake=[CLEAR],
        tools=[AIMessage(content="No."), AIMessage(content="No."), AIMessage(content="No.")],
        broaden=[broadening(["Reporting Analyst"]), broadening(["Insights Analyst"])],
    )
    result = start(build_test_graph(llm))
    assert result["fetch_attempts"] == 3 and result["postings"] == []
    assert sum("no valid tool call" in e for e in result["errors"]) == 3


# ------------------------------------------- notes accumulate through the reducers


def test_assumptions_and_limitations_accumulate_across_all_nodes_without_duplicates(respx_mock):
    serve_adzuna(respx_mock, {"Data Analyst": [*titled("a", 1, "Data Analyst"), raw_posting("p", "Plumber")], "Reporting Analyst": titled("r", 3, "Reporting Analyst")})
    intake = assessment("Data Analyst", location="Bangalore", assumptions=["Read Bangalore as Bengaluru."])
    llm = FakeLLM(
        intake=[intake],
        plan=[plan_draft(country="in", assumptions=["Planned for reporting roles."])],
        broaden=[broadening(["Reporting Analyst"], assumptions=["Added reporting titles."])],
    )

    result = start(build_test_graph(llm), extra_state={"assumptions": ["Pre-existing note."]})

    assumptions = result["assumptions"]
    assert assumptions[0] == "Pre-existing note."  # the caller's notes come first and survive
    for expected in ("Read Bangalore as Bengaluru.", "Planned for reporting roles.", "Added reporting titles."):
        assert expected in assumptions
    assert any("seniority" in a for a in assumptions)  # intake's gap note
    assert any("Location 'Bangalore' is searched in Adzuna market 'IN'." in a for a in assumptions)  # plan's note
    assert any("Search broadened after fetch attempt 1" in a for a in assumptions)  # broaden's note
    assert len(set(assumptions)) == len(assumptions)  # no duplicates
    assert any("matched none of the title variants" in lim for lim in result["limitations"])  # fetch's note


# ------------------------------------------------------------- checkpointing


def test_search_state_survives_checkpointing_without_serializer_warnings(respx_mock, caplog):
    serve_adzuna(respx_mock, {"Data Analyst": titled("a", 4, "Data Analyst")})
    graph = build_test_graph(FakeLLM(intake=[CLEAR], plan=[plan_draft(country="in")]))

    with caplog.at_level(logging.WARNING):
        result = start(graph)
        saved = snapshot(graph).values

    assert all(isinstance(p, JobPosting) for p in saved["postings"]) and len(saved["postings"]) == 4
    assert saved["postings"] == result["postings"]
    assert saved["search_plan"] == result["search_plan"] and isinstance(saved["search_plan"], dict)
    assert all(isinstance(entry, dict) for entry in saved["search_log"])
    assert not [r for r in caplog.records if "unregistered" in r.getMessage()], caplog.text


def test_a_run_paused_for_clarification_resumes_into_the_search(adzuna_echo, caplog):
    llm = FakeLLM(intake=[AMBIGUOUS], clarify=[clarification("Software Engineer", location="Houston")], plan=[plan_draft(country="us")])
    graph = build_test_graph(llm)
    with caplog.at_level(logging.WARNING):
        start(graph, "Engineer, Texas", thread="hitl")
        mid = snapshot(graph, "hitl").values
        graph.invoke(Command(resume=["Software", "Houston"]), thread_config("hitl"))
        done = snapshot(graph, "hitl").values
    assert "search_plan" not in mid and mid["hiring_request"].role == "Engineer"
    assert done["search_plan"]["where"] == "Houston" and all(isinstance(p, JobPosting) for p in done["postings"])
    assert not [r for r in caplog.records if "unregistered" in r.getMessage()], caplog.text


# ---------------------------------------------------------------- routing and shape


@pytest.mark.parametrize(
    "found, attempts, retries, expected",
    [
        (3, 1, 2, "enough"),
        (5, 3, 2, "enough"),  # enough wins even when no retries remain
        (0, 1, 2, "broaden"),
        (2, 2, 2, "broaden"),
        (2, 3, 2, "exhausted"),
        (0, 1, 0, "exhausted"),
    ],
)
def test_route_after_fetch(found, attempts, retries, expected):
    posting = JobPosting.model_validate({"job_id": "1", "title": "Data Analyst", "source_url": "https://x.example/1"})
    state = search_state(postings=[posting] * found, fetch_attempts=attempts, max_fetch_retries=retries)  # min is 3
    assert route_after_fetch(state) == expected


def test_route_after_fetch_without_a_plan_stops():
    state = search_state()
    del state["search_plan"]
    assert route_after_fetch(state) == "exhausted"


def test_graph_runs_with_no_credentials_in_the_environment(respx_mock, monkeypatch):
    for name in ("ANTHROPIC_API_KEY", "ADZUNA_APP_ID", "ADZUNA_APP_KEY"):
        monkeypatch.delenv(name, raising=False)
    serve_adzuna(respx_mock, {"Data Analyst": titled("a", 3, "Data Analyst")})
    result = start(build_test_graph(FakeLLM(intake=[CLEAR], plan=[plan_draft(country="in")])))
    assert len(result["postings"]) == 3
