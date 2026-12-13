"""fetch_jobs node tests: model tool calls -> validation -> execution -> merge. HTTP is mocked."""

import json

import httpx
import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import tool as lc_tool

from talent_scout.nodes.fetch_jobs import (
    canonical_url,
    enough_postings,
    make_fetch_jobs_node,
    matches_a_variant,
    posting_keys,
    retries_remaining,
    validate_tool_call,
)
from talent_scout.schemas import JobPosting
from talent_scout.tools.adzuna_tool import TOOL_NAME, AdzunaSearchInput, make_adzuna_search_tool
from tests.fakes import (
    API_ID,
    API_KEY,
    FIXED_NOW,
    FakeLLM,
    ai_calls,
    invalid_call,
    make_client,
    make_plan,
    plan_from_messages,
    raw_posting,
    search_state,
    serve_adzuna,
    tool_call,
)


def run_fetch(llm, state=None, *, tool=None, **node_kwargs):
    search_tool = tool or make_adzuna_search_tool(make_client())
    node = make_fetch_jobs_node(llm, search_tool, clock=lambda: FIXED_NOW, **node_kwargs)
    return node(state if state is not None else search_state())


def model_says(*calls, **kwargs):
    return FakeLLM(tools=[ai_calls(*calls, **kwargs)])


def titles(prefix, n, what="Data Analyst"):
    return [raw_posting(f"{prefix}{i}", what) for i in range(n)]


# ---------------------------------------------- the model's tool calls drive the requests


def test_requests_sent_are_exactly_the_tool_calls_the_model_made(respx_mock):
    api = serve_adzuna(respx_mock, {"Business Intelligence Analyst": [raw_posting("b1", "Business Intelligence Analyst")]})
    state = search_state(search_plan=make_plan(title_variants=["Data Analyst", "Business Intelligence Analyst"], max_pages=2))
    llm = model_says(tool_call("Business Intelligence Analyst", page=2, results_per_page=10))

    updates = run_fetch(llm, state)

    # The model skipped the plan's first title and chose page 2 and a smaller page size.
    assert api.call_count == 1
    request = api.calls.last.request
    assert request.url.path.endswith("/in/search/2")
    params = dict(request.url.params)
    assert (params.pop("app_id"), params.pop("app_key")) == (API_ID, API_KEY)  # added by the client only
    assert params == {
        "what": "Business Intelligence Analyst",
        "where": "Bangalore",  # filled in from the plan
        "results_per_page": "10",
        "content-type": "application/json",
    }
    assert [p.job_id for p in updates["postings"]] == ["b1"]
    assert updates["search_log"][0]["what"] == "Business Intelligence Analyst"


def test_the_model_is_bound_to_the_real_tool_without_forcing_it():
    llm = model_says(tool_call("Data Analyst"))
    make_fetch_jobs_node(llm, make_adzuna_search_tool(make_client()))
    assert llm.bound_tools == [[TOOL_NAME]]
    assert llm.bind_kwargs == [{}]  # no tool_choice: the default model cannot be forced


def test_the_model_sees_the_plan_and_the_attempt(respx_mock):
    serve_adzuna(respx_mock)
    llm = model_says(tool_call("Data Analyst"))
    run_fetch(llm, search_state(fetch_attempts=1))
    system, human = llm.tool_prompts[0]
    assert plan_from_messages(llm.tool_prompts[0])["where"] == "Bangalore"
    assert "fetch attempt 2 of at most 3" in human.content
    assert "adzuna_search_jobs" in system.content and "never write postings" in system.content.lower()


def test_multiple_title_variants_become_multiple_searches(respx_mock):
    api = serve_adzuna(
        respx_mock,
        {"Data Analyst": titles("a", 2), "Business Analyst": titles("b", 2, "Business Analyst"), "BI Analyst": titles("c", 1, "BI Analyst")},
    )
    state = search_state(search_plan=make_plan(title_variants=["Data Analyst", "Business Analyst", "BI Analyst"]))
    llm = model_says(tool_call("Data Analyst"), tool_call("Business Analyst"), tool_call("BI Analyst"))

    updates = run_fetch(llm, state)

    assert [c.request.url.params["what"] for c in api.calls] == ["Data Analyst", "Business Analyst", "BI Analyst"]
    assert len(updates["postings"]) == 5
    assert [e["what"] for e in updates["search_log"]] == ["Data Analyst", "Business Analyst", "BI Analyst"]
    assert [e["new_unique"] for e in updates["search_log"]] == [2, 2, 1]


def test_location_and_country_are_filled_in_from_the_plan_when_omitted(respx_mock):
    api = serve_adzuna(respx_mock, {"Data Analyst": titles("a", 1)})
    run_fetch(model_says(tool_call("Data Analyst")))
    request = api.calls.last.request
    assert request.url.params["where"] == "Bangalore" and "/jobs/in/search/" in request.url.path


# ------------------------------------------------- validation before execution


def test_an_unknown_tool_name_is_rejected_and_nothing_is_called(respx_mock):
    api = serve_adzuna(respx_mock)
    updates = run_fetch(model_says(tool_call("Data Analyst", name="delete_everything")))
    assert api.call_count == 0
    assert any("unknown tool 'delete_everything'" in e and "adzuna_search_jobs" in e for e in updates["errors"])
    assert updates["postings"] == [] and updates["fetch_attempts"] == 1


@pytest.mark.parametrize(
    "args",
    [
        {},
        {"what": ""},
        {"what": "Data Analyst", "page": 0},
        {"what": "Data Analyst", "page": "two"},
        {"what": "Data Analyst", "colour": "red"},
        {"what": "Data Analyst", "results_per_page": 1000},
        {"what": "Data Analyst", "country": "gbr"},
    ],
)
def test_malformed_arguments_are_rejected_before_any_request(respx_mock, args):
    api = serve_adzuna(respx_mock)
    llm = FakeLLM(tools=[ai_calls({"name": TOOL_NAME, "args": args, "id": "c1", "type": "tool_call"})])
    updates = run_fetch(llm)
    assert api.call_count == 0
    [error] = updates["errors"]
    assert "invalid arguments" in error and "rejected before running" in error


def test_a_tool_call_the_provider_could_not_parse_is_recorded_and_the_good_calls_still_run(respx_mock):
    api = serve_adzuna(respx_mock, {"Data Analyst": titles("a", 2)})
    llm = model_says(tool_call("Data Analyst"), invalid=(invalid_call('{"what": "Data Ana', error="unterminated string"),))
    updates = run_fetch(llm)
    assert api.call_count == 1 and len(updates["postings"]) == 2
    assert any("malformed tool call" in e and "unterminated string" in e for e in updates["errors"])


@pytest.mark.parametrize(
    "args, expected",
    [
        ({"where": "Mumbai"}, "location 'Mumbai' differs from the plan's 'Bangalore'"),
        ({"country": "us"}, "country 'us' differs"),
        ({"page": 3}, "page 3 is beyond the plan's limit of 2"),
        ({"results_per_page": 50}, "results_per_page 50 exceeds the plan's 20"),
        ({"what": "Plumber"}, "does not contain any of the plan's title variants"),
    ],
)
def test_calls_that_leave_the_plan_are_rejected(respx_mock, args, expected):
    api = serve_adzuna(respx_mock)
    call = {"name": TOOL_NAME, "args": {"what": "Data Analyst", **args}, "id": "c1", "type": "tool_call"}
    updates = run_fetch(FakeLLM(tools=[ai_calls(call)]))
    assert api.call_count == 0
    assert any(expected in e for e in updates["errors"])


def test_a_location_cannot_be_added_when_the_plan_has_none(respx_mock):
    api = serve_adzuna(respx_mock)
    state = search_state(search_plan=make_plan(where=None))
    updates = run_fetch(model_says(tool_call("Data Analyst", where="London")), state)
    assert api.call_count == 0 and any("differs from the plan's None" in e for e in updates["errors"])


def test_a_query_may_add_a_keyword_to_a_planned_title(respx_mock):
    api = serve_adzuna(respx_mock, {"Senior Data Analyst SQL": titles("a", 1, "Senior Data Analyst SQL")})
    run_fetch(model_says(tool_call("Senior Data Analyst SQL")))
    assert api.call_count == 1


def test_validate_tool_call_directly():
    tools = {TOOL_NAME: make_adzuna_search_tool(make_client())}
    plan = make_plan()
    args, problem = validate_tool_call({"name": TOOL_NAME, "args": {"what": "Data Analyst"}}, tools, plan)
    assert problem is None and args["where"] == "Bangalore" and args["country"] == "in"
    for junk in (None, "text", 42, {"name": TOOL_NAME}, {"name": TOOL_NAME, "args": "not a dict"}):
        assert validate_tool_call(junk, tools, plan)[0] is None
    assert AdzunaSearchInput.model_validate(args)  # what we execute is itself valid


# ----------------------------------------------------------------- call limits


def test_the_number_of_calls_per_attempt_is_capped_and_reported(respx_mock):
    api = serve_adzuna(respx_mock, {f"Data Analyst {i}": titles(f"x{i}", 1) for i in range(9)})
    calls = [tool_call(f"Data Analyst {i}") for i in range(9)]
    updates = run_fetch(model_says(*calls), max_tool_calls=3)
    assert api.call_count == 3
    assert any("requested 9 searches; only the first 3 were run" in lim for lim in updates["limitations"])


def test_repeated_queries_are_run_once_and_not_repeated_in_later_attempts(respx_mock):
    api = serve_adzuna(respx_mock, {"Data Analyst": titles("a", 2)})
    first = run_fetch(model_says(tool_call("Data Analyst"), tool_call("data analyst")))
    assert api.call_count == 1 and any("1 repeated search" in lim for lim in first["limitations"])

    later = search_state(fetch_attempts=1, search_log=first["search_log"], postings=first["postings"])
    second = run_fetch(model_says(tool_call("Data Analyst")), later)
    assert api.call_count == 1  # not sent again
    assert len(second["postings"]) == 2 and second["fetch_attempts"] == 2


def test_each_attempt_counts_exactly_one(respx_mock):
    serve_adzuna(respx_mock)
    assert run_fetch(model_says(tool_call("Data Analyst")), search_state())["fetch_attempts"] == 1
    assert run_fetch(model_says(tool_call("Data Analyst")), search_state(fetch_attempts=2))["fetch_attempts"] == 3


# ---------------------------------------------------- the model made no tool call


def test_no_tool_call_means_no_postings_and_an_error_never_a_fallback_search(respx_mock):
    api = serve_adzuna(respx_mock, {"Data Analyst": titles("a", 3)})
    updates = run_fetch(FakeLLM(tools=[AIMessage(content="I could search for you.")]))
    assert api.call_count == 0  # the node does not search on its own
    assert updates["postings"] == []
    assert any("no valid tool call" in e for e in updates["errors"])
    assert updates["fetch_attempts"] == 1


def test_postings_written_in_the_models_text_are_never_used(respx_mock):
    serve_adzuna(respx_mock)
    fabricated = "Found: Data Analyst at Acme, 90k, https://acme.example/job/1 and Senior Data Analyst at Foo."
    updates = run_fetch(FakeLLM(tools=[AIMessage(content=fabricated)]))
    assert updates["postings"] == []
    assert "Acme" not in json.dumps(updates, default=str)


def test_earlier_postings_survive_an_attempt_that_finds_nothing(respx_mock):
    serve_adzuna(respx_mock)
    earlier = [JobPosting.model_validate({"job_id": "old", "title": "Data Analyst", "source_url": "https://x.example/old"})]
    updates = run_fetch(FakeLLM(tools=[AIMessage(content="")]), search_state(postings=earlier, fetch_attempts=1))
    assert [p.job_id for p in updates["postings"]] == ["old"] and updates["fetch_attempts"] == 2


# ------------------------------------------------------------------ deduplication


def test_the_same_job_returned_by_two_queries_is_kept_once(respx_mock):
    serve_adzuna(respx_mock, {"Data Analyst": [raw_posting("1"), raw_posting("2")], "Business Analyst": [raw_posting("2", "Data Analyst"), raw_posting("3", "Business Analyst")]})
    state = search_state(search_plan=make_plan(title_variants=["Data Analyst", "Business Analyst"]))
    updates = run_fetch(model_says(tool_call("Data Analyst"), tool_call("Business Analyst")), state)
    assert sorted(p.job_id for p in updates["postings"]) == ["1", "2", "3"]
    assert [e["duplicates"] for e in updates["search_log"]] == [0, 1]


def test_the_source_url_is_the_fallback_identity(respx_mock):
    same_url = "https://www.adzuna.example/jobs/land/ad/shared"
    serve_adzuna(
        respx_mock,
        {"Data Analyst": [
            raw_posting("1", redirect_url=same_url + "?se=abc&utm=1"),
            raw_posting("2", redirect_url=same_url + "/?se=zzz"),  # different id, same page
            raw_posting("3"),
        ]},
    )  # fmt: skip
    updates = run_fetch(model_says(tool_call("Data Analyst")))
    assert [p.job_id for p in updates["postings"]] == ["1", "3"]
    assert updates["search_log"][0]["duplicates"] == 1


def test_postings_from_an_earlier_attempt_are_not_added_again(respx_mock):
    serve_adzuna(respx_mock, {"Data Analyst": [raw_posting("1"), raw_posting("2")]})
    first = run_fetch(model_says(tool_call("Data Analyst", page=1)))
    state = search_state(fetch_attempts=1, postings=first["postings"], search_log=first["search_log"])
    second = run_fetch(model_says(tool_call("Data Analyst", page=2)), state)  # new page, same jobs
    assert [p.job_id for p in second["postings"]] == ["1", "2"]
    assert second["search_log"][0]["duplicates"] == 2 and second["search_log"][0]["new_unique"] == 0


def test_helper_functions():
    assert canonical_url("https://Www.Example.com/a/b/?x=1#frag") == "https://www.example.com/a/b"
    p = JobPosting.model_validate({"job_id": "9", "title": "t", "source_url": "https://e.com/x/?s=1"})
    assert posting_keys(p) == {"id:adzuna:9", "url:https://e.com/x"}
    assert matches_a_variant("Senior Data Analysts (SQL)", ["Data Analyst"])  # plural and extra words
    assert matches_a_variant("Analyst, Data & Insights", ["data analyst"])  # any word order
    assert not matches_a_variant("Data Scientist", ["Data Analyst"])
    assert not matches_a_variant("Anything", [])


# ---------------------------------------------------- missing and malformed data


def test_malformed_results_are_counted_reported_and_the_rest_kept(respx_mock):
    serve_adzuna(
        respx_mock,
        {"Data Analyst": [
            raw_posting("ok"),
            raw_posting("no-title", title=""),
            raw_posting("no-url", redirect_url=None),
            raw_posting(None),
            "not an object",
        ]},
    )  # fmt: skip
    updates = run_fetch(model_says(tool_call("Data Analyst")))
    assert [p.job_id for p in updates["postings"]] == ["ok"]
    assert updates["search_log"][0]["malformed"] == 4
    assert any("4 result(s) were malformed" in lim for lim in updates["limitations"])


def test_a_posting_that_fails_revalidation_is_counted_not_hidden():
    @lc_tool(TOOL_NAME, args_schema=AdzunaSearchInput)
    def stub(what: str, where=None, country=None, page=1, results_per_page=20):
        """Stub."""
        good = JobPosting.model_validate(
            {"job_id": "1", "title": "Data Analyst", "source_url": "https://x.example/1"}
        ).model_dump(mode="json")
        return {"ok": True, "total_count": 5, "postings": [good, {"job_id": "2"}, "junk"], "skipped_results": 1,
                "salaries_withheld": 0, "salaries_invalid": 0, "limitations": [], "assumptions": [], "error": None}  # fmt: skip

    updates = run_fetch(model_says(tool_call("Data Analyst")), tool=stub)
    assert [p.job_id for p in updates["postings"]] == ["1"]
    assert updates["search_log"][0]["malformed"] == 3  # one skipped by the client + two that failed here


def test_a_tool_returning_something_unexpected_is_an_error_not_a_crash():
    @lc_tool(TOOL_NAME, args_schema=AdzunaSearchInput)
    def broken(what: str, where=None, country=None, page=1, results_per_page=20):
        """Broken."""
        return {"surprise": True}

    updates = run_fetch(model_says(tool_call("Data Analyst")), tool=broken)
    assert updates["postings"] == [] and any("unexpected result" in e for e in updates["errors"])


def test_a_tool_that_raises_is_recorded_without_crashing():
    @lc_tool(TOOL_NAME, args_schema=AdzunaSearchInput)
    def exploding(what: str, where=None, country=None, page=1, results_per_page=20):
        """Explodes."""
        raise RuntimeError(f"cannot reach https://api.adzuna.com/x?app_id={API_ID}&app_key={API_KEY}")

    updates = run_fetch(model_says(tool_call("Data Analyst")), tool=exploding)
    assert any("RuntimeError" in e for e in updates["errors"])
    assert API_ID not in json.dumps(updates, default=str) and API_KEY not in json.dumps(updates, default=str)


def test_employer_location_url_and_dates_are_preserved(respx_mock):
    serve_adzuna(respx_mock, {"Data Analyst": [raw_posting("7", company={"display_name": "Acme Ltd"})]})
    [posting] = run_fetch(model_says(tool_call("Data Analyst")))["postings"]
    assert posting.employer == "Acme Ltd" and posting.location == "Bangalore, India"
    assert str(posting.source_url) == "https://www.adzuna.example/jobs/land/ad/7"
    assert posting.posted_at.year == 2026 and posting.source_name == "Adzuna"


def test_irrelevant_results_are_excluded_and_counted(respx_mock):
    serve_adzuna(respx_mock, {"Data Analyst": [raw_posting("1"), raw_posting("2", "Plumber"), raw_posting("3", "Data Scientist")]})
    updates = run_fetch(model_says(tool_call("Data Analyst")))
    assert [p.job_id for p in updates["postings"]] == ["1"]
    assert updates["search_log"][0]["irrelevant"] == 2
    assert any("2 result(s) matched none of the title variants" in lim for lim in updates["limitations"])


# ------------------------------------------------------------------ recency window


def test_postings_older_than_the_window_are_excluded_and_undated_ones_flagged(respx_mock):
    serve_adzuna(
        respx_mock,
        {"Data Analyst": [
            raw_posting("new"),
            raw_posting("old", created="2026-06-01T00:00:00Z"),  # > 90 days before FIXED_NOW
            raw_posting("undated", created=None),
        ]},
    )  # fmt: skip
    updates = run_fetch(model_says(tool_call("Data Analyst")))
    assert sorted(p.job_id for p in updates["postings"]) == ["new", "undated"]
    text = " ".join(updates["limitations"])
    assert "1 result(s) older than 90 days" in text and "no posting date" in text


def test_without_a_window_old_postings_are_kept(respx_mock):
    serve_adzuna(respx_mock, {"Data Analyst": [raw_posting("old", created="2020-01-01T00:00:00Z")]})
    state = search_state(search_plan=make_plan(max_days_old=None))
    assert len(run_fetch(model_says(tool_call("Data Analyst")), state)["postings"]) == 1


# ------------------------------------------------ totals tracked apart from postings


def test_total_matches_are_tracked_separately_from_unique_postings(respx_mock):
    api = serve_adzuna(respx_mock)
    answers = iter([(120, titles("a", 2)), (80, titles("b", 1, "Business Analyst"))])  # a total per query

    def handler(request):
        total, items = next(answers)
        return httpx.Response(200, json={"count": total, "results": items})

    api.side_effect = handler
    state = search_state(search_plan=make_plan(title_variants=["Data Analyst", "Business Analyst"]))
    updates = run_fetch(model_says(tool_call("Data Analyst"), tool_call("Business Analyst")), state)
    assert updates["total_matching_postings"] == 120  # the largest single-query total; not 200
    assert len(updates["postings"]) == 3  # what will actually be analysed
    assert [e["total_count"] for e in updates["search_log"]] == [120, 80]


def test_an_earlier_total_is_never_lowered_or_lost(respx_mock):
    serve_adzuna(respx_mock, {"Data Analyst": titles("a", 1)}, total=50)
    assert run_fetch(model_says(tool_call("Data Analyst")), search_state(total_matching_postings=500))["total_matching_postings"] == 500


def test_a_missing_total_stays_unknown_and_is_reported(respx_mock):
    serve_adzuna(respx_mock, {"Data Analyst": titles("a", 1)}, total=None)
    updates = run_fetch(model_says(tool_call("Data Analyst")))
    assert updates["total_matching_postings"] is None
    assert any("no total match count" in lim for lim in updates["limitations"])


# ------------------------------------------------------- API failures do not crash


@pytest.mark.parametrize(
    "failure",
    [httpx.Response(500, text="boom"), httpx.Response(429), httpx.Response(401, text=f"app_key={API_KEY}"), httpx.ReadTimeout("t"), httpx.ConnectError("c")],
    ids=["500", "429", "401", "timeout", "connect"],
)
def test_api_failures_are_recorded_and_good_searches_still_count(respx_mock, failure):
    api = serve_adzuna(respx_mock)

    def handler(request):
        if request.url.params["what"] == "Business Analyst":
            if isinstance(failure, Exception):
                raise failure
            return failure
        return httpx.Response(200, json={"count": 10, "results": titles("a", 2)})

    api.side_effect = handler
    state = search_state(search_plan=make_plan(title_variants=["Data Analyst", "Business Analyst"]))
    updates = run_fetch(model_says(tool_call("Data Analyst"), tool_call("Business Analyst")), state)

    assert len(updates["postings"]) == 2 and updates["fetch_attempts"] == 1  # no crash, progress kept
    assert any("Business Analyst" in e and "failed" in e for e in updates["errors"])
    failed = [e for e in updates["search_log"] if not e["ok"]]
    assert len(failed) == 1 and failed[0]["error"]
    blob = json.dumps(updates, default=str)
    assert API_ID not in blob and API_KEY not in blob


def test_a_failed_query_may_be_tried_again_later(respx_mock):
    serve_adzuna(respx_mock, {"Data Analyst": titles("a", 1)})
    failed_log = [{"attempt": 1, "what": "Data Analyst", "where": "Bangalore", "country": "in", "page": 1, "ok": False}]
    updates = run_fetch(model_says(tool_call("Data Analyst")), search_state(fetch_attempts=1, search_log=failed_log))
    assert len(updates["postings"]) == 1  # only successful queries count as already run


# ----------------------------------------------- shortfall, notes and the router helpers


def test_the_shortfall_is_reported_only_on_the_last_attempt(respx_mock):
    serve_adzuna(respx_mock, {"Data Analyst": titles("a", 1)})
    early = run_fetch(model_says(tool_call("Data Analyst")), search_state(fetch_attempts=0))
    assert not any("fewer than the" in lim for lim in early.get("limitations", []))
    last = run_fetch(model_says(tool_call("Data Analyst")), search_state(fetch_attempts=2))
    assert any("after 3 fetch attempt(s)" in lim and "fewer than the 3 wanted" in lim for lim in last["limitations"])


def test_previous_notes_are_not_repeated(respx_mock):
    serve_adzuna(respx_mock, {"Data Analyst": [raw_posting("1"), raw_posting("2", "Plumber")]})
    first = run_fetch(model_says(tool_call("Data Analyst")))
    again = run_fetch(
        model_says(tool_call("Data Analyst")),
        search_state(limitations=first["limitations"], errors=first.get("errors", [])),
    )
    assert "limitations" not in again  # the same notes are already on record


def test_the_node_returns_only_a_partial_update(respx_mock):
    serve_adzuna(respx_mock, {"Data Analyst": titles("a", 1)})
    updates = run_fetch(model_says(tool_call("Data Analyst")))
    assert set(updates) <= {
        "postings", "total_matching_postings", "fetch_attempts", "search_log", "errors", "limitations",
        "adzuna_requests_used", "search_budget_exhausted",
    }  # fmt: skip
    assert json.loads(json.dumps(updates["search_log"])) == updates["search_log"]  # plain JSON data


def test_without_a_plan_or_request_it_reports_and_does_not_call_the_model():
    llm = FakeLLM(tools=[])
    state = search_state()
    del state["search_plan"]
    updates = run_fetch(llm, state)
    assert llm.tool_model_calls == 0 and updates["fetch_attempts"] == 1
    assert any("without a hiring request and a search plan" in e for e in updates["errors"])


def test_credentials_never_appear_in_the_update(respx_mock):
    serve_adzuna(respx_mock, {"Data Analyst": titles("a", 2)})
    assert API_ID not in repr(run_fetch(model_says(tool_call("Data Analyst"))))


@pytest.mark.parametrize(
    "attempts, retries, expected",
    [(0, 2, True), (1, 2, True), (2, 2, True), (3, 2, False), (1, 0, False), (1, 1, True), (2, 1, False)],
)
def test_retries_remaining_allows_at_most_max_retries_after_the_first_fetch(attempts, retries, expected):
    state = search_state(fetch_attempts=attempts, max_fetch_retries=retries)
    assert retries_remaining(state) is expected


def test_retries_remaining_is_false_without_a_plan_and_enough_postings_uses_the_threshold():
    bare = search_state()
    del bare["search_plan"]
    assert retries_remaining(bare) is False and enough_postings(bare) is False

    one = JobPosting.model_validate({"job_id": "1", "title": "t", "source_url": "https://x.example/1"})
    assert not enough_postings(search_state(postings=[one]))  # needs 3
    assert enough_postings(search_state(postings=[one] * 3))
