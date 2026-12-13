"""The report's Search activity section: every executed search, with measured counts only.

Covers the builder (activity.py), the extra data fetch_jobs now logs, the schemas, the Markdown and
JSON rendering, backward compatibility with older reports, and credential safety. All Adzuna and
Gemini traffic is mocked; the autouse guard in conftest.py fails any test that opens a real connection.
"""

import json
import logging

import httpx
import pytest
from pydantic import ValidationError

from talent_scout.activity import build_search_activity, unreconciled_searches
from talent_scout.nodes.fetch_jobs import make_fetch_jobs_node
from talent_scout.render import brief_to_json, brief_to_markdown, save_brief
from talent_scout.schemas import MarketBrief, SearchActivity, SearchRecord
from talent_scout.tools.adzuna_tool import make_adzuna_search_tool
from tests.fakes import (
    API_ID,
    API_KEY,
    FIXED_NOW,
    FakeLLM,
    ai_calls,
    build_test_graph,
    follow_plan,
    make_client,
    make_plan,
    plan_draft,
    raw_posting,
    search_state,
    serve_adzuna,
    tool_call,
)
from tests.test_graph_analysis import llm_for, results, start
from tests.test_render import real_brief

SEARCH_URL = "https://api.adzuna.com/v1/api/jobs/in/search/1"


def entry(**overrides):
    """A search_log entry as fetch_jobs now writes it (one successful search of 20 results)."""
    base = {
        "attempt": 1, "what": "Data Analyst", "where": "Bangalore", "country": "in", "page": 1,
        "results_per_page": 20, "ok": True, "total_count": 512, "returned": 20, "malformed": 0,
        "duplicates": 0, "irrelevant": 0, "too_old": 0, "new_unique": 20, "salaries_withheld": 0,
        "salaries_invalid": 0, "error": None, "raw_returned": 20, "http_requests": 1,
        "requests_used_after": 1, "requests_max": 8, "budget_exhausted_after": False,
    }  # fmt: skip
    base.update(overrides)
    return base


def build(log, **overrides):
    options = dict(
        requests_used=len(log), budget_exhausted=False, searches_not_run_for_budget=0,
        unique_postings_analysed=20, api_total_matching_postings=512, fetch_attempts=1,
    )  # fmt: skip
    options.update(overrides)
    return build_search_activity(log, **options)


# ================================================================ the builder: field mapping


def test_every_requested_field_of_a_search_is_preserved():
    log = [entry(
        what="Business Data Analyst", where="Bangalore", country="in", page=2, results_per_page=15,
        total_count=410, raw_returned=15, returned=14, malformed=1, duplicates=3, irrelevant=4, too_old=2,
        new_unique=5, http_requests=2, requests_used_after=3, requests_max=8, budget_exhausted_after=False,
    )]  # fmt: skip
    record = build(log).searches[0]
    assert (record.number, record.attempt) == (1, 1)
    assert (record.keyword, record.location, record.country, record.page) == ("Business Data Analyst", "Bangalore", "in", 2)
    assert record.results_requested == 15 and record.api_total_count == 410
    assert record.raw_results_returned == 15
    assert (record.malformed_skipped, record.duplicates_removed, record.irrelevant_removed) == (1, 3, 4)
    assert (record.out_of_date_removed, record.unique_relevant_retained) == (2, 5)
    assert record.http_requests == 2 and record.budget_exhausted_after is False
    assert record.succeeded and record.error is None and record.reconciles is True


def test_searches_are_numbered_in_the_order_they_ran_and_keep_their_attempt():
    activity = build([entry(what="A"), entry(what="B", attempt=2), entry(what="C", attempt=2)])
    assert [(r.number, r.attempt, r.keyword) for r in activity.searches] == [(1, 1, "A"), (2, 2, "B"), (3, 2, "C")]


def test_a_search_without_a_location_keeps_none():
    assert build([entry(where=None)]).searches[0].location is None


def test_totals_are_the_sums_over_successful_searches():
    log = [
        entry(what="A", raw_returned=20, returned=20, malformed=0, duplicates=2, irrelevant=5, too_old=3, new_unique=10),
        entry(what="B", raw_returned=20, returned=19, malformed=1, duplicates=6, irrelevant=1, too_old=0, new_unique=12),
    ]
    activity = build(log, unique_postings_analysed=22)
    assert activity.raw_results_returned == 40 and activity.malformed_skipped == 1
    assert activity.duplicates_removed == 8 and activity.irrelevant_removed == 6 and activity.out_of_date_removed == 3
    assert activity.unique_relevant_retained == 22
    assert activity.all_searches_reconcile is True and unreconciled_searches(activity) == []


def test_api_total_matches_stay_separate_from_the_analysed_count_and_are_never_summed():
    activity = build([entry(total_count=512), entry(what="B", total_count=410)], api_total_matching_postings=512, unique_postings_analysed=18)
    assert activity.api_total_matching_postings == 512  # the largest single total, as the analysis reports it
    assert activity.unique_postings_analysed == 18
    assert [r.api_total_count for r in activity.searches] == [512, 410]  # per search, as Adzuna said
    assert activity.api_total_matching_postings != sum(r.api_total_count for r in activity.searches)


def test_an_unknown_api_total_stays_none():
    activity = build([entry(total_count=None)], api_total_matching_postings=None)
    assert activity.searches[0].api_total_count is None and activity.api_total_matching_postings is None


# ================================================================ nothing is invented


def test_a_missing_duplicate_count_is_none_not_zero():
    legacy = {"ok": True, "what": "Data Analyst", "page": 1, "country": "in", "total_count": 5, "returned": 5}
    record = build([legacy]).searches[0]
    assert record.duplicates_removed is None and record.irrelevant_removed is None
    assert record.raw_results_returned is None and record.reconciles is None  # not derivable without every bucket


def test_a_legacy_entry_with_every_bucket_but_no_raw_count_gets_the_exact_sum_not_an_estimate():
    legacy = entry(raw_returned=None, malformed=1, duplicates=2, irrelevant=3, too_old=4, new_unique=5, returned=14)
    del legacy["raw_returned"]
    record = build([legacy]).searches[0]
    assert record.raw_results_returned == 15  # 1 + 2 + 3 + 4 + 5: each result is in exactly one bucket


def test_the_minimal_entries_other_tests_use_do_not_break_the_builder():
    activity = build([{"ok": True, "salaries_withheld": 5}], unique_postings_analysed=0, api_total_matching_postings=None)
    record = activity.searches[0]
    assert record.keyword == "" and record.page == 1 and record.http_requests is None
    assert activity.raw_results_returned == 0  # nothing recorded, nothing counted


def test_http_requests_not_recorded_is_none_and_the_total_falls_back_only_when_every_value_is_known():
    log = [entry(http_requests=None), entry(what="B", http_requests=2)]
    assert [r.http_requests for r in build(log, requests_used=None).searches] == [None, 2]
    assert build(log, requests_used=None).http_requests_used is None  # cannot be added up honestly
    full = [entry(http_requests=1), entry(what="B", http_requests=2)]
    assert build(full, requests_used=None).http_requests_used == 3  # a sum of recorded values
    assert build(full, requests_used=7).http_requests_used == 7  # the run's own counter wins


def test_a_bool_or_negative_number_is_not_a_count():
    record = build([entry(duplicates=True, http_requests=-1, total_count=-5, raw_returned=True, irrelevant=0)]).searches[0]
    assert record.duplicates_removed is None and record.http_requests is None and record.api_total_count is None


# ================================================================ failures, budget, reconciliation


def test_a_failed_search_keeps_its_error_and_has_no_result_counts():
    failed = entry(ok=False, total_count=None, returned=0, new_unique=0, raw_returned=None, error="AdzunaHTTPError: Adzuna returned HTTP 500", http_requests=1)
    activity = build([entry(), failed], unique_postings_analysed=20)
    record = activity.searches[1]
    assert not record.succeeded and record.error == "AdzunaHTTPError: Adzuna returned HTTP 500"
    assert record.raw_results_returned is None and record.duplicates_removed is None and record.api_total_count is None
    assert record.http_requests == 1  # the failed request still consumed budget
    assert (activity.searches_succeeded, activity.searches_failed) == (1, 1)
    assert activity.raw_results_returned == 20  # the failed search adds nothing to the totals
    assert record.reconciles is None


def test_credentials_in_a_logged_error_are_redacted_and_long_errors_are_cut():
    leaky = f"boom https://api.adzuna.com/x?app_id={API_ID}&app_key={API_KEY} " + "x" * 600
    record = build([entry(ok=False, error=leaky)]).searches[0]
    assert API_ID not in record.error and API_KEY not in record.error and len(record.error) <= 300


def test_budget_state_is_reported():
    log = [entry(budget_exhausted_after=False, requests_used_after=7), entry(what="B", budget_exhausted_after=True, requests_used_after=8, requests_max=8)]
    activity = build(log, requests_used=8, budget_exhausted=True, searches_not_run_for_budget=2)
    assert activity.budget_exhausted is True and activity.http_requests_used == 8 and activity.http_request_budget == 8
    assert activity.searches_not_run_for_budget == 2
    assert [r.budget_exhausted_after for r in activity.searches] == [False, True]


def test_an_unrecorded_budget_flag_is_none():
    assert build([entry(budget_exhausted_after=None)]).searches[0].budget_exhausted_after is None


def test_counts_that_do_not_add_up_are_flagged_not_hidden():
    activity = build([entry(), entry(what="B", raw_returned=21)])  # 21 returned but only 20 accounted for
    assert activity.searches[0].reconciles is True and activity.searches[1].reconciles is False
    assert activity.all_searches_reconcile is False and unreconciled_searches(activity) == [2]


def test_no_search_and_no_fetch_attempt_means_no_section_but_an_attempt_without_searches_is_recorded():
    assert build([], fetch_attempts=0, requests_used=None) is None
    empty = build([], fetch_attempts=1, requests_used=0, unique_postings_analysed=0, api_total_matching_postings=None)
    assert empty.searches == [] and empty.searches_succeeded == 0 and empty.http_requests_used == 0


# ================================================================ the schema


def test_the_models_reject_unknown_fields_and_impossible_counts():
    good = build([entry()]).searches[0].model_dump()
    assert SearchRecord.model_validate(good)
    with pytest.raises(ValidationError):
        SearchRecord.model_validate({**good, "surprise": 1})
    with pytest.raises(ValidationError):
        SearchRecord.model_validate({**good, "duplicates_removed": -1})
    with pytest.raises(ValidationError):
        SearchRecord.model_validate({**good, "number": 0})
    with pytest.raises(ValidationError):
        SearchActivity.model_validate({"searches_succeeded": -1, "searches_failed": 0})


def test_the_reconciles_property_is_not_part_of_the_stored_data():
    assert "reconciles" not in build([entry()]).searches[0].model_dump()


# ================================================================ fetch_jobs now logs what the report needs


def run_node(llm_calls, client, state=None):
    node = make_fetch_jobs_node(FakeLLM(tools=[ai_calls(*llm_calls)]), make_adzuna_search_tool(client), clock=lambda: FIXED_NOW)
    return node(state if state is not None else search_state(search_plan=make_plan(title_variants=["Data Analyst", "BI Analyst", "Reporting Analyst"])))


def test_each_log_entry_records_its_raw_count_its_requests_and_the_budget(respx_mock):
    serve_adzuna(respx_mock, {"Data Analyst": [raw_posting("a"), raw_posting("b")], "BI Analyst": [raw_posting("c", "BI Analyst")]}, total=77)
    updates = run_node([tool_call("Data Analyst", country="in"), tool_call("BI Analyst", country="in")], make_client(max_requests=8))
    first, second = updates["search_log"]
    assert (first["raw_returned"], first["new_unique"], first["total_count"]) == (2, 2, 77)
    assert (first["http_requests"], first["requests_used_after"], first["requests_max"], first["budget_exhausted_after"]) == (1, 1, 8, False)
    assert (second["raw_returned"], second["http_requests"], second["requests_used_after"]) == (1, 1, 2)


def test_raw_results_equal_the_sum_of_what_became_of_each_result(respx_mock):
    old = raw_posting("o1", created="2026-01-01T00:00:00Z")  # outside the 90-day window
    mixed = [raw_posting("a"), raw_posting("b"), raw_posting("a"), raw_posting("x", "Plumber"), old, raw_posting("", "Data Analyst")]
    serve_adzuna(respx_mock, {"Data Analyst": mixed})
    log = run_node([tool_call("Data Analyst", country="in")], make_client())["search_log"][0]
    assert log["raw_returned"] == 6
    assert (log["new_unique"], log["duplicates"], log["irrelevant"], log["too_old"], log["malformed"]) == (2, 1, 1, 1, 1)
    assert log["raw_returned"] == log["malformed"] + log["duplicates"] + log["irrelevant"] + log["too_old"] + log["new_unique"]


def test_duplicates_are_counted_as_measured_across_searches(respx_mock):
    same = [raw_posting("a"), raw_posting("b")]
    serve_adzuna(respx_mock, {"Data Analyst": same, "BI Analyst": [*same, raw_posting("c", "BI Analyst")]})
    first, second = run_node([tool_call("Data Analyst", country="in"), tool_call("BI Analyst", country="in")], make_client())["search_log"]
    assert (first["duplicates"], first["new_unique"]) == (0, 2)
    assert (second["duplicates"], second["new_unique"], second["raw_returned"]) == (2, 1, 3)


def test_retries_are_counted_in_the_searchs_http_requests(respx_mock):
    route = respx_mock.get(SEARCH_URL).mock(side_effect=[httpx.Response(500), httpx.Response(500), httpx.Response(200, json={"count": 1, "results": [raw_posting("a")]})])
    log = run_node([tool_call("Data Analyst", country="in")], make_client(max_retries=3, max_requests=8))["search_log"][0]
    assert route.call_count == 3 and log["ok"] and log["http_requests"] == 3 and log["requests_used_after"] == 3


def test_a_failed_search_is_logged_with_the_requests_it_used_and_no_result_counts(respx_mock):
    respx_mock.get(SEARCH_URL).respond(401, text="no")
    log = run_node([tool_call("Data Analyst", country="in")], make_client())["search_log"][0]
    assert log["ok"] is False and log["http_requests"] == 1 and log["raw_returned"] is None and log["error"]
    assert API_KEY not in json.dumps(log) and API_ID not in json.dumps(log)


def test_the_search_that_spends_the_last_request_is_marked_and_the_rest_are_counted_as_not_run(respx_mock):
    serve_adzuna(respx_mock, {"Data Analyst": [raw_posting("a")], "BI Analyst": [raw_posting("b", "BI Analyst")]})
    updates = run_node(
        [tool_call("Data Analyst", country="in"), tool_call("BI Analyst", country="in"), tool_call("Reporting Analyst", country="in")],
        make_client(max_requests=2),
    )
    assert [e["budget_exhausted_after"] for e in updates["search_log"]] == [False, True]
    assert len(updates["search_log"]) == 2 and updates["searches_not_run_for_budget"] == 1


def test_a_search_blocked_by_an_empty_budget_is_logged_with_zero_requests(respx_mock):
    serve_adzuna(respx_mock, {"Data Analyst": [raw_posting("a")]})
    client = make_client(max_requests=1)
    client.search("warm-up", country="in")
    log = run_node([tool_call("Data Analyst", country="in")], client)["search_log"][0]
    assert log["ok"] is False and log["http_requests"] == 0 and log["budget_exhausted_after"] is True
    assert "AdzunaBudgetExceeded" in log["error"]


def test_the_not_run_count_accumulates_across_attempts(respx_mock):
    serve_adzuna(respx_mock, {"Data Analyst": [raw_posting("a")]})
    updates = run_node(
        [tool_call("Data Analyst", country="in"), tool_call("BI Analyst", country="in")],
        make_client(max_requests=1),
        state=search_state(search_plan=make_plan(title_variants=["Data Analyst", "BI Analyst"]), searches_not_run_for_budget=3),
    )
    assert updates["searches_not_run_for_budget"] == 4


def test_the_tool_reports_the_requests_of_each_call_not_the_clients_running_total(respx_mock):
    respx_mock.get(SEARCH_URL).respond(200, json={"count": 1, "results": [raw_posting("a")]})
    client = make_client()
    client.search("warm-up", country="in")  # one request made before the tool is used
    result = make_adzuna_search_tool(client).invoke({"what": "Data Analyst", "country": "in"})
    assert result["http_requests"] == 1 and result["requests_used"] == 2


# ================================================================ the whole graph produces the section


def run_graph(respx_mock, *, client=None, plan=None, tools=None, serve=None, total=312, min_postings=3):
    serve_adzuna(respx_mock, serve if serve is not None else {"Data Analyst": results(20)}, total=total)
    llm = llm_for(plan=[plan or plan_draft(country="in")], **({"tools": tools} if tools else {}))
    result = start(build_test_graph(llm, min_postings=min_postings, search_client=client or make_client()))
    return result, result["market_brief"]


def test_the_final_brief_carries_the_search_activity(respx_mock):
    result, brief = run_graph(respx_mock)
    activity = brief.search_activity
    assert activity is not None and len(activity.searches) == 1
    record = activity.searches[0]
    assert (record.keyword, record.location, record.country, record.page, record.results_requested) == ("Data Analyst", "Bangalore", "in", 1, 20)
    assert record.api_total_count == 312 and record.raw_results_returned == 20 and record.unique_relevant_retained == 20
    assert record.http_requests == 1 and activity.http_requests_used == 1 and activity.http_request_budget == 8
    assert activity.budget_exhausted is False and activity.all_searches_reconcile is True
    assert activity.unique_postings_analysed == len(result["postings"]) == 20


def test_api_matches_and_analysed_postings_are_two_different_numbers_in_the_report(respx_mock):
    _, brief = run_graph(respx_mock, total=312)
    activity = brief.search_activity
    assert activity.api_total_matching_postings == 312 == brief.analysis.demand.total_matching_postings
    assert activity.unique_postings_analysed == 20 == brief.analysis.demand.postings_analysed
    md = brief_to_markdown(brief)
    assert "at least **312**" in md and "Unique relevant postings analysed: **20**" in md


def test_duplicates_across_searches_are_counted_from_the_log_in_the_report(respx_mock):
    # Two title variants are searched; the second returns the very same five postings as the first.
    _, brief = run_graph(
        respx_mock,
        plan=plan_draft(["Business Data Analyst"], country="in"),
        tools=[follow_plan(2)],
        serve={"Data Analyst": results(5, prefix="a"), "Business Data Analyst": results(5, prefix="a", title="Business Data Analyst")},
    )
    first, second = brief.search_activity.searches
    assert (first.duplicates_removed, first.unique_relevant_retained) == (0, 5)
    assert (second.duplicates_removed, second.unique_relevant_retained, second.raw_results_returned) == (5, 0, 5)
    assert brief.search_activity.duplicates_removed == 5 and brief.search_activity.unique_relevant_retained == 5


def test_an_exhausted_budget_shows_in_the_activity_and_the_limitations(respx_mock):
    _, brief = run_graph(respx_mock, client=make_client(max_requests=1), min_postings=50)
    activity = brief.search_activity
    assert activity.budget_exhausted is True and activity.http_requests_used == 1 and activity.http_request_budget == 1
    assert activity.searches[0].budget_exhausted_after is True
    assert any("Adzuna request budget exhausted" in lim for lim in brief.run_notes.limitations)


def test_evidence_references_are_unchanged_by_the_new_section(respx_mock):
    result, brief = run_graph(respx_mock)
    analysed_ids = {p.job_id for p in result["postings"]}
    assert brief.insights and all(set(i.evidence_posting_ids) <= analysed_ids for i in brief.insights)
    without = brief.model_copy(update={"search_activity": None})
    assert [i.evidence_posting_ids for i in without.insights] == [i.evidence_posting_ids for i in brief.insights]
    with_section = brief_to_markdown(brief)
    section = with_section[with_section.index("## Search activity") : with_section.index("## Run notes")]
    assert with_section.replace(section, "") == brief_to_markdown(without)  # the new section is the only difference


def test_the_brief_with_search_activity_survives_the_checkpointer_without_warnings(respx_mock, caplog):
    caplog.set_level(logging.WARNING)
    _, brief = run_graph(respx_mock)
    assert brief.search_activity is not None
    assert not [r for r in caplog.records if "msgpack" in r.getMessage().lower() or "unregistered" in r.getMessage().lower()]


# ================================================================ rendering


def sample_activity() -> SearchActivity:
    log = [
        entry(what="Data Analyst", total_count=512, raw_returned=20, returned=20, duplicates=0, irrelevant=8, too_old=4, new_unique=8, http_requests=1, requests_used_after=1),
        entry(what="BI | Analyst", page=2, total_count=410, raw_returned=20, returned=19, malformed=1, duplicates=3, irrelevant=6, too_old=2, new_unique=8, http_requests=2, requests_used_after=3),
        entry(what="Reporting Analyst", ok=False, total_count=None, raw_returned=None, returned=0, new_unique=0, error="AdzunaHTTPError: Adzuna returned HTTP 500", http_requests=4, requests_used_after=7, budget_exhausted_after=False),
        entry(what="Insights Analyst", total_count=90, raw_returned=5, returned=5, irrelevant=0, too_old=0, new_unique=5, http_requests=1, requests_used_after=8, budget_exhausted_after=True),
    ]
    return build(log, requests_used=8, budget_exhausted=True, searches_not_run_for_budget=1, unique_postings_analysed=21, api_total_matching_postings=512)


def brief_with(activity):
    return real_brief().model_copy(update={"search_activity": activity})


def test_markdown_has_a_search_activity_section_between_market_data_and_run_notes():
    md = brief_to_markdown(brief_with(sample_activity()))
    headings = [line for line in md.splitlines() if line.startswith("## ")]
    assert headings[-3:] == ["## Market data", "## Search activity", "## Run notes"]


def test_markdown_summary_lines_are_accurate():
    md = brief_to_markdown(brief_with(sample_activity()))
    assert "Searches executed: **4** (3 succeeded, 1 failed)" in md
    assert "Adzuna HTTP requests used: **8** of 8 (retries and failed requests count)" in md
    assert "Request budget exhausted: **Yes**, searching stopped there; 1 further search(es) the model asked for were not run" in md
    assert "Results returned by Adzuna: **45**, of which 1 malformed (skipped), 3 duplicate(s) removed, 14 irrelevant removed, 6 out of date removed, leaving **21** unique relevant postings retained" in md
    assert "Unique relevant postings analysed: **21**" in md
    assert "Matching postings Adzuna reported: at least **512** (any date, queries overlap; a lower bound, not the number analysed)" in md


def test_markdown_table_shows_every_column_and_one_row_per_search():
    md = brief_to_markdown(brief_with(sample_activity()))
    header = "| # | Attempt | Keyword | Location | Country | Page | Requested | API total | Returned | Malformed | Duplicates | Irrelevant | Out of date | Retained | HTTP requests | Budget used up |"
    assert header in md
    assert "| 1 | 1 | Data Analyst | Bangalore | IN | 1 | 20 | 512 | 20 | 0 | 0 | 8 | 4 | 8 | 1 | No |" in md
    assert "| 2 | 1 | BI \\| Analyst | Bangalore | IN | 2 | 20 | 410 | 20 | 1 | 3 | 6 | 2 | 8 | 2 | No |" in md  # a pipe cannot break the table
    assert "| 4 | 1 | Insights Analyst | Bangalore | IN | 1 | 20 | 90 | 5 | 0 | 0 | 0 | 0 | 5 | 1 | Yes |" in md


def test_a_failed_search_shows_dashes_not_zeros_and_its_error():
    md = brief_to_markdown(brief_with(sample_activity()))
    assert "| 3 | 1 | Reporting Analyst | Bangalore | IN | 1 | 20 | – | – | – | – | – | – | – | 4 | No |" in md
    assert "- Search 3 (\"Reporting Analyst\") failed: AdzunaHTTPError: Adzuna returned HTTP 500" in md


def test_the_total_row_sums_successful_searches_and_leaves_api_totals_unsummed():
    md = brief_to_markdown(brief_with(sample_activity()))
    total = next(line for line in md.splitlines() if "Total (successful searches)" in line)
    cells = [c.strip() for c in total.strip("|").split("|")]
    assert cells[8:15] == ["45", "1", "3", "14", "6", "21", "8"]
    assert cells[7] == ""  # the API totals overlap, so no total is shown


def test_the_legend_explains_how_to_read_the_table():
    md = brief_to_markdown(brief_with(sample_activity()))
    assert "– means not available: the search failed, or the value was not recorded." in md
    assert "never added up" in md and "irrelevant (title matched no planned variant)" in md


def test_a_budget_that_was_not_exhausted_says_no():
    md = brief_to_markdown(brief_with(build([entry()])))
    assert "Request budget exhausted: **No**" in md and "Adzuna HTTP requests used: **1** of 8" in md


def test_unrecorded_values_are_shown_as_not_available():
    md = brief_to_markdown(brief_with(build([entry(http_requests=None, budget_exhausted_after=None, total_count=None)], requests_used=None, api_total_matching_postings=None)))
    assert "Adzuna HTTP requests used: **–**" in md
    assert "Matching postings Adzuna reported: **unavailable**" in md


def test_a_retained_versus_analysed_difference_is_called_out():
    md = brief_to_markdown(brief_with(build([entry()], unique_postings_analysed=18)))
    assert "20 postings were retained by the searches but 18 were analysed." in md


def test_a_run_with_no_executed_search_says_so():
    md = brief_to_markdown(brief_with(build([], fetch_attempts=1, requests_used=0)))
    assert "No Adzuna search was executed in this run." in md and "| # |" not in md


def test_a_reconciliation_warning_appears_when_counts_do_not_add_up():
    md = brief_to_markdown(brief_with(build([entry(raw_returned=25)])))
    assert "counts do not add up" in md


# ------------------------------------------------------------------------------------- JSON


def test_json_holds_the_equivalent_structured_data():
    data = json.loads(brief_to_json(brief_with(sample_activity())))
    activity = data["search_activity"]
    assert [r["keyword"] for r in activity["searches"]] == ["Data Analyst", "BI | Analyst", "Reporting Analyst", "Insights Analyst"]
    first = activity["searches"][0]
    assert first == {
        "number": 1, "attempt": 1, "keyword": "Data Analyst", "location": "Bangalore", "country": "in", "page": 1,
        "results_requested": 20, "succeeded": True, "error": None, "api_total_count": 512, "raw_results_returned": 20,
        "malformed_skipped": 0, "duplicates_removed": 0, "irrelevant_removed": 8, "out_of_date_removed": 4,
        "unique_relevant_retained": 8, "http_requests": 1, "budget_exhausted_after": False,
    }  # fmt: skip
    assert (activity["http_requests_used"], activity["http_request_budget"], activity["budget_exhausted"]) == (8, 8, True)
    assert activity["searches_not_run_for_budget"] == 1 and activity["api_total_matching_postings"] == 512
    assert activity["unique_postings_analysed"] == 21 and activity["all_searches_reconcile"] is True


def test_json_uses_null_for_failed_or_unrecorded_values_never_zero():
    failed = json.loads(brief_to_json(brief_with(sample_activity())))["search_activity"]["searches"][2]
    assert failed["succeeded"] is False and failed["error"].startswith("AdzunaHTTPError")
    for field in ("api_total_count", "raw_results_returned", "malformed_skipped", "duplicates_removed", "irrelevant_removed", "out_of_date_removed", "unique_relevant_retained"):
        assert failed[field] is None, field
    assert failed["http_requests"] == 4


def test_json_round_trips_with_the_activity_intact():
    brief = brief_with(sample_activity())
    assert MarketBrief.model_validate_json(brief_to_json(brief)) == brief


def test_the_json_and_markdown_describe_the_same_numbers():
    brief = brief_with(sample_activity())
    data = json.loads(brief_to_json(brief))["search_activity"]
    md = brief_to_markdown(brief)
    assert f"**{data['raw_results_returned']}**" in md and f"**{data['unique_relevant_retained']}**" in md
    assert f"Searches executed: **{len(data['searches'])}**" in md


# ------------------------------------------------------------ backward compatibility


def test_a_brief_without_search_activity_renders_without_the_section_and_has_null_in_json():
    brief = brief_with(None)
    assert "Search activity" not in brief_to_markdown(brief)
    assert json.loads(brief_to_json(brief))["search_activity"] is None


def test_a_report_saved_before_this_feature_still_loads():
    old = json.loads(brief_to_json(brief_with(sample_activity())))
    del old["search_activity"]  # the shape older reports have
    brief = MarketBrief.model_validate(old)
    assert brief.search_activity is None and brief.insights and brief.run_notes.postings_analysed >= 0
    assert "## Search activity" not in brief_to_markdown(brief)


def test_existing_report_fields_are_unchanged_by_the_new_section():
    plain, extended = brief_with(None), brief_with(sample_activity())
    for field in ("request", "summary", "insights", "recommendations", "hiring_outlook", "analysis", "run_notes"):
        assert getattr(plain, field) == getattr(extended, field), field


# ------------------------------------------------------------------- saving and secrets


def test_saved_files_contain_the_section_and_never_overwrite_an_earlier_report(tmp_path):
    brief = brief_with(sample_activity())
    json_path, md_path = save_brief(brief, tmp_path, stem="report")
    first_json, first_md = json_path.read_text(encoding="utf-8"), md_path.read_text(encoding="utf-8")
    assert "## Search activity" in first_md and '"search_activity"' in first_json
    second = save_brief(brief, tmp_path, stem="report")
    assert second != (json_path, md_path)  # a new file name, the first report is left alone
    assert json_path.read_text(encoding="utf-8") == first_json and md_path.read_text(encoding="utf-8") == first_md


def test_credentials_never_reach_the_search_activity_in_either_format():
    hostile = f"https://api.adzuna.com/x?app_id={API_ID}&app_key={API_KEY}"
    log = [entry(what=f"Data Analyst {hostile}", where=f"Bangalore {hostile}", ok=False, error=f"failed calling {hostile}", total_count=None, raw_returned=None)]
    brief = brief_with(build(log))
    for text in (brief_to_json(brief), brief_to_markdown(brief)):
        assert API_ID not in text and API_KEY not in text
    json.loads(brief_to_json(brief))  # and it is still valid JSON


def test_the_dumped_activity_contains_only_documented_fields():
    allowed = set(SearchActivity.model_fields) | set(SearchRecord.model_fields)
    dumped = build([entry()]).model_dump()
    assert set(dumped) <= allowed and set(dumped["searches"][0]) <= allowed
    forbidden = {"app_id", "app_key", "api_key", "key", "secret", "token", "password", "url", "query"}
    assert not forbidden & (set(dumped) | set(dumped["searches"][0]))  # no field could carry a credential or a request URL


def test_the_section_is_rendered_for_a_real_run_without_any_live_call(respx_mock):
    _, brief = run_graph(respx_mock)
    md = brief_to_markdown(brief)
    assert "## Search activity" in md and "| 1 | 1 | Data Analyst | Bangalore | IN | 1 | 20 | 312 | 20 |" in md
