import json

import pytest

from talent_scout.nodes.plan_search import (
    KNOWN_ADZUNA_MARKETS,
    MAX_DAYS_OLD_LIMIT,
    MAX_INITIAL_TITLE_VARIANTS,
    SearchPlanDraft,
    clean_terms,
    make_plan_search_node,
)
from talent_scout.schemas import HiringRequest
from talent_scout.state import SearchPlan, new_state
from tests.fakes import FakeLLM, plan_draft

BANGALORE = HiringRequest(role="Data Analyst", location="Bangalore")


def run_plan(llm, request, *, default_country="gb", min_postings=10, **state_overrides):
    state = {**new_state("Data Analyst, Bangalore"), "hiring_request": request, **state_overrides}
    return make_plan_search_node(llm, default_country=default_country, min_postings=min_postings)(state)


# ------------------------------------------------------------------ plan content


def test_plan_has_every_required_element_and_is_json_serialisable():
    llm = FakeLLM(plan=[plan_draft(["Business Data Analyst", "Reporting Analyst"], ["SQL", "Tableau"], country="in")])
    plan = run_plan(llm, BANGALORE)["search_plan"]

    assert plan["title_variants"] == ["Data Analyst", "Business Data Analyst", "Reporting Analyst"]
    assert plan["keywords"] == ["SQL", "Tableau"]
    assert plan["where"] == "Bangalore"  # target location
    assert plan["country"] == "in"  # Adzuna country code
    assert plan["max_days_old"] == 90  # date-range intent
    assert plan["results_per_page"] == 20
    assert plan["target_postings"] == 30
    assert plan["min_postings"] == 10  # the broadening threshold
    assert plan["max_pages"] == 1
    assert set(plan) == set(SearchPlan.__required_keys__) | {"where", "max_days_old"}
    assert json.loads(json.dumps(plan)) == plan


def test_the_requested_role_is_always_the_first_title_and_nothing_repeats():
    llm = FakeLLM(plan=[plan_draft(["business data analyst", "DATA ANALYST", "Reporting Analyst", "Business Data Analyst"], ["data analyst", "SQL"])])
    plan = run_plan(llm, BANGALORE)["search_plan"]
    assert plan["title_variants"] == ["Data Analyst", "business data analyst", "Reporting Analyst"]
    assert plan["keywords"] == ["SQL"]  # a keyword that is just a title adds nothing


def test_title_variants_are_capped():
    many = [f"Analyst Title {i}" for i in range(20)]
    plan = run_plan(FakeLLM(plan=[plan_draft(many)]), BANGALORE)["search_plan"]
    assert len(plan["title_variants"]) == MAX_INITIAL_TITLE_VARIANTS
    assert plan["title_variants"][0] == "Data Analyst"


def test_without_alternative_titles_only_the_requested_one_is_used_and_it_is_noted():
    out = run_plan(FakeLLM(plan=[plan_draft([])]), BANGALORE)
    assert out["search_plan"]["title_variants"] == ["Data Analyst"]
    assert any("only the requested title" in a for a in out["assumptions"])


# --------------------------------------------------------- country and location handling


def test_a_clearly_identified_country_is_used_and_recorded():
    out = run_plan(FakeLLM(plan=[plan_draft(country="IN")]), BANGALORE)  # case does not matter
    assert out["search_plan"]["country"] == "in"
    assert "Location 'Bangalore' is searched in Adzuna market 'IN'." in out["assumptions"]


@pytest.mark.parametrize("default_country", ["gb", "US"])
def test_an_ambiguous_location_never_gets_an_invented_country(default_country):
    request = HiringRequest(role="Teacher", location="Birmingham")
    out = run_plan(FakeLLM(plan=[plan_draft(country=None)]), request, default_country=default_country)
    plan = out["search_plan"]
    assert plan["country"] == default_country.lower()  # the configured default, not a guess
    assert plan["where"] == "Birmingham"  # the requested place is untouched
    [note] = [a for a in out["assumptions"] if "Birmingham" in a]
    assert "ambiguous" in note and f"default market ({default_country.upper()})" in note


def test_a_code_that_is_not_a_known_adzuna_market_is_not_sent():
    request = HiringRequest(role="Engineer", location="Dubai")
    out = run_plan(FakeLLM(plan=[plan_draft(country="ae")]), request)
    assert out["search_plan"]["country"] == "gb"
    assert any("'AE'" in a and "not an Adzuna market" in a for a in out["assumptions"])


def test_no_location_means_no_where_and_the_default_market():
    out = run_plan(FakeLLM(plan=[plan_draft(country="in")]), HiringRequest(role="Data Analyst"), default_country="us")
    plan = out["search_plan"]
    assert "where" not in plan
    assert plan["country"] == "us"  # the model's 'in' is ignored: with no location it has no basis
    assert any("No location was given" in a and "(US)" in a for a in out["assumptions"])


def test_the_location_is_copied_verbatim():
    request = HiringRequest(role="Nurse", location="St. Louis, MO")
    plan = run_plan(FakeLLM(plan=[plan_draft(country="us")]), request)["search_plan"]
    assert plan["where"] == "St. Louis, MO"


def test_known_markets_are_two_lowercase_letters_and_include_the_main_ones():
    assert {"gb", "us", "in"} <= KNOWN_ADZUNA_MARKETS
    assert all(len(code) == 2 and code == code.lower() for code in KNOWN_ADZUNA_MARKETS)


# ----------------------------------------------------------------------- numbers


@pytest.mark.parametrize(
    "per_page, target, expected_per_page, expected_target",
    [(500, 500, 50, 60), (1, 1, 10, 20), (None, None, 20, 30), (35, 45, 35, 45)],
)
def test_numbers_are_clamped(per_page, target, expected_per_page, expected_target):
    plan = run_plan(FakeLLM(plan=[plan_draft(per_page=per_page, target=target)]), BANGALORE)["search_plan"]
    assert (plan["results_per_page"], plan["target_postings"]) == (expected_per_page, expected_target)


def test_clamping_is_recorded_as_an_assumption():
    out = run_plan(FakeLLM(plan=[plan_draft(per_page=500)]), BANGALORE)
    assert any("results_per_page 500 was lowered to the maximum of 50" in a for a in out["assumptions"])


@pytest.mark.parametrize("configured, expected", [(10, 10), (100, 30), (0, 1)])
def test_the_minimum_threshold_is_configurable_and_never_exceeds_the_target(configured, expected):
    plan = run_plan(FakeLLM(plan=[plan_draft(target=30)]), BANGALORE, min_postings=configured)["search_plan"]
    assert plan["min_postings"] == expected


@pytest.mark.parametrize("days, expected", [(30, 30), (None, None), (0, None), (-5, None), (9999, MAX_DAYS_OLD_LIMIT)])
def test_date_range_intent(days, expected):
    out = run_plan(FakeLLM(plan=[plan_draft(days=days)]), BANGALORE)
    assert out["search_plan"].get("max_days_old") == expected
    note = " ".join(out["assumptions"])
    assert ("last" in note and "days" in note) if expected else ("No recency window" in note)


# ------------------------------------------------------- things Adzuna cannot filter


def test_unsupported_filters_are_reported_as_limitations_not_silently_ignored():
    request = HiringRequest(role="Data Analyst", location="Bangalore", seniority="senior", work_arrangement="remote")
    out = run_plan(FakeLLM(plan=[plan_draft(country="in")]), request)
    text = " ".join(out["limitations"])
    assert "work arrangement" in text and "'remote'" in text
    assert "seniority" in text and "'senior'" in text
    assert "limitations" not in run_plan(FakeLLM(plan=[plan_draft()]), BANGALORE)


# ------------------------------------------------- state handling and error paths


def test_previous_notes_are_kept_and_only_new_ones_returned():
    first = run_plan(FakeLLM(plan=[plan_draft(country="in", assumptions=["Titles favour BI roles."])]), BANGALORE)
    again = run_plan(
        FakeLLM(plan=[plan_draft(country="in", assumptions=["Titles favour BI roles."])]),
        BANGALORE,
        assumptions=["Read Bangalore as Bengaluru."] + first["assumptions"],
    )
    assert "assumptions" not in again  # everything it would say is already on record
    fresh = run_plan(FakeLLM(plan=[plan_draft(country="in")]), BANGALORE, assumptions=["Read Bangalore as Bengaluru."])
    assert "Read Bangalore as Bengaluru." not in fresh["assumptions"]  # returns only additions


def test_no_hiring_request_is_an_error_and_never_calls_the_llm():
    llm = FakeLLM()
    out = make_plan_search_node(llm, default_country="gb")(new_state("x"))
    assert out == {"errors": ["Cannot plan a search without a hiring request."]}
    assert llm.plan_calls == 0


def test_llm_failures_are_not_swallowed():
    def boom(messages):
        raise RuntimeError("model unavailable")

    with pytest.raises(RuntimeError, match="model unavailable"):
        run_plan(FakeLLM(plan=[boom]), BANGALORE)


def test_the_prompt_carries_the_request_and_json_schema_output_is_requested():
    llm = FakeLLM(plan=[plan_draft()])
    make_plan_search_node(llm, default_country="gb")
    assert llm.structured_kwargs[SearchPlanDraft] == {"method": "json_schema"}

    run_plan(llm, BANGALORE)
    system, human = llm.calls[SearchPlanDraft][0]
    assert "country_code" in system.content and "Never guess" in system.content
    assert "Data Analyst, Bangalore" in human.content  # the original text
    assert '"location": "Bangalore"' in human.content  # the confirmed request


def test_clean_terms():
    assert clean_terms(["  A  b ", "a b", "", "C"], limit=5) == ["A b", "C"]
    assert clean_terms(["x" * 300], limit=1, max_length=10) == ["x" * 10]
    assert clean_terms(["a", "b", "c"], limit=2) == ["a", "b"]
