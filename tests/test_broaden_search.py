import pytest

from talent_scout.nodes.broaden_search import (
    BroadeningDraft,
    make_broaden_search_node,
    without_seniority,
)
from talent_scout.nodes.plan_search import MAX_KEYWORDS, MAX_PAGES, MAX_TITLE_VARIANTS
from tests.fakes import FakeLLM, broadening, make_plan, search_state


def run_broaden(llm, **state_overrides):
    return make_broaden_search_node(llm)(search_state(fetch_attempts=1, **state_overrides))


def test_new_titles_and_keywords_are_added_and_depth_increases():
    llm = FakeLLM(broaden=[broadening(["Business Intelligence Analyst", "Reporting Analyst"], ["dashboards"], ["Added BI titles."])])
    out = run_broaden(llm)
    plan = out["search_plan"]
    assert plan["title_variants"] == ["Data Analyst", "Business Intelligence Analyst", "Reporting Analyst"]
    assert plan["keywords"] == ["dashboards"]
    assert plan["max_pages"] == 3  # was 2
    assert "Added BI titles." in out["assumptions"]
    note = out["assumptions"][-1]
    assert "Search broadened after fetch attempt 1" in note and "added title variants" in note


def test_the_location_and_country_are_never_changed():
    before = make_plan(where="Bangalore", country="in")
    out = run_broaden(FakeLLM(broaden=[broadening(["Reporting Analyst"])]), search_plan=before)
    after = out["search_plan"]
    assert (after["where"], after["country"]) == ("Bangalore", "in")
    assert "The location is unchanged (Bangalore; market IN)" in out["assumptions"][-1]
    # Everything else the node did not mean to touch is preserved too.
    for key in ("results_per_page", "target_postings", "min_postings", "max_days_old"):
        assert after[key] == before[key]


def test_the_model_cannot_smuggle_in_a_geography_change():
    smuggled = BroadeningDraft.model_validate(
        {"additional_title_variants": ["Reporting Analyst"], "country": "us", "where": "Austin", "expand_to_country": True}
    )
    assert not hasattr(smuggled, "country") and not hasattr(smuggled, "where")  # no such fields exist
    plan = run_broaden(FakeLLM(broaden=[smuggled]))["search_plan"]
    assert (plan["where"], plan["country"]) == ("Bangalore", "in")


def test_a_plan_without_a_location_stays_without_one():
    plan = run_broaden(FakeLLM(broaden=[broadening(["Reporting Analyst"])]), search_plan=make_plan(where=None))["search_plan"]
    assert "where" not in plan


def test_duplicates_are_ignored_case_insensitively():
    out = run_broaden(FakeLLM(broaden=[broadening(["data analyst", "Reporting Analyst", "reporting analyst"], ["SQL", "sql"])]))
    assert out["search_plan"]["title_variants"] == ["Data Analyst", "Reporting Analyst"]
    assert out["search_plan"]["keywords"] == ["SQL"]


def test_the_plan_cannot_grow_without_bound():
    plan = make_plan(title_variants=[f"Title {i}" for i in range(MAX_TITLE_VARIANTS - 1)], keywords=[f"k{i}" for i in range(MAX_KEYWORDS - 1)])
    out = run_broaden(FakeLLM(broaden=[broadening([f"New {i}" for i in range(4)], [f"nk{i}" for i in range(4)])]), search_plan=plan)
    assert len(out["search_plan"]["title_variants"]) == MAX_TITLE_VARIANTS
    assert len(out["search_plan"]["keywords"]) == MAX_KEYWORDS


def test_page_depth_is_capped():
    out = run_broaden(FakeLLM(broaden=[broadening(["Reporting Analyst"])]), search_plan=make_plan(max_pages=MAX_PAGES))
    assert out["search_plan"]["max_pages"] == MAX_PAGES


def test_without_new_titles_seniority_words_are_dropped_and_the_assumption_says_so():
    plan = make_plan(title_variants=["Senior Data Analyst", "Lead Business Analyst", "Analyst"])
    out = run_broaden(FakeLLM(broaden=[broadening([])]), search_plan=plan)
    assert out["search_plan"]["title_variants"] == ["Senior Data Analyst", "Lead Business Analyst", "Analyst", "Data Analyst", "Business Analyst"]
    assert any("seniority words were dropped" in a and "beyond the requested level" in a for a in out["assumptions"])


def test_nothing_to_widen_is_reported_as_a_limitation():
    plan = make_plan(max_pages=MAX_PAGES)
    out = run_broaden(FakeLLM(broaden=[broadening([])]), search_plan=plan)
    assert out["search_plan"]["title_variants"] == ["Data Analyst"]  # no seniority word to drop
    assert any("could not be broadened further" in lim for lim in out["limitations"])
    assert "added nothing new" in out["assumptions"][-1]


def test_previous_notes_are_preserved_and_only_new_ones_returned():
    llm = FakeLLM(broaden=[broadening(["Reporting Analyst"], assumptions=["Added reporting roles."])])
    out = run_broaden(llm, assumptions=["Earlier note."], limitations=["Earlier limitation."])
    assert "Earlier note." not in out["assumptions"] and "Added reporting roles." in out["assumptions"]
    assert "limitations" not in out  # nothing new to say, and the old one is not repeated


def test_the_prompt_shows_the_plan_the_queries_and_the_shortfall():
    llm = FakeLLM(broaden=[broadening(["Reporting Analyst"])])
    log = [{"attempt": 1, "what": "Data Analyst", "page": 1, "ok": True, "total_count": 80, "returned": 20, "new_unique": 1}]
    run_broaden(llm, search_log=log)
    system, human = llm.calls[BroadeningDraft][0]
    assert "You cannot change the location" in system.content
    assert '"where": "Bangalore"' in human.content and '"what": "Data Analyst"' in human.content
    assert "Unique relevant postings found: 0. Needed: at least 3." in human.content
    assert llm.structured_kwargs[BroadeningDraft] == {"method": "json_schema"}


def test_without_a_plan_it_reports_an_error():
    state = search_state()
    del state["search_plan"]
    out = make_broaden_search_node(FakeLLM())(state)
    assert out == {"errors": ["Cannot broaden a search without a plan and a hiring request."]}


def test_llm_failures_are_not_swallowed():
    def boom(messages):
        raise RuntimeError("model unavailable")

    with pytest.raises(RuntimeError, match="model unavailable"):
        run_broaden(FakeLLM(broaden=[boom]))


def test_without_seniority_helper():
    assert without_seniority(["Senior Data Analyst", "Data Analyst", "Sr. Engineer (Lead)", "Principal"]) == [
        "Data Analyst",
        "Engineer",
    ]
