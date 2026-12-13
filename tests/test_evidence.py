"""Evidence: confidence thresholds, computed facts, and the figure-traceability check."""

import pytest

from talent_scout.evidence import (
    HIGH_MIN_ANALYSED,
    HIGH_MIN_SUPPORT,
    MEDIUM_MIN_ANALYSED,
    MEDIUM_MIN_SUPPORT,
    assign_confidence,
    build_facts,
    employer_groups,
    numbers_in,
    pct,
    ranked,
    skill_coverage,
    untraceable_numbers,
)
from talent_scout.schemas import Confidence, DemandVolume, CompensationStats, MarketAnalysis
from tests.fakes import FakeLLM, make_postings, posting, run_analysis, skills_for

H, M, L = Confidence.HIGH, Confidence.MEDIUM, Confidence.LOW


# --------------------------------------------------------------- confidence rules


@pytest.mark.parametrize(
    "supporting, analysed, expected",
    [
        (62, 100, H),
        (20, 30, H),  # exactly on both High thresholds
        (19, 30, M),  # one short on support
        (20, 29, M),  # one short on analysed
        (30, 30, H),
        (5, 10, M),  # exactly on both Medium thresholds
        (4, 10, L),
        (5, 9, L),
        (100, 25, M),  # lots of support but a thin sample: capped at Medium
        (8, 8, L),  # everything supports it, but eight postings is thin
        (3, 100, L),
        (1, 1, L),
        (0, 0, L),
    ],
)
def test_confidence_thresholds(supporting, analysed, expected):
    assert assign_confidence(supporting, analysed)[0] is expected


def test_thin_evidence_can_never_be_high():
    for analysed in range(0, HIGH_MIN_ANALYSED + 1):
        for supporting in range(0, analysed + 1):
            if supporting < HIGH_MIN_SUPPORT or analysed < HIGH_MIN_ANALYSED:
                assert assign_confidence(supporting, analysed)[0] is not H, (supporting, analysed)


def test_the_rule_is_stated_in_the_reason():
    level, reason = assign_confidence(62, 100)
    assert level is H
    assert "62 supporting of 100 analysed" in reason
    assert f"High needs at least {HIGH_MIN_SUPPORT} supporting and {HIGH_MIN_ANALYSED} analysed" in reason
    assert f"Medium at least {MEDIUM_MIN_SUPPORT} and {MEDIUM_MIN_ANALYSED}" in reason


@pytest.mark.parametrize(
    "supporting, analysed, coverage, expected, says_lowered",
    [
        (62, 100, 1.0, H, False),  # complete extraction: no change
        (62, 100, 0.8, M, True),  # incomplete: High -> Medium
        (10, 100, 0.8, L, True),  # incomplete: Medium -> Low
        (2, 100, 0.8, L, False),  # already Low: nothing to lower
        (62, 100, None, H, False),  # not a skill finding: coverage does not apply
    ],
)
def test_incomplete_skill_extraction_lowers_confidence_one_level(supporting, analysed, coverage, expected, says_lowered):
    level, reason = assign_confidence(supporting, analysed, skill_coverage=coverage)
    assert level is expected
    assert ("lowered one level" in reason) is says_lowered
    if says_lowered:
        assert "covered only 80%" in reason


# ------------------------------------------------------------------ figure check


def test_numbers_are_normalised_before_comparison():
    assert numbers_in("62% of 1,200 postings, 3.0 per page, 0.5 share") == {"62%", "1200", "3", "0.5"}
    assert numbers_in("no figures here") == set()
    assert numbers_in("Python 3 and S3") == {"3"}
    assert numbers_in("62 percent, 40 per cent, 7 PERCENT") == {"62%", "40%", "7%"}


def test_only_figures_missing_from_the_sources_are_untraceable():
    sources = ("SQL is requested in 62 of 100 postings (62%).",)
    assert untraceable_numbers("SQL appears in 62% of 100 postings", *sources) == set()
    assert untraceable_numbers("About 62 percent, or 62 postings", *sources) == set()
    assert untraceable_numbers("SQL appears in 95% of postings", *sources) == {"95%"}
    assert untraceable_numbers("Pay is around 50k", *sources) == {"50"}
    assert untraceable_numbers("no numbers at all", *sources) == set()


def test_a_percentage_cannot_borrow_an_unrelated_count():
    sources = ("SQL is requested in 30 of 40 postings (75%).",)
    assert untraceable_numbers("Salaries are 40% higher", *sources) == {"40%"}  # 40 is a count, not a percentage
    assert untraceable_numbers("30 of the 40 postings", *sources) == set()  # the counts themselves are fine
    assert untraceable_numbers("75 of the postings", *sources) == {"75"}  # and 75 is a percentage, not a count
    assert untraceable_numbers("30% of postings", *sources) == {"30%"}


def test_pct_rounds_consistently_and_handles_zero():
    assert (pct(62, 100), pct(1, 3), pct(2, 3), pct(0, 0)) == (62, 33, 67, 0)


# ---------------------------------------------------------------------- grouping


def test_employers_are_merged_by_case_and_spacing_only():
    postings = [
        posting("1", employer="Acme Ltd"),
        posting("2", employer="ACME LTD"),
        posting("3", employer="  acme   ltd "),
        posting("4", employer="Acme Limited"),  # a different spelling of the legal name: kept apart
        posting("5", employer=None),
        posting("6", employer="   "),
    ]
    groups = ranked(employer_groups(postings))
    assert [(name, len(ids)) for name, ids in groups] == [("Acme Ltd", 3), ("Acme Limited", 1)]
    assert groups[0][1] == ["1", "2", "3"]


def test_ranking_is_stable_when_counts_tie():
    postings = [posting("1", employer="Zeta"), posting("2", employer="alpha"), posting("3", employer="Beta")]
    assert [name for name, _ in ranked(employer_groups(postings))] == ["alpha", "Beta", "Zeta"]


# ------------------------------------------------------------------------ facts


def analysed(n=40, skills_by_id=None, **state):
    postings = make_postings(n, employers=["Acme", "Acme", "Acme", "Globex", "Globex", "Initech", None])
    llm = FakeLLM(skills=[skills_for(skills_by_id or {}, ["SQL"])], repeat_last=True)  # answers every batch
    result = run_analysis(llm, postings, total_matching_postings=312, **state)
    return result["market_analysis"], postings


def test_every_fact_is_computed_and_traceable_to_postings():
    analysis, postings = analysed()
    facts = build_facts(analysis, postings)
    ids = {p.job_id for p in postings}
    by_id = {f.id: f for f in facts}

    assert "40 unique relevant postings were analysed" in by_id["D1"].statement
    assert "at least 312 matching postings" in by_id["D1"].statement  # separate from the analysed count
    assert set(by_id["D1"].evidence_ids) == ids
    assert by_id["S1"].statement == "SQL is requested in 40 of 40 postings (100%)."
    assert by_id["S1"].uses_skills and set(by_id["S1"].evidence_ids) == ids
    assert all(set(f.evidence_ids) <= ids for f in facts)  # nothing cites an unknown posting
    for fact in facts:  # numbers in a statement match its evidence for the count facts
        if fact.id.startswith(("S", "E")) and fact.id != "E0":
            assert f"{len(fact.evidence_ids)} of 40" in fact.statement


def test_employer_facts_use_counts_from_the_data():
    analysis, postings = analysed()
    facts = {f.id: f for f in build_facts(analysis, postings)}
    # 40 postings cycle through 7 employer slots: Acme gets 3 of every 7, Globex 2, Initech 1, none 1.
    assert facts["E1"].statement.startswith("Acme has ")
    assert "Globex has " in facts["E2"].statement and "Initech has " in facts["E3"].statement
    assert "The top 3 employers account for" in facts["E0"].statement and "3 distinct employers" in facts["E0"].statement


def test_repeated_titles_become_facts_and_unique_ones_do_not():
    postings = make_postings(6, title="Data Analyst") + [posting("x1", "Reporting Analyst")]
    llm = FakeLLM(skills=[skills_for({}, ["SQL"])])
    analysis = run_analysis(llm, postings)["market_analysis"]
    statements = [f.statement for f in build_facts(analysis, postings)]
    assert "The title 'Data Analyst' appears in 6 of 7 postings." in statements
    assert not any("Reporting Analyst" in s for s in statements)


def test_recency_fact_covers_only_dated_postings():
    postings = make_postings(3) + [posting("nodate", posted=None)]
    analysis = run_analysis(FakeLLM(), postings)["market_analysis"]
    fact = next(f for f in build_facts(analysis, postings) if f.id == "R1")
    assert fact.statement.startswith("Of 3 postings with a date")
    assert "nodate" not in fact.evidence_ids and len(fact.evidence_ids) == 3


def test_no_postings_means_no_facts():
    empty = MarketAnalysis(demand=DemandVolume(postings_analysed=0), compensation=CompensationStats(sample_size=0))
    assert build_facts(empty, []) == []


def test_a_coverage_fact_appears_only_when_batches_failed():
    analysis, postings = analysed()
    assert "X1" not in {f.id for f in build_facts(analysis, postings)}

    def down(messages):
        raise RuntimeError("down")

    failed = run_analysis(FakeLLM(skills=[down], repeat_last=True), postings)["market_analysis"]
    x1 = next(f for f in build_facts(failed, postings) if f.id == "X1")
    assert x1.statement == "Skill extraction covered 0 of 40 postings." and x1.evidence_ids == ()


def test_skill_coverage_fraction():
    analysis, _ = analysed()
    assert skill_coverage(analysis) == 1.0
    assert skill_coverage(MarketAnalysis(demand=DemandVolume(postings_analysed=0), compensation=CompensationStats(sample_size=0))) is None
