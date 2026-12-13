from datetime import date, datetime

import pytest
from pydantic import ValidationError

from talent_scout.schemas import (
    CompensationStats,
    Confidence,
    DemandVolume,
    HiringOutlook,
    HiringRequest,
    Insight,
    JobPosting,
    MarketAnalysis,
    MarketBrief,
    OutlookRating,
    Recommendations,
    RunNotes,
    SalaryBand,
    SalaryPeriod,
    Seniority,
    SkillFrequency,
    EmployerDemand,
    WorkArrangement,
)


def posting(**overrides):
    data = {"job_id": "1", "title": "Data Engineer", "source_url": "https://example.com/job/1"}
    return JobPosting(**{**data, **overrides})


# ---------------------------------------------------------------- HiringRequest


def test_hiring_request_minimal_and_missing_fields():
    r = HiringRequest(role="Data Engineer")
    assert r.missing_fields() == ["location", "seniority", "work_arrangement", "currency"]


def test_hiring_request_full_and_currency_normalised():
    r = HiringRequest(
        role=" Data Engineer ", location="London", seniority="senior",
        work_arrangement="hybrid", currency=" gbp ", additional_details="Needs Spark",
    )
    assert r.role == "Data Engineer"
    assert r.currency == "GBP"
    assert r.seniority is Seniority.SENIOR and r.work_arrangement is WorkArrangement.HYBRID
    assert r.missing_fields() == []


@pytest.mark.parametrize(
    "bad",
    [
        {"role": ""},
        {"role": "x"},
        {"role": "Engineer", "seniority": "wizard"},
        {"role": "Engineer", "work_arrangement": "teleport"},
        {"role": "Engineer", "currency": "POUNDS"},
        {"role": "Engineer", "unknown_field": 1},
    ],
)
def test_hiring_request_rejects_bad_input(bad):
    with pytest.raises(ValidationError):
        HiringRequest(**bad)


# ------------------------------------------------------------------- JobPosting


def test_posting_without_salary_is_valid_and_salary_is_not_invented():
    p = posting()
    assert p.salary_min is None and p.salary_max is None
    assert p.salary_currency is None and p.salary_period is None
    assert not p.has_salary


def test_posting_with_full_salary_and_numeric_id():
    p = posting(
        job_id=4821973, salary_min=50000, salary_max=65000, salary_currency="gbp",
        salary_period="year", posted_at="2026-12-01T09:30:00Z", salary_is_predicted=True,
    )
    assert p.job_id == "4821973"
    assert p.has_salary and p.salary_is_predicted
    assert p.salary_currency == "GBP" and p.salary_period is SalaryPeriod.YEAR
    assert isinstance(p.posted_at, datetime)
    assert p.source_name == "Adzuna"


def test_posting_url_validates_as_a_url_but_dumps_as_a_plain_string():
    p = posting()
    assert type(p.source_url).__name__ == "HttpUrl"  # attribute type unchanged
    assert p.model_dump()["source_url"] == "https://example.com/job/1"  # plain str, so it can be checkpointed
    assert p.model_dump(mode="json")["source_url"] == "https://example.com/job/1"
    assert JobPosting.model_validate(p.model_dump()) == p


def test_posting_one_sided_salary_is_allowed_with_currency_and_period():
    assert posting(salary_min=40000, salary_currency="GBP", salary_period="year").has_salary


@pytest.mark.parametrize(
    "bad",
    [
        {"salary_min": 50000},                                              # no currency/period
        {"salary_min": 50000, "salary_currency": "GBP"},                    # no period
        {"salary_max": 50000, "salary_period": "year"},                     # no currency
        {"salary_min": 70000, "salary_max": 50000, "salary_currency": "GBP", "salary_period": "year"},
        {"salary_min": 0, "salary_currency": "GBP", "salary_period": "year"},       # zero is not a salary
        {"salary_min": -5, "salary_currency": "GBP", "salary_period": "year"},
        {"salary_min": 5, "salary_currency": "GBP", "salary_period": "fortnight"},
        {"source_url": "not a url"},
        {"job_id": ""},
        {"title": ""},
    ],
)
def test_posting_rejects_bad_input(bad):
    with pytest.raises(ValidationError):
        posting(**bad)


# --------------------------------------------------------------- market analysis


def test_demand_volume_valid_and_invalid():
    DemandVolume(postings_analysed=50, postings_with_salary=20, total_matching_postings=312,
                 earliest_posted=date(2026, 11, 1), latest_posted=date(2026, 12, 10))
    with pytest.raises(ValidationError, match="cannot exceed"):
        DemandVolume(postings_analysed=10, postings_with_salary=11)
    with pytest.raises(ValidationError, match="earliest_posted"):
        DemandVolume(postings_analysed=1, postings_with_salary=0,
                     earliest_posted=date(2026, 12, 10), latest_posted=date(2026, 11, 1))


def test_compensation_with_no_data_has_no_numbers():
    c = CompensationStats(currency="GBP", period="year", sample_size=0)
    assert c.median is None


def test_compensation_valid_stats():
    c = CompensationStats(currency="gbp", period="year", sample_size=20, predicted_count=5,
                          minimum=40000, p25=50000, median=60000, p75=70000, maximum=90000)
    assert c.currency == "GBP"


@pytest.mark.parametrize(
    "bad",
    [
        {"sample_size": 0, "median": 60000},                             # stats without a sample
        {"sample_size": 5, "minimum": 90000, "maximum": 40000},          # out of order
        {"sample_size": 5, "p25": 70000, "median": 60000},               # out of order
        {"sample_size": 5, "predicted_count": 6},                        # more predicted than sampled
        {"sample_size": -1},
    ],
)
def test_compensation_rejects_bad_input(bad):
    with pytest.raises(ValidationError):
        CompensationStats(currency="GBP", period="year", **bad)


def test_skill_and_employer_bounds():
    SkillFrequency(skill="Python", postings_count=30, share_of_postings=0.6)
    EmployerDemand(employer="Acme", postings_count=3)
    with pytest.raises(ValidationError):
        SkillFrequency(skill="Python", postings_count=30, share_of_postings=1.5)
    with pytest.raises(ValidationError):
        EmployerDemand(employer="Acme", postings_count=0)


# --------------------------------------------------------------------- the brief


def test_insight_confidence_and_evidence():
    assert Insight(finding="Python is near-universal", confidence="High",
                   supporting_postings=45, justification="Large sample").confidence is Confidence.HIGH
    with pytest.raises(ValidationError):
        Insight(finding="x", confidence="Certain", supporting_postings=5, justification="y")
    with pytest.raises(ValidationError):  # an insight with no supporting postings is not evidence
        Insight(finding="x", confidence="Low", supporting_postings=0, justification="y")


def test_salary_band_requires_order_currency_and_period():
    SalaryBand(minimum=55000, maximum=75000, currency="GBP", period="year")
    with pytest.raises(ValidationError):
        SalaryBand(minimum=80000, maximum=75000, currency="GBP", period="year")
    with pytest.raises(ValidationError):
        SalaryBand(minimum=55000, maximum=75000, currency="GBP")


def test_recommendations_salary_band_may_be_absent():
    assert Recommendations(suggested_job_title="Senior Data Engineer").suggested_salary_band is None


def test_hiring_outlook_values_and_one_line_reason():
    o = HiringOutlook(rating="Hard to fill", reason="Few postings per skilled candidate.")
    assert o.rating is OutlookRating.HARD_TO_FILL
    with pytest.raises(ValidationError):
        HiringOutlook(rating="Easy", reason="x")
    with pytest.raises(ValidationError):
        HiringOutlook(rating="Competitive", reason="line one\nline two")
    with pytest.raises(ValidationError):
        HiringOutlook(rating="Competitive", reason="")


def test_run_notes_answers_cannot_outnumber_questions():
    RunNotes(questions_asked=["Which city?"], answers_received=["London"], postings_analysed=50)
    with pytest.raises(ValidationError):
        RunNotes(questions_asked=[], answers_received=["London"], postings_analysed=50)


def make_brief(**overrides):
    data = dict(
        summary="Demand for senior data engineers in London is strong.",
        insights=[Insight(finding="Python appears in 90% of ads", confidence="High",
                          supporting_postings=45, justification="45 of 50 postings")],
        recommendations=Recommendations(
            suggested_job_title="Senior Data Engineer",
            suggested_salary_band=SalaryBand(minimum=60000, maximum=80000, currency="GBP", period="year"),
            recommended_skills=["Python", "SQL"],
        ),
        hiring_outlook=HiringOutlook(rating="Competitive", reason="Many openings, salaries clustered high."),
        run_notes=RunNotes(questions_asked=["Which city?"], answers_received=["London"],
                           postings_analysed=50, assumptions=["Annual salaries"],
                           limitations=["Adzuna returns snippets only"]),
    )
    return MarketBrief(**{**data, **overrides})


def test_market_brief_json_round_trip():
    brief = make_brief()
    assert MarketBrief.model_validate_json(brief.model_dump_json()) == brief


def test_market_brief_rejects_unknown_fields():
    with pytest.raises(ValidationError):
        make_brief(surprise="field")


def test_a_brief_with_no_postings_is_valid_without_insights_or_an_outlook():
    brief = make_brief(insights=[], hiring_outlook=None)  # zero postings is a legitimate outcome
    assert brief.insights == [] and brief.hiring_outlook is None
    assert MarketBrief.model_validate_json(brief.model_dump_json()) == brief


def test_market_analysis_composes():
    a = MarketAnalysis(
        demand=DemandVolume(postings_analysed=50),
        compensation=CompensationStats(sample_size=0),
    )
    assert a.top_skills == [] and a.top_employers == [] and a.skill_extraction is None


# ----------------------------------------------- fields added for the analysis stage


def test_salary_stats_with_no_sample_need_no_currency_or_period_and_invent_none():
    c = CompensationStats(sample_size=0, source_figures_withheld=12, unavailable_reason="not documented")
    assert (c.currency, c.period, c.median, c.disclosed_share) == (None, None, None, None)
    assert c.source_figures_withheld == 12


def test_salary_stats_based_on_a_sample_must_carry_currency_and_period():
    with pytest.raises(ValidationError, match="currency and period are required"):
        CompensationStats(sample_size=3, median=50000)
    assert CompensationStats(currency="gbp", period="year", sample_size=3, median=50000).currency == "GBP"


def test_unknown_salary_counts_are_none_not_zero():
    d = DemandVolume(postings_analysed=10)
    assert d.postings_with_salary is None  # unknown is not 0
    assert CompensationStats(sample_size=0).disclosed_share is None


def test_demand_recency_must_add_up_to_the_dated_postings():
    from talent_scout.schemas import RecencyBucket

    ok = DemandVolume(
        postings_analysed=10, postings_with_dates=7, recency_as_of=date(2026, 12, 13),
        recency=[RecencyBucket(label="0-7 days", postings_count=4), RecencyBucket(label="8-30 days", postings_count=3)],
    )  # fmt: skip
    assert sum(b.postings_count for b in ok.recency) == ok.postings_with_dates
    with pytest.raises(ValidationError, match="add up"):
        DemandVolume(postings_analysed=10, postings_with_dates=7, recency=[RecencyBucket(label="x", postings_count=2)])
    with pytest.raises(ValidationError, match="postings_with_dates"):
        DemandVolume(postings_analysed=3, postings_with_dates=4)


def test_skill_evidence_must_match_the_count():
    SkillFrequency(skill="SQL", postings_count=2, share_of_postings=0.5, evidence_posting_ids=["a", "b"])
    SkillFrequency(skill="SQL", postings_count=2, share_of_postings=0.5)  # evidence is optional
    for ids in (["a"], ["a", "a"], ["a", "b", "c"]):
        with pytest.raises(ValidationError, match="evidence_posting_ids"):
            SkillFrequency(skill="SQL", postings_count=2, share_of_postings=0.5, evidence_posting_ids=ids)


def test_skill_extraction_stats_cannot_report_more_failures_than_batches():
    from talent_scout.schemas import SkillExtractionStats

    assert SkillExtractionStats(batches_total=3, batches_failed=1, postings_covered=60).batches_failed == 1
    with pytest.raises(ValidationError):
        SkillExtractionStats(batches_total=1, batches_failed=2, postings_covered=0)


def test_insight_can_carry_evidence_ids():
    i = Insight(finding="x", confidence="Low", supporting_postings=2, justification="y", evidence_posting_ids=["a", "b"])
    assert i.evidence_posting_ids == ["a", "b"]
