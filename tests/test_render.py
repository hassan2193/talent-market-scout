"""Rendering and saving: valid JSON, readable Markdown, honest 'unavailable', safe files."""

import json
import re

import pytest

from talent_scout.nodes.brief import make_brief_node
from talent_scout.render import (
    brief_to_json,
    brief_to_markdown,
    default_stem,
    save_brief,
    scrub,
    slugify,
)
from talent_scout.schemas import (
    CompensationStats,
    DemandVolume,
    HiringRequest,
    MarketAnalysis,
    MarketBrief,
    SalaryBand,
)
from tests.fakes import API_ID, API_KEY, FakeLLM, brief_draft, insight_draft, make_postings, run_analysis, skills_for
from tests.test_schemas import make_brief


def real_brief(n=40, *, skill_ids=30, search_log=(5,), **overrides) -> MarketBrief:
    postings = make_postings(n, employers=["Acme", "Globex", "Initech", None])
    by_id = {p.job_id: ["SQL", "Python"] for p in postings[:skill_ids]}
    llm = FakeLLM(skills=[skills_for(by_id, [])], repeat_last=True)
    log = [{"ok": True, "salaries_withheld": c} for c in search_log]
    state = run_analysis(llm, postings, search_log=log, clarification_questions=["Which city?", "Remote?"], clarification_answers=["Bangalore", ""], **overrides)
    draft = brief_draft(insights=[insight_draft("S1", finding="SQL is widely requested."), insight_draft("E1"), insight_draft("D1")])
    return make_brief_node(FakeLLM(brief=[draft]))(state)["market_brief"]


# ====================================================================== JSON


def test_json_is_valid_and_round_trips():
    brief = real_brief()
    text = brief_to_json(brief)
    assert json.loads(text)["recommendations"]["suggested_job_title"] == brief.recommendations.suggested_job_title
    assert MarketBrief.model_validate_json(text) == brief


def test_json_keeps_every_confidence_label_and_evidence_count():
    brief = real_brief()
    data = json.loads(brief_to_json(brief))
    assert [i["confidence"] for i in data["insights"]] == [i.confidence.value for i in brief.insights]
    assert [i["supporting_postings"] for i in data["insights"]] == [i.supporting_postings for i in brief.insights]
    assert all(i["evidence_posting_ids"] for i in data["insights"])


def test_json_marks_unavailable_salary_as_null_never_zero():
    data = json.loads(brief_to_json(real_brief()))
    comp = data["analysis"]["compensation"]
    assert comp["sample_size"] == 0
    for field in ("currency", "period", "minimum", "p25", "median", "p75", "maximum", "disclosed_share"):
        assert comp[field] is None, field
    assert data["recommendations"]["suggested_salary_band"] is None
    assert data["analysis"]["demand"]["postings_with_salary"] is None
    assert comp["source_figures_withheld"] == 5 and "does not document" in comp["unavailable_reason"]


def test_json_for_a_brief_with_no_postings_is_still_valid():
    brief = real_brief(0)
    data = json.loads(brief_to_json(brief))
    assert data["insights"] == [] and data["hiring_outlook"] is None
    assert MarketBrief.model_validate_json(brief_to_json(brief)) == brief


def test_credentials_are_scrubbed_from_json_and_it_stays_valid():
    brief = real_brief()
    hostile = f"call failed: https://api.adzuna.com/x?app_id={API_ID}&app_key={API_KEY} and key sk-ant-api03-SECRETSECRETSECRET1234"
    notes = brief.run_notes.model_copy(update={"limitations": [*brief.run_notes.limitations, hostile]})
    text = brief_to_json(brief.model_copy(update={"run_notes": notes}))
    assert API_KEY not in text and API_ID not in text and "SECRETSECRET" not in text
    assert "app_key=***" in text and json.loads(text)  # masked, and still parseable


# ================================================================== Markdown


def test_markdown_has_every_section_in_a_readable_order():
    md = brief_to_markdown(real_brief())
    headings = [line for line in md.splitlines() if line.startswith("#")]
    assert headings == [
        "# Market brief: Data Analyst in Bangalore",
        "## Summary", "## Key insights", "## Recommendations", "## Hiring outlook", "## Market data",
        "### Demand and volume", "### Top employers", "### Top skills", "### Compensation", "## Search activity", "## Run notes",
    ]  # fmt: skip
    assert "directional proxy" in md and "not candidate supply" in md


def test_markdown_preserves_confidence_labels_evidence_counts_and_ids():
    brief = real_brief()
    md = brief_to_markdown(brief)
    for insight in brief.insights:
        assert f"Confidence: **{insight.confidence.value}**" in md
        assert f"supporting postings: {insight.supporting_postings}" in md
        assert insight.evidence_posting_ids[0] in md
        assert insight.finding in md
    assert "(+25 more)" in md  # 30 supporting postings, 5 ids shown


def test_markdown_renders_unavailable_salary_as_unavailable_not_zero():
    md = brief_to_markdown(real_brief())
    assert "Salary statistics: **unavailable** (sample size 0)" in md
    assert "Employer-disclosed pay share: **unavailable**" in md
    assert "Suggested salary band: **unavailable** (no reliable salary data)" in md
    assert "Results that carried salary figures we did not use: 5" in md
    assert "does not document the currency or payment period" in md
    assert not re.search(r"(?<![\d.])0%", md)  # a lone 0% would be a false "none were disclosed" claim
    for false_zero in (" 0 GBP", "0 per year", "median: 0", "Median: 0", "£0", "$0"):
        assert false_zero not in md


def test_markdown_shows_the_demand_numbers_and_keeps_totals_separate():
    md = brief_to_markdown(real_brief())
    assert "Unique relevant postings analysed: **40**" in md
    assert "Matching postings reported by Adzuna: unavailable" in md  # nothing in this fixture reported a total
    assert "Postings with a valid posting date: 40 of 40" in md
    assert "| 0-7 days | 40 |" in md and "Recency (as of 2026-12-13)" in md


def test_markdown_shows_a_reported_total_as_a_lower_bound():
    brief = real_brief(total_matching_postings=312)
    assert "at least 312 (a lower bound; kept separate from the analysed count)" in brief_to_markdown(brief)


def test_markdown_tables_for_employers_and_skills():
    md = brief_to_markdown(real_brief())
    assert "| Employer | Postings | Share |" in md and "| Acme | " in md
    assert "| Skill | Postings | Share of postings |" in md and "| SQL | 30 | 75% |" in md


def test_markdown_lists_questions_and_answers_with_skipped_ones_marked():
    md = brief_to_markdown(real_brief())
    assert "- Q: Which city?\n  - A: Bangalore" in md
    assert "- Q: Remote?\n  - A: (skipped)" in md
    assert "Postings analysed: 40" in md and "Assumptions:" in md and "Limitations:" in md


def test_markdown_for_a_brief_with_no_postings_says_so_plainly():
    md = brief_to_markdown(real_brief(0))
    assert "No evidence-backed findings" in md
    assert "Not judged: there was too little data (unavailable)" in md
    assert "No relevant postings were found" in md
    assert "Unique relevant postings analysed: **0**" in md


def test_markdown_for_a_brief_without_an_analysis_or_request():
    md = brief_to_markdown(make_brief())  # the plain schema fixture has neither
    assert md.startswith("# Market brief\n") and "The computed analysis is not included." in md


def test_markdown_shows_salary_statistics_only_when_a_sample_exists():
    analysis = MarketAnalysis(
        demand=DemandVolume(postings_analysed=4),
        compensation=CompensationStats(currency="GBP", period="year", sample_size=4, predicted_count=1, minimum=45000, median=60000, maximum=80000),
    )
    md = brief_to_markdown(make_brief(analysis=analysis, request=HiringRequest(role="Data Analyst")))
    assert "Sample: 4 postings with a usable salary (GBP per year); 1 estimated by the source" in md
    assert "Median: 60,000 GBP per year" in md and "Employer-disclosed pay share: **unavailable**" in md


def test_markdown_renders_a_salary_band_when_one_is_present():
    brief = make_brief()  # fixture carries a band
    band = brief.recommendations.suggested_salary_band
    assert isinstance(band, SalaryBand) and "60,000-80,000 GBP per year" in brief_to_markdown(brief)


def test_table_cells_are_escaped_and_single_line():
    brief = real_brief().model_copy(deep=True)
    brief.analysis.top_employers[0].employer = "Pipe | Corp\nLtd"
    md = brief_to_markdown(brief)
    assert "Pipe \\| Corp Ltd" in md


def test_markdown_scrubs_credentials():
    brief = real_brief()
    notes = brief.run_notes.model_copy(update={"limitations": [f"failed at app_key={API_KEY}"]})
    md = brief_to_markdown(brief.model_copy(update={"run_notes": notes}))
    assert API_KEY not in md and "app_key=***" in md


# ====================================================================== saving


def test_saving_writes_both_files_with_the_rendered_content(tmp_path):
    brief = real_brief()
    json_path, md_path = save_brief(brief, tmp_path / "outputs")
    assert json_path.name == "market-brief-data-analyst-bangalore.json" and md_path.suffix == ".md"
    assert json_path.read_text(encoding="utf-8") == brief_to_json(brief)
    assert md_path.read_text(encoding="utf-8") == brief_to_markdown(brief)
    assert MarketBrief.model_validate_json(json_path.read_text(encoding="utf-8")) == brief


def test_the_output_directory_is_created_and_nothing_temporary_is_left(tmp_path):
    target = tmp_path / "a" / "b" / "outputs"
    save_brief(real_brief(), target)
    assert sorted(p.suffix for p in target.iterdir()) == [".json", ".md"]  # no .tmp files


def test_a_hostile_name_cannot_escape_the_output_directory(tmp_path):
    out = tmp_path / "outputs"
    paths = save_brief(real_brief(), out, stem="../../etc/passwd")
    assert all(p.parent == out.resolve() for p in paths)
    assert [p.name for p in paths] == ["etc-passwd.json", "etc-passwd.md"]
    assert not (tmp_path / "etc").exists() and not list(tmp_path.glob("*.json"))


def test_a_role_with_path_characters_is_sanitised_in_the_default_name(tmp_path):
    brief = real_brief().model_copy(update={"request": HiringRequest(role="../Nurse/\\Admin", location="C:\\temp")})
    paths = save_brief(brief, tmp_path)
    assert all(p.parent == tmp_path.resolve() for p in paths) and "/" not in paths[0].name


def test_an_existing_report_is_never_overwritten(tmp_path):
    first = save_brief(real_brief(), tmp_path)
    second = save_brief(real_brief(), tmp_path)
    third = save_brief(real_brief(), tmp_path)
    assert [p.name for p in second] == ["market-brief-data-analyst-bangalore-2.json", "market-brief-data-analyst-bangalore-2.md"]
    assert third[0].name.endswith("-3.json") and len({*first, *second, *third}) == 6


def test_saved_files_never_contain_credentials(tmp_path):
    brief = real_brief()
    notes = brief.run_notes.model_copy(update={"limitations": [f"app_id={API_ID}&app_key={API_KEY}", "sk-ant-api03-ABCDEFGHIJKLMNOP"]})
    for path in save_brief(brief.model_copy(update={"run_notes": notes}), tmp_path):
        text = path.read_text(encoding="utf-8")
        assert API_KEY not in text and API_ID not in text and "ABCDEFGHIJKLMNOP" not in text


def test_files_are_utf8_with_unix_newlines(tmp_path):
    brief = real_brief().model_copy(update={"summary": "Demand for Données analysts is steady. Café roles recur."})
    _, md_path = save_brief(brief, tmp_path)
    raw = md_path.read_bytes()
    assert "Données".encode("utf-8") in raw and b"\r\n" not in raw


# ===================================================================== helpers


@pytest.mark.parametrize(
    "text, expected",
    [("Data Analyst", "data-analyst"), ("  ../x  ", "x"), ("???", "market-brief"), ("a" * 100, "a" * 60), ("Ünï Cödé", "n-c-d")],
)
def test_slugify(text, expected):
    assert slugify(text) == expected


def test_default_stem_uses_role_and_location_when_known():
    assert default_stem(real_brief()) == "market-brief-data-analyst-bangalore"
    assert default_stem(make_brief()) == "market-brief"


def test_scrub_masks_both_credential_styles_and_leaves_ordinary_text():
    assert scrub("x?app_id=ABC&app_key=DEF y") == "x?app_id=***&app_key=*** y"
    assert scrub("key=sk-ant-api03-abcdefghijk end") == "key=*** end"
    assert scrub("Python and SQL, 62% of postings") == "Python and SQL, 62% of postings"
