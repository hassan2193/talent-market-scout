"""brief node: evidence-backed insights, confidence, outlook, fallbacks."""

import json

import pytest

from talent_scout.evidence import MAX_EVIDENCE_IDS
from talent_scout.nodes.brief import (
    COMPUTED_JUSTIFICATION,
    PROXY_LIMITATION,
    PROXY_SUFFIX,
    BriefDraft,
    make_brief_node,
    one_line,
    sentence_count,
)
from talent_scout.schemas import Confidence, HiringRequest, MarketBrief, OutlookRating
from tests.fakes import (
    FakeLLM,
    brief_draft,
    facts_from_messages,
    insight_draft,
    make_postings,
    posting,
    run_analysis,
    search_state,
    skills_for,
)

H, M, L = Confidence.HIGH, Confidence.MEDIUM, Confidence.LOW


def state_for(postings, by_id=None, default=("SQL",), *, search_log=None, **overrides):
    """A state that has been through fetch and analysis, ready for the brief node."""
    llm = FakeLLM(skills=[skills_for(by_id or {}, list(default))], repeat_last=True)
    return run_analysis(llm, postings, search_log=search_log or [], **overrides)


def write(state, draft=None, llm=None):
    """Run the brief node. ``draft`` may be one BriefDraft or a callable/exception-raising item."""
    llm = llm or FakeLLM(brief=[draft] if draft is not None else None)
    return make_brief_node(llm)(state), llm


def brief_of(state, draft=None, **kwargs):
    updates, llm = write(state, draft, **kwargs)
    return updates["market_brief"], updates, llm


def skewed_state(n, supporting: dict[str, int]):
    """``n`` postings where skill X appears in the first ``supporting[X]`` of them."""
    postings = make_postings(n, employers=["Acme", "Globex", "Initech"])
    by_id = {}
    for skill, count in supporting.items():
        for p in postings[:count]:
            by_id.setdefault(p.job_id, []).append(skill)
    return postings, state_for(postings, by_id, default=())


# ======================================================================= zero postings


def test_no_postings_gives_an_honest_brief_without_calling_the_model():
    state = state_for([], total_matching_postings=40, fetch_attempts=3)
    brief, _, llm = brief_of(state)

    assert llm.brief_calls == 0
    assert brief.insights == [] and brief.hiring_outlook is None
    assert "No relevant postings were found" in brief.summary and "3 fetch attempt(s)" in brief.summary
    assert 2 <= sentence_count(brief.summary) <= 3
    rec = brief.recommendations
    assert (rec.suggested_job_title, rec.suggested_salary_band, rec.recommended_skills) == ("Data Analyst", None, [])
    assert brief.run_notes.postings_analysed == 0
    assert PROXY_LIMITATION in brief.run_notes.limitations
    assert MarketBrief.model_validate_json(brief.model_dump_json()) == brief


# ============================================================ insights and evidence


def test_insights_come_from_cited_facts_and_carry_computed_counts_and_evidence():
    postings, state = skewed_state(100, {"SQL": 62})
    draft = brief_draft(insights=[insight_draft("S1", finding="SQL dominates the requirements.", justification="Most postings name it.")])
    brief, _, _ = brief_of(state, draft)

    [insight] = brief.insights
    assert insight.finding == "SQL dominates the requirements."
    assert insight.supporting_postings == 62  # computed from the evidence, not stated by the model
    assert insight.confidence is H
    assert len(insight.evidence_posting_ids) == MAX_EVIDENCE_IDS
    sql = state["market_analysis"].top_skills[0]
    assert insight.evidence_posting_ids == sql.evidence_posting_ids[:MAX_EVIDENCE_IDS]  # a prefix of the full list
    assert set(insight.evidence_posting_ids) <= {p.job_id for p in postings}
    assert insight.justification.startswith("Most postings name it. Confidence High: 62 supporting of 100 analysed")


def test_support_is_the_union_of_the_cited_facts_evidence():
    _, state = skewed_state(40, {"SQL": 10, "Python": 10})  # disjoint? no: both on the first 10 postings
    draft = brief_draft(insights=[insight_draft("S1", "S2", finding="SQL and Python go together.")])
    brief, _, _ = brief_of(state, draft)
    assert brief.insights[0].supporting_postings == 10  # the same ten postings, counted once


def test_every_insight_traces_to_real_analysed_postings():
    postings, state = skewed_state(60, {"SQL": 40, "Python": 12, "Rust": 3})
    draft = brief_draft(insights=[insight_draft("D1"), insight_draft("S1"), insight_draft("S2"), insight_draft("E1"), insight_draft("S3")])
    brief, _, _ = brief_of(state, draft)
    ids = {p.job_id for p in postings}
    assert len(brief.insights) == 5
    for insight in brief.insights:
        assert insight.supporting_postings >= 1 and insight.evidence_posting_ids
        assert set(insight.evidence_posting_ids) <= ids
        assert len(insight.evidence_posting_ids) <= min(insight.supporting_postings, MAX_EVIDENCE_IDS)


# ================================================================== confidence


@pytest.mark.parametrize(
    "analysed, supporting, expected",
    [
        (100, 62, H),
        (100, 20, H),  # on the High boundary
        (100, 19, M),
        (100, 5, M),  # on the Medium boundary
        (100, 4, L),
        (30, 30, H),
        (29, 29, M),  # everything supports it but the sample is below 30
        (10, 10, M),
        (9, 9, L),  # thin sample
        (8, 8, L),
    ],
)
def test_confidence_follows_the_published_thresholds(analysed, supporting, expected):
    _, state = skewed_state(analysed, {"Skill": supporting})
    brief, _, _ = brief_of(state, brief_draft(insights=[insight_draft("S1")]))
    assert brief.insights[0].confidence is expected
    assert brief.insights[0].supporting_postings == supporting


def test_thin_evidence_never_gets_high_confidence_anywhere_in_the_brief():
    for analysed in (1, 3, 8, 12, 25, 29):
        _, state = skewed_state(analysed, {"SQL": analysed})
        brief, _, _ = brief_of(state, brief_draft(insights=[insight_draft("D1"), insight_draft("S1"), insight_draft("E1")]))
        assert all(i.confidence is not H for i in brief.insights), analysed


def test_the_model_cannot_set_confidence_or_counts():
    assert "confidence" not in BriefDraft.model_fields and "supporting_postings" not in BriefDraft.model_fields
    assert not {"confidence", "supporting_postings"} & set(type(insight_draft("D1")).model_fields)


def test_failed_skill_batches_lower_confidence_in_skill_findings_only():
    postings = make_postings(60, employers=["Acme"] * 60)

    def fail_second(messages):
        raise RuntimeError("down")

    llm = FakeLLM(skills=[skills_for({}, ["SQL"]), fail_second])  # 2 batches of 30: the second fails
    state = run_analysis(llm, postings, search_log=[])
    brief, _, _ = brief_of(state, brief_draft(insights=[insight_draft("S1"), insight_draft("E1")]))
    skill, employer = brief.insights
    assert skill.supporting_postings == 30 and skill.confidence is M  # would be High at full coverage
    assert "lowered one level because skill extraction covered only 50%" in skill.justification
    assert employer.supporting_postings == 60 and employer.confidence is H  # not a skill finding


# ============================================================== traceable numbers


def test_figures_that_exist_in_the_cited_facts_are_allowed():
    _, state = skewed_state(100, {"SQL": 62})
    draft = brief_draft(insights=[insight_draft("S1", finding="SQL is named in 62 of 100 postings (62%).", justification="Counted from 100 postings.")])
    brief, _, _ = brief_of(state, draft)
    assert brief.insights[0].finding == "SQL is named in 62 of 100 postings (62%)."
    assert not any("not in the computed data" in lim for lim in brief.run_notes.limitations)


@pytest.mark.parametrize(
    "finding",
    ["SQL is named in 95% of postings.", "About 70 postings want SQL.", "Pay is around £50k.", "Demand grew 3x this year."],
)
def test_a_figure_not_in_the_data_is_replaced_by_the_computed_statement(finding):
    _, state = skewed_state(100, {"SQL": 62})
    brief, _, _ = brief_of(state, brief_draft(insights=[insight_draft("S1", finding=finding)]))
    [insight] = brief.insights
    assert insight.finding == "SQL is requested in 62 of 100 postings (62%)."
    assert insight.justification.startswith(COMPUTED_JUSTIFICATION)
    assert any("1 finding(s) used wording with a figure that is not in the computed data" in lim for lim in brief.run_notes.limitations)


def test_figures_in_the_requesters_own_words_are_allowed():
    _, state = skewed_state(40, {"SQL": 30})
    state["hiring_request"] = HiringRequest(role="Level 2 Data Analyst", location="Bangalore")
    draft = brief_draft(insights=[insight_draft("S1", finding="Level 2 roles often ask for SQL.")])
    brief, _, _ = brief_of(state, draft)
    assert brief.insights[0].finding == "Level 2 roles often ask for SQL."


def test_an_unsupported_figure_in_the_justification_also_triggers_replacement():
    _, state = skewed_state(40, {"SQL": 30})
    draft = brief_draft(insights=[insight_draft("S1", finding="SQL matters.", justification="Salaries are 40% higher.")])
    brief, _, _ = brief_of(state, draft)
    assert brief.insights[0].finding.startswith("SQL is requested in 30 of 40")


def test_the_brief_json_contains_no_figure_that_the_data_cannot_explain():
    _, state = skewed_state(100, {"SQL": 62, "Python": 20})
    brief, _, _ = brief_of(state, brief_draft(insights=[insight_draft("S1"), insight_draft("S2"), insight_draft("D1")]))
    text = " ".join([brief.summary, *(i.finding for i in brief.insights), brief.hiring_outlook.reason])
    from talent_scout.evidence import untraceable_numbers

    facts = " ".join(f["statement"] for f in facts_from_messages(_prompt(state)))
    assert untraceable_numbers(text, facts) == set()


def _prompt(state):
    llm = FakeLLM()
    write(state, llm=llm)
    return llm.calls[BriefDraft][0]


# ============================================================ citing and dropping


def test_unknown_fact_ids_are_ignored_and_unsupported_insights_dropped():
    _, state = skewed_state(40, {"SQL": 30})
    draft = brief_draft(insights=[
        insight_draft("S1", "NOPE", finding="SQL leads."),   # one valid id is enough
        insight_draft("Z9", finding="Cites nothing real."),   # dropped
        insight_draft(finding="Cites nothing."),               # dropped
        insight_draft("s1", finding="Same fact again."),       # case-insensitive duplicate of the first: dropped
    ])  # fmt: skip
    brief, _, _ = brief_of(state, draft)
    assert [i.finding for i in brief.insights] == ["SQL leads."]
    assert any("3 proposed finding(s) were dropped" in lim for lim in brief.run_notes.limitations)


def test_a_fact_without_evidence_cannot_support_an_insight():
    postings = make_postings(60)

    def fail_second(messages):
        raise RuntimeError("down")

    state = run_analysis(FakeLLM(skills=[skills_for({}, ["SQL"]), fail_second]), postings)
    brief, _, _ = brief_of(state, brief_draft(insights=[insight_draft("X1", finding="Coverage was partial.")]))
    assert "Coverage was partial." not in [i.finding for i in brief.insights]  # X1 has no postings behind it
    assert brief.insights  # the computed fallback findings stand in


def test_when_no_proposed_insight_is_usable_computed_findings_stand_in():
    _, state = skewed_state(40, {"SQL": 30})
    brief, _, _ = brief_of(state, brief_draft(insights=[insight_draft("Z1"), insight_draft("Z2")]))
    assert 1 <= len(brief.insights) <= 4
    assert brief.insights[0].finding.startswith("40 unique relevant postings were analysed")
    assert all(i.justification.startswith(COMPUTED_JUSTIFICATION) for i in brief.insights)
    assert any("No proposed finding was usable" in lim for lim in brief.run_notes.limitations)


def test_at_most_six_insights_are_kept():
    _, state = skewed_state(60, {f"Skill{i}": 30 - i for i in range(8)})
    draft = brief_draft(insights=[insight_draft(f"S{i}") for i in range(1, 9)])
    assert len(brief_of(state, draft)[0].insights) == 6


# ====================================================================== summary


def test_a_good_summary_is_kept():
    _, state = skewed_state(40, {"SQL": 30})
    summary = "Demand is steady across 40 postings. SQL is the most requested skill."
    assert brief_of(state, brief_draft(summary=summary))[0].summary == summary


@pytest.mark.parametrize(
    "summary",
    ["", "Only one sentence here.", "One. Two. Three. Four.", "Two sentences. But 99 invented postings exist."],
)
def test_an_unusable_summary_is_replaced_by_a_computed_one(summary):
    _, state = skewed_state(40, {"SQL": 30})
    brief, _, _ = brief_of(state, brief_draft(summary=summary))
    assert brief.summary.startswith("40 unique relevant postings were analysed for Data Analyst")
    assert "The most requested skill was SQL, in 75% of postings." in brief.summary
    assert 2 <= sentence_count(brief.summary) <= 3
    assert any("computed summary was used" in lim for lim in brief.run_notes.limitations)


# ================================================================= recommendations


def test_the_salary_band_is_always_none_and_no_salary_is_stated():
    _, state = skewed_state(40, {"SQL": 30})
    brief, _, llm = brief_of(state, brief_draft(summary="Pay looks strong. Roles are plentiful.", reason="Salaries are high, a directional proxy."))
    assert brief.recommendations.suggested_salary_band is None
    system = llm.calls[BriefDraft][0][0].content
    assert "Salary data is unavailable" in system and "Do not state, estimate or hint at any salary" in system
    assert not any(symbol in brief.model_dump_json() for symbol in ("£", "$", "€", "salary_band\": {"))


def test_the_suggested_title_comes_from_the_observed_postings():
    postings = make_postings(5, title="Data Analyst") + [posting(f"x{i}", "Senior Data Analyst (SQL)") for i in range(3)]
    state = state_for(postings)
    brief, _, _ = brief_of(state, brief_draft(title="Senior Data Analyst"))
    assert brief.recommendations.suggested_job_title == "Senior Data Analyst"
    assert any("is contained in 3 of 8 analysed posting titles" in a for a in brief.run_notes.assumptions)


def test_an_invented_title_falls_back_to_the_most_common_observed_one():
    postings = make_postings(5, title="Data Analyst") + [posting(f"x{i}", f"Unique Title {i}") for i in range(3)]
    brief, _, _ = brief_of(state_for(postings), brief_draft(title="Chief Wizard"))
    assert brief.recommendations.suggested_job_title == "Data Analyst"
    assert any("most common observed title (5 of 8 postings)" in a for a in brief.run_notes.assumptions)


def test_with_no_repeated_titles_the_requested_role_is_suggested():
    postings = [posting(f"p{i}", f"Distinct Title {i}") for i in range(4)]
    brief, _, _ = brief_of(state_for(postings), brief_draft(title=""))
    assert brief.recommendations.suggested_job_title == "Data Analyst"
    assert any("No job title was shared by two or more postings" in a for a in brief.run_notes.assumptions)


def test_recommended_skills_must_be_counted_skills_and_variants_are_normalised():
    _, state = skewed_state(40, {"PostgreSQL": 30, "Python": 20, "Rust": 3})
    draft = brief_draft(skills=["postgres", "Python 3", "Haskell", "Python", "COBOL"])
    brief, _, _ = brief_of(state, draft)
    assert brief.recommendations.recommended_skills == ["PostgreSQL", "Python"]  # variants merged, unknowns dropped
    assert any("2 recommended skill(s) were not among the counted skills" in lim for lim in brief.run_notes.limitations)


def test_without_usable_skill_picks_the_top_counted_skills_are_recommended():
    _, state = skewed_state(40, {f"Skill{i}": 30 - i for i in range(8)})
    brief, _, _ = brief_of(state, brief_draft(skills=["Nonexistent"]))
    assert brief.recommendations.recommended_skills == [f"Skill{i}" for i in range(5)]


def test_at_most_eight_skills_are_recommended():
    _, state = skewed_state(40, {f"Skill{i}": 30 - i for i in range(12)})
    brief, _, _ = brief_of(state, brief_draft(skills=[f"Skill{i}" for i in range(12)]))
    assert len(brief.recommendations.recommended_skills) == 8


# ======================================================================= outlook


def test_outlook_is_judged_from_the_model_with_a_proxy_caveat():
    _, state = skewed_state(40, {"SQL": 30})
    brief, _, _ = brief_of(state, brief_draft(rating="Hard to fill", reason="Few employers dominate hiring, a directional proxy of demand."))
    assert brief.hiring_outlook.rating is OutlookRating.HARD_TO_FILL
    assert "directional proxy" in brief.hiring_outlook.reason
    assert PROXY_LIMITATION in brief.run_notes.limitations


@pytest.mark.parametrize("rating", list(OutlookRating))
def test_every_outlook_rating_is_supported(rating):
    _, state = skewed_state(40, {"SQL": 30})
    assert brief_of(state, brief_draft(rating=rating.value))[0].hiring_outlook.rating is rating


def test_the_proxy_framing_is_added_when_the_reason_omits_it():
    _, state = skewed_state(40, {"SQL": 30})
    brief, _, _ = brief_of(state, brief_draft(reason="Demand is broad across employers."))
    assert brief.hiring_outlook.reason == "Demand is broad across employers." + PROXY_SUFFIX


def test_a_long_or_multiline_reason_becomes_one_valid_line():
    _, state = skewed_state(40, {"SQL": 30})
    brief, _, _ = brief_of(state, brief_draft(reason="line one\nline two " + "very long text " * 40))
    reason = brief.hiring_outlook.reason
    assert "\n" not in reason and len(reason) <= 200 and "proxy" in reason.lower()


def test_an_untraceable_figure_in_the_outlook_reason_is_replaced():
    _, state = skewed_state(100, {"SQL": 62})
    brief, _, _ = brief_of(state, brief_draft(reason="Candidates take about 45 days to hire."))
    assert brief.hiring_outlook.reason.startswith("Based on 100 postings from 3 employers.")
    assert "45" not in brief.hiring_outlook.reason
    assert any("proposed outlook reason contained a figure" in lim for lim in brief.run_notes.limitations)


def test_limited_data_is_flagged_in_the_reason():
    _, state = skewed_state(12, {"SQL": 12})
    brief, _, _ = brief_of(state, brief_draft(reason="Demand looks moderate, a directional proxy."))
    assert brief.hiring_outlook.reason.startswith("Limited data: ")


@pytest.mark.parametrize("count", [1, 3, 9])
def test_too_few_postings_get_a_neutral_placeholder_not_a_judgement(count):
    _, state = skewed_state(count, {"SQL": count})
    brief, _, _ = brief_of(state, brief_draft(rating="Hard to fill", reason="Very hard to fill."))
    outlook = brief.hiring_outlook
    assert outlook.rating is OutlookRating.COMPETITIVE  # the model's strong claim is not used
    assert f"Only {count} postings" in outlook.reason and "placeholder, not a finding" in outlook.reason
    assert any(f"Only {count} posting(s) were analysed, fewer than the 10 needed" in lim for lim in brief.run_notes.limitations)


def test_the_proxy_limitation_is_always_recorded():
    for state in (state_for([]), skewed_state(3, {"SQL": 3})[1], skewed_state(60, {"SQL": 50})[1]):
        assert PROXY_LIMITATION in brief_of(state)[0].run_notes.limitations


# ===================================================================== run notes


def test_run_notes_carry_questions_answers_postings_assumptions_and_limitations():
    _, state = skewed_state(40, {"SQL": 30})
    state.update(
        clarification_questions=["Which discipline?", "Which city?"],
        clarification_answers=["Data", ""],
        assumptions=["Read Bangalore as Bengaluru."],
        limitations=["Earlier limitation."],
        errors=["Fetch attempt 1: something failed."],
    )
    notes = brief_of(state)[0].run_notes
    assert notes.questions_asked == ["Which discipline?", "Which city?"]
    assert notes.answers_received == ["Data", ""]  # a skipped answer stays aligned
    assert notes.postings_analysed == 40
    assert notes.assumptions[0] == "Read Bangalore as Bengaluru."
    assert notes.limitations[0] == "Earlier limitation."
    assert any("1 error(s) occurred during the run: Fetch attempt 1: something failed." in lim for lim in notes.limitations)


def test_many_errors_are_summarised_not_dumped():
    _, state = skewed_state(12, {"SQL": 12})
    state["errors"] = [f"error {i}" for i in range(7)]
    note = next(lim for lim in brief_of(state)[0].run_notes.limitations if "error(s) occurred" in lim)
    assert note.startswith("7 error(s)") and "error 0; error 1; error 2" in note and "and 4 more" in note


def test_the_request_and_the_analysis_travel_with_the_brief():
    _, state = skewed_state(40, {"SQL": 30})
    brief = brief_of(state)[0]
    assert brief.request == state["hiring_request"] and brief.analysis == state["market_analysis"]


def test_state_notes_are_not_duplicated_in_the_update():
    _, state = skewed_state(40, {"SQL": 30})
    updates, _ = write(state)
    first = updates["limitations"]
    updates_again, _ = write({**state, "limitations": [*state["limitations"], *first]})
    assert "limitations" not in updates_again  # already on record


# ================================================================== failures


def test_if_the_model_fails_a_computed_brief_is_still_produced():
    _, state = skewed_state(40, {"SQL": 30})

    def down(messages):
        raise RuntimeError("model unavailable")

    brief, _, _ = brief_of(state, down)
    assert brief.insights and brief.insights[0].finding.startswith("40 unique relevant postings were analysed")
    assert brief.hiring_outlook is None  # not judged without the model
    assert any("narrative could not be generated (RuntimeError)" in lim for lim in brief.run_notes.limitations)
    assert any("No hiring outlook was produced" in lim for lim in brief.run_notes.limitations)
    assert brief.recommendations.suggested_salary_band is None
    assert MarketBrief.model_validate_json(brief.model_dump_json()) == brief


def test_a_wrongly_typed_model_answer_is_treated_as_a_failure():
    _, state = skewed_state(40, {"SQL": 30})
    brief, _, _ = brief_of(state, {"not": "a BriefDraft"})
    assert any("TypeError" in lim for lim in brief.run_notes.limitations) and brief.hiring_outlook is None


def test_without_an_analysis_or_request_the_node_reports_and_does_not_call_the_model():
    llm = FakeLLM()
    out = make_brief_node(llm)(search_state())
    assert "market_brief" not in out and out["errors"] == ["Cannot write the brief without a hiring request and an analysis."]
    assert llm.brief_calls == 0


# ======================================================================== prompt


def test_the_prompt_shows_closed_lists_and_computed_facts_only():
    postings, state = skewed_state(40, {"SQL": 30, "Python": 10})
    llm = FakeLLM()
    write(state, llm=llm)
    system, human = llm.calls[BriefDraft][0]
    assert llm.structured_kwargs[BriefDraft] == {"method": "json_schema"}
    assert "directional proxy" in system.content and "not how many candidates exist" in system.content
    assert "Postings analysed: 40" in human.content and "Requested role: Data Analyst" in human.content
    facts = facts_from_messages(llm.calls[BriefDraft][0])
    assert {f["id"] for f in facts} >= {"D1", "S1", "S2", "E1"}
    assert "- SQL" in human.content  # the skills it may recommend
    assert not any(p.job_id in human.content for p in postings)  # raw postings are not sent at all


def test_one_line_helper():
    assert one_line("a  b\n c") == "a b c"
    assert len(one_line("word " * 100)) <= 200 and one_line("word " * 100).endswith("...")
    assert one_line("x" * 500, 50).endswith("...") and len(one_line("x" * 500, 50)) <= 50


def test_the_draft_model_is_lenient_so_a_sloppy_answer_still_parses():
    draft = BriefDraft.model_validate({"summary": "x"})
    assert draft.insights == [] and draft.outlook_rating is OutlookRating.COMPETITIVE and json.loads(draft.model_dump_json())
