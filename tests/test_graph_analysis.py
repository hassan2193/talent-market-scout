"""End-to-end: request -> (clarification) -> plan -> fetch -> analyse -> brief, on fake LLM answers
and mocked Adzuna HTTP. No credentials, no network."""

import json
import logging
import math

from langgraph.types import Command

from talent_scout.graph import interrupt_payload, route_after_fetch, thread_config
from talent_scout.nodes.analyze import DEFAULT_SKILL_BATCH_SIZE, SkillExtraction
from talent_scout.nodes.brief import BriefDraft
from talent_scout.render import brief_to_json, brief_to_markdown, save_brief
from talent_scout.schemas import Confidence, JobPosting, MarketAnalysis, MarketBrief
from talent_scout.state import new_state
from tests.fakes import (
    AMBIGUOUS,
    API_ID,
    API_KEY,
    CLEAR,
    FakeLLM,
    assessment,
    brief_draft,
    broadening,
    build_test_graph,
    clarification,
    insight_draft,
    plan_draft,
    postings_from_messages,
    raw_posting,
    serve_adzuna,
    skills_for,
)


def start(graph, text="Data Analyst, Bangalore", thread="t1", **options):
    return graph.invoke(new_state(text, **options), thread_config(thread))


def snapshot(graph, thread="t1"):
    return graph.get_state(thread_config(thread))


def results(count, *, prefix="r", title="Data Analyst", employers=("Acme", "Globex", "Initech")):
    return [
        raw_posting(f"{prefix}{i:04d}", title, company={"display_name": employers[i % len(employers)]},
                    description=f"{title} role using SQL and Python.", salary_min=50000, salary_max=60000)
        for i in range(count)
    ]  # fmt: skip


def llm_for(**kwargs):
    kwargs.setdefault("intake", [CLEAR])
    kwargs.setdefault("plan", [plan_draft(country="in")])
    return FakeLLM(**kwargs)


# ============================================================ the whole flow


def test_a_request_becomes_an_evidence_backed_brief(respx_mock):
    serve_adzuna(respx_mock, {"Data Analyst": results(40)}, total=312)
    by_id = {f"r{i:04d}": ["SQL", "Python"] if i < 30 else ["SQL"] for i in range(40)}
    llm = llm_for(
        skills=[skills_for(by_id)],
        brief=[brief_draft(
            insights=[insight_draft("S1", finding="SQL is requested in 40 of 40 postings (100%)."), insight_draft("S2"), insight_draft("E1")],
            skills=["SQL", "Python"],
        )],
        repeat_last=True,  # the skills answer serves every batch
    )  # fmt: skip
    graph = build_test_graph(llm)

    result = start(graph)

    # every stage ran, in order, exactly as often as expected (40 postings = 2 skill batches of <= 30)
    assert (llm.intake_calls, llm.plan_calls, llm.tool_model_calls, llm.skills_calls, llm.brief_calls) == (1, 1, 1, 2, 1)
    assert snapshot(graph).next == ()

    analysis, brief = result["market_analysis"], result["market_brief"]
    assert isinstance(analysis, MarketAnalysis) and isinstance(brief, MarketBrief)
    assert analysis.demand.postings_analysed == len(result["postings"]) == 40
    assert analysis.demand.total_matching_postings == 312  # separate from the 40 analysed
    assert {s.skill: s.postings_count for s in analysis.top_skills} == {"SQL": 40, "Python": 30}
    assert result["posting_skills"]["r0000"] == ["Python", "SQL"]

    assert brief.analysis == analysis and brief.request.role == "Data Analyst"
    # SQL: 40 supporting, Python: 30, Acme: 14 of 40 postings. High needs 20+ supporting and 30+ analysed.
    assert [i.supporting_postings for i in brief.insights] == [40, 30, 14]
    assert [i.confidence for i in brief.insights] == [Confidence.HIGH, Confidence.HIGH, Confidence.MEDIUM]
    assert brief.recommendations.recommended_skills == ["SQL", "Python"]
    assert brief.recommendations.suggested_salary_band is None
    assert brief.run_notes.postings_analysed == 40
    assert 2 <= len(brief.summary.split(". ")) <= 3


def test_salary_stays_withheld_end_to_end_even_though_adzuna_returned_figures(respx_mock):
    serve_adzuna(respx_mock, {"Data Analyst": results(15)})  # every result carries salary_min/max
    result = start(build_test_graph(llm_for()))

    assert all(not p.has_salary and p.salary_currency is None for p in result["postings"])
    comp = result["market_analysis"].compensation
    assert comp.sample_size == 0 and comp.median is None and comp.currency is None and comp.disclosed_share is None
    assert comp.source_figures_withheld == 15  # the honest raw count, labelled as such
    brief = result["market_brief"]
    assert brief.recommendations.suggested_salary_band is None
    text = brief_to_json(brief) + brief_to_markdown(brief)
    assert "50000" not in text and "60000" not in text and "50,000" not in text
    assert any("Salary statistics are unavailable" in lim for lim in brief.run_notes.limitations)


def test_the_brief_renders_and_saves_from_the_real_graph_output(respx_mock, tmp_path):
    serve_adzuna(respx_mock, {"Data Analyst": results(20)})
    brief = start(build_test_graph(llm_for()))["market_brief"]
    json_path, md_path = save_brief(brief, tmp_path / "outputs")
    assert MarketBrief.model_validate_json(json_path.read_text(encoding="utf-8")) == brief
    md = md_path.read_text(encoding="utf-8")
    assert "unavailable" in md and "Confidence:" in md and "# Market brief: Data Analyst in Bangalore" in md


# ================================================================== routing


def test_enough_postings_go_straight_to_analysis_without_broadening(respx_mock):
    serve_adzuna(respx_mock, {"Data Analyst": results(10)})
    llm = llm_for()
    result = start(build_test_graph(llm))
    assert llm.broaden_calls == 0 and result["fetch_attempts"] == 1 and llm.skills_calls == 1 and llm.brief_calls == 1


def test_exhausted_retries_still_flow_into_analysis_with_what_was_collected(respx_mock):
    serve_adzuna(respx_mock, {"Data Analyst": results(1, prefix="a"), "Reporting Analyst": results(1, prefix="b", title="Reporting Analyst"),
                              "Insights Analyst": results(1, prefix="c", title="Insights Analyst")})  # fmt: skip
    llm = llm_for(broaden=[broadening(["Reporting Analyst"]), broadening(["Insights Analyst"])])

    result = start(build_test_graph(llm, min_postings=5))

    assert result["fetch_attempts"] == 3 and len(result["postings"]) == 3  # 2 retries, then on to analysis
    assert result["market_analysis"].demand.postings_analysed == 3
    brief = result["market_brief"]
    assert any("Only 3 unique relevant posting(s)" in lim and "continues with what is available" in lim for lim in brief.run_notes.limitations)
    assert brief.hiring_outlook.rating  # judged with a placeholder because 3 < 10 postings
    assert "placeholder" in brief.hiring_outlook.reason
    assert all(i.confidence is not Confidence.HIGH for i in brief.insights)  # three postings is thin


def test_zero_postings_still_end_with_a_valid_brief_and_no_wasted_model_calls(respx_mock):
    serve_adzuna(respx_mock, {})  # Adzuna has nothing
    llm = llm_for(broaden=[broadening(["Reporting Analyst"]), broadening(["Insights Analyst"])])

    result = start(build_test_graph(llm))

    assert result["fetch_attempts"] == 3 and result["postings"] == []
    assert (llm.skills_calls, llm.brief_calls) == (0, 0)  # nothing to analyse or write about
    brief = result["market_brief"]
    assert brief.insights == [] and brief.hiring_outlook is None
    assert brief.run_notes.postings_analysed == 0 and "No relevant postings were found" in brief.summary
    assert brief.recommendations.suggested_job_title == "Data Analyst"
    assert MarketBrief.model_validate_json(brief_to_json(brief)) == brief


def test_the_router_sends_both_enough_and_exhausted_to_analysis():
    from tests.fakes import search_state

    assert route_after_fetch(search_state(postings=[JobPosting.model_validate({"job_id": "1", "title": "t", "source_url": "https://x.example/1"})] * 3)) == "enough"
    assert route_after_fetch(search_state(fetch_attempts=3)) == "exhausted"
    graph = build_test_graph(FakeLLM()).get_graph()
    edges = {(e.source, e.target, e.conditional) for e in graph.edges}
    assert ("fetch_jobs", "analyze", True) in edges and ("analyze", "brief", False) in edges and ("brief", "__end__", False) in edges


# ============================================================== batching, end to end


def test_two_hundred_and_one_postings_are_batched_through_the_whole_graph(respx_mock):
    serve_adzuna(respx_mock, {"Data Analyst": results(230)})
    llm = llm_for()
    graph = build_test_graph(llm)

    result = start(graph)

    batches = [[p["id"] for p in postings_from_messages(m)] for m in llm.calls[SkillExtraction]]
    assert len(result["postings"]) == 230
    assert len(batches) == math.ceil(230 / DEFAULT_SKILL_BATCH_SIZE) == 8
    assert max(len(b) for b in batches) <= DEFAULT_SKILL_BATCH_SIZE <= 200
    assert sorted(i for b in batches for i in b) == sorted(p.job_id for p in result["postings"])
    skills = {s.skill: (s.postings_count, s.share_of_postings) for s in result["market_analysis"].top_skills}
    assert skills == {"SQL": (230, 1.0), "Microsoft Excel": (230, 1.0)}  # merged across all 8 batches; "Excel" is an alias
    assert len(result["posting_skills"]) == 230
    assert result["market_analysis"].skill_extraction.batches_total == 8
    assert llm.brief_calls == 1  # the brief is written once, from computed facts, however many postings there are


def test_a_failed_batch_in_the_graph_lowers_skill_confidence_and_is_reported(respx_mock):
    serve_adzuna(respx_mock, {"Data Analyst": results(60)})

    def down(messages):
        raise RuntimeError("model unavailable")

    llm = llm_for(skills=[skills_for({}, ["SQL"]), down], brief=[brief_draft(insights=[insight_draft("S1"), insight_draft("E1")])])
    result = start(build_test_graph(llm))

    skill_insight, employer_insight = result["market_brief"].insights
    assert result["market_analysis"].skill_extraction.batches_failed == 1
    assert skill_insight.supporting_postings == 30 and skill_insight.confidence is Confidence.MEDIUM  # High if complete
    assert employer_insight.confidence is Confidence.HIGH  # employer counts do not depend on skills
    assert any("Skill extraction failed for 1 of 2 batch(es)" in lim for lim in result["market_brief"].run_notes.limitations)


# ================================================ clarification, state and checkpoints


def test_interrupted_clarification_still_resumes_into_analysis_and_brief(respx_mock):
    serve_adzuna(respx_mock, {"Software Engineer": results(12, title="Software Engineer")})
    llm = FakeLLM(intake=[AMBIGUOUS], clarify=[clarification("Software Engineer", location="Houston")], plan=[plan_draft(country="us")])
    graph = build_test_graph(llm)

    paused = start(graph, "Engineer, Texas", thread="hitl")
    assert interrupt_payload(paused) is not None
    assert snapshot(graph, "hitl").next == ("clarify",)
    assert (llm.skills_calls, llm.brief_calls) == (0, 0)  # nothing downstream ran while paused

    result = graph.invoke(Command(resume=["Software", "Houston"]), thread_config("hitl"))

    brief = result["market_brief"]
    assert brief.request.role == "Software Engineer" and brief.request.location == "Houston"
    assert brief.run_notes.questions_asked and brief.run_notes.answers_received == ["Software", "Houston"]
    assert brief.run_notes.postings_analysed == 12


def test_threads_stay_isolated_through_analysis_and_brief(respx_mock):
    serve_adzuna(respx_mock, {"Data Analyst": results(12), "Nurse": results(12, prefix="n", title="Nurse")})
    llm = FakeLLM(
        intake=[CLEAR, assessment("Nurse", location="Leeds")],
        plan=[plan_draft(country="in"), plan_draft(country="gb")],
    )
    graph = build_test_graph(llm)
    a = start(graph, "Data Analyst, Bangalore", thread="A")
    b = start(graph, "Nurse, Leeds", thread="B")
    assert a["market_brief"].request.role == "Data Analyst" and b["market_brief"].request.role == "Nurse"
    assert snapshot(graph, "A").values["market_brief"].request.role == "Data Analyst"
    assert all(p.job_id.startswith("n") for p in snapshot(graph, "B").values["postings"])


def test_notes_accumulate_through_analysis_and_brief_without_duplicates(respx_mock):
    serve_adzuna(respx_mock, {"Data Analyst": results(15)})
    result = start(build_test_graph(llm_for()))
    limitations = result["limitations"]
    assert len(set(limitations)) == len(limitations) and len(set(result["assumptions"])) == len(result["assumptions"])
    for expected in ("Salary statistics are unavailable", "Skills are extracted from job titles", "hiring outlook is a directional proxy only"):
        assert any(expected in lim for lim in limitations), expected
    # the brief's own notes are the full, ordered record
    assert result["market_brief"].run_notes.limitations[: len(limitations) - 1] == limitations[: len(limitations) - 1]


def test_the_final_state_survives_checkpointing_without_warnings(respx_mock, caplog):
    serve_adzuna(respx_mock, {"Data Analyst": results(35)})
    graph = build_test_graph(llm_for())
    with caplog.at_level(logging.WARNING):
        result = start(graph)
        saved = snapshot(graph).values

    assert saved["market_analysis"] == result["market_analysis"] and isinstance(saved["market_analysis"], MarketAnalysis)
    assert saved["market_brief"] == result["market_brief"] and isinstance(saved["market_brief"], MarketBrief)
    assert saved["market_analysis"].demand.earliest_posted == result["market_analysis"].demand.earliest_posted  # dates survive
    assert saved["posting_skills"] == result["posting_skills"]
    assert all(isinstance(p, JobPosting) for p in saved["postings"])
    assert not [r for r in caplog.records if "unregistered" in r.getMessage()], caplog.text


def test_no_credential_reaches_the_final_state_or_the_report(respx_mock, tmp_path):
    serve_adzuna(respx_mock, {"Data Analyst": results(15)})
    result = start(build_test_graph(llm_for()))
    blob = json.dumps({k: v for k, v in result.items()}, default=str) + brief_to_json(result["market_brief"]) + brief_to_markdown(result["market_brief"])
    assert API_ID not in blob and API_KEY not in blob and "app_key=" not in blob


def test_the_brief_node_is_never_asked_about_postings_it_cannot_cite(respx_mock):
    serve_adzuna(respx_mock, {"Data Analyst": results(15)})
    llm = llm_for(brief=[brief_draft(insights=[insight_draft("D1"), insight_draft("S1")])])
    result = start(build_test_graph(llm))
    ids = {p.job_id for p in result["postings"]}
    for insight in result["market_brief"].insights:
        assert set(insight.evidence_posting_ids) <= ids
    prompt = llm.calls[BriefDraft][0][-1].content
    assert not any(job_id in prompt for job_id in ids)  # the brief prompt carries computed facts, not postings
