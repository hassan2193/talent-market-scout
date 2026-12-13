"""analyze node: demand, compensation (withheld), and batched skill extraction."""

import json
import math
from datetime import date

import pytest

from talent_scout.nodes.analyze import (
    DEFAULT_SKILL_BATCH_SIZE,
    MAX_SKILL_BATCH_SIZE,
    SNIPPET_LIMITATION,
    SkillExtraction,
    make_analyze_node,
    split_batches,
    unique_postings,
)
from talent_scout.prompts import MAX_DESCRIPTION_CHARS
from tests.fakes import (
    API_KEY,
    FIXED_NOW,
    FakeLLM,
    make_postings,
    postings_from_messages,
    posting,
    run_analysis,
    search_state,
    skill_batch,
    skills_for,
)

def llm_with(by_id=None, default=("SQL",), **kwargs):
    return FakeLLM(skills=[skills_for(by_id or {}, list(default))], repeat_last=True, **kwargs)


def analyse(postings, llm=None, **state):
    result = run_analysis(llm or llm_with(), postings, **state)
    return result["market_analysis"], result


# ================================================================= demand and volume


def test_empty_posting_list_gives_an_honest_empty_analysis_without_calling_the_model():
    llm = FakeLLM()
    analysis, state = analyse([], llm, total_matching_postings=50)

    demand = analysis.demand
    assert demand.postings_analysed == 0
    assert demand.total_matching_postings == 50  # carried separately even with nothing analysed
    assert (demand.postings_with_dates, demand.recency, demand.earliest_posted, demand.distinct_employers) == (0, [], None, 0)
    assert analysis.top_skills == [] and analysis.top_employers == [] and analysis.skill_extraction is None
    assert llm.skills_calls == 0
    assert state["posting_skills"] == {}
    assert any("No relevant postings were found" in lim for lim in state["limitations"])


def test_a_single_posting():
    analysis, state = analyse([posting("only", employer="Acme")])
    assert analysis.demand.postings_analysed == 1
    assert [(e.employer, e.postings_count) for e in analysis.top_employers] == [("Acme", 1)]
    [skill] = analysis.top_skills
    assert (skill.skill, skill.postings_count, skill.share_of_postings, skill.evidence_posting_ids) == ("SQL", 1, 1.0, ["only"])
    assert state["posting_skills"] == {"only": ["SQL"]}


def test_multiple_postings_are_counted_once_each():
    analysis, _ = analyse(make_postings(12))
    assert analysis.demand.postings_analysed == 12


def test_repeated_postings_are_counted_once_and_reported():
    original = posting("a1", employer="Acme")
    same_id = posting("a1", employer="Acme")
    same_url_new_id = posting("b2", employer="Acme").model_copy(update={"source_url": original.source_url})
    other = posting("c3", employer="Acme")

    analysis, state = analyse([original, same_id, same_url_new_id, other])

    assert analysis.demand.postings_analysed == 2
    assert analysis.top_skills[0].postings_count == 2  # not 4: a skill counts once per unique posting
    assert any("2 repeated posting(s) were removed again" in lim for lim in state["limitations"])
    assert [p.job_id for p in unique_postings([original, same_id, other])[0]] == ["a1", "c3"]


def test_total_matching_is_kept_apart_from_postings_analysed():
    analysis, _ = analyse(make_postings(3), total_matching_postings=1200)
    assert analysis.demand.total_matching_postings == 1200
    assert analysis.demand.postings_analysed == 3
    analysis, _ = analyse(make_postings(3), total_matching_postings=None)
    assert analysis.demand.total_matching_postings is None  # unknown stays unknown, not 0


# ------------------------------------------------------------------- employers


def test_employer_frequency_counts_postings_per_employer():
    employers = ["Acme"] * 4 + ["Globex"] * 2 + ["Initech"]
    analysis, _ = analyse([posting(f"p{i}", employer=e) for i, e in enumerate(employers)])
    assert [(e.employer, e.postings_count) for e in analysis.top_employers] == [("Acme", 4), ("Globex", 2), ("Initech", 1)]
    assert analysis.demand.distinct_employers == 3


def test_employer_names_are_merged_by_case_and_spacing_and_unnamed_postings_are_reported():
    postings = [
        posting("1", employer="Acme Ltd"),
        posting("2", employer="ACME LTD"),
        posting("3", employer=" acme  ltd "),
        posting("4", employer=None),
        posting("5", employer="  "),
    ]
    analysis, state = analyse(postings)
    assert [(e.employer, e.postings_count) for e in analysis.top_employers] == [("Acme Ltd", 3)]
    assert analysis.demand.distinct_employers == 1
    assert any("2 of 5 analysed postings had no employer name" in lim for lim in state["limitations"])


def test_only_the_top_employers_are_listed():
    analysis, _ = analyse([posting(f"p{i}", employer=f"Employer {i}") for i in range(25)])
    assert len(analysis.top_employers) == 10 and analysis.demand.distinct_employers == 25


# ------------------------------------------------------------------ dates and recency


def test_postings_without_dates_are_counted_and_do_not_distort_recency():
    postings = [posting("1", posted="2026-12-10T00:00:00Z"), posting("2", posted=None), posting("3", posted=None)]
    demand = analyse(postings)[0].demand
    assert demand.postings_analysed == 3 and demand.postings_with_dates == 1
    assert sum(b.postings_count for b in demand.recency) == 1  # buckets cover dated postings only
    assert demand.earliest_posted == demand.latest_posted == date(2026, 12, 10)


def test_no_dates_at_all_means_no_recency_and_no_dates():
    demand = analyse([posting("1", posted=None), posting("2", posted=None)])[0].demand
    assert demand.postings_with_dates == 0
    assert demand.recency == [] and demand.recency_as_of is None
    assert demand.earliest_posted is None and demand.latest_posted is None


def test_recency_distribution_by_age_band():
    # FIXED_NOW is 2026-12-13
    dates = {"a": "2026-12-13", "b": "2026-12-06", "c": "2026-12-05", "d": "2026-11-13", "e": "2026-11-12",
             "f": "2026-09-14", "g": "2026-09-13", "h": "2025-01-01", "future": "2026-12-20"}  # fmt: skip
    postings = [posting(job_id, posted=f"{day}T10:00:00Z") for job_id, day in dates.items()]
    demand = analyse(postings)[0].demand
    assert demand.recency_as_of == date(2026, 12, 13)
    assert {b.label: b.postings_count for b in demand.recency} == {
        "0-7 days": 3,  # today, exactly 7 days ago, and a date in the future (clock skew -> age 0)
        "8-30 days": 2,  # 8 days and exactly 30 days
        "31-90 days": 2,  # 31 days and exactly 90 days
        "over 90 days": 2,
    }
    assert demand.postings_with_dates == 9 == sum(b.postings_count for b in demand.recency)
    assert (demand.earliest_posted, demand.latest_posted) == (date(2025, 1, 1), date(2026, 12, 20))


# ===================================================================== compensation


def search_log(*entries):
    return [{"ok": True, "salaries_withheld": n} if isinstance(n, int) else n for n in entries]


def test_salary_figures_are_withheld_and_nothing_is_calculated():
    analysis, state = analyse(make_postings(10), search_log=search_log(5, 7, {"ok": False, "salaries_withheld": 99}))
    comp = analysis.compensation

    assert comp.sample_size == 0
    assert (comp.minimum, comp.p25, comp.median, comp.p75, comp.maximum) == (None, None, None, None, None)
    assert (comp.currency, comp.period) == (None, None)  # never invented
    assert comp.disclosed_share is None  # unavailable, which is not the same as 0%
    assert comp.predicted_count == 0
    assert comp.source_figures_withheld == 12  # only successful searches count; the failed one is ignored
    assert "does not document the currency or payment period" in comp.unavailable_reason
    assert analysis.demand.postings_with_salary is None  # unknown, not 0


def test_the_withheld_salary_limitation_is_explicit_and_does_not_claim_disclosure():
    _, state = analyse(make_postings(5), search_log=search_log(4))
    [note] = [lim for lim in state["limitations"] if lim.startswith("Salary statistics are unavailable")]
    assert "does not state the currency or payment period" in note
    assert "4 returned result(s) carried salary figures that were withheld" in note
    assert "before de-duplication" in note and "not a share of the analysed postings" in note
    assert "cannot be established" in note and "employer-disclosed pay is unavailable" in note
    lowered = note.lower()
    assert "verified" not in lowered and "employer-stated salaries were" not in lowered


def test_without_a_search_log_the_withheld_count_is_unknown_not_zero():
    comp = analyse(make_postings(3))[0].compensation
    assert comp.source_figures_withheld is None and comp.sample_size == 0
    _, state = analyse(make_postings(3))
    assert not any("returned result(s) carried salary figures" in lim for lim in state["limitations"])


def test_no_salary_figure_or_unit_appears_anywhere_in_the_analysis():
    analysis, _ = analyse(make_postings(8), search_log=search_log(6))
    dumped = json.dumps(analysis.model_dump(mode="json"))
    for unit in ("GBP", "USD", "EUR", "INR", "per year", "annual", "salary_band"):
        assert unit not in dumped
    comp = analysis.model_dump(mode="json")["compensation"]
    assert {k: comp[k] for k in ("currency", "period", "minimum", "p25", "median", "p75", "maximum", "disclosed_share")} == {
        k: None for k in ("currency", "period", "minimum", "p25", "median", "p75", "maximum", "disclosed_share")
    }


def test_zero_sample_size_statistics_are_all_none_even_with_no_postings():
    comp = analyse([], search_log=search_log(3))[0].compensation
    assert comp.sample_size == 0 and comp.median is None and comp.source_figures_withheld == 3


def test_statistics_exist_only_for_postings_with_an_explicit_currency_and_period():
    usable = [
        posting(f"s{i}", salary_min=lo, salary_max=hi, salary_currency="GBP", salary_period="year", salary_is_predicted=predicted)
        for i, (lo, hi, predicted) in enumerate([(40000, 50000, False), (50000, 60000, True), (60000, 70000, False), (70000, 90000, False)])
    ]
    comp = analyse(usable + make_postings(3))[0].compensation  # three more postings carry nothing
    assert (comp.sample_size, comp.currency, comp.period.value, comp.predicted_count) == (4, "GBP", "year", 1)
    assert comp.minimum == 45000 and comp.maximum == 80000 and comp.median == 60000  # midpoints 45k 55k 65k 80k
    assert comp.minimum <= comp.p25 <= comp.median <= comp.p75 <= comp.maximum
    assert comp.disclosed_share is None  # still unavailable: the source cannot establish it


def test_mixed_currencies_use_the_largest_group_and_say_so():
    gbp = [posting(f"g{i}", salary_min=50000, salary_currency="GBP", salary_period="year") for i in range(3)]
    usd = [posting("u1", salary_min=90000, salary_currency="USD", salary_period="year")]
    analysis, state = analyse(gbp + usd)
    assert (analysis.compensation.currency, analysis.compensation.sample_size) == ("GBP", 3)
    assert any("2 different currency/period combinations" in lim and "exclude 1 posting" in lim for lim in state["limitations"])


# ======================================================================== skills


def test_skills_are_extracted_per_posting_id_and_recorded():
    postings = [posting("p1"), posting("p2"), posting("p3")]
    llm = llm_with({"p1": ["Python", "SQL"], "p2": ["SQL"], "p3": []})
    analysis, state = analyse(postings, llm)
    assert state["posting_skills"] == {"p1": ["Python", "SQL"], "p2": ["SQL"], "p3": []}
    assert {s.skill: s.postings_count for s in analysis.top_skills} == {"SQL": 2, "Python": 1}


def test_a_skill_counts_once_per_posting_however_often_it_is_listed():
    llm = llm_with({"p1": ["SQL", "sql", "SQL ", "Sql", "Postgres", "PostgreSQL", "postgresql"], "p2": ["SQL"]}, default=())
    analysis, state = analyse([posting("p1"), posting("p2")], llm)
    counts = {s.skill: s.postings_count for s in analysis.top_skills}
    assert counts == {"SQL": 2, "PostgreSQL": 1}
    assert state["posting_skills"]["p1"] == ["PostgreSQL", "SQL"]


def test_aliases_are_merged_across_postings_and_different_skills_are_not():
    by_id = {
        "p1": ["Postgres", "ReactJS", "NodeJS", "SQL"],
        "p2": ["PostgreSQL", "React", "Node.js", "MySQL"],
        "p3": ["postgres", "React.js", "node js", "Node", "Angular"],
        "p4": ["AngularJS"],
    }
    postings = [posting(i) for i in by_id]
    analysis, _ = analyse(postings, llm_with(by_id, default=()))
    counts = {s.skill: s.postings_count for s in analysis.top_skills}
    assert counts["PostgreSQL"] == 3 and counts["React"] == 3 and counts["Node.js"] == 3
    # genuinely different skills stay apart
    assert counts["SQL"] == 1 and counts["MySQL"] == 1
    assert counts["Node"] == 1 and counts["Angular"] == 1 and counts["AngularJS"] == 1
    assert "Postgres" not in counts and "ReactJS" not in counts and "NodeJS" not in counts


def test_frequency_and_percentage_are_computed_by_python_over_all_unique_postings():
    postings = make_postings(8)
    by_id = {p.job_id: ["SQL"] for p in postings[:6]} | {postings[0].job_id: ["SQL", "Python"], postings[1].job_id: ["SQL", "Python"]}
    analysis, _ = analyse(postings, llm_with(by_id, default=()))
    sql, python = analysis.top_skills
    assert (sql.skill, sql.postings_count) == ("SQL", 6)
    assert sql.share_of_postings == pytest.approx(6 / 8)  # denominator: all 8, not just the 6 with the skill
    assert (python.skill, python.postings_count) == ("Python", 2) and python.share_of_postings == 0.25


def test_skills_rank_by_count_then_name():
    by_id = {"p1": ["Beta", "Alpha", "Gamma"], "p2": ["Gamma", "Beta"], "p3": ["Beta"]}
    analysis, _ = analyse([posting(i) for i in by_id], llm_with(by_id, default=()))
    assert [s.skill for s in analysis.top_skills] == ["Beta", "Gamma", "Alpha"]


def test_every_skill_count_has_its_evidence_postings():
    by_id = {"p1": ["SQL"], "p2": ["SQL", "Python"], "p3": ["Python"], "p4": []}
    analysis, _ = analyse([posting(i) for i in by_id], llm_with(by_id, default=()))
    evidence = {s.skill: s.evidence_posting_ids for s in analysis.top_skills}
    assert evidence == {"Python": ["p2", "p3"], "SQL": ["p1", "p2"]}
    assert all(len(s.evidence_posting_ids) == s.postings_count for s in analysis.top_skills)


def test_only_the_top_skills_are_kept():
    many = {"p1": [f"Skill {i:02d}" for i in range(40)]}
    analysis, state = analyse([posting("p1")], llm_with(many, default=()))
    assert len(analysis.top_skills) == 15 and len(state["posting_skills"]["p1"]) == 40  # the record keeps all


# ----------------------------------------------------------- invalid ids and answers


def test_posting_ids_that_were_not_in_the_input_are_rejected():
    answer = skill_batch(p1=["SQL"], ghost=["Hacking"], P2=["Wrong case"], **{"": ["Empty id"]})
    analysis, state = analyse([posting("p1"), posting("p2")], FakeLLM(skills=[answer]))
    assert set(state["posting_skills"]) == {"p1"}  # nothing stored for ids we never sent
    assert [s.skill for s in analysis.top_skills] == ["SQL"]
    assert any("3 skill entr(y/ies) named a posting id that was not in the batch" in lim for lim in state["limitations"])
    assert any("1 posting(s) in successful batches were left out" in lim for lim in state["limitations"])  # p2 was omitted


def test_an_id_from_another_batch_is_rejected_too():
    postings = make_postings(4)
    first_batch_answer = skill_batch(p0000=["SQL"], p0001=["SQL"], p0003=["Smuggled"])  # p0003 belongs to batch 2
    second_batch_answer = skill_batch(p0002=["Python"], p0003=["Rust"])
    analysis, state = analyse(postings, FakeLLM(skills=[first_batch_answer, second_batch_answer]), batch_size=2)
    assert state["posting_skills"]["p0003"] == ["Rust"]  # only the answer from its own batch
    assert "Smuggled" not in {s.skill for s in analysis.top_skills}
    assert any("1 skill entr(y/ies)" in lim for lim in state["limitations"])


def test_a_posting_answered_twice_is_merged_and_counted_once():
    answer = skill_batch(p1=["SQL", "Python"])
    answer.postings.append(answer.postings[0].model_copy(update={"skills": ["sql", "Rust"]}))
    analysis, state = analyse([posting("p1")], FakeLLM(skills=[answer]))
    assert state["posting_skills"]["p1"] == ["Python", "Rust", "SQL"]
    assert {s.skill: s.postings_count for s in analysis.top_skills} == {"SQL": 1, "Python": 1, "Rust": 1}


def test_a_posting_answered_twice_does_not_inflate_its_spelling_vote():
    """The displayed name for an unlisted skill is the commonest spelling, one vote per posting."""
    first = skill_batch(p1=["tableau"], p2=["Tableau"], p3=["Tableau"])
    first.postings.append(first.postings[0].model_copy())  # p1 answered a second time, same spelling
    analysis, _ = analyse([posting("p1"), posting("p2"), posting("p3")], FakeLLM(skills=[first]))
    [skill] = analysis.top_skills
    assert (skill.skill, skill.postings_count) == ("Tableau", 3)  # 2 postings spell it "Tableau", 1 "tableau"


def test_junk_skill_names_are_ignored():
    answer = skill_batch(p1=["SQL", "", "   ", "x" * 200, "---"])
    analysis, _ = analyse([posting("p1")], FakeLLM(skills=[answer]))
    assert [s.skill for s in analysis.top_skills] == ["SQL"]


# ============================================================== batching (201+ postings)


def prompt_ids(llm):
    return [[p["id"] for p in postings_from_messages(m)] for m in llm.calls[SkillExtraction]]


@pytest.mark.parametrize("count", [201, 250, 450])
def test_more_than_200_postings_are_split_into_bounded_batches(count):
    postings = make_postings(count)
    llm = llm_with({}, default=("SQL",))
    analysis, state = analyse(postings, llm)  # default batch size

    batches = prompt_ids(llm)
    assert len(batches) == math.ceil(count / DEFAULT_SKILL_BATCH_SIZE) > 1
    assert llm.skills_calls == len(batches)
    assert all(0 < len(b) <= DEFAULT_SKILL_BATCH_SIZE for b in batches)
    assert max(len(b) for b in batches) <= MAX_SKILL_BATCH_SIZE
    flat = [i for b in batches for i in b]
    assert sorted(flat) == sorted(p.job_id for p in postings) and len(flat) == len(set(flat))  # each exactly once
    # results merged across batches, over the whole unique set
    assert analysis.demand.postings_analysed == count
    assert analysis.top_skills[0].postings_count == count and analysis.top_skills[0].share_of_postings == 1.0
    assert len(state["posting_skills"]) == count
    assert (analysis.skill_extraction.batches_total, analysis.skill_extraction.batches_failed) == (len(batches), 0)
    assert analysis.skill_extraction.postings_covered == count


def test_the_hard_ceiling_of_200_per_batch_is_exact():
    postings = make_postings(201)
    llm = llm_with({}, default=("SQL",))
    analyse(postings, llm, batch_size=MAX_SKILL_BATCH_SIZE)
    assert [len(b) for b in prompt_ids(llm)] == [200, 1]  # no batch above 200


@pytest.mark.parametrize("size", [0, -1, 201, 1000])
def test_a_batch_size_outside_1_to_200_is_refused(size):
    with pytest.raises(ValueError, match="between 1 and 200"):
        make_analyze_node(FakeLLM(), batch_size=size)


def test_postings_in_different_batches_merge_into_one_count_with_all_the_evidence():
    postings = make_postings(7)
    by_id = {"p0000": ["Rust"], "p0003": ["Rust", "SQL"], "p0006": ["Rust"], "p0001": ["SQL"]}  # spread over 3 batches
    llm = llm_with(by_id, default=())
    analysis, _ = analyse(postings, llm, batch_size=3)
    assert prompt_ids(llm) == [["p0000", "p0001", "p0002"], ["p0003", "p0004", "p0005"], ["p0006"]]
    rust, sql = analysis.top_skills
    assert (rust.skill, rust.postings_count, rust.evidence_posting_ids) == ("Rust", 3, ["p0000", "p0003", "p0006"])
    assert (sql.skill, sql.postings_count, sql.evidence_posting_ids) == ("SQL", 2, ["p0001", "p0003"])
    assert rust.share_of_postings == pytest.approx(3 / 7)


def test_spelling_variants_in_different_batches_still_merge():
    postings = make_postings(4)
    llm = FakeLLM(skills=[skill_batch(p0000=["Postgres"], p0001=["PostgreSQL"]), skill_batch(p0002=["postgres"], p0003=["POSTGRESQL"])])
    analysis, _ = analyse(postings, llm, batch_size=2)
    assert [(s.skill, s.postings_count) for s in analysis.top_skills] == [("PostgreSQL", 4)]


def test_the_skills_prompt_carries_only_what_extraction_needs():
    long_description = "word " * 1000
    p = posting("p1", employer="SecretCorp", description=long_description, salary_min=70000, salary_currency="GBP", salary_period="year")
    llm = llm_with()
    analyse([p], llm)
    sent = postings_from_messages(llm.calls[SkillExtraction][0])
    assert set(sent[0]) == {"id", "title", "description"}  # no employer, URL or salary
    assert len(sent[0]["description"]) == MAX_DESCRIPTION_CHARS
    system = llm.calls[SkillExtraction][0][0].content
    assert "Only list a skill the title or description actually states" in system and "Use only the ids you were given" in system


def test_split_batches_helper():
    assert split_batches(list(range(5)), 2) == [[0, 1], [2, 3], [4]]
    assert split_batches([], 3) == [] and split_batches([1], 5) == [[1]]


# ==================================================================== batch failures


def failing_batch(message="model unavailable"):
    def fail(messages):
        raise RuntimeError(message)

    return fail


def test_one_failed_batch_does_not_lose_the_successful_ones():
    postings = make_postings(90)  # 3 batches of 30
    llm = FakeLLM(skills=[skills_for({}, ["SQL"]), failing_batch(), skills_for({}, ["SQL"])])
    analysis, state = analyse(postings, llm)

    stats = analysis.skill_extraction
    assert (stats.batches_total, stats.batches_failed, stats.postings_covered) == (3, 1, 60)
    sql = analysis.top_skills[0]
    assert sql.postings_count == 60 and sql.share_of_postings == pytest.approx(60 / 90)  # denominator stays 90
    assert set(sql.evidence_posting_ids).isdisjoint({p.job_id for p in postings[30:60]})  # the failed batch's postings
    assert set(state["posting_skills"]) == {p.job_id for p in postings[:30] + postings[60:]}
    assert analysis.demand.postings_analysed == 90  # demand figures do not depend on skills
    [note] = [lim for lim in state["limitations"] if lim.startswith("Skill extraction failed")]
    assert "1 of 3 batch(es)" in note and "batch 2 of 3 (30 postings): RuntimeError: model unavailable" in note
    assert "confidence in skill findings is lowered" in note and "60 of 90 postings covered" in note


def test_every_batch_failing_still_produces_a_complete_analysis():
    llm = FakeLLM(skills=[failing_batch("down")], repeat_last=True)
    analysis, state = analyse(make_postings(70), llm)
    assert analysis.top_skills == [] and state["posting_skills"] == {}
    assert (analysis.skill_extraction.batches_failed, analysis.skill_extraction.postings_covered) == (3, 0)
    assert analysis.demand.postings_analysed == 70 and len(analysis.top_employers) > 0
    assert any("3 of 3 batch(es)" in lim for lim in state["limitations"])


def test_a_malformed_model_answer_fails_only_its_batch():
    llm = FakeLLM(skills=[{"not": "a SkillExtraction"}, skills_for({}, ["SQL"])])
    analysis, state = analyse(make_postings(40), llm, batch_size=20)
    assert (analysis.skill_extraction.batches_failed, analysis.skill_extraction.postings_covered) == (1, 20)
    assert any("TypeError" in lim and "expected SkillExtraction" in lim for lim in state["limitations"])


def test_credentials_in_a_model_error_never_reach_the_limitations():
    llm = FakeLLM(skills=[failing_batch(f"401 for https://x.example/?app_id=abc&app_key={API_KEY}")])
    _, state = analyse(make_postings(3), llm)
    assert API_KEY not in json.dumps(state["limitations"]) and "app_key=***" in json.dumps(state["limitations"])


def test_a_posting_the_model_left_out_has_no_skills_and_is_reported():
    llm = FakeLLM(skills=[skill_batch(p0000=["SQL"], p0001=["SQL"])])  # p0002 missing from the answer
    analysis, state = analyse(make_postings(3), llm)
    assert analysis.skill_extraction.postings_covered == 2
    assert analysis.top_skills[0].share_of_postings == pytest.approx(2 / 3)
    assert any("1 posting(s) in successful batches were left out" in lim for lim in state["limitations"])


# ================================================================ notes and plumbing


def test_the_snippet_limitation_is_always_recorded_when_postings_exist():
    assert SNIPPET_LIMITATION in analyse(make_postings(2))[1]["limitations"]
    assert SNIPPET_LIMITATION not in analyse([])[1]["limitations"]


def test_notes_already_in_state_are_not_repeated():
    first = analyse(make_postings(3))[1]["limitations"]
    node = make_analyze_node(llm_with(), clock=lambda: FIXED_NOW)
    again = node(search_state(postings=make_postings(3), limitations=list(first)))
    assert SNIPPET_LIMITATION not in again.get("limitations", [])


def test_the_node_returns_a_partial_update_of_known_keys():
    node = make_analyze_node(llm_with(), clock=lambda: FIXED_NOW)
    assert set(node(search_state(postings=make_postings(2)))) <= {"market_analysis", "posting_skills", "limitations"}


def test_skill_extraction_uses_the_json_schema_method():
    llm = FakeLLM()
    make_analyze_node(llm)
    assert llm.structured_kwargs[SkillExtraction] == {"method": "json_schema"}


def test_default_batch_size_is_well_under_the_ceiling():
    assert DEFAULT_SKILL_BATCH_SIZE < MAX_SKILL_BATCH_SIZE == 200
