"""brief node: the evidence-backed MarketBrief.

Claude does the writing; Python does everything a reader might audit.

  Claude supplies   which computed facts to discuss (by id), the wording of findings and summary,
                    a title and skills chosen from closed lists, and an outlook rating with a reason
  Python supplies   supporting-posting counts and evidence ids (from the facts), confidence (from
                    explicit rules), the check that every figure in Claude's prose exists in the
                    data, the run notes, and the fallbacks when Claude's text is unusable

If Claude's prose contains a figure that is not in the computed facts, that text is replaced by the
computed statement and a limitation says so. If the model call fails entirely, a brief is still
produced from the computed statements alone. Salary is never stated: the band stays None.
"""

import re
from collections.abc import Iterable
from typing import Any

from pydantic import BaseModel, Field

from talent_scout.activity import build_search_activity, unreconciled_searches
from talent_scout.evidence import (
    HIGH_MIN_ANALYSED,
    MAX_EVIDENCE_IDS,
    OUTLOOK_MIN_POSTINGS,
    Fact,
    assign_confidence,
    build_facts,
    pct,
    ranked,
    skill_coverage,
    title_groups,
    untraceable_numbers,
)
from talent_scout.llm import StructuredOutputLLM, structured_output
from talent_scout.nodes.analyze import unique_postings
from talent_scout.nodes.fetch_jobs import matches_a_variant
from talent_scout.nodes.intake import new_items
from talent_scout.prompts import brief_messages
from talent_scout.schemas import (
    HiringOutlook,
    HiringRequest,
    Insight,
    JobPosting,
    MarketAnalysis,
    MarketBrief,
    OutlookRating,
    Recommendations,
    RunNotes,
)
from talent_scout.skills import clean_skill, skill_key
from talent_scout.state import ScoutState

MAX_INSIGHTS = 6
MAX_FACTS_PER_INSIGHT = 3
MAX_RECOMMENDED_SKILLS = 8
MAX_TITLE_CANDIDATES = 8
FALLBACK_INSIGHTS = 4
REASON_LIMIT = 200

PROXY_LIMITATION = (
    "Job postings measure employers' hiring demand, not how many candidates are available, so the "
    "hiring outlook is a directional proxy only."
)
PROXY_SUFFIX = " (directional proxy of demand, not candidate supply)"
COMPUTED_JUSTIFICATION = "Computed directly from the analysed postings."


class InsightDraft(BaseModel):
    """One finding as Claude proposes it. Counts and confidence are deliberately absent."""

    fact_ids: list[str] = Field(
        default_factory=list, description="1-3 ids of the computed facts this finding rests on."
    )
    finding: str = Field(default="", description="One sentence. Use only figures from the cited facts.")
    justification: str = Field(default="", description="Why the facts support the finding.")


class BriefDraft(BaseModel):
    """What Claude returns for the brief (the structured-output schema)."""

    summary: str = Field(default="", description="2-3 sentences. Use only figures from the facts.")
    insights: list[InsightDraft] = Field(default_factory=list, description="3-5 findings.")
    suggested_job_title: str = Field(default="", description="One of the observed titles listed.")
    recommended_skills: list[str] = Field(
        default_factory=list, description="Skills from the listed ones, most requested first."
    )
    outlook_rating: OutlookRating = Field(
        default=OutlookRating.COMPETITIVE, description="Favourable, Competitive or Hard to fill."
    )
    outlook_reason: str = Field(
        default="", description="One line saying this is a directional proxy of demand, not supply."
    )


# ---------------------------------------------------------------------------- helpers


def one_line(text: str, limit: int = REASON_LIMIT) -> str:
    """Collapse to a single line of at most ``limit`` characters (cut at a word boundary)."""
    line = " ".join(text.split())
    if len(line) <= limit:
        return line
    cut = line[: limit - 3].rsplit(" ", 1)[0] or line[: limit - 3]
    return cut.rstrip(" ,;:") + "..."


def sentence_count(text: str) -> int:
    return len([s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s])


def _merge(existing: Iterable[str], extra: Iterable[str]) -> list[str]:
    merged = list(existing)
    seen = set(merged)
    for item in extra:
        if item and item not in seen:
            seen.add(item)
            merged.append(item)
    return merged


def _context(request: HiringRequest) -> list[str]:
    """The requester's own words: figures in them (for example 'Level 2') are not invented."""
    return [request.role, request.location or ""]


# ----------------------------------------------------------------------- insights


def build_insights(
    draft: BriefDraft | None,
    facts: list[Fact],
    analysed: int,
    coverage: float | None,
    request: HiringRequest,
) -> tuple[list[Insight], list[str]]:
    """Turn Claude's proposed findings into Insights whose numbers and confidence come from data."""
    by_id = {fact.id: fact for fact in facts}
    notes: list[str] = []
    insights: list[Insight] = []
    dropped = replaced = 0
    seen_sets: set[frozenset[str]] = set()

    for item in (draft.insights if draft else [])[:MAX_INSIGHTS]:
        wanted = dict.fromkeys(f.strip().upper() for f in item.fact_ids)
        chosen = [by_id[f] for f in wanted if f in by_id][:MAX_FACTS_PER_INSIGHT]
        evidence = list(dict.fromkeys(i for fact in chosen for i in fact.evidence_ids))
        key = frozenset(f.id for f in chosen)
        if not evidence or key in seen_sets:
            dropped += 1
            continue
        seen_sets.add(key)

        finding = " ".join(item.finding.split())
        justification = " ".join(item.justification.split())
        sources = [fact.statement for fact in chosen] + _context(request)
        if not finding or untraceable_numbers(f"{finding} {justification}", *sources):
            replaced += 1  # prose with a figure we cannot trace: use the computed statement instead
            finding = " ".join(fact.statement for fact in chosen)
            justification = COMPUTED_JUSTIFICATION
        insights.append(_make_insight(finding, justification, evidence, chosen, analysed, coverage))

    if dropped:
        notes.append(f"{dropped} proposed finding(s) were dropped: they cited no usable computed fact or repeated another finding.")
    if replaced:
        notes.append(
            f"{replaced} finding(s) used wording with a figure that is not in the computed data; the "
            "computed statement was used instead."
        )
    if not insights:
        insights = fallback_insights(facts, analysed, coverage)
        if insights and draft is not None:
            notes.append("No proposed finding was usable, so findings are the computed statements themselves.")
    return insights, notes


def _make_insight(
    finding: str,
    justification: str,
    evidence: list[str],
    chosen: list[Fact],
    analysed: int,
    coverage: float | None,
) -> Insight:
    uses_skills = any(fact.uses_skills for fact in chosen)
    level, rule = assign_confidence(len(evidence), analysed, skill_coverage=coverage if uses_skills else None)
    return Insight(
        finding=finding,
        confidence=level,
        supporting_postings=len(evidence),
        justification=f"{justification} Confidence {level.value}: {rule}.",
        evidence_posting_ids=evidence[:MAX_EVIDENCE_IDS],
    )


def fallback_insights(facts: list[Fact], analysed: int, coverage: float | None) -> list[Insight]:
    """The first few computed statements, used as findings when no usable prose exists."""
    usable = [fact for fact in facts if fact.evidence_ids][:FALLBACK_INSIGHTS]
    return [
        _make_insight(fact.statement, COMPUTED_JUSTIFICATION, list(dict.fromkeys(fact.evidence_ids)), [fact], analysed, coverage)
        for fact in usable
    ]


# ------------------------------------------------------------- summary and choices


def deterministic_summary(request: HiringRequest, analysis: MarketAnalysis) -> str:
    total = analysis.demand.postings_analysed
    place = f" in {request.location}" if request.location else ""
    if analysis.top_skills:
        top = analysis.top_skills[0]
        skills = f"The most requested skill was {top.skill}, in {pct(top.postings_count, total)}% of postings."
    else:
        skills = "No skill data was available."
    return (
        f"{total} unique relevant postings were analysed for {request.role}{place}. {skills} "
        "These figures describe employer hiring demand, not candidate supply."
    )


def empty_summary(request: HiringRequest, attempts: int) -> str:
    place = f" in {request.location}" if request.location else ""
    return (
        f"No relevant postings were found for {request.role}{place} after {attempts} fetch attempt(s). "
        "No demand, skill or salary findings can be made. Try a broader title or location."
    )


def choose_summary(draft: BriefDraft | None, facts: list[Fact], request: HiringRequest, analysis: MarketAnalysis) -> tuple[str, list[str]]:
    text = " ".join(draft.summary.split()) if draft else ""
    if text and 2 <= sentence_count(text) <= 3:
        if not untraceable_numbers(text, *(f.statement for f in facts), *_context(request)):
            return text, []
        return deterministic_summary(request, analysis), [
            "The proposed summary contained a figure that is not in the computed data; a computed summary was used."
        ]
    if draft is not None:
        return deterministic_summary(request, analysis), [
            "The proposed summary was empty or not 2-3 sentences; a computed summary was used."
        ]
    return deterministic_summary(request, analysis), []


def choose_title(draft: BriefDraft | None, request: HiringRequest, postings: list[JobPosting]) -> tuple[str, str]:
    """A suggested title that is rooted in the observed postings, plus a note saying how."""
    analysed = len(postings)
    candidate = " ".join(draft.suggested_job_title.split()) if draft else ""
    if candidate:
        matching = sum(1 for p in postings if matches_a_variant(p.title, [candidate]))
        if matching:
            return candidate, f"Suggested job title '{candidate}' is contained in {matching} of {analysed} analysed posting titles."
    repeated = [(name, ids) for name, ids in ranked(title_groups(postings)) if len(ids) >= 2]
    if repeated:
        name, ids = repeated[0]
        return name, f"Suggested job title '{name}' is the most common observed title ({len(ids)} of {analysed} postings)."
    return request.role, (
        f"No job title was shared by two or more postings, so the requested role '{request.role}' is suggested."
    )


def choose_skills(draft: BriefDraft | None, analysis: MarketAnalysis) -> tuple[list[str], list[str]]:
    """Recommended skills, restricted to skills that were actually counted."""
    available = {skill_key(s.skill): s.skill for s in analysis.top_skills}
    chosen: list[str] = []
    unknown = 0
    for raw in draft.recommended_skills if draft else []:
        cleaned = clean_skill(raw)
        name = available.get(skill_key(cleaned)) if cleaned else None
        if name is None:
            unknown += 1
        elif name not in chosen:
            chosen.append(name)
    notes = [f"{unknown} recommended skill(s) were not among the counted skills and were dropped."] if unknown else []
    if not chosen:
        chosen = [s.skill for s in analysis.top_skills[:5]]
    return chosen[:MAX_RECOMMENDED_SKILLS], notes


def build_outlook(
    draft: BriefDraft | None, analysed: int, distinct_employers: int, facts: list[Fact], request: HiringRequest
) -> tuple[HiringOutlook | None, list[str]]:
    """The hiring outlook, always framed as a directional proxy."""
    if analysed == 0:
        return None, []
    if analysed < OUTLOOK_MIN_POSTINGS:
        return (
            HiringOutlook(
                rating=OutlookRating.COMPETITIVE,
                reason=one_line(f"Only {analysed} postings: too few to judge, so this neutral rating is a placeholder, not a finding{PROXY_SUFFIX}."),
            ),
            [f"Only {analysed} posting(s) were analysed, fewer than the {OUTLOOK_MIN_POSTINGS} needed to judge the outlook; the rating is a neutral placeholder."],
        )
    if draft is None:
        return None, ["No hiring outlook was produced because the narrative could not be generated."]

    notes: list[str] = []
    reason = one_line(draft.outlook_reason)
    if not reason or untraceable_numbers(reason, *(f.statement for f in facts), *_context(request)):
        if reason:
            notes.append("The proposed outlook reason contained a figure that is not in the computed data; a computed reason was used.")
        reason = f"Based on {analysed} postings from {distinct_employers} employers."
    if analysed < HIGH_MIN_ANALYSED:
        reason = f"Limited data: {reason}"
    if "proxy" not in reason.lower():
        reason = one_line(reason, REASON_LIMIT - len(PROXY_SUFFIX)) + PROXY_SUFFIX
    return HiringOutlook(rating=draft.outlook_rating, reason=one_line(reason)), notes


# -------------------------------------------------------------------------- the node


def make_brief_node(llm: StructuredOutputLLM):
    """Build the brief node around an injected LLM."""
    drafter = structured_output(llm, BriefDraft)

    def brief(state: ScoutState) -> dict[str, Any]:
        request = state.get("hiring_request")
        analysis = state.get("market_analysis")
        if request is None or analysis is None:
            return {
                "errors": new_items(
                    state.get("errors", []), ["Cannot write the brief without a hiring request and an analysis."]
                )
            }

        postings, _ = unique_postings(state.get("postings", []))
        analysed = analysis.demand.postings_analysed
        coverage = skill_coverage(analysis)
        facts = build_facts(analysis, postings)
        assumptions: list[str] = []
        limitations: list[str] = []

        draft: BriefDraft | None = None
        if analysed > 0:
            titles = [name for name, _ in ranked(title_groups(postings))[:MAX_TITLE_CANDIDATES]]
            skills = [s.skill for s in analysis.top_skills]
            try:
                draft = drafter.invoke(brief_messages(request, analysed, facts, titles, skills))
                if not isinstance(draft, BriefDraft):
                    raise TypeError(f"expected BriefDraft, got {type(draft).__name__}")
            except Exception as exc:  # noqa: BLE001 - a brief is still produced from computed facts
                draft = None
                limitations.append(
                    f"The brief's narrative could not be generated ({type(exc).__name__}); findings are the "
                    "computed statements only and no hiring outlook was judged."
                )

        if analysed == 0:
            summary = empty_summary(request, state.get("fetch_attempts", 0))
            insights: list[Insight] = []
            title, skills_chosen = request.role, []
            assumptions.append(
                f"No postings were analysed, so the requested role '{request.role}' is shown as the suggested title."
            )
        else:
            summary, notes = choose_summary(draft, facts, request, analysis)
            limitations += notes
            insights, notes = build_insights(draft, facts, analysed, coverage, request)
            limitations += notes
            title, note = choose_title(draft, request, postings)
            assumptions.append(note)
            skills_chosen, notes = choose_skills(draft, analysis)
            limitations += notes

        outlook, notes = build_outlook(draft, analysed, analysis.demand.distinct_employers, facts, request)
        limitations += notes
        limitations.append(PROXY_LIMITATION)

        errors = state.get("errors", [])
        if errors:
            shown = "; ".join(errors[:3]) + (f"; and {len(errors) - 3} more" if len(errors) > 3 else "")
            limitations.append(f"{len(errors)} error(s) occurred during the run: {shown}")

        # The search trail comes straight from the run's search_log; nothing in it is estimated.
        activity = build_search_activity(
            state.get("search_log", []),
            requests_used=state.get("adzuna_requests_used"),
            budget_exhausted=bool(state.get("search_budget_exhausted")),
            searches_not_run_for_budget=int(state.get("searches_not_run_for_budget", 0)),
            unique_postings_analysed=analysed,
            api_total_matching_postings=analysis.demand.total_matching_postings,
            fetch_attempts=int(state.get("fetch_attempts", 0)),
        )
        if activity is not None and (bad := unreconciled_searches(activity)):
            limitations.append(
                "Search activity: the result counts of search(es) "
                f"{', '.join(map(str, bad))} did not add up to the number of results returned, so those rows should be treated with care."
            )

        run_notes = RunNotes(
            questions_asked=list(state.get("clarification_questions", [])),
            answers_received=list(state.get("clarification_answers", [])),
            postings_analysed=analysed,
            assumptions=_merge(state.get("assumptions", []), assumptions),
            limitations=_merge(state.get("limitations", []), limitations),
        )
        market_brief = MarketBrief(
            request=request,
            summary=summary,
            insights=insights,
            recommendations=Recommendations(
                suggested_job_title=title,
                suggested_salary_band=None,  # policy: no salary band without reliable salary data
                recommended_skills=skills_chosen,
            ),
            hiring_outlook=outlook,
            analysis=analysis,
            search_activity=activity,
            run_notes=run_notes,
        )
        updates: dict[str, Any] = {"market_brief": market_brief}
        if fresh := new_items(state.get("assumptions", []), assumptions):
            updates["assumptions"] = fresh
        if fresh := new_items(state.get("limitations", []), limitations):
            updates["limitations"] = fresh
        return updates

    return brief
