"""analyze node: demand, compensation and skills for the fetched postings.

Python computes every number. Claude is used for exactly one thing: reading postings and listing
the skills they name, in bounded batches. Frequencies, percentages and evidence lists are then
computed here from those lists, never by the model.

  Demand         unique relevant postings, dated postings, recency, employers (all counted once)
  Compensation   salary figures are withheld by decision (Adzuna does not document currency or
                 period), so the statistics are unavailable and nothing is estimated
  Skills         extracted per posting id, merged across batches, each skill once per posting,
                 percentages over ALL unique relevant postings
"""

import statistics
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Any, TypeVar

from pydantic import BaseModel, Field

from talent_scout.clients.adzuna import redact
from talent_scout.evidence import employer_groups, ranked
from talent_scout.llm import StructuredOutputLLM, structured_output
from talent_scout.nodes.fetch_jobs import posting_keys
from talent_scout.nodes.intake import new_items
from talent_scout.prompts import skills_messages
from talent_scout.schemas import (
    CompensationStats,
    DemandVolume,
    EmployerDemand,
    JobPosting,
    MarketAnalysis,
    RecencyBucket,
    SkillExtractionStats,
    SkillFrequency,
)
from talent_scout.skills import display_name, unique_skills
from talent_scout.state import ScoutState

DEFAULT_SKILL_BATCH_SIZE = 30  # small on purpose: keeps each prompt and answer well inside the limits
MAX_SKILL_BATCH_SIZE = 200  # the assessment's hard ceiling per batch
TOP_SKILLS = 15
TOP_EMPLOYERS = 10

# (inclusive upper bound in days, label). The last band has no upper bound.
RECENCY_BANDS: tuple[tuple[int | None, str], ...] = (
    (7, "0-7 days"),
    (30, "8-30 days"),
    (90, "31-90 days"),
    (None, "over 90 days"),
)

SALARY_UNAVAILABLE_REASON = (
    "Adzuna does not document the currency or payment period of its salary fields, so figures "
    "cannot be normalised or compared; none were used."
)
SNIPPET_LIMITATION = (
    "Skills are extracted from job titles and Adzuna's description snippets, not the full "
    "advertisements, so skill frequencies are likely understated."
)

T = TypeVar("T")


class PostingSkills(BaseModel):
    """The skills Claude found in one posting."""

    posting_id: str = Field(description="The posting's id, exactly as given.")
    skills: list[str] = Field(
        default_factory=list, description="Skills the posting names, each once, in standard spelling."
    )


class SkillExtraction(BaseModel):
    """What Claude returns for one batch (the structured-output schema)."""

    postings: list[PostingSkills] = Field(
        default_factory=list, description="One entry per posting in the batch."
    )


# ---------------------------------------------------------------------------- helpers


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def unique_postings(postings: Sequence[JobPosting]) -> tuple[list[JobPosting], int]:
    """Each posting once (by source id or canonical URL), and how many repeats were dropped."""
    seen: set[str] = set()
    unique: list[JobPosting] = []
    for posting in postings:
        keys = posting_keys(posting)
        if keys & seen:
            continue
        seen |= keys
        unique.append(posting)
    return unique, len(postings) - len(unique)


def split_batches(items: Sequence[T], size: int) -> list[list[T]]:
    """Consecutive batches of at most ``size`` items."""
    return [list(items[start : start + size]) for start in range(0, len(items), size)]


# ------------------------------------------------------------------ skill extraction


@dataclass
class SkillRun:
    """Everything skill extraction produced, before any statistics."""

    per_posting: dict[str, dict[str, str]] = field(default_factory=dict)  # id -> {skill key: spelling}
    spellings: dict[str, Counter[str]] = field(default_factory=dict)  # skill key -> spellings seen
    batches_total: int = 0
    failures: list[str] = field(default_factory=list)
    rejected_entries: int = 0  # entries naming a posting that was not in the batch
    omitted: int = 0  # postings in a successful batch that the answer left out

    @property
    def covered(self) -> int:
        return len(self.per_posting)


def extract_skills(extractor: Any, postings: Sequence[JobPosting], batch_size: int) -> SkillRun:
    """Run the model over bounded batches and merge the answers.

    * A batch that fails (API error, unparseable answer) is recorded and skipped; the other
      batches are kept.
    * An entry whose posting id is not in that batch's input is rejected.
    * A posting's skills are de-duplicated globally: a skill counts once per posting no matter how
      many times, spellings or batches it appeared in.
    """
    run = SkillRun()
    batches = split_batches(postings, batch_size)
    run.batches_total = len(batches)
    for number, batch in enumerate(batches, start=1):
        ids = {p.job_id for p in batch}
        try:
            result = extractor.invoke(skills_messages(batch))
            if not isinstance(result, SkillExtraction):
                raise TypeError(f"expected SkillExtraction, got {type(result).__name__}")
        except Exception as exc:  # noqa: BLE001 - one bad batch must not cost the others
            run.failures.append(
                f"batch {number} of {len(batches)} ({len(batch)} postings): "
                f"{type(exc).__name__}: {redact(str(exc))[:150]}"
            )
            continue

        answered: set[str] = set()
        for entry in result.postings:
            posting_id = entry.posting_id.strip()
            if posting_id not in ids:
                run.rejected_entries += 1
                continue
            answered.add(posting_id)
            known = run.per_posting.setdefault(posting_id, {})
            for key, spelling in unique_skills(entry.skills).items():
                if key not in known:  # once per posting, across batches too
                    known[key] = spelling
                    run.spellings.setdefault(key, Counter())[spelling] += 1
        run.omitted += len(ids - answered)
    return run


def skill_frequencies(run: SkillRun, analysed: int) -> list[SkillFrequency]:
    """Most requested skills. Python counts; the denominator is every unique relevant posting."""
    ids_by_skill: dict[str, list[str]] = {}
    for posting_id, skills in run.per_posting.items():
        for key in skills:
            ids_by_skill.setdefault(key, []).append(posting_id)
    rows = [
        (display_name(key, run.spellings[key]), sorted(ids)) for key, ids in ids_by_skill.items()
    ]
    rows.sort(key=lambda row: (-len(row[1]), row[0].casefold()))
    return [
        SkillFrequency(
            skill=name,
            postings_count=len(ids),
            share_of_postings=len(ids) / analysed,
            evidence_posting_ids=ids,
        )
        for name, ids in rows[:TOP_SKILLS]
    ]


def posting_skill_names(run: SkillRun) -> dict[str, list[str]]:
    """posting id -> display names of its skills (the record behind every skill count)."""
    return {
        posting_id: sorted(display_name(key, run.spellings[key]) for key in skills)
        for posting_id, skills in run.per_posting.items()
    }


# ---------------------------------------------------------------------- demand


def compute_demand(
    postings: Sequence[JobPosting],
    total_matching: int | None,
    as_of: date,
    distinct_employers: int,
    any_usable_salary: int,
) -> DemandVolume:
    dates = [p.posted_at.date() for p in postings if p.posted_at is not None]
    recency: list[RecencyBucket] = []
    if dates:
        counts = Counter()
        for posted in dates:
            age = max(0, (as_of - posted).days)
            label = next(name for limit, name in RECENCY_BANDS if limit is None or age <= limit)
            counts[label] += 1
        recency = [RecencyBucket(label=name, postings_count=counts[name]) for _, name in RECENCY_BANDS]
    return DemandVolume(
        total_matching_postings=total_matching,
        postings_analysed=len(postings),
        # Unknown, not zero, unless we really hold usable salary figures.
        postings_with_salary=any_usable_salary or None,
        postings_with_dates=len(dates),
        earliest_posted=min(dates) if dates else None,
        latest_posted=max(dates) if dates else None,
        recency_as_of=as_of if dates else None,
        recency=recency,
        distinct_employers=distinct_employers,
    )


# ---------------------------------------------------------------- compensation


def _usable_salary(posting: JobPosting) -> bool:
    return posting.has_salary and posting.salary_currency is not None and posting.salary_period is not None


def compute_compensation(
    postings: Sequence[JobPosting], withheld_raw: int | None
) -> tuple[CompensationStats, list[str]]:
    """Salary statistics, or an honest 'unavailable'.

    Salaries are withheld by default, so normally no posting is usable and the result is
    sample_size 0 with every figure None. Statistics are only computed from postings that carry
    BOTH a currency and a period (an explicit caller assumption), in one currency and period.
    No salary band is ever derived from them here.
    """
    usable = [p for p in postings if _usable_salary(p)]
    notes: list[str] = []
    if not usable:
        withheld = (
            f" {withheld_raw} returned result(s) carried salary figures that were withheld (counted per "
            "query, before de-duplication, so not a share of the analysed postings)."
            if withheld_raw
            else ""
        )
        notes.append(
            "Salary statistics are unavailable: Adzuna's documentation does not state the currency or "
            "payment period of its salary fields, which our normalisation needs, so no salary figures "
            f"were used.{withheld} Whether any figure is employer-stated or Adzuna-estimated cannot be "
            "established, so the share of employer-disclosed pay is unavailable."
        )
        return (
            CompensationStats(
                sample_size=0,
                source_figures_withheld=withheld_raw,
                disclosed_share=None,
                unavailable_reason=SALARY_UNAVAILABLE_REASON,
            ),
            notes,
        )

    groups: dict[tuple[str, str], list[JobPosting]] = {}
    for posting in usable:
        groups.setdefault((posting.salary_currency, posting.salary_period.value), []).append(posting)  # type: ignore[union-attr,arg-type]
    (currency, period), chosen = max(groups.items(), key=lambda item: len(item[1]))
    if len(groups) > 1:
        excluded = len(usable) - len(chosen)
        notes.append(
            f"Salaries came in {len(groups)} different currency/period combinations; statistics use the "
            f"largest ({currency} per {period}) and exclude {excluded} posting(s)."
        )
    values = [
        statistics.fmean(v for v in (p.salary_min, p.salary_max) if v is not None) for p in chosen
    ]
    quartiles = statistics.quantiles(values, n=4, method="inclusive") if len(values) > 1 else [values[0]] * 3
    return (
        CompensationStats(
            currency=currency,
            period=period,
            sample_size=len(chosen),
            predicted_count=sum(1 for p in chosen if p.salary_is_predicted),
            minimum=min(values),
            p25=quartiles[0],
            median=statistics.median(values),
            p75=quartiles[2],
            maximum=max(values),
            source_figures_withheld=withheld_raw,
            disclosed_share=None,  # the source cannot tell us reliably
        ),
        notes,
    )


# -------------------------------------------------------------------------- the node


def make_analyze_node(
    llm: StructuredOutputLLM,
    *,
    batch_size: int = DEFAULT_SKILL_BATCH_SIZE,
    clock: Callable[[], datetime] = _utc_now,
) -> Callable[[ScoutState], dict[str, Any]]:
    """Build the analysis node. ``batch_size`` may be anything from 1 to 200."""
    if not 1 <= batch_size <= MAX_SKILL_BATCH_SIZE:
        raise ValueError(f"batch_size must be between 1 and {MAX_SKILL_BATCH_SIZE}, got {batch_size}")
    extractor = structured_output(llm, SkillExtraction)

    def analyze(state: ScoutState) -> dict[str, Any]:
        postings, repeats = unique_postings(state.get("postings", []))
        analysed = len(postings)
        limitations: list[str] = []
        if repeats:
            limitations.append(f"{repeats} repeated posting(s) were removed again during analysis.")

        if analysed == 0:
            limitations.append(
                "No relevant postings were found, so there was nothing to analyse; no demand, skill or "
                "salary figures are available."
            )
            demand = compute_demand([], state.get("total_matching_postings"), clock().date(), 0, 0)
            stats, notes = compute_compensation([], _withheld_total(state))
            analysis = MarketAnalysis(demand=demand, compensation=stats)
            return {
                "market_analysis": analysis,
                "posting_skills": {},
                "limitations": new_items(state.get("limitations", []), limitations + notes),
            }

        employers = employer_groups(postings)
        top_employers = [
            EmployerDemand(employer=name, postings_count=len(ids)) for name, ids in ranked(employers)[:TOP_EMPLOYERS]
        ]
        unnamed = analysed - sum(len(ids) for _, ids in employers.values())
        if unnamed:
            limitations.append(f"{unnamed} of {analysed} analysed postings had no employer name.")

        stats, notes = compute_compensation(postings, _withheld_total(state))
        limitations += notes
        demand = compute_demand(
            postings,
            state.get("total_matching_postings"),
            clock().date(),
            len(employers),
            stats.sample_size,
        )

        run = extract_skills(extractor, postings, batch_size)
        failed = len(run.failures)
        if failed:
            lost = analysed - run.covered
            limitations.append(
                f"Skill extraction failed for {failed} of {run.batches_total} batch(es) "
                f"({'; '.join(run.failures)}). Skills are missing for postings in those batches, so skill "
                f"counts are understated and confidence in skill findings is lowered "
                f"({run.covered} of {analysed} postings covered)."
                if lost
                else f"Skill extraction failed for {failed} batch(es): {'; '.join(run.failures)}."
            )
        if run.omitted:
            limitations.append(
                f"{run.omitted} posting(s) in successful batches were left out of the model's answer and "
                "have no extracted skills."
            )
        if run.rejected_entries:
            limitations.append(
                f"{run.rejected_entries} skill entr(y/ies) named a posting id that was not in the batch and "
                "were rejected."
            )
        limitations.append(SNIPPET_LIMITATION)

        analysis = MarketAnalysis(
            demand=demand,
            compensation=stats,
            top_skills=skill_frequencies(run, analysed),
            top_employers=top_employers,
            skill_extraction=SkillExtractionStats(
                batches_total=run.batches_total, batches_failed=failed, postings_covered=run.covered
            ),
        )
        return {
            "market_analysis": analysis,
            "posting_skills": posting_skill_names(run),
            "limitations": new_items(state.get("limitations", []), limitations),
        }

    return analyze


def _withheld_total(state: ScoutState) -> int | None:
    """Raw results that carried salary figures we withheld, summed over successful searches.

    None when there is no search log at all (the count is then genuinely unknown).
    """
    log = [entry for entry in state.get("search_log", []) if entry.get("ok")]
    if not log:
        return None
    return sum(int(entry.get("salaries_withheld", 0) or 0) for entry in log)
