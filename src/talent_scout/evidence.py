"""Evidence: the computed facts a brief may cite, the confidence rules, and the figure check.

The brief is written by Claude but its numbers never are. The flow is:

  1. ``build_facts`` turns the computed MarketAnalysis into short statements ("SQL is requested in
     62 of 100 postings (62%)"), each carrying the ids of the postings behind it.
  2. Claude chooses which facts to talk about and words the findings.
  3. Python takes the support counts, evidence ids and confidence from the facts and the rules
     below, and uses ``untraceable_numbers`` to reject any prose figure that is not in the data.

Confidence rules (explicit on purpose, so thin evidence can never be High):

  High    at least 20 supporting postings AND at least 30 analysed
  Medium  at least  5 supporting postings AND at least 10 analysed
  Low     anything less

A finding that rests on extracted skills drops one level if the skill extraction was incomplete.
"""

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from talent_scout.schemas import Confidence, JobPosting, MarketAnalysis

HIGH_MIN_SUPPORT = 20
HIGH_MIN_ANALYSED = 30
MEDIUM_MIN_SUPPORT = 5
MEDIUM_MIN_ANALYSED = 10
OUTLOOK_MIN_POSTINGS = MEDIUM_MIN_ANALYSED  # below this the hiring outlook is not judged
MAX_EVIDENCE_IDS = 10  # sample size per insight; the full lists live in the analysis

SKILL_FACTS = 8
EMPLOYER_FACTS = 5
TITLE_FACTS = 3


@dataclass(frozen=True)
class Fact:
    """One computed statement and the postings that back it."""

    id: str
    statement: str
    evidence_ids: tuple[str, ...]
    uses_skills: bool = False  # True if it depends on the (possibly incomplete) skill extraction


def pct(count: int, total: int) -> int:
    """Whole-number percentage. The one place percentages are rounded, so text always agrees."""
    return round(100 * count / total) if total else 0


# ------------------------------------------------------------------- grouping helpers


def _key(text: str) -> str:
    return " ".join(text.casefold().split())


def _group(postings: Iterable[JobPosting], value) -> dict[str, tuple[str, list[str]]]:
    """Group posting ids by a case- and spacing-insensitive key. The commonest spelling is shown."""
    spellings: dict[str, Counter[str]] = {}
    ids: dict[str, list[str]] = {}
    for posting in postings:
        raw = value(posting)
        if not raw or not raw.strip():
            continue
        spelling = " ".join(raw.split())
        spellings.setdefault(_key(spelling), Counter())[spelling] += 1
        ids.setdefault(_key(spelling), []).append(posting.job_id)
    return {k: (spellings[k].most_common(1)[0][0], ids[k]) for k in ids}


def employer_groups(postings: Iterable[JobPosting]) -> dict[str, tuple[str, list[str]]]:
    """Employer key -> (name to show, posting ids). Only case and spacing are merged: 'Acme Ltd'
    and 'Acme Limited' stay separate rather than risk merging different companies."""
    return _group(postings, lambda p: p.employer or "")


def title_groups(postings: Iterable[JobPosting]) -> dict[str, tuple[str, list[str]]]:
    return _group(postings, lambda p: p.title)


def ranked(groups: dict[str, tuple[str, list[str]]]) -> list[tuple[str, list[str]]]:
    """Groups as (name, ids), biggest first; ties break alphabetically so output is stable."""
    return sorted(groups.values(), key=lambda g: (-len(g[1]), g[0].casefold()))


# ------------------------------------------------------------------------------- facts


def build_facts(analysis: MarketAnalysis, postings: Sequence[JobPosting]) -> list[Fact]:
    """Every statement a brief may cite, all computed from the analysis and the postings."""
    demand = analysis.demand
    total = demand.postings_analysed
    all_ids = tuple(p.job_id for p in postings)
    facts: list[Fact] = []
    if total == 0:
        return facts

    lower_bound = (
        f"; Adzuna reported at least {demand.total_matching_postings} matching postings across the "
        "queries run, a lower bound that is not part of the analysed count"
        if demand.total_matching_postings is not None
        else ""
    )
    facts.append(Fact("D1", f"{total} unique relevant postings were analysed{lower_bound}.", all_ids))

    dated = tuple(p.job_id for p in postings if p.posted_at is not None)
    if demand.recency and dated:
        bands = ", ".join(f"{b.postings_count} are {b.label} old" for b in demand.recency if b.postings_count)
        facts.append(Fact("R1", f"Of {len(dated)} postings with a date, {bands}.", dated))

    for rank, skill in enumerate(analysis.top_skills[:SKILL_FACTS], start=1):
        facts.append(
            Fact(
                f"S{rank}",
                f"{skill.skill} is requested in {skill.postings_count} of {total} postings "
                f"({pct(skill.postings_count, total)}%).",
                tuple(skill.evidence_posting_ids),
                uses_skills=True,
            )
        )

    employers = ranked(employer_groups(postings))
    for rank, (name, ids) in enumerate(employers[:EMPLOYER_FACTS], start=1):
        facts.append(Fact(f"E{rank}", f"{name} has {len(ids)} of {total} postings ({pct(len(ids), total)}%).", tuple(ids)))
    if employers:
        top = employers[:3]
        top_ids = tuple(dict.fromkeys(i for _, ids in top for i in ids))
        facts.append(
            Fact(
                "E0",
                f"The top {len(top)} employers account for {len(top_ids)} of {total} postings "
                f"({pct(len(top_ids), total)}%), across {demand.distinct_employers} distinct employers.",
                top_ids,
            )
        )

    repeated = [(name, ids) for name, ids in ranked(title_groups(postings)) if len(ids) >= 2]
    for rank, (title, ids) in enumerate(repeated[:TITLE_FACTS], start=1):
        facts.append(Fact(f"T{rank}", f"The title '{title}' appears in {len(ids)} of {total} postings.", tuple(ids)))

    stats = analysis.skill_extraction
    if stats is not None and stats.batches_failed:
        facts.append(
            Fact("X1", f"Skill extraction covered {stats.postings_covered} of {total} postings.", (), uses_skills=True)
        )
    return facts


def skill_coverage(analysis: MarketAnalysis) -> float | None:
    """Fraction of analysed postings whose skills were extracted (None if skills were not run)."""
    stats = analysis.skill_extraction
    total = analysis.demand.postings_analysed
    if stats is None or total == 0:
        return None
    return stats.postings_covered / total


# --------------------------------------------------------------------------- confidence


def assign_confidence(
    supporting: int, analysed: int, *, skill_coverage: float | None = None
) -> tuple[Confidence, str]:
    """The confidence level for a finding and a plain-English reason, from the rules above.

    ``skill_coverage`` is given only for findings that rest on extracted skills.
    """
    if supporting >= HIGH_MIN_SUPPORT and analysed >= HIGH_MIN_ANALYSED:
        level = Confidence.HIGH
    elif supporting >= MEDIUM_MIN_SUPPORT and analysed >= MEDIUM_MIN_ANALYSED:
        level = Confidence.MEDIUM
    else:
        level = Confidence.LOW
    reason = (
        f"{supporting} supporting of {analysed} analysed postings "
        f"(High needs at least {HIGH_MIN_SUPPORT} supporting and {HIGH_MIN_ANALYSED} analysed; "
        f"Medium at least {MEDIUM_MIN_SUPPORT} and {MEDIUM_MIN_ANALYSED})"
    )
    if skill_coverage is not None and skill_coverage < 1.0 and level is not Confidence.LOW:
        level = Confidence.MEDIUM if level is Confidence.HIGH else Confidence.LOW
        reason += f"; lowered one level because skill extraction covered only {round(100 * skill_coverage)}% of postings"
    return level, reason


# --------------------------------------------------------------------------- figure check

_NUMBER = re.compile(r"(\d+(?:[.,]\d+)*)(\s*(?:%|percent\b|per\s?cent\b))?", re.IGNORECASE)


def numbers_in(text: str) -> set[str]:
    """Every figure in a text, normalised ('1,200' -> '1200', '62.0' -> '62').

    A percentage keeps its '%' ('62%', also written '62 percent'), so a claim of "40%" cannot be
    excused by an unrelated count of 40 elsewhere in the data.
    """
    found = set()
    for number, percent in _NUMBER.findall(text):
        token = number.replace(",", "")
        if "." in token:
            token = token.rstrip("0").rstrip(".")
        found.add(token + ("%" if percent else ""))
    return found


def untraceable_numbers(text: str, *sources: str) -> set[str]:
    """Figures in ``text`` that appear in none of the ``sources``: they cannot be traced to data."""
    allowed: set[str] = set()
    for source in sources:
        allowed |= numbers_in(source)
    return numbers_in(text) - allowed
