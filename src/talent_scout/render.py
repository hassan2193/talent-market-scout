"""Render a MarketBrief as JSON and Markdown, and save both safely.

Rules the output follows:
  * Unavailable data says "unavailable". A missing salary is never printed as 0, and a share that
    could not be established is never printed as 0%.
  * Every confidence label and supporting-posting count from the brief is kept.
  * Credentials cannot appear: both renderers scrub credential patterns from their output, as a
    last line of defence on top of the client never putting them in a message.
  * Saving uses a sanitised file name inside the chosen directory, never overwrites an existing
    report, and writes through a temporary file so a crash cannot leave a half-written report.
"""

import json
import os
import re
from pathlib import Path

from talent_scout.clients.adzuna import redact
from talent_scout.evidence import pct
from talent_scout.schemas import CompensationStats, MarketAnalysis, MarketBrief, SearchActivity

EVIDENCE_IDS_SHOWN = 5
_NOT_AVAILABLE = "–"  # a count that does not apply (failed search) or was not recorded; never shown as 0
_ANTHROPIC_KEY = re.compile(r"sk-ant-[A-Za-z0-9_\-]{10,}")
_UNAVAILABLE = "unavailable"


def scrub(text: str) -> str:
    """Mask anything that looks like an Adzuna or Anthropic credential."""
    return _ANTHROPIC_KEY.sub("***", redact(text))


# ----------------------------------------------------------------------------- JSON


def brief_to_json(brief: MarketBrief, *, indent: int = 2) -> str:
    """The brief as valid, pretty-printed JSON. Unavailable values are null, never 0."""
    text = scrub(brief.model_dump_json(indent=indent))
    json.loads(text)  # fail loudly here rather than write a broken file
    return text


# ------------------------------------------------------------------------- Markdown


def _cell(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _table(header: list[str], rows: list[list[object]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    lines += ["| " + " | ".join(_cell(c) for c in row) + " |" for row in rows]
    return lines


def _compensation_lines(comp: CompensationStats) -> list[str]:
    if comp.sample_size == 0:
        lines = [
            f"- Salary statistics: **{_UNAVAILABLE}** (sample size 0)",
            f"- Employer-disclosed pay share: **{_UNAVAILABLE}**",
        ]
        if comp.unavailable_reason:
            lines.append(f"- Why: {comp.unavailable_reason}")
        if comp.source_figures_withheld is not None:
            lines.append(
                f"- Results that carried salary figures we did not use: {comp.source_figures_withheld} "
                "(counted per query, before de-duplication; not a share of the analysed postings)"
            )
        return lines
    unit = f"{comp.currency} per {comp.period.value}"  # type: ignore[union-attr]
    figures = [("Minimum", comp.minimum), ("25th percentile", comp.p25), ("Median", comp.median),
               ("75th percentile", comp.p75), ("Maximum", comp.maximum)]  # fmt: skip
    lines = [f"- Sample: {comp.sample_size} postings with a usable salary ({unit}); {comp.predicted_count} estimated by the source"]
    lines += [f"- {name}: {value:,.0f} {unit}" for name, value in figures if value is not None]
    share = f"{round(comp.disclosed_share * 100)}%" if comp.disclosed_share is not None else _UNAVAILABLE
    return lines + [f"- Employer-disclosed pay share: **{share}**"]


def _market_data(analysis: MarketAnalysis) -> list[str]:
    demand, total = analysis.demand, analysis.demand.postings_analysed
    lines = ["## Market data", "", "### Demand and volume", ""]
    lines.append(f"- Unique relevant postings analysed: **{total}**")
    matching = (
        f"at least {demand.total_matching_postings} (a lower bound; kept separate from the analysed count)"
        if demand.total_matching_postings is not None
        else _UNAVAILABLE
    )
    lines.append(f"- Matching postings reported by Adzuna: {matching}")
    lines.append(f"- Postings with a valid posting date: {demand.postings_with_dates} of {total}")
    if demand.earliest_posted and demand.latest_posted:
        lines.append(f"- Posting dates range from {demand.earliest_posted} to {demand.latest_posted}")
    lines.append(f"- Distinct employers: {demand.distinct_employers}")
    if demand.recency:
        lines += ["", f"Recency (as of {demand.recency_as_of}):", ""]
        lines += _table(["Age", "Postings"], [[b.label, b.postings_count] for b in demand.recency])

    lines += ["", "### Top employers", ""]
    if analysis.top_employers:
        lines += _table(
            ["Employer", "Postings", "Share"],
            [[e.employer, e.postings_count, f"{pct(e.postings_count, total)}%"] for e in analysis.top_employers],
        )
    else:
        lines.append(f"_Employer names are {_UNAVAILABLE} for these postings._" if total else "_None._")

    lines += ["", "### Top skills", ""]
    if analysis.top_skills:
        lines += _table(
            ["Skill", "Postings", "Share of postings"],
            [[s.skill, s.postings_count, f"{pct(s.postings_count, total)}%"] for s in analysis.top_skills],
        )
        stats = analysis.skill_extraction
        if stats and stats.batches_failed:
            lines += ["", f"_Skills were extracted for {stats.postings_covered} of {total} postings; "
                          f"{stats.batches_failed} of {stats.batches_total} batch(es) failed._"]  # fmt: skip
    else:
        lines.append("_No skills were extracted._")

    lines += ["", "### Compensation", ""] + _compensation_lines(analysis.compensation)
    return lines


def _n(value: int | None) -> str:
    return _NOT_AVAILABLE if value is None else f"{value:,}"


def _yes_no(value: bool | None) -> str:
    return _NOT_AVAILABLE if value is None else ("Yes" if value else "No")


def _search_activity(activity: SearchActivity) -> list[str]:
    """The Search activity section: a summary, one row per executed search, and how to read it."""
    lines = ["## Search activity", ""]
    executed = len(activity.searches)
    if executed == 0 and not activity.searches_not_run_for_budget:
        return lines + ["_No Adzuna search was executed in this run._"]

    used = _n(activity.http_requests_used)
    budget = f" of {activity.http_request_budget}" if activity.http_request_budget is not None else ""
    lines += [
        "Every Adzuna search this run executed, as recorded. All counts are measured, none are estimated.",
        "",
        f"- Searches executed: **{executed}** ({activity.searches_succeeded} succeeded, {activity.searches_failed} failed)",
        f"- Adzuna HTTP requests used: **{used}**{budget} (retries and failed requests count)",
    ]
    if activity.budget_exhausted:
        skipped = activity.searches_not_run_for_budget
        more = f"; {skipped} further search(es) the model asked for were not run" if skipped else ""
        lines.append(f"- Request budget exhausted: **Yes**, searching stopped there{more}")
    else:
        lines.append("- Request budget exhausted: **No**")
    lines += [
        f"- Results returned by Adzuna: **{activity.raw_results_returned}**, of which "
        f"{activity.malformed_skipped} malformed (skipped), {activity.duplicates_removed} duplicate(s) removed, "
        f"{activity.irrelevant_removed} irrelevant removed, {activity.out_of_date_removed} out of date removed, "
        f"leaving **{activity.unique_relevant_retained}** unique relevant postings retained",
        f"- Unique relevant postings analysed: **{activity.unique_postings_analysed}**",
        "- Matching postings Adzuna reported: "
        + (
            f"at least **{activity.api_total_matching_postings:,}** (any date, queries overlap; "
            "a lower bound, not the number analysed)"
            if activity.api_total_matching_postings is not None
            else f"**{_UNAVAILABLE}**"
        ),
    ]
    if activity.unique_relevant_retained != activity.unique_postings_analysed:
        lines.append(
            f"- Note: {activity.unique_relevant_retained} postings were retained by the searches but "
            f"{activity.unique_postings_analysed} were analysed."
        )

    if activity.searches:
        header = [
            "#", "Attempt", "Keyword", "Location", "Country", "Page", "Requested", "API total", "Returned",
            "Malformed", "Duplicates", "Irrelevant", "Out of date", "Retained", "HTTP requests", "Budget used up",
        ]  # fmt: skip
        rows: list[list[object]] = [
            [
                r.number, r.attempt, r.keyword, r.location or _NOT_AVAILABLE, r.country.upper() or _NOT_AVAILABLE,
                r.page, _n(r.results_requested), _n(r.api_total_count), _n(r.raw_results_returned),
                _n(r.malformed_skipped), _n(r.duplicates_removed), _n(r.irrelevant_removed),
                _n(r.out_of_date_removed), _n(r.unique_relevant_retained), _n(r.http_requests),
                _yes_no(r.budget_exhausted_after),
            ]
            for r in activity.searches
        ]  # fmt: skip
        rows.append([
            "", "", "**Total (successful searches)**", "", "", "", "", "", activity.raw_results_returned,
            activity.malformed_skipped, activity.duplicates_removed, activity.irrelevant_removed,
            activity.out_of_date_removed, activity.unique_relevant_retained, _n(activity.http_requests_used), "",
        ])  # fmt: skip
        lines += ["", *_table(header, rows), ""]
        lines.append(
            f"{_NOT_AVAILABLE} means not available: the search failed, or the value was not recorded. "
            "\"API total\" counts matches of any date and overlaps between searches, so it is never added up. "
            "Each returned result is counted once: as malformed, a duplicate of a posting already kept, "
            "irrelevant (title matched no planned variant), out of date, or retained."
        )
        for r in activity.searches:
            if not r.succeeded:
                lines += ["", f"- Search {r.number} (\"{r.keyword}\") failed: {r.error or 'no detail recorded'}"]
    if not activity.all_searches_reconcile:
        lines += ["", "- Warning: for some searches the counts do not add up to the number of results returned."]
    return lines


def brief_to_markdown(brief: MarketBrief) -> str:
    """A readable report. Confidence labels, evidence counts and 'unavailable' markers are kept."""
    request = brief.request
    place = f" in {request.location}" if request and request.location else ""
    title = f"Market brief: {request.role}{place}" if request else "Market brief"
    lines = [
        f"# {title}",
        "",
        "> Job postings measure employers' hiring demand, not candidate supply. "
        "The hiring outlook is a directional proxy only.",
        "",
        "## Summary",
        "",
        brief.summary,
        "",
        "## Key insights",
        "",
    ]
    if brief.insights:
        for number, insight in enumerate(brief.insights, start=1):
            shown = insight.evidence_posting_ids[:EVIDENCE_IDS_SHOWN]
            more = insight.supporting_postings - len(shown)
            evidence = ", ".join(shown) + (f" (+{more} more)" if more > 0 and shown else "")
            lines.append(
                f"{number}. **{insight.finding}**  \n"
                f"   Confidence: **{insight.confidence.value}** · supporting postings: "
                f"{insight.supporting_postings}" + (f" · evidence: {evidence}" if evidence else "")
            )
            lines.append(f"   - {insight.justification}")
    else:
        lines.append("_No evidence-backed findings: there were no relevant postings to base them on._")

    rec = brief.recommendations
    band = (
        f"{rec.suggested_salary_band.minimum:,.0f}-{rec.suggested_salary_band.maximum:,.0f} "
        f"{rec.suggested_salary_band.currency} per {rec.suggested_salary_band.period.value}"
        if rec.suggested_salary_band
        else f"**{_UNAVAILABLE}** (no reliable salary data)"
    )
    lines += [
        "",
        "## Recommendations",
        "",
        f"- Suggested job title: **{rec.suggested_job_title}**",
        f"- Suggested salary band: {band}",
        f"- Skills to emphasise: {', '.join(rec.recommended_skills) if rec.recommended_skills else _UNAVAILABLE}",
        "",
        "## Hiring outlook",
        "",
    ]
    if brief.hiring_outlook:
        lines.append(f"**{brief.hiring_outlook.rating.value}**: {brief.hiring_outlook.reason}")
    else:
        lines.append(f"_Not judged: there was too little data ({_UNAVAILABLE})._")

    lines.append("")
    lines += _market_data(brief.analysis) if brief.analysis else ["## Market data", "", "_The computed analysis is not included._"]

    if brief.search_activity is not None:  # absent in reports written before this section existed
        lines += [""] + _search_activity(brief.search_activity)

    notes = brief.run_notes
    lines += ["", "## Run notes", "", f"- Postings analysed: {notes.postings_analysed}"]
    if notes.questions_asked:
        lines += ["", "Clarification questions and answers:", ""]
        for index, question in enumerate(notes.questions_asked):
            answer = notes.answers_received[index] if index < len(notes.answers_received) else ""
            lines.append(f"- Q: {question}")
            lines.append(f"  - A: {answer or '(skipped)'}")
    for heading, items in (("Assumptions", notes.assumptions), ("Limitations", notes.limitations)):
        lines += ["", f"{heading}:", ""]
        lines += [f"- {item}" for item in items] or ["- None recorded."]
    return scrub("\n".join(lines) + "\n")


# ----------------------------------------------------------------------------- saving


def slugify(text: str, *, max_length: int = 60) -> str:
    """Lower-case letters, digits and single hyphens only, so the result is always a safe file name."""
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:max_length].strip("-")
    return slug or "market-brief"


def default_stem(brief: MarketBrief) -> str:
    request = brief.request
    if request is None:
        return "market-brief"
    return slugify(f"market-brief {request.role} {request.location or ''}")


def _unique_paths(directory: Path, stem: str) -> tuple[Path, Path]:
    for attempt in range(1, 1000):
        suffix = "" if attempt == 1 else f"-{attempt}"
        json_path, md_path = directory / f"{stem}{suffix}.json", directory / f"{stem}{suffix}.md"
        if not json_path.exists() and not md_path.exists():
            return json_path, md_path
    raise FileExistsError(f"too many reports named {stem!r} in {directory}")


def _write_atomically(path: Path, text: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def save_brief(brief: MarketBrief, output_dir: str | Path, *, stem: str | None = None) -> tuple[Path, Path]:
    """Write ``<stem>.json`` and ``<stem>.md`` into ``output_dir``; returns both paths.

    The directory is created if needed. The stem is sanitised, so a role such as ``../../x`` cannot
    escape the directory, and an existing report is never overwritten (a ``-2`` suffix is used).
    """
    directory = Path(output_dir).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    json_path, md_path = _unique_paths(directory, slugify(stem) if stem else default_stem(brief))
    assert json_path.parent == directory and md_path.parent == directory
    _write_atomically(json_path, brief_to_json(brief))
    _write_atomically(md_path, brief_to_markdown(brief))
    return json_path, md_path
