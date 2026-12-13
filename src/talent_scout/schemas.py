"""Pydantic v2 data models for the Talent Market Scout agent.

Data flows through these models in order:

    HiringRequest -> list[JobPosting] -> MarketAnalysis -> MarketBrief

Rules applied throughout:
  * Salary figures are never invented. They are optional, and wherever an amount
    appears its currency and period appear with it.
  * Models reject unknown fields, so a malformed LLM response fails loudly.
"""

from datetime import date, datetime
from enum import StrEnum
from typing import Annotated

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    PlainSerializer,
    StringConstraints,
    model_validator,
)

# ISO 4217 currency code. Accepts "usd" or " USD " and stores "USD".
CurrencyCode = Annotated[
    str, StringConstraints(strip_whitespace=True, to_upper=True, pattern=r"^[A-Za-z]{3}$")
]


# --------------------------------------------------------------------------- enums


class Seniority(StrEnum):
    JUNIOR = "junior"
    MID = "mid"
    SENIOR = "senior"
    LEAD = "lead"
    PRINCIPAL = "principal"


class WorkArrangement(StrEnum):
    ONSITE = "onsite"
    HYBRID = "hybrid"
    REMOTE = "remote"


class SalaryPeriod(StrEnum):
    YEAR = "year"
    MONTH = "month"
    WEEK = "week"
    DAY = "day"
    HOUR = "hour"


class Confidence(StrEnum):
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"


class OutlookRating(StrEnum):
    FAVOURABLE = "Favourable"
    COMPETITIVE = "Competitive"
    HARD_TO_FILL = "Hard to fill"


class _Model(BaseModel):
    """Shared base: trim whitespace in strings and reject unexpected fields."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


# ------------------------------------------------------------------ 1. the request


class HiringRequest(_Model):
    """What the user wants to hire for. Only ``role`` is required so that an
    ambiguous request can still be represented; the clarify step asks for the rest."""

    role: str = Field(min_length=2, max_length=100, description="Job title, e.g. 'Data Engineer'.")
    location: str | None = Field(
        default=None, min_length=1, max_length=100, description="City, region or country."
    )
    seniority: Seniority | None = Field(default=None, description="Level of the role.")
    work_arrangement: WorkArrangement | None = Field(
        default=None, description="Onsite, hybrid or remote."
    )
    currency: CurrencyCode | None = Field(
        default=None, description="ISO 4217 code used to report salaries, e.g. 'GBP'."
    )
    additional_details: str | None = Field(
        default=None, max_length=1000, description="Any other constraints from the requester."
    )

    def missing_fields(self) -> list[str]:
        """Names of unspecified fields. The clarify step uses this to decide what to ask."""
        optional = ("location", "seniority", "work_arrangement", "currency")
        return [name for name in optional if getattr(self, name) is None]


# --------------------------------------------------------------- 2. a job posting


class JobPosting(_Model):
    """One normalised job posting from the jobs API."""

    # The API may return numeric IDs; store them as strings.
    model_config = ConfigDict(coerce_numbers_to_str=True)

    job_id: str = Field(min_length=1, description="Identifier from the source API.")
    title: str = Field(min_length=1)
    employer: str | None = Field(default=None, description="Company name, if given.")
    location: str | None = Field(default=None)
    description: str = Field(
        default="", description="Posting text. Adzuna returns a truncated snippet, not the full ad."
    )
    salary_min: float | None = Field(default=None, gt=0, description="Lower bound, if advertised.")
    salary_max: float | None = Field(default=None, gt=0, description="Upper bound, if advertised.")
    salary_currency: CurrencyCode | None = Field(
        default=None, description="Required whenever a salary amount is present."
    )
    salary_period: SalaryPeriod | None = Field(
        default=None, description="Required whenever a salary amount is present."
    )
    salary_is_predicted: bool = Field(
        default=False,
        description="True if the source estimated the salary rather than the employer stating it.",
    )
    posted_at: datetime | None = Field(default=None, description="When the posting was created.")
    # Dumped as a plain string: a raw HttpUrl in model_dump() cannot be written to a LangGraph
    # checkpoint (msgpack). Validation and the attribute type (HttpUrl) are unchanged.
    source_url: Annotated[HttpUrl, PlainSerializer(str, return_type=str)] = Field(
        description="Link to the original posting (evidence)."
    )
    source_name: str = Field(default="Adzuna", min_length=1, description="Which API it came from.")

    @property
    def has_salary(self) -> bool:
        return self.salary_min is not None or self.salary_max is not None

    @model_validator(mode="after")
    def _check_salary(self) -> "JobPosting":
        if self.salary_min is not None and self.salary_max is not None:
            if self.salary_min > self.salary_max:
                raise ValueError("salary_min cannot be greater than salary_max")
        if self.has_salary and (self.salary_currency is None or self.salary_period is None):
            raise ValueError("salary_currency and salary_period are required when a salary is given")
        return self


# ---------------------------------------------------------- 3. market analysis


class RecencyBucket(_Model):
    """How many dated postings fall in one age band (for example '0-7 days')."""

    label: str = Field(min_length=1)
    postings_count: int = Field(ge=0)


class DemandVolume(_Model):
    """How much demand there is, and how much of it we actually looked at."""

    total_matching_postings: int | None = Field(
        default=None,
        ge=0,
        description="Largest total any single query reported: a lower bound on matches, kept "
        "apart from the postings analysed (None if the API never said).",
    )
    postings_analysed: int = Field(ge=0, description="Unique relevant postings used in the analysis.")
    postings_with_salary: int | None = Field(
        default=None,
        ge=0,
        description="Analysed postings that state a usable salary. None (not 0) when salary figures "
        "are withheld, because then the true number is unknown.",
    )
    postings_with_dates: int = Field(default=0, ge=0, description="Analysed postings with a valid posting date.")
    earliest_posted: date | None = Field(default=None)
    latest_posted: date | None = Field(default=None)
    recency_as_of: date | None = Field(default=None, description="The date ages are measured from.")
    recency: list[RecencyBucket] = Field(
        default_factory=list, description="Dated postings by age; empty when no posting has a date."
    )
    distinct_employers: int = Field(default=0, ge=0, description="Employers named across the analysed postings.")

    @model_validator(mode="after")
    def _check_consistency(self) -> "DemandVolume":
        if self.postings_with_salary is not None and self.postings_with_salary > self.postings_analysed:
            raise ValueError("postings_with_salary cannot exceed postings_analysed")
        if self.postings_with_dates > self.postings_analysed:
            raise ValueError("postings_with_dates cannot exceed postings_analysed")
        if self.earliest_posted and self.latest_posted and self.earliest_posted > self.latest_posted:
            raise ValueError("earliest_posted cannot be after latest_posted")
        if self.recency and sum(b.postings_count for b in self.recency) != self.postings_with_dates:
            raise ValueError("recency buckets must add up to postings_with_dates")
        return self


class CompensationStats(_Model):
    """Salary statistics over postings that state a usable salary, in ONE currency and period.

    With no usable salary data (sample_size 0) every statistic stays None and so do the currency
    and period: nothing is estimated, and nothing is labelled with a unit we do not know."""

    currency: CurrencyCode | None = Field(default=None, description="None while sample_size is 0.")
    period: SalaryPeriod | None = Field(default=None, description="None while sample_size is 0.")
    sample_size: int = Field(ge=0, description="Postings the statistics are based on.")
    predicted_count: int = Field(
        default=0, ge=0, description="How many of those salaries were estimated by the source."
    )
    minimum: float | None = Field(default=None, gt=0)
    p25: float | None = Field(default=None, gt=0, description="25th percentile.")
    median: float | None = Field(default=None, gt=0)
    p75: float | None = Field(default=None, gt=0, description="75th percentile.")
    maximum: float | None = Field(default=None, gt=0)
    source_figures_withheld: int | None = Field(
        default=None,
        ge=0,
        description="Raw results that carried salary figures we did not use. Counted per query, "
        "before de-duplication and relevance filtering, so NOT a share of the analysed postings.",
    )
    disclosed_share: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description="Share of analysed postings with an employer-stated salary. None = unavailable "
        "(the source cannot establish it), which is different from 0.",
    )
    unavailable_reason: str | None = Field(
        default=None, description="Why the statistics are unavailable, when they are."
    )

    @model_validator(mode="after")
    def _check_stats(self) -> "CompensationStats":
        present = [
            v for v in (self.minimum, self.p25, self.median, self.p75, self.maximum) if v is not None
        ]
        if self.sample_size == 0 and present:
            raise ValueError("statistics cannot be reported when sample_size is 0")
        if self.sample_size > 0 and (self.currency is None or self.period is None):
            raise ValueError("currency and period are required when statistics are based on a sample")
        if present != sorted(present):
            raise ValueError("expected minimum <= p25 <= median <= p75 <= maximum")
        if self.predicted_count > self.sample_size:
            raise ValueError("predicted_count cannot exceed sample_size")
        return self


class SkillFrequency(_Model):
    """How often one skill appears across the analysed postings, with the postings that show it."""

    skill: str = Field(min_length=1)
    postings_count: int = Field(ge=0, description="Unique postings that mention the skill.")
    share_of_postings: float = Field(
        ge=0, le=1, description="postings_count / unique relevant postings analysed."
    )
    evidence_posting_ids: list[str] = Field(
        default_factory=list, description="The postings behind postings_count (each listed once)."
    )

    @model_validator(mode="after")
    def _check_evidence(self) -> "SkillFrequency":
        ids = self.evidence_posting_ids
        if ids and (len(set(ids)) != len(ids) or len(ids) != self.postings_count):
            raise ValueError("evidence_posting_ids must list exactly postings_count distinct postings")
        return self


class EmployerDemand(_Model):
    """How many analysed postings one employer has."""

    employer: str = Field(min_length=1)
    postings_count: int = Field(ge=1)


class SkillExtractionStats(_Model):
    """How completely the skill extraction ran. Failed batches lower confidence in skill findings."""

    batches_total: int = Field(ge=0)
    batches_failed: int = Field(ge=0)
    postings_covered: int = Field(ge=0, description="Postings whose skills were extracted successfully.")

    @model_validator(mode="after")
    def _check_batches(self) -> "SkillExtractionStats":
        if self.batches_failed > self.batches_total:
            raise ValueError("batches_failed cannot exceed batches_total")
        return self


class MarketAnalysis(_Model):
    """Everything computed from the postings, before any LLM writing."""

    demand: DemandVolume
    compensation: CompensationStats
    top_skills: list[SkillFrequency] = Field(default_factory=list)
    top_employers: list[EmployerDemand] = Field(default_factory=list)
    skill_extraction: SkillExtractionStats | None = Field(default=None)


# ------------------------------------------------------------- 4-8. the brief


class Insight(_Model):
    """One finding, tied to the postings that support it."""

    finding: str = Field(min_length=1)
    confidence: Confidence
    supporting_postings: int = Field(ge=1, description="Postings backing the finding; 0 is not evidence.")
    justification: str = Field(min_length=1, description="Why this confidence level.")
    evidence_posting_ids: list[str] = Field(
        default_factory=list,
        description="A sample of the supporting postings (the full lists live in the analysis).",
    )


class SalaryBand(_Model):
    """A suggested pay range, always with currency and period."""

    minimum: float = Field(gt=0)
    maximum: float = Field(gt=0)
    currency: CurrencyCode
    period: SalaryPeriod

    @model_validator(mode="after")
    def _check_order(self) -> "SalaryBand":
        if self.minimum > self.maximum:
            raise ValueError("minimum cannot be greater than maximum")
        return self


class Recommendations(_Model):
    """What to put in the job ad."""

    suggested_job_title: str = Field(min_length=1)
    suggested_salary_band: SalaryBand | None = Field(
        default=None, description="None when the postings give no salary data to base it on."
    )
    recommended_skills: list[str] = Field(default_factory=list)


class HiringOutlook(_Model):
    """Overall verdict on how hard the role will be to fill.

    Posting data measures employer hiring demand, not candidate supply, so this is a directional
    proxy at best."""

    rating: OutlookRating
    reason: str = Field(
        min_length=1, max_length=200, pattern=r"^[^\r\n]+$", description="One line, no line breaks."
    )


class RunNotes(_Model):
    """Audit trail: how the run went and what the reader should be careful about."""

    questions_asked: list[str] = Field(default_factory=list)
    answers_received: list[str] = Field(default_factory=list)
    postings_analysed: int = Field(ge=0)
    assumptions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_answers(self) -> "RunNotes":
        if len(self.answers_received) > len(self.questions_asked):
            raise ValueError("answers_received cannot outnumber questions_asked")
        return self


class SearchRecord(_Model):
    """One Adzuna search that was executed, as recorded in the run's ``search_log``.

    Every count is a measured value. The per-result counts are ``None`` when the search failed
    (nothing usable came back), and ``http_requests`` is ``None`` when the run did not record it.
    The six per-result counts partition ``raw_results_returned``: every result Adzuna sent back
    is malformed, a duplicate, irrelevant, out of date, or retained, and is counted exactly once.
    """

    number: int = Field(ge=1, description="Order in which the searches ran, starting at 1.")
    attempt: int = Field(ge=1, description="The fetch attempt (1 = first try, 2+ = after broadening).")
    keyword: str = Field(description="The title or keyword searched for.")
    location: str | None = Field(default=None, description="The location searched, if any.")
    country: str = Field(description="The Adzuna market (two letters).")
    page: int = Field(ge=1)
    results_requested: int | None = Field(default=None, ge=1, description="Results asked for per page.")
    succeeded: bool
    error: str | None = Field(default=None, description="Why the search failed, credential-free.")
    api_total_count: int | None = Field(
        default=None, ge=0, description="Matches Adzuna reported for this query, across all dates."
    )
    raw_results_returned: int | None = Field(default=None, ge=0, description="Results Adzuna sent on this page.")
    malformed_skipped: int | None = Field(default=None, ge=0, description="Missing an id, title or URL.")
    duplicates_removed: int | None = Field(
        default=None, ge=0, description="Already retained from this or an earlier search."
    )
    irrelevant_removed: int | None = Field(default=None, ge=0, description="Title matched no planned variant.")
    out_of_date_removed: int | None = Field(default=None, ge=0, description="Older than the recency window.")
    unique_relevant_retained: int | None = Field(default=None, ge=0, description="New postings kept for analysis.")
    http_requests: int | None = Field(
        default=None, ge=0, description="Adzuna HTTP requests this search used, retries included."
    )
    budget_exhausted_after: bool | None = Field(
        default=None, description="True if the run's request budget was used up by this search."
    )

    @property
    def reconciles(self) -> bool | None:
        """Do the per-result counts add up to the raw count? None when the search failed."""
        counts = (
            self.malformed_skipped, self.duplicates_removed, self.irrelevant_removed,
            self.out_of_date_removed, self.unique_relevant_retained,
        )  # fmt: skip
        if not self.succeeded or self.raw_results_returned is None or any(c is None for c in counts):
            return None
        return sum(c for c in counts if c is not None) == self.raw_results_returned


class SearchActivity(_Model):
    """Everything the run asked Adzuna, and what became of each answer (the report's search trail)."""

    searches: list[SearchRecord] = Field(default_factory=list)
    searches_succeeded: int = Field(ge=0)
    searches_failed: int = Field(ge=0)
    searches_not_run_for_budget: int = Field(
        default=0, ge=0, description="Searches the model asked for that were not run: the budget was spent."
    )
    http_requests_used: int | None = Field(
        default=None, ge=0, description="Adzuna HTTP requests the whole run made (retries and failures count)."
    )
    http_request_budget: int | None = Field(default=None, ge=1, description="Most requests the run could make.")
    budget_exhausted: bool = Field(default=False, description="The budget ran out, so searching stopped.")
    # Totals over the successful searches. They count every result Adzuna returned, so a posting that
    # several searches returned appears in each search's raw count but is retained only once.
    raw_results_returned: int = Field(default=0, ge=0)
    malformed_skipped: int = Field(default=0, ge=0)
    duplicates_removed: int = Field(default=0, ge=0)
    irrelevant_removed: int = Field(default=0, ge=0)
    out_of_date_removed: int = Field(default=0, ge=0)
    unique_relevant_retained: int = Field(default=0, ge=0)
    # Kept apart on purpose: Adzuna's own match count (a lower bound, any date, overlapping queries)
    # versus the unique postings that were actually analysed.
    api_total_matching_postings: int | None = Field(default=None, ge=0)
    unique_postings_analysed: int = Field(default=0, ge=0)
    all_searches_reconcile: bool = Field(
        default=True, description="False if any search's counts did not add up to its raw result count."
    )


class MarketBrief(_Model):
    """The final deliverable, written out as JSON and Markdown."""

    request: HiringRequest | None = Field(default=None, description="What was asked for.")
    summary: str = Field(min_length=1)
    insights: list[Insight] = Field(
        default_factory=list, description="Empty only when there are no postings to base a finding on."
    )
    recommendations: Recommendations
    hiring_outlook: HiringOutlook | None = Field(
        default=None, description="None when there is too little data to judge at all."
    )
    analysis: MarketAnalysis | None = Field(
        default=None, description="The computed numbers every figure in the brief comes from."
    )
    # Added after the first release: reports saved before it have no such key and still load (None).
    search_activity: SearchActivity | None = Field(
        default=None, description="Every Adzuna search the run made and what became of its results."
    )
    run_notes: RunNotes
