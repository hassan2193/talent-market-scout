"""plan_search node: turn the confirmed HiringRequest into an explainable SearchPlan.

Claude proposes title variants, keywords, a market (country) and a few numbers. Plain code then
decides what is actually used, so the plan stays anchored to what the requester asked for:

  * the requested role is always the first title variant;
  * ``where`` is the requester's location, copied verbatim (never rewritten or widened);
  * a country is used only if it is a market we know Adzuna serves AND the model was sure of it;
    otherwise the configured default market is used and an assumption says so;
  * every number is clamped to a safe range, and every judgement call is recorded in
    ``assumptions`` (and unsupported filters in ``limitations``).
"""

from collections.abc import Callable, Iterable
from typing import Any

from pydantic import BaseModel, Field

from talent_scout.llm import StructuredOutputLLM, structured_output
from talent_scout.nodes.intake import new_items
from talent_scout.prompts import plan_messages
from talent_scout.state import ScoutState, SearchPlan

MAX_INITIAL_TITLE_VARIANTS = 5
MAX_TITLE_VARIANTS = 8  # hard cap including variants added when broadening
MAX_INITIAL_KEYWORDS = 6
MAX_KEYWORDS = 10

DEFAULT_RESULTS_PER_PAGE = 20  # the value used in Adzuna's own examples
MIN_RESULTS_PER_PAGE, MAX_RESULTS_PER_PAGE = 10, 50
DEFAULT_TARGET_POSTINGS = 30
MIN_TARGET_POSTINGS, MAX_TARGET_POSTINGS = 20, 60
DEFAULT_MIN_POSTINGS = 10  # fewer unique relevant postings than this triggers broadening
MAX_DAYS_OLD_LIMIT = 365

INITIAL_MAX_PAGES = 1
MAX_PAGES = 3  # the deepest page the search may ever reach

# Adzuna's markets as listed on its public site. The API documentation does NOT publish this list,
# so treat it as unverified: a code outside it falls back to the default market with an
# assumption (visible in the output) rather than being sent to the API.
KNOWN_ADZUNA_MARKETS = frozenset(
    {
        "gb", "us", "at", "au", "be", "br", "ca", "ch", "de", "es",
        "fr", "in", "it", "mx", "nl", "nz", "pl", "sg", "za",
    }
)  # fmt: skip


class SearchPlanDraft(BaseModel):
    """What Claude returns for planning (the structured-output schema).

    Deliberately lenient: no hard limits here, because a limit the model breaks would raise a
    parse error. The node clamps instead and records what it changed.
    """

    title_variants: list[str] = Field(
        default_factory=list,
        description="2-5 job titles employers use for this same role, closest first.",
    )
    keywords: list[str] = Field(
        default_factory=list,
        description="0-6 terms (skills, tools, domain words) postings for this role mention.",
    )
    country_code: str | None = Field(
        default=None,
        description="Two-letter Adzuna market code if the location clearly identifies one "
        "country; null if the location is ambiguous, spans countries, or is absent.",
    )
    max_days_old: int | None = Field(
        default=None, description="Recency window in days (for example 90); null for no limit."
    )
    results_per_page: int | None = Field(default=None, description="Between 10 and 50.")
    target_postings: int | None = Field(
        default=None, description="Unique relevant postings worth collecting, between 20 and 60."
    )
    assumptions: list[str] = Field(
        default_factory=list, description="One short sentence per judgement call."
    )


# ----------------------------------------------------------------------------- helpers


def clean_terms(terms: Iterable[str], limit: int, max_length: int = 100) -> list[str]:
    """Collapse whitespace, drop blanks and case-insensitive duplicates, keep at most ``limit``."""
    seen: set[str] = set()
    cleaned: list[str] = []
    for term in terms:
        text = " ".join(str(term).split())[:max_length].strip()
        if text and text.lower() not in seen:
            seen.add(text.lower())
            cleaned.append(text)
    return cleaned[:limit]


def _clamp(value: int | None, low: int, high: int, default: int, name: str) -> tuple[int, str | None]:
    """Return (clamped value, a note if the model's value had to be changed)."""
    if value is None:
        return default, None
    if value < low:
        return low, f"{name} {value} was raised to the minimum of {low}."
    if value > high:
        return high, f"{name} {value} was lowered to the maximum of {high}."
    return value, None


# --------------------------------------------------------------------------- the node


def make_plan_search_node(
    llm: StructuredOutputLLM,
    *,
    default_country: str,
    min_postings: int = DEFAULT_MIN_POSTINGS,
) -> Callable[[ScoutState], dict[str, Any]]:
    """Build the planning node. ``default_country`` is the configured Adzuna market (ADZUNA_COUNTRY)."""
    draft_llm = structured_output(llm, SearchPlanDraft)
    default_country = default_country.strip().lower()

    def plan_search(state: ScoutState) -> dict[str, Any]:
        request = state.get("hiring_request")
        if request is None:
            return {
                "errors": new_items(
                    state.get("errors", []), ["Cannot plan a search without a hiring request."]
                )
            }

        draft: SearchPlanDraft = draft_llm.invoke(plan_messages(request, state["user_request"]))
        notes: list[str] = list(draft.assumptions)
        limitations: list[str] = []

        # Titles: the requested role first, so the search can never drift away from it.
        title_variants = clean_terms([request.role, *draft.title_variants], MAX_INITIAL_TITLE_VARIANTS)
        if len(title_variants) == 1:
            notes.append("No alternative job titles were proposed, so only the requested title is searched.")
        taken = {t.lower() for t in title_variants}
        keywords = [
            k for k in clean_terms(draft.keywords, MAX_INITIAL_KEYWORDS) if k.lower() not in taken
        ]

        # Geography: the requester's words, and a country only when it is certain.
        location = request.location
        code = (draft.country_code or "").strip().lower() or None
        if location is None:
            country = default_country
            notes.append(
                f"No location was given, so the search covers Adzuna's default market "
                f"({country.upper()}) as a whole."
            )
        elif code in KNOWN_ADZUNA_MARKETS:
            country = code
            notes.append(f"Location '{location}' is searched in Adzuna market '{country.upper()}'.")
        else:
            country = default_country
            why = (
                "is ambiguous or could not be tied to a single country"
                if code is None
                else f"was matched to '{code.upper()}', which is not an Adzuna market this tool knows"
            )
            notes.append(
                f"Location '{location}' {why}, so the default market ({country.upper()}) is used; "
                "results may not match the place you meant."
            )

        # Numbers, clamped.
        per_page, note = _clamp(
            draft.results_per_page, MIN_RESULTS_PER_PAGE, MAX_RESULTS_PER_PAGE,
            DEFAULT_RESULTS_PER_PAGE, "results_per_page",
        )  # fmt: skip
        notes += [note] if note else []
        target, note = _clamp(
            draft.target_postings, MIN_TARGET_POSTINGS, MAX_TARGET_POSTINGS,
            DEFAULT_TARGET_POSTINGS, "target_postings",
        )  # fmt: skip
        notes += [note] if note else []

        plan: SearchPlan = {
            "title_variants": title_variants,
            "keywords": keywords,
            "country": country,
            "results_per_page": per_page,
            "max_pages": INITIAL_MAX_PAGES,
            "target_postings": target,
            "min_postings": max(1, min(min_postings, target)),
        }
        if location is not None:
            plan["where"] = location

        days = draft.max_days_old
        if days is not None and days >= 1:
            plan["max_days_old"] = min(days, MAX_DAYS_OLD_LIMIT)
            notes.append(
                f"Only postings from the last {plan['max_days_old']} days are counted; the window is "
                "applied after retrieval, so Adzuna's total match count still covers all dates."
            )
        else:
            notes.append("No recency window was set: postings of any date are counted.")

        # Things the request asked for that Adzuna cannot filter on.
        if request.work_arrangement is not None:
            limitations.append(
                f"Adzuna cannot filter by work arrangement, so '{request.work_arrangement.value}' is "
                "not applied: postings of every arrangement are included."
            )
        if request.seniority is not None:
            limitations.append(
                f"Adzuna cannot filter by seniority, so '{request.seniority.value}' only shapes the "
                "title variants; postings of other levels may be included."
            )

        updates: dict[str, Any] = {"search_plan": plan}
        if fresh := new_items(state.get("assumptions", []), notes):
            updates["assumptions"] = fresh
        if fresh := new_items(state.get("limitations", []), limitations):
            updates["limitations"] = fresh
        return updates

    return plan_search
