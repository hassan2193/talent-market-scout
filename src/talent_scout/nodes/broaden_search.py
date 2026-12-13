"""broaden_search node: widen the plan after a fetch found too few unique relevant postings.

Claude proposes extra title variants and keywords; plain code decides what is applied:

  * the location and country are copied from the old plan UNCHANGED. The model's output has no
    geography fields, so it cannot widen the place (the requirement is never to do that);
  * new titles are de-duplicated and capped, so the plan cannot grow without bound;
  * the page depth goes up by one (capped), which reaches new postings even if no new title helps;
  * if the model offers no new title, seniority words are dropped from the existing titles
    (a deterministic fallback), and the assumptions say that this widens beyond the requested level.

This node never loops by itself: the router allows at most ``max_fetch_retries`` of these.
"""

from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, Field

from talent_scout.llm import StructuredOutputLLM, structured_output
from talent_scout.nodes.intake import new_items
from talent_scout.nodes.plan_search import MAX_KEYWORDS, MAX_PAGES, MAX_TITLE_VARIANTS, clean_terms
from talent_scout.prompts import broaden_messages
from talent_scout.state import ScoutState

SENIORITY_WORDS = frozenset(
    {"senior", "sr", "junior", "jr", "lead", "principal", "staff", "head", "chief", "associate", "entry"}
)


class BroadeningDraft(BaseModel):
    """What Claude returns for broadening (the structured-output schema)."""

    additional_title_variants: list[str] = Field(
        default_factory=list, description="2-4 further job titles for this role or a very close one."
    )
    additional_keywords: list[str] = Field(
        default_factory=list, description="0-4 further terms postings for this role mention."
    )
    assumptions: list[str] = Field(
        default_factory=list, description="One short sentence per way the search was widened."
    )


def without_seniority(variants: list[str]) -> list[str]:
    """Each title with seniority words removed (only those that actually change)."""
    stripped: list[str] = []
    for variant in variants:
        kept = [w for w in variant.split() if w.strip(".,()-").lower() not in SENIORITY_WORDS]
        if kept and len(kept) < len(variant.split()):
            stripped.append(" ".join(kept))
    return stripped


def make_broaden_search_node(llm: StructuredOutputLLM) -> Callable[[ScoutState], dict[str, Any]]:
    """Build the broadening node around an injected LLM."""
    draft_llm = structured_output(llm, BroadeningDraft)

    def broaden_search(state: ScoutState) -> dict[str, Any]:
        plan = state.get("search_plan")
        request = state.get("hiring_request")
        if plan is None or request is None:
            return {
                "errors": new_items(
                    state.get("errors", []), ["Cannot broaden a search without a plan and a hiring request."]
                )
            }

        attempts_done = state.get("fetch_attempts", 0)
        found = len(state.get("postings", []))
        draft: BroadeningDraft = draft_llm.invoke(
            broaden_messages(request, plan, state.get("search_log", []), found)
        )
        notes = list(draft.assumptions)

        known_titles = {v.lower() for v in plan["title_variants"]}
        room = max(0, MAX_TITLE_VARIANTS - len(plan["title_variants"]))
        new_titles = [
            t for t in clean_terms(draft.additional_title_variants, MAX_TITLE_VARIANTS)
            if t.lower() not in known_titles
        ][:room]  # fmt: skip
        if not new_titles:
            new_titles = [
                t for t in clean_terms(without_seniority(plan["title_variants"]), MAX_TITLE_VARIANTS)
                if t.lower() not in known_titles
            ][:room]  # fmt: skip
            if new_titles:
                notes.append(
                    "No new job titles were proposed, so seniority words were dropped from existing titles "
                    "to widen the match; this goes beyond the requested level."
                )

        known_terms = known_titles | {k.lower() for k in plan["keywords"]}
        new_keywords = [
            k for k in clean_terms(draft.additional_keywords, MAX_KEYWORDS)
            if k.lower() not in known_terms
        ][: max(0, MAX_KEYWORDS - len(plan["keywords"]))]  # fmt: skip

        max_pages = min(plan["max_pages"] + 1, MAX_PAGES)
        # The spread keeps `where` and `country` exactly as planned: geography is never widened.
        widened = {
            **plan,
            "title_variants": [*plan["title_variants"], *new_titles],
            "keywords": [*plan["keywords"], *new_keywords],
            "max_pages": max_pages,
        }

        changes = []
        if new_titles:
            changes.append(f"title variants {new_titles}")
        if new_keywords:
            changes.append(f"keywords {new_keywords}")
        if max_pages > plan["max_pages"]:
            changes.append(f"page depth {max_pages}")
        notes.append(
            f"Search broadened after fetch attempt {attempts_done} found {found} of the "
            f"{plan['min_postings']} unique relevant postings wanted: added "
            + (", ".join(changes) if changes else "nothing new")
            + f". The location is unchanged ({plan.get('where', 'none given')}; market {plan['country'].upper()})."
        )

        updates: dict[str, Any] = {"search_plan": widened}
        if fresh := new_items(state.get("assumptions", []), notes):
            updates["assumptions"] = fresh
        if not changes:
            updates["limitations"] = new_items(
                state.get("limitations", []),
                ["The search could not be broadened further: no new titles or keywords were available."],
            )
        return updates

    return broaden_search
