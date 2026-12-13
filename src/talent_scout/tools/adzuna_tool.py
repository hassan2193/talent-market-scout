"""The Adzuna search exposed as a LangChain tool, so Claude can call it via ``bind_tools()``.

This module only adapts ``AdzunaClient`` to the tool interface: all HTTP handling, retries,
credential redaction and normalisation stay in the client. The tool never raises for Adzuna
problems; it returns them as data (``ok: False`` plus an error), so one failed search cannot
crash the graph. Nothing it returns contains credentials: client error messages are already
redacted, and credentials are never part of the tool's inputs or outputs.
"""

from typing import Any

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, ConfigDict, Field

from talent_scout.clients.adzuna import DEFAULT_RESULTS_PER_PAGE, AdzunaClient, AdzunaError

TOOL_NAME = "adzuna_search_jobs"
MAX_PAGE = 5  # outer bound in the tool schema; the search plan sets the tighter per-run limit
MAX_RESULTS_PER_PAGE = 50


class AdzunaSearchInput(BaseModel):
    """Arguments the model may supply. Unknown arguments are rejected."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    what: str = Field(
        min_length=1,
        max_length=100,
        description="Search keywords: a job title, optionally with one extra keyword, "
        "e.g. 'Data Analyst' or 'Data Analyst SQL'.",
    )
    where: str | None = Field(
        default=None,
        max_length=100,
        description="Location text such as 'London' or 'Texas'. Omit for no location filter.",
    )
    country: str | None = Field(
        default=None,
        pattern=r"^[A-Za-z]{2}$",
        description="Two-letter Adzuna market code such as 'gb' or 'us'. "
        "Omit to use the default market.",
    )
    page: int = Field(default=1, ge=1, le=MAX_PAGE, description="1-based page of results.")
    results_per_page: int = Field(
        default=DEFAULT_RESULTS_PER_PAGE,
        ge=1,
        le=MAX_RESULTS_PER_PAGE,
        description="How many postings to return for the page.",
    )


def make_adzuna_search_tool(client: AdzunaClient) -> BaseTool:
    """Build the tool around an injected client (a real one, or one pointed at a mock in tests)."""

    @tool(TOOL_NAME, args_schema=AdzunaSearchInput)
    def adzuna_search_jobs(
        what: str,
        where: str | None = None,
        country: str | None = None,
        page: int = 1,
        results_per_page: int = DEFAULT_RESULTS_PER_PAGE,
    ) -> dict[str, Any]:
        """Search real, current job postings on Adzuna.

        Use it to find postings for a job title in a place. Returns JSON with `ok`, the `query`
        that ran, `total_count` (how many postings Adzuna says match; may be null), `postings`
        (normalised: id, title, employer, location, description snippet, posting date, source
        URL), counts of results skipped as malformed, and any `limitations`. If the search fails,
        `ok` is false and `error` says why. Each run may make only a few Adzuna requests in total
        (`requests_remaining` says how many are left), so choose searches carefully. Postings come
        only from Adzuna: never invent any.
        """
        query = {
            "what": what,
            "where": where or None,
            "country": country.lower() if country else None,
            "page": page,
            "results_per_page": results_per_page,
        }

        used_before = client.requests_used

        def budget() -> dict[str, int]:
            # Reported with every result (success or failure) so the caller can stop searching
            # the moment the run's request budget is spent. ``http_requests`` is what THIS search
            # used (its retries included): the client's counter after the call minus before it.
            return {
                "http_requests": client.requests_used - used_before,
                "requests_used": client.requests_used,
                "requests_remaining": client.requests_remaining,
                "requests_max": client.max_requests,
            }

        try:
            result = client.search(
                what,
                where or None,
                page=page,
                results_per_page=results_per_page,
                country=country,
            )
        except (AdzunaError, ValueError) as exc:
            return {
                "ok": False,
                "query": query,
                "total_count": None,
                "postings": [],
                "skipped_results": 0,
                "salaries_withheld": 0,
                "salaries_invalid": 0,
                "limitations": [],
                "assumptions": [],
                "error": {
                    "type": type(exc).__name__,
                    "message": str(exc),  # client messages are already credential-free
                    "status_code": getattr(exc, "status_code", None),
                },
                **budget(),
            }
        return {
            "ok": True,
            "query": query,
            "total_count": result.total_count,
            "postings": [posting.model_dump(mode="json") for posting in result.postings],
            "skipped_results": result.skipped_results,
            "salaries_withheld": result.salaries_withheld,
            "salaries_invalid": result.salaries_invalid,
            "limitations": list(result.limitations),
            "assumptions": list(result.assumptions),
            "error": None,
            **budget(),
        }

    return adzuna_search_jobs
