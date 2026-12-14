# Talent Market Scout

A human-in-the-loop AI agent that researches a hiring market. You describe a role ("Data Analyst, Bangalore"), the agent asks clarifying questions if the request is too vague, searches **real job postings from the Adzuna API**, analyses demand, employers and skills, and writes an **evidence-backed market brief** as JSON and Markdown.

It is built with **LangGraph** (workflow, pause/resume, state) and **LangChain** (model and tool interfaces). The language model is **Google Gemini** by default; Anthropic Claude is an optional alternative.

> **Read this first.** Job postings measure employers' *hiring demand*, not how many candidates exist. Salary figures are **deliberately not analysed** (see [Salary withholding policy](#salary-withholding-policy)). Every figure in a brief is computed by code from the fetched postings; the language model chooses and words findings, and any figure it writes that is not in the computed data is replaced.

## Contents

1. [Features](#features)
2. [Architecture and workflow](#architecture-and-workflow)
3. [Human-in-the-loop clarification](#human-in-the-loop-clarification)
4. [Gemini provider configuration](#gemini-provider-configuration)
5. [Adzuna integration](#adzuna-integration)
6. [Search planning and retry limits](#search-planning-and-retry-limits)
7. [Market analysis and evidence traceability](#market-analysis-and-evidence-traceability)
8. [Salary withholding policy](#salary-withholding-policy)
9. [Installation and setup](#installation-and-setup)
10. [Environment variables](#environment-variables)
11. [Running the CLI](#running-the-cli)
12. [Running the tests](#running-the-tests)
13. [Sample output](#sample-output)
14. [Known limitations](#known-limitations)
15. [API attribution and usage restrictions](#api-attribution-and-usage-restrictions)
16. [Project layout](#project-layout)

## Features

- **Clarification loop.** Ambiguous requests pause the graph with LangGraph's `interrupt()`; the CLI collects answers and resumes the same thread.
- **Real tool calling.** The model decides which Adzuna searches to run by emitting genuine tool calls (`bind_tools`). Code validates every call before it executes and never lets the model write postings.
- **Bounded search.** A search plan with explicit limits, at most 3 fetch attempts, and a hard cap of **8 Adzuna HTTP requests per run** (retries and failures count).
- **Honest data handling.** Malformed, duplicate, irrelevant and out-of-date results are counted and reported, never dropped silently.
- **Evidence-backed findings.** Each finding carries a confidence label from explicit rules, its supporting-posting count and posting IDs. Any figure in the model's prose that is not in the computed data is rejected.
- **Search activity trail.** New reports include one row per executed search: keyword, location, country, page, API total, results returned, per-reason removals, retained postings, HTTP requests used and budget state.
- **Two outputs.** A validated JSON report and a readable Markdown report, written atomically and never overwriting an earlier report.
- **Credential safety.** Keys are masked in console output and HTTP logs and scrubbed from reports, and tests check this (see [API attribution and usage restrictions](#api-attribution-and-usage-restrictions) for how).
- **Provider switch.** `LLM_PROVIDER=google` (default) or `anthropic`; only the chosen provider's key is required.

## Architecture and workflow

```mermaid
flowchart TD
    START([START]) --> intake
    intake -- "needs detail<br/>(rounds remain)" --> clarify
    clarify -- "still unclear<br/>(rounds remain)" --> clarify
    intake -- "clear enough" --> plan_search
    clarify -- "clear enough / cap reached" --> plan_search
    intake -- "no role identified" --> END1([END])
    clarify -- "no role identified" --> END1
    plan_search --> fetch_jobs
    fetch_jobs --> route{enough postings?}
    route -- "enough" --> analyze
    route -- "too few, retries and<br/>request budget remain" --> broaden_search
    broaden_search --> fetch_jobs
    route -- "too few, nothing left to try" --> analyze
    analyze --> brief
    brief --> END2([END])
```

| Node | What it does | Model involved? |
|---|---|---|
| `intake` | Turns the free-text request into a structured `HiringRequest` and decides whether questions are needed (at most 3 per round). | Yes: structured output |
| `clarify` | Pauses with `interrupt()`, then updates the request from the person's answers. | Yes: structured output |
| `plan_search` | Builds a `SearchPlan`: title variants, keywords, market, page size, recency window, targets. Code clamps every number and fixes the location. | Yes: structured output |
| `fetch_jobs` | Binds the Adzuna search tool, runs the model's validated tool calls, de-duplicates and filters results, and logs every search. | Yes: tool calling |
| `broaden_search` | Widens the plan after a shortfall: more titles and keywords, one page deeper. Never widens the location or country. | Yes: structured output |
| `analyze` | Computes demand, recency, employers and skill frequencies. | Yes, for one job: extracting skill names in batches |
| `brief` | Builds the final `MarketBrief` from computed facts. | Yes: wording and choosing facts |

**Graph state** (`ScoutState`, a `TypedDict`) holds the request, plan, accumulated postings, the search log, counters, the analysis, the brief, and three append-only note lists (`assumptions`, `limitations`, `errors`) merged by reducers so later nodes never overwrite earlier notes. Nodes return partial updates only.

**Design rule:** *the model proposes, code decides.* Routing, limits, de-duplication, every number and every confidence label come from plain, tested Python.

## Human-in-the-loop clarification

1. `intake` asks the model to interpret the request. If a search would not be meaningful (the test suite uses "Engineer, Texas" as its example of a vague request), it produces up to 3 questions. Whether a given request triggers questions is the model's judgement; this path has been exercised with fake models in tests, not in a live run.
2. The router sends the run to `clarify`, which calls LangGraph's `interrupt()` with the questions. The graph pauses and its state is held by the checkpointer.
3. The CLI prints the questions, reads the answers, and resumes the **same `thread_id`** with `Command(resume=answers)`.
4. The node re-runs from its top (the way LangGraph resumes), updates the request, and either asks follow-ups or continues.

Limits: at most **2 clarification rounds**. If the request is still ambiguous at the cap, the run continues and records the ambiguity as a limitation and the open gaps as assumptions. `--no-clarify` skips questions entirely. Pressing Ctrl+C stops the run (exit code 130).

> The checkpointer is **in memory**: a paused run lives as long as the process. See [Known limitations](#known-limitations).

## Gemini provider configuration

| Setting | Value |
|---|---|
| Provider | `LLM_PROVIDER=google` (default) |
| Client | `langchain-google-genai` (a thin `GeminiChat` subclass in `src/talent_scout/gemini.py`) |
| Default model | `gemini-3.8-flash` (`GOOGLE_MODEL`) |
| Thinking | `GOOGLE_THINKING_LEVEL=low` by default (this model cannot switch thinking off) |
| Output limit | 16,384 tokens (thinking tokens count against it) |
| Timeout | `GEMINI_TIMEOUT_SECONDS`, default 180, valid 10 to 900 |
| Retries | at most 3 attempts per call, including the first request |

- **Structured output** always uses `method="json_schema"`. `GeminiChat` trims each Pydantic schema to the keywords Gemini documents (references are inlined; unsupported constraints such as `pattern` are dropped from the request). Pydantic still enforces the dropped constraints when the reply is parsed.
- **Tool calling** binds the Adzuna tool with `bind_tools()` and **no forced tool choice**. If the model makes no valid tool call, that is recorded as an error and no search is invented.
- Create a key in [Google AI Studio](https://aistudio.google.com/api-keys). Older IDs such as `gemini-2.5-flash` are deprecated; check Google's model list before changing `GOOGLE_MODEL`.
- **Anthropic (optional).** Set `LLM_PROVIDER=anthropic` and `ANTHROPIC_API_KEY`, and install the extra: `pip install -e ".[anthropic]"`. This path is covered by offline tests only; it has not been run against the live API.

## Adzuna integration

`src/talent_scout/clients/adzuna.py` is a small `httpx` client, independent of LangChain.

- Endpoint: `GET https://api.adzuna.com/v1/api/jobs/{country}/search/{page}` with `app_id` and `app_key` query parameters.
- Each posting is normalised into a validated `JobPosting` (title, employer, location, description snippet, date, source URL).
- Results that lack an ID, title or URL are skipped **and counted**.
- Retries: up to 3 retries with exponential back-off (starting at 0.5 s, capped at 8 s) for timeouts, connection errors and HTTP 429, 500, 502, 503 and 504; other errors (for example 401 or 404) are not retried. Every retry spends one slot of the request budget below.
- **Request budget:** a hard ceiling of **8 HTTP requests per run**. One slot is taken under a lock immediately before every outbound attempt, so retries and failed requests count and concurrent callers cannot exceed it. When the budget is spent, searching and broadening stop, analysis continues with the postings already collected, and a limitation is recorded in the report. `ADZUNA_MAX_REQUESTS` can lower the budget but never raise it above 8.
- The search is exposed to the model as a LangChain `@tool` (`adzuna_search_jobs`). Every result also reports the requests used and remaining.

## Search planning and retry limits

| Limit | Value |
|---|---|
| Clarification questions per round | 3 |
| Clarification rounds | 2 |
| Title variants in the first plan | up to 5 (the requested role is always first); 8 including broadening |
| Keywords | up to 6 initially, 10 in total |
| Results per page | 20 by default |
| Page depth | starts at 1, one deeper per broadening, never beyond 3 |
| Recency window | proposed by the planning step (90 days in the live run), capped at 365, none if the model proposes none; applied after retrieval |
| Target / minimum postings | 30 wanted; fewer than **10** unique relevant postings triggers broadening |
| Tool calls per fetch attempt | 6 |
| Fetch attempts | at most **3** (the first, plus 2 retries) |
| Adzuna HTTP requests per run | at most **8** |
| Gemini attempts per call | at most 3 |

Location and country are fixed at planning time and **never widened**. Broadening adds titles and keywords and goes one page deeper; if the model offers no new title, seniority words are dropped from existing titles and an assumption says that the search moved beyond the requested level.

## Market analysis and evidence traceability

`analyze` computes everything in Python: unique relevant postings analysed, posting dates and recency buckets (0-7, 8-30, 31-90, over 90 days), distinct employers, the top 10 employers, and the top 15 skills. The model's only role is reading postings in batches of 30 (hard cap 200) and listing the skills each one names; names are merged by a conservative alias table and counted once per posting.

`brief` turns the computed numbers into short **facts**, each carrying the IDs of the postings behind it. The model picks which facts to discuss and words the findings; code then attaches the evidence:

| Confidence | Rule |
|---|---|
| High | at least 20 supporting postings **and** at least 30 analysed |
| Medium | at least 5 supporting **and** at least 10 analysed |
| Low | anything less |

A finding that rests on extracted skills drops one level if skill extraction was incomplete. If the model's prose contains a figure that is not in the computed data, that text is replaced by the computed statement and a limitation says so. If the model call fails entirely, a brief is still produced from the computed statements alone.

Two numbers are always kept apart: **Adzuna's total match count** (a lower bound, across all dates, with overlapping queries) and the **unique postings analysed**.

## Salary withholding policy

Adzuna's documentation does not state the **currency or pay period** of `salary_min` and `salary_max`. Rather than guess, the system **withholds all salary figures**:

- no salary statistics and no suggested salary band (`unavailable`, `null` in JSON, never 0);
- the report counts how many results carried salary figures that were not used;
- `salary_is_predicted` is preserved, and an unknown value is treated as predicted.

This is a deliberate decision, not a missing feature. Do not remove it without a documented source for Adzuna's currency and period.

## Installation and setup

Requires **Python 3.12 or newer**. Developed and tested on Windows 11 with Python 3.12.

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # macOS/Linux: source .venv/bin/activate

# 2. Install the project with the test tools
pip install -e ".[dev]"               # add ",anthropic" to use Claude instead of Gemini

# 3. Create your settings file and fill in your own keys
copy .env.example .env                # macOS/Linux: cp .env.example .env
```

Get a Gemini key from [Google AI Studio](https://aistudio.google.com/api-keys) and an Adzuna app ID and key from [developer.adzuna.com](https://developer.adzuna.com/). Put them in `.env`, which is gitignored. **Never commit `.env` and never paste keys into issues, logs or documentation.**

## Environment variables

Defaults and comments are in [`.env.example`](.env.example).

| Variable | Required | Default | Meaning |
|---|---|---|---|
| `LLM_PROVIDER` | no | `google` | `google` or `anthropic` |
| `GOOGLE_API_KEY` | with Google | none | Gemini API key |
| `GOOGLE_MODEL` | no | `gemini-3.8-flash` | Gemini model ID |
| `GOOGLE_THINKING_LEVEL` | no | `low` | `low`, `medium`, `high` or `off` |
| `GEMINI_TIMEOUT_SECONDS` | no | `180` | per-request timeout, 10 to 900 |
| `ANTHROPIC_API_KEY` | with Anthropic | none | Claude API key |
| `ANTHROPIC_MODEL` | no | `claude-sonnet-5-5` | Claude model ID |
| `ADZUNA_APP_ID` | yes | none | Adzuna application ID |
| `ADZUNA_APP_KEY` | yes | none | Adzuna application key |
| `ADZUNA_COUNTRY` | no | `gb` | default market (two letters, for example `in`, `us`) |
| `ADZUNA_MAX_REQUESTS` | no | `8` | request budget per run, 1 to 8 (hard ceiling 8) |
| `OUTPUT_DIR` | no | `outputs` | where reports are written |
| `LANGSMITH_*` | no | off | optional LangChain tracing variables; documented in `.env.example` but **not exercised by this project's tests** |

Invalid values (a timeout of `abc`, a budget of `9`) stop the program with a clear message that names the setting and does not echo any key.

## Running the CLI

> **A real run calls the Gemini and Adzuna APIs and uses your quota.** A run makes several Gemini calls and up to 8 Adzuna requests; the one live run so far took about three minutes.

```powershell
python cli.py "Data Analyst, Bangalore"        # request on the command line
python cli.py                                   # asks for the request
python cli.py "Engineer, Texas" -o my-reports   # choose the output folder
python cli.py "Data Analyst, Bangalore" --no-clarify
python cli.py "Data Analyst, Bangalore" --debug # print a traceback on failure
```

The CLI shows progress for each stage, asks any clarification questions, prints a short summary, and saves `market-brief-<role>-<location>-<timestamp>.json` and `.md` in the output folder. Exit codes: `0` done, `1` the run failed, `2` configuration or usage problem, `130` interrupted.

To lower the Adzuna spend for a trial, set `ADZUNA_MAX_REQUESTS=2` in `.env` (reports will then note that the budget was exhausted).

## Running the tests

```powershell
python -m pytest -q -W error
```

The suite runs entirely offline, with warnings treated as errors. Gemini and Adzuna are mocked or faked, an autouse guard in `tests/conftest.py` fails any test that tries to open a non-loopback connection, and the tests need no API keys. It covers the Adzuna client and budget, the tools, every node, the graph routing and checkpointing, the Gemini request shape, the evidence rules, rendering, and the CLI.

**Latest verified results.** These are snapshots from the most recent verification, not permanent figures: the counts change whenever tests are added or removed.

| Environment | Result |
|---|---|
| Author's development machine, with both local-only sample folders present | 918 passed |
| Fresh public clone: none of the private samples, no `.env`, no `outputs/` | 905 passed, 10 skipped |

The 10 skipped tests are the ones that need the author's **local-only, unpublished Adzuna sample reports** (see [Sample output](#sample-output)). They check that those folders stay excluded from Git, that nothing from them leaks into committed files, and the integrity of a report. **They are skipped whenever those folders are absent**, which is always the case in a clone of the public repository. The skips do not mean any sample data is on GitHub: it is not, and a fresh clone contains none of it. Run `python -m pytest -q -W error -rs` to see each skip and its reason.

## Sample output

**This public repository does not include a real sample report.** The author made one complete live run (Gemini + Adzuna) and keeps its JSON and Markdown reports **locally, unpublished**. They contain material derived from the Adzuna API (vacancy counts, employer names, job IDs and aggregated market analysis), and Adzuna's API terms, as understood by the project owner, require written agreement before such analysis is published. **That permission has not been obtained**, so the reports are withheld until it is.

No synthetic or invented report is offered as a substitute for live output. To see real output, run the CLI yourself with your own keys (reports go to the gitignored `outputs/` folder; your use of Adzuna data is governed by your own agreement with Adzuna). To see the report *format* without any live data, read `src/talent_scout/schemas.py` and `src/talent_scout/render.py`, and the tests in `tests/test_render.py` and `tests/test_search_activity.py`, which render clearly synthetic test fixtures. See [`samples/README.md`](samples/README.md).

## Known limitations

- **No salary analysis** (by design; see above).
- **Small samples.** A single page of results per query is a small sample, so findings may be Medium or Low confidence, and the report says so. High confidence needs at least 30 analysed postings.
- **Skills are understated.** Adzuna returns truncated description snippets, so skills are read from titles and snippets, not full advertisements.
- **Relevance is title-based.** A result is kept only if its title matches a planned title variant, which can drop valid postings with unusual titles.
- **One source, one market per run.** Only Adzuna is used; de-duplication is by posting ID and canonical URL, so the same job reposted on another listing may count twice.
- **Demand, not supply.** The hiring outlook is a directional proxy and says so.
- **Adzuna's total count is a lower bound** (any date, overlapping queries) and is never added up.
- **Not everything has been run live.** The live run used a request budget of 4, a request that needed no clarification, and no broadening. Clarification pause/resume, broadening, the retry paths and the Anthropic provider are covered by offline tests with fakes and mocked HTTP only.
- **In-memory checkpointing.** A paused run cannot be resumed after the process exits.
- **Slow.** Gemini's thinking makes a run take minutes; the one live run took about three minutes.
- **Windows only so far.** Developed and tested on Windows 11 with Python 3.12.
- **Cosmetic.** Some module docstrings still say "Claude" where they now mean "the language model".

## API attribution and usage restrictions

- **Adzuna.** All job data comes from the [Adzuna API](https://developer.adzuna.com/) and remains subject to Adzuna's terms of use, including any attribution requirements. Reports name Adzuna as the data source; each posting's source URL is held in the agent's working data but is not written into the reports. Adzuna test keys allow only a small number of calls, which is why the client enforces a hard per-run request budget. If you publish or redistribute results, read and follow Adzuna's current terms. This project does not grant any rights to Adzuna's data.
- **Adzuna data licensing.** Adzuna's API terms, as understood by the project owner, require written agreement for commercial analysis, including aggregated vacancy counts. That permission has not been obtained. For that reason the real sample report is kept locally and unpublished (see [Sample output](#sample-output)), and the test fixtures are synthetic by design. To the author's knowledge **this repository contains no Adzuna-derived data**; a test that runs on the author's machine (where the sample exists) checks that none of the sample's job IDs, employer names or total match count appear in any committable file. If you run the tool, you are responsible for using Adzuna's data within your own agreement with Adzuna.
- **Google Gemini.** Model output is produced through the Gemini API under Google's terms and usage policies. Your key is yours: keep it in `.env`.
- **Credentials.** Keys are read from `.env` or the environment and held as secrets. The code is written so that they are not printed, logged, put in exception messages or written to reports, and tests check this: Adzuna credentials are masked in HTTP logs while a request is in flight, the console masks known secrets, and both report renderers scrub credential patterns from their output as a last line of defence. This is a safeguard, not a guarantee; do not share raw logs from your own runs without checking them.
- **Not for consequential decisions.** The briefs are a research aid built from a small, single-source sample. They are not hiring advice, salary guidance or a measure of candidate supply.

## Project layout

```
cli.py                       interactive command-line interface
src/talent_scout/
  graph.py                   StateGraph, routing, checkpointer, interrupt handling
  state.py  schemas.py       graph state and all Pydantic models
  config.py  llm.py          settings, provider selection and client construction
  gemini.py                  Gemini client with schema trimming
  prompts.py                 every prompt in one place
  nodes/                     intake, clarify, plan_search, fetch_jobs,
                             broaden_search, analyze, brief
  tools/adzuna_tool.py       the @tool the model calls
  clients/adzuna.py          Adzuna HTTP client and request budget
  evidence.py  skills.py     facts, confidence rules, skill normalisation
  activity.py  render.py     search activity trail, JSON and Markdown output
tests/                       offline test suite (see "Running the tests")
samples/                     note on the real sample (withheld pending Adzuna's permission)
docs/                        architecture write-up and demo walkthrough
```
