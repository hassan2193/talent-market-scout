# Talent Market Scout: architecture write-up

## Architecture

A single LangGraph `StateGraph` over a typed state, driven by a thin CLI. The guiding rule is **the model proposes, code decides**: the model interprets requests, proposes searches and words findings, while plain tested Python owns routing, limits, de-duplication, every number and every confidence label. Gemini (`gemini-3.8-flash`) is the default model behind a provider switch; Adzuna is the only data source, reached by the model only through a LangChain `@tool`.

## Graph state and nodes

`ScoutState` is a `TypedDict`; only `user_request` exists at the start and nodes return partial updates. Lists that several nodes append to (`assumptions`, `limitations`, `errors`, `search_log`) use `operator.add` reducers, so a later node cannot overwrite an earlier note.

`START → intake → [clarify]* → plan_search → fetch_jobs → (analyze | broaden_search → fetch_jobs) → analyze → brief → END`

Conditional edges are small pure functions; each node is described in the README.

## Human-in-the-loop workflow

`clarify` builds its question payload without side effects, then calls `interrupt()`. The CLI shows the questions, collects answers and resumes the **same `thread_id`** with `Command(resume=...)`; LangGraph re-runs the node from the top and `interrupt()` returns the answers. Rounds are capped at 2 (node and router); at the cap the run continues and records the ambiguity as a limitation. The checkpointer is in memory, so a paused run does not survive a process exit.

## Tool calling

`fetch_jobs` binds the search tool with `bind_tools()` and **no forced tool choice**. It reads the real `AIMessage.tool_calls`, validates each call *before* running it (known tool, valid arguments, location and country exactly as planned, a query built from a planned title, not a repeat), executes it through the tool, and re-validates results into `JobPosting`. No tool call means no search and a recorded error: postings are never taken from the model's text.

## Search broadening and retries

Fewer than 10 unique relevant postings triggers `broaden_search`: more titles and keywords and one page deeper, never a wider location. Limits: at most **3 fetch attempts**, 6 tool calls per attempt, and a hard budget of **8 Adzuna HTTP requests per run**, reserved under a lock immediately before every attempt, so retries and failures count. When the budget is spent, searching stops and analysis proceeds on what was collected, with a limitation in the report. Gemini calls use a 180 s timeout and at most 3 attempts.

## Analysis and structured output

Every model call except tool calling uses `with_structured_output(method="json_schema")`; a `GeminiChat` subclass trims schemas to the keywords Gemini documents, and Pydantic still enforces the dropped constraints on the reply. `analyze` computes demand, recency, employers and skill frequencies in code; the model only lists skills per posting, in batches of 30. `brief` turns the numbers into facts carrying posting IDs. The model chooses and words them, code attaches evidence and confidence (High needs 20 supporting and 30 analysed postings), and any figure in prose that is not in the data is replaced by the computed statement. Salary is withheld because Adzuna does not document currency or period.

## Failure modes

Recorded, not hidden: malformed, duplicate, irrelevant and out-of-date results (counted per search in the Search activity table); a failed or budget-blocked search; no valid tool call; a failed skill batch (confidence drops a level); an unusable brief draft (a brief is built from computed statements instead); a bad key (explained without printing it).

## Limitations and future improvements

The **only live run** was a small one (a request budget of 4), needed no clarification and did no broadening. Pause and resume, broadening, retries and the Anthropic provider are verified by the offline test suite (mocked HTTP, fake models; latest verified run: 918 passed locally, and 905 passed with 10 skipped in a fresh public clone that lacks the private local-only samples), not live. Other limits: one source and market; title-based relevance; ID and URL de-duplication only; skills read from truncated snippets; no salary analysis; in-memory checkpoints; runs take minutes. Next: a persistent checkpointer, a second source, full-text skills, a documented salary basis, a live broadening test, and an evaluation set of hand-labelled postings.
