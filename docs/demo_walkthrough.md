# Demo walkthrough: screen-recording script (about 2 minutes 40 seconds)

A natural script for a 2 to 3 minute recording. **Say** is what to speak (396 words, about 2 minutes 40 seconds at a relaxed 150 words per minute); **Show** is what is on screen. Wording is a guide: say it your own way.

## Before you record

- **A live run uses your API quota and takes about three minutes** (the one run so far took 175 s). It makes several Gemini calls and up to 8 Adzuna requests. For the recording you can cap Adzuna with `ADZUNA_MAX_REQUESTS=2` in `.env`, then set it back.
- **Never show `.env` on screen.** Open `.env.example` instead. Keep the terminal font large and clear the screen first.
- **Licensing: a recording that shows Adzuna-derived results publishes them.** Employer names, job IDs, vacancy counts and a generated report all count. Adzuna's terms, as understood by the project owner, require written permission for commercial analysis including aggregated counts, and that permission has not been obtained. Keep any recording that shows real results **private** (review copies only) until it is, and never show or share the withheld local sample report.
- **Pick one of two takes:**
  - **Take A, live (private use only):** run the commands below for real, start the run before you begin speaking, and speed up the waiting in editing (or cut straight to the finished report).
  - **Take B, no API use (safe to share publicly):** skip the live run. Demonstrate pause and resume with the offline tests (the 0:55 scene below), and for the analysis and report scenes show the code (`schemas.py`, `render.py`) and the passing `tests/test_render.py` and `tests/test_search_activity.py`, whose fixtures are synthetic. Say clearly in the voice-over that this part comes from the test suite, not from live data.
- Have these open: the README (diagram section), `src/talent_scout/graph.py`, `src/talent_scout/tools/adzuna_tool.py`, a terminal in the project folder with the virtual environment active.

## Script

### 0:00 to 0:20 Introduction

**Show:** the top of `README.md`.

**Say:** "This is Talent Market Scout, a human-in-the-loop agent that researches a hiring market. You give it a role, like 'Data Analyst, Bangalore'. It asks questions if the request is vague, pulls real job postings from Adzuna, and writes an evidence-backed brief. It's built with LangGraph and LangChain, and runs on Gemini."

### 0:20 to 0:55 Architecture and graph nodes

**Show:** the Mermaid diagram in the README, then `build_graph` in `graph.py`.

**Say:** "The workflow is a LangGraph state graph. Intake interprets the request. If it's ambiguous, we go to clarify, which pauses the graph and waits for a person. Then plan_search builds a bounded search plan, and fetch_jobs lets the model call the Adzuna tool. If we find too few relevant postings, broaden_search widens the titles, never the location, and tries again, up to three attempts. Then analyze computes the numbers, and brief writes the report. The rule throughout is: the model proposes, code decides. Every number comes from Python."

### 0:55 to 1:25 Clarification pause and resume

**Show (Take A):** in the terminal, run:

```powershell
python cli.py "Engineer, Texas"
```

Let the questions appear. Answer them (for example a discipline and a city). The model writes the questions, so the exact wording will vary, and whether it asks at all is its judgement: this has been exercised in tests with fake models, not in a live run. If it decides the request is clear enough and does not ask, retry once with a vaguer request, or use Take B.

**Show (Take B, no API use):** run the offline tests that exercise the pause:

```powershell
python -m pytest tests/test_graph.py -q -W error -k "pauses or resuming or same_thread"
```

**Say:** "A vague request like 'Engineer, Texas' pauses the graph. Under the hood the clarify node calls LangGraph's interrupt. The CLI shows the questions, takes my answers, and resumes the same thread with a resume command. The request is updated, and the run carries on. Clarification is capped at two rounds, so it can't loop forever."

### 1:25 to 1:55 Adzuna tool calling

**Show:** `tools/adzuna_tool.py` briefly, then the CLI progress lines ("Searching Adzuna") from the run.

**Say:** "The model chooses the searches by making real tool calls. Before anything runs, code validates each call: the location is exactly what was planned, the query comes from a planned title, and repeats are skipped. There's also a hard budget of eight Adzuna requests per run, counting retries and failures, because the API keys are limited. If the budget runs out, the agent stops searching and analyses what it has, and says so in the report."

### 1:55 to 2:25 Market analysis

**Show:** (Take A, private) the finished Markdown report: key insights with the Confidence labels and evidence IDs, then the Compensation section. (Take B) the confidence rules in `evidence.py` and the Compensation rendering in `render.py`.

**Say:** "Analysis happens in code. The model only reads postings in batches to list the skills they mention. Each finding carries a confidence label from explicit rules, so a small sample can never be rated High, and it lists the posting IDs behind it. If the model writes a figure that isn't in the data, that sentence is replaced by the computed one. And salary is deliberately unavailable, because Adzuna doesn't say which currency or period its figures use."

### 2:25 to 2:50 Generated reports and close

**Show:** (Take A, private) the `outputs` folder with the JSON and Markdown files, then the Search activity table at the bottom of the new report. (Take B) the rendered Search activity table in the `tests/test_search_activity.py` fixtures, or `render.py`, and the green test run.

**Say:** "Each run saves a JSON file and a Markdown file. Reports include a Search activity table: every search, how many results came back, how many were duplicates or irrelevant, and how many requests it used. The whole thing is covered by an offline test suite. Thanks for watching."

## If something goes wrong on camera

- **A configuration error** (exit code 2) names the missing setting without printing any key. Fix `.env` and start the take again; do not read keys aloud.
- **A slow Gemini call** is normal (thinking can take a minute). Keep talking over the architecture, or cut in editing.
- **A rate-limit message** may mean a quota is used up. Wait a minute, or switch to Take B.

## What this recording does not show

Honest framing for the voice-over if asked: the single live run so far was a small one (a request budget of 4), needed no clarification and did no broadening. The pause and resume flow, broadening and the retry paths are verified by the offline test suite, not by a live run.
