# Samples

**This public repository does not include a real sample report.**

A real, complete run of the agent was made against the live Gemini and Adzuna APIs, and its JSON and Markdown reports exist. They are **kept locally by the author and are not published here**. They contain material derived from the Adzuna API (vacancy counts, employer names, job IDs and aggregated market analysis), and Adzuna's API terms, as understood by the project owner, require written agreement before such analysis is published. That permission has not yet been obtained.

Nothing in this folder is a substitute for that report. In particular, no synthetic or invented report is offered here as if it were live output.

## What you can do instead

- **Produce your own sample.** Run the CLI with your own Gemini and Adzuna keys (see the main [README](../README.md)). Reports are written to `outputs/`, which is gitignored. Your use of Adzuna data is governed by your own agreement with Adzuna.
- **See the report format without live data.** The report structure is defined in `src/talent_scout/schemas.py` and rendered by `src/talent_scout/render.py`, and the tests in `tests/test_render.py` and `tests/test_search_activity.py` build reports from clearly synthetic fixtures and show the exact Markdown and JSON produced. Those fixtures are test data, not Adzuna output.

## If permission is obtained later

Add the real report and a `metadata.json` under `samples/clear_request/`, remove the local exclusion, and delete the "not tracked by git" test in `tests/test_samples.py` (it exists to stop the withheld sample from being committed by accident). That file already checks such a folder for integrity (hashes, schema validity, regenerated Markdown, credential patterns) whenever it is present, and skips those checks when it is not.
