"""The command-line interface, run end to end with a scripted keyboard, the fake LLM and mocked HTTP.

Nothing here touches the network or needs real credentials: every key below is a made-up value.
"""

import io
import json
import re
import subprocess
import sys
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import anthropic
import httpx
import pytest
from langgraph.types import Command, Interrupt

import cli
from talent_scout.config import Settings
from talent_scout.graph import thread_config
from talent_scout.schemas import HiringRequest, MarketBrief
from tests.fakes import (
    AMBIGUOUS,
    API_ID,
    API_KEY,
    CLEAR,
    DISCIPLINE_Q,
    FIXED_NOW,
    LOCATION_Q,
    FakeLLM,
    assessment,
    broadening,
    build_test_graph,
    clarification,
    plan_draft,
    raw_posting,
    serve_adzuna,
)

ANTHROPIC_KEY = "sk-ant-api03-FAKEFAKEFAKEFAKEFAKEFAKE"
GOOGLE_KEY = "fake-google-api-key-FAKEFAKEFAKE-0123"
ROOT = Path(__file__).resolve().parents[1]
FILE_NAME = re.compile(r"^market-brief-[a-z0-9-]+-20261213-120000(-\d+)?\.(json|md)$")


# ============================================================================ test doubles


class Keyboard:
    """A scripted keyboard. An exception in the script is raised when that prompt is reached."""

    def __init__(self, *script: Any) -> None:
        self._script = deque(script)
        self.prompts: list[str] = []

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if not self._script:
            raise EOFError
        item = self._script.popleft()
        if isinstance(item, BaseException):
            raise item
        return item


class SpyGraph:
    """Wraps a real compiled graph and records every stream() call (input and config)."""

    def __init__(self, graph: Any) -> None:
        self._graph = graph
        self.calls: list[tuple[Any, Any]] = []

    def stream(self, payload: Any, config: Any, **kwargs: Any):
        self.calls.append((payload, config))
        return self._graph.stream(payload, config, **kwargs)

    def get_state(self, config: Any):
        return self._graph.get_state(config)


@dataclass
class Result:
    code: int
    out: str
    err: str
    keyboard: Keyboard
    graph: SpyGraph | None
    closed: list

    @property
    def everything(self) -> str:
        return self.out + self.err


def make_settings(tmp_path: Path, *, credentials: bool = True) -> Settings:
    env = {"OUTPUT_DIR": str(tmp_path / "reports")}
    if credentials:
        # The default provider is Google; the Anthropic key is also set so masking covers every secret.
        env |= {"GOOGLE_API_KEY": GOOGLE_KEY, "ANTHROPIC_API_KEY": ANTHROPIC_KEY, "ADZUNA_APP_ID": API_ID, "ADZUNA_APP_KEY": API_KEY}
    return Settings.from_env(env)


def run_cli(tmp_path, argv, answers=(), *, llm, settings=None, thread_id="run-test-1", **graph_kwargs) -> Result:
    """Run cli.main with a prebuilt graph (fake LLM, mocked Adzuna, fixed clock)."""
    keyboard, out, err, closed = Keyboard(*answers), io.StringIO(), io.StringIO(), []
    built: dict[str, SpyGraph] = {}

    def factory(settings, stack):
        built["graph"] = SpyGraph(build_test_graph(llm, **graph_kwargs))
        stack.callback(closed.append, "closed")  # what the real factory does with the HTTP client
        return built["graph"]

    kwargs = {"thread_id_factory": lambda: thread_id} if thread_id else {}
    code = cli.main(
        argv, input_fn=keyboard, stdout=out, stderr=err, settings=settings or make_settings(tmp_path),
        graph_factory=factory, now=lambda: FIXED_NOW, **kwargs,
    )  # fmt: skip
    return Result(code, out.getvalue(), err.getvalue(), keyboard, built.get("graph"), closed)


def reports(tmp_path, folder="reports") -> list[Path]:
    directory = tmp_path / folder
    return sorted(directory.glob("*")) if directory.exists() else []


def ambiguous_llm(**kwargs):
    kwargs.setdefault("intake", [AMBIGUOUS])
    kwargs.setdefault("clarify", [clarification("Software Engineer", location="Houston")])
    kwargs.setdefault("plan", [plan_draft(country="us")])
    return FakeLLM(**kwargs)


def raising(exc: BaseException):
    def fail(messages):
        raise exc

    return fail


def anthropic_error(kind, status=401):
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    if kind is anthropic.APIConnectionError:
        return kind(message=f"cannot connect with key {ANTHROPIC_KEY}", request=request)
    response = httpx.Response(status, request=request, json={"error": {"message": ANTHROPIC_KEY}})
    return kind(message=f"Error code: {status} - key {ANTHROPIC_KEY}", response=response, body=None)


# ======================================================== 1. a clear request, no clarification


def test_a_clear_request_runs_to_the_end_without_asking_anything(tmp_path, adzuna_echo):
    llm = FakeLLM(intake=[CLEAR], plan=[plan_draft(country="in")])
    r = run_cli(tmp_path, ["Data Analyst, Bangalore"], llm=llm)

    assert r.code == 0
    assert r.keyboard.prompts == []  # nothing to ask
    assert llm.clarify_calls == 0 and llm.intake_calls == 1
    assert "Talent Market Scout" in r.out and "salary figures are NOT analysed" in r.out  # welcome and caveats
    assert "ok  Understood: Data Analyst in Bangalore" in r.out
    assert "Reports saved:" in r.out and r.err == ""
    assert len(reports(tmp_path)) == 2


def test_the_main_stages_are_announced_in_order(tmp_path, adzuna_echo):
    r = run_cli(tmp_path, ["Data Analyst, Bangalore"], llm=FakeLLM(intake=[CLEAR], plan=[plan_draft(country="in")]))
    stages = ["... Reading your request", "... Planning the search", "... Searching Adzuna", "... Analysing the postings", "... Writing the brief"]
    positions = [r.out.index(s) for s in stages]
    assert positions == sorted(positions)
    assert "ok  Planned 1 title variant(s) in Bangalore, Adzuna market IN" in r.out
    assert re.search(r"ok  Fetch attempt 1: \d+ unique relevant posting\(s\) so far", r.out)
    assert re.search(r"ok  Analysed \d+ posting\(s\); counted \d+ top skill\(s\)", r.out) and "ok  Brief written" in r.out


def test_request_words_on_the_command_line_are_joined_and_not_prompted_for(tmp_path, adzuna_echo):
    llm = FakeLLM(intake=[CLEAR], plan=[plan_draft(country="in")])
    r = run_cli(tmp_path, ["Data", "Analyst,", "Bangalore"], llm=llm)
    assert r.code == 0 and r.keyboard.prompts == []
    assert "Data Analyst, Bangalore" in llm.calls[type(CLEAR)][0][-1].content


def test_the_request_is_prompted_for_when_not_given(tmp_path, adzuna_echo):
    llm = FakeLLM(intake=[CLEAR], plan=[plan_draft(country="in")])
    r = run_cli(tmp_path, [], ["Data Analyst, Bangalore"], llm=llm)
    assert r.code == 0 and r.keyboard.prompts == ["Hiring request: "]


# =============================================== 2-3. one and several clarification rounds


def test_an_ambiguous_request_asks_its_questions_and_continues(tmp_path, adzuna_echo, caplog):
    llm = ambiguous_llm()
    with caplog.at_level("WARNING"):
        r = run_cli(tmp_path, ["Engineer, Texas"], ["Software", "Houston"], llm=llm)

    assert r.code == 0
    assert len(r.keyboard.prompts) == 2  # one prompt per question
    assert "I need a little more detail (round 1 of up to 2)." in r.out
    assert f"1. {DISCIPLINE_Q}" in r.out and f"2. {LOCATION_Q}" in r.out
    assert "Role: Engineer" in r.out and "Location: Texas" in r.out and "Seniority: (not specified)" in r.out
    assert "ok  Updated your request: Software Engineer in Houston" in r.out
    assert "Role: Software Engineer in Houston" in r.out  # the summary reflects the answers
    assert (llm.intake_calls, llm.clarify_calls) == (1, 1)
    assert not [rec for rec in caplog.records if "unregistered" in rec.getMessage()]  # checkpointing was clean


def test_several_clarification_rounds_are_supported(tmp_path, adzuna_echo):
    llm = ambiguous_llm(
        clarify=[
            clarification("Engineer", location="Texas", ambiguous=True, follow_ups=["Which industry?"]),
            clarification("Software Engineer", location="Houston"),
        ]
    )
    r = run_cli(tmp_path, ["Engineer, Texas"], ["Software", "Houston", "Fintech"], llm=llm)

    assert r.code == 0 and llm.clarify_calls == 2
    assert len(r.keyboard.prompts) == 3  # two questions, then one follow-up
    assert "(round 1 of up to 2)" in r.out and "(round 2 of up to 2)" in r.out and "1. Which industry?" in r.out
    notes = MarketBrief.model_validate_json(next(p for p in reports(tmp_path) if p.suffix == ".json").read_text(encoding="utf-8")).run_notes
    assert notes.questions_asked == [DISCIPLINE_Q, LOCATION_Q, "Which industry?"]
    assert notes.answers_received == ["Software", "Houston", "Fintech"]


def test_skipped_answers_are_sent_as_empty_strings_in_question_order(tmp_path, adzuna_echo):
    r = run_cli(tmp_path, ["Engineer, Texas"], ["", "Houston"], llm=ambiguous_llm())
    assert r.code == 0
    assert r.graph.calls[1][0].resume == ["", "Houston"]  # aligned with payload["questions"]


def test_no_answers_at_all_is_acknowledged_and_the_run_still_finishes(tmp_path, adzuna_echo):
    llm = ambiguous_llm(clarify=[])  # the clarify model call is skipped when every answer is blank
    r = run_cli(tmp_path, ["Engineer, Texas"], ["", ""], llm=llm)
    assert r.code == 0 and "No answers given; I will continue with my best interpretation." in r.out
    assert llm.clarify_calls == 0
    notes = MarketBrief.model_validate_json(next(p for p in reports(tmp_path) if p.suffix == ".json").read_text(encoding="utf-8")).run_notes
    assert notes.answers_received == ["", ""] and any("stayed ambiguous" in lim for lim in notes.limitations)


def test_no_clarify_skips_questions_and_says_so_in_the_report(tmp_path, adzuna_echo):
    r = run_cli(tmp_path, ["--no-clarify", "Engineer, Texas"], llm=ambiguous_llm(clarify=[]))
    assert r.code == 0 and r.keyboard.prompts == []
    notes = MarketBrief.model_validate_json(next(p for p in reports(tmp_path) if p.suffix == ".json").read_text(encoding="utf-8")).run_notes
    assert any("Clarification is disabled" in lim for lim in notes.limitations)


# ======================================================================= 4. the thread id


def test_every_call_uses_the_same_thread_id_and_the_resume_is_a_command(tmp_path, adzuna_echo):
    r = run_cli(tmp_path, ["Engineer, Texas"], ["Software", "Houston"], llm=ambiguous_llm(), thread_id="run-abc123")

    first_input, first_config = r.graph.calls[0]
    resume_input, resume_config = r.graph.calls[1]
    assert len(r.graph.calls) == 2
    assert first_config == resume_config == thread_config("run-abc123")  # the SAME thread
    assert isinstance(first_input, dict) and first_input["user_request"] == "Engineer, Texas"
    assert first_input["fetch_attempts"] == 0 and first_input["max_clarification_rounds"] == 2  # from new_state()
    assert isinstance(resume_input, Command) and resume_input.resume == ["Software", "Houston"]
    # ... and the finished state lives on that thread
    assert r.graph.get_state(thread_config("run-abc123")).values["market_brief"] is not None


def test_a_model_that_stays_unsure_is_stopped_by_the_agents_round_limit_on_one_thread(tmp_path, adzuna_echo):
    llm = ambiguous_llm(clarify=[
        clarification("Engineer", location="Texas", ambiguous=True, follow_ups=["Q3?"]),
        clarification("Engineer", location="Texas", ambiguous=True, follow_ups=["Q4?"]),
    ])  # fmt: skip
    r = run_cli(tmp_path, ["Engineer, Texas"], ["a", "b", "c"], llm=llm)

    threads = {config["configurable"]["thread_id"] for _, config in r.graph.calls}
    assert threads == {"run-test-1"}
    assert len(r.graph.calls) == 3 and len(r.keyboard.prompts) == 3  # start, then one resume per round: 2 rounds max
    assert r.code == 0 and "Q4?" not in r.out  # a third round is never offered
    notes = MarketBrief.model_validate_json(next(p for p in reports(tmp_path) if p.suffix == ".json").read_text(encoding="utf-8")).run_notes
    assert any("stayed ambiguous after 2 clarification round(s)" in lim for lim in notes.limitations)


def test_each_run_gets_its_own_generated_thread_id(tmp_path, adzuna_echo):
    ids = []
    for index in range(2):
        r = run_cli(tmp_path / f"r{index}", ["Data Analyst, Bangalore"], llm=FakeLLM(intake=[CLEAR], plan=[plan_draft(country="in")]), thread_id=None, settings=make_settings(tmp_path / f"r{index}"))
        ids.append(r.graph.calls[0][1]["configurable"]["thread_id"])
    assert all(re.fullmatch(r"run-[0-9a-f]{12}", i) for i in ids) and ids[0] != ids[1]


# ============================================================ 5-6. the saved reports


def saved(tmp_path):
    files = reports(tmp_path)
    assert [f.suffix for f in files] == [".json", ".md"], files
    return files


def test_the_json_report_is_saved_valid_and_complete(tmp_path, adzuna_echo):
    r = run_cli(tmp_path, ["Engineer, Texas"], ["Software", "Houston"], llm=ambiguous_llm())
    json_path, _ = saved(tmp_path)
    text = json_path.read_text(encoding="utf-8")
    data = json.loads(text)
    brief = MarketBrief.model_validate_json(text)

    assert f"  JSON:     {json_path}" in r.out
    assert brief.request.role == "Software Engineer" and brief.request.location == "Houston"
    assert data["recommendations"]["suggested_salary_band"] is None
    assert data["analysis"]["compensation"]["sample_size"] == 0 and data["analysis"]["compensation"]["median"] is None
    notes = data["run_notes"]  # questions, answers and assumptions are preserved
    assert notes["questions_asked"] == [DISCIPLINE_Q, LOCATION_Q] and notes["answers_received"] == ["Software", "Houston"]
    assert notes["assumptions"] and notes["postings_analysed"] == brief.analysis.demand.postings_analysed > 0


def test_the_markdown_report_is_saved_and_readable(tmp_path, adzuna_echo):
    r = run_cli(tmp_path, ["Engineer, Texas"], ["Software", "Houston"], llm=ambiguous_llm())
    _, md_path = saved(tmp_path)
    md = md_path.read_text(encoding="utf-8")

    assert f"  Markdown: {md_path}" in r.out
    assert md.startswith("# Market brief: Software Engineer in Houston")
    for heading in ("## Summary", "## Key insights", "## Recommendations", "## Hiring outlook", "## Market data", "## Run notes"):
        assert heading in md
    assert "Confidence: **" in md and "Q: Which engineering discipline" in md and "A: Software" in md
    assert "Salary statistics: **unavailable**" in md and "Suggested salary band: **unavailable**" in md


def test_file_names_are_unique_safe_and_never_overwrite(tmp_path, adzuna_echo):
    out_dir = tmp_path / "reports"
    for _ in range(2):
        r = run_cli(tmp_path, ["Data Analyst, Bangalore"], llm=FakeLLM(intake=[CLEAR], plan=[plan_draft(country="in")]))
        assert r.code == 0
    names = [p.name for p in out_dir.iterdir()]
    assert len(names) == 4 and all(FILE_NAME.match(n) for n in names)
    assert "market-brief-data-analyst-bangalore-20261213-120000.json" in names
    assert "market-brief-data-analyst-bangalore-20261213-120000-2.json" in names  # same second: a suffix, not an overwrite


def test_a_role_with_path_characters_cannot_escape_the_output_folder(tmp_path, adzuna_echo):
    llm = FakeLLM(intake=[assessment("../../Nurse/\\Admin", location="Leeds")], plan=[plan_draft(country="gb")])
    r = run_cli(tmp_path, ["whatever"], llm=llm)
    assert r.code == 0
    assert all(p.parent == (tmp_path / "reports") and "/" not in p.name and "\\" not in p.name for p in reports(tmp_path))
    assert not [p for p in tmp_path.iterdir() if p.is_file()]


def test_the_output_directory_can_be_chosen_on_the_command_line(tmp_path, adzuna_echo):
    r = run_cli(tmp_path, ["-o", str(tmp_path / "elsewhere"), "Data Analyst, Bangalore"], llm=FakeLLM(intake=[CLEAR], plan=[plan_draft(country="in")]))
    assert r.code == 0 and len(reports(tmp_path, "elsewhere")) == 2 and reports(tmp_path, "reports") == []


def test_the_summary_states_salary_is_unavailable_and_shows_the_key_numbers(tmp_path, adzuna_echo):
    r = run_cli(tmp_path, ["Data Analyst, Bangalore"], llm=FakeLLM(intake=[CLEAR], plan=[plan_draft(country="in")]))
    assert "Salary: UNAVAILABLE." in r.out and "no salary statistics or band are given" in r.out
    assert re.search(r"Postings analysed: \d+", r.out) and "Top skills: " in r.out and "Top employers: " in r.out
    assert "Hiring outlook: " in r.out and "Findings: " in r.out and re.search(r"limitations: \d+", r.out)
    assert "Salary: 0" not in r.out and "0 GBP" not in r.out


# ================================================================== 7. missing credentials


def test_missing_credentials_are_reported_all_at_once_before_anything_runs(tmp_path):
    keyboard, out, err = Keyboard(), io.StringIO(), io.StringIO()
    code = cli.main(["Data Analyst, Bangalore"], input_fn=keyboard, stdout=out, stderr=err, settings=make_settings(tmp_path, credentials=False))

    assert code == cli.EXIT_CONFIG == 2
    assert "GOOGLE_API_KEY" in err.getvalue() and "ADZUNA_APP_ID" in err.getvalue() and "ADZUNA_APP_KEY" in err.getvalue()
    assert "ANTHROPIC_API_KEY" not in err.getvalue()  # Google is the default provider: Claude's key is not needed
    assert ".env" in err.getvalue() and ".env.example" in err.getvalue()  # tells the user what to do
    assert keyboard.prompts == [] and out.getvalue() == ""  # nothing ran, not even the banner
    assert not (tmp_path / "reports").exists()


def test_only_the_missing_credentials_are_named(tmp_path):
    settings = Settings.from_env({"GOOGLE_API_KEY": GOOGLE_KEY, "OUTPUT_DIR": str(tmp_path)})
    err = io.StringIO()
    code = cli.main(["x"], input_fn=Keyboard(), stdout=io.StringIO(), stderr=err, settings=settings)
    assert code == 2 and "ADZUNA_APP_ID, ADZUNA_APP_KEY" in err.getvalue()  # Adzuna is still required
    assert "GOOGLE_API_KEY" not in err.getvalue() and GOOGLE_KEY not in err.getvalue()


def test_placeholder_values_from_the_example_file_count_as_missing(tmp_path):
    settings = Settings.from_env({"GOOGLE_API_KEY": "your-google-api-key-here", "ADZUNA_APP_ID": "your-adzuna-app-id-here", "ADZUNA_APP_KEY": "your-adzuna-app-key-here"})
    err = io.StringIO()
    assert cli.main(["x"], input_fn=Keyboard(), stdout=io.StringIO(), stderr=err, settings=settings) == 2
    assert "GOOGLE_API_KEY" in err.getvalue()


def test_a_malformed_setting_is_a_configuration_error(monkeypatch, tmp_path):
    monkeypatch.setenv("ADZUNA_COUNTRY", "gbr")  # not a two-letter code
    monkeypatch.setattr(cli, "get_settings", lambda: Settings.from_env({"ADZUNA_COUNTRY": "gbr"}))
    err = io.StringIO()
    assert cli.main(["x"], input_fn=Keyboard(), stdout=io.StringIO(), stderr=err) == 2
    assert "ADZUNA_COUNTRY" in err.getvalue()


# ======================================================================== 8. LLM failures


@pytest.mark.parametrize(
    "exc, message, code",
    [
        (anthropic_error(anthropic.AuthenticationError, 401), "Anthropic rejected the API key.", 1),
        (anthropic_error(anthropic.RateLimitError, 429), "Anthropic is rate limiting this key.", 1),
        (anthropic_error(anthropic.APIConnectionError), "Could not reach the Anthropic API.", 1),
        (anthropic_error(anthropic.NotFoundError, 404), "Anthropic does not know the configured model.", 1),
        (anthropic_error(anthropic.InternalServerError, 500), "The Anthropic API returned an error.", 1),
        (RuntimeError("model blew up"), "The run failed unexpectedly (RuntimeError): model blew up", 1),
    ],
    ids=["auth", "rate-limit", "connection", "model-missing", "server", "unexpected"],
)
def test_llm_failures_give_a_clear_message_and_no_report(tmp_path, exc, message, code):
    r = run_cli(tmp_path, ["Data Analyst, Bangalore"], llm=FakeLLM(intake=[raising(exc)]))
    assert r.code == code
    assert message in r.err and "No report was written." in r.out
    assert reports(tmp_path) == [] and "Reports saved" not in r.out
    assert ANTHROPIC_KEY not in r.everything  # not even when the library's message contains it
    assert r.closed == ["closed"]  # resources were released


def test_a_failure_later_in_the_run_is_reported_the_same_way(tmp_path, adzuna_echo):
    llm = FakeLLM(intake=[CLEAR], plan=[raising(anthropic_error(anthropic.RateLimitError, 429))])
    r = run_cli(tmp_path, ["Data Analyst, Bangalore"], llm=llm)
    assert r.code == 1 and "rate limiting" in r.err and reports(tmp_path) == []
    assert "ok  Understood: Data Analyst in Bangalore" in r.out  # what finished before the failure was shown


def test_a_run_whose_searches_all_failed_is_not_reported_as_a_success(tmp_path, respx_mock):
    respx_mock.get(host="api.adzuna.com").mock(return_value=httpx.Response(500, text=f"down app_key={API_KEY}"))
    llm = FakeLLM(intake=[CLEAR], plan=[plan_draft(country="in")], broaden=[broadening(["Reporting Analyst"]), broadening(["Insights Analyst"])])
    r = run_cli(tmp_path, ["Data Analyst, Bangalore"], llm=llm)

    assert r.code == 1
    assert "No postings could be retrieved because the search failed." in r.err
    assert "Adzuna search for 'Data Analyst'" in r.err and "No report was written." in r.out
    assert reports(tmp_path) == [] and "Reports saved" not in r.out  # no empty "successful" report
    assert API_KEY not in r.everything


def test_an_honest_no_postings_result_is_saved_with_a_warning(tmp_path, respx_mock):
    serve_adzuna(respx_mock, {})  # Adzuna answers fine but has nothing
    llm = FakeLLM(intake=[CLEAR], plan=[plan_draft(country="in")], broaden=[broadening(["Reporting Analyst"]), broadening(["Insights Analyst"])])
    r = run_cli(tmp_path, ["Data Analyst, Bangalore"], llm=llm)

    assert r.code == 0 and "No relevant postings were found" in r.err and "Postings analysed: 0" in r.out
    brief = MarketBrief.model_validate_json(saved(tmp_path)[0].read_text(encoding="utf-8"))
    assert brief.insights == [] and brief.hiring_outlook is None


def test_a_request_with_no_identifiable_role_fails_without_a_report(tmp_path):
    llm = FakeLLM(intake=[assessment(None, specific=False)])
    r = run_cli(tmp_path, ["hire someone"], [""], llm=llm)
    assert r.code == 1 and "The run finished without producing a brief." in r.err
    assert "Could not identify the role to search for." in r.err and reports(tmp_path) == []


# ============================================================ 9. report-writing failures


def test_a_report_that_cannot_be_written_is_not_called_a_success(tmp_path, adzuna_echo):
    blocker = tmp_path / "blocked"
    blocker.write_text("this is a file, not a folder")
    r = run_cli(tmp_path, ["-o", str(blocker / "reports"), "Data Analyst, Bangalore"], llm=FakeLLM(intake=[CLEAR], plan=[plan_draft(country="in")]))

    assert r.code == 1
    assert "the report could not be saved" in r.err and "Check that" in r.err and "-o" in r.err
    assert "The results below were NOT saved:" in r.out and "Summary" in r.out  # the work is shown, not lost
    assert "Reports saved:" not in r.out and "JSON:" not in r.out


def test_a_write_error_midway_is_reported_with_its_reason(tmp_path, adzuna_echo, monkeypatch):
    def deny(*args, **kwargs):
        raise PermissionError("denied by the operating system")

    monkeypatch.setattr(cli, "save_brief", deny)
    r = run_cli(tmp_path, ["Data Analyst, Bangalore"], llm=FakeLLM(intake=[CLEAR], plan=[plan_draft(country="in")]))
    assert r.code == 1 and "denied by the operating system" in r.err and "Reports saved:" not in r.out


# ================================================================ 10. keyboard interruption


def test_ctrl_c_while_answering_stops_cleanly_and_writes_nothing(tmp_path, adzuna_echo):
    r = run_cli(tmp_path, ["Engineer, Texas"], [KeyboardInterrupt()], llm=ambiguous_llm())
    assert r.code == cli.EXIT_INTERRUPTED == 130
    assert "Interrupted. No report was written." in r.out and r.err == ""  # not an error message, not a traceback
    assert reports(tmp_path) == [] and r.closed == ["closed"]


def test_ctrl_c_at_the_request_prompt_also_stops_cleanly(tmp_path):
    r = run_cli(tmp_path, [], [KeyboardInterrupt()], llm=FakeLLM())
    assert r.code == 130 and "Interrupted." in r.out and reports(tmp_path) == []


def test_ctrl_c_in_the_middle_of_the_agents_work(tmp_path, adzuna_echo):
    r = run_cli(tmp_path, ["Data Analyst, Bangalore"], llm=FakeLLM(intake=[CLEAR], plan=[raising(KeyboardInterrupt())]))
    assert r.code == 130 and "Interrupted. No report was written." in r.out and reports(tmp_path) == [] and r.closed == ["closed"]


def test_input_that_ends_early_is_reported_not_swallowed(tmp_path, adzuna_echo):
    r = run_cli(tmp_path, ["Engineer, Texas"], [], llm=ambiguous_llm())  # stdin closed at the first question
    assert r.code == 1 and "Input ended before the run finished" in r.err and reports(tmp_path) == []


# ===================================================================== 11. empty input


def test_an_empty_request_is_asked_for_again(tmp_path, adzuna_echo):
    r = run_cli(tmp_path, [], ["", "   ", "Data Analyst, Bangalore"], llm=FakeLLM(intake=[CLEAR], plan=[plan_draft(country="in")]))
    assert r.code == 0 and len(r.keyboard.prompts) == 3
    assert r.out.count("Please type the role you want to hire for.") == 2 and "(1 more try)" in r.out


def test_giving_up_on_an_empty_request_is_a_usage_error(tmp_path):
    r = run_cli(tmp_path, [], ["", "", ""], llm=FakeLLM())
    assert r.code == 2 and "No hiring request was given." in r.err and 'Data Analyst, Bangalore' in r.err
    assert len(r.keyboard.prompts) == cli.MAX_REQUEST_ATTEMPTS and reports(tmp_path) == []


def test_blank_words_on_the_command_line_fall_back_to_prompting(tmp_path, adzuna_echo):
    r = run_cli(tmp_path, ["   "], ["Data Analyst, Bangalore"], llm=FakeLLM(intake=[CLEAR], plan=[plan_draft(country="in")]))
    assert r.code == 0 and "The hiring request on the command line was empty." in r.err


def test_closed_input_at_the_request_prompt_is_not_an_endless_loop(tmp_path):
    r = run_cli(tmp_path, [], [], llm=FakeLLM())
    assert r.code == 1 and "Input ended" in r.err


# ===================================================== 12. credentials are never exposed


def test_a_successful_run_never_prints_or_saves_a_credential(tmp_path, adzuna_echo):
    r = run_cli(tmp_path, ["Engineer, Texas"], ["Software", "Houston"], llm=ambiguous_llm())
    assert r.code == 0
    blob = r.everything + "".join(p.read_text(encoding="utf-8") for p in reports(tmp_path))
    for secret in (GOOGLE_KEY, ANTHROPIC_KEY, API_KEY, API_ID):
        assert secret not in blob


def test_secrets_inside_error_text_are_masked_even_with_a_traceback(tmp_path, adzuna_echo):
    hostile = RuntimeError(f"401 from https://x.example/?app_id={API_ID}&app_key={API_KEY} using {ANTHROPIC_KEY} and {GOOGLE_KEY}")
    r = run_cli(tmp_path, ["--debug", "Data Analyst, Bangalore"], llm=FakeLLM(intake=[raising(hostile)]))
    assert r.code == 1 and "Traceback" in r.err  # --debug shows the traceback...
    for secret in (GOOGLE_KEY, ANTHROPIC_KEY, API_KEY, API_ID):
        assert secret not in r.everything  # ...with every secret masked
    assert "***" in r.err


def test_a_secret_the_user_typed_into_an_answer_is_not_echoed_back_in_errors(tmp_path):
    llm = ambiguous_llm(clarify=[raising(RuntimeError(f"bad input {ANTHROPIC_KEY}"))])
    r = run_cli(tmp_path, ["Engineer, Texas"], ["Software", "Houston"], llm=llm)
    assert r.code == 1 and ANTHROPIC_KEY not in r.everything


def test_the_console_masks_exact_values_and_credential_shapes():
    console = cli.Console(io.StringIO(), io.StringIO(), secrets=["hunter2-secret", "ab"])  # too-short secrets are ignored
    assert console.clean("pw hunter2-secret and ab") == "pw *** and ab"
    assert console.clean("https://x?app_id=1&app_key=2") == "https://x?app_id=***&app_key=***"
    assert console.clean("sk-ant-api03-ABCDEFGHIJKL") == "***"
    assert console.clean("plain text, 62% done") == "plain text, 62% done"


def test_settings_secrets_lists_every_secret_without_printing_them(tmp_path):
    assert set(cli.settings_secrets(make_settings(tmp_path))) == {GOOGLE_KEY, ANTHROPIC_KEY, API_ID, API_KEY}
    assert cli.settings_secrets(make_settings(tmp_path, credentials=False)) == [] and cli.settings_secrets(None) == []


# ================================================= the real wiring, and resource clean-up


@pytest.fixture
def real_wiring(monkeypatch, tmp_path):
    """Run the CLI's real graph factory (not an injected one), with the model faked and HTTP mocked."""
    clients = []
    original = cli.AdzunaClient.from_settings.__func__

    def remember(cls, settings, **kwargs):
        client = original(cls, settings, **kwargs)
        clients.append(client)
        return client

    monkeypatch.setattr(cli.AdzunaClient, "from_settings", classmethod(remember))

    def run(llm, argv, answers=(), settings=None):
        monkeypatch.setattr(cli, "build_chat_model", lambda settings: llm)
        out, err = io.StringIO(), io.StringIO()
        code = cli.main(argv, input_fn=Keyboard(*answers), stdout=out, stderr=err, settings=settings or make_settings(tmp_path), now=lambda: FIXED_NOW)
        return code, out.getvalue(), err.getvalue()

    return run, clients


def fresh_postings(count=12):
    stamp = datetime.now(timezone.utc).isoformat()
    return [raw_posting(f"r{i}", "Data Analyst", created=stamp) for i in range(count)]


def test_the_real_factory_runs_the_whole_agent_and_closes_its_http_client(real_wiring, respx_mock, tmp_path):
    run, clients = real_wiring
    serve_adzuna(respx_mock, {"Data Analyst": fresh_postings()})
    code, out, err = run(FakeLLM(intake=[CLEAR], plan=[plan_draft(country="in")]), ["Data Analyst, Bangalore"])

    assert code == 0 and "Reports saved:" in out and err == ""
    assert len(clients) == 1 and clients[0]._http.is_closed  # the CLI owned the client and closed it
    assert len(reports(tmp_path)) == 2


def test_the_client_is_closed_when_the_run_fails(real_wiring, respx_mock):
    run, clients = real_wiring
    serve_adzuna(respx_mock, {})
    code, _, err = run(FakeLLM(intake=[CLEAR], plan=[raising(RuntimeError("boom"))]), ["Data Analyst, Bangalore"])
    assert code == 1 and "boom" in err and clients[0]._http.is_closed


def test_the_client_is_closed_on_ctrl_c(real_wiring, respx_mock):
    run, clients = real_wiring
    serve_adzuna(respx_mock, {})
    code, out, _ = run(ambiguous_llm(), ["Engineer, Texas"], [KeyboardInterrupt()])
    assert code == 130 and "Interrupted." in out and clients[0]._http.is_closed


def test_the_real_factory_checks_credentials_before_building_anything(real_wiring, tmp_path):
    run, clients = real_wiring
    code, out, err = run(FakeLLM(), ["x"], settings=make_settings(tmp_path, credentials=False))
    assert code == 2 and clients == [] and out == "" and "GOOGLE_API_KEY" in err  # nothing was created


# =========================================== how the CLI treats a graph it cannot understand


class ScriptedGraph:
    """A graph stand-in that replays canned stream chunks."""

    def __init__(self, calls, final_state=None):
        self._calls, self._final, self.seen = deque(calls), final_state or {}, []

    def stream(self, payload, config, **kwargs):
        self.seen.append((payload, config))
        yield from self._calls.popleft() if self._calls else []

    def get_state(self, config):
        return SimpleNamespace(values=self._final)


def pause(payload):
    return [("updates", {"__interrupt__": (Interrupt(value=payload),)})]


def run_scripted(tmp_path, graph, answers=()):
    out, err, keyboard = io.StringIO(), io.StringIO(), Keyboard(*answers)
    code = cli.main(["x"], input_fn=keyboard, stdout=out, stderr=err, settings=make_settings(tmp_path), graph_factory=lambda s, stack: graph)
    return code, out.getvalue(), err.getvalue(), keyboard


def test_a_pause_the_cli_does_not_understand_stops_instead_of_guessing(tmp_path):
    code, _, err, keyboard = run_scripted(tmp_path, ScriptedGraph([pause({"type": "approval", "questions": ["ok?"]})]))
    assert code == 1 and "does not understand" in err and keyboard.prompts == []  # no answer was invented


def test_a_pause_without_questions_is_refused(tmp_path):
    code, _, err, _ = run_scripted(tmp_path, ScriptedGraph([pause({"type": "clarification", "questions": []})]))
    assert code == 1 and "does not understand" in err


def test_an_agent_that_never_stops_asking_is_cut_off(tmp_path):
    forever = {"type": "clarification", "round": 1, "max_rounds": 2, "questions": ["Again?"], "current_interpretation": None}
    graph = ScriptedGraph([pause(forever)] * 100)
    code, _, err, keyboard = run_scripted(tmp_path, graph, answers=["a"] * 100)
    assert code == 1 and f"kept asking questions after {cli.MAX_RESUMES} answers" in err
    assert len(graph.seen) == cli.MAX_RESUMES + 1 and len(keyboard.prompts) == cli.MAX_RESUMES


def test_a_finished_graph_without_a_brief_is_a_failure_with_its_errors_shown(tmp_path):
    graph = ScriptedGraph([[]], final_state={"errors": ["Could not identify the role to search for.", "second problem"]})
    code, out, err, _ = run_scripted(tmp_path, graph)
    assert code == 1 and "finished without producing a brief" in err and "second problem" in err
    assert "No report was written." in out and reports(tmp_path) == []


def test_many_recorded_errors_are_summarised(tmp_path):
    graph = ScriptedGraph([[]], final_state={"errors": [f"problem {i}" for i in range(8)]})
    _, _, err, _ = run_scripted(tmp_path, graph)
    assert "problem 4" in err and "problem 5" not in err and "... and 3 more" in err


# ================================================================== small pure helpers


def test_describe_update_summarises_each_stage():
    from tests.fakes import make_plan

    request = SimpleNamespace(role="Nurse", location="Leeds")
    assert cli.describe_update("intake", {"hiring_request": request, "clarification_questions": []}) == "Understood: Nurse in Leeds"
    assert cli.describe_update("intake", {"hiring_request": request, "clarification_questions": ["q"]}) == "Understood: Nurse in Leeds (1 question(s) to ask)"
    assert cli.describe_update("intake", {"clarification_questions": ["q"]}) == "Could not tell which role you mean"
    assert cli.describe_update("clarify", {"hiring_request": SimpleNamespace(role="Nurse", location=None)}) == "Updated your request: Nurse"
    assert cli.describe_update("plan_search", {"search_plan": make_plan()}) == "Planned 1 title variant(s) in Bangalore, Adzuna market IN"
    assert cli.describe_update("fetch_jobs", {"fetch_attempts": 2, "postings": [1, 2, 3]}) == "Fetch attempt 2: 3 unique relevant posting(s) so far"
    assert "location unchanged" in cli.describe_update("broaden_search", {})
    assert cli.describe_update("unknown_stage", {}) is None and cli.describe_update("plan_search", {}) is None


def test_report_stem_keeps_the_timestamp_even_for_long_names():
    from tests.test_schemas import make_brief

    brief = make_brief().model_copy(update={"request": HiringRequest(role="A" * 90, location="B" * 90)})
    stem = cli.report_stem(brief, FIXED_NOW)
    assert stem.endswith("-20261213-120000") and len(stem) <= 60


def test_run_failed_distinguishes_an_empty_result_from_a_failed_search():
    brief = object()
    assert cli.run_failed({}) == "The run finished without producing a brief."
    assert cli.run_failed({"market_brief": brief, "postings": [], "errors": ["x"]}) == "No postings could be retrieved because the search failed."
    assert cli.run_failed({"market_brief": brief, "postings": [], "errors": []}) is None  # honestly nothing found
    assert cli.run_failed({"market_brief": brief, "postings": [1], "errors": ["partial"]}) is None  # some data, some problems


def test_running_the_file_directly_shows_help_without_loading_settings_or_the_network():
    result = subprocess.run([sys.executable, "cli.py", "--help"], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0
    assert "--output-dir" in result.stdout and "--no-clarify" in result.stdout and "Data Analyst, Bangalore" in result.stdout
