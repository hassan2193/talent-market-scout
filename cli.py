"""Talent Market Scout: the command-line interface.

Run it from the project folder:

    python cli.py                                   # asks for the hiring request
    python cli.py "Data Analyst, Bangalore"         # request on the command line
    python cli.py "Engineer, Texas" -o my-reports   # choose where reports go

The CLI only drives the existing LangGraph agent. It does three things the graph cannot do
for itself:

  * talks to the person: asks for the request, shows clarification questions, collects answers;
  * resumes the paused graph with ``Command(resume=...)`` on the SAME thread_id each time;
  * turns the finished state into saved reports, and into honest exit codes.

Exit codes: 0 done, 1 the run failed, 2 configuration or usage problem, 130 interrupted.
"""

import argparse
import sys
import traceback
import uuid
from collections.abc import Callable, Iterable, Mapping
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from typing import Any, TextIO

from langgraph.types import Command

from talent_scout.clients.adzuna import AdzunaClient
from talent_scout.config import ConfigError, Settings, get_settings
from talent_scout.graph import build_graph, thread_config
from talent_scout.llm import build_chat_model
from talent_scout.render import default_stem, save_brief, scrub, slugify
from talent_scout.schemas import MarketBrief
from talent_scout.state import ScoutState, new_state

EXIT_OK, EXIT_FAILED, EXIT_CONFIG, EXIT_INTERRUPTED = 0, 1, 2, 130
MAX_REQUEST_ATTEMPTS = 3  # how many times an empty request is re-asked
MAX_RESUMES = 20  # safety net: the agent caps clarification at a few rounds, this guards the loop itself
SUMMARY_SKILLS, SUMMARY_EMPLOYERS = 5, 3

GraphFactory = Callable[[Settings, ExitStack], Any]
InputFn = Callable[[str], str]

WELCOME = """\
Talent Market Scout
-------------------
Describe a role you want to hire for, for example "Data Analyst, Bangalore".

The agent will:
  1. understand your request (and ask a question or two if it is too vague),
  2. search real job postings on Adzuna,
  3. analyse demand, employers and the skills postings ask for,
  4. write a market brief as JSON and Markdown.

Notes: salary figures are NOT analysed (Adzuna does not say what currency or pay period
they use), and postings show employer hiring demand, not how many candidates exist.
Press Ctrl+C at any time to stop."""

# What each stage is called while it works.
STAGE_LABELS = {
    "intake": "Reading your request",
    "clarify": "Applying your answers",
    "plan_search": "Planning the search",
    "fetch_jobs": "Searching Adzuna",
    "broaden_search": "Broadening the search",
    "analyze": "Analysing the postings",
    "brief": "Writing the brief",
}


# ------------------------------------------------------------------------------ console


class Console:
    """All output goes through here, so nothing secret can be printed by accident."""

    def __init__(self, out: TextIO, err: TextIO, secrets: Iterable[str] = ()) -> None:
        self._out, self._err = out, err
        self._secrets = sorted({s for s in secrets if s and len(s) >= 4}, key=len, reverse=True)

    def clean(self, text: object) -> str:
        """Mask the exact configured secret values, then anything shaped like a credential."""
        result = str(text)
        for secret in self._secrets:
            result = result.replace(secret, "***")
        return scrub(result)

    def say(self, text: object = "") -> None:
        print(self.clean(text), file=self._out)

    def warn(self, text: object) -> None:
        print(f"Warning: {self.clean(text)}", file=self._err)

    def error(self, text: object, *, hint: str | None = None) -> None:
        print(f"Error: {self.clean(text)}", file=self._err)
        if hint:
            print(f"  {self.clean(hint)}", file=self._err)


def settings_secrets(settings: Settings | None) -> list[str]:
    """Every secret value held in the settings (never printed, only masked)."""
    if settings is None:
        return []
    values = [settings.adzuna_app_id]
    for secret in (settings.google_api_key, settings.anthropic_api_key, settings.adzuna_app_key):
        values.append(secret.get_secret_value() if secret is not None else None)
    return [v for v in values if v]


# ------------------------------------------------------------------------------ arguments


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="cli.py",
        description="Research the hiring market for a role using real job postings and a language "
        "model (Google Gemini by default; set LLM_PROVIDER=anthropic for Claude).",
    )
    parser.add_argument("request", nargs="*", help="the hiring request, e.g. Data Analyst, Bangalore (asked for if omitted)")
    parser.add_argument("-o", "--output-dir", type=Path, help="where to save the reports (default: OUTPUT_DIR from the settings)")
    parser.add_argument("--no-clarify", action="store_true", help="never ask clarification questions; use the best interpretation")
    parser.add_argument("--debug", action="store_true", help="print a traceback when something goes wrong")
    return parser.parse_args(argv)


# ----------------------------------------------------------------------------- the graph


def default_graph_factory(settings: Settings, stack: ExitStack) -> Any:
    """Build the real graph. The Adzuna HTTP client is created here, so the CLI owns it and
    registers its close on the stack, which closes it however the run ends."""
    client = AdzunaClient.from_settings(settings)
    stack.callback(client.close)
    return build_graph(build_chat_model(settings), search_client=client, settings=settings)


# ------------------------------------------------------------------------------ progress


def _place(request: Any) -> str:
    return f"{request.role} in {request.location}" if request.location else request.role


def describe_update(node: str, update: Mapping[str, Any]) -> str | None:
    """One line saying what a stage just did, built from what it returned (None = say nothing)."""
    request = update.get("hiring_request")
    if node == "intake":
        questions = update.get("clarification_questions") or []
        if request is None:
            return "Could not tell which role you mean" if questions else "No usable request found"
        suffix = f" ({len(questions)} question(s) to ask)" if questions else ""
        return f"Understood: {_place(request)}{suffix}"
    if node == "clarify":
        return f"Updated your request: {_place(request)}" if request else "Applied your answers"
    if node == "plan_search":
        plan = update.get("search_plan")
        if not plan:
            return None
        where = f" in {plan['where']}" if "where" in plan else ""
        return f"Planned {len(plan['title_variants'])} title variant(s){where}, Adzuna market {plan['country'].upper()}"
    if node == "fetch_jobs":
        attempt, found = update.get("fetch_attempts", "?"), len(update.get("postings", []))
        return f"Fetch attempt {attempt}: {found} unique relevant posting(s) so far"
    if node == "broaden_search":
        return "Too few postings; widened the search terms (location unchanged)"
    if node == "analyze":
        analysis = update.get("market_analysis")
        if analysis is None:
            return None
        return f"Analysed {analysis.demand.postings_analysed} posting(s); counted {len(analysis.top_skills)} top skill(s)"
    if node == "brief":
        return "Brief written" if update.get("market_brief") else None
    return None


# ------------------------------------------------------------------------------ prompts


def ask_request(args: argparse.Namespace, input_fn: InputFn, console: Console) -> str | None:
    """The hiring request from the command line, or asked for. An empty answer is asked again."""
    given = " ".join(args.request).strip()
    if given:
        return given
    if args.request:  # words were passed but they were all blank
        console.warn("The hiring request on the command line was empty.")
    for attempt in range(MAX_REQUEST_ATTEMPTS):
        text = input_fn("Hiring request: ").strip()
        if text:
            return text
        left = MAX_REQUEST_ATTEMPTS - attempt - 1
        console.say("Please type the role you want to hire for." + (f" ({left} more tr{'y' if left == 1 else 'ies'})" if left else ""))
    return None


def show_interpretation(interpretation: Mapping[str, Any] | None, console: Console) -> None:
    if not interpretation:
        console.say("  I could not identify the role yet.")
        return
    labels = [("role", "Role"), ("location", "Location"), ("seniority", "Seniority"),
              ("work_arrangement", "Work arrangement"), ("currency", "Currency")]  # fmt: skip
    for key, label in labels:
        console.say(f"  {label}: {interpretation.get(key) or '(not specified)'}")
    if interpretation.get("additional_details"):
        console.say(f"  Other details: {interpretation['additional_details']}")


def ask_clarifications(payload: Mapping[str, Any], input_fn: InputFn, console: Console) -> list[str]:
    """Show the questions and collect one answer per question, in order.

    The graph resumes with exactly this list: one string per entry of ``payload["questions"]``,
    with "" for a skipped one. That is the format ``normalise_answers`` in the clarify node expects.
    """
    questions = payload.get("questions")
    if payload.get("type") != "clarification" or not isinstance(questions, list) or not questions:
        raise UnexpectedPause(f"the agent paused with a payload the CLI does not understand: {sorted(payload)}")

    console.say()
    console.say(f"I need a little more detail (round {payload.get('round', '?')} of up to {payload.get('max_rounds', '?')}).")
    console.say("My current understanding:")
    show_interpretation(payload.get("current_interpretation"), console)
    console.say()
    console.say("Questions (press Enter to skip one):")
    answers: list[str] = []
    for number, question in enumerate(questions, start=1):
        console.say(f"  {number}. {question}")
        answers.append(input_fn(f"     Your answer {number}: ").strip())
    if not any(answers):
        console.say("No answers given; I will continue with my best interpretation.")
    console.say()
    return answers


class UnexpectedPause(Exception):
    """The graph paused in a way the CLI has no way to answer."""


# ------------------------------------------------------------------------------ the run


def run_graph(graph: Any, request: str, thread_id: str, args: argparse.Namespace, input_fn: InputFn, console: Console) -> ScoutState:
    """Start the graph, answer every clarification pause, and return the final state.

    Every call uses the same ``thread_config(thread_id)``: that is what makes a resume continue
    the paused run instead of starting a new one.
    """
    config = thread_config(thread_id)
    options = {"max_clarification_rounds": 0} if args.no_clarify else {}
    payload: Any = new_state(request, **options)

    for resume_number in range(MAX_RESUMES + 1):  # the first call, then at most MAX_RESUMES resumes
        pause: Mapping[str, Any] | None = None
        for mode, data in graph.stream(payload, config, stream_mode=["tasks", "updates"]):
            if mode == "tasks" and "result" not in data and "triggers" in data:
                label = STAGE_LABELS.get(data["name"])
                if label and data["name"] != "clarify":
                    console.say(f"  ... {label}")
            elif mode == "updates":
                for node, update in data.items():
                    if node == "__interrupt__":
                        pause = update[0].value
                    elif message := describe_update(node, update):
                        console.say(f"  ok  {message}")
        if pause is None:
            return graph.get_state(config).values
        if resume_number == MAX_RESUMES:
            break  # do not ask a question whose answer we would never use
        payload = Command(resume=ask_clarifications(pause, input_fn, console))
    raise UnexpectedPause(f"the agent kept asking questions after {MAX_RESUMES} answers; stopping")


def run_failed(state: Mapping[str, Any]) -> str | None:
    """Why this finished run must not be reported as a success, or None if it is fine.

    A brief about "no postings" is a legitimate result when Adzuna simply had none. It is a
    failure when the searches themselves failed (errors recorded and nothing retrieved): an
    empty brief would then hide the problem.
    """
    if state.get("market_brief") is None:
        return "The run finished without producing a brief."
    if not state.get("postings") and state.get("errors"):
        return "No postings could be retrieved because the search failed."
    return None


def show_problems(state: Mapping[str, Any], console: Console, limit: int = 5) -> None:
    errors = list(state.get("errors", []))
    for message in errors[:limit]:
        console.error(message)
    if len(errors) > limit:
        console.error(f"... and {len(errors) - limit} more")


def print_summary(brief: MarketBrief, console: Console) -> None:
    request, analysis, notes = brief.request, brief.analysis, brief.run_notes
    console.say()
    console.say("Summary")
    console.say("-------")
    console.say(f"Role: {_place(request) if request else 'unknown'}")
    if analysis is not None:
        demand = analysis.demand
        console.say(f"Postings analysed: {demand.postings_analysed}")
        reported = (
            f"at least {demand.total_matching_postings} (a lower bound, not analysed)"
            if demand.total_matching_postings is not None
            else "unavailable"
        )
        console.say(f"Matching postings reported by Adzuna: {reported}")
        if analysis.top_skills:
            skills = ", ".join(f"{s.skill} ({round(s.share_of_postings * 100)}%)" for s in analysis.top_skills[:SUMMARY_SKILLS])
            console.say(f"Top skills: {skills}")
        if analysis.top_employers:
            employers = ", ".join(f"{e.employer} ({e.postings_count})" for e in analysis.top_employers[:SUMMARY_EMPLOYERS])
            console.say(f"Top employers: {employers}")
        comp = analysis.compensation
        if comp.sample_size == 0:
            console.say("Salary: UNAVAILABLE. Adzuna does not document the currency or pay period of its salary")
            console.say("        fields, so no salary statistics or band are given.")
    console.say(f"Recommended job title: {brief.recommendations.suggested_job_title}")
    if brief.hiring_outlook:
        console.say(f"Hiring outlook: {brief.hiring_outlook.rating.value} - {brief.hiring_outlook.reason}")
    else:
        console.say("Hiring outlook: not judged (too little data)")
    if brief.insights:
        counts: dict[str, int] = {}
        for insight in brief.insights:
            counts[insight.confidence.value] = counts.get(insight.confidence.value, 0) + 1
        console.say("Findings: " + ", ".join(f"{n} {label}" for label, n in counts.items()) + " confidence")
    console.say(f"Questions asked: {len(notes.questions_asked)}; assumptions: {len(notes.assumptions)}; limitations: {len(notes.limitations)}")


def report_stem(brief: MarketBrief, now: datetime) -> str:
    """A unique, filesystem-safe name: role and location, then the time the run finished."""
    base = default_stem(brief)[:40].strip("-") or "market-brief"
    return slugify(f"{base}-{now:%Y%m%d-%H%M%S}")


# ------------------------------------------------------------------------------- errors

Explanation = tuple[str, str]  # (what went wrong, what to do about it)

GOOGLE_KEY_HINT = "Check GOOGLE_API_KEY in your .env file (create a key in Google AI Studio)."


def _anthropic_explanation(exc: BaseException) -> Explanation | None:
    """Messages for the Anthropic SDK's exceptions (only if that optional package is installed)."""
    try:
        import anthropic
    except ImportError:
        return None
    rules = (
        (anthropic.AuthenticationError, "Anthropic rejected the API key.", "Check ANTHROPIC_API_KEY in your .env file."),
        (anthropic.PermissionDeniedError, "Anthropic refused the request for this key.", "Check that the key may use the configured model (ANTHROPIC_MODEL)."),
        (anthropic.RateLimitError, "Anthropic is rate limiting this key.", "Wait a minute and run again."),
        (anthropic.APIConnectionError, "Could not reach the Anthropic API.", "Check your internet connection or proxy settings."),
        (anthropic.NotFoundError, "Anthropic does not know the configured model.", "Check ANTHROPIC_MODEL in your .env file."),
        (anthropic.APIStatusError, "The Anthropic API returned an error.", "Try again shortly; run with --debug for details."),
    )
    return next(((message, hint) for kind, message, hint in rules if isinstance(exc, kind)), None)


def _google_explanation(exc: BaseException) -> Explanation | None:
    """Messages for Gemini failures, using the integration's own exception classes.

    Note that Google answers a bad API key with HTTP 400 INVALID_ARGUMENT (reason API_KEY_INVALID),
    not 401, so an "invalid request" is checked for that before being called a plain bad request.
    """
    try:
        from google.genai import errors as genai_errors
        from langchain_google_genai import chat_models as gen
    except ImportError:
        return None
    text = str(exc)
    if isinstance(exc, gen.GoogleAuthenticationError) or (
        isinstance(exc, gen.GoogleInvalidRequestError) and ("API_KEY_INVALID" in text or "API key not valid" in text)
    ):
        return "Google rejected the API key.", GOOGLE_KEY_HINT
    if isinstance(exc, gen.GooglePermissionDeniedError):
        return "Google refused the request for this key.", "Check that the key may use the configured model (GOOGLE_MODEL) and that the Gemini API is enabled for its project."
    if isinstance(exc, gen.GoogleRateLimitError):
        return "Google is rate limiting this key, or its free quota is used up.", "Wait a minute and run again, or check your quota in Google AI Studio."
    if isinstance(exc, gen.GoogleModelNotFoundError):
        return "Google does not know the configured model.", "Check GOOGLE_MODEL in your .env file (the default is gemini-3.8-flash)."
    if isinstance(exc, gen.GoogleTimeoutError):
        return (
            "The Google API did not answer in time.",
            "Run again, or allow more time with GEMINI_TIMEOUT_SECONDS in your .env file (10 to 900 seconds; "
            "the default is 180). Also check your internet connection.",
        )
    if isinstance(exc, gen.GoogleConnectionError):
        return "Could not reach the Google API.", "Check your internet connection or proxy settings."
    if isinstance(exc, gen.GoogleInvalidRequestError):
        return "Google rejected the request as invalid.", "Run with --debug for details; if you changed GOOGLE_MODEL, check the model name."
    if isinstance(exc, (gen.GoogleAPIError, genai_errors.ServerError)):
        return "The Google API is temporarily unavailable.", "Try again shortly."
    if isinstance(exc, genai_errors.APIError):  # an SDK error the integration did not wrap
        return f"The Google API returned an error (HTTP {getattr(exc, 'code', '?')}).", "Run with --debug for details."
    return None


def explain_exception(exc: BaseException, console: Console) -> int:
    """Print an actionable message for a failure and return the exit code."""
    if isinstance(exc, ConfigError):
        console.error(exc)
        return EXIT_CONFIG
    for explain in (_google_explanation, _anthropic_explanation):
        if (found := explain(exc)) is not None:
            console.error(found[0], hint=found[1])
            return EXIT_FAILED
    if isinstance(exc, UnexpectedPause):
        console.error(exc)
        return EXIT_FAILED
    console.error(f"The run failed unexpectedly ({type(exc).__name__}): {exc}", hint="Run again with --debug to see the traceback.")
    return EXIT_FAILED


# --------------------------------------------------------------------------------- main


def main(
    argv: list[str] | None = None,
    *,
    input_fn: InputFn = input,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
    settings: Settings | None = None,
    graph_factory: GraphFactory | None = None,
    thread_id_factory: Callable[[], str] = lambda: f"run-{uuid.uuid4().hex[:12]}",
    now: Callable[[], datetime] = datetime.now,
) -> int:
    """Run the CLI and return its exit code.

    Everything external can be injected, which is how the tests run the whole program with a
    fake model and mocked HTTP: ``input_fn`` (the keyboard), ``stdout``/``stderr``, ``settings``,
    ``graph_factory`` (builds the graph), ``thread_id_factory`` and ``now``.
    """
    args = parse_args(argv)
    out, err = stdout or sys.stdout, stderr or sys.stderr
    console = Console(out, err, settings_secrets(settings))
    debug = args.debug
    run_started = False  # only then does "no report was written" say anything useful

    try:
        if settings is None:
            settings = get_settings()
            console = Console(out, err, settings_secrets(settings))
        if graph_factory is None:
            settings.require_all()  # every missing credential at once, before anything runs
            graph_factory = default_graph_factory

        console.say(WELCOME)
        console.say(f"Language model: {settings.llm_label}, {settings.llm_model}")
        console.say()
        request = ask_request(args, input_fn, console)
        if request is None:
            console.error("No hiring request was given.", hint='Run again and type a role, e.g. "Data Analyst, Bangalore".')
            return EXIT_CONFIG

        run_started = True
        with ExitStack() as stack:  # closes everything the CLI created, however the run ends
            graph = graph_factory(settings, stack)
            thread_id = thread_id_factory()
            console.say(f"Starting run {thread_id}")
            state = run_graph(graph, request, thread_id, args, input_fn, console)

        reason = run_failed(state)
        if reason:
            console.error(reason)
            show_problems(state, console)
            console.say("No report was written.")
            return EXIT_FAILED
        return finish(state["market_brief"], state, args, settings, console, now())

    except KeyboardInterrupt:
        console.say()
        console.say("Interrupted. No report was written.")
        return EXIT_INTERRUPTED
    except EOFError:
        console.error("Input ended before the run finished, so no report was written.")
        return EXIT_FAILED
    except Exception as exc:  # noqa: BLE001 - the CLI's job is to turn failures into messages
        code = explain_exception(exc, console)
        if debug:
            print(console.clean(traceback.format_exc()), file=err)
        if run_started:
            console.say("No report was written.")
        return code


def finish(brief: MarketBrief, state: Mapping[str, Any], args: argparse.Namespace, settings: Settings, console: Console, finished_at: datetime) -> int:
    """Save the reports and say so only if that worked."""
    output_dir = args.output_dir or settings.output_dir
    try:
        json_path, md_path = save_brief(brief, output_dir, stem=report_stem(brief, finished_at))
    except Exception as exc:  # noqa: BLE001 - disk full, permissions, bad path...
        console.error(f"The analysis finished but the report could not be saved: {exc}", hint=f"Check that '{output_dir}' is writable, or pass -o with another folder.")
        console.say("The results below were NOT saved:")
        print_summary(brief, console)
        return EXIT_FAILED

    print_summary(brief, console)
    if not state.get("postings"):
        console.warn("No relevant postings were found; the brief says so and contains no findings.")
    console.say()
    console.say("Reports saved:")
    console.say(f"  JSON:     {json_path}")
    console.say(f"  Markdown: {md_path}")
    return EXIT_OK


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):  # never crash on a console that cannot show a character
            stream.reconfigure(errors="replace")
    sys.exit(main())
