"""The Adzuna request budget and the Gemini timeout.

Adzuna's test keys allow very few calls, so a run may make at most 8 HTTP requests (retries and
failed requests included). Everything here is mocked: respx answers Adzuna and Google, and the
autouse guard in conftest.py fails any test that tries to open a real connection.
"""

import io
import socket
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest
from langchain_core.messages import HumanMessage

import cli
from talent_scout.clients.adzuna import (
    AdzunaBudgetExceeded,
    AdzunaClient,
    AdzunaError,
    AdzunaHTTPError,
    AdzunaTransportError,
)
from talent_scout.config import ADZUNA_MAX_REQUESTS_CEILING, ConfigError, Settings
from talent_scout.graph import route_after_fetch
from talent_scout.llm import GOOGLE_MAX_RETRIES, build_chat_model
from talent_scout.nodes.fetch_jobs import make_fetch_jobs_node, retries_remaining
from talent_scout.tools.adzuna_tool import make_adzuna_search_tool
from tests.fakes import (
    API_ID,
    API_KEY,
    CLEAR,
    FIXED_NOW,
    FakeLLM,
    ai_calls,
    broadening,
    build_test_graph,
    make_client,
    make_plan,
    plan_draft,
    raw_posting,
    search_state,
    serve_adzuna,
    tool_call,
)
from tests.test_graph_analysis import llm_for, results, start

SEARCH_URL = "https://api.adzuna.com/v1/api/jobs/gb/search/1"
GOOGLE_KEY = "fake-google-api-key-FAKEFAKEFAKE-0123"
GOOGLE_HOST = "generativelanguage.googleapis.com"
OK_BODY = {"count": 1, "results": [raw_posting("1")]}


def budget_client(**kwargs) -> AdzunaClient:
    kwargs.setdefault("max_retries", 0)
    kwargs.setdefault("sleep", lambda seconds: None)
    return AdzunaClient(API_ID, API_KEY, **kwargs)


@pytest.fixture
def route(respx_mock):
    return respx_mock.get(SEARCH_URL).respond(200, json=OK_BODY)


# ================================================================ the budget itself


def test_the_default_budget_is_exactly_eight():
    client = budget_client()
    assert ADZUNA_MAX_REQUESTS_CEILING == 8
    assert client.max_requests == 8 and client.requests_used == 0 and client.requests_remaining == 8


def test_exactly_eight_requests_are_permitted_and_the_ninth_is_blocked(route):
    with budget_client() as client:
        for number in range(1, 9):
            client.search("Data Analyst", country="gb")
            assert (client.requests_used, client.requests_remaining) == (number, 8 - number)
        assert route.call_count == 8  # all eight really went out

        with pytest.raises(AdzunaBudgetExceeded) as blocked:
            client.search("Data Analyst", country="gb")
        assert route.call_count == 8  # the ninth never left the machine
        assert client.requests_used == 8  # a blocked attempt does not consume anything further
    assert isinstance(blocked.value, AdzunaError)


def test_every_later_attempt_stays_blocked(route):
    client = budget_client(max_requests=1)
    client.search("x", country="gb")
    for _ in range(5):
        with pytest.raises(AdzunaBudgetExceeded):
            client.search("x", country="gb")
    assert route.call_count == 1


def test_retries_consume_the_same_budget(respx_mock):
    route = respx_mock.get(SEARCH_URL).respond(500)
    client = budget_client(max_retries=3)  # one search may try 4 times
    for _ in range(2):
        with pytest.raises(AdzunaHTTPError):
            client.search("x", country="gb")
    assert route.call_count == 8 and client.requests_used == 8  # 2 searches x (1 try + 3 retries)

    with pytest.raises(AdzunaBudgetExceeded):
        client.search("x", country="gb")
    assert route.call_count == 8


def test_a_retry_stops_the_moment_the_budget_runs_out_mid_search(respx_mock):
    route = respx_mock.get(SEARCH_URL).respond(500)
    sleeps: list[float] = []
    client = budget_client(max_retries=3, max_requests=3, sleep=sleeps.append)
    with pytest.raises(AdzunaBudgetExceeded):  # try 1, retry 2, retry 3, then the 4th is refused
        client.search("x", country="gb")
    assert route.call_count == 3 and client.requests_used == 3
    assert sleeps  # it backed off between the tries it did make; the refused 4th was never sent


@pytest.mark.parametrize(
    "answer",
    [
        httpx.Response(401, text="no"),
        httpx.Response(404, text="no"),
        httpx.Response(200, text="this is not json"),
        httpx.Response(200, json={"unexpected": "shape"}),
        httpx.ReadTimeout("slow"),
        httpx.ConnectError("down"),
    ],
    ids=["401", "404", "bad-json", "bad-shape", "timeout", "connect-error"],
)
def test_failed_requests_still_count(respx_mock, answer):
    route = respx_mock.get(SEARCH_URL).mock(side_effect=[answer])
    client = budget_client()
    with pytest.raises(AdzunaError):
        client.search("x", country="gb")
    assert route.call_count == 1 and client.requests_used == 1 and client.requests_remaining == 7


def test_a_timeout_that_never_gets_an_answer_is_still_one_request(respx_mock):
    respx_mock.get(SEARCH_URL).mock(side_effect=httpx.ReadTimeout("slow"))
    client = budget_client()
    with pytest.raises(AdzunaTransportError):
        client.search("x", country="gb")
    assert client.requests_used == 1


def test_invalid_arguments_are_refused_before_a_request_and_cost_nothing(route):
    client = budget_client()
    with pytest.raises(ValueError):
        client.search("x", page=0, country="gb")
    assert route.call_count == 0 and client.requests_used == 0


def test_a_new_client_is_a_new_run_with_a_fresh_budget(route):
    first = budget_client()
    for _ in range(8):
        first.search("x", country="gb")
    with pytest.raises(AdzunaBudgetExceeded):
        first.search("x", country="gb")

    second = budget_client()
    assert second.requests_used == 0 and second.requests_remaining == 8
    second.search("x", country="gb")  # allowed again
    assert second.requests_used == 1 and first.requests_used == 8  # the two budgets are independent
    assert route.call_count == 9


def test_from_settings_gives_each_client_a_fresh_budget_of_the_configured_size(route):
    settings = Settings.from_env({"ADZUNA_APP_ID": API_ID, "ADZUNA_APP_KEY": API_KEY, "ADZUNA_COUNTRY": "gb", "ADZUNA_MAX_REQUESTS": "3"})
    one, two = AdzunaClient.from_settings(settings), AdzunaClient.from_settings(settings)
    assert one.max_requests == two.max_requests == 3
    for _ in range(3):
        one.search("x")
    with pytest.raises(AdzunaBudgetExceeded):
        one.search("x")
    assert two.requests_remaining == 3


def test_a_smaller_budget_is_enforced_exactly(route):
    client = budget_client(max_requests=2)
    client.search("x", country="gb")
    client.search("x", country="gb")
    with pytest.raises(AdzunaBudgetExceeded):
        client.search("x", country="gb")
    assert route.call_count == 2


def test_the_budget_message_is_clear_and_carries_no_credentials(route):
    client = budget_client(max_requests=1)
    client.search("x", country="gb")
    with pytest.raises(AdzunaBudgetExceeded) as blocked:
        client.search("x", country="gb")
    text = str(blocked.value)
    assert "budget exhausted" in text and "1 HTTP requests" in text and "retries" in text
    assert API_ID not in text and API_KEY not in text


# ------------------------------------------------------------------ concurrency


def test_concurrent_callers_cannot_slip_past_the_budget(respx_mock):
    in_flight = {"now": 0, "peak": 0}
    guard = threading.Lock()

    def slow_answer(request: httpx.Request) -> httpx.Response:
        with guard:
            in_flight["now"] += 1
            in_flight["peak"] = max(in_flight["peak"], in_flight["now"])
        time.sleep(0.02)  # keep requests overlapping so a missing lock would show
        with guard:
            in_flight["now"] -= 1
        return httpx.Response(200, json=OK_BODY)

    route = respx_mock.get(SEARCH_URL).mock(side_effect=slow_answer)
    client = budget_client()
    outcomes: list[str] = []
    start_line = threading.Barrier(40)

    def worker() -> None:
        start_line.wait()
        try:
            client.search("x", country="gb")
            outcomes.append("sent")
        except AdzunaBudgetExceeded:
            outcomes.append("blocked")

    threads = [threading.Thread(target=worker) for _ in range(40)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert not any(thread.is_alive() for thread in threads)
    assert outcomes.count("sent") == 8 and outcomes.count("blocked") == 32
    assert route.call_count == 8 and client.requests_used == 8
    assert in_flight["peak"] > 1  # the sent requests really did overlap


class CountingLock:
    """A lock that records how often it is taken, to prove the budget check really runs under it."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.acquisitions = 0

    def __enter__(self):
        self._lock.acquire()
        self.acquisitions += 1
        return self

    def __exit__(self, *exc_info) -> None:
        self._lock.release()


def test_every_budget_check_and_update_happens_under_the_lock():
    client = budget_client()
    client._budget_lock = CountingLock()
    client._reserve_request()
    client._reserve_request()
    assert client._budget_lock.acquisitions == 2
    assert client.requests_used == 2 and client.requests_remaining == 6  # the readers take it too
    assert client._budget_lock.acquisitions == 4


def test_reserving_slots_from_many_threads_never_exceeds_the_limit():
    # A 1-microsecond switch interval makes threads interleave inside the check-and-increment, so a
    # missing lock shows up here instead of hiding behind CPython's usually-kind scheduling.
    previous = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        for _ in range(30):  # repeat: a race is probabilistic
            _reserve_from_many_threads()
    finally:
        sys.setswitchinterval(previous)


def _reserve_from_many_threads() -> None:
    client = budget_client()
    granted: list[int] = []
    start_line = threading.Barrier(64)

    def worker() -> None:
        start_line.wait()
        try:
            client._reserve_request()
            granted.append(1)
        except AdzunaBudgetExceeded:
            pass

    threads = [threading.Thread(target=worker) for _ in range(64)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert len(granted) == 8 and client.requests_used == 8


# ------------------------------------------------------------------- the ceiling


@pytest.mark.parametrize("bad", [0, -1, 9, 100, True, False])
def test_the_client_rejects_a_budget_outside_one_to_eight(bad):
    with pytest.raises(ValueError, match="max_requests"):
        AdzunaClient(API_ID, API_KEY, max_requests=bad)


@pytest.mark.parametrize("bad", ["9", "0", "-3", "100", "abc", "2.5", "1e3"])
def test_the_setting_cannot_raise_the_budget_above_the_ceiling_or_be_nonsense(bad):
    with pytest.raises(ConfigError, match="ADZUNA_MAX_REQUESTS"):
        Settings.from_env({"ADZUNA_MAX_REQUESTS": bad})


@pytest.mark.parametrize("good, expected", [("1", 1), ("5", 5), ("8", 8), (" 8 ", 8)])
def test_the_setting_accepts_one_to_eight(good, expected):
    assert Settings.from_env({"ADZUNA_MAX_REQUESTS": good}).adzuna_max_requests == expected


def test_the_budget_defaults_to_the_ceiling_when_unset_or_blank():
    assert Settings.from_env({}).adzuna_max_requests == 8
    assert Settings.from_env({"ADZUNA_MAX_REQUESTS": "  "}).adzuna_max_requests == 8


# ================================================================== the tool and the node


def test_every_tool_result_reports_the_budget_so_the_caller_can_stop(respx_mock):
    respx_mock.get(SEARCH_URL).respond(200, json=OK_BODY)
    client = budget_client(max_requests=2)
    tool = make_adzuna_search_tool(client)

    first = tool.invoke({"what": "Data Analyst", "country": "gb"})
    assert (first["requests_used"], first["requests_remaining"], first["requests_max"]) == (1, 1, 2)
    second = tool.invoke({"what": "Data Analyst", "country": "gb"})
    assert second["requests_remaining"] == 0

    blocked = tool.invoke({"what": "Data Analyst", "country": "gb"})
    assert blocked["ok"] is False and blocked["error"]["type"] == "AdzunaBudgetExceeded"
    assert (blocked["requests_used"], blocked["requests_remaining"]) == (2, 0)


def run_node(llm_calls, client, state=None):
    node = make_fetch_jobs_node(FakeLLM(tools=[ai_calls(*llm_calls)]), make_adzuna_search_tool(client), clock=lambda: FIXED_NOW)
    return node(state if state is not None else search_state(search_plan=make_plan(title_variants=["Data Analyst", "BI Analyst", "Reporting Analyst"])))


def test_the_node_stops_searching_when_the_budget_runs_out_mid_attempt(respx_mock):
    route = serve_adzuna(respx_mock, {"Data Analyst": [raw_posting("a")], "BI Analyst": [raw_posting("b", "BI Analyst")]})
    client = make_client(max_requests=2)
    updates = run_node([tool_call("Data Analyst", country="in"), tool_call("BI Analyst", country="in"), tool_call("Reporting Analyst", country="in")], client)

    assert route.call_count == 2 and client.requests_used == 2  # the third search was never attempted
    assert updates["search_budget_exhausted"] is True and updates["adzuna_requests_used"] == 2
    assert len(updates["postings"]) == 2  # what was collected is kept
    assert any("Adzuna request budget exhausted (2 of 2 HTTP requests used" in lim and "1 planned search(es) were not run" in lim for lim in updates["limitations"])
    assert not updates.get("errors")  # running out of budget is a limitation, not an API failure


def test_a_run_that_starts_with_an_empty_budget_makes_no_request_and_says_so(respx_mock):
    route = serve_adzuna(respx_mock, {"Data Analyst": [raw_posting("a")]})
    client = make_client(max_requests=1)
    client.search("warm-up", country="in")  # spend the only request
    before = route.call_count

    updates = run_node([tool_call("Data Analyst", country="in")], client)

    assert route.call_count == before  # nothing more was sent
    assert updates["search_budget_exhausted"] is True
    assert any("budget exhausted" in lim for lim in updates["limitations"])
    assert not updates.get("errors")


def test_the_node_does_not_search_at_all_once_the_state_says_the_budget_is_spent(respx_mock):
    route = serve_adzuna(respx_mock, {"Data Analyst": [raw_posting("a")]})
    llm = FakeLLM(tools=[ai_calls(tool_call("Data Analyst", country="in"))])
    node = make_fetch_jobs_node(llm, make_adzuna_search_tool(make_client()), clock=lambda: FIXED_NOW)

    updates = node(search_state(search_budget_exhausted=True, fetch_attempts=1))

    assert route.call_count == 0 and llm.tool_model_calls == 0  # not even the model was asked
    assert updates == {"fetch_attempts": 2, "search_budget_exhausted": True}


def test_a_search_that_uses_the_last_request_successfully_still_ends_the_searching(respx_mock):
    serve_adzuna(respx_mock, {"Data Analyst": [raw_posting("a")]})
    updates = run_node([tool_call("Data Analyst", country="in")], make_client(max_requests=1))
    assert updates["search_budget_exhausted"] is True and len(updates["postings"]) == 1


def test_a_budget_with_room_left_does_not_set_the_flag(respx_mock):
    serve_adzuna(respx_mock, {"Data Analyst": [raw_posting("a")]})
    updates = run_node([tool_call("Data Analyst", country="in")], make_client(max_requests=8))
    assert "search_budget_exhausted" not in updates and updates["adzuna_requests_used"] == 1
    assert not any("budget" in lim for lim in updates.get("limitations", []))


# ================================================================ broadening and the graph


def test_retries_are_no_longer_allowed_once_the_budget_is_exhausted():
    open_state = search_state(fetch_attempts=1)
    assert retries_remaining(open_state) is True
    spent = search_state(fetch_attempts=1, search_budget_exhausted=True)
    assert retries_remaining(spent) is False


def test_the_router_skips_broadening_when_the_budget_is_exhausted():
    short = search_state(fetch_attempts=1, postings=[])  # nothing found, plenty of attempts left
    assert route_after_fetch(short) == "broaden"
    assert route_after_fetch({**short, "search_budget_exhausted": True}) == "exhausted"


def test_the_graph_stops_broadening_and_analyses_what_it_has(respx_mock):
    route = serve_adzuna(respx_mock, {"Data Analyst": results(2)})
    llm = llm_for(broaden=[broadening(["Reporting Analyst"]), broadening(["Insights Analyst"])])
    graph = build_test_graph(llm, min_postings=5, search_client=make_client(max_requests=1))

    result = start(graph)

    assert route.call_count == 1  # the whole run made one HTTP request
    assert llm.broaden_calls == 0 and result["fetch_attempts"] == 1  # no broadening was even planned
    assert result["search_budget_exhausted"] is True and result["adzuna_requests_used"] == 1
    assert len(result["postings"]) == 2 and result["market_analysis"].demand.postings_analysed == 2  # analysis still ran
    assert llm.skills_calls == 1 and llm.brief_calls == 1


def test_the_exhaustion_is_recorded_in_the_final_report(respx_mock, tmp_path):
    from talent_scout.render import brief_to_json, brief_to_markdown

    serve_adzuna(respx_mock, {"Data Analyst": results(2)})
    graph = build_test_graph(llm_for(), min_postings=5, search_client=make_client(max_requests=1))

    brief = start(graph)["market_brief"]

    notes = [lim for lim in brief.run_notes.limitations if "Adzuna request budget exhausted" in lim]
    assert len(notes) == 1 and "may under-represent the market" in notes[0]
    assert "Adzuna request budget exhausted" in brief_to_json(brief) and "Adzuna request budget exhausted" in brief_to_markdown(brief)
    assert API_ID not in notes[0] and API_KEY not in notes[0]


def test_the_graph_with_budget_to_spare_still_broadens_as_before(respx_mock):
    route = serve_adzuna(respx_mock, {"Data Analyst": results(1, prefix="a"), "Reporting Analyst": results(1, prefix="b", title="Reporting Analyst")})
    llm = llm_for(broaden=[broadening(["Reporting Analyst"]), broadening(["Reporting Analyst"])])
    graph = build_test_graph(llm, min_postings=5, search_client=make_client(max_requests=8))

    result = start(graph)

    assert llm.broaden_calls >= 1 and result["fetch_attempts"] >= 2  # unchanged behaviour
    assert "search_budget_exhausted" not in result
    assert route.call_count <= 8


def test_a_whole_run_can_never_make_more_than_eight_requests_whatever_the_model_asks(respx_mock):
    route = serve_adzuna(respx_mock, {})  # every search finds nothing, so the agent keeps trying
    many = [tool_call(f"Data Analyst {n}", country="in", page=1) for n in range(6)]
    llm = FakeLLM(intake=[CLEAR], plan=[plan_draft(country="in")], tools=[ai_calls(*many)], broaden=[broadening(["Data Analyst 7"]), broadening(["Data Analyst 8"])], repeat_last=True)
    graph = build_test_graph(llm, min_postings=5, search_client=make_client(max_requests=8))

    try:
        start(graph)
    except Exception:  # noqa: BLE001 - how the run ends does not matter here, only the request count
        pass
    assert route.call_count <= 8


# ================================================================== the Gemini timeout


def google_settings(**env) -> Settings:
    return Settings.from_env({"GOOGLE_API_KEY": GOOGLE_KEY, **env})


def test_the_default_gemini_timeout_is_180_seconds():
    assert Settings.from_env({}).gemini_timeout_seconds == 180.0
    assert build_chat_model(google_settings()).timeout == 180.0


@pytest.mark.parametrize("raw, seconds", [("10", 10.0), ("45.5", 45.5), (" 300 ", 300.0), ("900", 900.0)])
def test_the_timeout_is_read_from_gemini_timeout_seconds(raw, seconds):
    settings = google_settings(GEMINI_TIMEOUT_SECONDS=raw)
    assert settings.gemini_timeout_seconds == seconds
    assert build_chat_model(settings).timeout == seconds


def test_a_blank_timeout_falls_back_to_the_default():
    assert Settings.from_env({"GEMINI_TIMEOUT_SECONDS": "   "}).gemini_timeout_seconds == 180.0


@pytest.mark.parametrize("bad", ["0", "-5", "9.99", "901", "100000", "abc", "nan", "inf", "-inf", "1,5", "30s"])
def test_an_invalid_timeout_is_rejected_with_a_clear_message(bad):
    with pytest.raises(ConfigError, match="GEMINI_TIMEOUT_SECONDS"):
        Settings.from_env({"GEMINI_TIMEOUT_SECONDS": bad})


def test_an_invalid_setting_error_never_contains_the_credentials_next_to_it(tmp_path):
    with pytest.raises(ConfigError) as problem:
        Settings.from_env({"GOOGLE_API_KEY": GOOGLE_KEY, "ADZUNA_APP_KEY": API_KEY, "GEMINI_TIMEOUT_SECONDS": "-1", "OUTPUT_DIR": str(tmp_path)})
    text = str(problem.value)
    assert "GEMINI_TIMEOUT_SECONDS" in text and GOOGLE_KEY not in text and API_KEY not in text


def test_the_cli_exits_with_a_configuration_error_for_an_invalid_timeout():
    # The CLI builds its settings from the environment, so a bad value is a ConfigError, which it reports (exit 2).
    out, err = io.StringIO(), io.StringIO()
    console = cli.Console(out, err, [GOOGLE_KEY])
    try:
        Settings.from_env({"GEMINI_TIMEOUT_SECONDS": "abc"})
    except ConfigError as exc:
        assert cli.explain_exception(exc, console) == cli.EXIT_CONFIG
    else:  # pragma: no cover
        pytest.fail("an invalid timeout was accepted")
    assert "GEMINI_TIMEOUT_SECONDS" in err.getvalue()


def test_the_timeout_reaches_the_sdk_as_the_real_request_timeout(monkeypatch, respx_mock):
    monkeypatch.setenv("GOOGLE_GENAI_HTTP_CLIENT", "httpx")  # the default fork cannot be mocked by respx
    route = respx_mock.route(host=GOOGLE_HOST).mock(
        return_value=httpx.Response(
            200,
            json={"candidates": [{"content": {"role": "model", "parts": [{"text": "hi"}]}, "finishReason": "STOP", "index": 0}]},
        )
    )
    for seconds in (45.5, 180.0):
        build_chat_model(google_settings(GEMINI_TIMEOUT_SECONDS=str(seconds))).invoke([HumanMessage("hi")])
        sent = route.calls.last.request
        assert sent.extensions["timeout"] == {"connect": seconds, "read": seconds, "write": seconds, "pool": seconds}


def test_gemini_retries_stay_bounded_and_the_timeout_applies_to_every_attempt(monkeypatch, respx_mock):
    monkeypatch.setenv("GOOGLE_GENAI_HTTP_CLIENT", "httpx")
    monkeypatch.setattr(time, "sleep", lambda seconds: None)  # the SDK's back-off must not slow the test
    route = respx_mock.route(host=GOOGLE_HOST).mock(
        return_value=httpx.Response(503, json={"error": {"code": 503, "message": "overloaded", "status": "UNAVAILABLE"}})
    )
    model = build_chat_model(google_settings(GEMINI_TIMEOUT_SECONDS="60"))
    assert model.max_retries == GOOGLE_MAX_RETRIES == 3

    with pytest.raises(Exception) as failure:  # noqa: PT011 - the exact class is the library's business
        model.invoke([HumanMessage("hi")])

    assert route.call_count == 3  # attempts include the first request: never more than 3 in total
    assert all(call.request.extensions["timeout"]["read"] == 60.0 for call in route.calls)
    assert GOOGLE_KEY not in str(failure.value) and GOOGLE_KEY not in repr(failure.value)  # the key stays out of errors


def test_a_timeout_error_is_explained_without_credentials_and_names_the_setting():
    from langchain_google_genai import chat_models as gen

    err = io.StringIO()
    console = cli.Console(io.StringIO(), err, [GOOGLE_KEY])
    code = cli.explain_exception(gen.GoogleTimeoutError(f"timed out calling ...?key={GOOGLE_KEY}"), console)

    shown = err.getvalue()
    assert code == cli.EXIT_FAILED
    assert "GEMINI_TIMEOUT_SECONDS" in shown and "180" in shown
    assert GOOGLE_KEY not in shown


def test_the_example_env_file_documents_both_settings_with_valid_defaults():
    text = (Path(__file__).resolve().parents[1] / ".env.example").read_text(encoding="utf-8")
    assert "GEMINI_TIMEOUT_SECONDS=180" in text and "ADZUNA_MAX_REQUESTS=8" in text
    values = dict(line.split("=", 1) for line in text.splitlines() if "=" in line and not line.startswith("#"))
    settings = Settings.from_env({k: v for k, v in values.items() if k in ("GEMINI_TIMEOUT_SECONDS", "ADZUNA_MAX_REQUESTS")})
    assert (settings.gemini_timeout_seconds, settings.adzuna_max_requests) == (180.0, 8)


def test_the_network_guard_is_active_so_no_test_here_can_make_a_live_call():
    # conftest.py's autouse guard raises on any non-loopback connect. A documentation-range IP is used so
    # that proving this does no name lookup either.
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        with pytest.raises(RuntimeError, match="real network access is blocked"):
            sock.connect(("203.0.113.7", 443))
    finally:
        sock.close()
