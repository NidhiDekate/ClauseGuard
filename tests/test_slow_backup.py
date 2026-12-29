# When Gemini is down, the backup model does the whole document, as many calls at once
# as Gemini gets. A rate limit there means wait and go on, not give up. After three
# minutes it stops, counted from when the backup is first needed.
#
# Models and the clock are faked. No network, no cost, no real waiting.
# Run: python -m pytest tests/test_slow_backup.py

import json
import re
import threading
import time

import openai
import pytest
from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI

from test_failures import ROOT, analyze, assert_full_report, map_of, models, page_text, provider_of, rate_limit  # noqa: F401
from test_raters import row

import llm
import raters
from splitter import split_lease

PA = split_lease((ROOT / "data/sample_docs/pa_lease_sample.txt").read_text(encoding="utf-8"))
SLOWER = "The backup model is slower. This can take up to 3 minutes."


def wait_please(seconds):
    """The answer over a rate limit, when it says how long to wait."""
    http = openai._base_client.httpx2
    response = http.Response(429, headers={"retry-after": str(seconds)},
                             request=http.Request("POST", "https://example.test"))
    return openai.RateLimitError("rate limit reached in organization org_SECRET", response=response, body=None)


class Clock:
    """Stands in for the time module in llm.py."""

    def __init__(self):
        self.now, self.sleeps = 1000.0, []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.fixture
def clock(monkeypatch):
    fake = Clock()
    monkeypatch.setattr(llm, "time", fake, raising=False)
    return fake


@pytest.fixture
def one_at_a_time(monkeypatch):
    """The clock is shared, so with six threads their waiting would add up."""
    monkeypatch.setattr(raters, "WORKERS", 1)


@pytest.fixture
def ai(monkeypatch):
    """Gemini is down and the backup rates everything, unless a test changes one of them.
    gemini(ids) and backup(ids) return None for a good answer, or an exception."""
    class AI:
        gemini = staticmethod(lambda ids: RuntimeError("out of credit"))
        backup = staticmethod(lambda ids: None)

    AI.calls, AI.clients = [], []

    def invoke(self, prompt, config=None, **kwargs):
        provider = {"openrouter": "gemini", "backup": "backup"}[provider_of(self)]
        ids = re.findall(r'<paragraph id="(.*?)">', prompt.to_messages()[1].content)
        AI.calls.append((provider, ids))
        AI.clients.append((provider, self))
        if error := getattr(AI, provider)(ids):
            raise error
        return AIMessage(content=json.dumps([row(i) for i in ids]))

    monkeypatch.setattr(ChatOpenAI, "invoke", invoke)
    return AI


def rate(paragraphs=PA, **kwargs):
    with llm.fallback_run():
        result = raters.rate_lease(paragraphs, "C", **kwargs)
    assert [r.id for r in result.ratings] == [p.id for p in paragraphs]
    return result


def not_checked(result):
    return [r.id for r in result.ratings if r.label is None]


def small_account(clock, tokens_per_call, seconds_per_call=2):
    """A rate limit of 8,000 tokens that fill up again at 8,000 a minute. A call is
    refused when its input does not fit."""
    state = {"used": 0.0, "at": clock.now}

    def backup(ids):
        state["used"] = max(0.0, state["used"] - (clock.now - state["at"]) * 8000 / 60)
        state["at"] = clock.now
        over = state["used"] + 1800 - 8000
        if over > 0:
            return wait_please(int(over / (8000 / 60)) + 1)
        state["used"] += tokens_per_call
        clock.now += seconds_per_call
    return backup


# --- the backup waits and goes on ---

def test_the_pa_lease_is_finished_on_a_small_account(ai, clock, one_at_a_time):
    ai.backup = small_account(clock, tokens_per_call=2800)
    start = clock.now
    result = rate()
    assert len(PA) == 51
    assert not_checked(result) == []
    assert clock.sleeps, "8,000 tokens a minute is not enough for 11 calls without waiting"
    assert clock.now - start <= 180


def test_it_waits_as_long_as_it_is_asked_to(ai, clock):
    answers = [wait_please(9), wait_please(22)]
    ai.backup = lambda ids: answers.pop(0) if answers else None
    assert not_checked(rate(PA[:5])) == []
    assert clock.sleeps == [9, 22]


def test_a_wait_is_not_a_failed_call(ai, clock):
    answers = [wait_please(9)]
    ai.backup = lambda ids: answers.pop(0) if answers else None
    assert rate(PA[:5]).problems == []


def test_the_backup_gets_six_calls_at_once(ai, clock):
    """One call takes it about 20 seconds. One at a time, 90 paragraphs would take six
    minutes, and half of them would not be checked."""
    six = threading.Barrier(6, timeout=5)
    left, lock = [6], threading.Lock()

    def backup(ids):
        with lock:
            left[0] -= 1
            first = left[0] >= 0
        if first:
            six.wait()  # breaks, and fails the call, unless six are here together

    ai.backup = backup
    result = rate()
    assert not_checked(result) == [] and result.problems == []


def test_six_calls_that_all_have_to_wait(ai, clock):
    """They all find out at the same moment, and the visitor is still told once."""
    six, refused, lock, told = threading.Barrier(6, timeout=5), set(), threading.Lock(), []

    def backup(ids):
        with lock:
            again = ids[0] in refused
            refused.add(ids[0])
        if not again and len(refused) <= 6:
            six.wait()
        return None if again else wait_please(1)

    ai.backup = backup
    result = rate(PA[:30], on_wait=lambda: told.append(1))
    assert not_checked(result) == [] and result.problems == [] and told == [1]


# --- it stops ---

def test_it_stops_after_three_minutes(ai, clock, one_at_a_time):
    ai.backup = small_account(clock, tokens_per_call=6000)
    start = clock.now
    result = rate()
    assert 0 < len(not_checked(result)) < 51, "what was rated stays, the rest is not checked"
    assert 120 < clock.now - start <= 182
    assert ("not_checked", not_checked(result)) in [(p["kind"], p["ids"]) for p in result.problems]


def test_nothing_is_sent_after_three_minutes(ai, clock, one_at_a_time):
    sent_at, start = [], clock.now

    def backup(ids):
        sent_at.append(clock.now - start)
        clock.now += 70

    ai.backup = backup
    assert len(not_checked(rate())) == 51 - 15
    assert sent_at == [0, 70, 140]


def test_one_call_cannot_run_past_the_three_minutes(ai, clock, one_at_a_time):
    def backup(ids):
        clock.now += 50

    ai.backup = backup
    rate(PA[:10])
    assert [client.request_timeout for name, client in ai.clients if name == "backup"] == [180, 130]


def test_a_wait_that_does_not_fit_is_not_started(ai, clock):
    """A daily limit asks for many minutes. Waiting three of them helps nobody."""
    ai.backup = lambda ids: wait_please(900)
    assert len(not_checked(rate())) == 51
    assert clock.sleeps == []


@pytest.mark.parametrize("error", [rate_limit(), RuntimeError("it is down")])
def test_no_waiting_when_it_does_not_say_how_long(ai, clock, error):
    ai.backup = lambda ids: error
    assert len(not_checked(rate(PA[:5]))) == 5
    assert clock.sleeps == []
    assert [name for name, _ in ai.calls].count("backup") == 2, "asked once more, as before"


def test_the_three_minutes_start_when_the_backup_is_first_needed(ai, clock, one_at_a_time):
    """Not at the start of the run: a main model that hangs would use them all up."""
    def gemini(ids):
        clock.now += 170
        return None if ids[0] == PA[0].id else RuntimeError("it is down")

    sent_at, start = [], clock.now

    def backup(ids):
        sent_at.append(clock.now - start)
        clock.now += 70

    ai.gemini, ai.backup = gemini, backup
    result = rate(PA[:25])
    assert sent_at == [340, 410, 480], "three calls fit in 180 seconds from 340 on"
    assert [client.request_timeout for name, client in ai.clients if name == "backup"] == [180, 110, 40]
    assert not_checked(result) == [p.id for p in PA[20:25]]


def test_a_small_call_and_its_backup_still_share_one_time(ai, clock, monkeypatch):
    """What kind of document, and what to read first: the backup gets what is left of twice the limit."""
    clients = []

    def invoke(self, messages, config=None, **kwargs):
        clients.append(self)
        clock.now += 25
        if provider_of(self) == "openrouter":
            raise RuntimeError("it is down")
        return AIMessage(content="yes")

    monkeypatch.setattr(ChatOpenAI, "invoke", invoke)
    assert llm.ask_once([("human", "x")], "test", 10, 30) == "yes"
    assert [client.request_timeout for client in clients] == [30, 35]


# --- what the visitor is told ---

def test_the_caller_is_told_once_and_on_its_own_thread(ai, clock, one_at_a_time):
    """Streamlit only shows what the thread of the visitor's page writes."""
    ai.backup = small_account(clock, tokens_per_call=2800)
    told = []
    rate(on_wait=lambda: told.append(threading.current_thread()))
    assert told == [threading.current_thread()]


def test_the_caller_is_told_while_it_waits_and_not_after(ai, clock, monkeypatch):
    told, in_time = threading.Event(), []
    answers = [wait_please(9)]
    ai.backup = lambda ids: answers.pop(0) if answers else None
    monkeypatch.setattr(clock, "sleep", lambda seconds: in_time.append(told.wait(5)))
    rate(PA[:5], on_wait=told.set)
    assert in_time == [True]


def test_a_backup_that_never_waits_says_nothing(ai, clock):
    told = []
    rate(on_wait=lambda: told.append(1))
    assert told == []


def test_the_screen_says_so_while_it_waits(models, clock, monkeypatch):  # noqa: F811
    """The real spinner, by what it sends to the browser."""
    from streamlit.elements import spinner
    shown, seen, while_waiting = [], threading.Event(), []
    real = spinner.enqueue_message

    def spy(message):
        shown.append(str(message))
        if SLOWER in shown[-1]:
            seen.set()
        real(message)

    monkeypatch.setattr(spinner, "enqueue_message", spy)
    monkeypatch.setattr(clock, "sleep", lambda seconds: while_waiting.append(seen.wait(5)))
    answers = [wait_please(9)]
    models.reply = lambda node, provider, text: None if node == "type" else (
        RuntimeError("out of credit") if provider == "openrouter" else answers.pop() if answers else None)
    app = analyze()
    assert while_waiting == [True]
    assert_full_report(app)
    assert "Not checked" not in {label for _, label in map_of(app)}
    assert SLOWER not in page_text(app), "gone when the report is there"
    assert SLOWER not in shown[-1]


# --- nothing changes when Gemini works. these pass before the change too ---

def test_gemini_still_gets_six_calls_at_once(ai, clock):
    six = threading.Barrier(6, timeout=5)
    left = [6]
    lock = threading.Lock()

    def gemini(ids):
        with lock:
            left[0] -= 1
            first = left[0] >= 0
        if first:
            six.wait()  # breaks, and fails the call, unless six are here together

    ai.gemini = gemini
    assert not_checked(rate()) == []
    assert sorted(ai.calls) == sorted(("gemini", [p.id for p in PA[i:i + 5]]) for i in range(0, 51, 5))
    assert clock.sleeps == []
    assert {client.request_timeout for _, client in ai.clients} == {180}


def test_a_long_run_on_gemini_is_not_stopped(ai, clock):
    """Only one call has a limit, 180 seconds. All of them together have none."""
    def gemini(ids):
        clock.now += 170

    ai.gemini = gemini
    assert not_checked(rate()) == []
    assert len(ai.calls) == 11


def test_the_screen_is_the_same_when_gemini_works(models, monkeypatch):  # noqa: F811
    import streamlit
    texts, real = [], streamlit.spinner
    monkeypatch.setattr(streamlit, "spinner", lambda text: texts.append(text) or real(text))
    analyze()
    assert texts == ["Finding out what kind of document this is.", "Checking your lease. This can take about a minute."]
    assert models.calls == [("type", "openrouter")] + [("rater", "openrouter")] * 3
