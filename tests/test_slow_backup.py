# When Gemini is down, the backup model does the whole lease on Groq, which allows
# 8,000 tokens a minute. A rate limit there means wait and go on, not give up.
#
# Models and the clock are faked. No network, no cost, no real waiting.
# Run: python -m pytest tests/test_slow_backup.py

import json
import re
import threading
import time

import httpx
import pytest
from groq import RateLimitError
from langchain_core.messages import AIMessage
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI

from test_failures import ROOT, analyze, assert_full_report, map_of, models, page_text, rate_limit  # noqa: F401
from test_raters import row

import llm
import raters
from splitter import split_lease

PA = split_lease((ROOT / "data/sample_docs/pa_lease_sample.txt").read_text(encoding="utf-8"))
SLOWER = "The backup model is slower. This can take up to 3 minutes."


def wait_please(seconds):
    """Groq's answer when it is over a limit. It always says how long to wait."""
    response = httpx.Response(429, headers={"retry-after": str(seconds)},
                              request=httpx.Request("POST", "https://example.test"))
    return RateLimitError("rate limit reached in organization org_SECRET", response=response, body=None)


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
def ai(monkeypatch):
    """Gemini is down and Groq rates everything, unless a test changes one of them.
    gemini(ids) and groq(ids) return None for a good answer, or an exception."""
    class AI:
        gemini = staticmethod(lambda ids: RuntimeError("out of credit"))
        groq = staticmethod(lambda ids: None)

    AI.calls, AI.clients = [], []

    def invoke_on(provider):
        def invoke(self, prompt, config=None, **kwargs):
            ids = re.findall(r'<paragraph id="(.*?)">', prompt.to_messages()[1].content)
            AI.calls.append((provider, ids))
            AI.clients.append((provider, self))
            if error := getattr(AI, provider)(ids):
                raise error
            return AIMessage(content=json.dumps([row(i) for i in ids]))
        return invoke

    monkeypatch.setattr(ChatOpenAI, "invoke", invoke_on("gemini"))
    monkeypatch.setattr(ChatGroq, "invoke", invoke_on("groq"))
    return AI


def rate(paragraphs=PA, **kwargs):
    with llm.fallback_run():
        result = raters.rate_lease(paragraphs, "C", **kwargs)
    assert [r.id for r in result.ratings] == [p.id for p in paragraphs]
    return result


def not_checked(result):
    return [r.id for r in result.ratings if r.label is None]


def groq_account(clock, tokens_per_call, seconds_per_call=2):
    """Groq's limit as we measured it: 8,000 tokens that fill up again at 8,000 a
    minute. A call is refused when its input does not fit."""
    state = {"used": 0.0, "at": clock.now}

    def groq(ids):
        state["used"] = max(0.0, state["used"] - (clock.now - state["at"]) * 8000 / 60)
        state["at"] = clock.now
        over = state["used"] + 1800 - 8000
        if over > 0:
            return wait_please(int(over / (8000 / 60)) + 1)
        state["used"] += tokens_per_call
        clock.now += seconds_per_call
    return groq


# --- the backup waits and goes on ---

def test_the_pa_lease_is_finished_on_the_backup(ai, clock):
    ai.groq = groq_account(clock, tokens_per_call=2800)
    start = clock.now
    result = rate()
    assert len(PA) == 51
    assert not_checked(result) == []
    assert clock.sleeps, "8,000 tokens a minute is not enough for 11 calls without waiting"
    assert clock.now - start <= 180


def test_it_waits_as_long_as_groq_says(ai, clock):
    answers = [wait_please(9), wait_please(22)]
    ai.groq = lambda ids: answers.pop(0) if answers else None
    assert not_checked(rate(PA[:5])) == []
    assert clock.sleeps == [9, 22]


def test_a_wait_is_not_a_failed_call(ai, clock):
    answers = [wait_please(9)]
    ai.groq = lambda ids: answers.pop(0) if answers else None
    assert rate(PA[:5]).problems == []


def test_the_backup_gets_one_call_at_a_time(ai, clock):
    busy, most, lock = [0], [0], threading.Lock()

    def groq(ids):
        with lock:
            busy[0] += 1
            most[0] = max(most[0], busy[0])
        time.sleep(0.02)
        with lock:
            busy[0] -= 1

    ai.groq = groq
    assert not_checked(rate()) == []
    assert most == [1]


# --- it stops ---

def test_it_stops_after_three_minutes(ai, clock):
    ai.groq = groq_account(clock, tokens_per_call=6000)
    start = clock.now
    result = rate()
    assert 0 < len(not_checked(result)) < 51, "what was rated stays, the rest is not checked"
    assert 120 < clock.now - start <= 182
    assert ("not_checked", not_checked(result)) in [(p["kind"], p["ids"]) for p in result.problems]


def test_nothing_is_sent_after_three_minutes(ai, clock):
    sent_at, start = [], clock.now

    def groq(ids):
        sent_at.append(clock.now - start)
        clock.now += 70

    ai.groq = groq
    assert len(not_checked(rate())) == 51 - 15
    assert sent_at == [0, 70, 140]


def test_one_call_cannot_run_past_the_three_minutes(ai, clock):
    def groq(ids):
        clock.now += 50

    ai.groq = groq
    rate(PA[:10])
    assert [client.request_timeout for name, client in ai.clients if name == "groq"] == [180, 130]


def test_a_wait_that_does_not_fit_is_not_started(ai, clock):
    """Groq's daily limit asks for many minutes. Waiting three of them helps nobody."""
    ai.groq = lambda ids: wait_please(900)
    assert len(not_checked(rate())) == 51
    assert clock.sleeps == []


@pytest.mark.parametrize("error", [rate_limit(), RuntimeError("groq is down")])
def test_no_waiting_when_groq_does_not_say_how_long(ai, clock, error):
    ai.groq = lambda ids: error
    assert len(not_checked(rate(PA[:5]))) == 5
    assert clock.sleeps == []
    assert [name for name, _ in ai.calls].count("groq") == 2, "asked once more, as before"


# --- what the visitor is told ---

def test_the_caller_is_told_once_and_on_its_own_thread(ai, clock):
    """Streamlit only shows what the thread of the visitor's page writes."""
    ai.groq = groq_account(clock, tokens_per_call=2800)
    told = []
    rate(on_wait=lambda: told.append(threading.current_thread()))
    assert told == [threading.current_thread()]


def test_the_caller_is_told_while_it_waits_and_not_after(ai, clock, monkeypatch):
    told, in_time = threading.Event(), []
    answers = [wait_please(9)]
    ai.groq = lambda ids: answers.pop(0) if answers else None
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
    models.reply = lambda node, provider, text: (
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
    assert {client.request_timeout for _, client in ai.clients} == {None}


def test_a_slow_gemini_is_not_stopped(ai, clock):
    def gemini(ids):
        clock.now += 100

    ai.gemini = gemini
    assert not_checked(rate()) == []
    assert len(ai.calls) == 11


def test_the_screen_is_the_same_when_gemini_works(models, monkeypatch):  # noqa: F811
    import streamlit
    texts, real = [], streamlit.spinner
    monkeypatch.setattr(streamlit, "spinner", lambda text: texts.append(text) or real(text))
    analyze()
    assert texts == ["Checking your lease. This can take about a minute."]
    assert models.calls == [("rater", "openrouter")] * 3
