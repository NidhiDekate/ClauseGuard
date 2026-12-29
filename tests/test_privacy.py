# What leaves the app, and what it writes down: no tracing, only providers that keep
# nothing, a time limit for every call, what made the report, and no words of the document
# in a log or in an error on the screen.
#
# Models are faked. No network, no cost.
# Run: python -m pytest tests/test_privacy.py

import io
import os
import re
import sqlite3
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
import tomllib
from pypdf import PdfReader
from streamlit import config
from streamlit.testing.v1 import AppTest

from test_agreement_splitter import DOCUMENTS
from test_any_agreement import check
from test_backup import (AGREEMENT_MODEL, BACKUP, BACKUP_KEY, LEASE_MODEL, MAIN_KEY, rate_lease, rate_terms,  # noqa: F401
                         wire)
from test_export import downloads, squash  # noqa: F401
from test_failures import (FTC, ROOT, analyze, assert_full_report, logging_db, map_of, models, page_text,  # noqa: F401
                           rows)

import classify_clause
import document_types
import llm
import raters
import report_pdf
import reviewer
from version import APP_VERSION

REAL_LOG = logging_db.log_request  # the models fixture replaces it
NAMES = ("LANGSMITH_TRACING", "LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING", "LANGCHAIN_TRACING_V2")


# --- 1. no tracing ---

# in its own process, because tracing is decided when langchain is imported and first used.
# the real invoke() runs here, because that is where a trace would start.
TRACED = """
import socket, sys
def blocked(*args, **kwargs):
    raise OSError("no network in a test")
socket.socket.connect = socket.socket.connect_ex = socket.getaddrinfo = blocked
sys.path[:0] = ["tests", "src", "src/agents", "src/rag", "src/prompts"]
how, secrets = sys.argv[1:]

import no_tracing
if how == "not turned off":
    no_tracing.turn_off_tracing = lambda: None

if how == "api":
    import api.main
else:
    from streamlit import config
    config.set_option("secrets.files", [secrets])
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file("streamlit_app.py", default_timeout=60).run()

from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tracers import langchain as tracers
from langchain_openai import ChatOpenAI
traces, calls = [], []
def tracer(self, *args, **kwargs):
    traces.append(1)
    raise RuntimeError("a trace was started")
tracers.LangChainTracer.__init__ = tracer
def answer(self, messages, *args, **kwargs):
    calls.append(1)
    return ChatResult(generations=[ChatGeneration(message=AIMessage("[]"))])
ChatOpenAI._generate = answer

if how == "api":
    import llm
    llm.ask_once([("human", "The whole document.")], "test", 10, 10)
else:
    import logging_db
    logging_db.log_request = lambda *args, **kwargs: None
    app.radio[0].set_value("Use a sample").run()
    next(b for b in app.button if b.label == "Check my document").click().run()
    assert "report" in app.session_state.saved
print("calls", len(calls) > 0, "traces", len(traces) > 0)
"""


@pytest.mark.parametrize("how, traced", [("app", False), ("api", False), ("not turned off", True)])
def test_nothing_is_traced_when_everything_says_that_it_is_on(tmp_path, how, traced):
    """The last one shows that this test would see a trace."""
    secrets = tmp_path / "secrets.toml"
    secrets.write_text("".join(f'{name} = "true"\n' for name in NAMES), encoding="utf-8")
    env = {**os.environ, **dict.fromkeys(NAMES, "true"), "LANGSMITH_API_KEY": "fake"}
    done = subprocess.run([sys.executable, "-c", TRACED, how, str(secrets)], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=120)
    assert done.stdout.strip().endswith(f"calls True traces {traced}"), done.stdout + done.stderr


def test_secrets_alone_do_not_turn_it_on(models, monkeypatch, tmp_path):  # noqa: F811
    """On Streamlit Cloud there is no environment variable, only the secret."""
    for name in NAMES:
        monkeypatch.setenv(name, "")  # so that it is put back after the test
        monkeypatch.delenv(name)
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60)
    for name in NAMES:
        app.secrets[name] = "true"
    app.run()
    assert not app.exception and {os.environ[name] for name in NAMES} == {"false"}


# --- 2. only providers that keep nothing ---

DENY = {"data_collection": "deny"}


def test_every_call_says_that_nothing_may_be_kept(wire):  # noqa: F811
    wire.refuse = lambda key: (402, {"error": {"message": "no money"}}) if key == MAIN_KEY else None
    rate_lease()
    rate_terms()
    document_types.find_type("Some text.")
    assert {(call["model"], call["key"]) for call in wire.sent} == {
        (LEASE_MODEL, MAIN_KEY), (AGREEMENT_MODEL, MAIN_KEY), (BACKUP, BACKUP_KEY)}
    assert all(call["provider"] == DENY for call in wire.sent)


def test_the_older_api_says_it_too(wire, monkeypatch):  # noqa: F811
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(classify_clause, "MODEL_PROVIDER", "openrouter")
    monkeypatch.setattr(reviewer, "REVIEWER_PROVIDER", "openrouter")
    for ask in (lambda: classify_clause.classify_clause("A clause."),
                lambda: reviewer.select_best_clause("deposit", ["A clause."])):
        with pytest.raises(Exception):
            ask()  # the fake answer is not one that they can use
    assert len(wire.sent) >= 2 and all(call["provider"] == DENY for call in wire.sent)


@pytest.mark.parametrize("status", [404, 503])
def test_no_allowed_provider_is_a_normal_failed_call(wire, status):  # noqa: F811
    none = (status, {"error": {"message": "No provider fits your data policy", "code": status}})
    wire.refuse = lambda key: none if key == MAIN_KEY else None
    result, fallbacks = rate_lease()
    assert {r.label for r in result.ratings} == {"neutral"} and [f["used"] for f in fallbacks] == [BACKUP]
    wire.refuse = lambda key: none
    result, _ = rate_lease()
    assert len(result.failed) == len(result.ratings)


# --- 3. a call that hangs ---

@pytest.fixture
def hangs(models, monkeypatch):  # noqa: F811
    """hangs(node, provider) says which calls never answer. A minute takes a fifth of a second."""
    let_go, limits, real = threading.Event(), [], llm._within

    def within(seconds, call):
        limits.append(seconds)
        return real(seconds / 300, call)

    def set_up(which):
        def reply(node, provider, text):
            if which(node, provider):
                let_go.wait(60)
                raise RuntimeError("the test is over")
        models.reply = reply
        return limits

    monkeypatch.setattr(llm, "_within", within)
    yield set_up
    let_go.set()


def lease():
    return analyze()


def terms():
    return check(DOCUMENTS["terms"])  # with the call for the kind of document


@pytest.mark.parametrize("start", [lease, terms])
def test_when_the_main_model_never_answers_the_backup_does_it(hangs, start):
    limits = hangs(lambda node, provider: provider == "openrouter")
    app = start()
    assert not app.exception and "a backup model did its work" in page_text(app)
    assert "Not checked" not in {label for _, label in map_of(app)}
    assert 180 in limits and max(limits) <= 180


@pytest.mark.parametrize("start", [lease, terms])
def test_when_no_model_ever_answers_there_is_still_a_report(hangs, start):
    hangs(lambda node, provider: True)
    app = start()
    assert not app.exception
    assert "Nothing was checked. None of the AI models worked." in page_text(app).replace("**", "")
    assert {label for _, label in map_of(app)} == {"Not checked"}


def test_an_answer_that_only_drips_is_stopped_too():
    """The limit of the client starts again with every byte. Ours does not."""
    def drip():
        for _ in range(100):
            time.sleep(0.05)

    start = time.monotonic()
    with pytest.raises(TimeoutError):
        llm._within(0.2, drip)
    assert time.monotonic() - start < 2


def test_a_call_in_time_gives_its_answer_or_its_own_error():
    assert llm._within(5, lambda: "yes") == "yes"
    with pytest.raises(ZeroDivisionError):
        llm._within(5, lambda: 1 / 0)


# --- 4. what made this report ---

@pytest.mark.parametrize("start, model, prompt", [(lease, LEASE_MODEL, "v9"), (terms, AGREEMENT_MODEL, "g2")])
def test_the_pdf_ends_with_what_made_it(models, downloads, start, model, prompt):  # noqa: F811
    start()
    pages = [squash(p.extract_text()) for p in PdfReader(io.BytesIO(downloads[-1]["data"])).pages]
    line = f"Main model: {model}. Prompt: {prompt}. ClauseGuard version: {APP_VERSION}."
    assert line in pages[-1] and " ".join(pages).count("Main model:") == 1
    assert re.fullmatch(r"ClauseGuard report\. Not legal advice\. ?Page \d+ of \d+", pages[-1].split(line)[1].strip())


def test_the_line_never_needs_a_new_page():
    from test_long_report import Rating, TERMS, build_agreement_report, split_agreement
    for count in range(1, 61, 3):
        pieces = split_agreement("\n\n".join(f"{n}. RULE {n}. You pay." for n in range(1, count + 1)))
        report = build_agreement_report([Rating(p.id, p.text, "neutral", None, ("other",), "Fine.") for p in pieces],
                                        pieces, TERMS)
        without, with_it = (len(PdfReader(io.BytesIO(report_pdf.make_pdf("x", "today", 1.0, report, line))).pages)
                            for line in ("", "Main model: x."))
        assert without == with_it


OLD_TABLE = """CREATE TABLE requests (id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT, document_type TEXT,
    document_length INTEGER, num_categories INTEGER, num_concerning INTEGER, num_neutral INTEGER,
    num_favorable INTEGER, num_not_addressed INTEGER, latency_seconds REAL, error TEXT)"""


@pytest.fixture
def log(models, monkeypatch, tmp_path):  # noqa: F811
    """The real request log, in a file of its own. log.rows() reads it."""
    class Log:
        path = tmp_path / "logs" / "requests.db"

        @classmethod
        def rows(cls):
            conn = sqlite3.connect(cls.path)
            conn.row_factory = sqlite3.Row
            found = [dict(row) for row in conn.execute("SELECT * FROM requests ORDER BY id")]
            conn.close()
            return found

        @classmethod
        def from_an_older_version(cls):
            cls.path.parent.mkdir()
            conn = sqlite3.connect(cls.path)
            conn.execute(OLD_TABLE)
            conn.execute("INSERT INTO requests (document_type, num_concerning) VALUES ('lease', 7)")
            conn.commit()
            conn.close()

    monkeypatch.setattr(logging_db, "DB_PATH", Log.path)
    monkeypatch.setattr(logging_db, "log_request", REAL_LOG)
    return Log


@pytest.mark.parametrize("older", [False, True], ids=["new file", "file of an older version"])
def test_the_log_says_what_made_the_report(log, older):
    if older:
        log.from_an_older_version()
    assert_full_report(lease())
    terms()
    *before, a, b = log.rows()
    assert [(r["num_concerning"], r["main_model"]) for r in before] == ([(7, None)] if older else [])
    assert (a["main_model"], a["prompt_version"], a["app_version"]) == (LEASE_MODEL, "v9", APP_VERSION)
    assert (b["main_model"], b["prompt_version"], b["app_version"]) == (AGREEMENT_MODEL, "g2", APP_VERSION)
    assert a["num_categories"] == a["num_concerning"] == 15 and a["error"] is None


def test_two_visitors_can_change_an_older_file_at_once(log):
    log.from_an_older_version()
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda n: REAL_LOG("lease", n, [], 1.0, app_version="1.0"), range(16)))
    assert len(log.rows()) == 17


def test_a_log_that_cannot_be_written_does_not_cost_the_report(log, monkeypatch, capsys):
    def broken(*args, **kwargs):
        raise sqlite3.OperationalError("SECRET WORDS")

    monkeypatch.setattr(logging_db, "log_request", broken)
    assert_full_report(lease())
    said = capsys.readouterr().out
    assert "[request not logged: OperationalError]" in said and "SECRET" not in said


# --- 5. errors ---

SECRET = "Zebra Lane 42"  # words of a document
CALL = re.compile(r"  \[call: (rater|document type|read first)( on the backup)?, "
                  r"(paragraphs not counted|\d+ paragraphs?), \d+\.\ds, "
                  r"(tokens: (?:\d+|\?) in, (?:\d+|\?) out, (?:\d+|\?) of those for thinking|failed: \w+( \d+)?)\]")


def call_lines(said):
    """[(step, backup, paragraphs, how it ended)]. Every line about a call has this exact form."""
    lines = [line for line in said.split("\n") if "[call" in line]
    assert all(CALL.fullmatch(line) for line in lines), lines
    return [CALL.fullmatch(line).group(1, 2, 3, 4) for line in lines]


def test_every_call_is_one_line_in_the_server_log(wire, monkeypatch, capsys):  # noqa: F811
    """With the tokens as they come from OpenRouter, through the real client."""
    from test_backup import http
    real = http.Client.send

    def send(self, request, **kwargs):
        response = real(self, request, **kwargs)
        if response.status_code != 200:
            return response
        usage = {"prompt_tokens": 3210, "completion_tokens": 1450, "total_tokens": 4660,
                 "completion_tokens_details": {"reasoning_tokens": 900}}
        return http.Response(200, request=request, json={**response.json(), "usage": usage})

    monkeypatch.setattr(http.Client, "send", send)
    used = "tokens: 3210 in, 1450 out, 900 of those for thinking"
    rate_lease()
    assert sorted(call_lines(capsys.readouterr().out)) == [("rater", None, "5 paragraphs", used)] * 3
    document_types.find_type(SECRET)
    said = capsys.readouterr().out
    assert call_lines(said) == [("document type", None, "paragraphs not counted", used)] and SECRET not in said
    monkeypatch.setattr(raters, "WORKERS", 1)
    wire.refuse = lambda key: (402, {"error": {"message": SECRET}}) if key == MAIN_KEY else None
    rate_lease()
    said = capsys.readouterr().out
    assert call_lines(said) == [("rater", None, "5 paragraphs", "failed: APIStatusError 402"),
                                *[("rater", " on the backup", "5 paragraphs", used)] * 3] and SECRET not in said


def test_the_line_of_what_to_read_first_and_of_a_call_without_tokens(models, capsys):  # noqa: F811
    from test_long_report import long_agreement
    models.reply = lambda node, provider, text: rows(text, first=True, reason=SECRET) if node == "rater" else None
    check(long_agreement(5) + "\n\n" + SECRET)
    said = capsys.readouterr().out
    lines, none = call_lines(said), "tokens: ? in, ? out, ? of those for thinking"
    raters_, others = [x for x in lines if x[0] == "rater"], [x for x in lines if x[0] != "rater"]
    count = sum(int(x[2].split()[0]) for x in raters_)
    assert others == [("document type", None, "paragraphs not counted", none),
                      ("read first", None, f"{count} paragraphs", none)] and count > 12
    assert SECRET not in said


def test_a_call_that_hangs_has_a_line_too(hangs, capsys):
    hangs(lambda node, provider: provider == "openrouter")
    lease()
    assert ("rater", None, "5 paragraphs", "failed: TimeoutError") in call_lines(capsys.readouterr().out)


def test_a_visitor_never_sees_code_or_a_path(tmp_path):
    settings = tomllib.loads((ROOT / ".streamlit/config.toml").read_text(encoding="utf-8"))
    before = config.get_option("client.showErrorDetails")
    script = tmp_path / "broken.py"
    script.write_text(f"raise ValueError('{SECRET}')", encoding="utf-8")
    try:
        config.set_option("client.showErrorDetails", settings["client"]["showErrorDetails"])
        [error] = AppTest.from_file(str(script)).run().exception
    finally:
        config.set_option("client.showErrorDetails", before)
    shown = str(error.proto)
    assert not list(error.stack_trace) and error.message
    for hidden in (SECRET, "broken.py", "ValueError", str(tmp_path)):
        assert hidden not in shown


def test_a_broken_pdf_prints_no_words_of_the_document(models, monkeypatch, capsys):  # noqa: F811
    def broken(*args, **kwargs):
        raise ValueError(SECRET)

    monkeypatch.setattr(report_pdf, "make_pdf", broken)
    app = lease()
    assert_full_report(app)
    assert "The PDF could not be made." in page_text(app)
    said = capsys.readouterr().out
    assert "[PDF failed: ValueError]" in said and SECRET not in said


@pytest.mark.parametrize("what", ["the error", "the answer", "a made-up id"])
def test_no_failed_call_prints_words_of_the_document(models, capsys, what):  # noqa: F811
    """A provider can repeat what it refused, and the AI can answer with anything."""
    def reply(node, provider, text):
        if what == "the error":
            return RuntimeError(SECRET)
        if what == "the answer":
            return f"I read: {SECRET}"
        return rows(text)[:-1] + f', {{"id": "{SECRET}", "label": "neutral"}}]' if node == "rater" else None

    models.reply = reply
    app = terms()
    assert not app.exception
    said = "".join(capsys.readouterr())
    assert "[rating" in said and SECRET not in said


def test_no_failed_call_of_what_to_read_first_prints_words(models, capsys):  # noqa: F811
    from read_first import pick_first
    from test_long_report import Rating, TERMS, long_agreement, split_agreement
    pieces = split_agreement(long_agreement(5))
    ratings = [Rating(p.id, p.text, "concerning", "right", ("other",), "Bad.") for p in pieces]
    models.reply = lambda node, provider, text: f"I read: {SECRET}"
    picks, rule_chose = pick_first(ratings, pieces, TERMS)
    assert len(picks) == 12 and rule_chose
    said = capsys.readouterr().out
    assert "[what to read first was not chosen by the AI: ValueError]" in said


def test_the_older_api_gives_no_words_of_an_error(models, capsys):  # noqa: F811
    from test_failures import old_report
    models.reply = lambda node, provider, text: RuntimeError(SECRET)
    assert "RuntimeError" in str(old_report()) and SECRET not in str(old_report())
    models.reply = lambda node, provider, text: f"I read: {SECRET}" if node in ("classifier", "calculator") else None
    assert SECRET not in str(old_report()) and SECRET not in capsys.readouterr().out
