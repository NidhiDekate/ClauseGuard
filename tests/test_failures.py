# When a model call fails, the visitor must still get a full report.
#
# Two versions run on the same fakes. streamlit_app.py rates every paragraph
# (node "rater"). The API and frontend/app.py still use the old pipeline in
# src/agents/graph.py (nodes "reviewer", "calculator" and "classifier").
#
# Both model clients are faked, so nothing here uses the network or costs money.
# Run: python -m pytest tests/test_failures.py

import html
import json
import os
import re
import sys
from pathlib import Path

# Set before any app import. The app loads .env on import, and .env never
# overrides a value that is already set. So the tests use fake keys and send
# nothing to LangSmith.
os.environ["GROQ_API_KEY"] = "fake"
os.environ["OPENROUTER_API_KEY"] = "fake"
os.environ["OPENROUTER_BACKUP_API_KEY"] = "fake backup"
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

import httpx  # noqa: E402
import pytest  # noqa: E402
from groq import RateLimitError  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402
from langchain_groq import ChatGroq  # noqa: E402
from langchain_openai import ChatOpenAI  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
sys.path.append(str(ROOT / "src" / "agents"))
sys.path.append(str(ROOT / "src" / "rag"))

import graph  # noqa: E402
import guardrails  # noqa: E402
import logging_db  # noqa: E402
from splitter import split_lease  # noqa: E402

GOOD_REPLIES = {
    "type": '{"type": "terms and conditions"}',
    "reviewer": '{"best": 1, "reason": "it matches"}',
    "calculator": '{"flat_fee": 25, "daily_fee": 5, "grace_period_days": 3}',
    "classifier": '{"label": "concerning", "reason": "This could cost you money."}',
}
LATE_FEES = "late fees and rent payment terms"
FTC = (ROOT / "data/sample_docs/ftc_lease_sample.txt").read_text(encoding="utf-8")


def provider_of(client):
    """"openrouter" for the main key, "backup" for the backup key. Both go to the same address."""
    return {"fake": "openrouter", "fake backup": "backup"}[client.openai_api_key.get_secret_value()]


def rate_limit():
    response = httpx.Response(429, request=httpx.Request("POST", "https://example.test"))
    return RateLimitError("rate limit reached in organization org_SECRET",
                          response=response, body=None)


def asked(prompt_text):
    """The ids of the paragraphs in a rater prompt. The rules mention id="..." too."""
    return [i for i in re.findall(r'<paragraph id="(.*?)">', prompt_text) if i != "..."]


def rows(prompt_text, special=None, **normal):
    """A rater reply about every paragraph asked. special is {id: changes}, or
    {id: None} for a paragraph the model leaves out."""
    row = {"label": "concerning", "harm": "fixed_cost", "topics": [LATE_FEES],
           "reason": "This could cost you money.", **normal}
    special = special or {}
    return json.dumps([{"id": i, **row, **(special.get(i) or {})}
                       for i in asked(prompt_text) if special.get(i, {}) is not None])


def sorted_flags(prompt_text, worst=(), good=()):
    """A reply about every flag that has to be sorted. All are watch out, but the ones in good."""
    ids = [i for i in re.findall(r'<concern id="(.*?)">', prompt_text) if i != "..."]
    ids = [*worst, *(i for i in ids if i not in worst)]
    return json.dumps({"levels": [{"id": i, "level": "good_to_know" if i in good else "watch_out"} for i in ids]})


def node_for(prompt_text):
    if "You sort documents for ClauseGuard" in prompt_text:
        return "type"
    if "You sort the warnings of ClauseGuard" in prompt_text:
        return "picks"
    if asked(prompt_text):
        return "rater"
    if "choosing which retrieved clause" in prompt_text:
        return "reviewer"
    if "extract numeric fee terms" in prompt_text:
        return "calculator"
    return "classifier"


def good_reply(node, prompt_text):
    """The normal answer. The app asks about every document, so the fake AI has to know a lease."""
    if node == "type" and guardrails.is_a_lease(prompt_text.split("<document>")[-1]):
        return '{"type": "lease"}'
    if node == "picks":
        return sorted_flags(prompt_text)
    return GOOD_REPLIES.get(node) or rows(prompt_text)


@pytest.fixture
def models(monkeypatch):
    """Fake both providers. A test sets models.reply to change an answer.

    reply(node, provider, prompt_text) returns text, an exception to raise, or
    None for the normal good answer. models.calls lists every call made.
    """
    class Models:
        calls = []
        reply = staticmethod(lambda node, provider, text: None)

    fake = Models()
    fake.calls = []

    def invoke_on(provider_of):
        def invoke(self, prompt, config=None, **kwargs):
            provider = provider_of(self)
            text = prompt.to_string() if hasattr(prompt, "to_string") else "\n".join(m.content for m in prompt)
            node = node_for(text)
            fake.calls.append((node, provider))
            answer = fake.reply(node, provider, text)
            if not answer or (node == "type" and answer == "[]"):  # rows() about a call without paragraphs
                answer = good_reply(node, text)
            if isinstance(answer, Exception):
                raise answer
            return AIMessage(content=answer)
        return invoke

    async def one_clause_per_category(document_text, categories, k=3):
        return {c: [f"Clause text about {c}."] for c in categories}

    monkeypatch.setattr(ChatGroq, "invoke", invoke_on(lambda client: "groq"))
    monkeypatch.setattr(ChatOpenAI, "invoke", invoke_on(provider_of))
    monkeypatch.setattr(graph, "_search_all_categories", one_clause_per_category)
    monkeypatch.setattr(logging_db, "log_request", lambda *args, **kwargs: None)
    monkeypatch.setattr(guardrails, "_runs", {"day": None, "started": 0})  # a new day for every test
    monkeypatch.chdir(ROOT)
    return fake


def click(app, label):
    return next(b for b in app.button if b.label == label).click().run()


def start(app):
    return click(app, "Check my document")


def analyze():
    """The report of the FTC lease, the first of the two samples."""
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60).run()
    return start(app.radio[0].set_value("Use a sample").run())


def text_of(markup):
    """What the visitor reads in our own html: every block and every span on its own line."""
    markup = re.sub(r"<style>.*?</style>", "", markup, flags=re.DOTALL).replace("<br>", " ")
    markup = re.sub(r"</?(?:div|p|span|a|details|summary)\b[^>]*>", "\n", markup)
    markup = html.unescape(re.sub(r"<[^>]*>", "", markup))
    return "\n".join(line.strip() for line in markup.split("\n") if line.strip())


def page_html(app):
    return "".join(e.value for e in app.markdown if e.allow_html)


def page_text(app):
    """Everything the visitor can read, including crash messages."""
    parts = [e.label for e in app.expander]
    # the app escapes markdown with backslashes, which the browser does not show
    parts += [text_of(e.value) if e.allow_html else re.sub(r"\\([!-/:-@\[-`{-~])", r"\1", e.value) for e in app.markdown]
    for kind in ("caption", "warning", "info", "error", "code"):
        parts += [re.sub(r"\\([!-/:-@\[-`{-~])", r"\1", str(e.value)) for e in app.get(kind)]
    parts += [f"{e.message} {e.stack_trace}" for e in app.exception]
    return "\n".join(str(p) for p in parts)


def map_of(app):
    """[(number, level)] of every box on the map, in the order shown."""
    return [(html.unescape(number), level) for number, level in
            re.findall(r'title="Paragraph (.*?): (.*?)"', page_html(app))]


def clauses_of(app):
    """[(id, level, number, text)] of every paragraph in the agreement on the screen."""
    return [(i, level, html.unescape(number), text_of(body)) for level, i, number, body in re.findall(
        r'<div class="cg-para cg-(\w+)" id="(.*?)"><span class="cg-num">(.*?)</span><div class="cg-words">(.*?)</div>',
        page_html(app))]


def assert_full_report(app, lease=FTC):
    """Every paragraph of the lease is on the map and in the lease on the screen, with all its words."""
    assert not app.exception, app.exception[0].message
    paragraphs = split_lease(lease)
    numbers = ["Intro" if p.id == "intro" else p.id.removeprefix("piece ") for p in paragraphs]
    assert [i for i, _ in map_of(app)] == numbers
    clauses = clauses_of(app)
    assert [(i, number) for i, _, number, _ in clauses] == [(f"p-{n}", number) for n, number in enumerate(numbers)]
    for p, (_, _, _, text) in zip(paragraphs, clauses):
        # the number at the start stands beside the text, and is not repeated in it
        words = p.text.strip().removeprefix(f"{p.id}.").removeprefix(p.id)
        shown = "".join(text.replace("Show the rest of this paragraph", "").split())
        assert "".join(words.split()) in shown, p.id


# --- 1. a paragraph without a rating ---

def test_a_paragraph_with_no_rating_is_still_in_the_report(models):
    models.reply = lambda node, provider, text: rows(text, {"9": None})
    app = analyze()
    assert_full_report(app)
    assert dict(map_of(app))["9"] == "Not checked"
    text = page_text(app)
    assert "14\nparagraphs to read before signing. 14 of 15 were checked." in text
    assert "Read these yourself: 9." in text
    assert "If anyone removes any property belonging to Landlord" in text


@pytest.mark.parametrize("reply", ["I think this one is bad.", '[{"id": "1", "label": "conc', None])
def test_a_useless_reply_never_loses_the_lease(models, reply):
    models.reply = lambda node, provider, text: reply or rate_limit()
    app = analyze()
    assert_full_report(app)
    assert {label for _, label in map_of(app)} == {"Not checked"}
    assert "None of the 15 paragraphs could be checked." in page_text(app)
    assert "found nothing concerning" not in page_text(app)
    assert "did not find anything about" not in page_text(app)


def test_the_log_has_the_kind_of_a_provider_error_and_not_its_words(models, capsys):
    models.reply = lambda node, provider, text: rate_limit()
    app = analyze()
    assert_full_report(app)
    assert "org_SECRET" not in page_text(app)
    log = capsys.readouterr().out  # the kind of error is enough there too
    assert "RateLimitError 429" in log and "org_SECRET" not in log


# --- the old pipeline, which the API still uses ---

def old_report(text="A lease. " * 20):
    return graph.graph.invoke({"document_text": text, "document_type": "lease"})["decision_report"]


def test_bad_classifier_reply_still_gives_a_full_report(models):
    models.reply = lambda node, provider, text: (
        "I think this one is bad." if node == "classifier" and LATE_FEES in text else None)
    report = {f["category"]: f for f in old_report()}
    assert list(report) == graph.LEASE_CONCERN_CATEGORIES
    assert report[LATE_FEES]["status"] == "found_unclassified"
    assert report[LATE_FEES]["clause"] == f"Clause text about {LATE_FEES}."


@pytest.mark.parametrize("broken_node", ["reviewer", "classifier"])
def test_a_provider_error_never_stops_the_old_pipeline(models, broken_node):
    models.reply = lambda node, provider, text: rate_limit() if node == broken_node else None
    assert [f["category"] for f in old_report()] == graph.LEASE_CONCERN_CATEGORIES


def test_frontend_shows_failed_and_unrated_findings(monkeypatch, capsys):
    report = [
        {"category": "deposit", "status": "error", "note": "failed", "detail": "org_SECRET one"},
        {"category": "guests", "status": "found_unclassified", "clause": "Guest clause.",
         "detail": "org_SECRET two"},
        {"category": "repairs", "status": "found", "label": "neutral", "reason": "Fine.",
         "clause": "Repair clause."},
    ]

    class Response:
        status_code = 200

        def json(self):
            return {"decision_report": report}

    monkeypatch.setattr("requests.post", lambda *args, **kwargs: Response())
    monkeypatch.chdir(ROOT)
    app = AppTest.from_file(str(ROOT / "frontend" / "app.py"), default_timeout=60).run()
    app = click(click(app, "Load sample"), "Analyze")

    assert not app.exception, app.exception[0].message
    text = page_text(app)
    assert "deposit" in text and "Guest clause." in text and "Repair clause." in text
    assert "found, but could not be rated" in text.lower()
    assert "org_SECRET" not in text
    log = capsys.readouterr().out
    assert "org_SECRET one" in log and "org_SECRET two" in log


# --- 2. the calculator ---

def test_calculator_uses_the_backup_model_when_groq_is_limited(models):
    models.reply = lambda node, provider, text: (
        rate_limit() if node == "calculator" and provider == "groq" else None)
    report = old_report()
    assert len(report) == 8
    assert report[0]["fee_exposure_10_days_late"] == 75


def test_calculator_failure_only_drops_the_dollar_figure(models):
    models.reply = lambda node, provider, text: rate_limit() if node == "calculator" else None
    report = old_report()
    assert len(report) == 8
    assert report[0]["reason"] == "This could cost you money."
    assert not report[0].get("fee_exposure_10_days_late")


# --- 3. the backup model ---

def test_the_backup_model_shows_the_warning(models, capsys):
    models.reply = lambda node, provider, text: (
        RuntimeError("out of credit") if provider == "openrouter" else None)
    app = analyze()
    assert_full_report(app)
    assert ("One of the AI models was not available, so a backup model did its work. "
            "Results may differ from a normal run.") in page_text(app).replace("**", "")
    # the model names are for the log, not the visitor
    assert "sonnet" not in page_text(app) and "gemini" not in page_text(app)
    assert "backup model used: google/gemini-3.6-flash to anthropic/claude-sonnet-5.6" in capsys.readouterr().out
    # calls already under way still try gemini, the rest go straight to the backup
    assert 1 <= models.calls.count(("rater", "openrouter")) <= 3
    assert models.calls.count(("rater", "backup")) == 3
    assert not any(provider == "groq" for _, provider in models.calls)


def test_normal_run_shows_no_warning(models):
    app = analyze()
    assert_full_report(app)
    assert "backup model" not in page_text(app)
