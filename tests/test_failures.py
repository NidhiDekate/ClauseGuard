# When a model call fails, the visitor must still get a full report.
#
# Both model clients are faked, so nothing here uses the network or costs money.
# Run: python -m pytest tests/test_failures.py

import os
import re
import sys
from pathlib import Path

# Set before any app import. The app loads .env on import, and .env never
# overrides a value that is already set. So the tests use fake keys and send
# nothing to LangSmith.
os.environ["GROQ_API_KEY"] = "fake"
os.environ["OPENROUTER_API_KEY"] = "fake"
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

import graph  # noqa: E402
import guardrails  # noqa: E402
import llm  # noqa: E402
import logging_db  # noqa: E402

GOOD_REPLIES = {
    "reviewer": '{"best": 1, "reason": "it matches"}',
    "calculator": '{"flat_fee": 25, "daily_fee": 5, "grace_period_days": 3}',
    "classifier": '{"label": "concerning", "reason": "This could cost you money."}',
}
LATE_FEES = "late fees and rent payment terms"


def rate_limit():
    response = httpx.Response(429, request=httpx.Request("POST", "https://example.test"))
    return RateLimitError("rate limit reached in organization org_SECRET",
                          response=response, body=None)


def node_for(prompt_text):
    if "choosing which retrieved clause" in prompt_text:
        return "reviewer"
    if "extract numeric fee terms" in prompt_text:
        return "calculator"
    return "classifier"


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

    def invoke_on(provider):
        def invoke(self, prompt, config=None, **kwargs):
            text = prompt.to_string()
            node = node_for(text)
            fake.calls.append((node, provider))
            answer = fake.reply(node, provider, text) or GOOD_REPLIES[node]
            if isinstance(answer, Exception):
                raise answer
            return AIMessage(content=answer)
        return invoke

    async def one_clause_per_category(document_text, categories, k=3):
        return {c: [f"Clause text about {c}."] for c in categories}

    monkeypatch.setattr(ChatGroq, "invoke", invoke_on("groq"))
    monkeypatch.setattr(ChatOpenAI, "invoke", invoke_on("openrouter"))
    monkeypatch.setattr(graph, "_search_all_categories", one_clause_per_category)
    monkeypatch.setattr(logging_db, "log_request", lambda *args, **kwargs: None)
    monkeypatch.setattr(guardrails, "_runs", {"day": None, "started": 0})  # a new day for every test
    monkeypatch.chdir(ROOT)
    llm.reset_circuit_breaker()
    yield fake
    llm.reset_circuit_breaker()


def click(app, label):
    return next(b for b in app.button if b.label == label).click().run()


def analyze():
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60).run()
    return click(app, "Analyze")


def page_text(app):
    """Everything the visitor can read, including crash messages."""
    parts = [e.label for e in app.expander]
    for kind in ("markdown", "caption", "warning", "info", "error", "code"):
        parts += [e.value for e in app.get(kind)]
    parts += [f"{e.message} {e.stack_trace}" for e in app.exception]
    # the app escapes markdown with backslashes, which the browser does not show
    return re.sub(r"\\([!-/:-@\[-`{-~])", r"\1", "\n".join(str(p) for p in parts))


def assert_full_report(app):
    assert not app.exception, app.exception[0].message
    text = page_text(app)
    for category in graph.LEASE_CONCERN_CATEGORIES:
        assert category in text, f"{category} is missing from the report"


# --- 1. a finding without a label ---

def test_bad_classifier_reply_still_gives_a_full_report(models):
    models.reply = lambda node, provider, text: (
        "I think this one is bad." if node == "classifier" and LATE_FEES in text else None)
    app = analyze()
    assert_full_report(app)
    assert "found, but could not be rated" in page_text(app).lower()
    assert f"Clause text about {LATE_FEES}." in page_text(app)


@pytest.mark.parametrize("broken_node", ["reviewer", "classifier"])
def test_provider_errors_go_to_the_log_and_not_the_screen(models, capsys, broken_node):
    models.reply = lambda node, provider, text: rate_limit() if node == broken_node else None
    app = analyze()
    assert_full_report(app)
    assert "org_SECRET" not in page_text(app)
    assert "org_SECRET" in capsys.readouterr().out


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
    state = {"document_text": "A lease. " * 20, "document_type": "lease"}
    report = graph.graph.invoke(state)["decision_report"]
    assert len(report) == 8
    assert report[0]["fee_exposure_10_days_late"] == 75


def test_calculator_failure_only_drops_the_dollar_figure(models):
    models.reply = lambda node, provider, text: rate_limit() if node == "calculator" else None
    app = analyze()
    assert_full_report(app)
    assert "This could cost you money." in page_text(app)
    assert "Estimated exposure" not in page_text(app)


# --- 3. the classifier fallback ---

def test_classifier_fallback_shows_the_warning(models, capsys):
    models.reply = lambda node, provider, text: (
        RuntimeError("out of credit") if node == "classifier" and provider == "openrouter" else None)
    app = analyze()
    assert_full_report(app)
    assert ("One of the AI models was not available, so a backup model did its work. Results may "
            "differ from a normal run, and the second check may be weaker than usual.") in page_text(app)
    # the model names are for the log, not the visitor
    assert "gpt-oss" not in page_text(app) and "gemini" not in page_text(app)
    assert "backup model used: google/gemini-3.6-flash to openai/gpt-oss-120b" in capsys.readouterr().out
    # only recorded: every clause still tries gemini first, then gpt-oss
    assert models.calls.count(("classifier", "openrouter")) == 8
    assert models.calls.count(("classifier", "groq")) == 8


def test_normal_run_shows_no_warning(models):
    app = analyze()
    assert_full_report(app)
    assert "backup model" not in page_text(app)
