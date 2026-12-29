# Which model answered, and what the visitor is told about it, belongs to one run.
#
# Models are faked, see test_failures.py. No network, no cost.
# Run: python -m pytest tests/test_fallback.py

import threading

import pytest
from streamlit.runtime import Runtime

from test_failures import (ROOT, FTC, analyze, asked, assert_full_report, click, models,  # noqa: F401
                           page_text, rate_limit, start)
from test_screen import choose, open_app

import classify_clause as cc
import raters

BACKUP = "One of the AI models was not available, so a backup model did its work."


# --- two visitors at the same time ---

@pytest.fixture
def two_visitors(models, monkeypatch):  # noqa: F811
    """Visitor A analyzes the FTC sample and visitor B the PA sample, on the real
    screen. B's whole run happens while A is stopped in the middle of its own.

    broken is whose Gemini calls fail. pause_at(provider) picks the call of A
    during which B runs. calls lists (visitor, provider) in order.
    """
    class Visitors:
        broken, calls, b, paused = None, [], None, threading.Event()

        @staticmethod
        def pause_at(provider):
            return True

        @staticmethod
        def of(visitor):
            return [provider for who, provider in Visitors.calls if who == visitor]

    Visitors.calls = []

    def run_b():
        # AppTest clears this global when a session ends. A is still open, so put it back.
        runtime_of_a = Runtime._instance
        try:
            app = choose(open_app(), "Use a sample")
            app = app.selectbox[0].set_value("PA lease template").run()
            Visitors.b = start(app)
        except BaseException as e:
            Visitors.b = e
        finally:
            Runtime._instance = runtime_of_a

    lock = threading.Lock()

    def reply(node, provider, text):
        if node == "type":  # it comes before the run, and has no paragraphs that say whose it is
            return None
        who = "A" if set(asked(text)) <= FTC_IDS else "B"
        Visitors.calls.append((who, provider))
        if who == "A" and Visitors.pause_at(provider):
            with lock:  # A's other worker threads wait here too
                if not Visitors.paused.is_set():
                    Visitors.paused.set()
                    thread = threading.Thread(target=run_b, daemon=True)
                    thread.start()
                    thread.join(20)
        if who == Visitors.broken and provider == "openrouter":
            return rate_limit()

    # one call at a time, so the order of a visitor's calls is known
    monkeypatch.setattr(raters, "WORKERS", 1)
    models.reply = reply
    return Visitors


FTC_IDS = {"intro", *(str(n) for n in range(1, 15))}
PA = (ROOT / "data/sample_docs/pa_lease_sample.txt").read_text(encoding="utf-8")


def finished(app, lease=FTC):
    assert not isinstance(app, BaseException), app
    assert app is not None, "visitor B never ran"
    assert_full_report(app, lease)
    return page_text(app)


def test_a_failure_in_one_run_does_not_touch_a_healthy_run(two_visitors):
    two_visitors.broken = "B"
    a = finished(analyze())
    b = finished(two_visitors.b, PA)
    assert BACKUP in b
    assert BACKUP not in a, "A was warned about B's failure"
    assert two_visitors.of("A") == ["openrouter"] * 3, "B's failure changed A's models"


def test_a_healthy_run_does_not_erase_the_failure_of_another(two_visitors):
    two_visitors.broken = "A"
    # stop A on the backup model, so it has no chance to record the failure again
    two_visitors.pause_at = lambda provider: provider == "backup"
    a = finished(analyze())
    b = finished(two_visitors.b, PA)
    assert BACKUP in a, "B's run erased A's warning"
    assert BACKUP not in b, "B was warned about A's failure"
    assert two_visitors.of("A") == ["openrouter"] + ["backup"] * 3, "A forgot that Gemini had failed"
    assert set(two_visitors.of("B")) == {"openrouter"}


def test_the_next_run_starts_clean(models):  # noqa: F811
    models.reply = lambda node, provider, text: rate_limit() if provider == "openrouter" else None
    app = analyze()
    assert BACKUP in page_text(app)
    models.reply = lambda node, provider, text: None
    models.calls.clear()
    app = start(choose(app, "Use a sample"))
    assert BACKUP not in page_text(app)
    assert models.calls == [("rater", "openrouter")] * 3


def test_the_api_forgets_a_failure_after_the_request(models, monkeypatch):  # noqa: F811
    import sys
    sys.path.append(str(ROOT))
    import api.main
    from fastapi.testclient import TestClient

    monkeypatch.setattr(api.main, "log_request", lambda *args, **kwargs: None)
    client = TestClient(api.main.app)
    models.reply = lambda node, provider, text: rate_limit() if provider == "groq" else None
    assert client.post("/analyze", json={"document_text": FTC}).status_code == 200
    assert ("calculator", "groq") not in models.calls, "one request must remember its own failure"
    models.reply = lambda node, provider, text: None
    models.calls.clear()
    assert client.post("/analyze", json={"document_text": FTC}).status_code == 200
    assert models.calls.count(("reviewer", "groq")) == 8


# --- the classifier ---

CLASSIFIER, CLASSIFIER_BACKUP = ("classifier", "openrouter"), ("classifier", "groq")


def test_once_gemini_fails_the_rest_of_the_run_uses_the_backup(models):  # noqa: F811
    from llm import fallback_run

    models.reply = lambda node, provider, text: (
        RuntimeError("out of credit") if provider == "openrouter" else None)
    with fallback_run() as fallbacks:
        for _ in range(3):
            assert cc.classify_clause("A clause.")["label"] == "concerning"
    assert models.calls == [CLASSIFIER, CLASSIFIER_BACKUP, CLASSIFIER_BACKUP, CLASSIFIER_BACKUP]
    assert fallbacks == [{"label": "classifier", "wanted": "google/gemini-3.6-flash",
                          "used": "openai/gpt-oss-120b", "error": "RuntimeError"}]


def test_the_classifier_has_no_rate_limit_branch_of_its_own():
    assert not hasattr(cc, "RateLimitError")


# These pass before the change as well. They hold the behaviour still.

def test_outside_a_run_one_failure_is_not_remembered(models):  # noqa: F811
    """An evaluation loops over many clauses. One failed call must not send the
    rest of them to another model and score that model under the wrong name."""
    failed = []

    def fail_once(node, provider, text):
        if provider == "openrouter" and not failed:
            failed.append(1)
            return RuntimeError("one bad moment")

    models.reply = fail_once
    for _ in range(3):
        cc.classify_clause("A clause.")
    assert models.calls == [CLASSIFIER, CLASSIFIER_BACKUP, CLASSIFIER, CLASSIFIER]


def test_a_missing_key_stops_instead_of_scoring_the_backup(models, monkeypatch):  # noqa: F811
    monkeypatch.delenv("OPENROUTER_API_KEY")
    with pytest.raises(KeyError, match="OPENROUTER_API_KEY"):
        cc.classify_clause("A clause.")
    assert models.calls == []


def test_the_provider_is_the_one_read_at_the_start(models, monkeypatch):  # noqa: F811
    """eval_models.py changes this variable while running, and today that has no
    effect. If it started to, published results could change."""
    monkeypatch.setenv("CLAUSEGUARD_PROVIDER", "groq")
    cc.classify_clause("A clause.", model_name="openai/gpt-oss-20b")
    assert models.calls == [CLASSIFIER]


def test_no_backup_when_the_backup_is_the_model_that_failed(models):  # noqa: F811
    models.reply = lambda node, provider, text: rate_limit()
    with pytest.raises(type(rate_limit())):
        cc.classify_clause("A clause.", model_name="openai/gpt-oss-120b")
    assert models.calls == [CLASSIFIER]


def test_backup_can_be_turned_off(models, monkeypatch):  # noqa: F811
    import llm
    monkeypatch.setattr(llm, "FALLBACK_MODEL", "")
    monkeypatch.setattr(cc, "FALLBACK_MODEL", "", raising=False)
    models.reply = lambda node, provider, text: rate_limit()
    with pytest.raises(type(rate_limit())):
        cc.classify_clause("A clause.")
    assert models.calls == [CLASSIFIER]


def test_backup_can_be_turned_off_in_the_env_file(tmp_path):
    """In a new process, because the setting is read on import."""
    import os
    import shutil
    import subprocess
    import sys
    shutil.copytree(ROOT / "src", tmp_path / "src", ignore=shutil.ignore_patterns("__pycache__"))
    (tmp_path / ".env").write_text("CLAUSEGUARD_FALLBACK=\n")
    env = {k: v for k, v in os.environ.items() if k != "CLAUSEGUARD_FALLBACK"}
    code = "import sys; sys.path.append('src/prompts'); import classify_clause, llm; print(repr(llm.FALLBACK_MODEL))"
    out = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert out.stdout.strip() == "''", out.stderr[-500:]
