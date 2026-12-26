# Which model does what, and what happens when one of them fails. The real clients
# run here: only the last step, sending the request, is faked. So these tests see the
# key, the address and every setting that would really go out.
#
# No network, no cost.
# Run: python -m pytest tests/test_backup.py

import json
import re

import openai
import pytest

from test_agreement_splitter import DOCUMENTS
from test_any_agreement import read_as, check
from test_export import downloads, pdf_text  # noqa: F401
from test_failures import (FTC, analyze, assert_full_report, map_of, models, page_text, rate_limit,  # noqa: F401
                           rows)
from test_final_test import tool  # noqa: F401
from test_raters import row

import document_types
import llm
import raters
from agreement_splitter import split_agreement
from document_types import TERMS
from splitter import split_lease

http = openai._base_client.httpx2  # the library that openai sends with
LEASE_MODEL, AGREEMENT_MODEL, BACKUP = "google/gemini-3.6-flash", "google/gemini-3.8-flash", "anthropic/claude-sonnet-5.6"
MAIN_KEY, BACKUP_KEY = "Bearer fake", "Bearer fake backup"
NO_MONEY = (402, {"error": {"message": "This request requires more credits", "code": 402}})


@pytest.fixture
def wire(monkeypatch):
    """wire.sent lists every request. wire.refuse(key) returns (status, body) to refuse it, or None."""
    class Wire:
        sent = []
        refuse = staticmethod(lambda key: None)

    Wire.sent = []

    def send(self, request, **kwargs):
        body, key = json.loads(request.read()), request.headers["authorization"]
        Wire.sent.append({"url": str(request.url), "key": key, **body})
        if refused := Wire.refuse(key):
            return http.Response(refused[0], json=refused[1], request=request)
        ids = re.findall(r'<paragraph id="(.*?)">', body["messages"][-1]["content"])
        text = json.dumps([row(i) for i in ids]) if ids else '{"type": "privacy policy"}'
        return http.Response(200, request=request, json={
            "id": "x", "object": "chat.completion", "created": 1, "model": body["model"],
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}]})

    monkeypatch.setattr(http.Client, "send", send)
    return Wire


def who(wire):
    return {(call["model"], call["key"], call.get("temperature", "none sent")) for call in wire.sent}


def rate_lease():
    with llm.fallback_run() as fallbacks:
        return raters.rate_lease(split_lease(FTC), "C"), fallbacks


def rate_terms():
    with llm.fallback_run() as fallbacks:
        return raters.rate_agreement(split_agreement(DOCUMENTS["terms"]), TERMS, "C"), fallbacks


# --- the main models ---

def test_a_lease_stays_on_its_own_model(wire):
    result, fallbacks = rate_lease()
    assert who(wire) == {(LEASE_MODEL, MAIN_KEY, 0)} and len(wire.sent) == 3
    assert {r.label for r in result.ratings} == {"neutral"} and fallbacks == []


def test_other_agreements_and_the_type_check_use_the_new_model(wire):
    rate_terms()
    assert document_types.find_type("Some text.").choice == "Privacy policy"
    assert who(wire) == {(AGREEMENT_MODEL, MAIN_KEY, 0)}


def test_the_two_models_are_two_settings(wire, monkeypatch):
    monkeypatch.setattr(llm, "AGREEMENT_MODEL", "some/other")
    rate_lease()
    assert who(wire) == {(LEASE_MODEL, MAIN_KEY, 0)}
    # what evaluation/final_test.py looks at has to be what a lease really uses
    assert llm.DEFAULT_MODEL == LEASE_MODEL


def test_the_old_setting_for_a_lease_does_not_move_agreements(wire, monkeypatch):
    monkeypatch.setenv("CLAUSEGUARD_MODEL", "some/other")
    monkeypatch.setenv("CLAUSEGUARD_PROVIDER", "groq")
    rate_terms()
    document_types.find_type("Some text.")
    assert who(wire) == {(AGREEMENT_MODEL, MAIN_KEY, 0)}


# --- the backup ---

@pytest.mark.parametrize("rate", [rate_lease, rate_terms])
def test_the_backup_works_when_the_main_key_has_no_money(wire, rate):
    wire.refuse = lambda key: NO_MONEY if key == MAIN_KEY else None
    result, fallbacks = rate()
    assert {r.label for r in result.ratings} == {"neutral"} and result.failed == []
    backup = [call for call in wire.sent if call["key"] == BACKUP_KEY]
    assert {call["model"] for call in backup} == {BACKUP} and len(backup) == 3
    assert not any({"temperature", "top_p", "seed"} & set(call) for call in backup), "it accepts no temperature"
    assert {call["url"] for call in wire.sent} == {"https://openrouter.ai/api/v1/chat/completions"}
    assert {f["used"] for f in fallbacks} == {BACKUP}


def test_the_backup_gets_the_same_question_as_the_main_model(wire):
    rate_terms()
    before = [[call["messages"], call["max_completion_tokens"]] for call in wire.sent]
    wire.sent.clear()
    wire.refuse = lambda key: NO_MONEY if key == MAIN_KEY else None
    rate_terms()
    after = [[call["messages"], call["max_completion_tokens"]] for call in wire.sent if call["key"] == BACKUP_KEY]
    assert sorted(after, key=str) == sorted(before, key=str)


def test_the_backup_works_without_the_main_key(wire, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY")
    result, _ = rate_terms()
    assert {r.label for r in result.ratings} == {"neutral"}
    assert who(wire) == {(BACKUP, BACKUP_KEY, "none sent")}


def test_the_type_check_has_the_backup_too(wire):
    wire.refuse = lambda key: NO_MONEY if key == MAIN_KEY else None
    assert document_types.find_type("Some text.").choice == "Privacy policy"
    assert [call["key"] for call in wire.sent] == [MAIN_KEY, BACKUP_KEY]


# --- no backup ---

@pytest.mark.parametrize("missing", ["the key", "an empty key", "turned off"])
def test_without_a_backup_nothing_else_is_asked(wire, monkeypatch, missing):
    if missing == "turned off":
        monkeypatch.setattr(llm, "FALLBACK_MODEL", "")
    elif missing == "the key":
        monkeypatch.delenv("OPENROUTER_BACKUP_API_KEY")
    else:
        monkeypatch.setenv("OPENROUTER_BACKUP_API_KEY", " ")
    wire.refuse = lambda key: NO_MONEY
    result, fallbacks = rate_lease()
    assert {call["key"] for call in wire.sent} == {MAIN_KEY}
    assert result.failed == [p.id for p in split_lease(FTC)] and fallbacks == []


def test_the_app_starts_without_the_backup_key_and_says_so_once(models, monkeypatch, capsys):  # noqa: F811
    monkeypatch.delenv("OPENROUTER_BACKUP_API_KEY")
    llm.say_if_no_backup.cache_clear()
    app = analyze()
    assert_full_report(app)
    log = capsys.readouterr().out
    assert log.count("no backup model") == 1 and "OPENROUTER_BACKUP_API_KEY" in log
    assert "backup" not in page_text(app)
    llm.say_if_no_backup.cache_clear()
    monkeypatch.setenv("OPENROUTER_BACKUP_API_KEY", "fake backup")
    analyze()
    assert "no backup model" not in capsys.readouterr().out
    llm.say_if_no_backup.cache_clear()


def test_the_final_test_never_reaches_the_backup(tool, monkeypatch):  # noqa: F811
    """evaluation/final_test.py turns the backup off through llm.FALLBACK_MODEL. It must work
    for this backup too, or a failed call would be scored as an answer of the lease model."""
    import test_final_test as t
    from langchain_openai import ChatOpenAI
    asked, real = [], ChatOpenAI.invoke

    def invoke(self, *args, **kwargs):
        asked.append((self.model_name, self.openai_api_key.get_secret_value()))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(ChatOpenAI, "invoke", invoke)
    tool.app = t.fail_on("B", 1)
    tool.run("--run")
    assert set(asked) == {(LEASE_MODEL, "fake")} and not tool.public.exists()


# --- both fail ---

BACKUP_LINE = "a backup model did its work"


@pytest.mark.parametrize("start", [analyze, lambda: check(DOCUMENTS["terms"], "Terms and conditions")], ids=["lease", "terms"])
def test_when_both_fail_the_report_says_so(models, downloads, start):  # noqa: F811
    models.reply = lambda node, provider, text: RuntimeError("down in organization org_SECRET")
    app = start()
    for text in (page_text(app).replace("**", ""), pdf_text(downloads[-1])):
        assert "Nothing was checked. None of the AI models worked." in text
        assert BACKUP_LINE not in text, "it did not"
        assert "org_SECRET" not in text
    assert {label for _, label in map_of(app)} == {"Not checked"}


LIMIT = ("ClauseGuard has reached its limit for today. Please try again tomorrow. "
         "This says nothing about your document.")
NOTHING = "Nothing was checked."


class Failed(Exception):
    def __init__(self, status):
        super().__init__("org_SECRET")
        self.status_code = status


def failed(status):
    return rate_limit() if status == 429 else TimeoutError("org_SECRET") if status is None else Failed(status)


LEASE_OR_TERMS = pytest.mark.parametrize(
    "start", [analyze, lambda: check(DOCUMENTS["terms"], "Terms and conditions")], ids=["lease", "terms"])


@LEASE_OR_TERMS
@pytest.mark.parametrize("main, backup", [(402, 402), (403, 429), (429, 403), (402, 429)])
def test_when_both_refuse_for_money_or_a_limit_the_report_says_so(models, downloads, start, main, backup):  # noqa: F811
    models.reply = lambda node, provider, text: failed(main if provider == "openrouter" else backup)
    app = start()
    for text in (page_text(app).replace("**", ""), pdf_text(downloads[-1])):
        assert LIMIT in text and NOTHING not in text and "org_SECRET" not in text
    assert {label for _, label in map_of(app)} == {"Not checked"}


@LEASE_OR_TERMS
@pytest.mark.parametrize("main, backup", [(402, 500), (503, 429), (402, None), (None, 402), (401, 401), (404, 402), (500, 500)])
def test_any_other_failure_keeps_its_message(models, downloads, start, main, backup):  # noqa: F811
    models.reply = lambda node, provider, text: failed(main if provider == "openrouter" else backup)
    app = start()
    for text in (page_text(app).replace("**", ""), pdf_text(downloads[-1])):
        assert f"{NOTHING} None of the AI models worked." in text and "limit for today" not in text


def test_the_limit_is_only_said_when_nothing_was_checked(models, monkeypatch):  # noqa: F811
    monkeypatch.setattr(raters, "WORKERS", 1)
    models.reply = lambda node, provider, text: failed(402) if provider == "openrouter" or 'id="7"' in text else None
    text = page_text(analyze())
    assert "limit for today" not in text and "Not checked, because none of the AI models worked." in text


def test_an_answer_that_cannot_be_used_is_not_a_limit(models, monkeypatch):  # noqa: F811
    monkeypatch.setattr(raters, "WORKERS", 1)
    models.reply = lambda node, provider, text: failed(402) if provider == "openrouter" or 'id="7"' in text else "I do not know."
    text = page_text(analyze())
    assert "limit for today" not in text and "The AI models gave no usable answer." in text


def test_without_a_backup_it_is_not_both(models, monkeypatch):  # noqa: F811
    monkeypatch.delenv("OPENROUTER_BACKUP_API_KEY")
    models.reply = lambda node, provider, text: failed(402)
    assert "None of the AI models worked." in page_text(analyze())


def test_one_visitor_does_not_change_the_message_of_the_next(wire):
    wire.refuse = lambda key: NO_MONEY
    assert rate_lease()[0].limit and rate_terms()[0].limit
    wire.refuse = lambda key: (500, {"error": {"message": "down"}})
    assert not rate_lease()[0].limit
    wire.refuse = lambda key: None
    assert not rate_lease()[0].limit


def test_when_both_fail_for_a_part_the_report_says_which(models, downloads, monkeypatch):  # noqa: F811
    monkeypatch.setattr(raters, "WORKERS", 1)
    models.reply = lambda node, provider, text: (
        rate_limit() if provider == "openrouter" or 'id="7"' in text else rows(text, {"12": None}))
    app = analyze()
    for text in (page_text(app).replace("**", ""), pdf_text(downloads[-1])):
        assert "Not checked, because none of the AI models worked. Read these yourself: 5, 6, 7, 8, 9." in text
        assert "Not checked. Read these yourself: 12." in text
        assert BACKUP_LINE in text
    unchecked = [i for i, label in map_of(app) if label == "Not checked"]
    assert unchecked == ["5", "6", "7", "8", "9", "12"]


def test_a_useless_answer_is_not_a_model_that_failed(models):  # noqa: F811
    models.reply = lambda node, provider, text: "I think this one is bad."
    text = page_text(analyze())
    assert "The AI models gave no usable answer." in text and "None of the AI models worked" not in text


def test_the_backup_line_is_only_there_when_the_backup_did_something(wire):
    wire.refuse = lambda key: NO_MONEY
    assert rate_lease()[1] == []
    first = []
    wire.refuse = lambda key: NO_MONEY if key == MAIN_KEY or not first and not first.append(1) else None
    _, fallbacks = rate_lease()
    assert [(f["wanted"], f["used"], f["error"]) for f in fallbacks][:1] == [(LEASE_MODEL, BACKUP, "APIStatusError")]


# --- keys ---

def test_a_key_is_never_printed(wire, monkeypatch, capsys):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-main-SECRET")
    monkeypatch.setenv("OPENROUTER_BACKUP_API_KEY", "sk-or-backup-SECRET")
    wire.refuse = lambda key: (401, {"error": {"message": f"Bad key: {key}"}})
    result, _ = rate_terms()
    assert document_types.find_type("Some text.") is None
    log = capsys.readouterr().out
    for said in (log, str(result.problems)):
        assert "AuthenticationError 401" in said and "Bad key" not in said and "SECRET" not in said


def test_groq_is_not_used_by_the_app(models):  # noqa: F811
    models.reply = lambda node, provider, text: rate_limit() if provider == "openrouter" else None
    analyze()
    app = check(DOCUMENTS["privacy"])
    assert read_as("Terms and conditions") in page_text(app), "the fake type, from the backup"
    assert {provider for _, provider in models.calls} == {"openrouter", "backup"}
