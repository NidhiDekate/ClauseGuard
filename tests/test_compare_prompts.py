# The check of a new prompt: never more than 20 calls, never past the limit, and no
# score for a run that is not whole.
#
# Models are faked. No network, no cost.
# Run: python -m pytest tests/test_compare_prompts.py

import json
import re
import sys
import threading
from types import SimpleNamespace

import pytest

from test_failures import ROOT  # also sets fake keys
from test_raters import model, row  # noqa: F401  (model is a fixture)

sys.path.append(str(ROOT / "evaluation"))
import compare_prompts as cp  # noqa: E402

cr = cp.cr


@pytest.fixture
def check(monkeypatch, tmp_path):
    """check() runs all of it for v9, into a folder of its own."""
    for name in ("LANGSMITH_TRACING", "LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING", "LANGCHAIN_TRACING_V2",
                 "CLAUSEGUARD_MODEL", "CLAUSEGUARD_PROVIDER"):
        monkeypatch.setenv(name, "set by the script")  # so that it is put back afterwards
    for owner, name in ((cr.llm, "FALLBACK_MODEL"), (cr.llm, "_Run"), (cr.raters, "invoke_with_fallback"),
                        (cr.raters, "RULES_PATH"), (cr, "SPEND_LIMIT")):
        monkeypatch.setattr(owner, name, getattr(owner, name))
    monkeypatch.setattr(cr, "money", {"spent": 0.0, "reserved": 0.0})
    monkeypatch.setattr(cp, "_in_flight", [])
    monkeypatch.setattr(cp, "REPORTS", tmp_path)
    cp._stopped.clear()
    yield lambda: cp.run_check("v9")
    cp._stopped.clear()


def saved(tmp_path):
    return {p.name: json.loads(p.read_text()) for p in tmp_path.iterdir()}


def test_a_whole_run_is_saved_with_common(check, model, tmp_path):  # noqa: F811
    model.reply = lambda ids, attempt: [{**row(i), "common": "Standard."} for i in ids]
    check()
    report = saved(tmp_path)["compare_prompts_ftc_v9.json"]
    assert len(model.calls) == 20 and len(report["runs"]) == 10
    assert report["prompt"] == "clause_classifier_v9.txt"
    assert all("Give two separate sentences." in c["system"] for c in model.calls)
    assert {p["common"] for r in report["runs"] for p in r["ratings"]} == {"Standard."}


def test_a_refused_call_stops_the_rest_and_nothing_is_scored(check, model, tmp_path):  # noqa: F811
    model.reply = lambda ids, attempt: ConnectionError("402 no credit")
    with pytest.raises(SystemExit, match="not scored"):
        check()
    assert len(model.calls) < 20
    assert list(saved(tmp_path)) == ["compare_prompts_ftc_v9_not_scored.json"]


def test_a_skipped_paragraph_does_not_add_a_call(check, model):  # noqa: F811
    model.reply = lambda ids, attempt: [row(i) for i in ids[1:]]
    check()
    assert len(model.calls) == 20


def test_nothing_is_sent_that_could_pass_the_limit(check, model, tmp_path):  # noqa: F811
    cr.money["spent"] = cp.SPEND_LIMIT - 0.01
    with pytest.raises(SystemExit, match="not scored"):
        check()
    assert model.calls == [] and cp.SPEND_LIMIT == 0.50


def test_a_rounding_error_does_not_make_it_wait_forever(check, monkeypatch):
    """0.1 + 0.2 - 0.1 - 0.2 is not 0 on a computer. With no call under way, there is
    nobody left who could wake up a call that waits."""
    class Run:
        calls_left = 10

    ended, busy = [], threading.Barrier(3, timeout=5)
    price = {"a": 0.1, "b": 0.2, "c": 9.0}
    monkeypatch.setattr(cr.llm, "_current_run", SimpleNamespace(get=lambda: Run))
    monkeypatch.setattr(cr, "PRICE_IN", 0)
    monkeypatch.setattr(cr, "PRICE_OUT", 1)
    monkeypatch.setattr(cr.raters, "reply_limit", lambda count: price[threading.current_thread().name])

    def send(build_chain, payload):
        name = threading.current_thread().name
        if name in "ab":
            busy.wait()  # both are under way
            if name == "b":
                a.join(5)  # and a ends first
        ended.append(name)

    monkeypatch.setattr(cr, "recorded_invoke", send)
    a, b, c = (threading.Thread(target=cp.careful_invoke, args=(None, {"paragraphs": ""}), name=n, daemon=True) for n in "abc")
    a.start()
    b.start()
    busy.wait()
    a.join(5)
    b.join(5)
    c.start()  # it could pass the limit, but on its own it may try. the next step refuses it
    c.join(5)
    assert ended == ["a", "b", "c"] and not c.is_alive()


def test_a_saved_report_is_never_paid_for_again(check, model, tmp_path):  # noqa: F811
    (tmp_path / "compare_prompts_ftc_v9.json").write_text("{}")
    with pytest.raises(SystemExit, match="already exists"):
        check()
    assert model.calls == []


def runs_with(answer):
    return [{"way": way, "run": n, "ratings": [
        {"id": i, "reason": "x", **dict(zip(("label", "harm"), answer(way, n, i)))} for i in ("1", "9")]}
        for way in "BC" for n in range(1, 6)]


def test_the_most_common_label_decides():
    bad, home = ("concerning", "right"), ("concerning", "home")
    old = runs_with(lambda way, n, i: home if i == "9" else bad)
    two_neutral = runs_with(lambda way, n, i: home if i == "9" else ("neutral", None) if n < 3 else bad)
    three_in_c = runs_with(lambda way, n, i: home if i == "9" else ("neutral", None) if way == "C" and n < 4 else bad)
    assert cp.compare(old, two_neutral)["downgraded"] == []
    assert [(r["way"], r["id"]) for r in cp.compare(old, three_in_c)["downgraded"]] == [("C", "1")]
    assert cp.compare(old, old)["nine_ok"]
    assert not cp.compare(old, runs_with(lambda way, n, i: home if n < 5 else bad))["nine_ok"]


@pytest.mark.parametrize("reason, found", [
    ("This is standard in leases.", True), ("Typically you pay.", True), ("An unusual fee.", True),
    ("You must keep the common areas clean.", False), ("You owe a fee.", False)])
def test_the_words_that_are_looked_for(reason, found):
    assert bool(re.search(cp.NORMAL_WORDS, reason)) is found
