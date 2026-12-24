# The batch 3 script: what it counts, and that it stops before it can overspend.
#
# Models are faked. No network, no cost.
# Run: python -m pytest tests/test_compare_raters.py

import sys

import pytest

from test_failures import ROOT  # also sets fake keys
from test_raters import DEPOSIT, model, row  # noqa: F401  (model is a fixture)

sys.path.append(str(ROOT / "evaluation"))
import compare_raters  # noqa: E402
from lease_topics import TOPICS  # noqa: E402


@pytest.fixture
def script(monkeypatch):
    for name in ("LANGSMITH_TRACING", "CLAUSEGUARD_MODEL", "CLAUSEGUARD_PROVIDER"):
        monkeypatch.setenv(name, "set by the script")  # so that it is put back afterwards
    monkeypatch.setattr(compare_raters.llm, "FALLBACK_MODEL", compare_raters.llm.FALLBACK_MODEL)
    monkeypatch.setattr(compare_raters.raters, "invoke_with_fallback", compare_raters.raters.invoke_with_fallback)
    monkeypatch.setattr(compare_raters, "money", {"spent": 0.0, "reserved": 0.0})
    compare_raters.set_up()
    return compare_raters


def test_what_is_counted(script, model):  # noqa: F811
    def reply(ids, attempt):
        way_a = len(ids) == 1
        rows = [row(i, "concerning", "home", [DEPOSIT]) if i in ("1", "9") else row(i) for i in ids]
        return [r for r in rows if not (way_a and r["id"] == "3")]

    model.reply = reply
    runs = script.run_all(runs=2)
    assert [(r["way"], r["run"]) for r in runs] == [(way, n) for way in "ABC" for n in (1, 2)]
    a, b, c = (script.summarise(runs, way) for way in "ABC")
    assert a["not_checked"] == [["3"], ["3"]] and b["not_checked"] == c["not_checked"] == [[], []]
    assert a["watched"]["9"] == ["concerning", "concerning"]
    for s in (b, c):
        assert s["concerning"] == [2, 2] and s["harms"]["home"] == [2, 2]
        assert s["label_changes"] == {} and s["harm_changes"] == {}
        assert s["not_found"] == [[t for t in TOPICS if t != DEPOSIT]] * 2
    assert (a["calls"], b["calls"], c["calls"]) == ([16, 16], [1, 1], [3, 3])


def test_changes_between_runs(script):
    def run(label, harm):
        return {"way": "A", "ratings": [{"id": "1", "label": label, "harm": harm}]}

    changes = script.changes_between([run("concerning", "home"), run("neutral", None), run("concerning", "right")])
    assert changes == ({"1": ["concerning", "neutral", "concerning"]}, {"1": ["home", None, "right"]})
    # a label that flips is not counted a second time as a harm that changed
    assert script.changes_between([run("concerning", "home"), run("neutral", None)])[1] == {}
    # a harm that never came is a change too
    assert script.changes_between([run("concerning", "home"), run("concerning", None)])[1] == {"1": ["home", None]}


def test_nothing_is_sent_that_could_pass_the_limit(script, model):  # noqa: F811
    script.money["spent"] = script.SPEND_LIMIT
    runs = script.run_all(runs=1)
    assert model.calls == []
    assert all(len(r["not_checked"]) == 15 for r in runs)
    assert all(c["error"].startswith("BudgetStop") for r in runs for c in r["calls"])


def test_no_backup_model_and_no_tracing(script, model):  # noqa: F811
    model.reply = lambda ids, attempt: ConnectionError("down")
    script.run_all(runs=1)
    assert {c["provider"] for c in model.calls} == {"openrouter"}


def test_the_first_results_are_kept(script):
    first = ROOT / "evaluation" / "reports" / "compare_raters_ftc.json"
    assert first.exists() and script.REPORT_PATH != first


def test_the_amount_held_back_is_for_the_limit_the_call_really_has(script, model, monkeypatch):  # noqa: F811
    asked = []
    monkeypatch.setattr(script.raters, "reply_limit", lambda count: asked.append(count) or 5000)
    script.run_all(runs=1)
    assert {c["model"].max_tokens for c in model.calls} == {5000}
    assert sorted(asked) == [1] * 30 + [5] * 6 + [15] * 2, "once for the call, once for the money"


def test_the_estimate_covers_every_way_and_is_under_the_stop(script, capsys):
    assert script.SPEND_LIMIT == 1.05
    assert 0 < script.estimate() < script.SPEND_LIMIT
    out = capsys.readouterr().out
    assert all(line in out for line in ("A: 75 calls", "B: 5 calls", "C: 15 calls"))
