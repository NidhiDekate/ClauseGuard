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
    assert [(r["way"], r["run"]) for r in runs] == [("A", 1), ("A", 2), ("B", 1), ("B", 2)]
    a, b = script.summarise(runs, "A"), script.summarise(runs, "B")
    assert a["not_checked"] == [["3"], ["3"]] and b["not_checked"] == [[], []]
    assert a["watched"]["9"] == ["concerning", "concerning"]
    assert b["concerning"] == [2, 2] and b["harms"]["home"] == [2, 2]
    assert b["label_changes"] == {} and b["harm_changes"] == {}
    assert b["not_found"] == [[t for t in TOPICS if t != DEPOSIT]] * 2
    assert (a["calls"], b["calls"]) == ([16, 16], [1, 1])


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
