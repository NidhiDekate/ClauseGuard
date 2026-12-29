# Sorting instead of removing: nothing is lost, the counts are right, and nothing is sent.
#
# The documents are made up and Gemini is faked. Run: python -m pytest tests/test_sorting.py

import json
import re

import pytest

from test_legal_bert import corpus  # noqa: F401  also sets the paths
from test_second_look import look  # noqa: F401
from test_second_look_2 import B, second  # noqa: F401
from test_second_look_3 import third  # noqa: F401

import sorting  # noqa: E402

sl, three = sorting.sl, sorting.three


@pytest.fixture
def sorted_(third, capsys):  # noqa: F811
    """After a try 3 that says normal to every second paragraph. sorted_() is (exit code, screen, report)."""
    asked = [k for k, r in third.rows.items() if (r["label"] == "concerning" or k in third.added) and k not in third.high | third.added]
    third.gone = set(asked[::2])
    third.say = lambda key: json.dumps({"answer": "normal" if key in third.gone else "warn"})
    third.run(*B)
    third.calls.clear()

    def run():
        code = sorting.main()
        return code, capsys.readouterr().out, third.read("sorting_1.json")
    return run


def test_every_flag_is_in_one_list_and_nothing_is_sent(third, sorted_):  # noqa: F811
    code, out, report = sorted_()
    r = report["results"]["with Legal-BERT"]
    flags = {k: row for k, row in third.rows.items() if row["label"] == "concerning" or k in third.added}
    assert code == 0 and not third.calls and len(flags) == 184
    for name, keys in (("read_first", set(flags) - third.gone), ("worth_knowing", third.gone)):
        assert r[name]["unfair"] == sum(flags[k]["marked"] for k in keys) and r[name]["extra"] == sum(not flags[k]["marked"] for k in keys)
        assert set(r[name]["wanted"]) == {k for k in third.still_wanted if k in keys}
    assert [g["found"] for g in r["goals"].values()] == [123, three.LEFT, r["read_first"]["extra"], r["read_first"]["unfair"], 184]
    assert r["goals"]["a"]["reached"] and r["goals"]["b"]["reached"] and r["goals"]["e"]["reached"]
    assert r["goals"]["c"]["reached"] == (r["read_first"]["extra"] <= 40) and r["goals"]["d"]["reached"] == (r["read_first"]["unfair"] >= 121)
    assert report["results"]["Gemini"]["goals"]["e"]["found"] == 181 and report["only_this_counts"] == "with Legal-BERT"
    try_3 = third.read("second_look_3.json")["results"]["with Legal-BERT"]
    assert r["read_first"]["whole_contract"] == try_3["whole_contract"]
    assert "can not fail on accuracy" in out and "10 locked documents" in out and "ESTIMATE" in out
    assert not re.search("made-up rule|NEWTEXT|AIREASON|ZEBRANOTE", json.dumps(report) + out)


def test_answers_that_do_not_fit_the_report_stop_it(third, sorted_):  # noqa: F811
    path = sorting.ec.LOCAL / "second_look_3_answers.json"
    state = json.loads(path.read_text(encoding="utf-8"))
    key = next(iter(third.gone))
    sl.ft.write(path, state | {"judged": state["judged"] | {key: {"answer": "warn"}}})
    code, out, report = sorted_()
    assert code == 1 and "do not fit" in out and report is None
