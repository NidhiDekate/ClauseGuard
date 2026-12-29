# Idea A, try 1: the prompt g3 is g2 and my guide, what is sent, what is counted, that it never costs
# more than was allowed, and that it runs only once.
#
# The documents are made up and Gemini is faked. Run: python -m pytest tests/test_guide_in_main.py

import json
import re

import pytest
from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI

from test_failures import ROOT
from test_legal_bert import corpus  # noqa: F401  also sets the paths
from test_practice_results import made_up
from test_second_look import look  # noqa: F401

import guide_in_main as gm  # noqa: E402
from agreement_splitter import Piece  # noqa: E402

ec, jf, pr, sl, three, raters = gm.ec, gm.jf, gm.pr, gm.sl, gm.three, gm.raters
RUN = ("--run", "--most", "2")
G2 = raters.AGREEMENT_RULES_PATH


@pytest.fixture
def main_(look, monkeypatch, tmp_path, capsys):  # noqa: F811
    """main_.run(*RUN) runs it. main_.label(row) is what the fake AI says about a paragraph."""
    documents, today = [], {}
    for d in made_up():
        rated = {p["id"]: p["rated"] for p in d["paragraphs"]}
        documents.append(ec.Document(d["name"], [Piece(p["id"], p["text"], p["number"], p["heading"]) for p in d["paragraphs"]],
                                     {i: r["types"] for i, r in rated.items() if r["marked"]}, [i for i, r in rated.items() if not r["marked"]], []))
        today[d["name"]] = {"rows": {i: [r["label"], r["harm"], r["reason"]] for i, r in rated.items()}, "cost_usd": 0.01}
    monkeypatch.setattr(pr, "read_rounds", lambda: [("practice", documents[:3], today), ("second", documents[3:], today)])
    wanted = [k for k, a in look.said.items() if a == "yes"]
    places = jf.places_of(jf.read_key())
    monkeypatch.setattr(three, "CHANGED", {jf.PAGE: [places[k][0] for k in wanted[:2]]})
    monkeypatch.setattr(three, "LEFT", len(wanted) - 2)
    monkeypatch.setattr(three, "WANTED", len(wanted) - 4)

    class Main:
        calls, cost = [], 0.01
        rows, wanted_left = {r["text"]: r for r in look.rows}, wanted[2:]

        @staticmethod
        def label(row):
            return row["label"]

        def run(self, *args):
            self.calls.clear()
            self.code = gm.main(list(args))
            return capsys.readouterr().out

        def read(self, name):
            path = tmp_path / name
            return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    main_ = Main()
    by_number = {re.search(r"rule number (\d+)", text)[1]: row for text, row in main_.rows.items()}

    def invoke(self, prompt, config=None, **kwargs):
        system, human = prompt.to_messages()
        main_.calls.append((system.content, human.content, self))
        rows = [(i, by_number[re.search(r"rule number (\d+)", body)[1]])
                for i, body in re.findall(r'<paragraph id="(.*?)">(.*?)</paragraph>', human.content, re.S)]
        said = [{"id": i, "label": main_.label(r), "harm": "right" if main_.label(r) == "concerning" else None, "first": None,
                 "common": "Standard.", "reason": "NEWREASON"} for i, r in rows]
        return AIMessage(json.dumps(said), response_metadata={"token_usage": {"cost": main_.cost}})

    monkeypatch.setattr(ChatOpenAI, "invoke", invoke)
    return main_


def test_g3_is_g2_and_the_guide_and_the_app_still_uses_g2():
    g2, g3 = G2.read_text(encoding="utf-8"), gm.PROMPT.read_text(encoding="utf-8")
    guide = (ROOT / "evaluation/warning_guide.txt").read_text(encoding="utf-8").strip()
    section = ("This is what this person wants to be warned about, and what is normal for them. When this guide and a general rule "
               f"disagree, the guide wins.\n\n<guide>\n{guide}\n</guide>\n\n")
    assert g3.count(section) == 1 and g3.replace(section, "") == g2
    assert G2.name == "agreement_classifier_g2.txt" and gm.PROMPT.name == "agreement_classifier_g3.txt"


def test_it_sends_every_paragraph_once_with_g3_and_none_of_my_answers(main_):
    main_.run(*RUN)
    g3 = gm.PROMPT.read_text(encoding="utf-8").replace("{document_type}", ec.TERMS.name).replace("{person}", ec.TERMS.person)
    assert main_.code == 0 and {system for system, *_ in main_.calls} == {g3}
    assert all(c.model_name == pr.MODEL and c.temperature == 0 for *_, c in main_.calls)
    sent = [n for _, human, _ in main_.calls for n in re.findall(r"rule number (\d+)", re.sub(r"<context>.*?</context>", "", human, flags=re.S))]
    assert len(sent) == 266 and len(set(sent)) == 266 and len(main_.calls) == 9 * 6  # groups of five, as in the app
    assert not re.search("example|warn me_|ZEBRANOTE|AIREASON", "".join(human for _, human, _ in main_.calls))
    assert raters.AGREEMENT_RULES_PATH == G2


def test_the_counts_and_the_report(main_):
    lost = main_.wanted_left[0]
    main_.label = lambda row: ("concerning" if row["marked"] or row["key"] in main_.wanted_left and row["key"] != lost else "neutral")
    out = main_.run(*RUN)
    report = main_.read("guide_in_main_1.json")
    r = report["result"]
    assert (r["caught"], r["extra"], r["wanted_of_the_17"]) == (133, three.LEFT - 1, three.LEFT - 1)
    assert r["lost_wanted"] == [lost] and r["missed_unfair"] == [] and r["not_checked"] == []
    assert r["goals_reached"] == (three.LEFT - 1 <= 40) and ("PASSED" in out) == r["goals_reached"]
    assert (report["today"]["caught"], report["today"]["extra"], report["today"]["wanted_of_the_17"]) == (121, 60, three.LEFT)
    assert report["prompt"] == "agreement_classifier_g3.txt" and "try 1 of 3" in report["check"]
    assert not re.search("made-up rule|REASON|ZEBRANOTE|Warn me when", json.dumps(report) + out)


@pytest.mark.parametrize("caught, extra, wanted, reached", [
    (121, 40, 15, True), (120, 40, 15, False), (121, 41, 15, False), (121, 40, 14, False)])
def test_all_three_goals_are_needed(caught, extra, wanted, reached):
    rows = [{"key": f"{'M' if m else 'O'} piece {n}", "document": "M" if m else "O", "marked": m} for m in (True, False) for n in range(133)]
    keys = [f"O piece {n}" for n in range(133)]
    # the first ones that are flagged are the wanted ones, and the rest of the 17 are not flagged
    mine = keys[:wanted] + keys[-(17 - wanted):]
    rated = {"M": {"rows": {f"piece {n}": ["concerning" if n < caught else "neutral"] for n in range(133)}},
             "O": {"rows": {f"piece {n}": ["concerning" if n < extra else None] for n in range(133)}}}
    practice = [{"name": name, "paragraphs": [{"rated": {"marked": name == "M"}}] * 133 + [{"rated": {"marked": name != "M"}}]} for name in "MO"]
    r = gm.score(practice, rows, mine, rated)
    assert (r["caught"], r["extra"], r["wanted_of_the_17"], r["goals_reached"]) == (caught, extra, wanted, reached)
    assert len(r["not_checked"]) == 133 - extra


def test_the_plan_is_free(main_):
    out = main_.run()
    assert main_.code == 0 and not main_.calls and "266 paragraphs of 9 documents, 54 calls" in out and "Expected now $" in out
    assert main_.read("guide_in_main_1.json") is None and main_.read("guide_in_main_1_answers.json") is None


def test_an_expected_cost_over_2_dollars_stops_it(main_, monkeypatch):
    monkeypatch.setattr(ec, "estimate", lambda documents, model: (54, 2.01))
    for args in ((), RUN):
        assert "more than $2.00" in main_.run(*args) and main_.code == 1 and not main_.calls


@pytest.mark.parametrize("args", [("--run",), ("--run", "--most", "2.01"), ("--run", "--most", "0"), ("--run", "--most", "nan")])
def test_nothing_is_paid_without_a_limit_or_over_it(main_, args):
    assert "--most" in main_.run(*args) and main_.code == 1 and not main_.calls


def test_it_stops_before_the_limit_goes_on_and_runs_only_once(main_):
    main_.cost = 0.03
    assert "Not finished" in main_.run("--run", "--most", "1") and main_.code == 1
    state = main_.read("guide_in_main_1_answers.json")
    done = len(state["rated"][pr.MODEL])
    assert 0.8 < state["spent_usd"] <= 1 and 0 < done < 9 and main_.read("guide_in_main_1.json") is None
    main_.cost = 0.001
    main_.run(*RUN)
    assert main_.code == 0 and len(main_.calls) == 6 * (9 - done)  # a saved document is not paid twice
    first, main_.label = main_.read("guide_in_main_1.json"), lambda row: "neutral"
    assert "runs only once" in main_.run(*RUN) and not main_.calls and main_.read("guide_in_main_1.json") == first


def test_another_prompt_after_the_start_stops_it(main_, monkeypatch, tmp_path):
    main_.cost = 0.03
    main_.run("--run", "--most", "1")
    changed = tmp_path / "agreement_classifier_g3.txt"
    changed.write_text(gm.PROMPT.read_text(encoding="utf-8") + " ", encoding="utf-8")
    monkeypatch.setattr(gm, "PROMPT", changed)
    assert "changed after this try had started" in main_.run(*RUN) and not main_.calls


def test_a_wrong_number_of_wanted_warnings_stops_it(main_, monkeypatch):
    monkeypatch.setattr(three, "LEFT", 1)
    assert "There must be 1 warnings" in main_.run(*RUN) and not main_.calls
