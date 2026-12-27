# Idea B, try 2: which paragraphs become new examples, what the page tells, which flags stay
# without a call, that only my own answers are shown, and the two limits.
#
# The documents are made up and Gemini is faked. Run: python -m pytest tests/test_second_look_2.py

import json
import re

import pytest
from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI

from test_judge_flags import data_of, save
from test_legal_bert import LISTS, corpus  # noqa: F401  also sets the paths
from test_second_look import look  # noqa: F401

import second_look_2 as two  # noqa: E402
from agreement_splitter import Piece  # noqa: E402

ec, lb, pr, sl = two.ec, two.lb, two.pr, two.sl
A, B = ("--examples", "--most", "1"), ("--run", "--most", "2")


@pytest.fixture
def second(look, monkeypatch, tmp_path, capsys):  # noqa: F811
    """second.run(*A) and second.run(*B). 26 training documents with 6 paragraphs each, 2 of them
    marked. Of the others Gemini flags piece 3 and piece 4. 40 of its old flags have a high score."""
    def read_document(name):
        pieces = [Piece(f"piece {n}", f"NEWTEXT {n} of {name}: we may {'end' if n < 3 else 'help'} it.", str(n), f"Part {n}",
                        "piece 1" if n == 4 else None) for n in range(1, 7)]
        return ec.Document(name, pieces, {"piece 1": {"ter": 2}, "piece 2": {"ter": 3}}, ["piece 6"], [])

    monkeypatch.setattr(ec, "read_document", read_document)
    monkeypatch.setattr(two, "DRAWN", 80)
    monkeypatch.setattr(two, "SHOWN", 20)
    monkeypatch.setattr(two, "DOWNLOADS", tmp_path / "downloads")
    two.DOWNLOADS.mkdir()

    class Second:
        calls, cost, broken = [], 0.002, False
        folder, high = tmp_path, [r["key"] for r in look.rows if r["label"] == "concerning"][:40]

        def run(self, *args):
            self.calls.clear()
            self.code = two.main(list(args))
            return capsys.readouterr().out

        def read(self, name):
            path = tmp_path / name
            return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

        def answer(self, say=lambda n: "yes" if n % 2 else "no", name="me", leave_out=0):
            codes = list(self.read("warn_me_2_key.json")["items"])[leave_out:]
            return save(two.DOWNLOADS / f"warn_me_answers_2_{name}.csv", {c: (say(n), "ZEBRANOTE") for n, c in enumerate(codes)}, page="warn_me_2")

    second = Second()
    second.look = look
    for seed in lb.SEEDS:  # one of the 40 is exactly at the cutoff
        path = tmp_path / lb.NAME / f"seed_{seed}.json"
        scores = [0.5 if r["key"] == second.high[0] else 0.7 if r["key"] in {*second.high, *look.added} else 0.3 for r in look.rows]
        path.write_text(json.dumps({"test": scores}), encoding="utf-8")

    def invoke(self, prompt, config=None, **kwargs):
        system, human = prompt.to_messages()
        second.calls.append((system.content, human.content, self))
        if second.broken:
            raise RuntimeError("down")
        if ids := re.findall(r'<paragraph id="(.*?)">', human.content):  # the prompt of the app
            said = [{"id": i, "label": "concerning" if i in ("piece 3", "piece 4") else "neutral", "first": False, "reason": "AIREASON",
                     "harm": "right" if i in ("piece 3", "piece 4") else None, "common": "Standard."} for i in ids]
        else:
            said = {"answer": "normal"}
        return AIMessage(json.dumps(said), response_metadata={"token_usage": {"cost": second.cost}})

    monkeypatch.setattr(ChatOpenAI, "invoke", invoke)
    return second


# --- command A ---

def test_what_is_drawn(second):
    documents = two.draw()
    assert {d.name for d in documents} == set(LISTS["examples_and_training"]) and not {d.name for d in documents} & set(LISTS["final_exam"])
    assert sum(len(d.picked()) for d in documents) == 80
    assert not {"piece 1", "piece 2"} & {p.id for d in documents for p in d.picked()}  # never what the experts marked
    assert documents == two.draw()


def test_a_copy_of_a_practice_paragraph_is_never_drawn(second, monkeypatch):
    whole = ec.read_document
    copy = second.look.rows[0]["text"]

    def with_a_copy(name):
        d = whole(name)
        return d._replace(pieces=[p._replace(text=copy) if (name, p.id) == ("Google", "piece 5") else p for p in d.pieces])

    monkeypatch.setattr(ec, "read_document", with_a_copy)
    monkeypatch.setattr(two, "DRAWN", 26 * 4 - 1)  # all that are left
    assert "piece 5" not in next(d for d in two.draw() if d.name == "Google").others


def test_a_rates_as_the_app_does_and_makes_the_page(second):
    out = second.run(*A)
    assert second.code == 0
    rules = sl.raters.agreement_rules(ec.TERMS).text
    assert all(c[0] == rules and c[2].model_name == pr.MODEL for c in second.calls)
    page = (sl.jf.jp.FOLDER / "warn_me_2.html").read_text(encoding="utf-8")
    data, key = data_of(page), second.read("warn_me_2_key.json")["items"]
    assert (data["page"], data["file"]) == ("warn_me_2", "warn_me_answers_2") != (sl.jf.PAGE, "warn_me_answers")
    assert len(data["items"]) == len(key) == 20 and {i["id"] for i in data["items"]} == set(key)
    assert {i["key"].split(" ", 1)[1] for i in key.values()} == {"piece 3", "piece 4"}  # only what Gemini flagged
    assert all(i["text"] == key[i["id"]]["text"] for i in data["items"])
    assert any(i["lead"].startswith("NEWTEXT 1 of") for i in data["items"])
    assert not re.search(r"flag|gemini|concerning|AIREASON|piece \d", page.split('id="data">')[1].split("</script>")[0], re.I)
    assert "NEWTEXT" not in out
    second.run(*A)
    assert not second.calls and (sl.jf.jp.FOLDER / "warn_me_2.html").read_text(encoding="utf-8") == page  # free, and the same page


def test_with_fewer_flags_than_places_all_are_on_the_page(second, monkeypatch):
    monkeypatch.setattr(two, "SHOWN", 1000)
    second.run(*A)
    drawn = [p.id for d in two.draw() for p in d.picked()]
    assert len(second.read("warn_me_2_key.json")["items"]) == sum(i in ("piece 3", "piece 4") for i in drawn)


def test_a_stops_before_its_limit_and_goes_on(second):
    second.cost = 0.03
    out = second.run("--examples", "--most", "0.5")
    state = second.read("second_look_2_new.json")
    done = len(state["rated"][pr.MODEL])
    assert second.code == 1 and "Not finished" in out and 0.4 < state["spent_usd"] <= 0.5 and 0 < done < 26
    assert second.read("warn_me_2_key.json") is None
    sl.ft.write(second.folder / "second_look_2_new.json", state | {"spent_usd": 0.1})
    second.cost = 0.001
    second.run(*A)
    assert second.code == 0 and len(second.calls) == 26 - done  # one call for each document that was missing


def test_a_change_after_a_had_started_stops_it(second, monkeypatch):
    second.run(*A)
    monkeypatch.setattr(two, "SEED", 1)
    assert "changed after A had started" in second.run(*A) and not second.calls


@pytest.mark.parametrize("args", [("--examples",), ("--examples", "--most", "1.01"), ("--examples", "--most", "nan"),
                                  ("--run",), ("--run", "--most", "2.01"), ("--run", "--most", "0")])
def test_nothing_is_paid_without_a_limit_or_over_it(second, args):
    second.run(*A)
    second.answer()
    assert "--most" in second.run(*args) and second.code == 1 and not second.calls


# --- command B ---

def test_b_needs_both_files_and_all_answers(second):
    second.run(*A)
    assert "there are 0" in second.run(*B) and second.code == 1
    second.answer(leave_out=3)
    assert "17 of 20" in second.run(*B) and second.code == 1
    second.answer()
    second.answer(name="copy")
    assert "there are 2" in second.run(*B) and second.code == 1 and not second.calls


def test_flags_with_a_high_score_stay_and_the_others_see_only_my_answers(second):
    second.run(*A)
    second.answer()
    out = second.run(*B)
    r = second.read("second_look_2.json")
    look, rows = second.look, {r["key"]: r for r in second.look.rows}
    stay = set(second.high) | look.added
    assert second.code == 0 and set(r["stay_because_of_the_score"]) == stay  # also the one exactly at the cutoff
    assert len(second.calls) == 181 + 3 - len(stay)
    keys = {sl.raters._plain(row["text"]): row for row in look.rows}
    mine = {sl.raters._plain(rows[k]["text"]): {"yes": "warn", "no": "normal"}[a] for k, a in look.said.items()}
    new = [i["text"] for i in second.read("warn_me_2_key.json")["items"].values()]
    mine |= {sl.raters._plain(t): "warn" if n % 2 else "normal" for n, t in enumerate(new)}
    shown = set()
    for system, human, _ in second.calls:
        assert system == sl.RULES  # the question of try 1
        tested = keys[re.search(r"<paragraph>\n(.*?)\n</paragraph>", human, re.S)[1]]
        examples = re.findall(r'<example answer="(.*?)">\n(.*?)\n</example>', human, re.S)
        assert sorted(a for a, _ in examples) == ["normal"] * 3 + ["warn"] * 3 and tested["key"] not in stay
        assert all(mine[text] == answer for answer, text in examples)  # never an answer of the experts
        assert not any(keys[t]["document"] == tested["document"] for _, t in examples if t in keys)
        shown |= {t for _, t in examples}
    assert r["examples"] == {a: list(mine.values()).count(a) for a in ("warn", "normal")} and shown <= set(mine)

    after = r["results"]["with Legal-BERT"]["after"]  # Gemini says "normal" to all that it is asked
    assert after["caught"] == sum(rows[k]["marked"] for k in stay) and after["extra"] == sum(not rows[k]["marked"] for k in stay)
    assert set(r["results"]["Gemini"]["before"]) == {"caught", "extra", "wanted", "unwanted"} and r["check"].endswith("try 2 of 3")
    assert not re.search("made-up rule|NEWTEXT|AIREASON|ZEBRANOTE", json.dumps(r) + out)
    assert second.read("second_look_1.json") is None and second.read("second_look_1_answers.json") is None  # try 1 is left alone
    second.run(*B)
    assert second.code == 0 and not second.calls


def test_b_goes_on_after_a_stop(second):
    second.run(*A)
    second.answer()
    second.broken = True
    assert "Not finished" in second.run(*B) and second.read("second_look_2.json") is None
    second.broken = False
    sl.ft.write(second.folder / "second_look_2_answers.json", second.read("second_look_2_answers.json") | {"spent_usd": 0.0})
    second.cost = 0.02
    second.run(*B)
    state = second.read("second_look_2_answers.json")
    assert second.code == 1 and 1.8 < state["spent_usd"] <= 2 and len(state["judged"]) == len(second.calls)


def test_the_plan_is_free_and_works_before_a_has_run(second):
    out = second.run()
    assert second.code == 0 and not second.calls and "43 flags stay" in out and "141 calls" in out and "only the examples of my first file" in out
    assert not list(second.folder.glob("second_look_2*"))
