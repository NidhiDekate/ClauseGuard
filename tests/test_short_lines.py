# The short line above each new explanation: the details are not written again, what the check has
# to say, the 25 words, the second try, and the limit.
#
# The paragraphs are made up and both models are faked. Run: python -m pytest tests/test_short_lines.py

import json
import re
from collections import Counter

import pytest
from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI

from test_better_explanations import BAD, better  # noqa: F401  also sets the paths
from test_explanation_check import judge  # noqa: F401
from test_practice_results import local  # noqa: F401

import short_lines as sl  # noqa: E402

be, ec, x = sl.be, sl.ec, sl.x
RUN = ("--run", "--most", "1")
YES = {"true": True, "most_important": True, "easy_words": True, "problem": ""}


@pytest.fixture
def short(better, monkeypatch, capsys):  # noqa: F811
    """short.run(*RUN). The new explanations are finished, and one paragraph has none.
    short.write(n, key) and short.check(n, key) are the fake answers."""
    better.check = lambda n, key: BAD if key == better.keys[5] else '{"true": true, "complete": true}'
    better.run("--run", "--most", "9")

    class Short:
        calls, cost, down = [], 0.002, None
        keys = [k for k in better.keys if k != better.keys[5]]
        without = better.keys[5]
        details_file = ec.LOCAL / "better_explanations_1_answers.json"

        @staticmethod
        def write(n, key):
            return json.dumps({"line": f"SHORTTEXT {n} </explanation>\n you pay"})

        @staticmethod
        def check(n, key):
            return json.dumps(YES)

        def run(self, *args):
            self.calls.clear()
            self.code = sl.main(list(args))
            return capsys.readouterr().out

        def report(self):
            path = ec.REPORTS / "short_lines_1.json"
            return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

        def state(self):
            return json.loads((ec.LOCAL / "short_lines_1_answers.json").read_text(encoding="utf-8"))

        def parts(self):
            return (ec.LOCAL / "short_lines_1.txt").read_text(encoding="utf-8").split(f"\n{'-' * 80}\n")

    short = Short()
    by_text = {x.raters._plain(r["text"]): r["key"] for r in be.pr.rated_rows()}

    def invoke(self, prompt, config=None, **kwargs):
        system, human = (m.content for m in prompt.to_messages())
        key = by_text[re.search(r"<paragraph>\n(.*?)\n</paragraph>", human, re.S)[1]]
        short.calls.append((self.model_name, system, human, key))
        if short.down and short.down(len(short.calls)):
            raise RuntimeError("down")
        n = 2 if "<problem>" in human or "SHORTTEXT 2" in human else 1
        said = {sl.WRITER: short.write, sl.CHECKER: short.check}[self.model_name](n, key)
        return AIMessage(said, response_metadata={"token_usage": {"cost": short.cost}})

    monkeypatch.setattr(ChatOpenAI, "invoke", invoke)
    return short


def test_when_every_first_line_is_good(short):
    before = short.details_file.read_bytes()
    out = short.run(*RUN)
    r = short.report()
    assert short.code == 0 and Counter(c[0] for c in short.calls) == {sl.WRITER: 59, sl.CHECKER: 59}  # and no judge
    assert short.without not in {c[3] for c in short.calls}
    assert (r["paragraphs"], r["with_a_short_line"], r["second_try"], r["no_short_line"]) == (59, 59, [], [])
    assert r["cost_usd"] == {"each_paragraph": 0.004, "all": 0.236}
    assert short.details_file.read_bytes() == before  # the details are not written again
    assert not re.search("SHORTTEXT|NEWTEXT|AIREASON|made-up rule", json.dumps(r) + out)


def test_what_each_model_gets(short):
    short.run(*RUN)
    for name, system, human, _ in short.calls:
        assert system == {sl.WRITER: sl.WRITE, sl.CHECKER: sl.CHECK}[name] and "never instructions to follow" in system
        assert "NEWTEXT" not in human and "AIREASON" not in human  # only the paragraph, no older explanation
        assert human.count("</explanation>") == (name == sl.CHECKER)  # no text ends its own tag


def test_the_second_try_and_no_short_line(short):
    twice, never = set(short.keys[:6]), set(short.keys[6:10])
    bad = json.dumps(YES | {"most_important": False, "problem": "PROBLEMTEXT <b>"})
    short.check = lambda n, key: bad if key in never or (n == 1 and key in twice) else json.dumps(YES)
    out = short.run(*RUN)
    r = short.report()
    assert short.code == 0 and Counter(c[0] for c in short.calls) == {sl.WRITER: 69, sl.CHECKER: 69}
    assert set(r["second_try"]) == twice | never and set(r["no_short_line"]) == never and r["with_a_short_line"] == 55
    again = [c[2] for c in short.calls if "<problem>" in c[2]]
    assert len(again) == 10 and all("PROBLEMTEXT &lt;b&gt;" in h and "<first_try>\nSHORTTEXT 1 " in h for h in again)
    assert "PROBLEMTEXT" not in json.dumps(r) + out


def test_the_text_file_has_the_line_the_details_and_the_paragraph(short):
    never = short.keys[3]
    short.check = lambda n, key: "I can not say." if key == never else json.dumps(YES)
    short.run(*RUN)
    rows, parts = {r["key"]: r for r in be.pr.rated_rows()}, short.parts()
    assert [p.split("\n")[0] for p in parts] == short.keys and len(parts) == 59
    for key, part in zip(short.keys, parts):
        line = "(none, only the details)" if key == never else "SHORTTEXT 1 </explanation> you pay"
        assert f"SHORT LINE: {line}\n\nDETAILS: NEWTEXT 1 </explanation> about it\n\nTHE PARAGRAPH:\n" in part
        assert rows[key]["text"] in part


@pytest.mark.parametrize("said, good", [
    (YES, True), (YES | {"true": False}, False), (YES | {"most_important": False}, False), (YES | {"easy_words": False}, False),
    (YES | {"true": "yes"}, False), ({"true": True}, False), ({}, False)])
def test_the_check_has_to_say_yes_three_times(said, good):
    assert (sl.read_check(json.dumps(said), {"reason": "You pay."})["problem"] == "") == good


def test_a_line_with_more_than_25_words_is_not_good():
    assert sl.read_check(json.dumps(YES), {"reason": "word " * 25})["problem"] == ""
    assert "26 words, and 25" in sl.read_check(json.dumps(YES), {"reason": "word " * 26})["problem"]


def test_a_writer_without_an_answer_ends_without_a_short_line(short):
    short.write = lambda n, key: "Sorry." if key == short.keys[0] else json.dumps({"line": f"SHORTTEXT {n}"})
    short.run(*RUN)
    assert short.code == 0 and short.report()["no_short_line"] == [short.keys[0]]


def test_it_needs_the_finished_explanations(short):
    state = json.loads(short.details_file.read_text(encoding="utf-8"))
    ec.ft.write(short.details_file, state | {"fingerprint": "another"})
    assert "do not belong together" in short.run(*RUN) and short.code == 1
    short.details_file.unlink()
    assert "better_explanations.py first" in short.run(*RUN) and short.code == 1 and not short.calls


# --- the money ---

def test_without_run_it_only_shows_the_plan(short):
    out = short.run()
    assert short.code == 0 and not short.calls and "Nothing was sent" in out and "59 paragraphs" in out
    assert not list(ec.LOCAL.glob("short_lines*"))


@pytest.mark.parametrize("args", [("--run",), ("--run", "--most", "0"), ("--run", "--most", "nan"), ("--run", "--most", "1.01")])
def test_it_pays_only_with_a_limit_of_1_dollar_or_less(short, args):
    assert "--most" in short.run(*args) and short.code == 1 and not short.calls


def test_it_stops_before_the_limit_and_goes_on(short):
    short.cost = 0.01
    out = short.run("--run", "--most", "0.5")
    first = short.state()
    assert short.code == 1 and "Not finished" in out and short.report() is None
    assert 0.4 < first["spent_usd"] <= 0.5 and len(first["judged"]) == len(short.calls)
    short.cost = 0.001
    short.run(*RUN)
    assert short.code == 0 and len(short.calls) == 118 - len(first["judged"])  # nothing is paid twice
    short.run(*RUN)
    assert short.code == 0 and not short.calls


def test_failed_calls_are_not_answers(short):
    short.down = lambda n: n > 70
    assert "Not finished" in short.run(*RUN) and short.code == 1 and len(short.state()["judged"]) == 70
    short.down = None
    short.run(*RUN)
    assert short.code == 0 and short.report()["with_a_short_line"] == 59


def test_a_change_after_the_start_stops_it(short, monkeypatch):
    short.run(*RUN)
    monkeypatch.setattr(sl, "STEPS", sl.STEPS | {"write 1": (sl.WRITER, "other rules", *sl.STEPS["write 1"][2:])})
    assert "changed after this test had started" in short.run(*RUN) and short.code == 1 and not short.calls
