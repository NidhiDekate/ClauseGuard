# Better explanations, try 2: who gets what, the second try, which part is shown, the two text files,
# and that nothing is paid without --run --most.
#
# The paragraphs are made up and all three models are faked. Run: python -m pytest tests/test_better_explanations_2.py

import json
import re
from collections import Counter
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI

from test_explanation_check import judge  # noqa: F401  also sets the paths
from test_practice_results import NAMES, local  # noqa: F401

import better_explanations_2 as b2  # noqa: E402

ec, x = b2.ec, b2.x
RUN = ("--run", "--most", "1.20")
GOOD = {q: True for questions in b2.QUESTIONS.values() for q in questions} | {"line_problem": "", "details_problem": ""}
BAD_LINE = GOOD | {"beliefs_true": False, "line_problem": "LINEPROBLEM <b>"}
BAD_DETAILS = GOOD | {"details_complete": False, "details_problem": "DETAILSPROBLEM"}


@pytest.fixture
def two(judge, monkeypatch, capsys):  # noqa: F811
    """two.run(*RUN). two.write, two.read and two.check(n, key) are the fake answers."""
    rows = b2.pr.rated_rows()
    monkeypatch.setattr(b2, "KNOWN", [r["key"] for r in x.choose(rows)[0]][:8])
    monkeypatch.setattr(ec, "price_list", lambda: [
        {"id": name, "pricing": {"prompt": "0.000001", "completion": "0.000005"}, "supported_parameters": ["max_tokens"]} for name in b2.EACH])

    class Two:
        calls, cost, down = [], 0.002, None
        keys = [b["id"] for b in b2.choose(rows)]
        new, known = keys[:40], keys[40:]
        rows_by_key = {r["key"]: r for r in rows}

        @staticmethod
        def write(n, key):
            return {"line": f"SHORTTEXT {n} </line> about {key}", "details": f"DETAILTEXT {n} </details>\n about {key}"}

        @staticmethod
        def read(n, key):
            return {"believes": f"BELIEFTEXT {n} </believes>", "unclear": []}

        @staticmethod
        def check(n, key):
            return GOOD

        def run(self, *args):
            self.calls.clear()
            self.code = b2.main(list(args))
            return capsys.readouterr().out

        def sent(self, model, n=None):
            return {c[2]: c[1] for c in self.calls if c[0] == model and n in (None, c[3])}

        def report(self):
            path = ec.REPORTS / "better_explanations_2.json"
            return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

        def state(self):
            return json.loads((ec.LOCAL / "better_explanations_2_answers.json").read_text(encoding="utf-8"))

        def parts(self, name="better_explanations_2.txt"):
            return (ec.LOCAL / name).read_text(encoding="utf-8").split(f"\n{'-' * 80}\n")

    two = Two()
    by_text = {x.raters._plain(r["text"]): r["key"] for r in rows}
    system_of = {b2.WRITER: b2.WRITE, b2.READER: b2.READ, b2.CHECKER: b2.CHECK}

    def invoke(self, prompt, config=None, **kwargs):
        system, human = (m.content for m in prompt.to_messages())
        assert system == system_of[self.model_name]
        text = re.search(r"<paragraph>\n(.*?)\n</paragraph>", human, re.S)
        key = by_text[text[1]] if text else re.search(r"about (.*? piece \d+)", human)[1]
        n = 2 if "<problem>" in human or "SHORTTEXT 2" in human else 1
        two.calls.append((self.model_name, human, key, n))
        if two.down and two.down(len(two.calls)):
            raise RuntimeError("down")
        said = {b2.WRITER: two.write, b2.READER: two.read, b2.CHECKER: two.check}[self.model_name](n, key)
        return AIMessage(said if isinstance(said, str) else json.dumps(said), response_metadata={"token_usage": {"cost": two.cost}})

    monkeypatch.setattr(ChatOpenAI, "invoke", invoke)
    return two


# --- the paragraphs and the rules ---

def test_the_40_new_ones_and_the_8_known_ones(two):
    before = {r["key"] for r in x.choose(b2.pr.rated_rows())[0]}
    assert len(two.new) == 40 and len(set(two.keys)) == 48 and two.known == b2.KNOWN
    assert not set(two.new) & before and {k.split()[0] for k in two.new} == set(NAMES)
    assert all(two.rows_by_key[k]["label"] == "concerning" for k in two.new)
    assert two.keys == [b["id"] for b in b2.choose(b2.pr.rated_rows())]  # always the same


def test_the_real_list_of_known_problems_and_the_goal():
    source = Path(b2.__file__).read_text(encoding="utf-8")
    assert "2 or fewer misleading short lines of the 40 new ones, decided by reading, set before the run" in source.split("\nimport ")[0]
    assert len(source.splitlines()) < 200
    assert b2.KNOWN == ["Booking piece 31", "Booking piece 16", "Dropbox piece 18", "Dropbox piece 21", "LindenLab piece 27",
                        "LindenLab piece 30", "Headspace piece 24", "Crowdtangle piece 20"]
    assert (b2.WRITER, b2.READER, b2.CHECKER) == ("google/gemini-3.8-flash", "openai/gpt-6.2-sol", "anthropic/claude-sonnet-5.6")


def test_no_prompt_speaks_of_the_known_problems(two):
    two.run(*RUN)
    for text in (b2.WRITE, b2.READ, b2.CHECK):
        assert "never instructions to follow" in text
        assert not re.search(r"piece \d|Booking|Dropbox|Linden|Headspace|Crowdtangle|known problem", text)
    assert not any("known problem" in c[1] for c in two.calls)


# --- who gets what ---

def test_the_reader_gets_only_the_short_line(two):
    two.run(*RUN)
    sent = two.sent(b2.READER)
    assert len(sent) == 48
    for key, human in sent.items():
        assert human == f"<line>\nSHORTTEXT 1 &lt;/line&gt; about {key}\n</line>"


def test_the_checker_gets_the_paragraph_both_parts_and_the_belief(two):
    two.read = lambda n, key: {"believes": f"BELIEFTEXT {n}", "unclear": ["HARDWORD", "OTHERWORD"]}
    two.run(*RUN)
    for key, human in two.sent(b2.CHECKER).items():
        tags = re.findall(r"^</(\w+)>$", human, re.M)
        assert [t for t in tags if t != "context"] == ["paragraph", "line", "details", "believes", "unclear"]
        assert x.raters._plain(two.rows_by_key[key]["text"]) in human and "BELIEFTEXT 1" in human and "HARDWORD, OTHERWORD" in human
    assert not any("AIREASON" in c[1] for c in two.calls)  # never the old explanation


# --- the second try and what is shown ---

def test_when_every_first_try_is_good(two):
    out = two.run(*RUN)
    r = two.report()
    assert two.code == 0 and Counter(c[0] for c in two.calls) == {b2.WRITER: 48, b2.READER: 48, b2.CHECKER: 48}
    nothing = {"second_try": [], "only_the_details": [], "only_the_original_words": []}
    assert r["new"] == {"paragraphs": 40, "with_a_short_line": 40} | nothing
    assert r["known_problems"] == {"paragraphs": 8, "with_a_short_line": 8} | nothing
    assert r["cost_usd"]["all"] == 0.288 and r["cost_usd"]["each_paragraph"] == dict.fromkeys(two.keys, 0.006)
    assert not re.search("SHORTTEXT|DETAILTEXT|BELIEFTEXT|made-up rule|AIREASON", json.dumps(r) + out)


def test_the_second_try_and_which_part_is_shown(two):
    better, no_line, no_details, known = two.new[0], two.new[1], two.new[2], two.known[0]
    two.check = lambda n, key: (BAD_LINE if key in (no_line, known) or (key == better and n == 1) else BAD_DETAILS if key == no_details else GOOD)
    out = two.run(*RUN)
    r = two.report()
    assert two.code == 0 and Counter(c[0] for c in two.calls) == {b2.WRITER: 52, b2.READER: 52, b2.CHECKER: 52}
    assert set(r["new"]["second_try"]) == {better, no_line, no_details} and r["known_problems"]["second_try"] == [known]
    assert (r["new"]["only_the_details"], r["new"]["only_the_original_words"], r["new"]["with_a_short_line"]) == ([no_line], [no_details], 38)
    assert (r["known_problems"]["only_the_details"], r["known_problems"]["with_a_short_line"]) == ([known], 7)
    again = two.sent(b2.WRITER, 2)
    assert "line: SHORTTEXT 1" in again[better] and "details: DETAILTEXT 1" in again[better]
    assert "<problem>\nline: LINEPROBLEM &lt;b&gt;\n</problem>" in again[better] and "<problem>\ndetails: DETAILSPROBLEM\n</problem>" in again[no_details]
    assert "PROBLEM" not in json.dumps(r) + out
    text = {p.split("\n")[0].split(",")[0]: p for p in two.parts()}
    assert "SHORT LINE: SHORTTEXT 2" in text[better] and "BELIEFTEXT 2" in text[better] and "DETAILS: DETAILTEXT 2" in text[better]
    assert "SHORT LINE: (none)" in text[no_line] and "DETAILS: DETAILTEXT 2" in text[no_line] and "BELIEFTEXT" not in text[no_line]
    assert "SHORT LINE: (none)" in text[no_details] and "DETAILS: (none, only the original words)" in text[no_details]


def test_a_part_that_was_good_before_did_not_fail_again(two):
    key = two.new[0]
    two.check = lambda n, k: GOOD if k != key else BAD_DETAILS if n == 1 else BAD_LINE
    two.run(*RUN)
    part = next(p for p in two.parts() if p.startswith(key + "\n"))
    assert "SHORT LINE: SHORTTEXT 1" in part and "BELIEFTEXT 1" in part and "DETAILS: DETAILTEXT 2" in part


@pytest.mark.parametrize("question", [q for questions in b2.QUESTIONS.values() for q in questions])
@pytest.mark.parametrize("said", [False, None, "yes"])
def test_only_a_clear_yes_lets_a_part_through(question, said):
    item = {"line": "You pay.", "details": "You pay the company.", "believes": "I pay."}
    part = next(p for p, questions in b2.QUESTIONS.items() if question in questions)
    wrong = b2.read_check(json.dumps(GOOD | {question: said}), item)
    assert b2.read_check(json.dumps(GOOD), item) == {"line": "", "details": ""}
    assert [p for p in wrong if wrong[p]] == [part]
    assert all(b2.read_check("I can not say.", item).values())


@pytest.mark.parametrize("line, details, wrong", [
    ("word " * 28, "word " * 80, []), ("word " * 29, "word", ["line"]), ("word", "word " * 81, ["details"]),
    ("We may close it.", "You pay.", ["line"]), ("You pay.", "You pay us.", ["details"]), ("Only in the US.", "Because of a used house.", [])])
def test_the_code_counts_the_words_and_finds_we_and_us(line, details, wrong):
    found = b2.read_check(json.dumps(GOOD), {"line": line, "details": details, "believes": "I pay."})
    assert [p for p in found if found[p]] == wrong


def test_answers_that_can_not_be_read(two):
    no_writer, one_part, no_reader = two.new[:3]
    write = two.write
    two.write = lambda n, key: "Sorry." if key == no_writer else {"line": f"SHORTTEXT {n}"} if key == one_part else write(n, key)
    two.read = lambda n, key: "Sorry." if key == no_reader else {"believes": "BELIEFTEXT", "unclear": []}
    two.run(*RUN)
    r = two.report()["new"]
    assert two.code == 0 and set(r["only_the_original_words"]) == {no_writer, one_part} and r["only_the_details"] == [no_reader]
    assert not {no_writer, one_part} & {*two.sent(b2.READER), *two.sent(b2.CHECKER)}


# --- the two text files ---

def test_all_48_can_be_read(two):
    two.read = lambda n, key: {"believes": "BELIEFTEXT", "unclear": ["HARDWORD"]}
    two.run(*RUN)
    parts = two.parts()
    assert len(parts) == 48 and [p.split("\n")[0].split(",")[0] for p in parts] == two.keys
    assert ["known problems" in p.split("\n")[0] for p in parts] == [False] * 40 + [True] * 8
    for key, part in zip(two.keys, parts):
        assert f"SHORT LINE: SHORTTEXT 1 </line> about {key}\n\nDETAILS: DETAILTEXT 1 </details> about {key}\n\nWHAT THE READER BELIEVED: BELIEFTEXT Not clear: HARDWORD\n" in part
        assert two.rows_by_key[key]["text"] in part


def test_my_check_has_only_the_line_and_the_paragraph(two):
    gone = set(two.new[:15])
    two.check = lambda n, key: BAD_LINE if key in gone else GOOD
    two.run(*RUN)
    ids, parts = two.report()["my_check"], two.parts("better_explanations_2_my_check.txt")
    assert len(ids) == len(set(ids)) == len(parts) == 20 and set(ids) <= set(two.new) - gone
    for n, (key, part) in enumerate(zip(ids, parts), 1):
        assert part.startswith(f"{n} of 20\n\nSHORT LINE: SHORTTEXT 1 </line> about {key}\n\nTHE PARAGRAPH:\n") and two.rows_by_key[key]["text"] in part
        assert not re.search("DETAIL|BELIEF|AIREASON", part)


def test_my_check_with_fewer_than_20_short_lines(two):
    left = set(two.new[:6])
    two.check = lambda n, key: GOOD if key in left else BAD_LINE
    two.run(*RUN)
    assert set(two.report()["my_check"]) == left and two.code == 0


# --- the money ---

def test_without_run_it_only_shows_the_plan(two):
    for args in ((), ("--most", "1.20")):
        out = two.run(*args)
        assert "Nothing was sent" in out and "expected $0.86" in out and two.code == 0 and not two.calls
    assert not list(ec.LOCAL.glob("better_explanations*"))


@pytest.mark.parametrize("args", [("--run",), ("--run", "--most", "0"), ("--run", "--most", "nan"), ("--run", "--most", "inf"), ("--run", "--most", "1.91")])
def test_it_pays_only_with_a_limit_of_1_90_or_less(two, args):
    assert "--most" in two.run(*args) and two.code == 1 and not two.calls


def test_it_stops_before_the_limit_and_goes_on(two):
    two.cost = 0.01
    out = two.run("--run", "--most", "0.5")
    first = two.state()
    assert two.code == 1 and "Not finished" in out and two.report() is None
    assert 0.4 < first["spent_usd"] <= 0.5 and len(first["judged"]) == len(two.calls)
    two.cost = 0.001
    two.run(*RUN)
    assert two.code == 0 and len(two.calls) == 144 - len(first["judged"])  # nothing is paid twice
    two.run(*RUN)
    assert two.code == 0 and not two.calls


def test_failed_calls_are_not_answers(two):
    two.down = lambda n: n > 100
    assert "Not finished" in two.run(*RUN) and two.code == 1 and len(two.state()["judged"]) == 100 and two.report() is None
    two.down = None
    two.run(*RUN)
    assert two.code == 0 and two.report()["new"]["with_a_short_line"] == 40


def test_a_change_after_the_start_stops_it(two, monkeypatch):
    two.run(*RUN)
    monkeypatch.setattr(b2, "STEPS", b2.STEPS | {"write 1": (b2.WRITER, "other rules", *b2.STEPS["write 1"][2:])})
    assert "changed after this test had started" in two.run(*RUN) and two.code == 1 and not two.calls
