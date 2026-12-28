# Idea B, try 3: my guide and all my answers are shown, the changed answers are used and the files
# are left alone, the new goal, the two free checks, and that it runs only once.
#
# The documents are made up and Gemini is faked. Run: python -m pytest tests/test_second_look_3.py

import json
import re

import pytest
from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI

from test_legal_bert import corpus  # noqa: F401  also sets the paths
from test_second_look import look  # noqa: F401
from test_second_look_2 import A, B, second  # noqa: F401

import second_look_3 as three  # noqa: E402

jf, pr, sl, two = three.jf, three.pr, three.sl, three.two
REAL = {"CHANGED": three.CHANGED, "GROUPS": three.GROUPS, "WANTED": three.WANTED}


@pytest.fixture
def third(second, monkeypatch, tmp_path, capsys):  # noqa: F811
    """third.run(*B) runs it, after try 2. third.say(text) is the fake answer. 3 of my answers change."""
    second.run(*A)
    second.answer()
    second.run(*B)
    look, places = second.look, jf.places_of(jf.read_key())  # noqa: F811
    wanted = [k for k, a in look.said.items() if a == "yes"]
    page_2 = second.read("warn_me_2_key.json")["items"]
    examples = second.read("second_look_2.json")["examples"]
    monkeypatch.setattr(three, "CHANGED", {jf.PAGE: [places[k][0] for k in wanted[:2]], two.PAGE: list(page_2)[1:2]})
    monkeypatch.setattr(three, "EXAMPLES", {"warn": examples["warn"] - 3, "normal": examples["normal"] + 3})
    monkeypatch.setattr(three, "LEFT", len(wanted) - 2)
    monkeypatch.setattr(three, "WANTED", len(wanted) - 3)
    monkeypatch.setattr(three, "GROUPS", tmp_path / "groups.json")
    extra = [r["key"] for r in look.rows if not r["marked"] and (r["label"] == "concerning" or r["key"] in look.added)]
    sl.ft.write(three.GROUPS, {"groups": {"money": extra[:20], "court": extra[20:]}})

    class Third:
        calls, cost, read = [], 0.002, staticmethod(second.read)
        rows, said, added, high = {r["key"]: r for r in look.rows}, look.said, look.added, set(second.high)
        changed = [*wanted[:2], page_2[list(page_2)[1]]["key"]]
        still_wanted, extra_keys, new_page = wanted[2:], extra, list(page_2.values())

        @staticmethod
        def say(key):
            return '{"answer": "warn"}'

        def run(self, *args):
            self.calls.clear()
            self.code = three.main(list(args))
            return capsys.readouterr().out

    third = Third()
    by_text = {sl.raters._plain(r["text"]): r["key"] for r in look.rows}

    def invoke(self, prompt, config=None, **kwargs):
        system, human = prompt.to_messages()
        key = by_text[re.search(r"<paragraph>\n(.*?)\n</paragraph>", human.content, re.S)[1]]
        third.calls.append((system.content, human.content, key))
        return AIMessage(third.say(key), response_metadata={"token_usage": {"cost": third.cost}})

    monkeypatch.setattr(ChatOpenAI, "invoke", invoke)
    return third


def test_every_call_gets_my_guide_and_all_my_answers_of_other_documents(third):
    files = [sl.MY_ANSWERS, *two.DOWNLOADS.glob("*.csv")]
    before = [f.read_bytes() for f in files]
    third.run(*B)
    assert third.code == 0 and {k for *_, k in third.calls}.isdisjoint(third.high | third.added) and len(third.calls) == 141
    mine = {k: {"yes": "warn", "no": "normal"}[a] for k, a in third.said.items()}
    mine |= {i["key"]: "warn" if n % 2 else "normal" for n, i in enumerate(third.new_page)}
    mine |= dict.fromkeys(third.changed, "normal")
    text = {k: r["text"] for k, r in third.rows.items()} | {i["key"]: i["text"] for i in third.new_page}
    order = [k for k in third.rows if k in mine] + [i["key"] for i in third.new_page]
    for system, human, key in third.calls:
        assert system == three.RULES
        shown = re.findall(r'<example answer="(.*?)">\n(.*?)\n</example>', human, re.S)
        assert shown == [(mine[k], sl.raters._plain(text[k])) for k in order if k.split(" piece ")[0] != third.rows[key]["document"]]
    assert [f.read_bytes() for f in files] == before


def test_the_question_has_the_guide_word_for_word_and_the_rest_of_try_2():
    guide = REAL["GROUPS"].parent.parent.joinpath("warning_guide.txt").read_text(encoding="utf-8")
    assert guide.startswith("Warn me when:") and guide.strip() in three.RULES
    assert "the example wins" in three.RULES and 'When you are not sure, answer "warn"' in three.RULES
    assert all(part in three.RULES for part in sl.RULES.split("Return only JSON:")) and three.RULES != sl.RULES


@pytest.mark.parametrize("page", [jf.PAGE, two.PAGE])
@pytest.mark.parametrize("which", ["missing", "no"])
def test_a_changed_id_that_is_missing_or_was_not_yes_stops_it(third, monkeypatch, page, which):
    code = "zzzzz" if which == "missing" else (
        list(third.read("warn_me_2_key.json")["items"])[0] if page == two.PAGE
        else jf.places_of(jf.read_key())[next(k for k, a in third.said.items() if a == "no")][0])
    monkeypatch.setitem(three.CHANGED, page, [code])
    assert f'"{which}"' in third.run(*B) and third.code == 1 and not third.calls


@pytest.mark.parametrize("name, wrong", [("LEFT", 1), ("EXAMPLES", {"warn": 1, "normal": 1})])
def test_wrong_counts_stop_it(third, monkeypatch, name, wrong):
    monkeypatch.setattr(three, name, wrong)
    assert "There must be" in third.run(*B) and third.code == 1 and not third.calls


def test_other_flags_that_stay_than_in_try_2_stop_it(third):
    path = three.ec.REPORTS / "second_look_2.json"
    report = third.read("second_look_2.json")
    sl.ft.write(path, report | {"stay_because_of_the_score": report["stay_because_of_the_score"][1:]})
    assert "not the ones of try 2" in third.run(*B) and not third.calls


def test_the_counts_the_goal_and_the_report(third):
    asked_wanted = [k for k in third.still_wanted if k not in third.high]
    lost = asked_wanted[0]

    def say(key):  # keeps the unfair ones, takes the other extra ones away, and one reply is broken
        if key == asked_wanted[1]:
            return "I can not say."
        return json.dumps({"answer": "warn" if third.rows[key]["marked"] or key in third.still_wanted and key != lost else "normal"})

    third.say = say
    out = third.run(*B)
    r = third.read("second_look_3.json")
    new = r["results"]["with Legal-BERT"]
    stay = {k for k in third.extra_keys if k in third.high | third.added or k in third.still_wanted and k != lost}
    assert third.code == 0 and new["after"]["caught"] == 123 and new["after"]["extra"] == len(stay)
    assert new["wanted_of_the_17"] == three.LEFT - 1 and r["no_clear_answer"] == [asked_wanted[1]]
    old = [k for k, a in third.said.items() if a == "yes" and k in stay]
    assert new["wanted_of_the_21_old_answers"] == len(old)
    assert new["goals_reached"] == (len(stay) <= 40) and r["goals"]["wanted_at_least"] == three.WANTED
    assert sum(new["extra_by_group"].values()) == len(stay) and sum(r["today"]["extra_by_group"].values()) == 60
    assert r["only_this_counts"] == "with Legal-BERT" and "try 3 of 3" in r["check"] and "cost_usd" in r
    assert ("TRY 3 PASSED" in out) == new["goals_reached"]
    assert not re.search("made-up rule|NEWTEXT|AIREASON|ZEBRANOTE|Warn me when", json.dumps(r) + out)


@pytest.mark.parametrize("caught, extra, wanted, reached", [
    (121, 40, 15, True), (120, 40, 15, False), (121, 41, 15, False), (121, 40, 14, False)])
def test_all_three_goals_are_needed(monkeypatch, caught, extra, wanted, reached):
    monkeypatch.setattr(sl, "WANTED", REAL["WANTED"])
    flags = [{"key": f"{m} {n}", "marked": m, "label": "concerning"} for m, count in ((True, caught), (False, extra)) for n in range(count)]
    said = {f"False {n}": "yes" for n in range(wanted)}
    assert three.count_as_before(flags, said, dict.fromkeys((f["key"] for f in flags), "warn"))["goals_reached"] == reached


def test_try_2_is_counted_again_without_a_pass(third):
    third.run(*B)
    again, first = third.read("second_look_3.json")["try_2_again"], third.read("second_look_2.json")["results"]["with Legal-BERT"]
    assert (again["after"]["caught"], again["after"]["extra"]) == (first["after"]["caught"], first["after"]["extra"])
    assert again["wanted_of_the_21_old_answers"] == first["wanted_of_the_21"] and "goals_reached" not in again
    assert again["wanted_of_the_17"] == first["wanted_of_the_21"] - sum(k in third.high for k in third.changed)
    assert third.read("second_look_2.json")["results"]["with Legal-BERT"] == first


def test_the_estimate_for_a_whole_contract():
    paragraphs = [{"rated": {"marked": True}}] * 4 + [{"rated": {"marked": False}}] * 5 + [{}] * 11
    flags = [{"document": "A", "marked": m} for m in (True, True, True, False, False)] + [{"document": "B", "marked": False}]
    r = three.whole_contract([{"name": "A", "paragraphs": paragraphs}], flags)
    # 2 of the 5 others are flagged, so about 6.4 of all 16
    assert r["documents"]["A"] == {"paragraphs": 20, "on_marked": 3, "on_others": 6.4}
    assert (r["flags"], r["on_marked"], r["percent_on_marked"]) == (9, 3, 32) and "estimate" in r["about"]


def test_an_extra_flag_without_a_group_stops_it(third):
    sl.ft.write(three.GROUPS, {"groups": {"money": third.extra_keys[1:]}})
    assert third.extra_keys[0] in third.run(*B) and third.code == 1 and not third.calls


def test_the_real_groups_and_changed_answers():
    groups = json.loads(REAL["GROUPS"].read_text(encoding="utf-8"))["groups"]
    keys = [k for some in groups.values() for k in some]
    assert 5 <= len(groups) <= 8 and len(keys) == len(set(keys)) == 66
    assert {page: len(codes) for page, codes in REAL["CHANGED"].items()} == {"warn_me_1": 4, "warn_me_2": 3}


def test_the_plan_is_free(third):
    out = third.run()
    assert third.code == 0 and not third.calls and "141 calls" in out and "Expected now" in out and "ESTIMATE" in out and "try 2 again" in out
    assert third.read("second_look_3.json") is None and third.read("second_look_3_answers.json") is None


@pytest.mark.parametrize("args", [("--run",), ("--run", "--most", "2.01"), ("--run", "--most", "0"), ("--run", "--most", "nan")])
def test_nothing_is_paid_without_a_limit_or_over_it(third, args):
    assert "--most" in third.run(*args) and third.code == 1 and not third.calls


def test_it_stops_before_2_dollars_goes_on_and_runs_only_once(third):
    third.cost = 0.02
    assert "Not finished" in third.run(*B) and third.code == 1
    state = third.read("second_look_3_answers.json")
    done = len(state["judged"])
    assert 1.8 < state["spent_usd"] <= 2 and 0 < done == len(third.calls) < 141 and third.read("second_look_3.json") is None
    sl.ft.write(three.ec.LOCAL / "second_look_3_answers.json", state | {"spent_usd": 0.1})
    third.cost = 0.001
    third.run(*B)
    assert third.code == 0 and len(third.calls) == 141 - done
    first, third.say = third.read("second_look_3.json"), lambda key: '{"answer": "normal"}'
    (three.ec.LOCAL / "second_look_3_answers.json").rename(three.ec.LOCAL / "away.json")
    assert "runs only once" in third.run(*B) and third.code == 0 and not third.calls and third.read("second_look_3.json") == first
