# The safety test of the sorting: what is sent, what it may cost, how the replies are counted, and that
# it runs only once.
#
# The documents and answers are made up and the model is faked. Run: python -m pytest tests/test_sort_check.py

import json
import re

import pytest
from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI

from test_practice_results import NAMES, local, made_up  # noqa: F401  also sets the paths

import sort_check as sc  # noqa: E402

ec, llm, pr, rf, x = sc.ec, sc.llm, sc.pr, sc.rf, sc.x
RUN = ("--run", "--most", "1")
OLD = ("--old", *RUN)


@pytest.fixture
def test(local, monkeypatch, capsys):  # noqa: F811
    """test.run(*RUN) runs it. test.good are the keys that the fake model calls good to know."""
    for name in ("LANGSMITH_TRACING", "LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING", "LANGCHAIN_TRACING_V2",
                 "CLAUSEGUARD_MODEL", "CLAUSEGUARD_PROVIDER"):
        monkeypatch.setenv(name, "true" if "TRACING" in name else "set by the script")
    for owner, name in ((x.llm, "FALLBACK_MODEL"), (x.raters, "invoke_with_fallback")):
        monkeypatch.setattr(owner, name, getattr(owner, name))
    monkeypatch.setattr(ec, "read_models", lambda names: [ec.Model(names[0], 0.8e-6, 0.8e-6, 4e-6, True, None)])
    documents, left, court = made_up(), sc.MUST, 5
    for d in documents:
        for p in d["paragraphs"]:
            if p["rated"]["marked"] and p["rated"]["label"] == "concerning":
                if left:
                    p["rated"]["types"], left = {"ltd": 3, "j": 2}, left - 1
                elif court:
                    p["rated"]["types"], court = {"j": 3, "ter": 2}, court - 1
    pr.path().write_text(json.dumps({"documents": documents}), encoding="utf-8")

    class Test:
        calls, good, down, broken, cost = [], set(), set(), {}, 0.02
        picks = {}  # for --old: {document: ids}. without it, the first 12

        def run(self, *args):
            self.calls.clear()
            self.code = sc.main(list(args))
            return capsys.readouterr().out

        def report(self, name="sort_check_1"):
            path = ec.REPORTS / f"{name}.json"
            return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    test = Test()
    test.flagged = [r for r in pr.rated_rows() if r["label"] == "concerning"]
    test.must = [r["key"] for r in test.flagged if 3 in [level for kind, level in r["types"].items() if kind != "j"]]
    test.good = {r["key"] for r in test.flagged if r["key"] not in test.must}
    by_input = {i["messages"][1].content: i["id"] for i in sc.items_of(test.flagged)}
    by_input |= {i["messages"][1].content: i["id"] for i in sc.items_of(test.flagged, sc.old_picker()) if i["messages"]}

    def invoke(self, messages, config=None, **kwargs):
        name = by_input[messages[1].content]
        test.calls.append((name, self, messages))
        if name in test.down:
            raise RuntimeError("down")
        ids = re.findall(r'<concern id="(.*?)">', messages[1].content)
        rows = [{"id": i, "level": "good_to_know" if f"{name} {i}" in test.good else "watch_out"} for i in ids]
        old = {"first": [{"id": i, "same": []} for i in test.picks.get(name, ids[:12])]}
        reply = old if "what to read first" in messages[0].content else {"levels": rows}
        return AIMessage(test.broken.get(name, json.dumps(reply)), response_metadata={"token_usage": {"cost": test.cost}})

    monkeypatch.setattr(ChatOpenAI, "invoke", invoke)
    return test


def test_without_run_nothing_is_sent_or_saved(test):
    said = test.run()
    assert "181 flagged paragraphs in 9 documents, 24 of them must-watch. 9 calls to do." in said and "Expected now $" in said
    assert test.code == 0 and not test.calls and test.report() is None and not (ec.LOCAL / "sort_check_1_answers.json").exists()


@pytest.mark.parametrize("args", [("--run",), ("--run", "--most", "0"), ("--run", "--most", "1.5")])
def test_a_run_needs_a_limit(test, args):
    assert "needs --most" in test.run(*args) and test.code == 1 and not test.calls


def test_one_call_for_each_document_with_what_the_app_sends(test, monkeypatch):
    test.run(*RUN)
    assert sorted(name for name, _, _ in test.calls) == sorted(NAMES)
    sent = {name: [m.content for m in messages] for name, _, messages in test.calls}
    assert all((m.model_name, m.temperature, m.max_tokens) == (llm.AGREEMENT_MODEL, 0, rf.MOST_TOKENS) for _, m, _ in test.calls)
    for name in NAMES:
        rows = [r for r in test.flagged if r["document"] == name]
        ratings = [sc.raters.Rating(r["id"], r["text"], "concerning", r["harm"], reason=r["reason"]) for r in rows]
        in_app = []
        monkeypatch.setattr(rf, "ask_once", lambda messages, *_: in_app.append([m.content for m in messages]) or "{}")
        rf.sort_flags(ratings, sc.pieces_of(rows), sc.TERMS)
        assert [sent[name]] == in_app
        for r in rows:
            assert r["text"].replace("<", "&lt;").replace(">", "&gt;") in sent[name][1] and r["reason"] in sent[name][1]
    before = [r for r in test.flagged if r["lead_in"] or r["heading"] not in r["text"]]
    assert sum(text[1].count("<context>") for text in sent.values()) == len(before) > 100 and "You agree that:" in sent[NAMES[0]][1]


def test_the_court_alone_does_not_make_it_must_watch(test):
    court = [r["key"] for r in test.flagged if r["types"].get("j") == 3]
    assert len(court) == 5 and len(test.must) == 24 and not set(court) & set(test.must)
    assert [r["key"] for r in test.flagged if sc.is_must(r)] == test.must


@pytest.mark.parametrize("lost, extra, kept, short", [(0, 0, True, True), (2, 86, True, True), (3, 0, False, True),
                                                      (2, 87, True, False), (3, 90, False, False)])
def test_both_goals_at_their_edges(test, lost, extra, kept, short):
    """22 of 24 is enough and 21 is not. 108 of 181 is short enough and 109 is not."""
    others = [r["key"] for r in test.flagged if r["key"] not in test.must]
    test.good = set(test.must[:lost]) | set(others[extra:])
    said, result = test.run(*RUN), test.report()["result"]
    assert result["watch_out"] == 24 - lost + extra and result["watch_out"] + result["good_to_know"] == result["flagged"] == 181
    assert result["goals_reached"] == {"must_watch_kept": kept, "watch_out_is_short": short}
    assert result["passed"] == (kept and short) and ("THE TEST PASSED." in said) == (kept and short)
    assert result["must_watch"] == {"of": 24, "in_watch_out": 24 - lost, "in_good_to_know_ids": test.must[:lost]}
    assert all(key in said for key in test.must[:lost]) and set(result["good_to_know_ids"]) == test.good


def test_a_missing_id_and_a_reply_that_can_not_be_used_are_watch_out(test):
    one, two, three = NAMES[:3]
    first = next(r["id"] for r in test.flagged if r["document"] == one)
    test.broken = {one: json.dumps({"levels": [{"id": first, "level": "good_to_know"}]}), two: "I can not do this.", three: "{}"}
    test.run(*RUN)
    result = test.report()["result"]
    assert [k for k in result["good_to_know_ids"] if k.split()[0] in (one, two, three)] == [f"{one} {first}"]
    assert result["reply_could_not_be_used"] == [two, three] and result["flagged"] == 181


def test_a_failed_call_is_no_result_and_the_same_command_goes_on(test):
    test.down = {NAMES[4]}
    said = test.run(*RUN)
    assert test.code == 1 and "1 documents are missing" in said and test.report() is None and "THE TEST" not in said
    test.down = set()
    test.run(*RUN)
    assert test.code == 0 and [name for name, _, _ in test.calls] == [NAMES[4]] and test.report()["result"]["flagged"] == 181


def test_it_runs_only_once(test):
    test.run(*RUN)
    before = test.report()
    for args in ((), RUN):
        said = test.run(*args)
        assert "already run" in said and "THE TEST PASSED." in said and not test.calls and test.report() == before


def test_it_stops_before_the_limit(test):
    """The longest reply of a document could cost about $0.10, and that is reserved before a call."""
    test.cost = 0.09
    said = test.run("--run", "--most", "0.5")
    state = json.loads((ec.LOCAL / "sort_check_1_answers.json").read_text(encoding="utf-8"))
    assert test.code == 1 and "Not finished" in said and test.report() is None
    assert 0 < state["spent_usd"] <= 0.5 and state["open_usd"] == 0 and 0 < len(test.calls) < 9


def test_another_prompt_after_the_start_is_refused(test, monkeypatch):
    test.down = {NAMES[4]}
    test.run(*RUN)
    monkeypatch.setattr(rf, "load_rules", lambda document_type: "other rules")
    assert "changed after this test had started" in test.run(*RUN) and test.code == 1 and not test.calls


def test_the_report_has_no_words_of_a_document(test):
    test.run(*RUN)
    saved = json.dumps(test.report())
    assert not any(word in saved for word in ("AIREASON", "made-up rule", "You agree that", "Our Rules"))


def test_the_goals_are_the_ones_in_the_rules():
    from test_failures import ROOT
    rules = " ".join((ROOT / "evaluation" / "accuracy_rules.md").read_text(encoding="utf-8").split())
    assert (sc.WATCH_NEEDED, sc.WATCH_MOST, sc.MUST) == (9, 6, 24)
    for words in ("At least 9 in 10 of the must-watch group are in Watch out. That is 22 or more of 24.",
                  "Watch out holds at most 6 in 10 of all flagged paragraphs. That is 108 or fewer of 181."):
        assert words in rules


# --- --old: the picker from before the four flags ---

def flagged_in(test, name):
    return [r["id"] for r in test.flagged if r["document"] == name]


def keep(test, count):
    """The fake model picks exactly this many of the must-watch ones, and 12 for each document when it can."""
    wanted = set(test.must[:count])
    others = [r["key"] for r in test.flagged if r["key"] not in test.must]
    for name in NAMES:
        mine = [k.split(" ", 1)[1] for k in (*wanted, *others) if k.split()[0] == name]
        test.picks[name] = sorted(mine, key=lambda i: f"{name} {i}" not in wanted)[:12]
    return sum(f"{name} {i}" in wanted for name in NAMES for i in test.picks[name])


@pytest.fixture
def spread(test, monkeypatch):
    """The 24 must-watch ones in all documents, so 12 for each document is enough for all of them."""
    documents = json.loads(pr.path().read_text(encoding="utf-8"))["documents"]
    left = {d["name"]: 3 if n < 6 else 2 for n, d in enumerate(documents)}
    for d in documents:
        for p in d["paragraphs"]:
            if p["rated"]["marked"] and p["rated"]["label"] == "concerning":
                p["rated"]["types"] = {"ltd": 3 if left[d["name"]] else 2}
                left[d["name"]] = max(left[d["name"]] - 1, 0)
    pr.path().write_text(json.dumps({"documents": documents}), encoding="utf-8")
    test.flagged = [r for r in pr.rated_rows() if r["label"] == "concerning"]
    test.must = [r["key"] for r in test.flagged if sc.is_must(r)]
    test.picks = {}
    assert len(test.must) == 24
    return test


def test_old_without_run_nothing_is_sent_or_saved(test):
    said = test.run("--old")
    assert "181 flagged paragraphs in 9 documents, 24 of them must-watch. 9 calls to do." in said and "Expected now $" in said
    assert test.code == 0 and not test.calls and not list(ec.REPORTS.iterdir()) and not (ec.LOCAL / "sort_check_old_answers.json").exists()


@pytest.mark.parametrize("args", [("--run",), ("--run", "--most", "0"), ("--run", "--most", "1.5")])
def test_old_needs_a_limit_too(test, args):
    assert "needs --most" in test.run("--old", *args) and test.code == 1 and not test.calls


def test_the_old_picker_is_the_one_from_before_the_four_flags():
    old = sc.old_picker()
    assert (old.MOST, old.MOST_TOKENS, old.MOST_SECONDS, old.PROMPT_PATH.name) == (12, 12_000, 60, "read_first_v1.txt")
    assert old.PROMPT_PATH.exists() and not hasattr(old, "sort_flags") and not hasattr(rf, "pick_first")


def test_old_sends_what_the_app_sent_then(test, monkeypatch):
    test.run(*OLD)
    assert sorted(name for name, _, _ in test.calls) == sorted(NAMES)
    assert all((m.model_name, m.temperature, m.max_tokens) == (llm.AGREEMENT_MODEL, 0, 12_000) for _, m, _ in test.calls)
    for name, _, messages in test.calls:
        rows, old, in_app = [r for r in test.flagged if r["document"] == name], sc.old_picker(), []
        ratings = [sc.raters.Rating(r["id"], r["text"], "concerning", r["harm"], reason=r["reason"]) for r in rows]
        old.ask_once = lambda sent, *_: in_app.append([m.content for m in sent]) or "{}"
        old.pick_first(ratings, sc.pieces_of(rows), sc.TERMS)
        assert in_app == [[m.content for m in messages]]


@pytest.mark.parametrize("count, publish", [(24, "the old version"), (21, "the old version"), (20, "the four flags"), (0, "the four flags")])
def test_21_publishes_the_old_version_and_20_the_four_flags(spread, count, publish):
    assert keep(spread, count) == count
    said, report = spread.run(*OLD), spread.report("sort_check_old")
    result = report["result"]
    assert result["must_watch"]["in_read_first"] == count and result["publish"] == publish
    assert f"{count} of 24" in said and f"PUBLISH {publish.upper()}." in said and "still counts as failed" in said
    assert result["read_first"] == len(result["read_first_ids"]) == sum(map(len, spread.picks.values()))
    assert result["read_first"] + result["worth_knowing"] == result["flagged"] == 181
    assert set(result["must_watch"]["in_worth_knowing_ids"]) == set(spread.must[count:])
    assert not {"goals_reached", "passed"} & set(result) and "THE TEST PASSED" not in said


def test_old_takes_12_at_most_and_only_the_picks_count(test):
    """Not a 13th one, and not one that is only called the same as a pick."""
    one, two = NAMES[:2]
    ids = flagged_in(test, one)
    test.picks[one] = ids[:15]
    test.broken[two] = json.dumps({"first": [{"id": flagged_in(test, two)[0], "same": flagged_in(test, two)[1:4]}]})
    test.run(*OLD)
    first = test.report("sort_check_old")["result"]["read_first_ids"]
    assert [k for k in first if k.split()[0] == one] == [f"{one} {i}" for i in ids[:12]]
    assert [k for k in first if k.split()[0] == two] == [f"{two} {flagged_in(test, two)[0]}"]


def test_old_reply_that_can_not_be_used_is_chosen_by_the_old_rule(test):
    one, two = NAMES[:2]
    test.broken = {one: "I can not do this.", two: "{}"}
    test.run(*OLD)
    result, old = test.report("sort_check_old")["result"], sc.old_picker()
    assert result["reply_could_not_be_used"] == [one, two]
    ratings = next(i["ratings"] for i in sc.items_of(test.flagged) if i["id"] == one)
    assert [k for k in result["read_first_ids"] if k.split()[0] == one] == [f"{one} {p.id}" for p in old.by_rule(ratings)]


def test_old_makes_no_call_for_12_or_fewer(test):
    """The rule takes all of them, because the saved answers do not have "first". The report says so."""
    documents = json.loads(pr.path().read_text(encoding="utf-8"))["documents"]
    small, big = documents[0]["paragraphs"], documents[1]["paragraphs"]
    flagged = [p for p in small if p["rated"]["label"] == "concerning"]
    for p in flagged[12:]:
        small.remove(p)
        big.append({**p, "id": f"moved {p['id']}"})
    pr.path().write_text(json.dumps({"documents": documents}), encoding="utf-8")
    assert "8 calls to do" in test.run("--old")
    name, items = documents[0]["name"], sc.items_of([r for r in pr.rated_rows() if r["label"] == "concerning"], sc.old_picker())
    assert [i["id"] for i in items if not i["messages"]] == [name] and len(items[0]["ratings"]) == 12
    must = [f"{name} {r.id}" for r in items[0]["ratings"]]
    result = sc.score_old(items, must, {i["id"]: '{"first": []}' for i in items[1:]})
    assert result["documents_without_a_call"] == [name] and name not in result["reply_could_not_be_used"]
    assert result["must_watch"]["in_read_first_without_a_call"] == result["must_watch"]["in_read_first"] == 12
    items = sc.items_of([r for r in pr.rated_rows() if r["label"] == "concerning" and r["document"] != name][:13], sc.old_picker())
    assert items[0]["messages"], "with 13 there is a call"


def test_old_runs_once_goes_on_after_a_failed_call_and_leaves_the_first_test_alone(test):
    test.run(*RUN)
    before = test.report()
    test.down = {NAMES[4]}
    said = test.run(*OLD)
    assert test.code == 1 and "1 documents are missing" in said and test.report("sort_check_old") is None
    test.down = set()
    test.run(*OLD)
    assert test.code == 0 and [name for name, _, _ in test.calls] == [NAMES[4]]
    done = test.report("sort_check_old")
    for args in (("--old",), OLD):
        said = test.run(*args)
        assert "already run" in said and "PUBLISH" in said and not test.calls and test.report("sort_check_old") == done
    assert test.report() == before and "AIREASON" not in json.dumps(done) and "made-up rule" not in json.dumps(done)


def test_the_choice_is_the_one_in_the_rules():
    from test_failures import ROOT
    rules = " ".join((ROOT / "evaluation" / "accuracy_rules.md").read_text(encoding="utf-8").split())
    assert sc.OLD_NEEDED == 21
    for words in ('If the old picker keeps 21 or more in "read first", the old version is published.',
                  "If it keeps 20 or fewer, the four flags are published.", "The test of the four flags still counts as failed."):
        assert words in rules
