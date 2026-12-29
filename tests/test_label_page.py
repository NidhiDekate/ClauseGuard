# The page on which I judge what the experts marked, and the count that picks g2 or g3: what the page shows
# and must not show, what a run may cost, how the answers are weighted, and when g3 wins.
#
# The documents and answers are made up and both models are faked. Run: python -m pytest tests/test_label_page.py

import json
import re
from fractions import Fraction

import pytest
from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI

from test_judge_flags import data_of, save
from test_practice_results import NAMES, local  # noqa: F401  also sets the paths

import label_page as lp  # noqa: E402
import score_labels as sc  # noqa: E402

be, ec, ex, jf, jp, pr, x = lp.be, lp.ec, lp.ex, lp.jf, lp.jp, lp.pr, lp.x
RUN = ("--run", "--most", "2")
GOOD, BAD = '{"true": true, "complete": true}', '{"true": false, "complete": true, "problem": "PROBLEMTEXT"}'


@pytest.fixture
def page(local, monkeypatch, tmp_path, capsys):  # noqa: F811
    """page.run(*RUN) runs it. page.check(key) is what the fake checker says. 60 explanations are saved, one of them never good."""
    monkeypatch.setattr(jp, "FOLDER", tmp_path / "page")
    jf.make()
    for name in ("LANGSMITH_TRACING", "LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING", "LANGCHAIN_TRACING_V2",
                 "CLAUSEGUARD_MODEL", "CLAUSEGUARD_PROVIDER"):
        monkeypatch.setenv(name, "true" if "TRACING" in name else "set by the script")
    for owner, name in ((x.llm, "FALLBACK_MODEL"), (x.raters, "invoke_with_fallback")):
        monkeypatch.setattr(owner, name, getattr(owner, name))

    rows = pr.rated_rows()
    sixty = [r["key"] for r in x.choose(rows)[0]]
    never = next(r["key"] for r in rows if r["marked"] and r["key"] in sixty)
    judged = {}
    for k in sixty:
        for n in (1, 2) if k == never else (1,):
            judged |= {f"{k} write {n}": {"text": f"SAVEDTEXT {k.split()[-1]}"}, f"{k} check {n}": {"problem": "bad" if k == never else ""}}
    ec.ft.write(ec.LOCAL / "better_explanations_1_answers.json", {"judged": judged})
    ec.ft.write(ec.LOCAL / lp.NO_REPORT, {"spent_usd": 0.44})
    for name, content in {"better_explanations_1": {"date": "2026-12-26", "cost_usd": {"each_paragraph": 0.01, "all": 0.8}},
                          "guide_in_main_1": {"date": "2026-12-28", "cost_usd": 1.1}, "older": {"date": "2026-12-25", "cost_usd": 50},
                          "a_list": [], "without": {"date": "2026-12-28"}}.items():
        ec.ft.write(ec.REPORTS / f"{name}.json", content)

    class Page:
        calls, cost, error = [], 0.002, None

        @staticmethod
        def check(key):
            return GOOD

        def run(self, *args):
            self.calls.clear()
            self.code = lp.main(list(args))
            return capsys.readouterr().out

        def read(self, folder, name):
            path = folder / name
            return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

        def html(self):
            path = jp.FOLDER / "warn_me_3.html"
            return path.read_text(encoding="utf-8") if path.exists() else None

    page = Page()
    page.rows, page.sixty, page.never = {r["key"]: r for r in rows}, sixty, never
    by_text = {x.raters._plain(r["text"]): r["key"] for r in rows}

    def invoke(self, prompt, config=None, **kwargs):
        system, human = (m.content for m in prompt)
        key = by_text[re.search(r"<paragraph>\n(.*?)\n</paragraph>", human, re.S)[1]]
        page.calls.append((self.model_name, system, key))
        if page.error:
            raise page.error
        said = json.dumps({"explanation": f"NEWTEXT {key.split()[-1]}"}) if system == ex.WRITE else page.check(key)
        return AIMessage(said, response_metadata={"token_usage": {"cost": page.cost}})

    monkeypatch.setattr(ChatOpenAI, "invoke", invoke)
    return page


# --- which paragraphs, and what the page shows ---

def test_the_133_and_20_of_the_70_in_a_mixed_order(page):
    rows, asked = list(page.rows.values()), set(jf.places_of(jf.read_key()))
    order = lp.choose(rows)
    again = [r["key"] for r in order if not r["marked"]]
    assert len(order) == len({r["key"] for r in order}) == 153 and {r["key"] for r in rows if r["marked"]} < {r["key"] for r in order}
    assert len(again) == 20 and set(again) <= asked
    assert order == lp.choose(rows)
    assert 3 < sum(not r["marked"] for r in order[:76]) < 17  # the 20 are not all in one half


def test_the_page_shows_the_explanations_and_does_not_say_which_is_which(page):
    page.run(*RUN)
    html, key = page.html(), page.read(ec.LOCAL, "warn_me_3_key.json")["items"]
    data = data_of(html)
    assert page.code == 0 and len(data["items"]) == 153 and set(key) == {i["id"] for i in data["items"]}
    assert all(set(i) == {"id", "heading", "lead", "text", "explanation"} for i in data["items"])
    for item in data["items"]:
        name = key[item["id"]]["key"]
        words = "" if name == page.never else ("SAVEDTEXT " if name in page.sixty else "NEWTEXT ") + name.split()[-1]
        assert (item["explanation"], item["text"]) == (words, page.rows[name]["text"])
    assert data["question"] == "Would you want a warning about this before you accept?"
    assert [a["text"] for a in data["answers"]] == ["Warn me", "Normal", "I can't tell"]
    without_items = html.replace(re.search(r'id="data">(.*?)</script>', html, re.S)[1], "") + json.dumps({**data, "items": 0})
    for word in ("flagged", "concerning", "harm", "expert", "marked", "second time", "ltd", *NAMES):
        assert word not in without_items
    assert "AIREASON" not in html and "piece" not in json.dumps(data["items"]).replace("short pieces", "")
    assert "Show the original words" in html and not re.search(r"https?://|src=|@import|url\(|<link", html.replace("URL.createObjectURL(", ""))


def test_a_second_start_makes_the_same_page_without_a_call(page):
    page.run(*RUN)
    first = page.html()
    page.run(*RUN)
    assert page.code == 0 and not page.calls and page.html() == first


# --- the plan, the calls and the money ---

def test_the_plan_is_free_and_says_what_was_spent(page):
    out = page.run()
    missing = sum(r["key"] not in page.sixty for r in lp.choose(list(page.rows.values())))
    assert page.code == 0 and not page.calls and page.html() is None and page.read(ec.LOCAL, "label_page_1_answers.json") is None
    assert f"{missing} missing" in out and f"${missing * 0.01:.2f}, at $0.0100 each" in out
    assert "so far: $2.34. That is $1.90 in the reports, $0.44" in out  # not the older report


def test_the_calls_are_the_ones_of_the_app_and_only_for_what_is_missing(page):
    bad = [r["key"] for r in lp.choose(list(page.rows.values())) if r["key"] not in page.sixty][:2]
    page.check = lambda key: BAD if key in bad else GOOD
    out = page.run(*RUN)
    todo = {r["key"] for r in lp.choose(list(page.rows.values()))} - set(page.sixty)
    assert {k for *_, k in page.calls} == todo and len(page.calls) == 2 * len(todo) + 2 * 2
    assert {c[:2] for c in page.calls} == {(ex.WRITER, ex.WRITE), (ex.CHECKER, ex.CHECK)}
    report = page.read(ec.REPORTS, "label_page_1.json")
    assert set(report["only_the_original_words"]) == {page.never, *bad} and report["cost_usd"] == round(len(page.calls) * 0.002, 4)
    assert not re.search("NEWTEXT|SAVEDTEXT|PROBLEMTEXT|made-up rule", json.dumps(report) + out)
    assert f"${len(page.calls) * 0.002:.2f} here" in page.run()  # its own report is not counted a second time


def test_it_stops_before_the_limit_makes_no_page_with_gaps_and_goes_on(page):
    page.cost = 0.02  # less than any call reserves, as with real prices
    out = page.run("--run", "--most", "0.8")
    state = page.read(ec.LOCAL, "label_page_1_answers.json")
    done = len(state["judged"])
    assert page.code == 1 and "Not finished" in out and page.html() is None and page.read(ec.REPORTS, "label_page_1.json") is None
    assert 0.5 < state["spent_usd"] <= 0.8 and state["open_usd"] == 0 and 0 < done
    before = set(state["judged"])
    page.cost = 0.001
    page.run(*RUN)
    assert page.code == 0 and page.html() and not before & {k for *_, k in page.calls}


def test_failed_calls_stop_it_and_are_no_answer(page):
    page.error = RuntimeError("down")
    assert "calls failed" in page.run(*RUN) and page.code == 1 and page.html() is None
    assert page.read(ec.LOCAL, "label_page_1_answers.json")["judged"] == {}


@pytest.mark.parametrize("args", [("--run",), ("--run", "--most", "2.01"), ("--run", "--most", "0"), ("--run", "--most", "nan")])
def test_nothing_is_paid_without_a_limit_or_over_it(page, args):
    assert "--most" in page.run(*args) and page.code == 1 and not page.calls


def test_other_prompts_in_the_app_stop_it(page, monkeypatch):
    monkeypatch.setattr(ex, "WRITE", ex.WRITE + " ")
    assert "other prompts" in page.run(*RUN) and not page.calls


# --- the score ---

def test_the_rule_at_its_edges():
    assert sc.g3_wins((90, 50), (85, 55)) and sc.g3_wins((90, 50), (95, 60))
    assert not sc.g3_wins((90, 50), (Fraction(8499, 100), 55)) and not sc.g3_wins((90, 50), (85, Fraction(5499, 100)))


def test_the_two_numbers_and_i_cannot_tell():
    labels = {"a": "yes", "b": "yes", "c": "no", "d": "not sure", "e": "yes", "f": "no"}
    weight = {k: (Fraction(w), Fraction(1)) for k, w in dict(a=1, b=1, c=2, d=50, e=3, f=7).items()}
    # I want a, b and e: 5 in all, and a and e are flagged: 4. Of the flags a, c and e weigh 6, and d is left out
    assert sc.score({"a", "c", "d", "e"}, labels, weight) == (80, Fraction(200, 3))
    assert sc.score({"a", "c", "d", "e"}, labels, weight, 1) == (Fraction(200, 3), Fraction(200, 3))
    with pytest.raises(sc.Problem):
        sc.score({"d"}, labels, weight)


def test_what_one_answer_stands_for(page):
    practice, rows = pr.load(), list(page.rows.values())
    first = dict.fromkeys(jf.places_of(jf.read_key()), "no")
    weight = sc.weights(practice, rows, first)
    for r in rows:
        if r["marked"]:
            assert weight[r["key"]] == (1, 1)
        else:
            assert (r["key"] in weight) == (r["key"] in first)
    others = {k: w for k, w in weight.items() if not page.rows[k]["marked"]}
    assert {w for w, _ in others.values()} == {Fraction(60, 50), Fraction(73, 20)} and sum(w for w, _ in others.values()) == 133
    # one document gets as many paragraphs again that nobody rated
    name = NAMES[0]
    count = sum(not r["marked"] for r in rows if r["document"] == name)
    practice[0]["paragraphs"] += [{"id": f"new {n}"} for n in range(count)]
    again = sc.weights(practice, rows, first)
    assert all(again[k] == (w, whole * (2 if page.rows[k]["document"] == name else 1)) for k, (w, whole) in others.items())


@pytest.fixture
def scored(page, monkeypatch, tmp_path, capsys):
    """scored.run() scores. On the first page I want 7 of the 50 flags and no other, and then 2 of the 7 change to normal.
    On the new page I want everything."""
    page.run(*RUN)
    old_key = jf.read_key()
    wanted = list(dict.fromkeys(i["key"] for i in old_key.values() if i["flagged"]))[:7]
    old = {c: ("yes" if i["key"] in wanted else "no", "ZEBRANOTE") for c, i in old_key.items()}
    monkeypatch.setattr(sc.gm.sl, "MY_ANSWERS", sc.gm.sl.Path(save(tmp_path / "mine.csv", old)))
    monkeypatch.setattr(sc.gm.three, "CHANGED", {jf.PAGE: [jf.places_of(old_key)[k][0] for k in wanted[:2]]})

    class Scored:
        key = page.read(ec.LOCAL, "warn_me_3_key.json")["items"]
        g3 = {k for k, r in page.rows.items() if r["marked"]} | set(wanted[2:])
        old_wanted = wanted[2:]

        def run(self):
            rated = {name: {"rows": {}} for name in NAMES}
            for k in page.rows:
                name, i = k.split(" ", 1)
                rated[name]["rows"][i] = ["concerning" if k in self.g3 else "neutral", None, "AIREASON"]
            ec.ft.write(ec.LOCAL / "guide_in_main_1_answers.json", {"fingerprint": "abc", "rated": {pr.MODEL: rated}})
            ec.ft.write(ec.REPORTS / "guide_in_main_1.json", {"fingerprint": "abc"})
            self.code = sc.main([save(tmp_path / "warn_me_answers_3_Zelda.csv", self.said, page=lp.PAGE)])
            return capsys.readouterr().out

    scored = Scored()
    scored.said = {c: ("yes", "ZEBRANOTE") for c in scored.key}
    return scored


def test_a_whole_run_by_hand(scored, page):
    calls = len(page.calls)
    out = scored.run()
    r = page.read(ec.REPORTS, "score_labels_1.json")
    # I want 133 marked ones and 5 flags that stand for 6. g2 has 121 of the 133 and 60 other flags
    g2, g3 = r["results"]["g2"], r["results"]["g3"]
    assert (g2["caught_percent"], g2["wanted_percent"]) == (round(100 * 127 / 139, 1), round(100 * 127 / 181, 1))
    assert (g3["caught_percent"], g3["wanted_percent"]) == (100, 100) and r["winner"] == "g3"
    assert g2["whole_documents_only_to_learn"] == [g2["caught_percent"], g2["wanted_percent"]]  # here every paragraph was rated
    assert g2["marked"]["flagged"] == {"yes": 121, "no": 0, "not sure": 0} and g2["others"]["flagged"] == {"yes": 5, "no": 45, "not sure": 0}
    again = [i["key"] for i in scored.key.values() if not i["marked"]]
    same = sum(k in scored.old_wanted for k in again)  # everything is a yes on the new page
    assert r["same_answer_again"] == {"same": same, "of": 20, "changed": {"no, then yes": 20 - same}}
    assert "THE WINNER: g3. It is not published" in out and scored.code == 0 and len(page.calls) == calls
    assert not re.search("ZEBRANOTE|AIREASON|Zelda|made-up rule", json.dumps(r) + out)


def test_the_second_answers_only_show_if_i_answer_the_same(scored, page):
    scored.run()
    first = page.read(ec.REPORTS, "score_labels_1.json")
    scored.said |= {c: ("no", "") for c, i in scored.key.items() if not i["marked"]}
    scored.run()
    second = page.read(ec.REPORTS, "score_labels_1.json")
    assert first["results"] == second["results"] and first["same_answer_again"] != second["same_answer_again"]


def test_g2_stays_when_g3_misses_more_than_5_points(scored, page):
    flagged = [k for k in scored.g3 if page.rows[k]["marked"] and page.rows[k]["label"] == "concerning"]
    scored.g3 = set(flagged[:113]) | set(scored.old_wanted)  # 119 of 139, and g2 has 127: 5.8 points
    assert "THE WINNER: g2" in scored.run()
    scored.g3 |= set(flagged[113:115])  # 121 of 139: 4.3 points
    assert "THE WINNER: g3" in scored.run()


def test_i_cannot_tell_is_left_out_and_counted(scored, page):
    some = [c for c, i in scored.key.items() if page.rows[i["key"]]["marked"] and page.rows[i["key"]]["label"] == "concerning"][:21]
    scored.said |= {c: ("not sure", "") for c in some}
    assert "I can't tell, left out: 21 marked and 0 others" in scored.run()
    g2 = page.read(ec.REPORTS, "score_labels_1.json")["results"]["g2"]
    assert (g2["caught_percent"], g2["wanted_percent"]) == (round(100 * 106 / 118, 1), round(100 * 106 / 160, 1))


def test_an_unfinished_file_and_other_answers_of_g3_are_refused(scored, page):
    whole = scored.said
    scored.said = dict(list(whole.items())[:-1])
    assert "152 of 153" in scored.run() and scored.code == 1
    scored.said = whole
    page.rows["Uno piece 99"] = page.rows["Uno piece 1"]
    assert "do not fit" in scored.run() and scored.code == 1
    assert page.read(ec.REPORTS, "score_labels_1.json") is None
