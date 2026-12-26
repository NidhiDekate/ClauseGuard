# The page on which people say which warnings they want, and what is counted from it.
#
# The paragraphs and the answers here are made up. The page itself was clicked through in a
# browser. Here is what it holds and what it must not hold.
# Run: python -m pytest tests/test_judge_flags.py

import csv
import json
import re
from collections import Counter

import pytest

from test_practice_results import NAMES, local, pr  # noqa: F401  also sets the paths

import judge_flags as jf  # noqa: E402

jp, ec = jf.jp, jf.ec


@pytest.fixture
def page(local, monkeypatch, tmp_path):  # noqa: F811
    monkeypatch.setattr(jp, "FOLDER", tmp_path / "page")
    return jf.make().read_text(encoding="utf-8")


def data_of(page):
    return json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>', page, re.S)[1])


def save(path, answers, page=jf.PAGE, delimiter=",", bom=True):
    with open(path, "w", encoding="utf-8-sig" if bom else "utf-8", newline="") as f:
        rows = csv.writer(f, delimiter=delimiter, quoting=csv.QUOTE_ALL)
        rows.writerow(jp.COLUMNS)
        rows.writerows([page, code, answer, note] for code, (answer, note) in answers.items())
    return str(path)


# --- the 80 paragraphs ---

def test_which_paragraphs_are_on_the_page(local):  # noqa: F811
    order = jf.choose(pr.rated_rows())
    times = Counter(r["key"] for r in order)
    once = {r["key"]: r for r in order}.values()
    assert len(order) == 80 and len(once) == 70 and sorted(times.values())[-10:] == [2] * 10
    assert Counter(r["label"] == "concerning" for r in once) == {True: 50, False: 20}
    assert not any(r["marked"] for r in order)
    assert {r["document"] for r in order} == set(NAMES)
    assert order == jf.choose(pr.rated_rows())
    for key in (k for k, n in times.items() if n == 2):
        first, second = (i for i, r in enumerate(order) if r["key"] == key)
        assert second - first >= jf.APART


def test_the_page_says_nothing_about_the_ai_or_about_the_second_time(page):
    data = data_of(page)
    assert len(data["items"]) == len({i["id"] for i in data["items"]}) == 80
    assert all(set(i) == {"id", "heading", "lead", "text"} for i in data["items"])
    assert all(re.fullmatch(r"[a-z][a-z2-9]{4}", i["id"]) for i in data["items"])
    without_text = page.replace(re.search(r'id="data">(.*?)</script>', page, re.S)[1], "") + json.dumps(
        {k: v for k, v in data.items() if k != "items"})
    for word in ("AIREASON", "flagged", "concerning", "harm", "gemini", "twice", "second time", "marked", *NAMES):
        assert word not in without_text
    assert "AIREASON" not in page and not any(f"{name} piece" in page for name in NAMES)


def test_the_page_needs_no_internet(page):
    assert not re.search(r"https?://|src=|@import|url\(|<link", page.replace("URL.createObjectURL(", ""))


def test_a_text_can_not_end_the_script_it_is_in(tmp_path):
    text = "</script><script>alert(1)</script> \u2028 <!--"
    jp.make_page(tmp_path / "x.html", {"title": "A <b> title", "items": [{"text": text}]})
    page = (tmp_path / "x.html").read_text(encoding="utf-8")
    assert "alert(1)</script>" not in page and "<title>A &lt;b&gt; title</title>" in page
    assert data_of(page)["items"][0]["text"] == text


def test_the_words_that_were_asked_for(page):
    data = data_of(page)
    assert "Think of yourself, not of the law. There are no right or wrong answers. You can stop and go on later." in data["intro"][1]
    assert data["question"] == "You are about to accept this. Do you want a warning about this paragraph?"
    assert [a["text"] for a in data["answers"]] == ["Yes, warn me", "No, this is normal", "Not sure"]
    assert data["file"] == "warn_me_answers"


@pytest.mark.parametrize("text, heading, shown", [
    ("4.1 You pay.", "Payment", "Payment"), ("4. Payment\nYou pay.", "Payment", ""), ("PAYMENT\nYou pay.", "Payment", ""),
    ("Chapter\n\n4.2 Payment. You pay.", "Payment", ""), ("You pay for Payment.", "Payment", "Payment"), ("You pay.", "", "")])
def test_a_heading_is_not_shown_twice(text, heading, shown):
    assert jp.heading_to_show(text, heading) == shown


def test_the_list_of_ids_stays_with_the_documents(page, local):  # noqa: F811
    assert jf.key_path().parent == local
    assert set(jf.read_key()) == {i["id"] for i in data_of(page)["items"]}


# --- the answers ---

def answer_all(key, say):
    return {code: (say(item), "") for code, item in key.items()}


def test_what_is_counted_for_one_person(page, local, tmp_path, capsys):  # noqa: F811
    key = jf.read_key()
    answers = answer_all(key, lambda item: {"right": "yes", "open_cost": "not sure"}.get(item["harm"], "no"))
    # one paragraph that came twice gets another answer the second time
    first, second = next(c for c in jf.places_of(key).values() if len(c) == 2)
    answers[second] = ("no" if answers[first][0] == "yes" else "yes", 'a "note", with\nmarks')
    assert jf.main([save(tmp_path / "warn_me_answers_Zelda.csv", answers)]) == 0
    r = json.loads((ec.REPORTS / jf.REPORT).read_text(encoding="utf-8"))["people"]["person 1"]
    items = {i["key"]: i for i in key.values()}.values()
    harms = Counter(i["harm"] for i in items if i["flagged"])
    assert r["answered"] == 80
    assert r["same_answer_twice"]["all"] == {"same": 9, "of": 10}
    assert r["flagged"]["all"] == {"want": harms["right"], "do_not_want": 50 - harms["right"] - harms["open_cost"],
                                   "not_sure": harms["open_cost"]}
    assert r["flagged"]["by_harm"]["right"] == {"want": harms["right"], "do_not_want": 0, "not_sure": 0}
    assert r["not_flagged"] == {"want": 0, "do_not_want": 20, "not_sure": 0}
    assert "Zelda" in capsys.readouterr().out  # on the screen, so that you know who is who


def test_the_report_has_no_names_no_notes_and_no_text(page, local, tmp_path):  # noqa: F811
    key = jf.read_key()
    files = [save(tmp_path / f"warn_me_answers_{name}.csv", {c: ("yes", "ZEBRANOTE") for c in key}) for name in ("Zelda", "Yann")]
    assert jf.main(files) == 0
    report = (ec.REPORTS / jf.REPORT).read_text(encoding="utf-8")
    assert not re.search("Zelda|Yann|ZEBRANOTE|made-up|AIREASON", report)
    assert '"person 2"' in report


def test_three_people_together(page, local):  # noqa: F811
    key = jf.read_key()
    names = list(jf.places_of(key))
    people = [answer_all(key, lambda item: "yes") for _ in range(3)]
    for person, name, said in ((1, names[0], "no"), (2, names[1], "not sure"), (2, names[2], "no")):
        for code in jf.places_of(key)[name]:
            people[person][code] = (said, "")
    del people[0][jf.places_of(key)[names[3]][0]]  # one that was not answered counts for nobody
    r = jf.together(key, people)
    assert r["everybody"]["all"] == {"agree": 66, "differ": 2, "not_sure": 1, "of": 69}
    assert set(r["differ_ids"]) == {names[0], names[2]} and r["not_sure_ids"] == [names[1]]
    assert r["pairs"]["person 1 and person 2"] == {"agree": 68, "differ": 1, "not_sure": 0, "of": 69}
    assert r["pairs"]["person 2 and person 3"]["differ"] == 2


def test_a_file_from_a_spreadsheet_and_a_file_that_is_not_finished(page, local, tmp_path):  # noqa: F811
    key = jf.read_key()
    some = {c: ("yes", "") for c in list(key)[:7]} | {list(key)[8]: ("", "only a note")}
    path = save(tmp_path / "a.csv", some, delimiter=";", bom=False)
    assert len(jp.read_answers(path, jf.PAGE, key, ("yes", "no", "not sure"))) == 7
    assert jf.one_person(key, jp.read_answers(path, jf.PAGE, key, ("yes", "no", "not sure")))["answered"] == 7


@pytest.mark.parametrize("change, words", [
    (lambda a: a | {"zzzzz": ("yes", "")}, "another page"), (lambda a: {c: ("maybe", "") for c in a}, "does not exist"),
    (lambda a: {}, "empty")])
def test_a_wrong_file_is_refused(page, local, tmp_path, capsys, change, words):  # noqa: F811
    path = save(tmp_path / "a.csv", change({c: ("yes", "") for c in jf.read_key()}))
    assert jf.main([path]) == 1
    assert words in capsys.readouterr().out
    assert not (ec.REPORTS / jf.REPORT).exists()


def test_without_a_file_it_says_what_to_do(local, capsys):  # noqa: F811
    assert jf.main([]) == 1
    assert "--page" in capsys.readouterr().out
