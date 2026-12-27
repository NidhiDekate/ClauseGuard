# The ToS;DR check: what is left out, how the majority is taken, the rule, and that a broken
# download stops it. All texts are made up, and nothing is downloaded.
# Run: python -m pytest tests/test_tosdr_check.py

import hashlib
import json
from types import SimpleNamespace

import pytest
import requests

from test_practice_results import made_up, pr  # also sets the paths

import tosdr_check as tc  # noqa: E402

ec, sl, two = tc.ec, tc.sl, tc.two
FIELDS = ["case_id", "case_title", "topic_title", "sentence"]
CASES = [{"id": n, "classification": c} for n, c in enumerate(["bad", "blocker", "good", "neutral", None], 1)]


def row(sentence, case=1, title="Some case", topic="Governance"):
    return dict(zip(FIELDS, (str(case), title, topic, sentence)))


def whys(rows, mine=()):
    return [r["why"] for r in tc.sort_out(rows, CASES, mine)]


def test_bad_and_blocker_mean_warn_good_and_neutral_mean_normal():
    out = tc.sort_out([row(f"sentence number{n}", n) for n in (1, 2, 3, 4)], CASES, [])
    assert [r["means"] for r in out] == ["warn", "warn", "normal", "normal"] and not any(r["why"] for r in out)


def test_a_sentence_without_a_badge_is_left_out():
    assert whys([row("one text", 5), row("another text", 99)]) == ["no badge"] * 2


@pytest.mark.parametrize("title, topic, why", [
    ("Some case", "Trackers", "privacy only"),
    ("Your personal data may be sold as part of a bankruptcy", "Business Transfers", "privacy only"),
    ("You authorise the service to charge a credit card", "Payments", None),
    ("The court is in a jurisdiction that is friendlier to user privacy protection", "Jurisdiction and governing laws", None),
    ("The service updates the database", "Governance", None)])
def test_what_is_about_privacy_only(title, topic, why):
    assert whys([row("some words here", title=title, topic=topic)]) == [why]


def test_a_copy_is_found_although_tosdr_took_the_common_words_out():
    mine = ["9. Ending\nWe reserve the right to suspend or terminate your access to the Services at any time, without any prior notice to you."]
    copy, other = "reserve right suspend terminate access Services time, prior notice", "refund purchase possible fourteen days after payment received"
    assert whys([row(copy), row(other)], mine) == ["copy of my paragraphs", None]


def test_the_same_sentence_counts_once_for_each_meaning():
    assert whys([row("Pay the fee now", 1), row("pay fee", 2), row("Pay fee", 3)]) == [None, "the same sentence again", None]


def test_the_majority_of_the_five_nearest():
    def sentences(warn):
        texts = [f"arbitration waiver class action word{n}" for n in range(5)] + [f"refund money purchase item{n}" for n in range(9)]
        return [{"plain": t, "means": "warn" if n < warn or n > 4 else "normal"} for n, t in enumerate(texts)]
    answers = [{"key": "A", "answer": "warn", "text": "You accept the ARBITRATION, and a waiver of a class action."}]
    for warn, says in ((2, "normal"), (3, "warn")):
        [found] = tc.compare(answers, sentences(warn))
        assert (found["warn"], found["says"]) == (warn, says)
        assert all("arbitration" in s["plain"] for s in found["near"])


@pytest.fixture
def web(monkeypatch, tmp_path):
    """A made-up Zenodo and ToS;DR. web.pages can be broken by a test."""
    monkeypatch.setattr(tc, "FOLDER", tmp_path / "tosdr")
    monkeypatch.setattr(tc.time, "sleep", lambda s: web.waits.append(s))

    web = SimpleNamespace(
        asked=[], waits=[], content=(",".join(FIELDS) + "\n1,Title,Governance,\"a sentence, with a comma\"\n").encode(),
        pages={n: {"parameters": {"cases": CASES[a:b], "_page": {"end": 2, "total": 5}}} for n, a, b in (("1", 0, 3), ("2", 3, 5))})

    def get(url, timeout):
        web.asked.append(url)
        page = web.pages.get(url.rsplit("=", 1)[-1], {"error_msg": "404 Route Not Found"})
        return SimpleNamespace(content=web.content, json=lambda: page)
    monkeypatch.setattr(tc, "MD5", hashlib.md5(web.content).hexdigest())
    monkeypatch.setattr(requests, "get", get)
    return web


def test_the_download_goes_page_by_page_and_only_once(web):
    rows, cases = tc.download()
    assert rows[0]["sentence"] == "a sentence, with a comma" and cases == CASES
    assert web.asked == [tc.SENTENCES, tc.CASES.format(1), tc.CASES.format(2)] and web.waits == [3, 3]
    assert tc.download() == (rows, cases) and len(web.asked) == 3


@pytest.mark.parametrize("breaks", [
    lambda w: w.pages.pop("2"),
    lambda w: w.pages["1"].pop("parameters"),
    lambda w: w.pages["2"]["parameters"]["cases"].pop(),
    lambda w: setattr(w, "content", b"another file")])
def test_a_broken_download_stops_it(web, breaks, capsys):
    breaks(web)
    assert tc.main() == 1
    assert "download" in capsys.readouterr().out
    assert not (tc.FOLDER / "cases.json").exists() and b"another" not in b"".join(p.read_bytes() for p in tc.FOLDER.iterdir())


@pytest.fixture
def check(monkeypatch, tmp_path):
    """check(warn, normal) runs it when ToS;DR agrees with this many of my 49 and of my 80 answers."""
    monkeypatch.setattr(ec, "LOCAL", tmp_path)
    monkeypatch.setattr(ec, "REPORTS", tmp_path)
    ec.ft.write(tmp_path / pr.FILE, {"documents": made_up()})
    answers = [{"key": f"Doc piece {n}", "document": "Doc", "text": f"MYTEXT {n}\x1b[2J", "answer": "warn" if n < 49 else "normal"} for n in range(129)]
    monkeypatch.setattr(sl, "my_answers", dict)
    monkeypatch.setattr(two, "new_answers", lambda: answers)
    monkeypatch.setattr(tc, "download", lambda: ([row("THEIRTEXT one", 1), row("THEIRTEXT two", 3)], CASES))

    def run(warn, normal):
        def compare(some, sentences):
            right = [n < warn if n < 49 else n - 49 < normal for n in range(129)]
            other = {"warn": "normal", "normal": "warn"}
            return [a | {"near": sentences[:1], "warn": 3, "says": a["answer"] if ok else other[a["answer"]]} for a, ok in zip(some, right, strict=True)]
        monkeypatch.setattr(tc, "compare", compare)
        assert tc.main() == 0
        return json.loads((tmp_path / "tosdr_check.json").read_text(encoding="utf-8"))
    run.answers = answers
    return run


@pytest.mark.parametrize("warn, normal, use", [(35, 56, True), (34, 80, False), (49, 55, False)])
def test_the_rule_needs_both_numbers(check, warn, normal, use):
    report = check(warn, normal)
    assert report["use_tosdr"] is use and len(report["differ_ids"]) == 129 - warn - normal
    assert [r["agrees"] for r in report["agrees"].values()] == [warn, normal]


def test_the_examples_are_only_on_the_screen(check, capsys):
    report, screen = json.dumps(check(35, 56)), capsys.readouterr().out
    assert screen.count("I say") == 10 and "MYTEXT" in screen and "THEIRTEXT" in screen and "\x1b" not in screen
    assert "TEXT" not in report and "Some case" not in report


def test_it_stops_when_the_answers_are_not_the_129(check, capsys):
    check.answers.pop()
    assert tc.main() == 1 and "49 warn and 80 normal" in capsys.readouterr().out


def test_it_stops_when_a_field_is_missing(check, monkeypatch, capsys):
    monkeypatch.setattr(tc, "download", lambda: ([{"case_id": "1"}], CASES))
    assert tc.main() == 1 and "KeyError" in capsys.readouterr().out
