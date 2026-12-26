# The saved practice results: the text belongs to the answers, the counts are checked, and
# nothing is made with another splitter than the one of the two rounds.
#
# The documents here are made up. The real file and the real corpus are never opened.
# Run: python -m pytest tests/test_practice_results.py

import json
import random
import sys

import pytest

from test_failures import ROOT  # also sets fake keys

sys.path.append(str(ROOT / "evaluation"))
import practice_results as pr  # noqa: E402
from agreement_splitter import Piece  # noqa: E402

ec = pr.ec
NAMES = ["Uno", "Due", "Tre", "Quattro", "Cinque", "Sei", "Sette", "Otto", "Nove"]
HARMS = ["right", "open_cost", "they_decide", "fixed_cost", "essential"]


def made_up():
    """9 documents with the same counts as the real ones: 133 marked with 121 flagged, and
    133 others with 60 flagged."""
    documents = [{"name": name, "round": "practice", "paragraphs": []} for name in NAMES]
    kinds = [(True, "concerning")] * 121 + [(True, "neutral")] * 12 + [(False, "concerning")] * 60 + [(False, "neutral")] * 73
    for n, (marked, label) in enumerate(kinds):
        paragraphs = documents[n % 9]["paragraphs"]
        i = len(paragraphs) + 1
        flagged = label == "concerning"
        paragraphs.append({
            "id": f"piece {i}", "text": f"{i}. Rule {n}\nYou accept the made-up rule number {n} <b>here</b> & now.",
            "number": str(i), "heading": "Our Rules" if n % 3 else f"Rule {n}", "lead_in": "You agree that:" if n % 5 == 0 else "",
            "context": "Our Rules", "rated": {
                "marked": marked, "types": {"ltd": 2} if marked else {}, "label": label, "harm": HARMS[n % 5] if flagged else None,
                "reason": f"AIREASON {n}" if flagged else None, "first": None, "context_then": "Our Rules"}})
    return documents


@pytest.fixture
def local(monkeypatch, tmp_path):
    """The folders of the scripts, with the made-up practice file in it."""
    folders = tmp_path / "local", tmp_path / "reports"
    for folder in folders:
        folder.mkdir()
    monkeypatch.setattr(ec, "LOCAL", folders[0])
    monkeypatch.setattr(ec, "REPORTS", folders[1])
    pr.path().write_text(json.dumps({"documents": made_up()}), encoding="utf-8")
    return folders[0]


def test_the_counts_of_the_file_are_checked_every_time(local):
    assert pr.count(pr.load()) == pr.COUNTS
    documents = made_up()
    documents[0]["paragraphs"][0]["rated"]["label"] = "neutral"
    pr.path().write_text(json.dumps({"documents": documents}), encoding="utf-8")
    with pytest.raises(pr.Problem, match="counts"):
        pr.load()


def test_without_the_file_it_says_how_to_make_it(local):
    pr.path().unlink()
    with pytest.raises(pr.Problem, match="practice_results.py"):
        pr.load()


def test_another_fingerprint_stops_it_and_the_splitter_is_put_back(local, monkeypatch):
    before = ec.read_agreement
    seen = []
    monkeypatch.setattr(pr, "old_splitter", lambda: "the old one")
    monkeypatch.setattr(ec, "documents_for", lambda kind: seen.append(ec.read_agreement) or [])
    monkeypatch.setattr(ec, "fingerprint", lambda documents: "aaaaaaaaaaaa")
    with pytest.raises(pr.Problem, match="aaaaaaaaaaaa"):
        pr.read_rounds()
    assert seen == ["the old one"]
    assert ec.read_agreement is before


def test_a_document_keeps_text_answer_and_both_contexts():
    pieces = [Piece("piece 1", "1. Rules\nYou agree that:", "1", "Rules"),
              Piece("piece 2", "(a) we may close it.", "1(a)", "Rules", "piece 1"),
              Piece("piece 3", "2. Law\nThe law of Utopia.", "2", "Law")]
    document = ec.Document("Uno", pieces, {"piece 2": {"ter": 3}}, ["piece 3"], [])
    one, two, three = pr.one_document(document, {"piece 2": ["concerning", "right", "They may close it."],
                                                 "piece 3": ["neutral", None, None]})
    assert [p["text"] for p in (one, two, three)] == [p.text for p in pieces]
    assert "rated" not in one
    # in the app all three are in one call, so the lead-in is there already. in the round it was not
    assert (two["context"], two["rated"]["context_then"]) == ("Rules", "1. Rules\nYou agree that:")
    assert two["lead_in"] == "1. Rules\nYou agree that:"
    assert two["rated"] | {"context_then": ""} == {
        "marked": True, "types": {"ter": 3}, "label": "concerning", "harm": "right", "reason": "They may close it.",
        "first": None, "context_then": ""}
    assert not three["rated"]["marked"]


def test_answers_that_do_not_fit_the_paragraphs_are_refused():
    document = ec.Document("Uno", [Piece("piece 1", "One.")], {"piece 1": {"a": 2}}, [], [])
    with pytest.raises(pr.Problem, match="do not fit"):
        pr.one_document(document, {"piece 2": ["neutral", None, None]})


def test_a_draw_has_every_document_and_is_always_the_same(local):
    rows = pr.rated_rows()
    one, two = (pr.draw(rows, 20, random.Random(1)) for _ in range(2))
    assert one == two and len({r["key"] for r in one}) == 20
    assert {r["document"] for r in one} == set(NAMES)
    with pytest.raises(pr.Problem):
        pr.draw(rows, 8, random.Random(1))  # fewer than there are documents


def test_the_file_is_not_for_git():
    assert "data/processed/" in (ROOT / ".gitignore").read_text(encoding="utf-8").split()
    assert ec.LOCAL == ROOT / "data" / "processed" / "claudette"
