# Idea C, the small trained model: which paragraphs it may learn from, how the cutoffs are
# chosen, and that a start that stopped goes on.
#
# The documents are made up, and Legal-BERT is faked. Run: python -m pytest tests/test_legal_bert.py

import json
from types import SimpleNamespace

import pytest

from test_practice_results import ec, made_up, pr  # also sets the paths

import exam_lock
import legal_bert as lb  # noqa: E402

LISTS = json.loads(exam_lock.PATH.read_text(encoding="utf-8"))
COPY = "Rule 7. You accept the made-up rule number 7 <b>here</b> & now."


@pytest.fixture
def corpus(monkeypatch, tmp_path):
    """Training documents with 6 paragraphs each: 2 are unfair, and Google has a copy."""
    read = []

    def read_document(name):
        read.append(name)
        texts = [f"In {name} part {n} we may {'end' if n < 2 else 'help'} your account on day {n} of {name}." for n in range(6)]
        if name == "Google":
            texts[5] = f"As we said before. {COPY}"
        pieces = [SimpleNamespace(id=f"piece {n + 1}", text=text) for n, text in enumerate(texts)]
        return SimpleNamespace(pieces=pieces, unfair={"piece 1": {"ter": 2}, "piece 2": {"ter": 3}})

    monkeypatch.setattr(ec, "read_document", read_document)
    monkeypatch.setattr(ec, "LOCAL", tmp_path)
    monkeypatch.setattr(ec, "REPORTS", tmp_path)
    ec.ft.write(tmp_path / pr.FILE, {"documents": made_up()})
    return read


def test_it_learns_only_from_the_26_documents(corpus):
    train, aside, copies = lb.read_training(made_up())
    assert corpus == LISTS["examples_and_training"] and len(corpus) == 26
    assert not set(corpus) & {*LISTS["final_exam"], "Uber", "Dropbox", "Duolingo", "eBay", "WhatsApp", "Yahoo", "Microsoft"}
    a, t = {r["document"] for r in aside}, {r["document"] for r in train}
    assert len(a) == 5 and len(t) == 21 and not a & t
    assert (train, aside, copies) == lb.read_training(made_up())  # always the same 5
    assert [r["key"] for r in copies] == ["Google piece 6"] and len(train + aside) == 26 * 6 - 1


def test_a_copy_is_found_in_both_directions():
    long, short = lb.word_groups(f"{COPY} And there is much more that only this one says, for every user."), lb.word_groups(COPY)
    assert lb.is_copy(long, [short]) and lb.is_copy(short, [long])
    assert not lb.is_copy(lb.word_groups("You pay each month with the card that you gave us."), [short])


def test_the_cutoff_keeps_as_many_as_asked_and_not_more():
    scores, marked = [0.9, 0.8, 0.6, 0.5, 0.2, 0.1], [True, False, True, False, True, False]
    assert lb.cutoff_for(scores, marked, 2) == pytest.approx(0.55)
    assert lb.cutoff_for(scores, marked, 3) == pytest.approx(0.15)
    assert lb.cutoff_for([0.4], [True], 1) == pytest.approx(0.2)


def row(document, n, marked, flagged, harm="right"):
    return {"key": f"{document} piece {n}", "document": document, "marked": marked,
            "label": "concerning" if flagged else "neutral", "harm": harm if flagged else None}


def test_the_results_are_counted_right_and_no_document_chooses_its_own_cutoff():
    test = [row("A", 1, True, True), row("A", 2, False, True, "fixed_cost"), row("B", 1, True, True), row("B", 2, False, True),
            row("B", 3, True, False), row("B", 4, False, False)] + [row("C", n, True, True) for n in range(121)]
    #         A: its unfair one is the lowest of all, so only the other documents would take it away
    scores = [0.3, 0.2, 0.6, 0.4, 0.7, 0.8] + [0.9] * 121
    aside = [{"marked": True}, {"marked": False}]
    r = lb.results(aside, [0.7, 0.4], test, scores)
    assert r["alone"]["cutoff"] == pytest.approx(0.55)
    assert (r["alone"]["caught"], r["alone"]["extra"]) == (123, 1)
    second = r["second_opinion"]
    assert second["cutoffs"]["A"] == pytest.approx(0.5) and second["cutoffs"]["B"] == pytest.approx(0.25)
    assert second["taken_away_unfair"] == ["A piece 1"] and second["taken_away_extra"] == ["A piece 2"]
    assert (second["caught"], second["extra"], second["goals_reached"]) == (122, 1, True)
    assert second["by_harm"]["fixed_cost"] == {"flags": 1, "taken_away_extra": 1, "taken_away_unfair": 0}
    missed = r["missed_by_gemini"]
    assert (missed["missed"], missed["found"], missed["extra_flags_added"]) == (1, ["B piece 3"], 1)
    assert (missed["together"]["caught"], missed["together"]["extra"]) == (124, 3)


def test_the_goals_are_the_ones_of_the_rules():
    rows = [{"marked": True}] * 121 + [{"marked": False}] * 40
    assert lb.two(rows)["goals_reached"]
    assert not lb.two(rows[1:])["goals_reached"] and not lb.two([*rows, {"marked": False}])["goals_reached"]


def test_a_start_that_stopped_goes_on_and_the_report_has_no_text(corpus, monkeypatch, tmp_path, capsys):
    trained = []

    def fake(train, aside, test, seed):
        if seed == 3 and trained.count(3) == 0:
            trained.append(seed)
            raise KeyboardInterrupt
        trained.append(seed)
        return ([0.9 if r["marked"] else 0.1 for r in aside], [0.8 if r["marked"] else 0.2 for r in test], {"seed": seed})

    monkeypatch.setattr(lb, "train_bert", fake)
    with pytest.raises(KeyboardInterrupt):
        lb.main()
    assert not (tmp_path / "legal_bert_1.json").exists()
    assert lb.main() == 0 and trained == [1, 2, 3, 3]
    content = (tmp_path / "legal_bert_1.json").read_text()
    report = json.loads(content)
    assert report["results"]["Legal-BERT"]["second_opinion"]["extra"] == 0
    assert report["data"]["copies_taken_out"] == ["Google piece 6"]
    assert "account" not in content and "made-up rule" not in content and "AIREASON" not in content
    assert "yes" in capsys.readouterr().out
    monkeypatch.setattr(lb, "RATE", 1e-5)  # another setting is another training
    assert lb.main() == 0 and trained == [1, 2, 3, 3, 1, 2, 3]
