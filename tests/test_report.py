# The words of the report: titles, headline, and which topics it says were not found.
#
# No models, no network. Run: python -m pytest tests/test_report.py

import json

import pytest

from test_failures import ROOT  # also sets the paths
from test_splitter import BOSTON, FTC, PA

from lease_topics import TOPICS, is_mentioned
from raters import HARMS, Rating
from report_words import HARM_HEADINGS, build_report, title_of
from splitter import split_lease

SAVED = json.loads((ROOT / "evaluation/reports/compare_raters_ftc_2.json").read_text(encoding="utf-8"))
ENTRY, GUESTS = "landlord right of entry and notice period", "guest and occupancy restrictions"


def rated(text, label="neutral", topics=("other",), harm=None):
    return [Rating(p.id, p.text, label, harm, topics, "A reason.") for p in split_lease(text)]


def saved_ratings(run):
    """A real saved run. It holds no lease text, so that comes from the lease again."""
    paragraphs = split_lease(FTC)
    assert [p.id for p in paragraphs] == [r["id"] for r in run["ratings"]]
    return [Rating(p.id, p.text, r["label"], r["harm"], tuple(r["topics"]), r["reason"])
            for p, r in zip(paragraphs, run["ratings"])]


def notice(report, start):
    return next((n.body for n in report.notices if n.head.startswith(start)), None)


# --- topics that were not found ---

@pytest.mark.parametrize("run", SAVED["runs"], ids=lambda r: f"{r['way']}{r['run']}")
def test_not_found_on_15_real_runs(run):
    """The FTC lease has 9 REMOVAL (termination) and 12 (financially responsible), so
    those topics may never be listed. It says nothing about the landlord coming in."""
    ratings = saved_ratings(run)
    listed = build_report(ratings, FTC).not_found
    assert listed[0] == ENTRY
    given = any(GUESTS in r.topics for r in ratings)
    assert listed[1:] == ([] if given else [GUESTS])


@pytest.mark.parametrize("text, listed", [(PA, []), (BOSTON, [TOPICS[2]])], ids=["PA", "Boston"])
def test_only_what_is_really_not_in_the_lease_is_listed(text, listed):
    """No paragraph was given any topic, so only the word search speaks. The Boston
    lease is public housing, and the word deposit is nowhere in it."""
    assert build_report(rated(text), text).not_found == listed


@pytest.mark.parametrize("topic, sentence", [
    (TOPICS[0], "A late\ncharge applies."), (TOPICS[0], "RENT is due."),
    (TOPICS[1], "Tenant may cancel."), (TOPICS[1], "If you move out early you pay."),
    (TOPICS[2], "Deposits are held."), (TOPICS[3], "Owner may enter at any time."),
    (TOPICS[3], "Owner may inspect the unit."), (TOPICS[3], "Tenant gives access to the unit."),
    (TOPICS[4], "No visitors."), (TOPICS[4], "Only the named occupants."), (TOPICS[5], "Tenant repairs it."),
    (TOPICS[5], "Tenant must maintain it."), (TOPICS[6], "Tenant will hold harmless."), (TOPICS[6], "Liable for all."),
    (TOPICS[7], "It is month\u2011to\u2011month."), (TOPICS[7], "It renews."), (TOPICS[7], "Rent may increase.")])
def test_words_that_mention_a_topic(topic, sentence):
    assert is_mentioned(topic, sentence)


@pytest.mark.parametrize("topic, sentence", [
    (TOPICS[3], "This lease is entered into on May 1 at the city center."),
    (TOPICS[0], "The current parents."), (TOPICS[2], "Nothing here.")])
def test_words_that_do_not(topic, sentence):
    assert not is_mentioned(topic, sentence)


def test_a_topic_a_paragraph_was_given_is_not_listed():
    assert build_report(rated("1. A.\n\n2. B.", topics=(ENTRY,)), "nothing").not_found == [
        t for t in TOPICS if t != ENTRY]


def test_the_list_says_so_when_a_paragraph_was_not_checked():
    ratings = rated(FTC)
    said = notice(build_report(ratings, FTC), "We did not find anything about")
    assert "not checked" not in said
    ratings[3] = Rating(ratings[3].id, ratings[3].text)
    said = notice(build_report(ratings, FTC), "We did not find anything about")
    assert "Some paragraphs were not checked" in said
    # when nothing was read at all, there is nothing to say about topics
    nothing = [Rating(r.id, r.text) for r in ratings]
    assert notice(build_report(nothing, FTC), "We did not find anything about") is None


def test_one_topic_is_it_and_more_are_they():
    head = "We did not find anything about"
    assert "It may still be in your lease, so check for it yourself." in notice(
        build_report(rated(BOSTON), BOSTON), head)
    assert "They may still be in your lease, so check for them yourself." in notice(
        build_report(rated(FTC), FTC), head)


def test_the_words_never_claim_a_topic_is_missing():
    for text in (FTC, PA):
        for n in build_report(rated(text), text).notices:
            assert "missing" not in n.body and "missing" not in n.head


# --- titles ---

@pytest.mark.parametrize("id, text, title", [
    ("intro", "SAMPLE LEASE\nBetween", "Opening of the lease"),
    ("5", "5. RENT DUE DATE:\nTenant pays.", "Rent due date"),
    ("9(B)", "B. This lease may not be terminated by the landlord ever.", "This lease may not be terminated by..."),
    ("18(B)", "B. Definition of Smoking. The term means", "Definition of Smoking"),
    ("7", "7.  BHA OBLIGATIONS \n \n BHA will at all times", "BHA obligations"),
    ("11(C)", "C. C. If it appears to the owner that all is lost", "If it appears to the owner that..."),
    ("piece 2", "SERVICES. Landlord pays for water.", "Services"),
    ("1.7.D", "1.7.D Keys. Return them.", "Keys"),
    ("XIV", "XIV. SECURITY DEPOSIT. As part", "Security deposit"),
    ("3", "3. No pets", "No pets"),
    ("4", "4.", "Paragraph 4"),
])
def test_title(id, text, title):
    assert title_of(Rating(id, text)) == title


@pytest.mark.parametrize("text", [FTC, PA, BOSTON], ids=["FTC", "PA", "Boston"])
def test_every_real_paragraph_has_a_title(text):
    assert all(3 < len(title_of(p)) <= 90 for p in split_lease(text))


# --- headline and order ---

NOTHING = "Nothing concerning was found. The AI can miss things, so read the important parts yourself."


@pytest.mark.parametrize("labels, headline", [
    (["concerning"] * 2 + ["neutral"], "2 paragraphs to read before signing. All 3 were checked."),
    (["concerning", "favorable"], "1 paragraph to read before signing. All 2 were checked."),
    (["neutral", None, None], f"0 paragraphs to read before signing. 1 of 3 was checked. {NOTHING}"),
    (["neutral"] * 2, f"0 paragraphs to read before signing. All 2 were checked. {NOTHING}"),
    (["concerning"], "1 paragraph to read before signing. It has only 1 paragraph, and that was checked."),
    ([None, None], "None of the 2 paragraphs could be checked."),
    ([None], "The only paragraph could not be checked."),
])
def test_headline(labels, headline):
    ratings = [Rating(str(n), "x", label, topics=("other",), reason="r") for n, label in enumerate(labels, 1)]
    assert build_report(ratings, "x").headline == headline


def test_every_harm_has_a_heading_in_the_order_of_the_ranking():
    assert list(HARM_HEADINGS)[:5] == list(HARMS)


def test_every_paragraph_is_in_exactly_one_list():
    for run in SAVED["runs"]:
        ratings = saved_ratings(run)
        ratings[4] = Rating(ratings[4].id, ratings[4].text)
        report = build_report(ratings, FTC)
        listed = [r for _, group in report.worst_first for r in group] + report.not_checked + report.rest
        assert sorted(r.id for r in listed) == sorted(r.id for r in ratings)
