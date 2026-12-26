# A long agreement must stay short to read. 90 paragraphs with 55 concerning gave a PDF
# of 18 pages, in which nothing stood out.
#
# Models are faked. No network, no cost.
# Run: python -m pytest tests/test_long_report.py

import io
import re

import pytest
from pypdf import PdfReader

from long_agreement import long_agreement, long_rows
from test_agreement_splitter import DOCUMENTS
from test_export import squash
from test_raters import model  # noqa: F401

import raters
import report_pdf
from agreement_splitter import split_agreement
from document_types import TERMS
from raters import Rating
from report_words import TESTED_ON_TERMS, build_agreement_report

FOOTER = r"ClauseGuard report\. Not legal advice\. ?Page \d+ of \d+"


def pages_of(report):
    pdf = report_pdf.make_pdf("Made-up agreement", "December 25, 2026 (UTC)", 60.0, report)
    return [squash(re.sub(FOOTER, "", squash(p.extract_text()))) for p in PdfReader(io.BytesIO(pdf)).pages]


def long_report(model, first=18, concerning=55, parts=15):  # noqa: F811
    pieces = split_agreement(long_agreement(parts))
    model.reply = lambda ids, attempt: long_rows(ids, len(pieces), concerning, first)
    return build_agreement_report(raters.rate_agreement(pieces, TERMS, "C").ratings, pieces, TERMS)


def test_90_paragraphs_with_55_concerning(model):  # noqa: F811
    report = long_report(model)
    assert report.headline == "12 paragraphs to read first. All 90 were checked."
    assert report.counts == [("first", 12), ("also", 43), ("neutral", 35), ("favorable", 0)]
    pages = pages_of(report)
    assert len(pages) <= 10  # 9 before the big number was on page 1
    everything = " ".join(pages)
    [(_, first)] = report.worst_first
    for r in report.ratings:
        times = 2 if r in first else 1 if r.label == "concerning" else 0  # on page 1 too, and only a title for the rest
        assert everything.count(squash(r.reason)) == times, r.id
        assert (squash(r.text) in everything) == (r in first), r.id
        assert f"{report.numbers[r.id]} {squash(report.titles[r.id])}" in everything


@pytest.mark.parametrize("parts", [15, 25, 40])
@pytest.mark.parametrize("words", [8, 30], ids=["short reasons", "the longest reasons"])
def test_the_list_starts_on_page_1_with_whole_sentences(model, parts, words):  # noqa: F811
    """Also with 12 of them and 30 words in each. It may go on to page 2, but not further."""
    pieces = split_agreement(long_agreement(parts))
    reason = "Because of this rule number {} " + "something costly " * ((words - 8) // 2) + "always happens."
    ratings = [Rating(p.id, p.text, "concerning", "right", ("other",), reason.format(n), first=True)
               for n, p in enumerate(pieces, 1)]
    pages = pages_of(build_agreement_report(ratings, pieces, TERMS))
    page = pages[0][pages[0].index("Read these first"):]
    assert f"1. {reason.format(1)} Page " in page
    found = [next(i for i in (0, 1) if f"{n}. {reason.format(n)} Page " in pages[i]) for n in range(1, 13)]
    assert found == sorted(found)
    if words == 8 and parts <= 25:
        assert found == [0] * 12


def test_the_line_about_the_original_words_adds_one_page_at_most():
    """The pages are the ones of version 1.1, without that line. The first got one more."""
    for parts, count, pages in ((25, 12, 8), (15, 12, 6), (5, 7, 5), (1, 2, 2)):
        pieces = split_agreement(long_agreement(parts))
        ratings = [Rating(p.id, p.text, "concerning" if n < count else "neutral", "right" if n < count else None, ("other",),
                          f"Because of rule {n} " + "something costly " * 11, first=n < count or None) for n, p in enumerate(pieces)]
        now = pages_of(build_agreement_report(ratings, pieces, TERMS))
        assert pages <= len(now) <= pages + 1
        assert "Read these first Read the original words too. An explanation can leave out an exception. 1." in now[0]


def test_the_page_numbers_on_page_1_are_right(model):  # noqa: F811
    report = long_report(model)
    pages = pages_of(report)
    [(_, first)] = report.worst_first
    for n, r in enumerate(first, 1):
        [page] = re.findall(re.escape(f"{n}. {squash(r.reason)}") + r" Page (\d+)", f"{pages[0]} {pages[1]}")
        assert f"{report.numbers[r.id]} {squash(report.titles[r.id])} {squash(r.reason)}" in pages[int(page) - 1]


# --- the last warning is never alone on a page ---

def ends_well(report):
    """The page with the last warning also has something of the agreement on it."""
    pages = pages_of(report)
    assert TESTED_ON_TERMS in pages[-1]
    assert len(pages[-1].split(TESTED_ON_TERMS)[0]) > 8, f"alone on page {len(pages)}: {pages[-1]!r}"
    return " ".join(pages)


# with more than 12 the rest is only "also worth knowing"
ENDS = {
    "neutral": {"label": "neutral"},
    "also": {"label": "concerning", "harm": "right", "first": False},
    "first": {"label": "concerning", "harm": "right", "first": True},
    "not checked": {"label": None},
}


@pytest.mark.parametrize("anyway", [False, True], ids=["one warning", "two warnings"])
@pytest.mark.parametrize("end", ENDS)
def test_the_warning_is_never_alone(end, anyway):
    """Many lengths, so that some of them end right at the edge of a page. The text of a
    neutral one is not printed, so there the number of paragraphs has to change."""
    rating = {"topics": ("other",), "reason": "A plain reason.", "harm": None, "first": None, **ENDS[end]}
    in_full = end in ("first", "not checked")
    for count, words in [(6, words) for words in range(0, 900, 45)] if in_full else [(count, 0) for count in range(1, 61)]:
        text = "\n\n".join(f"{n}. RULE {n}. You pay." for n in range(1, count + 1)) + " word" * words
        pieces = split_agreement(text)
        ratings = [Rating(p.id, p.text, **rating) for p in pieces]
        ends_well(build_agreement_report(ratings, pieces, TERMS, checked_anyway=anyway))


def test_the_warning_is_never_alone_after_one_very_long_paragraph():
    """Longer than a page, so its end can be anywhere."""
    from agreement_splitter import Piece
    for words in range(1400, 1900, 12):
        piece = Piece("piece 1", "1. RULE. You pay." + " word" * words, "1", "RULE")
        report = build_agreement_report([Rating("piece 1", piece.text, "concerning", "right", ("other",), "Bad.", first=True)],
                                        [piece], TERMS)
        assert len(re.findall(r"\bword\b", ends_well(report))) == words, "text was lost"


@pytest.mark.parametrize("name", [n for n in DOCUMENTS if n != "recipe"])
def test_short_agreements_end_well_too(name):
    pieces = split_agreement(DOCUMENTS[name])
    ends_well(build_agreement_report([Rating(p.id, p.text, "neutral", None, ("other",), "Fine.") for p in pieces], pieces, TERMS))
