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
from report_words import NOT_TESTED, build_agreement_report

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
    assert report.headline == ("We read all 90 paragraphs. 55 are concerning: 18 to read first, and 37 also worth knowing.")
    pages = pages_of(report)
    assert len(pages) <= 12
    everything = " ".join(pages)
    for r in report.ratings:
        assert everything.count(squash(r.reason)) == 1, r.id
        in_full = r.label == "concerning" and r.first
        assert (squash(r.text) in everything) == in_full, r.id


@pytest.mark.parametrize("first, parts", [(1, 15), (18, 15), (30, 15), (55, 15), (90, 15), (150, 25), (240, 40)])
def test_page_1_lists_every_item_to_read_first(model, first, parts):  # noqa: F811
    """Also when the AI never says "first", and all of them are there."""
    report = long_report(model, first, concerning=first, parts=parts)
    listed = [r for _, group in report.worst_first for r in group]
    assert len(listed) == first
    page = pages_of(report)[0]
    page = page[page.index("Read these first"):]
    position = 0
    for heading, group in report.worst_first:
        position = page.index(heading, position)
        for r in group:
            # on a very full page 1 there is only room for the numbers
            found = re.compile(rf"(?<!\S){re.escape(report.numbers[r.id])}(?!\S)").search(page, position)
            assert found, f"{r.id} is not on page 1"
            position = found.end()
            if first <= 90:
                assert page[position:].startswith(f" {report.titles[r.id][:6]}")


def test_the_page_numbers_on_page_1_are_right(model):  # noqa: F811
    for first in (18, 55):
        report = long_report(model, first)
        pages = pages_of(report)
        for _, group in report.worst_first:
            for r in group:
                start = f"{report.numbers[r.id]} {report.titles[r.id][:12]}"
                [page] = [int(n) for n in re.findall(re.escape(start) + r".*?(?:Page|p\.) (\d+)", pages[0])]
                assert squash(r.reason) in pages[page - 1]


# --- the last warning is never alone on a page ---

def ends_well(report):
    """The page with the last warning also has something of the agreement on it."""
    pages = pages_of(report)
    assert NOT_TESTED in pages[-1]
    assert len(pages[-1].split(NOT_TESTED)[0]) > 15, f"alone on page {len(pages)}: {pages[-1]!r}"
    return " ".join(pages)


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
    for count, words in [(6, words) for words in range(0, 900, 45)] if in_full else [(count, 0) for count in range(1, 31)]:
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
        assert ends_well(report).count("word") == words, "text was lost"


@pytest.mark.parametrize("name", [n for n in DOCUMENTS if n != "recipe"])
def test_short_agreements_end_well_too(name):
    pieces = split_agreement(DOCUMENTS[name])
    ends_well(build_agreement_report([Rating(p.id, p.text, "neutral", None, ("other",), "Fine.") for p in pieces], pieces, TERMS))
