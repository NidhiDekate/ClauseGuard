# A long agreement must stay easy to read. 90 paragraphs with 55 concerning gave a PDF of 18 pages, in
# which nothing stood out. Now only the ones to watch out for have the original words, small and grey.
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
from agreement_splitter import Piece, split_agreement
from document_types import TERMS
from raters import Rating
from read_first import by_rule
from report_words import NO_EXPLANATION, TESTED_ON_TERMS, build_agreement_report

FOOTER = r"ClauseGuard report\. Not legal advice\. ?Page \d+ of \d+"


def pages_of(report):
    pdf = report_pdf.make_pdf("Made-up agreement", "December 25, 2026 (UTC)", 60.0, report)
    return [squash(re.sub(FOOTER, "", squash(p.extract_text()))) for p in PdfReader(io.BytesIO(pdf)).pages]


def long_report(model, watch=12, concerning=55, parts=15):  # noqa: F811
    pieces = split_agreement(long_agreement(parts))
    model.reply = lambda ids, attempt: long_rows(ids, len(pieces), concerning)
    ratings = raters.rate_agreement(pieces, TERMS, "C").ratings
    return build_agreement_report(ratings, pieces, TERMS, watch_out=by_rule(ratings)[:watch])


@pytest.mark.parametrize("watch, most_pages", [(12, 10), (30, 15), (55, 19)])
def test_90_paragraphs_with_55_concerning(model, watch, most_pages):  # noqa: F811
    report = long_report(model, watch)
    assert report.headline == f"{watch} to watch out for, {55 - watch} good to know. All 90 were checked."
    assert report.counts == [("first", watch), ("also", 55 - watch), ("neutral", 35), ("favorable", 0)]
    pages = pages_of(report)
    assert len(pages) <= most_pages
    everything = " ".join(pages)
    [(_, first)] = report.worst_first
    for r in report.ratings:
        times = 2 if r in first[:12] else 1 if r.label == "concerning" else 0  # on page 1 too, and only a title for the rest
        assert everything.count(squash(r.reason)) == times, r.id
        assert (squash(r.text) in everything) == (r in first), r.id
        named = squash(r.reason if r in report.also else report.titles[r.id])
        assert f"{report.numbers[r.id]} {named}" in everything


@pytest.mark.parametrize("parts", [15, 25, 40])
@pytest.mark.parametrize("words", [8, 30], ids=["short reasons", "the longest reasons"])
def test_the_list_starts_on_page_1_with_whole_sentences(model, parts, words):  # noqa: F811
    """Also with 12 of them and 30 words in each. It may go on to page 2, but not further."""
    pieces = split_agreement(long_agreement(parts))
    reason = "Because of this rule number {} " + "something costly " * ((words - 8) // 2) + "always happens."
    ratings = [Rating(p.id, p.text, "concerning", "right", ("other",), reason.format(n), first=True)
               for n, p in enumerate(pieces, 1)]
    pages = pages_of(build_agreement_report(ratings, pieces, TERMS))
    page = pages[0][pages[0].index("Watch out Read the original"):]
    assert f"1. {reason.format(1)} Page " in page
    found = [next(i for i in (0, 1) if f"{n}. {reason.format(n)} Page " in pages[i]) for n in range(1, 13)]
    assert found == sorted(found)
    if words == 8 and parts == 15:
        assert found == [0] * 12


def test_the_line_about_the_original_words_adds_one_page_at_most():
    """The pages are the ones of version 1.1, without that line. With the smaller original words it can be fewer."""
    for parts, count, pages in ((25, 12, 8), (15, 12, 6), (5, 7, 5), (1, 2, 2)):
        pieces = split_agreement(long_agreement(parts))
        ratings = [Rating(p.id, p.text, "concerning" if n < count else "neutral", "right" if n < count else None, ("other",),
                          f"Because of rule {n} " + "something costly " * 11, first=n < count or None) for n, p in enumerate(pieces)]
        now = pages_of(build_agreement_report(ratings, pieces, TERMS))
        assert len(now) <= pages + 1
        assert "Watch out Read the original words too. An explanation can leave out an exception. 1." in now[0]


def test_the_page_numbers_on_page_1_are_right(model):  # noqa: F811
    report = long_report(model)
    pages = pages_of(report)
    for n, r in enumerate(report.first, 1):
        [page] = re.findall(re.escape(f"{n}. {squash(r.reason)}") + r" Page (\d+)", f"{pages[0]} {pages[1]}")
        assert f"{report.numbers[r.id]} {squash(report.titles[r.id])} {squash(r.reason)}" in pages[int(page) - 1]


# --- the original words are not like the explanation ---

def pieces_of_text(pdf):
    """[[(letters, how big, colour)] for each page]"""
    out = []
    for page in PdfReader(io.BytesIO(pdf)).pages:
        seen, color = [], [None]

        def before(operator, args, *_, color=color):
            if operator in (b"rg", b"g"):
                color[0] = tuple(round(float(a), 2) for a in args)

        page.extract_text(visitor_operand_before=before, visitor_text=lambda text, cm, tm, font, size, seen=seen, color=color: (
            seen.append((text.strip(), size, color[0])) if text.strip() else None))
        out.append(seen)
    return out


def test_what_is_good_to_know_has_only_its_number_and_the_explanation():
    """The words only when there is no checked explanation, and the title only when no number says where it is."""
    for own, title in ((True, ""), (False, "Rule one ")):
        pieces = [Piece(f"piece {n}", f"RULE {word}. YOU PAY for {what}.", str(n) if own else "")
                  for n, (word, what) in enumerate((("ONE", "it"), ("TWO", "that"), ("THREE", "this")), 1)]
        ratings = [Rating(p.id, p.text, "concerning", "right", ("other",), reason)
                   for p, reason in zip(pieces, ("Plainly said.", NO_EXPLANATION, None))]
        report = build_agreement_report(ratings, pieces, TERMS, watch_out=[])
        said = " ".join(pages_of(report))
        assert report.own_numbers == (not title)
        assert re.search(rf"1 {title}Plainly said\. 2 ", said, re.IGNORECASE), said
        assert "YOU PAY for it" not in said and "YOU PAY for that" in said and "YOU PAY for this" in said


@pytest.mark.parametrize("watch", [None, []], ids=["watch out", "good to know"])
def test_the_pdf_has_a_label_and_smaller_words(watch):
    pieces = split_agreement("1. RULE 1. YOU PAY for it.\n\n2. RULE 2. YOU PAY for that.")
    ratings = [Rating(p.id, p.text, "concerning", "right", ("other",), reason)
               for p, reason in zip(pieces, ("Plainly said.", NO_EXPLANATION))]
    report = build_agreement_report(ratings, pieces, TERMS, watch_out=watch)
    text = " ".join(pages_of(report))
    if watch == []:  # only the one without an explanation has its words
        assert text.count("From the agreement") == 1 and f"{NO_EXPLANATION} You give up a right From the agreement {squash(pieces[1].text)}" in text
        return
    assert f"Plainly said. You give up a right From the agreement {squash(pieces[0].text)}" in text
    assert f"{NO_EXPLANATION} You give up a right From the agreement {squash(pieces[1].text)}" in text
    parts = [p for page in pieces_of_text(report_pdf.make_pdf("x", "today", 1.0, report))[1:] for p in page]
    [explained] = [p for p in parts if "Plainly said." in p[0]]
    [words] = [p for p in parts if "YOU PAY for it." in p[0]]
    assert words[1] < explained[1] and words[2] != explained[2], "smaller, and another colour"


def test_the_label_is_never_alone_at_the_end_of_a_page():
    """Many lengths, so that some labels come right at the edge of a page."""
    for words in range(0, 420, 14):
        text = "\n\n".join(f"{n}. RULE {n}. You pay." + " word" * (words * n % 700) for n in range(1, 7))
        pieces = split_agreement(text)
        ratings = [Rating(p.id, p.text, "concerning", "right", ("other",), "A plain reason. " * 6) for p in pieces]
        pages = pages_of(build_agreement_report(ratings, pieces, TERMS))
        assert sum(page.count("From the agreement") for page in pages) == len(pieces)
        assert not [page[-60:] for page in pages if page.endswith("From the agreement")], words


# --- the last warning is never alone on a page ---

def ends_well(report):
    """The page with the last warning also has something of the agreement on it."""
    pages = pages_of(report)
    assert TESTED_ON_TERMS in pages[-1]
    assert len(pages[-1].split(TESTED_ON_TERMS)[0]) > 8, f"alone on page {len(pages)}: {pages[-1]!r}"
    return " ".join(pages)


ENDS = {
    "neutral": {"label": "neutral"},
    "also": {"label": "concerning", "harm": "right"},
    "first": {"label": "concerning", "harm": "right"},
    "not checked": {"label": None},
}


@pytest.mark.parametrize("anyway", [False, True], ids=["one warning", "two warnings"])
@pytest.mark.parametrize("end", ENDS)
def test_the_warning_is_never_alone(end, anyway):
    """Many lengths, so that some of them end right at the edge of a page. The text of a
    neutral one is not printed, so there the number of paragraphs has to change."""
    rating = {"topics": ("other",), "reason": "A plain reason.", "harm": None, **ENDS[end]}
    in_full = end in ("first", "not checked")
    for count, words in [(6, words) for words in range(0, 900, 45)] if in_full else [(count, 0) for count in range(1, 61)]:
        text = "\n\n".join(f"{n}. RULE {n}. You pay." for n in range(1, count + 1)) + " word" * words
        pieces = split_agreement(text)
        ratings = [Rating(p.id, p.text, **rating) for p in pieces]
        ends_well(build_agreement_report(ratings, pieces, TERMS, checked_anyway=anyway,
                                         watch_out=[] if end == "also" else None))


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
