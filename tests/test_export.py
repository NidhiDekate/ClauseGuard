# The downloaded PDF must say everything the screen says, because people will
# forward it without the app.
#
# Models are faked, see test_failures.py. No network, no cost.
# Needs pypdf to read the PDF back: pip install pypdf
# Run: python -m pytest tests/test_export.py

import io
import json
import re
from datetime import datetime, timezone

import pytest
import streamlit as st
from pypdf import PdfReader

from test_failures import (FTC, LATE_FEES, analyze, assert_full_report, click, map_of, models, page_text,  # noqa: F401
                           rate_limit, rows, start)
from test_screen import HARM_HEADINGS, MY_LEASE, analyze_text, choose, new_review, open_app, ranked, upload

import raters
from splitter import split_lease

BACKUP = "One of the AI models was not available, so a backup model did its work."


@pytest.fixture
def downloads(monkeypatch):
    """The arguments of every download button the app draws."""
    seen = []
    real = st.download_button

    def spy(label, data, **kwargs):
        seen.append({"label": label, "data": data, **kwargs})
        return real(label, data, **kwargs)

    monkeypatch.setattr(st, "download_button", spy)
    return seen


def squash(text):
    return " ".join(text.split())


def pdf_text(download):
    assert isinstance(download["data"], bytes), "the PDF must stay in memory, not in a file"
    return squash(" ".join(p.extract_text() for p in PdfReader(io.BytesIO(download["data"])).pages))


def reader(download):
    return PdfReader(io.BytesIO(download["data"]))


def neutral(node, provider, text):
    return rows(text, label="neutral", harm=None, reason="A plain reason.")


def numbered(*texts):
    """A lease of these paragraphs, under the numbers 1, 2, 3."""
    return "\n\n".join(f"{n}. {text}" for n, text in enumerate(texts, start=1))


# --- what the PDF says ---

def test_pdf_has_every_section_in_order(models, downloads):  # noqa: F811
    models.reply = lambda node, provider, text: ranked(text)
    analyze()
    assert downloads[-1]["label"] == "Download report"
    assert downloads[-1]["file_name"].endswith(".pdf")
    text = pdf_text(downloads[-1])
    now = datetime.now(timezone.utc)
    position = -1
    for part in ("Not legal advice", "FTC sample lease", f"{now:%B} {now.day}, {now.year} (UTC)", "Analyzed in",
                 "5 paragraphs to read before signing. 14 of 15 were checked.", "You could lose 1", "You could pay 2",
                 "You give up 1", "They decide alone 1", "The whole lease, paragraph by paragraph",
                 "Intro 1 2 3 4 5 6 7 8 9 10 11 12 13 14",
                 "5 concerning", "8 no concern found", "1 in your favor", "1 not checked",
                 "Worst first", HARM_HEADINGS[0], "6 Bad-check servicing charge Page 2", HARM_HEADINGS[4], "2 Rent Page",
                 "Read these yourself: 8.", "We did not find anything about:", "How to read this.",
                 # the details
                 HARM_HEADINGS[0], "6 Bad-check servicing charge Reason 6. From the lease 6. BAD-CHECK",
                 HARM_HEADINGS[1], "Reason 5.", HARM_HEADINGS[2], "Reason 4.", HARM_HEADINGS[3], "Reason 3.",
                 HARM_HEADINGS[4], "Reason 2.",
                 "Not checked", "8 Cleaning fee From the lease 8. CLEANING FEE Tenant hereby agrees",
                 "Everything else we read", "Opening of the lease", "7 Security deposit In your favor Reason 7.",
                 "14 Full disclosure No concern found A plain reason."):
        found = text.find(part, position + 1)
        assert found > position, f"{part!r} is missing or out of order"
        position = found


# on the screen only, because it is about using the screen or is said in other words in the PDF
ONLY_ON_SCREEN = r"Lease|Terms and conditions|Read for .*|Check another document|What we found|Show the original words|In the (lease|agreement)|Show the rest of this paragraph|(Not checked|Worth " \
                 r"knowing|Everything else we read): \d+ paragraphs?|(Not checked\. )?Read this one yourself\."


def assert_the_pdf_has_all_of_it(app, pdf, but=()):
    """Every line on the screen, and every sentence of the report on both. But: lines that may be missing."""
    report = app.session_state.saved["report"]
    clauses = [squash(r.text) for r in report.ratings]
    lines = [squash(line) for line in page_text(app).split("\n")]
    assert len(lines) > 60
    levels = "|".join(report.words.levels.values())
    for line in lines:
        # the level stands on the right in the PDF, and the harm on its own line
        line = re.sub(rf"^({levels})\. (?=.)", "", line)
        line = re.sub(r"^Paragraph (\S+), ", r"\1 ", re.sub(r", paragraph \S+$", "", line))
        if re.fullmatch(ONLY_ON_SCREEN, line) or line in but or any(line in c for c in clauses):
            continue
        assert line in pdf, f"on screen but not in the PDF: {line!r}"
    screen = squash(page_text(app))
    for sentence in (report.big_line, report.top_line, *report.end_notes, *report.same.values(), *(n.head for n in report.notices),
                     *(n.body for n in report.notices), *(f"{words} {n}" for _, words, n in report.groups),
                     *(r.reason for r in report.ratings if r.label == "concerning")):
        assert squash(sentence) in screen and squash(sentence) in pdf, sentence


@pytest.mark.parametrize("backup", [True, False])
def test_pdf_says_everything_the_screen_says(models, downloads, backup):  # noqa: F811
    models.reply = lambda node, provider, text: (
        rate_limit() if backup and provider == "openrouter" else ranked(text))
    app = analyze()
    assert_the_pdf_has_all_of_it(app, pdf_text(downloads[-1]))


def test_common_is_never_shown(models, downloads):  # noqa: F811
    """The AI also says whether a term is common. That is for us, not for the visitor."""
    models.reply = lambda node, provider, text: json.dumps(
        [{**r, "common": "Zebra is standard."} for r in json.loads(ranked(text))])
    app = analyze()
    assert {r.common for r in app.session_state.saved["report"].ratings if r.label} == {"Zebra is standard."}
    everything = page_text(app) + "".join(m.value for m in app.markdown)  # with the html around it
    assert "Reason 6." in everything and "zebra" not in everything.lower()
    assert "Reason 6." in pdf_text(downloads[-1]) and "zebra" not in pdf_text(downloads[-1]).lower()


def test_every_paragraph_is_in_the_pdf(models, downloads):  # noqa: F811
    """Not only on the map: each has its own entry, whatever its label."""
    models.reply = lambda node, provider, text: ranked(text)
    analyze()
    details = " ".join(squash(p.extract_text()) for p in reader(downloads[-1]).pages[1:])
    for title in ("Opening of the lease", "Fixed-term agreement (lease)", "Rent", "Form of payment",
                  "Rent payment procedure", "Rent due date", "Bad-check servicing charge", "Security deposit",
                  "Cleaning fee", "Removal of landlord's property", "Vehicles & garage use", "Utilities",
                  "Notification of serious building problems", "Pets", "Full disclosure"):
        assert title in details, title


def test_pdf_repeats_the_first_screen_limits(models, downloads):  # noqa: F811
    analyze()
    text = pdf_text(downloads[-1])
    for part in ("Educational AI engineering project.", "Concerning means the paragraph could cost you money",
                 "A common term can still be concerning.", "AI can miss things or get them wrong.",
                 "This is not legal advice."):
        assert part in text, part


def test_pdf_never_holds_the_raw_error(models, downloads):  # noqa: F811
    models.reply = lambda node, provider, text: rate_limit()
    analyze()
    assert "None of the 15 paragraphs could be checked." in pdf_text(downloads[-1])
    assert "org_SECRET" not in pdf_text(downloads[-1])


def test_pdf_says_when_the_document_may_not_be_a_lease(models, downloads):  # noqa: F811
    models.reply = lambda node, provider, text: rows(text, topics=["other"])
    app = analyze()
    for text in (pdf_text(downloads[-1]), page_text(app)):
        assert "may not be a lease" in text and "We did not find any of the usual lease topics." in text


def test_a_lease_report_does_not_say_that_only_leases_are_checked(models, downloads):  # noqa: F811
    """It was true once. Now the app checks any agreement."""
    models.reply = lambda node, provider, text: rows(text, topics=["other"])
    app = analyze()
    for text in (pdf_text(downloads[-1]), page_text(app)):
        assert "only checks" not in text


@pytest.mark.parametrize("broken", [True, False])
def test_backup_warning_is_in_the_pdf_only_when_on_screen(models, downloads, broken):  # noqa: F811
    models.reply = lambda node, provider, text: (
        rate_limit() if broken and provider == "openrouter" else None)
    app = analyze()
    assert (BACKUP in page_text(app)) is broken
    assert (BACKUP in pdf_text(downloads[-1])) is broken


# --- the text comes through whole ---

def test_pdf_shows_money_and_curly_quotes(models, downloads):  # noqa: F811
    lease = "5. RENT: a $25 fee, plus $5 per day.\n\tTenant\u2019s \u201crent\u201d \u2013 see \u00a735 **now** _x_"
    analyze_text(lease)
    assert squash(lease) in pdf_text(downloads[-1])


@pytest.mark.parametrize("checked", [True, False])
def test_long_paragraph_is_not_cut_off(models, downloads, checked):  # noqa: F811
    lease = numbered("RENT. " + " ".join(f"word{i}" for i in range(3000)) + " " + "x" * 400 + " THE END.",
                     *["PETS. No pets are allowed here at any time. " * 200] * 2)
    models.reply = lambda node, provider, text: rows(text, {} if checked else {"1": None})
    analyze_text(lease)
    text = pdf_text(downloads[-1])
    assert [w for w in text.split() if re.fullmatch(r"word\d+", w)] == [f"word{i}" for i in range(3000)]
    assert "x" * 400 in text.replace(" ", "")
    assert "THE END." in text


def test_pdf_says_when_a_character_cannot_be_printed(models, downloads):  # noqa: F811
    analyze_text("The rent \u79df\u91d1 is due. " + "It is $900 every month. " * 3)
    text = pdf_text(downloads[-1])
    assert "Some characters could not be printed and show as empty boxes." in text
    # the lease font prints nothing for a missing character, so the box is ours
    assert "The rent \u25a1\u25a1 is due." in text


def test_a_character_only_one_font_has_is_still_printed(models, downloads):  # noqa: F811
    lease = "\u25cf \u0410\u0440\u0435\u043d\u0434\u0430 is due in 5 min\u2032. " + "It is $900 every month. " * 3
    analyze_text(lease)
    text = pdf_text(downloads[-1])
    assert squash(lease) in text
    assert "could not be printed" not in text


def test_long_document_name_is_not_cut_off(models, downloads):  # noqa: F811
    name = "my_lease_" * 25 + "END.txt"
    start(upload(choose(open_app(), "Upload file"), MY_LEASE.encode(), name))
    assert name in pdf_text(downloads[-1]).replace(" ", "")


def test_page_numbers_on_page_1_are_right(models, downloads):  # noqa: F811
    analyze()
    pages = [squash(p.extract_text()) for p in reader(downloads[-1]).pages]
    found = re.findall(r"(\S+) ([A-Z][^.]*?) Page (\d+)(?= )", pages[0].split(HARM_HEADINGS[4])[1])
    assert len(found) >= 8 and len({page for *_, page in found}) > 1
    for number, title, page in found:
        assert f"{number} {title} This could cost you money." in pages[int(page) - 1]
    assert f"Page 1 of {len(pages)}" in pages[0]


def test_a_long_concerning_list_says_how_many_more(models, downloads):  # noqa: F811
    analyze()  # all 15 are concerning, and 12 fit on page 1
    first = squash(reader(downloads[-1]).pages[0].extract_text())
    assert "And 3 more, on the next pages." in first


def test_notes_that_run_over_do_not_leave_an_empty_page(models, downloads):  # noqa: F811
    """A long lease fills page 1. The details carry on below the last note."""
    lease = numbered(*[f"Rule {n} says that you pay ${n} to me, always on time and in full." for n in range(1, 121)])
    models.reply = lambda node, provider, text: (
        rate_limit() if provider == "openrouter" else rows(text, {"7": None}, topics=["other"]))
    analyze_text(lease)
    second = squash(reader(downloads[-1]).pages[1].extract_text())
    assert "How to read this." in second and "From the lease" in second


# --- other shapes of lease ---

def assert_all_in_pdf(download, paragraphs):
    text = pdf_text(download)
    for p in paragraphs:
        assert squash(p.text) in text, p.id


def test_a_lease_with_hundreds_of_paragraphs(models, downloads):  # noqa: F811
    lease = numbered(*[f"Rule {n} says that you pay ${n} to me, always on time and in full." for n in range(1, 401)])
    paragraphs = split_lease(lease)
    assert len(paragraphs) == 400
    app = analyze_text(lease)
    assert_full_report(app, lease)
    assert_all_in_pdf(downloads[-1], paragraphs)


def test_a_lease_without_numbers(models, downloads):  # noqa: F811
    lease = "\n\n".join(f"The tenant agrees to rule {w} and to pay ${n}00 to the landlord for it, always on time."
                        for n, w in enumerate(("one", "two", "three", "four", "five"), start=1)) * 3
    paragraphs = split_lease(lease)
    assert len(paragraphs) > 1 and paragraphs[0].id == "piece 1"
    app = analyze_text(lease)
    assert_all_in_pdf(downloads[-1], paragraphs)
    note = "We could not find paragraph numbers in this lease, so we numbered its parts ourselves."
    for text in (pdf_text(downloads[-1]), page_text(app).replace("**", "")):
        assert note in text
        assert "piece" not in text
        assert "The number is the paragraph in your lease" not in text


def test_nothing_concerning(models, downloads):  # noqa: F811
    models.reply = neutral
    app = analyze()
    for text in (pdf_text(downloads[-1]), page_text(app)):
        assert "to read before signing. All 15 were checked. Nothing concerning was found. The AI can miss things" in squash(text)
        assert "AI can miss things or get them wrong." in text
    assert "Worst first" not in pdf_text(downloads[-1])


def test_a_rating_with_parts_missing_is_still_shown(models, downloads):  # noqa: F811
    models.reply = lambda node, provider, text: rows(text, {"3": {"harm": None}, "4": {"reason": None}})
    app = analyze()
    for text in (pdf_text(downloads[-1]), page_text(app)):
        assert "Other concerns" in text
        assert "The AI gave no reason. Read this paragraph yourself." in text


def test_a_failed_pdf_does_not_lose_the_report(models, monkeypatch):  # noqa: F811
    import report_pdf

    def broken(*args, **kwargs):
        raise RuntimeError("font SECRET_PATH missing")

    monkeypatch.setattr(report_pdf, "make_pdf", broken)
    app = analyze()
    assert not app.exception
    assert_full_report(app)
    assert "could not be made" in page_text(app)
    assert "SECRET_PATH" not in page_text(app)


# --- the report stays, and clears ---

def test_report_stays_after_a_download(models, downloads):  # noqa: F811
    models.reply = lambda node, provider, text: rate_limit() if provider == "openrouter" else None
    app = analyze()
    before, calls = page_text(app), len(models.calls)
    app = app.download_button[0].click().run()
    assert page_text(app) == before
    assert BACKUP in page_text(app)
    assert len(models.calls) == calls, "the download ran the models again"
    assert downloads[-1]["data"] == downloads[0]["data"]


def test_a_new_review_clears_the_report(models):  # noqa: F811
    app = analyze()
    assert map_of(app) and not app.radio and not app.selectbox, "nothing to change next to a report"
    app = new_review(app)
    assert not map_of(app) and not app.download_button
    app = choose(app, "Use a sample")
    app = app.selectbox[0].set_value("PA lease template").run()
    app = app.selectbox[0].set_value("FTC sample lease").run()
    assert not map_of(app) and not app.download_button, "an old report came back"


def test_every_report_has_the_name_of_its_own_document(models, downloads):  # noqa: F811
    app = start(upload(choose(open_app(), "Upload file"), MY_LEASE.encode(), "mine.txt"))
    assert "mine.txt" in pdf_text(downloads[-1]) and "mine.txt" in page_text(app)
    app = upload(choose(app, "Upload file"), (MY_LEASE + " Extra.").encode(), "other.txt")
    assert not map_of(app)
    app = start(app)
    assert "other.txt" in page_text(app) and "mine.txt" not in page_text(app)
    app = choose(app, "Paste text")
    app = start(app.text_area[0].set_value(MY_LEASE).run())
    assert "Pasted text" in pdf_text(downloads[-1]) and "Pasted text" in page_text(app)


def test_a_failed_second_run_does_not_leave_the_old_report(models, monkeypatch):  # noqa: F811
    app = analyze()

    def too_many(paragraphs, way, **kwargs):
        raise raters.TooManyParagraphs("Too many paragraphs.")

    monkeypatch.setattr(raters, "rate_lease", too_many)
    app = start(choose(app, "Use a sample"))
    assert not app.exception
    assert [e.value for e in app.error] == ["Too many paragraphs."]
    assert not map_of(app) and not app.download_button
