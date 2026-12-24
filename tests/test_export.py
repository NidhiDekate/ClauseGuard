# The downloaded PDF must say everything the screen says, because people will
# forward it without the app.
#
# Models are faked, see test_failures.py. No network, no cost.
# Needs pypdf to read the PDF back: pip install pypdf
# Run: python -m pytest tests/test_export.py

import io
import re
from datetime import datetime, timezone

import pytest
import streamlit as st
from pypdf import PdfReader

from test_failures import LATE_FEES, analyze, click, models, page_text, rate_limit  # noqa: F401
from test_screen import FTC, MY_LEASE, NOTHING_FOUND, choose, metrics, open_app, upload

import graph
from report_pdf import key_numbers, place
from guardrails import CallBudgetError

# the screen says these once per topic. the PDF lists the topics under one sentence.
SAME_MEANING = {
    "not found. It may still be in your lease, so check for it yourself.":
        ("Not found", "These may still be in your lease, so check for them yourself."),
    "analysis failed, so nothing can be said about this either way":
        ("Not checked", "The analysis failed for these, so nothing can be said about them either way."),
    "found, but could not be rated": ("Not rated", "Found, but could not be rated."),
    "CONCERNING": ("Concerning", ""),
}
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


def use_clause(monkeypatch, clause):
    async def search(document_text, categories, k=3):
        return {c: [clause] for c in categories}

    monkeypatch.setattr(graph, "_search_all_categories", search)


def mixed_reply(node, provider, text):
    """One topic not found, one failed, one not rated, five concerning."""
    if node == "reviewer" and "security deposit" in text:
        return NOTHING_FOUND
    if node == "reviewer" and "guest" in text:
        return rate_limit()
    if node == "classifier" and "liability" in text:
        return "not json"


# --- what the PDF says ---

def test_pdf_has_every_section_in_order(models, downloads):  # noqa: F811
    models.reply = mixed_reply
    analyze()
    assert downloads[-1]["label"] == "Download report"
    assert downloads[-1]["file_name"].endswith(".pdf")
    text = pdf_text(downloads[-1]).lower()
    now = datetime.now(timezone.utc)
    position = -1
    for part in ("Not legal advice", "FTC sample lease", f"{now:%B} {now.day}, {now.year} (UTC)",
                 "5 of the 7 topics we checked are concerning",
                 "5 concerning", "1 not rated", "0 neutral", "0 favorable", "1 not checked", "1 not found",
                 "The 8 topics", f"1 {LATE_FEES} Concerning Page 2",
                 "What this covers.", "It looks for 8 topics, not everything in the document",
                 "What we found", LATE_FEES, "This could cost you money.",
                 "From the lease", f"Clause text about {LATE_FEES}.",
                 "Not found These may still be in your lease, so check for them yourself.", "security deposit terms",
                 "Could not be checked The analysis failed for these", "guest and occupancy restrictions"):
        part = part.lower()
        found = text.find(part, position + 1)
        assert found > position, f"{part!r} is missing or out of order"
        position = found


def test_pdf_says_everything_the_screen_says(models, downloads):  # noqa: F811
    def reply(node, provider, text):
        if provider == "groq" and node == "classifier" and "repair" in text:
            return rate_limit()
        return mixed_reply(node, provider, text)

    models.reply = reply
    first_screen = set(page_text(open_app()).split("\n"))
    app = analyze()
    text = pdf_text(downloads[-1])
    shown = [line.replace("**", "") for line in page_text(app).split("\n") if line not in first_screen]
    assert len(shown) > 10
    for line in shown:
        line = squash(line.lstrip("🔴⚪🟢⚫ "))
        line = re.sub("^Source: ", "From the lease ", line)
        category, _, said = line.partition(": ")
        # the table on page 1 gives the topic and its result side by side
        word, sentence = SAME_MEANING.get(said, (None, line))
        for part in ([f"{category} {word}"] if word else []) + [sentence]:
            assert part.lower() in text.lower(), f"on screen but not in the PDF: {part!r}"
    for label, value in metrics(app).items():
        assert f"{value} {label.lower()}" in text


def test_pdf_repeats_the_first_screen_limits(models, downloads):  # noqa: F811
    analyze()
    text = pdf_text(downloads[-1])
    for part in ("Educational AI engineering project.", "Concerning means the clause could cost you money",
                 "A common clause can still be concerning.", "late fees, early termination, security deposit"):
        assert part in text, part


def test_pdf_never_holds_the_raw_error(models, downloads):  # noqa: F811
    models.reply = mixed_reply
    analyze()
    assert "org_SECRET" not in pdf_text(downloads[-1])


def test_pdf_says_when_the_document_may_not_be_a_lease(models, downloads):  # noqa: F811
    models.reply = lambda node, provider, text: NOTHING_FOUND if node == "reviewer" else None
    analyze()
    assert "may not be a lease" in pdf_text(downloads[-1])


@pytest.mark.parametrize("broken", [True, False])
def test_backup_warning_is_in_the_pdf_only_when_on_screen(models, downloads, broken):  # noqa: F811
    models.reply = lambda node, provider, text: (
        rate_limit() if broken and provider == "openrouter" else None)
    app = analyze()
    assert (BACKUP in page_text(app)) is broken
    assert (BACKUP in pdf_text(downloads[-1])) is broken


# --- the text comes through whole ---

def test_pdf_shows_money_and_curly_quotes(models, downloads, monkeypatch):  # noqa: F811
    clause = "5. RENT: a $25 fee, plus $5 per day.\n\tTenant\u2019s \u201crent\u201d \u2013 see \u00a735 **now** _x_"
    use_clause(monkeypatch, clause)
    analyze()
    assert squash(clause) in pdf_text(downloads[-1])


def test_long_clause_is_not_cut_off(models, downloads, monkeypatch):  # noqa: F811
    clause = " ".join(f"word{i}" for i in range(3000)) + " " + "x" * 400 + " THE END."
    use_clause(monkeypatch, clause)
    models.reply = lambda node, provider, text: (
        NOTHING_FOUND if node == "reviewer" and LATE_FEES not in text else None)
    analyze()
    text = pdf_text(downloads[-1])
    words = text.split()
    assert [w for w in words if w.startswith("word") and w[4:].isdigit()] == clause.split()[:3000]
    assert "x" * 400 in text.replace(" ", "")
    assert "THE END." in text


def test_pdf_says_when_a_character_cannot_be_printed(models, downloads, monkeypatch):  # noqa: F811
    use_clause(monkeypatch, "The rent \u79df\u91d1 is due.")
    analyze()
    text = pdf_text(downloads[-1])
    assert "Some characters could not be printed and show as empty boxes." in text
    # the lease font prints nothing for a missing character, so the box is ours
    assert "The rent \u25a1\u25a1 is due." in text


def test_a_character_only_one_font_has_is_still_printed(models, downloads, monkeypatch):  # noqa: F811
    clause = "\u25cf \u0410\u0440\u0435\u043d\u0434\u0430 is due in 5 min\u2032."
    use_clause(monkeypatch, clause)
    analyze()
    text = pdf_text(downloads[-1])
    assert clause in text
    assert "could not be printed" not in text


def test_long_document_name_is_not_cut_off(models, downloads):  # noqa: F811
    name = "my_lease_" * 25 + "END.txt"
    click(upload(choose(open_app(), "Upload my own"), MY_LEASE.encode(), name), "Analyze")
    assert name in pdf_text(downloads[-1]).replace(" ", "")


def test_page_numbers_in_the_table_are_right(models, downloads, monkeypatch):  # noqa: F811
    use_clause(monkeypatch, "word " * 300)
    analyze()
    pages = [squash(p.extract_text()) for p in PdfReader(io.BytesIO(downloads[-1]["data"])).pages]
    rows = re.findall(r"(\d) ([A-Z][a-z, -]+) Concerning Page (\d+)", pages[0])
    assert len(rows) == 8 and len({page for _, _, page in rows}) > 1
    for _, topic, page in rows:
        assert f"{topic} This could cost you money." in pages[int(page) - 1]
    assert f"Page 1 of {len(pages)}" in pages[0]


def test_a_clause_full_of_numbers_does_not_run_off_the_page(models, downloads, monkeypatch):  # noqa: F811
    use_clause(monkeypatch, " ".join(f"Pay ${n}00 within {n} business days." for n in range(100, 300)))
    models.reply = lambda node, provider, text: (
        NOTHING_FOUND if node == "reviewer" and LATE_FEES not in text else None)
    analyze()
    assert "Pay $29900 within 299 business days." in pdf_text(downloads[-1])
    assert len(PdfReader(io.BytesIO(downloads[-1]["data"])).pages) <= 5


# --- the lease map ---

def dots(download):
    found = re.search(r"Where they are in your lease Start End ?([\d ]*?) ?The 8 topics", pdf_text(download))
    return found and found[1].split()


def test_dots_only_for_clauses_located_in_the_lease(models, downloads, monkeypatch):  # noqa: F811
    deposit = FTC[FTC.index("7. SECURITY DEPOSIT"):][:300]
    rent = FTC[FTC.index("5. RENT DUE DATE"):][:300]

    async def search(document_text, categories, k=3):
        return {c: [deposit if c == LATE_FEES else rent if "liability" in c else "Not in the lease."]
                for c in categories}

    monkeypatch.setattr(graph, "_search_all_categories", search)
    analyze()
    # in lease order: rent (topic 7) comes before the deposit (topic 1)
    assert dots(downloads[-1]) == ["7", "1"]


def test_no_map_when_no_clause_is_located(models, downloads):  # noqa: F811
    analyze()
    assert "Where they are in your lease" not in pdf_text(downloads[-1])


def test_topics_that_share_a_clause_all_get_a_dot(models, downloads, monkeypatch):  # noqa: F811
    use_clause(monkeypatch, FTC[FTC.index("5. RENT DUE DATE"):][:300])
    analyze()
    assert dots(downloads[-1]) == list("12345678")


def test_place():
    lease = "1. RENT.\nPay  the rent. 2. ENTRY. Knock first. 3. PETS. No pets. No pets."
    assert place("1. RENT. Pay the rent.", lease) == 0
    assert 0.3 < place("2. ENTRY.\nKnock first.", lease) < 0.4
    # the chunker repeats the clause number on later pieces of a long clause
    assert place("2. Knock first.", lease) > place("2. ENTRY. Knock first.", lease)
    assert place("No pets.", lease) is None, "it is there twice, so the spot is a guess"
    assert place("4. PARKING. None.", lease) is None
    assert place("", lease) is None


@pytest.mark.parametrize("clause, numbers", [
    ("a $25 late fee, plus $5 per day after a 3 day grace period", ["$25", "$5 per day", "3 days"]),
    ("$1,500, then thirty (30) working days", ["$1,500", "30 working days"]),
    ("within 30\ndays, or 30 DAYS, or 1 month", ["30 days", "1 month"]),
    ("$1.5 million and 2.5 days and 1,000 hours", ["$1.5 million"]),
    ("Clause 7. Rent is $____ for ___ days", []),
])
def test_key_numbers_are_copied_correctly(clause, numbers):
    assert key_numbers(clause) == numbers


def test_a_failed_pdf_does_not_lose_the_report(models, monkeypatch):  # noqa: F811
    import report_pdf

    def broken(*args, **kwargs):
        raise RuntimeError("font SECRET_PATH missing")

    monkeypatch.setattr(report_pdf, "make_pdf", broken)
    app = analyze()
    assert not app.exception
    assert metrics(app)["Concerning"] == "8"
    assert "could not be made" in page_text(app)
    assert "SECRET_PATH" not in page_text(app)


# --- the report stays, and clears ---

def test_report_stays_after_a_download(models, downloads):  # noqa: F811
    models.reply = lambda node, provider, text: rate_limit() if provider == "openrouter" else None
    app = analyze()
    before, calls = page_text(app), len(models.calls)
    # another visitor starting a run clears this shared list
    import llm
    llm.reset_circuit_breaker()
    app = app.download_button[0].click().run()
    assert page_text(app) == before
    assert BACKUP in page_text(app)
    assert len(models.calls) == calls, "the download ran the models again"
    assert downloads[-1]["data"] == downloads[0]["data"]


def test_changing_the_sample_clears_the_report(models):  # noqa: F811
    app = analyze()
    assert app.metric
    app = app.selectbox[0].set_value("PA lease template").run()
    assert not app.metric and not app.download_button
    app = app.selectbox[0].set_value("FTC sample lease").run()
    assert not app.metric and not app.download_button, "an old report came back"


def test_changing_the_file_or_text_clears_the_report(models, downloads):  # noqa: F811
    app = click(upload(choose(open_app(), "Upload my own"), MY_LEASE.encode(), "mine.txt"), "Analyze")
    assert "mine.txt" in pdf_text(downloads[-1])
    app = upload(app, (MY_LEASE + " Extra.").encode(), "other.txt")
    assert not app.metric
    app = choose(app, "Paste text")
    app = click(app.text_area[0].set_value(MY_LEASE).run(), "Analyze")
    assert "Pasted text" in pdf_text(downloads[-1])
    app = app.text_area[0].set_value(MY_LEASE + " Extra.").run()
    assert not app.metric and not app.download_button


def test_a_failed_second_run_does_not_leave_the_old_report(models, monkeypatch):  # noqa: F811
    app = analyze()

    async def over_budget(document_text, categories, k=3):
        raise CallBudgetError("Too many calls.")

    monkeypatch.setattr(graph, "_search_all_categories", over_budget)
    app = click(app, "Analyze")
    assert not app.exception
    assert [e.value for e in app.error] == ["Too many calls."]
    assert not app.metric and not app.download_button
