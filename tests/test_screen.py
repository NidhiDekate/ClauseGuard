# What the visitor sees must be true: the right document, the right text, and a
# plain statement of what the app does.
#
# Models are faked, see test_failures.py. No network, no cost.
# Run: python -m pytest tests/test_screen.py

import re

import pytest
from streamlit.testing.v1 import AppTest

from test_failures import (FTC, ROOT, LATE_FEES, analyze, assert_full_report, click, map_of, models,  # noqa: F401
                           page_text, rate_limit, rows)

import raters
import splitter

MY_LEASE = "MY OWN LEASE\n1. RENT. Rent is $900 a month, which the Tenant pays on the first day to the Landlord."


def open_app():
    return AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60).run()


def analyze_button(app):
    return next(b for b in app.button if b.label == "Analyze")


def choose(app, source):
    return app.radio[0].set_value(source).run()


def upload(app, data, name="lease.txt"):
    return app.file_uploader[0].set_value((name, data, "text/plain")).run()


@pytest.fixture
def sent(models, monkeypatch):  # noqa: F811
    """Every document that reaches the splitter from the app."""
    seen = []
    real = splitter.split_lease

    def spy(text):
        seen.append(text)
        return real(text)

    monkeypatch.setattr(splitter, "split_lease", spy)
    return seen


def plain(app):
    return page_text(app).replace("**", "")


def frontend_report(monkeypatch, report):
    class Response:
        status_code = 200

        def json(self):
            return {"decision_report": report}

    monkeypatch.setattr("requests.post", lambda *args, **kwargs: Response())
    monkeypatch.chdir(ROOT)
    app = AppTest.from_file(str(ROOT / "frontend" / "app.py"), default_timeout=60).run()
    return click(click(app, "Load sample"), "Analyze")


def metrics(app):
    return {m.label: m.value for m in app.metric}


# --- 1 and 2. dollar signs, and no late fee figure ---

CLAUSE = "5. RENT: a $25 late fee, plus $5 per day.\n    * [see] _above_"


def assert_money_is_escaped(app):
    captions = [c.value for c in app.caption]
    assert any(r"a \$25 late fee\, plus \$5 per day\." in c for c in captions)
    assert any(r"\* \[see\] \_above\_" in c for c in captions)
    assert any(r"\$25 now and \$5 later" in m.value for m in app.markdown)
    assert "Estimated exposure" not in page_text(app)


def analyze_text(text):
    """Some of these texts are too odd to look like a lease, so say that it is one."""
    app = choose(open_app(), "Paste text")
    app = app.selectbox(key="kind").set_value("Lease").run()
    return click(app.text_area[0].set_value(text).run(), "Analyze")


def test_money_and_markdown_show_as_plain_text(models):  # noqa: F811
    models.reply = lambda node, provider, text: rows(text, reason="You pay $25 now and $5 later.")
    assert_money_is_escaped(analyze_text(CLAUSE))


def test_a_title_and_a_neutral_reason_show_as_plain_text(models):  # noqa: F811
    models.reply = lambda node, provider, text: rows(
        text, label="neutral", harm=None, reason="You pay $25 now and $5 later.")
    app = analyze_text("Pay $5 or $6 <b>now</b> to me. " * 3)
    shown = "".join(m.value for m in app.markdown if not m.allow_html)
    assert r"Pay \$5 or \$6 \<b\>now\<\/b\>" in shown
    assert r"\$25 now and \$5 later" in shown


def test_frontend_money_and_markdown_show_as_plain_text(monkeypatch):
    assert_money_is_escaped(frontend_report(monkeypatch, [
        {"category": LATE_FEES, "status": "found", "label": "concerning", "clause": CLAUSE,
         "reason": "You pay $25 now and $5 later.", "fee_exposure_10_days_late": 75}]))


# --- 3, 6 and 7. the document analyzed is the one chosen ---

def test_opens_on_the_ftc_lease(sent):
    app = open_app()
    assert app.selectbox[0].value == "FTC sample lease"
    click(app, "Analyze")
    assert sent == [FTC]


@pytest.mark.parametrize("source", ["Upload my own", "Paste text"])
def test_analyze_is_off_until_there_is_a_document(models, source):  # noqa: F811
    app = choose(open_app(), source)
    assert analyze_button(app).disabled


def test_upload_then_back_to_the_sample_analyzes_the_sample(sent):
    app = upload(choose(open_app(), "Upload my own"), MY_LEASE.encode())
    click(app, "Analyze")
    app = choose(app, "Try a sample")
    assert not map_of(app), "the old report is still on screen"
    click(app, "Analyze")
    assert sent == [MY_LEASE, FTC]


def test_pasted_text_is_analyzed(sent):
    app = choose(open_app(), "Paste text")
    app = app.text_area[0].set_value(MY_LEASE).run()
    click(app, "Analyze")
    assert sent == [MY_LEASE]


@pytest.mark.parametrize("data", ["Tenant\u2019s rent".encode("cp1252"), "rent".encode("utf-16"), b" \n"])
def test_unreadable_file_gets_a_friendly_message(models, data):  # noqa: F811
    app = upload(choose(open_app(), "Upload my own"), data)
    assert not app.exception
    assert "paste the text" in app.error[0].value
    assert analyze_button(app).disabled


# --- 4. what the app does, on the first screen ---

def test_first_screen_says_what_it_does(models):  # noqa: F811
    text = page_text(open_app())
    for phrase in ("checks leases, terms and conditions, privacy policies, job contracts, insurance policies, "
                   "loans, service contracts and other agreements.", "reads every paragraph", "It uses AI, so it can miss things or get them wrong.",
                   "The text you analyze is sent to outside AI providers. Remove names, addresses and "
                   "other personal details first. Do not use client documents.",
                   "**Concerning** means", "Not legal advice"):
        assert phrase in text, phrase


def test_nothing_says_8_topics_any_more(models):  # noqa: F811
    """The old frontend still checks 8 topics, so there it is still true."""
    assert "topics" not in page_text(open_app())
    assert "8 topics" not in page_text(analyze())
    for name in ("streamlit_app.py", "src/report_pdf.py", "src/report_words.py"):
        source = (ROOT / name).read_text(encoding="utf-8")
        assert not re.search(r"\b(8|eight)( \w+)? topics", source), name


def test_frontend_first_screen(monkeypatch):
    monkeypatch.chdir(ROOT)
    text = page_text(AppTest.from_file(str(ROOT / "frontend" / "app.py")).run())
    assert ("Upload a lease. ClauseGuard checks 8 common topics, flags what could cost you, "
            "and shows you the clause behind each flag.") in text
    assert "Not legal advice" in text


# --- 5. probably not a lease ---

def test_says_when_the_document_may_not_be_a_lease(models):  # noqa: F811
    models.reply = lambda node, provider, text: rows(text, topics=["other"])
    assert "may not be a lease" in page_text(analyze())


def test_a_paragraph_that_was_not_checked_is_not_proof_of_a_wrong_document(models):  # noqa: F811
    models.reply = lambda node, provider, text: rows(text, {"5": None}, topics=["other"])
    assert "may not be a lease" not in page_text(analyze())


# --- plain wording ---

@pytest.mark.parametrize("text, message", [
    ("Too short.", "This text is empty or too short to check."),
    ("x" * 110_000, "This document is too long. It has 110,000 characters, "
                    "and ClauseGuard can read up to 100,000."),
])
def test_wrong_length_message(models, text, message):  # noqa: F811
    app = choose(open_app(), "Paste text")
    app = click(app.text_area[0].set_value(text).run(), "Analyze")
    assert [e.value for e in app.error] == [message]


HARM_HEADINGS = ["You could lose your home", "You could owe money with no upper limit", "You give up a right",
                 "The landlord decides alone", "You could owe a set amount"]


def ranked(text):
    """One paragraph for each harm, in the opposite order of the ranking, the rest neutral."""
    harms = dict(zip(("2", "3", "4", "5", "6"), reversed(raters.HARMS)))
    special = {i: {"label": "concerning", "harm": harm, "reason": f"Reason {i}."} for i, harm in harms.items()}
    return rows(text, {**special, "7": {"label": "favorable", "reason": "Reason 7."}, "8": None},
                label="neutral", harm=None, reason="A plain reason.")


def test_the_report_is_worst_first_then_everything_else(models):  # noqa: F811
    models.reply = lambda node, provider, text: ranked(text)
    app = analyze()
    assert_full_report(app)
    text = "\n".join(m.value.replace("**", "") for m in app.markdown if not m.allow_html)
    text += "".join(f"\n@{s.value}" for s in app.subheader)
    position = -1
    for part in (HARM_HEADINGS[0], "6\u2003Bad\\-check servicing charge", "Reason 6", HARM_HEADINGS[1], "Reason 5",
                 HARM_HEADINGS[2], "Reason 4", HARM_HEADINGS[3], "Reason 3", HARM_HEADINGS[4], "Reason 2",
                 "8\u2003Cleaning fee", "\u2013\u2003Opening of the lease", "1\u2003Fixed", "7\u2003Security deposit",
                 "Favorable", "Reason 7", "14\u2003Full disclosure"):
        found = text.find(part, position + 1)
        assert found > position, f"{part!r} is missing or out of order"
        position = found
    assert {"Worst first", "Not checked", "Everything else we read"} <= {s.value for s in app.subheader}
    assert "\u2014" not in page_text(app)


def test_the_map_has_every_paragraph_in_lease_order(models):  # noqa: F811
    models.reply = lambda node, provider, text: ranked(text)
    app = analyze()
    boxes = map_of(app)
    assert [i for i, _ in boxes] == ["intro"] + [str(n) for n in range(1, 15)]
    assert [label for _, label in boxes][:9] == ["Neutral"] * 2 + ["Concerning"] * 5 + ["Favorable", "Not checked"]
    text = " ".join(page_text(app).split())
    assert "5 concerning 8 neutral 1 favorable 1 not checked" in text
    assert "One box per paragraph, in lease order" in text


def test_no_heading_for_a_harm_that_nobody_has(models):  # noqa: F811
    text = page_text(analyze())
    assert HARM_HEADINGS[4] in text
    assert not any(h in text for h in (*HARM_HEADINGS[:4], "Other concerns"))
    assert "Not checked" not in text and "Everything else we read" not in [s.value for s in analyze().subheader]


def test_a_topic_is_only_listed_when_the_words_are_not_there_either(models):  # noqa: F811
    app = analyze()  # the fake gives every paragraph the topic late fees
    text = plain(app)
    assert ("We did not find anything about: landlord right of entry and notice period; "
            "guest and occupancy restrictions.") in text
    assert not any("missing" in i.value.lower() for i in app.info)


# --- the way to rate is set in one place ---

def test_the_app_rates_five_paragraphs_at_a_time(models, monkeypatch):  # noqa: F811
    monkeypatch.setenv("CLAUSEGUARD_RATER", "A")  # a leftover setting must not change the live app
    analyze()
    assert models.calls == [("rater", "openrouter")] * 3
    assert (ROOT / "streamlit_app.py").read_text(encoding="utf-8").count('"C"') == 1


def test_report_heading(models):  # noqa: F811
    assert "2. Your report" in [s.value for s in analyze().subheader]


def test_frontend_wording(monkeypatch):
    app = frontend_report(monkeypatch, [
        {"category": "deposit", "status": "not_addressed"},
        {"category": "guests", "status": "error", "detail": "x"},
        {"category": "repairs", "status": "found_unclassified", "clause": "A.", "detail": "x"},
        {"category": "liability", "status": "found", "label": "neutral", "reason": "R.", "clause": "B."}])
    text = page_text(app).replace("**", "")
    assert "2. Your report" in [s.value for s in app.subheader]
    for sentence in ("deposit: not found. It may still be in your lease, so check for it yourself.", "guests: analysis failed",
                     "repairs: found, but could not be rated", "liability: NEUTRAL"):
        assert sentence in text, sentence
    assert "\u2014" not in text


# --- findings that could not be rated ---

def test_frontend_counts_unrated_findings(monkeypatch):
    app = frontend_report(monkeypatch, [
        {"category": "guests", "status": "found_unclassified", "clause": "A clause.", "detail": "x"}])
    assert metrics(app)["Not rated"] == "1"
    assert "1 of 1 topics could not be rated" in page_text(app)
