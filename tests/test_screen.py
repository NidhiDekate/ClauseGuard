# What the visitor sees must be true: the right document, the right text, and a
# plain statement of what the app does.
#
# Models are faked, see test_failures.py. No network, no cost.
# Run: python -m pytest tests/test_screen.py

import pytest
from streamlit.testing.v1 import AppTest

from test_failures import ROOT, LATE_FEES, analyze, click, models, page_text, rate_limit  # noqa: F401

import graph

FTC = (ROOT / "data/sample_docs/ftc_lease_sample.txt").read_text(encoding="utf-8")
MY_LEASE = "MY OWN LEASE\n1. RENT. Rent is $900 a month, due on the first day to the Landlord."
NOTHING_FOUND = '{"best": null, "reason": "none of these"}'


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
    """Every document that reaches the pipeline."""
    seen = []
    real = graph._search_all_categories

    async def spy(document_text, categories, k=3):
        seen.append(document_text)
        return await real(document_text, categories, k)

    monkeypatch.setattr(graph, "_search_all_categories", spy)
    return seen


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


def test_money_and_markdown_show_as_plain_text(models, monkeypatch):  # noqa: F811
    async def one_clause(document_text, categories, k=3):
        return {c: [CLAUSE] for c in categories}

    monkeypatch.setattr(graph, "_search_all_categories", one_clause)
    models.reply = lambda node, provider, text: (
        '{"label": "concerning", "reason": "You pay $25 now and $5 later."}'
        if node == "classifier" else None)
    assert_money_is_escaped(analyze())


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
    assert not app.metric, "the old report is still on screen"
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
    for phrase in ("only checks leases", "8 topics", "The text you analyze is sent to outside AI providers. Remove names, addresses and "
                   "other personal details first. Do not use client documents.",
                   "**Concerning** means", "Not legal advice"):
        assert phrase in text, phrase


def test_frontend_first_screen(monkeypatch):
    monkeypatch.chdir(ROOT)
    text = page_text(AppTest.from_file(str(ROOT / "frontend" / "app.py")).run())
    assert ("Upload a lease. ClauseGuard checks 8 common topics, flags what could cost you, "
            "and shows you the clause behind each flag.") in text
    assert "Not legal advice" in text


# --- 5. probably not a lease ---

def test_says_when_the_document_may_not_be_a_lease(models):  # noqa: F811
    models.reply = lambda node, provider, text: NOTHING_FOUND if node == "reviewer" else None
    assert "may not be a lease" in page_text(analyze())


def test_one_failed_topic_is_not_proof_of_a_wrong_document(models):  # noqa: F811
    models.reply = lambda node, provider, text: (
        None if node != "reviewer" else rate_limit() if LATE_FEES in text else NOTHING_FOUND)
    assert "may not be a lease" not in page_text(analyze())


# --- plain wording ---

@pytest.mark.parametrize("text, message", [
    ("Too short.", "This text is empty or too short to check."),
    ("x" * 60_000, "This document is too long. It has 60,000 characters, "
                   "and ClauseGuard can read up to 50,000."),
])
def test_wrong_length_message(models, text, message):  # noqa: F811
    app = choose(open_app(), "Paste text")
    app = click(app.text_area[0].set_value(text).run(), "Analyze")
    assert [e.value for e in app.error] == [message]


def test_report_wording(models):  # noqa: F811
    def reply(node, provider, text):
        if node == "reviewer" and "security deposit" in text:
            return NOTHING_FOUND
        if node == "reviewer" and "guest" in text:
            return rate_limit()
        if node == "classifier" and "liability" in text:
            return "not json"

    models.reply = reply
    text = page_text(analyze()).replace("**", "")
    for sentence in (f"{LATE_FEES}: CONCERNING",
                     "security deposit terms: not found. It may still be in your lease, so check for it yourself.",
                     "guest and occupancy restrictions: analysis failed, so nothing can be said",
                     "liability and indemnification: found, but could not be rated",
                     "1 of 8 topics could not be checked. That says nothing about your lease."):
        assert sentence in text, sentence
    assert "\u2014" not in text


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

def test_unrated_findings_are_counted_with_a_notice(models):  # noqa: F811
    models.reply = lambda node, provider, text: (
        "not json" if node == "classifier" and LATE_FEES in text else None)
    app = analyze()
    assert metrics(app)["Not rated"] == "1"
    assert "1 of 8 topics could not be rated" in page_text(app)


def test_no_unrated_notice_on_a_normal_run(models):  # noqa: F811
    app = analyze()
    assert metrics(app)["Not rated"] == "0"
    assert "could not be rated" not in page_text(app)


def test_frontend_counts_unrated_findings(monkeypatch):
    app = frontend_report(monkeypatch, [
        {"category": "guests", "status": "found_unclassified", "clause": "A clause.", "detail": "x"}])
    assert metrics(app)["Not rated"] == "1"
    assert "1 of 1 topics could not be rated" in page_text(app)
