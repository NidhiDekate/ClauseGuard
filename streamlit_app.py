# streamlit_app.py
# entry point for streamlit community cloud. splits the document into its own
# paragraphs, rates every one, and shows all of them.
#
# a lease goes its own way: split_lease, rate_lease with prompt v9, build_report.
# every other agreement: read_agreement, rate_agreement with prompt g2, pick_first,
# build_agreement_report.
#
# everything runs in this one process, because streamlit cloud only runs one.
# api/main.py with frontend/app.py is the other way to host this. those two still
# use the older pipeline in src/agents/graph.py, which picks one clause for each
# of a fixed list of topics.
#
# to run locally exactly as streamlit cloud will run it:
#   streamlit run streamlit_app.py

import html
import re
import sys
import time
from contextlib import ExitStack, nullcontext
from datetime import datetime, timezone
from pathlib import Path

import os

import streamlit as st

# Streamlit Cloud puts secrets in st.secrets. Everything under src/ reads
# os.environ, because that is what .env gives you in local dev. Copy one into
# the other before anything imports a model, so there is exactly one place keys
# come from and the deployed app behaves like the local one.
#
# Local runs have no secrets.toml and st.secrets raises rather than returning
# empty, so this is wrapped. .env is already loaded by then.
try:
    for _k, _v in st.secrets.items():
        if isinstance(_v, str):
            os.environ.setdefault(_k, _v)
except Exception:
    pass

_ROOT = Path(__file__).resolve().parent
sys.path.append(str(_ROOT / "src"))
sys.path.append(str(_ROOT / "src" / "agents"))
sys.path.append(str(_ROOT / "src" / "rag"))

import report_pdf
from agreement_splitter import read_agreement
from document_types import FIND_OUT, LEASE, NOT_AN_AGREEMENT, OTHER, TYPES_BY_CHOICE, find_type
from raters import TooManyParagraphs, rate_agreement, rate_lease
from read_first import pick_first
from report_words import (AGREEMENT_CONCERNING_MEANS, ALSO, LABEL_WORDS, NOT_AN_AGREEMENT_LINE, NOT_CHECKED,
                          NOT_CHECKED_LINE, REST, build_agreement_report, build_report, reason_of)
from splitter import split_lease

# The fallback banner is telemetry. It must never be able to stop the app from
# starting, which is exactly what it did on the first deploy: a bad import here
# took down a working analyzer over a status message. Degrade to silence.
try:
    from llm import fallback_run, say_if_no_backup
    say_if_no_backup()
except Exception:
    def fallback_run():
        return nullcontext([])
from guardrails import (MAX_AGREEMENT_CHARS, MAX_DOCUMENT_CHARS, validate_document, is_a_lease,
                        looks_like_a_lease, check_limits, count_type_call, start_analysis, DocumentValidationError, UsageLimitError)
from logging_db import log_request

# how the paragraphs are sent to the model, see src/raters.py. five in one call for
# now. this is the only place the app sets it.
WAY = "C"

SAMPLE_DOCS = {
    "FTC sample lease": "data/sample_docs/ftc_lease_sample.txt",
    "PA lease template": "data/sample_docs/pa_lease_sample.txt",
}


def as_plain_text(text):
    """Stop streamlit reading contract text as formatting. Without this, two
    dollar signs in a clause turn into a formula and disappear."""
    text = re.sub(r"([!-/:-@\[-`{-~])", r"\\\1", text)
    # keep line breaks, and drop indents, which markdown shows as code
    return re.sub(r"\s*\n[ \t]*", "  \n", text)


st.set_page_config(page_title="ClauseGuard", page_icon="📄")
st.title("ClauseGuard")
st.caption("Paste or upload an agreement. ClauseGuard reads every paragraph, flags what could cost you, "
           "and shows you the words behind each flag.")
st.caption("⚠️ Educational AI engineering project. Not legal advice.")
st.write("ClauseGuard checks leases, terms and conditions, privacy policies, job contracts, insurance policies, "
         "loans, service contracts and other agreements. It uses AI, so it can miss things or get them wrong.")
st.write(f"**Concerning** {AGREEMENT_CONCERNING_MEANS}")
st.warning("The text you analyze is sent to outside AI providers. "
           "Remove names, addresses and other personal details first. "
           "Do not use client documents.")

st.subheader("1. Choose a document")
choice = st.radio("Source", ["Try a sample", "Upload my own", "Paste text"])

# the document is read again from the chosen source on every run, and never kept
# from an earlier choice. keeping it meant Analyze could run a document the
# visitor was no longer looking at.
document_text = ""
document_name = ""
if choice == "Try a sample":
    sample_name = st.selectbox("Pick a sample", list(SAMPLE_DOCS.keys()))
    document_text = Path(SAMPLE_DOCS[sample_name]).read_text(encoding="utf-8")
    document_name = sample_name
elif choice == "Upload my own":
    uploaded = st.file_uploader("Upload your agreement as a .txt file", type=["txt"])
    if uploaded is not None:
        document_name = uploaded.name
        try:
            document_text = uploaded.read().decode("utf-8")
        except UnicodeDecodeError:
            pass  # stays empty, so the message below shows
        if not document_text.strip():
            st.error("This file is empty or could not be read as plain text. "
                     "Open it, copy the text, choose \"Paste text\" above, and paste the text there.")
else:
    document_text = st.text_area("Paste your agreement here", height=250)
    document_name = "Pasted text"
    st.caption("After you paste, click outside the box to turn on the Analyze button.")

kind_choice = st.selectbox("What kind of agreement is it?", [FIND_OUT, *TYPES_BY_CHOICE], key="kind")

has_document = bool(document_text.strip())
if has_document:
    with st.expander("Preview document"):
        st.text(document_text[:1000] + "...")

# clicking any button, including the download, runs this file again. the report is
# kept in session state so it stays on screen, and dropped when the document or its
# kind changes, so a report is never next to a kind it was not made for.
document = (document_name, document_text, kind_choice)
if "saved" in st.session_state and st.session_state.saved["document"] != document:
    del st.session_state.saved

# goes up by one each time the document changes. the "check it anyway" box has this
# number in its key, so every document gets a new box that is not ticked. the browser
# remembers a box with an old key, and could bring its tick back.
if st.session_state.get("last_document") != document:
    st.session_state.last_document = document
    st.session_state.document_number = st.session_state.get("document_number", 0) + 1
document_number = st.session_state.document_number


def right_length(kind):
    """Return True, or show why this document cannot be checked."""
    try:
        validate_document(document_text, MAX_DOCUMENT_CHARS if kind is LEASE else MAX_AGREEMENT_CHARS)
    except DocumentValidationError as e:
        st.error(str(e))
        return False
    return True


def start_run():
    """Count this run and return True, or show why it cannot start."""
    used = st.session_state.get("analyses_started", 0)
    try:
        start_analysis(used)
    except UsageLimitError as e:
        st.error(str(e))
        return False
    st.session_state.analyses_started = used + 1
    return True


def ask_the_ai():
    """The kind of this document by one small AI call. None if the visitor has no checks or
    no such calls left."""
    try:
        check_limits(st.session_state.get("analyses_started", 0))
        # a call that fails counts too, because it may have cost something
        st.session_state.type_calls = count_type_call(st.session_state.get("type_calls", 0))
    except UsageLimitError as e:
        st.error(str(e))
        return None
    with st.spinner("Finding out what kind of document this is."):
        found = find_type(document_text)
    if found is None:
        return OTHER  # the call failed. not remembered, so the next click asks again
    st.session_state.found_kind = (document_text, found)
    return found


# what the document is, from the surest and cheapest: what the visitor chose, the
# free word check for leases, what the AI already said about this same text. None
# means that the AI has to be asked, and that only happens after a click.
kind = TYPES_BY_CHOICE.get(kind_choice)
if kind is None and is_a_lease(document_text):
    kind = LEASE
found_text, found_kind = st.session_state.get("found_kind", (None, None))
if kind is None and found_text == document_text:
    kind = found_kind

run = st.button("Analyze", type="primary", disabled=not has_document) and right_length(kind)
if run and kind is None:
    kind = ask_the_ai()
    # a lease has a lower limit, and only now we know that it is one
    run = kind is not None and (kind is not LEASE or right_length(LEASE))

# this comes before the run is counted, so a blocked try costs the visitor nothing.
# the message stays until the document changes. if it did not, ticking the box would
# make both of them disappear.
if kind == NOT_AN_AGREEMENT:
    st.error(NOT_AN_AGREEMENT_LINE)
    run = st.checkbox("Check it anyway.", key=f"check_anyway_{document_number}") and run

# over a limit, a report that is already on screen stays there.
if run and start_run():
    st.session_state.pop("saved", None)
    with ExitStack() as spinner:
        spinner.enter_context(st.spinner(
            "Checking your lease. This can take about a minute." if kind is LEASE else
            "Checking your agreement. This can take a minute, or a few if it is long."))

        def say_it_is_slower():
            spinner.pop_all().close()  # "about a minute" is no longer true
            spinner.enter_context(st.spinner("The backup model is slower. This can take up to 3 minutes."))

        start = time.monotonic()
        try:
            with fallback_run() as fallbacks:
                # what went wrong with a rating is printed there, for the server log only:
                # the raw error can hold account details
                if kind is LEASE:
                    result = rate_lease(split_lease(document_text), WAY, on_wait=say_it_is_slower)
                else:
                    checked_anyway = kind == NOT_AN_AGREEMENT
                    kind = OTHER if checked_anyway else kind
                    pieces, left_out = read_agreement(document_text)
                    result = rate_agreement(pieces, kind, WAY, on_wait=say_it_is_slower)
                    picks = pick_first(result.ratings, pieces, kind)
        except TooManyParagraphs as e:
            st.error(str(e))
            st.stop()
        elapsed = time.monotonic() - start
    ratings = result.ratings

    # this entry point never logged anything. api/main.py did, but this is
    # the file streamlit community cloud actually runs, so the live app was
    # recording nothing at all. note the db is ephemeral on streamlit cloud
    # (fresh filesystem every restart) - this is useful locally and under
    # docker, where data/ is a volume.
    # it stores counts only. num_categories is now the number of paragraphs.
    log_request(kind.name, len(document_text), [{"label": r.label} for r in ratings], elapsed)

    # the report says so when a backup model did the work. which one is for the log.
    if fallbacks:
        swapped = {f"{f['wanted']} to {f['used']}" for f in fallbacks}
        print(f"  [backup model used: {'; '.join(sorted(swapped))}]", flush=True)

    # the screen and the PDF both show this, so the words are only written once.
    if kind is LEASE:
        # the visitor can say that it is a lease when the words do not. then the report says so
        report = build_report(ratings, document_text, used_backup=bool(fallbacks), failed=result.failed,
                              checked_anyway=kind_choice == LEASE.choice and not looks_like_a_lease(document_text))
    else:
        report = build_agreement_report(ratings, pieces, kind, left_out, used_backup=bool(fallbacks),
                                        checked_anyway=checked_anyway, failed=result.failed, picks=picks)
    now = datetime.now(timezone.utc)
    try:
        pdf = report_pdf.make_pdf(document_name, f"{now:%B} {now.day}, {now.year} (UTC)", elapsed, report)
    except Exception as e:
        # a broken PDF must not cost the visitor the report itself.
        print(f"  [PDF failed: {type(e).__name__}: {e}]", flush=True)
        pdf = None

    st.session_state.saved = {
        "document": document, "report": report, "elapsed": elapsed, "pdf": pdf,
    }


BOX_COLORS = {"concerning": "#be3028", "neutral": "#687285", "favorable": "#187a4e", None: "#a0680a"}


def map_html(report):
    """One box for each paragraph, in the order of the document, with the counts below it. The
    label is also in words, for anyone who cannot see the colours."""
    style = "color:#fff;border-radius:5px;min-width:2.6em;padding:.3em .4em;text-align:center;font-weight:600"

    def name_of(rating):
        return report.numbers[rating.id] if report.read_as else rating.id.removeprefix("piece ")

    boxes = "".join(
        f'<span style="background:{BOX_COLORS[r.label]};{style}" '
        f'title="Paragraph {html.escape(name_of(r))}: {LABEL_WORDS[r.label]}">'
        f"{html.escape(report.numbers[r.id])}</span> " for r in report.ratings)
    legend = "".join(
        f'<span><span style="background:{BOX_COLORS[label]};border-radius:3px;display:inline-block;'
        f'width:.8em;height:.8em"></span> {n} {LABEL_WORDS[label].lower()}</span> ' for label, n in report.counts)
    return (f'<div style="display:flex;flex-wrap:wrap;gap:5px">{boxes}</div>'
            f'<div style="display:flex;flex-wrap:wrap;gap:1.2em;margin-top:.7em">{legend}</div>')


def paragraph_name(rating):
    return f"**{as_plain_text(report.numbers[rating.id])}\u2003{as_plain_text(report.titles[rating.id])}**"


def show_short(rating):
    """Only the title, the label and the reason."""
    st.markdown(f"{paragraph_name(rating)} \u00b7 {LABEL_WORDS[rating.label]}  \n"
                f"{as_plain_text(reason_of(rating))}")


def show_in_full(rating):
    """A paragraph with its own words from the document."""
    with st.container(border=True):
        st.markdown(paragraph_name(rating))
        if rating.label:
            st.write(as_plain_text(reason_of(rating)))
        st.caption(f"**{report.words.source}**  \n{as_plain_text(rating.text)}")
        if rating.id in report.same:
            st.write(as_plain_text(report.same[rating.id]))


if "saved" in st.session_state:
    saved = st.session_state.saved
    report = saved["report"]
    st.caption(f"Analyzed in {saved['elapsed']:.1f}s")

    st.subheader("2. Your report")
    if report.top_line:
        st.warning(report.top_line)
    if report.read_as:
        st.markdown(report.read_as)
    st.markdown(f"#### {report.headline}")
    if report.reasons:
        st.markdown(f"**{report.words.worst_first}**")
        st.markdown("\n".join(f"{n}. {as_plain_text(reason)}" for n, reason in enumerate(report.reasons, start=1)))
    st.markdown(map_html(report), unsafe_allow_html=True)
    st.caption(report.words.map_line)
    for kind, head, body in report.notices:
        {"error": st.error, "warning": st.warning, "info": st.info}[kind](f"**{head}** {body}")

    if saved["pdf"]:
        st.download_button("Download report", saved["pdf"], file_name="clauseguard_report.pdf",
                           mime="application/pdf")
    else:
        st.warning("The PDF could not be made. Your report is still shown below.")

    if report.worst_first:
        st.subheader(report.words.worst_first)
    for heading, group in report.worst_first:
        if heading:
            st.markdown(f"#### {heading}")
        for rating in group:
            show_in_full(rating)

    if report.also:
        st.subheader(ALSO)
        st.caption(report.also_line)
        for rating in report.also:
            show_short(rating)
            with st.expander(report.words.source):
                st.caption(as_plain_text(rating.text))

    if report.not_checked:
        st.subheader(NOT_CHECKED)
        st.caption(NOT_CHECKED_LINE)
        for rating in report.not_checked:
            show_in_full(rating)

    if report.rest:
        st.subheader(REST)
        st.caption(report.rest_line)
        for rating in report.rest:
            show_short(rating)

    for line in report.end_notes:
        st.warning(line)
