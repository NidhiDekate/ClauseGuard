# streamlit_app.py
# entry point for streamlit community cloud. splits the document into its own
# paragraphs, rates every one, and shows all of them.
#
# a lease goes its own way: split_lease, rate_lease with prompt v9, build_report.
# every other agreement: read_agreement, rate_agreement with prompt g2, sort_flags,
# build_agreement_report.
#
# there are two screens: the first one, to give a document, and the report. how they
# look is in src/screen_html.py and src/look.css.
#
# everything runs in this one process, because streamlit cloud only runs one.
# api/main.py with frontend/app.py is the other way to host this. those two still
# use the older pipeline in src/agents/graph.py, which picks one clause for each
# of a fixed list of topics.
#
# to run locally exactly as streamlit cloud will run it:
#   streamlit run streamlit_app.py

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

# after the secrets, because they can turn it on too, and before the imports below, because
# they import langchain
from no_tracing import turn_off_tracing
turn_off_tracing()

import explanations
import report_pdf
import screen_html
from agreement_splitter import read_agreement
from document_types import FIND_OUT, LEASE, NOT_AN_AGREEMENT, OTHER, TYPES_BY_CHOICE, find_type
from raters import TooManyParagraphs, made_by, rate_agreement, rate_lease
from read_first import sort_flags
from report_words import NOT_AN_AGREEMENT_LINE, NOT_SORTED, build_agreement_report, build_report, type_is_a_guess
from splitter import split_lease
from version import APP_VERSION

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


# an agreement that is not a lease and longer than this takes 2 to 3 minutes: 91
# paragraphs took 111 seconds
LONG_AGREEMENT_CHARS = 40_000

PASTE, UPLOAD, SAMPLE = "Paste text", "Upload file", "Use a sample"

st.set_page_config(page_title="ClauseGuard", page_icon="📄", layout="wide")
st.html(_ROOT / "src" / "look.css")


def start_at_the_top():
    """The browser keeps how far down the page was, and on a phone that is halfway the next
    screen. Only once for each new screen, so a download does not move the page. The script is
    always this text, with nothing from a document in it."""
    if st.session_state.pop("new_screen", False):
        st.html("<script>document.querySelector('[data-testid=\"stMain\"]').scrollTo(0, 0)</script>",
                unsafe_allow_javascript=True)


def new_review():
    """Back to an empty first screen. It starts nothing, so it is not a check. The number is
    in the key of every field, because the browser remembers a field with an old key."""
    st.session_state.pop("saved", None)
    st.session_state.new_screen = True
    st.session_state.review_number = st.session_state.get("review_number", 0) + 1


def show_report(saved):
    report = saved["report"]
    with st.container(key="report"):
        side, beside = st.columns([270, 1170], gap=None)
        with side, st.container(key="panel"):
            st.markdown(screen_html.panel(report, saved["document_name"]), unsafe_allow_html=True)
            if saved["pdf"]:
                st.download_button("Download report", saved["pdf"], file_name="clauseguard_report.pdf",
                                   mime="application/pdf", width="stretch")
            st.button("Check another document", on_click=new_review, width="stretch")
            st.markdown(screen_html.panel_end(saved["elapsed"]), unsafe_allow_html=True)
        with beside, st.container(key="beside"):
            if not saved["pdf"]:
                st.warning("The PDF could not be made. Your report is still shown below.")
            st.markdown(screen_html.main(report), unsafe_allow_html=True)
    start_at_the_top()


# clicking any button, including the download, runs this file again. the report is kept
# in session state, so it stays on screen until the visitor asks for a new review.
if "saved" in st.session_state:
    show_report(st.session_state.saved)
    st.stop()


# ---------- the first screen

review_number = st.session_state.get("review_number", 0)
st.markdown(screen_html.FIRST_TOP, unsafe_allow_html=True)
with st.container(key="first"):
    left, right = st.columns([836, 320])
start_at_the_top()

# the document is read again from the chosen source on every run, and never kept
# from an earlier choice. keeping it meant a click could run a document the visitor
# was no longer looking at.
document_text = ""
document_name = ""
with left, st.container(key="source"):
    choice = st.radio("Source", [PASTE, UPLOAD, SAMPLE], horizontal=True, label_visibility="collapsed",
                      key=f"source_{review_number}")
    if choice == PASTE:
        document_text = st.text_area("Your document", height=400, placeholder="Paste the full text here",
                                     key=f"text_{review_number}")
        document_name = "Pasted text"
    elif choice == UPLOAD:
        uploaded = st.file_uploader("Agreement as a .txt file", type=["txt"], key=f"file_{review_number}")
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
        sample_name = st.selectbox("Sample", list(SAMPLE_DOCS), key=f"sample_{review_number}")
        document_text = Path(SAMPLE_DOCS[sample_name]).read_text(encoding="utf-8")
        document_name = sample_name
    # not for pasted text, which is already on the screen
    if choice != PASTE and document_text.strip():
        with st.expander("Preview document"):
            st.text(document_text[:1000] + ("..." if len(document_text) > 1000 else ""))

with right:
    with st.container(key="start"):
        kind_choice = st.selectbox("What kind of document is it?", [FIND_OUT, *TYPES_BY_CHOICE], key=f"kind_{review_number}")
        clicked = st.button("Check my document", type="primary", width="stretch")
        messages = st.container()  # everything there is to say about this click
    st.markdown(screen_html.BEFORE_YOU_START, unsafe_allow_html=True)

# goes up by one each time the document or its kind changes. the "check it anyway" box
# has this number in its key, so every document gets a new box that is not ticked. the
# browser remembers a box with an old key, and could bring its tick back.
document = (review_number, document_name, document_text, kind_choice)
if st.session_state.get("last_document") != document:
    st.session_state.last_document = document
    st.session_state.document_number = st.session_state.get("document_number", 0) + 1
document_number = st.session_state.document_number


def there_is_a_document():
    """Return True, or show what to do first."""
    if document_text.strip():
        return True
    st.error("There is no agreement yet. Paste the text, upload a file or use a sample.")
    return False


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
    """(the kind of this document by one small AI call, whether it is only a guess). The kind
    is None if the visitor has no checks or no such calls left."""
    try:
        check_limits(st.session_state.get("analyses_started", 0))
        # a call that fails counts too, because it may have cost something
        st.session_state.type_calls = count_type_call(st.session_state.get("type_calls", 0))
    except UsageLimitError as e:
        st.error(str(e))
        return None, False
    with st.spinner("Finding out what kind of document this is."):
        found = find_type(document_text)
    if found is None:  # the call failed. not remembered, so the next click asks again
        return LEASE if is_a_lease(document_text) else OTHER, True
    st.session_state.found_kind = (document_text, found)
    return found, False


# what the document is: what the visitor chose, or what the AI already said about this
# same text. None means that the AI has to be asked, and that only happens after a click.
# the free word check for leases is only for when that call fails: home insurance and
# mortgages use the same words.
kind, guessed = TYPES_BY_CHOICE.get(kind_choice), False
found_text, found_kind = st.session_state.get("found_kind", (None, None))
if kind is None and found_text == document_text:
    kind = found_kind

with messages:
    run = clicked and there_is_a_document() and right_length(kind)
    if run and kind is None:
        kind, guessed = ask_the_ai()
        # a lease has a lower limit, and only now we know that it is one
        run = kind is not None and (kind is not LEASE or right_length(LEASE))
        if guessed and not run:
            st.warning(" ".join(type_is_a_guess(kind)[1:]))

    # this comes before the run is counted, so a blocked try costs the visitor nothing.
    # the message stays until the document changes. if it did not, ticking the box would
    # make both of them disappear.
    if kind == NOT_AN_AGREEMENT:
        st.error(NOT_AN_AGREEMENT_LINE)
        run = st.checkbox("Check it anyway.", key=f"check_anyway_{document_number}") and run

    run = run and start_run()

if not run:
    st.stop()


def waiting_message():
    if kind is LEASE:
        return "Checking your lease. This can take about a minute."
    if len(document_text) > LONG_AGREEMENT_CHARS:
        return f"This is a long agreement. It can take {'5 minutes or more' if explanations.is_on() else '2 to 3 minutes'}."
    return "Checking your agreement. This can take a minute, or a few if it is long."


with messages, ExitStack() as spinner:
    spinner.enter_context(st.spinner(waiting_message()))

    def say(message):
        spinner.pop_all().close()
        spinner.enter_context(st.spinner(message))

    def say_it_is_slower():
        say("The backup model is slower. This can take up to 3 minutes.")  # "about a minute" is no longer true

    start = time.monotonic()
    not_sorted = False
    try:
        with fallback_run() as fallbacks:
            # what went wrong with a rating is printed there, for the server log only
            if kind is LEASE:
                result = rate_lease(split_lease(document_text), WAY, on_wait=say_it_is_slower)
            else:
                checked_anyway = kind == NOT_AN_AGREEMENT
                kind = OTHER if checked_anyway else kind
                pieces, left_out = read_agreement(document_text)
                result = rate_agreement(pieces, kind, WAY, on_wait=say_it_is_slower)
                watch_out, not_sorted = sort_flags(result.ratings, pieces, kind)
                if explanations.is_on():  # off without CLAUSEGUARD_NEW_EXPLANATIONS=1
                    say("The explanations are being checked. This can take a few more minutes.")
                    result = result._replace(ratings=explanations.explain(result.ratings, pieces))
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
model, prompt_version = made_by(kind is LEASE)
try:
    log_request(kind.name, len(document_text), [{"label": r.label} for r in ratings], elapsed,
                main_model=model, prompt_version=prompt_version, app_version=APP_VERSION)
except Exception as e:
    # a log that cannot be written must not cost the visitor the report
    print(f"  [request not logged: {type(e).__name__}]", flush=True)

# the report says so when a backup model did the work. which one is for the log.
if fallbacks:
    swapped = {f"{f['wanted']} to {f['used']}" for f in fallbacks}
    print(f"  [backup model used: {'; '.join(sorted(swapped))}]", flush=True)

# the screen and the PDF both show this, so the words are only written once.
if kind is LEASE:
    # the visitor can say that it is a lease when the words do not. then the report says so
    report = build_report(ratings, document_text, used_backup=bool(fallbacks), failed=result.failed, limit=result.limit,
                          checked_anyway=kind_choice == LEASE.choice and not looks_like_a_lease(document_text))
else:
    report = build_agreement_report(ratings, pieces, kind, left_out, used_backup=bool(fallbacks),
                                    checked_anyway=checked_anyway, failed=result.failed, limit=result.limit, watch_out=watch_out)
report.notices[:0] = [type_is_a_guess(kind)] * guessed + [NOT_SORTED] * not_sorted
now = datetime.now(timezone.utc)
try:
    pdf = report_pdf.make_pdf(document_name, f"{now:%B} {now.day}, {now.year} (UTC)", elapsed, report,
                              made_with=f"Main model: {model}. Prompt: {prompt_version}. ClauseGuard version: {APP_VERSION}.")
except Exception as e:
    # a broken PDF must not cost the visitor the report itself.
    # only the type, because the message can hold words of the document
    print(f"  [PDF failed: {type(e).__name__}]", flush=True)
    pdf = None

st.session_state.saved = {"document_name": document_name, "report": report, "elapsed": elapsed, "pdf": pdf}
st.session_state.new_screen = True
st.rerun()
