# streamlit_app.py
# entry point for streamlit community cloud specifically. calls the
# langgraph pipeline directly rather than over http to a separate fastapi
# service, because streamlit cloud only runs one process - it "handles
# containerization" itself and doesn't support a second service alongside it.
#
# the real fastapi + streamlit split (api/main.py + frontend/app.py) is
# still the actual architecture, still fully documented, still what you'd
# run in local dev or any real multi-service deployment. this file exists
# specifically because free-tier single-process hosting is a real, common
# constraint - not a downgrade of the design, just a different packaging
# of the same pipeline for this one hosting target.
#
# to run locally exactly as streamlit cloud will run it:
#   streamlit run streamlit_app.py

import re
import sys
import time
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

from graph import graph

# The fallback banner is telemetry. It must never be able to stop the app from
# starting, which is exactly what it did on the first deploy: a bad import here
# took down a working analyzer over a status message. Degrade to silence.
try:
    from llm import reset_circuit_breaker, FALLBACKS
except Exception:
    def reset_circuit_breaker():
        pass
    FALLBACKS = []
from guardrails import validate_document, DocumentValidationError, CallBudgetError
from logging_db import log_request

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
st.caption("Paste or upload a lease. ClauseGuard checks 8 common topics, flags what could cost you, "
           "and shows you the clause behind each flag.")
st.caption("⚠️ Educational AI engineering project. Not legal advice.")
st.write("ClauseGuard only checks leases. It looks for 8 topics, not everything in the document: "
         "late fees, early termination, security deposit, landlord entry, guests, repairs, "
         "liability, and renewal or rent increases.")
st.write("**Concerning** means the clause could cost you money, your home, or a right you would "
         "want to keep. A common clause can still be concerning.")
st.warning("The text you analyze is sent to outside AI providers. "
           "Remove names, addresses and other personal details first. "
           "Do not use client documents.")

st.subheader("1. Choose a document")
choice = st.radio("Source", ["Try a sample", "Upload my own", "Paste text"])

# the document is read again from the chosen source on every run, and never kept
# from an earlier choice. keeping it meant Analyze could run a document the
# visitor was no longer looking at.
document_text = ""
if choice == "Try a sample":
    sample_name = st.selectbox("Pick a sample", list(SAMPLE_DOCS.keys()))
    document_text = Path(SAMPLE_DOCS[sample_name]).read_text(encoding="utf-8")
elif choice == "Upload my own":
    uploaded = st.file_uploader("Upload a .txt lease document", type=["txt"])
    if uploaded is not None:
        try:
            document_text = uploaded.read().decode("utf-8")
        except UnicodeDecodeError:
            pass  # stays empty, so the message below shows
        if not document_text.strip():
            st.error("This file is empty or could not be read as plain text. "
                     "Open it, copy the text, choose \"Paste text\" above, and paste the text there.")
else:
    document_text = st.text_area("Paste your lease here", height=250)
    st.caption("After you paste, click outside the box to turn on the Analyze button.")

has_document = bool(document_text.strip())
if has_document:
    with st.expander("Preview document"):
        st.text(document_text[:1000] + "...")

if st.button("Analyze", type="primary", disabled=not has_document):
    try:
        validate_document(document_text)
    except DocumentValidationError as e:
        st.error(str(e))
        st.stop()

    with st.spinner("Checking your lease. This can take about a minute."):
        start = time.monotonic()
        reset_circuit_breaker()
        try:
            result = graph.invoke({"document_text": document_text, "document_type": "lease"})
        except (DocumentValidationError, CallBudgetError) as e:
            st.error(str(e))
            st.stop()
        elapsed = time.monotonic() - start

    report = result["decision_report"]

    # this entry point never logged anything. api/main.py did, but this is
    # the file streamlit community cloud actually runs, so the live app was
    # recording nothing at all. note the db is ephemeral on streamlit cloud
    # (fresh filesystem every restart) - this is useful locally and under
    # docker, where data/ is a volume.
    log_request("lease", len(document_text), report, elapsed)

    st.caption(f"Analyzed in {elapsed:.1f}s")

    # Say it out loud when a node did not run on the model it was meant to.
    # The Reviewer is supposed to be a second opinion from a different
    # vendor; if it quietly ran on the same model as the classifier, the
    # check is weaker than the documentation claims and the reader deserves
    # to know before they trust the result.
    if FALLBACKS:
        swapped = {f"{f['wanted']} to {f['used']}" for f in FALLBACKS}
        print(f"  [backup model used: {'; '.join(sorted(swapped))}]", flush=True)
        st.warning(
            "One of the AI models was not available, so a backup model did its work. "
            "Results may differ from a normal run, and the second check may be "
            "weaker than usual."
        )

    concerning = [f for f in report if f.get("label") == "concerning"]
    neutral = [f for f in report if f.get("label") == "neutral"]
    favorable = [f for f in report if f.get("label") == "favorable"]
    not_addressed = [f for f in report if f["status"] == "not_addressed"]
    unrated = [f for f in report if f["status"] == "found_unclassified"]

    st.subheader("2. Your report")
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Concerning", len(concerning))
    col2.metric("Neutral", len(neutral))
    col3.metric("Favorable", len(favorable))
    col4.metric("Not found", len(not_addressed))
    col5.metric("Not rated", len(unrated))
    if len(not_addressed) == len(report):
        st.warning("None of the 8 topics were found. This document may not be a lease, "
                   "and ClauseGuard only checks leases.")
    if unrated:
        st.warning(f"{len(unrated)} of {len(report)} topics could not be rated. The clause was found, "
                   f"but the AI gave no usable rating. Read those clauses yourself.")
    errors = [f for f in report if f["status"] == "error"]
    if errors:
        st.error(f"{len(errors)} of {len(report)} topics could not be checked. "
                 f"That says nothing about your lease.")

    for finding in report:
        if finding["status"] == "error":
            st.warning(
                f"**{finding['category']}**: analysis failed, so nothing can be said "
                f"about this either way")
            # the raw error can hold account details, so it goes to the
            # server log and not to the visitor.
            print(f"  [{finding['category']} failed: {finding.get('detail')}]", flush=True)
            continue

        if finding["status"] == "found_unclassified":
            # there is a clause but no label, because the classifier failed.
            # reading finding["label"] here used to crash the page.
            print(f"  [{finding['category']} could not be rated: {finding.get('detail')}]", flush=True)
            with st.expander(f"⚫ {finding['category']}: found, but could not be rated"):
                st.caption(f"Source: {as_plain_text(finding['clause'])}")
            continue

        if finding["status"] == "not_addressed":
            st.info(f"**{finding['category']}**: not found. It may still be in your lease, so check for it yourself.")
            continue

        label = finding["label"]
        icon = {"concerning": "🔴", "neutral": "⚪", "favorable": "🟢"}.get(label, "⚫")
        with st.expander(f"{icon} {finding['category']}: {label.upper()}"):
            st.write(as_plain_text(finding["reason"]))
            # fee_exposure_10_days_late is hidden for now: it ignores the grace
            # period, and shows on early termination fees where it makes no sense.
            st.caption(f"Source: {as_plain_text(finding['clause'])}")
