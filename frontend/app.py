# app.py
# streamlit ui - pick a sample or upload a document, hit analyze, get a real
# decision report back from the fastapi backend.
#
# usage: streamlit run frontend/app.py
# (make sure the backend is running first: uvicorn api.main:app --reload)

import os
import re
import sys
from pathlib import Path

import requests
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[1] / "src" / "agents"))
from guardrails import MAX_ANALYSES_PER_VISIT  # noqa: E402

# localhost works for local dev (both running directly on your machine).
# inside docker, each service is its own container, so this gets overridden
# to the api container's service name instead - see docker-compose.yml
API_URL = os.environ.get("CLAUSEGUARD_API_URL", "http://localhost:8000/analyze")

SAMPLE_DOCS = {
    "PA lease template": "data/sample_docs/pa_lease_sample.txt",
    "FTC sample lease": "data/sample_docs/ftc_lease_sample.txt",
}


def as_plain_text(text):
    """Stop streamlit reading contract text as formatting. Without this, two
    dollar signs in a clause turn into a formula and disappear."""
    text = re.sub(r"([!-/:-@\[-`{-~])", r"\\\1", text)
    # keep line breaks, and drop indents, which markdown shows as code
    return re.sub(r"\s*\n[ \t]*", "  \n", text)

st.set_page_config(page_title="ClauseGuard", page_icon="📄")
st.title("ClauseGuard")
st.caption("Upload a lease. ClauseGuard checks 8 common topics, flags what could cost you, "
           "and shows you the clause behind each flag.")
st.caption("⚠️ Educational AI engineering project. Not legal advice.")

st.subheader("1. Choose a document")
choice = st.radio("Source", ["Try a sample", "Upload my own"])

if choice == "Try a sample":
    sample_name = st.selectbox("Pick a sample", list(SAMPLE_DOCS.keys()))
    if st.button("Load sample"):
        st.session_state["document_text"] = Path(SAMPLE_DOCS[sample_name]).read_text(encoding="utf-8")
else:
    uploaded = st.file_uploader("Upload a .txt lease document", type=["txt"])
    if uploaded is not None:
        st.session_state["document_text"] = uploaded.read().decode("utf-8")

if "document_text" in st.session_state:
    with st.expander("Preview document"):
        st.text(st.session_state["document_text"][:1000] + "...")

    used = st.session_state.get("analyses_started", 0)
    if st.button("Analyze", type="primary"):
        if used >= MAX_ANALYSES_PER_VISIT:
            st.error(f"You have used your {MAX_ANALYSES_PER_VISIT} checks for this visit.")
            st.stop()

        st.session_state["analyses_started"] = used + 1
        with st.spinner("Analyzing document..."):
            response = requests.post(
                API_URL,
                json={"document_text": st.session_state["document_text"], "document_type": "lease"},
            )

        if response.status_code in (400, 429):
            st.session_state["analyses_started"] = used  # refused, so it never started

        if response.status_code == 429:
            st.error(response.json()["detail"])
        elif response.status_code != 200:
            st.error(f"Something went wrong: {response.json().get('detail', 'unknown error')}")
        else:
            report = response.json()["decision_report"]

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
            if unrated:
                st.warning(f"{len(unrated)} of {len(report)} topics could not be rated. The clause was found, "
                           f"but the AI gave no usable rating. Read those clauses yourself.")

            for finding in report:
                if finding["status"] == "error":
                    # the raw error can hold account details, so it goes to the
                    # server log and not to the visitor.
                    print(f"  [{finding['category']} failed: {finding.get('detail')}]", flush=True)
                    st.warning(
                        f"**{finding['category']}**: analysis failed, so nothing can be said "
                        f"about this either way")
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
                    # fee_exposure_10_days_late is hidden for now, see streamlit_app.py
                    st.caption(f"Source: {as_plain_text(finding['clause'])}")
