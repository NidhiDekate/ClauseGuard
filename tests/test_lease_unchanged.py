# The app now checks any agreement. A lease must not notice.
#
# lease_before.json was recorded with the code of commit dac6880, before the app
# could check anything else. It has a fingerprint of every model call (the whole
# prompt, the model and its settings) and of the whole report, on the screen and
# in the PDF. If one character of any of them changes, a test here fails.
#
# Recorded again once, on December 25, 2026, because "ClauseGuard only checks leases"
# was taken out of the lease report. Only the fingerprints of the screen and the PDF
# changed. With that sentence put back they were the old ones again, and the ones of
# the model calls never changed.
#
# Recorded a second time the same day, because the backup is now another model, and the
# report says so when no model worked. Only "backup" (what the backup is sent) and "nothing
# works" (that, the screen and the PDF) changed. "normal" and "no usual topic", which are
# the calls to the main model, stayed the same in every part.
#
# Recorded a third time on December 26, 2026, for the new look (design F). Only "screen" and
# "pdf" are new. "calls" and "sent" are the old ones. "findings" was added, and recorded with
# the code of commit a27c78d, from before the new look: every rating with its reason, the
# headings with their order, the titles, and the topics that were not found.
#
# Not recorded again for the line at the end of the PDF that says what made the report. It is
# taken out before comparing, like the date, so everything else in the PDF is still compared.
#
# Also not recorded again for two sentences of version 1.2: the one about the original words
# is taken out, and the one about the limit for today is changed back into the old message.
# tests/test_new_look.py and tests/test_backup.py check those two.
#
# Also not recorded again when the app started to ask the AI about every document. That one
# call comes before all of this, so it is answered here and not counted.
#
# Models are faked, see test_failures.py. No network, no cost.
# Run: python -m pytest tests/test_lease_unchanged.py
# Do not record again to make a test pass. Only when a lease is meant to change:
#   python tests/test_lease_unchanged.py

import hashlib
import io
import json
import re
from pathlib import Path

import pytest
import streamlit as st
from langchain_core.messages import AIMessage
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from pypdf import PdfReader

from test_failures import (ROOT, clauses_of, map_of, models, page_text, provider_of, rate_limit, rows,  # noqa: F401
                           start)
from test_not_a_lease import PA, paste
from test_screen import choose, open_app, ranked
from test_splitter import BOSTON, FTC

BEFORE = Path(__file__).with_name("lease_before.json")

LEASES = {"FTC": FTC, "PA": PA, "Boston": BOSTON}
REPLIES = {
    "normal": lambda provider, text: ranked(text),
    "backup": lambda provider, text: rate_limit() if provider == "openrouter" else ranked(text),
    "no usual topic": lambda provider, text: rows(text, topics=["other"]),
    "nothing works": lambda provider, text: rate_limit(),
}


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def same_every_time(text):
    text = re.sub(r"Main model: \S+\. Prompt: v9\. ClauseGuard version: [\d.]+\.\n", "", text)
    text = re.sub(r"Read the original words too\. An explanation can leave out an exception\.\n?", "", text)
    text = re.sub(r"ClauseGuard has reached its limit for today\.(\*\*)? Please try again tomorrow\. This says nothing about "
                  r"your\s+document\.",
                  r"Nothing was checked.\1 None of the AI models worked. That says nothing about your lease.", text)
    text = re.sub(r"Analyzed in [\d.]+s", "Analyzed in 0s", text)
    return re.sub(r"[A-Z][a-z]+ \d+, \d{4} \(UTC\)", "TODAY", text)


def findings(report):
    """What was found, without how it looks."""
    return [[list(r) for r in report.ratings],
            [[heading, [r.id for r in group]] for heading, group in report.worst_first],
            [r.id for r in report.not_checked], [r.id for r in report.rest], report.not_found, report.titles]


def record(lease, reply, monkeypatch):
    """What one lease does, from the click on Check my document to the last line of the PDF."""
    calls, pdfs = [], []

    def invoke_on(provider_of):
        def invoke(self, prompt, config=None, **kwargs):
            if isinstance(prompt, list):  # only the call about the kind of document
                assert "You sort documents for ClauseGuard" in prompt[0].content
                return AIMessage(content='{"type": "lease"}')
            provider = provider_of(self)
            calls.append([provider, self.model_name, self.temperature, self.max_tokens,
                          [[m.type, m.content] for m in prompt.to_messages()]])
            answer = REPLIES[reply](provider, prompt.to_string())
            if isinstance(answer, Exception):
                raise answer
            return AIMessage(content=answer)
        return invoke

    monkeypatch.setattr(ChatOpenAI, "invoke", invoke_on(provider_of))
    monkeypatch.setattr(ChatGroq, "invoke", invoke_on(lambda client: "groq"))
    real = st.download_button
    monkeypatch.setattr(st, "download_button",
                        lambda label, data, **kwargs: pdfs.append(data) or real(label, data, **kwargs))

    app = start(choose(open_app(), "Use a sample") if lease == "FTC" else paste(LEASES[lease]))
    assert not app.exception
    pdf = PdfReader(io.BytesIO(pdfs[-1]))
    # which calls still try gemini after it fails depends on timing, so that is not compared
    sent = sorted((c for c in calls if reply not in ("backup", "nothing works") or c[0] == "backup"),
                  key=json.dumps)
    return {
        "calls": len(sent),
        "sent": fingerprint(sent),
        "findings": fingerprint(findings(app.session_state.saved["report"])),
        "screen": fingerprint([same_every_time(page_text(app)), map_of(app), clauses_of(app)]),
        "pdf": fingerprint([pdf.metadata.title, *(same_every_time(p.extract_text()) for p in pdf.pages)]),
    }


@pytest.mark.parametrize("reply", REPLIES)
@pytest.mark.parametrize("lease", LEASES)
def test_a_lease_is_the_same_as_before(models, monkeypatch, lease, reply):  # noqa: F811
    before = json.loads(BEFORE.read_text(encoding="utf-8"))[f"{lease}, {reply}"]
    assert record(lease, reply, monkeypatch) == before


if __name__ == "__main__":
    import guardrails
    import logging_db

    logging_db.log_request = lambda *args, **kwargs: None
    out = {}
    for lease in LEASES:
        for reply in REPLIES:
            guardrails._runs = {"day": None, "started": 0}
            with pytest.MonkeyPatch.context() as patch:
                patch.chdir(ROOT)
                out[f"{lease}, {reply}"] = record(lease, reply, patch)
    BEFORE.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
