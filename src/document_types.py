# document_types.py
# The kinds of agreement the app knows, and the small AI call that finds out which
# one a document is.
#
# A lease is found with the free word check in guardrails.py, before any of this.

from pathlib import Path
from typing import NamedTuple

from langchain_core.messages import HumanMessage, SystemMessage

from llm import build_model
from parsing import extract_json

PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "system_prompts" / "document_type_v1.txt"

FIRST_CHARS = 6_000  # what a document is, it says at the start

# room for the thinking too. tokens that are not used cost nothing.
MOST_TOKENS = 4_000
MOST_SECONDS = 30


class DocumentType(NamedTuple):
    choice: str  # on the first screen, and in small letters the answer of the AI
    name: str    # in the report, and in the prompt g1
    person: str  # who signs or accepts it


LEASE = DocumentType("Lease", "lease", "the tenant")
TERMS = DocumentType("Terms and conditions", "terms and conditions", "the customer")
OTHER = DocumentType("Other agreement", "agreement", "the person who signs or accepts it")
TYPES = (
    LEASE,
    TERMS,
    DocumentType("Privacy policy", "privacy policy", "the person whose information it is about"),
    DocumentType("Job contract", "job contract", "the employee"),
    DocumentType("Insurance policy", "insurance policy", "the policyholder"),
    DocumentType("Loan or credit", "loan or credit agreement", "the borrower"),
    DocumentType("Service contract", "service contract", "the customer"),
    OTHER,
)
TYPES_BY_CHOICE = {t.choice: t for t in TYPES}

FIND_OUT = "Find out for me"
NOT_AN_AGREEMENT = "not an agreement"  # an answer of the AI, and not a type

_ANSWERS = {**{t.choice.lower(): t for t in TYPES}, NOT_AN_AGREEMENT: NOT_AN_AGREEMENT}


def find_type(text):
    """Ask the AI once. Returns a DocumentType, NOT_AN_AGREEMENT, or None when the
    call failed or the answer is not one of these. There is no second try and no
    backup model: without an answer the document is checked as an other agreement."""
    start = text.strip()[:FIRST_CHARS].replace("<", "&lt;").replace(">", "&gt;")
    try:
        model = build_model(timeout=MOST_SECONDS).model_copy(update={"max_tokens": MOST_TOKENS})
        reply = model.invoke([SystemMessage(PROMPT_PATH.read_text(encoding="utf-8")),
                              HumanMessage(f"<document>\n{start}\n</document>")])
        return _ANSWERS[extract_json(str(reply.text), "type")["type"].strip().lower()]
    except Exception as e:
        # for the server log only. the raw error can hold account details
        print(f"  [document type not found: {type(e).__name__}: {e}]", flush=True)
        return None
