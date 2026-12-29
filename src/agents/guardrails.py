# guardrails.py
# input validation and a call budget - so a bad document or an
# unexpectedly large category list doesn't just run wild. imported into
# graph.py, not meant to run standalone as the main thing, but has a quick
# test at the bottom.

import re
import threading
from datetime import datetime, timezone

# how much the app may be used. these numbers live here and nowhere else.
MAX_ANALYSES_PER_VISIT = 5   # one visitor session
MAX_ANALYSES_PER_DAY = 25    # everyone together, starts again at midnight UTC
MAX_TYPE_CALLS_PER_VISIT = 10  # small AI calls that find out what kind of agreement it is

MAX_DOCUMENT_CHARS = 50_000  # roughly 15-20 dense pages - past this, needs real pagination, not supported yet
MAX_AGREEMENT_CHARS = 100_000  # the same for agreements that are not leases, only in streamlit_app.py
MIN_DOCUMENT_CHARS = 50  # basically empty, nothing worth analyzing

# a lease uses words from at least 3 of these 10 groups. each group counts once,
# however often its words appear.
MIN_LEASE_WORDS = 3
MIN_PARTY_WORDS = 2  # for is_a_lease()
_MOVE = r"move[-\u2010-\u2015]"  # a pasted lease can have another kind of hyphen
LEASE_WORDS = (
    r"landlords?|lessors?",
    # not "renter's insurance": the terms of an app that sells it are not a lease
    r"tenants?|lessees?|renters?(?!(?:['\u2019]s|s['\u2019]|['\u2019])?\s+insurance)",
    r"rents?",
    r"leases?|rental\s+agreements?|tenanc(?:y|ies)",
    r"premises|dwellings?|apartments?",
    r"security\s+deposits?",
    r"evicts?|evictions?",
    rf"{_MOVE}ins?|{_MOVE}outs?|vacates?",
    r"sublets?|subleases?",
    r"occupants?|occupanc(?:y|ies)",
)

MAX_CATEGORIES = 15  # a reasonable planner shouldn't need more than this per document
# each category costs roughly: 1 retriever call + 1 reviewer call + maybe 1
# calculator call + maybe 1 classifier call. 15 categories * ~4 calls is
# already 60 real api calls for one document - that's the ceiling worth
# protecting against, not the current 8-category planner which is nowhere
# close to it


class DocumentValidationError(Exception):
    pass


class CallBudgetError(Exception):
    pass


class UsageLimitError(Exception):
    pass


# in memory only, so a restart sets it back to 0. one count per process, which is
# the whole app as long as it runs as one process.
_runs = {"day": None, "started": 0}
_runs_lock = threading.Lock()

DAY_LIMIT_MESSAGE = "ClauseGuard has reached its limit for now. Please try again tomorrow."


def _today():
    """How many runs started today. Only call this with the lock."""
    today = datetime.now(timezone.utc).date()
    if _runs["day"] != today:
        _runs.update(day=today, started=0)
    return _runs["started"]


def check_limits(used_this_visit=0):
    """Raise UsageLimitError if a run may not start. Counts nothing."""
    if used_this_visit >= MAX_ANALYSES_PER_VISIT:
        raise UsageLimitError(f"You have used your {MAX_ANALYSES_PER_VISIT} checks for this visit.")
    with _runs_lock:
        if _today() >= MAX_ANALYSES_PER_DAY:
            raise UsageLimitError(DAY_LIMIT_MESSAGE)


def start_analysis(used_this_visit=0):
    """Count one run, or raise UsageLimitError if it may not start.

    Call it right before the run. A run that fails later still counts, because
    its model calls were already made.
    """
    if used_this_visit >= MAX_ANALYSES_PER_VISIT:
        raise UsageLimitError(f"You have used your {MAX_ANALYSES_PER_VISIT} checks for this visit.")

    # checking and adding must be one step, or two people could both take the last run.
    with _runs_lock:
        if _today() >= MAX_ANALYSES_PER_DAY:
            raise UsageLimitError(DAY_LIMIT_MESSAGE)
        _runs["started"] += 1


def count_type_call(used_this_visit=0):
    """The new count of type calls in this visit, or raise UsageLimitError when there are none left."""
    if used_this_visit >= MAX_TYPE_CALLS_PER_VISIT:
        raise UsageLimitError(
            f"ClauseGuard has looked for the type {MAX_TYPE_CALLS_PER_VISIT} times in this visit, and that is the most "
            "it can do. Choose the kind of document above, then click Check my document.")
    return used_this_visit + 1


def validate_document(text, most_chars=MAX_DOCUMENT_CHARS):
    if not text or len(text.strip()) < MIN_DOCUMENT_CHARS:
        raise DocumentValidationError("This text is empty or too short to check.")

    if len(text) > most_chars:
        raise DocumentValidationError(
            f"This document is too long. It has {len(text):,} characters, "
            f"and ClauseGuard can read up to {most_chars:,}."
        )


def _count(words, text):
    # whole words only, so "parent" is not "rent". not \b, because that would miss
    # the word in "Tenant______", as on a blank form.
    return len(re.findall(rf"(?<![^\W_])(?:{words})(?![^\W_])", text, re.IGNORECASE))


def looks_like_a_lease(text):
    """A simple word count, no AI. True when at least 3 of the 10 groups appear."""
    return sum(_count(words, text) > 0 for words in LEASE_WORDS) >= MIN_LEASE_WORDS


def is_a_lease(text):
    """The same, and a landlord or a tenant is named at least twice in all. The terms of an app can
    rent, sublet and vacate, but they have neither. Only a guess, for when the AI cannot be asked:
    home insurance and mortgages can have all these words too."""
    landlord, tenant = LEASE_WORDS[:2]
    return looks_like_a_lease(text) and _count(f"{landlord}|{tenant}", text) >= MIN_PARTY_WORDS


def check_call_budget(categories):
    if len(categories) > MAX_CATEGORIES:
        raise CallBudgetError(
            f"Planner produced {len(categories)} categories, over the {MAX_CATEGORIES} limit. "
            "Refusing to run - this would mean too many real API calls for one document."
        )


if __name__ == "__main__":
    # quick manual checks - both should raise, proving the guardrails actually work
    try:
        validate_document("")
    except DocumentValidationError as e:
        print(f"empty doc correctly rejected: {e}")

    try:
        validate_document("x" * 60_000)
    except DocumentValidationError as e:
        print(f"oversized doc correctly rejected: {e}")

    try:
        check_call_budget([f"category {i}" for i in range(20)])
    except CallBudgetError as e:
        print(f"too many categories correctly rejected: {e}")

    # and a normal case that should NOT raise
    validate_document("A real lease document with enough content to actually analyze." * 5)
    check_call_budget(["category 1", "category 2"])
    print("normal-sized inputs correctly passed through")
