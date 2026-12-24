# The topics a lease is checked for. Kept apart from the rules (the prompt) and
# from the report wording, so another kind of reader could get other topics.
#
# The API and frontend/app.py still use the copy in src/agents/graph.py. A test
# keeps the two the same until the new version replaces it.

import re

TOPICS = (
    "late fees and rent payment terms",
    "early termination and lease-breaking fees",
    "security deposit terms",
    "landlord right of entry and notice period",
    "guest and occupancy restrictions",
    "maintenance and repair responsibilities",
    "liability and indemnification",
    "automatic renewal and rent increases",
)
OTHER = "other"

# The words that mean a lease may say something about a topic. Each one is matched
# from the start of a word, so "repair" also finds "repairs". They are broad on
# purpose. A word too many only means we stay silent about a topic. A word too few
# means we say "we did not find anything" about something that is there.
_WORDS = {
    TOPICS[0]: r"rent\b|late (?:fee|charge|payment)|grace period",
    TOPICS[1]: r"terminat|cancel|early|break(?:ing)? (?:the|this) lease|surrender|abandon",
    TOPICS[2]: r"deposit",
    # not "entered into". and in the FTC lease, "will inspect" is after moving out and
    # "access to areas" is about a pet, so those are not the landlord coming in either
    TOPICS[3]: r"enter(?:s|ing)?\b(?! into)|entry|access to (?:the|your)\b|(?:may|to) inspect|inspections?\b",
    TOPICS[4]: r"guest|visitor|occupan|occupied|occupy|overnight|roommate|sublet|sublease",
    TOPICS[5]: r"repair|maint",
    TOPICS[6]: r"liab|indemn|(?:hold|held|save) harmless|responsib|negligen",
    TOPICS[7]: r"renew|month to month|increas",
}


def is_mentioned(topic, lease_text):
    """A simple word search. True when the lease has any word about this topic."""
    # month-to-month, and a phrase that runs over the end of a line, are the same words
    flat = " ".join(re.sub(r"[-\u2010-\u2015]", " ", lease_text).split())
    return bool(re.search(rf"\b(?:{_WORDS[topic]})", flat, re.IGNORECASE))
