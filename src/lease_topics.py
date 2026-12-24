# The topics a lease is checked for. Kept apart from the rules (the prompt) and
# from the report wording, so another kind of reader could get other topics.
#
# The live app still has its own copy in src/agents/graph.py. A test keeps the two
# the same until the new version replaces it.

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
