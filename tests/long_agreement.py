# A made-up agreement of 90 paragraphs, about as long as the terms of a big company,
# and the ratings a fake model gives it: 55 concerning, as in a real run on real terms.
#
# Used by test_long_report.py. No models, no network.

import json
import random

PARTS = ("Your Account", "Buying Things", "Subscriptions", "Refunds", "Your Content", "Our Content", "Devices",
         "Family Sharing", "Privacy", "Closing Accounts", "Our Responsibility", "Disputes", "Changes", "Other Services",
         "General Rules")
WORDS = ("account service payment content device family member price renewal notice store order card licence store "
         "download data support region credit gift balance offer trial period provider partner claim").split()
HARMS = ("essential", "open_cost", "right", "they_decide", "fixed_cost")


def _sentence(dice):
    return ("You accept that " + " ".join(dice.choices(WORDS, k=12)) + ". ")


def long_agreement(parts=15, each=6):
    """Numbered 1.1 to 15.6, about 430 characters in every paragraph."""
    dice = random.Random(3)
    return "\n\n".join(
        f"{p}. {PARTS[(p - 1) % len(PARTS)]}\n\n" + "\n\n".join(
            f"{p}.{n} Rule {p}x{n} is about the {dice.choice(WORDS)}. " + "".join(_sentence(dice) for _ in range(4)).strip()
            for n in range(1, each + 1))
        for p in range(1, parts + 1))


def long_rows(ids, total=90, concerning=55, first=18):
    """What the fake model says about these pieces. Which ones are concerning does not
    depend on how they are sent."""
    order = random.Random(5).sample(range(1, total + 1), total)
    bad = {f"piece {n}": place for place, n in enumerate(order[:concerning])}
    out = []
    for i in ids:
        row = {"id": i, "label": "neutral", "harm": None, "first": None, "common": "It is common.",
               "reason": f"The note on {i.replace('piece', 'part')} says how the service works and what you can expect."}
        if i in bad:
            row.update(label="concerning", harm=HARMS[bad[i] % 5], first=bad[i] < first,
                       reason=f"The note on {i.replace('piece', 'part')} says you could lose money or access here, "
                              "and you would have little time to do something about it.")
        out.append(row)
    return json.dumps(out)
