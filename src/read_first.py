# Which of the concerning paragraphs to read first, in an agreement that is not a lease.
#
# The AI that rates sees five paragraphs at a time, so it cannot compare the whole
# document: on the terms of Apple it said "read this first" 37 times. One last call gets
# all the concerning ones together, and picks.
#
# It returns ids only, and the code checks them. So whatever it answers, no new text and
# no paragraph that does not exist can get into the report. What it does not pick is not
# lost either: report_words.py puts every other concerning one in "Also worth knowing".

from pathlib import Path
from typing import NamedTuple

from langchain_core.messages import HumanMessage, SystemMessage

from llm import ask_once, error_name
from parsing import extract_json
from raters import _plain, _plain_id, concerning_worst_first

PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "system_prompts" / "read_first_v1.txt"

MOST = 12  # to read first. with this many concerning ones or fewer, there is no call: by_rule() decides

# room for the thinking too. tokens that are not used cost nothing.
MOST_TOKENS = 12_000
MOST_SECONDS = 60


class Pick(NamedTuple):
    id: str
    same: tuple = ()  # ids of others that say the same


def load_rules(document_type):
    """The type is one from our own list in document_types.py, never words from the document."""
    text = PROMPT_PATH.read_text(encoding="utf-8").replace("{most}", str(MOST))
    return text.replace("{document_type}", document_type.name).replace("{person}", document_type.person)


def _as_input(concerning, pieces):
    headings = {p.id: p.heading for p in pieces}

    def line(name, value, without):
        return f"{name}: {_plain(' '.join((value or without).split()))}"

    return "\n\n".join(
        f'<concern id="{r.id}">\n' + "\n".join((
            line("heading", headings.get(r.id), "none"), line("harm", r.harm, "not known"),
            line("reason", r.reason, "none given"))) + "\n</concern>" for r in concerning)


def _checked(rows, concerning):
    """The picks that can be used: only real ids, none twice, 12 at most."""
    real = {_plain_id(r.id): r.id for r in concerning}

    def known(values):
        found = [real.get(_plain_id(v)) for v in values if isinstance(v, str)] if isinstance(values, list) else []
        return [i for i in dict.fromkeys(found) if i]

    rows = [row for row in rows if isinstance(row, dict)] if isinstance(rows, list) else []
    chosen = known([row.get("id") for row in rows])[:MOST]
    picks, used = [], set(chosen)  # a chosen one stays chosen, also when another one calls it the same
    for i in chosen:
        row = next(row for row in rows if known([row.get("id")]) == [i])
        same = [s for s in known(row.get("same")) if s not in used]
        used.update(same)
        picks.append(Pick(i, tuple(same)))
    return picks


def by_rule(ratings):
    """The picks without this call: the ones that prompt g2 called "first", worst harm first.
    Only a clear "no" can wait. When all of them can wait, there is still something to read
    first: the worst one, or the worst 12 when there are more than 12."""
    concerning = concerning_worst_first(ratings)
    first = [r for r in concerning if r.first is not False]
    if not first:
        first = concerning if len(concerning) > MOST else concerning[:1]
    return [Pick(r.id) for r in first[:MOST]]


def pick_first(ratings, pieces, document_type):
    """(what to read first, in order, as Picks, whether the rule chose because the AI call failed).
    ratings are from rate_agreement()."""
    concerning = [r for r in ratings if r.label == "concerning"]
    if len(concerning) > MOST:
        try:
            reply = ask_once([SystemMessage(load_rules(document_type)), HumanMessage(_as_input(concerning, pieces))],
                             "read first", MOST_TOKENS, MOST_SECONDS, len(concerning))
            if picks := _checked(extract_json(reply, "first")["first"], concerning):
                return picks, False
            why = "no id that can be used"
        except Exception as e:
            why = error_name(e)
        print(f"  [what to read first was not chosen by the AI: {why}]", flush=True)
    return by_rule(ratings), len(concerning) > MOST
