# Sorts the concerning paragraphs of an agreement that is not a lease: watch out, or good to know.
#
# The AI that rates sees five paragraphs at a time, so it cannot compare the whole
# document. One last call gets the full text of all the concerning ones together, gives
# each one a level, and puts the ones to watch out for in order, the worst first.
#
# It returns ids and levels only, and the code checks them. So whatever it answers, no new
# text and no paragraph that does not exist can get into the report. Only a clear "good to
# know" makes a paragraph good to know. All the others are watch out: when the AI leaves one
# out, says something else, or the call fails.

from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage

from llm import ask_once, error_name
from parsing import extract_json
from raters import _piece_context, _plain, _plain_id, concerning_worst_first

PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "system_prompts" / "read_first_v2.txt"
GOOD_TO_KNOW = "good_to_know"

# room for the thinking too. tokens that are not used cost nothing.
MOST_TOKENS = 24_000
MOST_SECONDS = 90


def load_rules(document_type):
    """The type is one from our own list in document_types.py, never words from the document."""
    text = PROMPT_PATH.read_text(encoding="utf-8")
    return text.replace("{document_type}", document_type.name).replace("{person}", document_type.person)


def _as_input(concerning, pieces):
    by_id = {p.id: p for p in pieces}

    def one(r):
        parts = {"context": _piece_context(by_id[r.id], {r.id}, by_id), "paragraph": r.text, "summary": r.reason}
        inside = "\n".join(f"<{tag}>\n{_plain(text)}\n</{tag}>" for tag, text in parts.items() if text)
        return f'<concern id="{r.id}">\n{inside}\n</concern>'

    return "\n\n".join(one(r) for r in concerning)


def messages_for(concerning, pieces, document_type):
    return [SystemMessage(load_rules(document_type)), HumanMessage(_as_input(concerning, pieces))]


def by_rule(ratings):
    """Without the AI all of them are watch out, worst harm first."""
    return [r.id for r in concerning_worst_first(ratings)]


def read_levels(reply, concerning):
    """The ids to watch out for, in order. Raises ValueError when the reply has no id that can be used."""
    real = {_plain_id(r.id): r.id for r in concerning}
    rows = extract_json(reply, "levels")["levels"]
    watch, good = [], []
    for row in rows if isinstance(rows, list) else []:
        found = real.get(_plain_id(row["id"])) if isinstance(row, dict) and isinstance(row.get("id"), str) else None
        if found:
            (good if str(row.get("level")).strip().lower() == GOOD_TO_KNOW else watch).append(found)
    if not watch and not good:
        raise ValueError("no id that can be used")
    # one with both levels is in watch already, and one that was left out goes to its end
    return list(dict.fromkeys(watch + [i for i in by_rule(concerning) if i not in good]))


def sort_flags(ratings, pieces, document_type):
    """(the ids to watch out for, in order, and whether the AI call failed). Every other
    concerning one is good to know. ratings are from rate_agreement()."""
    concerning = [r for r in ratings if r.label == "concerning"]
    if not concerning:
        return [], False
    try:
        reply = ask_once(messages_for(concerning, pieces, document_type), "sort flags", MOST_TOKENS, MOST_SECONDS, len(concerning))
        return read_levels(reply, concerning), False
    except Exception as e:
        print(f"  [the flags were not sorted by the AI: {error_name(e)}]", flush=True)
        return by_rule(ratings), True
