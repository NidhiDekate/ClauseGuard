# judge_page.py
# The page on which a person judges paragraphs one at a time, and the file with answers that
# comes back. Used by judge_flags.py and explanation_check.py.
#
# One file that needs no internet. It holds only what the person may see, under ids that say
# nothing. The list that says what each id is stays in data/processed/, which git ignores.

import csv
import html
import json
import re
from pathlib import Path

from relabel import Problem

TEMPLATE = Path(__file__).with_name("judge_page.html")
FOLDER = Path.home() / "Downloads" / "clauseguard_judge"
COLUMNS = ["page", "id", "answer", "note"]
FROM = "From the terms of a website or an app"
_LETTERS, _SIGNS = "bcdfghjkmnpqrstvwxz", "bcdfghjkmnpqrstvwxz23456789"


def codes(count, dice):
    """Ids that say nothing about what they stand for."""
    found = {}
    while len(found) < count:
        found[dice.choice(_LETTERS) + "".join(dice.choices(_SIGNS, k=4))] = True
    return list(found)


def heading_to_show(text, heading):
    """The heading of the section, when the paragraph does not start with it already."""
    top = [line.strip() for line in text.split("\n") if line.strip()][:5]
    own = [re.sub(r"^(?:\(?[\dA-Za-z]{1,4}(?:\.\d+)*[.):]?\s+)", "", line) for line in top]
    return "" if any(line.casefold().startswith(heading.casefold()) for line in top + own) else heading


def make_page(path, data):
    """data: page (the name of this set of questions), title, file, intro, question, from,
    answers [{value, text, more}] and items [{id, heading, lead, text, reason}]."""
    # "<" as a code, so that no text can end the script it is in
    inside = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    text = TEMPLATE.read_text(encoding="utf-8").replace("__TITLE__", html.escape(data["title"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.replace("__DATA__", inside), encoding="utf-8")


def read_answers(path, page, ids, allowed):
    """{id: (answer, note)} from a downloaded file. The answers that are not there were not given."""
    path = Path(path).expanduser()
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as e:
        raise Problem(f"{path.name} could not be read ({type(e).__name__}).") from None
    first = text.split("\n", 1)[0]
    # a spreadsheet can save it with other marks between the cells
    rows = list(csv.DictReader(text.splitlines(keepends=True), delimiter=";" if first.count(";") > first.count(",") else ","))
    if not rows or not set(COLUMNS) <= set(rows[0]):
        raise Problem(f"{path.name} is empty or is not a file of this page.")
    out = {}
    for row in rows:
        if row["page"] != page or row["id"] not in ids:
            raise Problem(f"{path.name} belongs to another page, or to an older version of it.")
        if row["id"] in out:
            raise Problem(f"{path.name} has two rows for {row['id']}.")
        answer = (row["answer"] or "").strip()
        if answer and answer not in allowed:
            raise Problem(f"{path.name} has an answer that does not exist, for {row['id']}.")
        out[row["id"]] = (answer, row["note"] or "")
    return {i: said for i, said in out.items() if said[0]}
