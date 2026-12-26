# practice_results.py
# The 9 practice documents of expert_check.py, saved together with the answers of the app.
#
# usage, from anywhere:
#   python evaluation/practice_results.py     # makes the file, checks it, and shows the counts. free
#
# The two practice rounds saved ids and labels, and the text was made again by the splitter
# every time. So when the splitter changes, a saved answer can land on another paragraph.
# This happened: commit 6f54f5e changed how Dropbox is cut, after the first round had run.
# So the file is made with the splitter of commit 09eff09, the one of both rounds. It is read
# from git, and the splitter of the app is not used.
#
# judge_flags.py and explanation_check.py read only this file. It holds the documents, so it
# stays in data/processed/, which git ignores.
#
# It never reads one of the exam documents.

import json
import subprocess
import sys
import types

import expert_check as ec
from relabel import Problem

COMMIT = "09eff09"
SPLITTER = "src/rag/agreement_splitter.py"
MODEL = "google/gemini-3.8-flash"
ROUNDS = {"practice": "c6c8e94c874f", "second": "e88f11a13f20"}  # {name: fingerprint}
COUNTS = {"marked": 133, "marked_flagged": 121, "others": 133, "others_flagged": 60}
FILE = "practice_with_text.json"


def path():
    return ec.LOCAL / FILE


def old_splitter():
    """read_agreement() as it was in COMMIT."""
    try:
        code = subprocess.run(["git", "show", f"{COMMIT}:{SPLITTER}"], cwd=ec.cr.ROOT, capture_output=True,
                              text=True, encoding="utf-8", check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        raise Problem(f"The splitter of commit {COMMIT} could not be read from git.") from None
    module = types.ModuleType("agreement_splitter_then")
    exec(compile(code, f"{COMMIT}:{SPLITTER}", "exec"), module.__dict__)
    return module.read_agreement


def read_rounds():
    """[(name of the round, its documents, the saved answers)], as they were when they ran."""
    now, ec.read_agreement = ec.read_agreement, old_splitter()
    try:
        rounds = []
        for name, wanted in ROUNDS.items():
            documents = ec.documents_for(name)
            found = ec.fingerprint(documents)
            if found != wanted:
                raise Problem(f"The fingerprint of the {name} round is {found}, not {wanted}. Nothing was saved.")
            saved = ec.LOCAL / f"{ec.version_of(name, wanted)}.json"
            if not saved.exists():
                raise Problem(f"The answers of the {name} round are not there: {saved.name}.")
            state = json.loads(saved.read_text(encoding="utf-8"))
            if state["fingerprint"] != wanted:
                raise Problem(f"The answers in {saved.name} belong to another run. Nothing was saved.")
            rounds.append((name, documents, state["rated"][MODEL]))
        return rounds
    finally:
        ec.read_agreement = now


def contexts(pieces, groups):
    """{id: the context that is sent with it}, when these groups are the calls."""
    by_id = {p.id: p for p in pieces}
    return {p.id: ec.raters._piece_context(p, {q.id for q in group}, by_id) for group in groups for p in group}


def lead_in(piece, by_id):
    """The sentence that leads into this paragraph, or nothing."""
    return ec.raters._lead_in(by_id[piece.parent]) if piece.parent else ""


def one_document(document, rows):
    """Every paragraph in order. "context" is what the app sends when it reads the whole
    document. "context_then" is what was sent when the saved answer was given, because the
    rounds only asked about the paragraphs that were picked."""
    pieces, picked = document.pieces, document.picked()
    if set(rows) != {p.id for p in picked}:
        raise Problem(f"The answers about {document.name} do not fit its paragraphs. Nothing was saved.")
    by_id = {p.id: p for p in pieces}
    now = contexts(pieces, ec.raters.in_groups(pieces, ec.WAY))
    then = contexts(pieces, ec.raters.in_groups(picked, ec.WAY))
    out = []
    for p in pieces:
        row = {"id": p.id, "text": p.text, "number": p.number, "heading": p.heading, "lead_in": lead_in(p, by_id),
               "context": now[p.id]}
        if p.id in rows:
            label, harm, reason = rows[p.id]
            row["rated"] = {"marked": p.id in document.unfair, "types": document.unfair.get(p.id, {}),
                            "label": label, "harm": harm, "reason": reason, "first": None, "context_then": then[p.id]}
        out.append(row)
    return out


def count(documents):
    rated = [p["rated"] for d in documents for p in d["paragraphs"] if "rated" in p]
    marked = [r for r in rated if r["marked"]]
    others = [r for r in rated if not r["marked"]]
    return {"marked": len(marked), "marked_flagged": sum(r["label"] == "concerning" for r in marked),
            "others": len(others), "others_flagged": sum(r["label"] == "concerning" for r in others)}


def check_counts(documents):
    if (found := count(documents)) != COUNTS:
        raise Problem(f"The counts are {found}, and they must be {COUNTS}.")


def make():
    documents = [{"name": d.name, "round": name, "paragraphs": one_document(d, answers[d.name]["rows"])}
                 for name, documents, answers in read_rounds() for d in documents]
    check_counts(documents)
    content = {
        "about": "The 9 practice documents with the saved answers of the app. Not for git: it holds the documents.",
        "splitter": f"{SPLITTER} of commit {COMMIT}, the one that both rounds ran with. It is not the splitter of the app now.",
        "model": MODEL, "prompt": ec.raters.AGREEMENT_RULES_PATH.name, "fingerprints": ROUNDS,
        "first": 'The rounds did not save "first", so it is empty (null) for every paragraph.',
        "counts": COUNTS, "documents": documents}
    ec.ft.write(path(), content)
    return content


def load():
    """[{"name", "round", "paragraphs"}] from the file, and never from a splitter."""
    if not path().exists():
        raise Problem(f"{FILE} is not there. Make it first: python evaluation/practice_results.py")
    documents = json.loads(path().read_text(encoding="utf-8"))["documents"]
    check_counts(documents)
    return documents


def rated_rows(documents=None):
    """Every rated paragraph as one dict, with "key", like "Uber piece 8"."""
    return [{"key": f"{d['name']} {p['id']}", "document": d["name"], **{k: v for k, v in p.items() if k != "rated"}, **p["rated"]}
            for d in (load() if documents is None else documents) for p in d["paragraphs"] if "rated" in p]


def draw(rows, count, dice):
    """This many rows by chance, with at least one from every document that has any."""
    names = sorted({r["document"] for r in rows})
    if count < len(names) or count > len(rows):
        raise Problem(f"{count} paragraphs can not be picked from {len(rows)} in {len(names)} documents.")
    first = [dice.choice([r for r in rows if r["document"] == name]) for name in names]
    rest = [r for r in rows if r not in first]
    return first + dice.sample(rest, count - len(first))


def main():
    try:
        content = make()
    except Problem as e:
        print(e)
        return 1
    for d in content["documents"]:
        print(f"{d['name']:14}{len(d['paragraphs']):>5} paragraphs, {sum('rated' in p for p in d['paragraphs']):>3} with an answer")
    c = content["counts"]
    print(f"\nmarked by the experts: {c['marked']}, flagged {c['marked_flagged']}\nothers: {c['others']}, flagged {c['others_flagged']}"
          f"\n{content['first']}\nSaved in data/processed/claudette/{FILE}, which git ignores.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
