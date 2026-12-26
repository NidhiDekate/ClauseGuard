# exam_lock.py
# The 10 documents of the last exam, and the lock on them.
#
# usage, from anywhere:
#   python evaluation/exam_lock.py     # makes the list, one time. it reads names, never a text
#
# An exam is only honest when nobody has seen it, and the first exam has been used. So 10 of
# the documents that nobody used are locked before the accuracy work starts. Every reader of
# the corpus in this project goes through expert_check.corpus(), which stops with an error
# when one of the 10 is read.
#
# The last exam does not exist yet, so there is no way to open the lock. The one who writes
# that exam has to add it here, where it can be seen in git.

import json
import random
import sys
from pathlib import Path

from relabel import Problem

PATH = Path(__file__).resolve().parent / "datasets" / "final_exam_documents.json"
SEED, COUNT = 2027, 10
# not new. the prompts were made with clauses from the first two, and reports about the terms
# of the last two were read and learned from
NOT_NEW = {"Facebook", "Spotify", "Airbnb", "Apple"}


def split(names, used):
    """(the 10 for the last exam, all the others that were not used in practice or in an exam)"""
    free = sorted(set(names) - set(used))
    exam = random.Random(SEED).sample([n for n in free if n not in NOT_NEW], COUNT)
    return sorted(exam), [n for n in free if n not in exam]


def locked():
    """The 10 names. Without the list nothing can be read, or losing the file would open the lock."""
    try:
        lists = json.loads(PATH.read_text(encoding="utf-8"))
        exam, others = lists["final_exam"], lists["examples_and_training"]
    except (OSError, ValueError, KeyError, TypeError):
        raise Problem(f"{PATH.name} is missing or broken, so it is not known which documents are locked. "
                      "Nothing was read.") from None
    if (exam, others) != split([*exam, *others], ()):
        raise Problem(f"The 10 names in {PATH.name} are not the ones of the seed {SEED}. Nothing was read.")
    return set(exam)


def stop_if_locked(name):
    """name is a document, or its path in the corpus."""
    if Path(name).stem.casefold() in {n.casefold() for n in locked()}:
        raise Problem(f"{Path(name).stem} is locked for the last exam. Nobody reads it before that exam.")


def main():
    import expert_check as ec
    try:
        if PATH.exists():
            print(f"{PATH.name} is already there, and it is made only one time. Locked: {', '.join(sorted(locked()))}")
            return 1
        names = ec.document_names()
        used = [n for part in (*ec.choose(names), ec.choose_second(names)) for n in part]
        exam, others = split(names, used)
        ec.ft.write(PATH, {
            "about": "The documents of the CLAUDETTE corpus that were not used in practice or in the first exam. Only names. "
                     "Nobody reads one of the 10 before the last exam, and evaluation/exam_lock.py stops the code from doing it.",
            "seed": SEED, "new_documents": len(set(exam + others) - NOT_NEW), "final_exam": exam,
            "examples_and_training": others, "not_new": sorted(NOT_NEW & set(names)),
            "not_new_because": "The prompts were made with clauses from Facebook and Spotify. Reports about the terms of Airbnb "
                               "were read and learned from."})
        print(json.dumps(json.loads(PATH.read_text(encoding="utf-8")), indent=1))
        return 0
    except Problem as e:
        print(e)
        return 1


if __name__ == "__main__":
    sys.exit(main())
