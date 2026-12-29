# score_labels.py
# Which prompt gives the warnings that I want, g2 (today) or g3 (with my guide)? The rule is in accuracy_rules.md,
# "The normal customer is the judge", and it was written before I answered.
#   python evaluation/score_labels.py FILE     # the file that I downloaded from the page of label_page.py. free
# It uses saved answers only and calls no model. The report has only counts and ids.

import argparse
import os
import sys
from collections import Counter
from datetime import date
from fractions import Fraction
from unittest.mock import patch

if __name__ == "__main__":  # it needs no key, so .env is not read
    os.environ["PYTHON_DOTENV_DISABLED"] = "1"

import guide_in_main as gm
import label_page as lp
from relabel import Problem

ec, jf, jp, pr = lp.ec, lp.jf, lp.jp, lp.pr
NAME, POINTS = "score_labels_1", 5
ALLOWED = (jf.YES, jf.NO, jf.UNSURE)


def flags_of(rows):
    """{prompt: the paragraphs it flags}, from the saved answers."""
    state, report = lp.read(ec.LOCAL / f"{gm.NAME}_answers.json"), lp.read(ec.REPORTS / f"{gm.NAME}.json")
    g3 = {f"{name} {i}": answer[0] for name, d in state["rated"][pr.MODEL].items() for i, answer in d["rows"].items()}
    if state["fingerprint"] != report["fingerprint"] or set(g3) != {r["key"] for r in rows}:
        raise Problem("The saved answers of g3 do not fit their report or the paragraphs.")
    return {"g2": {r["key"] for r in rows if r["label"] == "concerning"}, "g3": {k for k, label in g3.items() if label == "concerning"}}


def weights(practice, rows, first):
    """{paragraph with an answer: (how many of the 266 it stands for, how many of the whole documents)}"""
    others = [r for r in rows if not r["marked"]]
    rated = Counter(r["document"] for r in others)
    marked = Counter(r["document"] for r in rows if r["marked"])
    everything = {d["name"]: len(d["paragraphs"]) - marked[d["name"]] for d in practice}
    # I was asked about 50 of the 60 with a flag of g2, and about 20 of the 73 without one
    group = Counter(r["label"] == "concerning" for r in others)
    asked = Counter(r["label"] == "concerning" for r in others if r["key"] in first)
    out = {r["key"]: (Fraction(1), Fraction(1)) for r in rows if r["marked"]}
    for r in others:
        if r["key"] in first:
            weight = Fraction(group[r["label"] == "concerning"], asked[r["label"] == "concerning"])
            out[r["key"]] = weight, weight * Fraction(everything[r["document"]], rated[r["document"]])
    return out


def score(flags, labels, weight, which=0):
    """(caught, wanted) in percent and exact. weight: of weights(), and which of its two numbers."""
    def total(some):
        return sum(weight[k][which] for k in some)

    want = {k for k, said in labels.items() if said == jf.YES}
    clear = {k for k, said in labels.items() if said != jf.UNSURE} & flags
    if not want or not clear:
        raise Problem("There is no warning that I want, or no flag that I judged, so nothing can be counted.")
    return 100 * total(want & flags) / total(want), 100 * total(want & flags) / total(clear)


def g3_wins(g2, g3):
    return g2[0] - g3[0] <= POINTS and g3[1] - g2[1] >= POINTS


def counts(flags, labels):
    found = Counter((k in flags, said) for k, said in labels.items())
    return {words: {said: found[flagged, said] for said in ALLOWED} for flagged, words in ((True, "flagged"), (False, "not_flagged"))}


def check(file):
    practice = pr.load()
    rows, key = pr.rated_rows(practice), lp.read(lp.key_path())["items"]
    said = {key[code]["key"]: answer for code, (answer, _) in jp.read_answers(file, lp.PAGE, key, ALLOWED).items()}
    if len(said) < len(key):
        raise Problem(f"The file has {len(said)} of {len(key)} answers. Answer all of them first, so nothing was counted.")
    with patch.object(jp, "read_answers", gm.three.read_changed):  # with the 4 that I changed on December 28
        first = gm.sl.my_answers()
    marked = {r["key"] for r in rows if r["marked"]}
    if not marked <= set(said) or len(first) != jf.FLAGGED + jf.QUIET:
        raise Problem("The answers are not about all the paragraphs of this test.")
    labels, weight, flags = first | {k: said[k] for k in marked}, weights(practice, rows, first), flags_of(rows)
    twice = Counter((first[k], said[k]) for k in said if k not in marked)
    exact = {name: score(some, labels, weight) for name, some in flags.items()}
    whole = {name: score(some, labels, weight, 1) for name, some in flags.items()}
    report = {
        "check": "the normal customer is the judge: g2 or g3", "date": date.today().isoformat(), "page": lp.PAGE,
        "rule": f"g3 wins only if it catches at most {POINTS} points fewer and at least {POINTS} points more of its warnings are wanted.",
        "winner": "g3" if g3_wins(exact["g2"], exact["g3"]) else "g2",
        "results": {name: {"caught_percent": round(float(exact[name][0]), 1), "wanted_percent": round(float(exact[name][1]), 1),
                           "whole_documents_only_to_learn": [round(float(n), 1) for n in whole[name]],
                           "marked": counts(flags[name], {k: labels[k] for k in marked}),
                           "others": counts(flags[name], first)} for name in flags},
        "cannot_tell": {"marked": sum(labels[k] == jf.UNSURE for k in marked), "others": list(first.values()).count(jf.UNSURE)},
        "same_answer_again": {"same": sum(n for (a, b), n in twice.items() if a == b), "of": twice.total(),
                              "changed": {f"{a}, then {b}": n for (a, b), n in sorted(twice.items()) if a != b}},
        "cost_usd": 0}
    ec.ft.write(ec.REPORTS / f"{NAME}.json", report)
    return show(report)


def show(r):
    print(f"{'':18}{'caught, of the warnings I want':>32}{'wanted, of its warnings':>26}{'whole documents, an estimate':>32}")
    for words, name in (("g2, today", "g2"), ("g3, my guide", "g3")):
        one = r["results"][name]
        caught, wanted = one["whole_documents_only_to_learn"]
        print(f"{words:18}{one['caught_percent']:>31}%{one['wanted_percent']:>25}%{f'{caught}% and {wanted}%':>32}")
    same, unsure = r["same_answer_again"], r["cannot_tell"]
    print(f"\n{r['rule']}\nTHE WINNER: {r['winner']}. It is not published before a test on new documents.\n\n"
          f"I can't tell, left out: {unsure['marked']} marked and {unsure['others']} others\n"
          f"the same answer the second time: {same['same']} of {same['of']}{''.join(f', {words}: {n}' for words, n in same['changed'].items())}\n"
          f"Saved in evaluation/reports/{NAME}.json.")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("file", metavar="FILE", help="the answers that I downloaded")
    try:
        return check(**vars(parser.parse_args(argv)))
    except Problem as e:
        return print(e) or 1


if __name__ == "__main__":
    sys.exit(main())
