# second_look_2.py
# Idea B of accuracy_rules.md, try 2 of 3. Two things differ from try 1 (second_look.py): a flag
# that Legal-BERT also finds unfair stays without a call, and every example is one of my own answers.
#
#   python evaluation/second_look_2.py                        # both plans and their cost. free
#   python evaluation/second_look_2.py --examples --most 1    # A: rates new paragraphs, makes warn_me_2.html
#   python evaluation/second_look_2.py --run --most 2         # B: try 2, with both files of my answers
#
# The same command goes on after a stop. A takes 120 paragraphs that the experts did not mark, from the
# 26 training documents. The page has up to 60 of the ones Gemini flags, and it does not say why.
# The texts and answers stay in data/processed/. The report has only counts and ids.

import argparse
import os
import random
import sys
from contextlib import nullcontext
from pathlib import Path

PAYS = any(word.startswith("--most") for word in sys.argv[1:])
if __name__ == "__main__" and not PAYS:  # the plan needs no key, so .env is not read
    os.environ["PYTHON_DOTENV_DISABLED"] = "1"

import second_look as sl
from relabel import Problem

ec, ft, jf, lb, pr, raters = sl.ec, sl.ft, sl.jf, sl.lb, sl.pr, sl.raters

# set before any result was seen
NAME, PAGE, FILE = "second_look_2", "warn_me_2", "warn_me_answers_2"
SEED, DRAWN, SHOWN = 2030, 120, 60
MOST = 1.0  # dollars for A, for all starts together. the one for B is in second_look.py
EACH = 0.0029  # dollars, measured: one paragraph in expert_check --second, and about one call of try 1
DOWNLOADS = Path.home() / "Downloads"


def draw():
    """The documents, each with only its drawn paragraphs as the ones to rate."""
    train, aside, _ = lb.read_training(pr.load())  # without copies of a practice paragraph
    ids = {}
    for r in pr.draw([r for r in train + aside if not r["marked"]], DRAWN, random.Random(SEED)):
        ids.setdefault(r["document"], []).append(r["key"].removeprefix(r["document"] + " "))
    return [ec.read_document(name)._replace(unfair={}, others=ids[name]) for name in sorted(ids)]


def key_path():
    return ec.LOCAL / f"{PAGE}_key.json"


def make_page(documents, rated):
    flagged = [(d, p) for d in documents for p in d.picked() if rated[d.name]["rows"][p.id][0] == "concerning"]
    dice = random.Random(f"{SEED} page")
    order = dice.sample(flagged, min(SHOWN, len(flagged)))
    codes = jf.jp.codes(len(order), dice)
    path = jf.make_page(f"{PAGE}.html", PAGE, FILE, [
        {"id": code, "heading": jf.jp.heading_to_show(p.text, p.heading), "lead": pr.lead_in(p, {q.id: q for q in d.pieces}), "text": p.text}
        for code, (d, p) in zip(codes, order)])
    ft.write(key_path(), {"about": f"What each id of {PAGE}.html is.", "page": PAGE, "seed": SEED, "items": {
        code: {"key": f"{d.name} {p.id}", "document": d.name, "text": p.text} for code, (d, p) in zip(codes, order)}})
    print(f"\nGemini flagged {len(flagged)} of {DRAWN}, and {len(order)} are on the page: {path}\n"
          "Answer all of them, download the file, and leave it in Downloads. Then start B.")


def examples(run, most):
    """Command A."""
    if run and not (most and 0 < most <= MOST):
        raise Problem(f"--examples needs --most, the most it may cost in dollars, and not more than {MOST:g}.")
    documents, [model] = draw(), ec.read_models([pr.MODEL])
    mark, path = ec.fingerprint(documents), ec.LOCAL / f"{NAME}_new.json"
    with ec.only_one() if run else nullcontext():
        state = ec.load_state(path, mark)
        if state["fingerprint"] != mark:
            raise Problem("The paragraphs or the prompt of the app changed after A had started. Put them back to go on.")
        todo, spent = ec.missing(documents, state, model), state["spent_usd"] + state["open_usd"]
        rules, longest = raters.agreement_rules(ec.TERMS).text, 0
        groups = [(g, {p.id: p for p in d.pieces}) for d in todo for g in raters.in_groups(d.picked(), ec.WAY)]
        for g, by_id in groups:  # twice, because the app asks once more about a paragraph without an answer
            longest += 2 * ec.longest_cost(model, len(rules) + len(raters._as_input(g, by_id)), len(g))
        print(f"A, new examples: {DRAWN} paragraphs of {len(documents)} documents. {len(groups)} calls to do, with the prompt of the app.\n"
              f"already spent ${spent:.2f}. Expected now ${ec.measured_estimate(todo, EACH):.2f}.\n"
              f"highest possible ${min(spent + longest, most or MOST):.2f} in all. It stops before ${most or MOST:.2f}. "
              f"With only the longest replies, each asked twice, these calls would cost ${longest:.2f}.")
        if not run:
            return 0
        if todo:
            ec.run_missing(documents, [model], ec.Budget(state, most, path))
        if todo := ec.missing(documents, state, model):
            print(f"\nNot finished, so there is no page yet: {len(todo)} documents are missing. The same command goes on.")
            return 1
        make_page(documents, state["rated"][model.id])
    return 0


def new_answers():
    """My answers on the second page, as examples."""
    files, key = sorted(DOWNLOADS.glob(f"{FILE}_*.csv")), sl.read(key_path())["items"]
    if len(files) != 1:
        raise Problem(f"There must be one file {FILE}_... .csv in Downloads, and there are {len(files)}.")
    said = jf.jp.read_answers(files[0], PAGE, key, (jf.YES, jf.NO, jf.UNSURE))
    if len(said) < len(key):
        raise Problem(f"{files[0].name} has {len(said)} of {len(key)} answers. Answer all of them first.")
    return sl.my_examples(key.values(), {key[code]["key"]: answer for code, (answer, _) in said.items()})


def second_look(run, most):
    """Command B."""
    rows, said = pr.rated_rows(), sl.my_answers()
    scores, cutoff, added = sl.legal_bert(rows)
    flags = [r for r in rows if r["label"] == "concerning" or r["key"] in added]
    stay = [r["key"] for r in flags if scores[r["key"]] >= cutoff]
    known = sl.my_examples(rows, said)
    try:
        known += new_answers()
    except Problem as e:
        if run:
            raise
        print(f"(The plan of B has only the examples of my first file. {e})")
    count = {a: sum(k["answer"] == a for k in known) for a in (sl.WARN, sl.NORMAL)}
    print(f"B, try 2: {len(stay)} flags stay because of the score. Examples: {count[sl.WARN]} warn, {count[sl.NORMAL]} normal, all from my answers.")
    items = sl.add_examples([r for r in flags if r["key"] not in stay], known)
    return sl.look_again(NAME, "try 2 of 3", flags, added, said, items, run, most, EACH, stay_because_of_the_score=stay, examples=count)


def main(argv=None):
    parser = argparse.ArgumentParser()
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--examples", action="store_true", help="command A")
    which.add_argument("--run", action="store_true", help="command B")
    parser.add_argument("--most", type=float, metavar="DOLLARS")
    args = parser.parse_args(argv)
    try:
        if args.examples:
            return examples(True, args.most)
        if args.run:
            return second_look(True, args.most)
        examples(False, None)
        print()
        return second_look(False, None)
    except Problem as e:
        print(e)
        return 1


if __name__ == "__main__":
    sys.exit(main())
