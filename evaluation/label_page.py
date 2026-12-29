# label_page.py
# The page on which I say which warnings I want, with the checked explanation as the main text.
#   python evaluation/label_page.py                    # what is missing and the cost. free
#   python evaluation/label_page.py --run --most 2     # real calls, then the page. the same command goes on
# It has the 133 paragraphs that the experts marked, and 20 of the 70 others that I judged on the first page,
# to see if I answer the same way. The page does not say which is which. score_labels.py counts the answers.
# src/explanations.py writes the explanations. The 60 of better_explanations.py are used again: it has the same
# prompts and models. There is no page before all are finished: only flagged paragraphs have a saved
# explanation, so a page with gaps would show what the app said.
# The texts stay in data/processed/, which git ignores. The report has only counts, ids and the cost.

import argparse
import hashlib
import json
import os
import random
import sys
from contextlib import nullcontext
from datetime import date
from unittest.mock import patch

if __name__ == "__main__" and "--run" not in sys.argv:  # the plan needs no key, so .env is not read
    os.environ["PYTHON_DOTENV_DISABLED"] = "1"

import better_explanations as be
import explanations as ex
import judge_flags as jf
from relabel import Problem

ec, ft, jp, pr, x = be.ec, be.ft, jf.jp, be.pr, be.x

NAME, PAGE, FILE, SEED = "label_page_1", "warn_me_3", "warn_me_answers_3", 2032
AGAIN, MOST = 20, 2.0  # paragraphs that I judge a second time, and dollars for all starts together
START = "2026-12-26"  # the accuracy work started on this day, see accuracy_rules.md
NO_REPORT = "second_look_2_new.json"  # the only paid step of the accuracy work whose cost is in no report


def read(path):
    if not path.exists():
        raise Problem(f"{path.name} is not there.")
    return json.loads(path.read_text(encoding="utf-8"))


def key_path():
    return ec.LOCAL / f"{PAGE}_key.json"


def choose(rows):
    """The rows of the page, in its order."""
    dice, asked = random.Random(SEED), jf.places_of(jf.read_key())
    order = [r for r in rows if r["marked"]] + dice.sample([r for r in rows if r["key"] in asked], AGAIN)
    dice.shuffle(order)
    return order


def saved_explanations(rows):
    """{paragraph: its checked explanation, or None when both tries were not good}, from better_explanations.py"""
    state, base = read(ec.LOCAL / f"{be.NAME}_answers.json"), x.all_items(rows)[:x.COUNT]
    if (be.WRITER, be.WRITE, be.CHECKER, be.CHECK) != (ex.WRITER, ex.WRITE, ex.CHECKER, ex.CHECK):
        raise Problem("The saved explanations were made with other prompts or models than the ones of the app.")
    return {b["id"]: be.shown(state["judged"], b["id"]) for b in base if f"{b['id']} write 1" in state["judged"]}


class Purse:
    """The budget of this script, as src/explanations.py wants it. One for each paragraph, whose calls wait for each other."""

    def __init__(self, budget):
        self.budget, self.most = budget, 0

    def take(self, most):
        self.budget.reserve(most)
        self.most = most

    def give_back(self, left):
        self.budget.settle(self.most, self.most - left)


def explain(item, model, budget):
    """In the place of the ask() of explanation_check.py: one paragraph, with the two to four calls of the app."""
    purse = Purse(budget)
    try:
        return {"text": ex._explain(item["text"], item["context"], lambda *call: ex._ask(*call, purse, float("inf")))}
    except Exception as e:
        raise ft.NotSent(ec.cr.scrub(f"{type(e).__name__}: {e}")) from None


def spent_before():
    """Dollars for all the accuracy work without this page: (in the reports, in no report)"""
    reports = [json.loads(p.read_text(encoding="utf-8")) for p in ec.REPORTS.glob("*.json") if p.stem != NAME]
    costs = [r["cost_usd"] for r in reports if isinstance(r, dict) and r.get("date", "") >= START and "cost_usd" in r]
    return sum(c["all"] if isinstance(c, dict) else c for c in costs), read(ec.LOCAL / NO_REPORT)["spent_usd"]


def make_page(order, explanations):
    dice = random.Random(f"{SEED} ids")
    codes, path = jp.codes(len(order), dice), jp.FOLDER / f"{PAGE}.html"
    jp.make_page(path, {
        "page": PAGE, "file": FILE, "title": "Would you want a warning?", "from": jp.FROM,
        "intro": [f"You see {len(order)} short pieces from the terms of websites and apps, one at a time, in simple words. "
                  "The original words are behind a link.",
                  "Think of yourself, not of the law. There are no right or wrong answers. You can stop and go on later, "
                  "in the same browser and with the same name."],
        "question": "Would you want a warning about this before you accept?",
        "answers": [{"value": jf.YES, "text": "Warn me"}, {"value": jf.NO, "text": "Normal"}, {"value": jf.UNSURE, "text": "I can't tell"}],
        "items": [{"id": code, "heading": "" if r["key"] in jf.NOT_A_HEADING else jp.heading_to_show(r["text"], r["heading"]),
                   "lead": r["lead_in"], "text": r["text"], "explanation": explanations[r["key"]] or ""} for code, r in zip(codes, order)]})
    ft.write(key_path(), {"about": f"What each id of {PAGE}.html is.", "page": PAGE, "seed": SEED,
                          "items": {code: {"key": r["key"], "marked": r["marked"]} for code, r in zip(codes, order)}})
    return path


def check(run, most):
    if run and not (most and 0 < most <= MOST):
        raise Problem(f"--run needs --most, the most it may cost in dollars, and not more than {MOST:g}.")
    rows = pr.rated_rows()
    order, saved, path = choose(rows), saved_explanations(rows), ec.LOCAL / f"{NAME}_answers.json"
    items = [{"id": r["key"], "text": r["text"], "context": x.seen(r)} for r in order if r["key"] not in saved]
    mark = hashlib.sha256(json.dumps([ex.WRITER, ex.WRITE, ex.CHECKER, ex.CHECK, items]).encode()).hexdigest()[:12]
    with ec.only_one() if run else nullcontext():
        state = read(path) if path.exists() else {"fingerprint": mark, "spent_usd": 0.0, "open_usd": 0.0, "judged": {}}
        if state["fingerprint"] != mark:
            raise Problem("The prompts or the paragraphs changed after this had started. Put them back to go on.")
        todo, here = x.missing(items, state), state["spent_usd"] + state["open_usd"]
        each, (reports, other) = read(ec.REPORTS / f"{be.NAME}.json")["cost_usd"]["each_paragraph"], spent_before()
        print(f"{len(order)} paragraphs: {len(order) - AGAIN} that the experts marked, and {AGAIN} that I judged before.\n"
              f"explanations: {len(order) - len(items)} saved from before, {len(items) - len(todo)} made here, {len(todo)} missing\n"
              f"expected cost for the missing ones: ${len(todo) * each:.2f}, at ${each:.4f} each, as measured for the saved ones\n"
              f"already spent here ${here:.2f}. It stops before ${most or MOST:.2f}.\n"
              f"all accuracy work so far: ${reports + other + here:.2f}. That is ${reports:.2f} in the reports, ${other:.2f} for the new examples "
              f"of second_look_2.py, which is in no report, and ${here:.2f} here.")
        if not run:
            return print("\nNothing was sent to a model. To start, add: --run --most 2") or 0
        if todo:
            budget = ec.Budget(state, most, path)
            with patch.multiple(x, ask=explain, LABEL="explanation"):
                x.run_missing(items, None, budget)
            if todo := x.missing(items, state):
                return print(f"\nNot finished, so there is no page yet: {len(todo)} explanations are missing. {budget.stopped or ''} "
                             "The same command goes on.") or 1
        explanations = saved | {i: a["text"] for i, a in state["judged"].items()}
        only_words = [r["key"] for r in order if not explanations[r["key"]]]
        ft.write(ec.REPORTS / f"{NAME}.json", {
            "check": "checked explanations for the label page", "date": date.today().isoformat(), "fingerprint": mark, "writer": ex.WRITER,
            "checker": ex.CHECKER, "paragraphs": len(order), "saved_from_before": len(order) - len(items), "made_here": len(items),
            "only_the_original_words": only_words, "cost_usd": round(state["spent_usd"], 4)})
        print(f"\nMade: {make_page(order, explanations)}\n{len(only_words)} of them have no good explanation and show the original words. "
              f"Spent here ${state['spent_usd']:.2f}.\nAnswer all of them and download the file. Then: "
              f"python evaluation/score_labels.py ~/Downloads/{FILE}_YOURNAME.csv")
        return 0


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true", help="real calls, costs money")
    parser.add_argument("--most", type=float, metavar="DOLLARS", help="the hard stop, over all starts together")
    try:
        return check(**vars(parser.parse_args(argv)))
    except Problem as e:
        return print(e) or 1


if __name__ == "__main__":
    sys.exit(main())
