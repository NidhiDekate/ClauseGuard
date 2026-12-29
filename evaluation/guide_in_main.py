# guide_in_main.py
# Idea A of accuracy_rules.md, try 1 of 3: my own guide, warning_guide.txt, inside the main prompt. That
# prompt is g3, and it is g2 with this one section more. It sees none of my answers.
#
#   python evaluation/guide_in_main.py                   # the calls and the cost. free
#   python evaluation/guide_in_main.py --run --most 2    # real calls. the same command goes on
#
# It rates the 266 paragraphs of the 9 practice documents as expert_check.py did: the prompt, the groups
# and the second try of the app, and the old splitter of practice_results.py, so the paragraphs are the same.
# It runs one time. When the report is there, both commands only show it.
# The answers stay in data/processed/. The report has only counts and ids.

import argparse
import os
import sys
from contextlib import nullcontext
from datetime import date
from unittest.mock import patch

if __name__ == "__main__" and "--run" not in sys.argv:  # the plan needs no key, so .env is not read
    os.environ["PYTHON_DOTENV_DISABLED"] = "1"

import second_look_3 as three
from relabel import Problem

sl, ec, jf, lb, pr, raters = three.sl, three.ec, three.jf, three.lb, three.pr, three.sl.raters

# set before any result was seen
NAME, MOST = "guide_in_main_1", 2.0  # dollars for all starts together
PROMPT = raters.AGREEMENT_RULES_PATH.with_name("agreement_classifier_g3.txt")


def wanted_warnings(rows):
    """The 17 flags of today that I want, with my changed answers. Only to score, never to send."""
    with patch.object(jf.jp, "read_answers", three.read_changed):
        said = sl.my_answers()
    keys = [r["key"] for r in rows if r["label"] == "concerning" and not r["marked"] and said.get(r["key"]) == jf.YES]
    if len(keys) != three.LEFT:
        raise Problem(f"There must be {three.LEFT} warnings that I want, and there are {len(keys)}.")
    return keys


def score(practice, rows, wanted, rated):
    """rows: the saved paragraphs. rated: {document: {"rows": {id: [label, harm, reason]}}}, the new answers."""
    labels = {f"{name} {i}": answer[0] for name, d in rated.items() for i, answer in d["rows"].items()}
    if set(labels) != {r["key"] for r in rows}:
        raise Problem("The new answers are not about the same paragraphs.")
    flags = [r for r in rows if labels[r["key"]] == "concerning"]
    caught, extra = sum(r["marked"] for r in flags), sum(not r["marked"] for r in flags)
    kept = [k for k in wanted if labels[k] == "concerning"]
    return {"caught": caught, "extra": extra, "wanted_of_the_17": len(kept),
            "goals_reached": caught >= lb.CATCH and extra <= lb.EXTRA and len(kept) >= three.WANTED,
            "missed_unfair": [r["key"] for r in rows if r["marked"] and r not in flags], "extra_flags": [r["key"] for r in flags if not r["marked"]],
            "lost_wanted": [k for k in wanted if k not in kept], "not_checked": [k for k, label in labels.items() if label is None],
            "whole_contract": three.whole_contract(practice, flags)}


def show(report):
    print(f"\n{'':16}{'caught':>8}{'extra':>8}{f'wanted of {three.LEFT}':>14}{'flags in whole documents, an estimate':>40}\n"
          f"{'goals':16}{f'{lb.CATCH}+':>8}{f'{lb.EXTRA}-':>8}{f'{three.WANTED}+':>14}")
    for words, r in (("today, g2", report["today"]), ("with my guide", report["result"])):
        print(f"{words:16}{r['caught']:>8}{r['extra']:>8}{r['wanted_of_the_17']:>14}{r['whole_contract']['flags']:>40}")
    r = report["result"]
    print(f"\nTRY 1 OF IDEA A {'PASSED' if r['goals_reached'] else 'DID NOT PASS'}. Not checked: {len(r['not_checked'])}. "
          f"Cost ${report['cost_usd']:.2f}. Saved in evaluation/reports/{NAME}.json.")
    return 0


def check(run, most):
    if (done := ec.REPORTS / f"{NAME}.json").exists():
        print("This try has already run. It runs only once.")
        return show(sl.read(done))
    if run and not (most and 0 < most <= MOST):
        raise Problem(f"--run needs --most, the most it may cost in dollars, and not more than {MOST:g}.")
    practice = pr.load()
    rows = pr.rated_rows(practice)
    wanted = wanted_warnings(rows)
    rounds = pr.read_rounds()  # checks that these are the paragraphs of the saved answers, still with g2
    documents, today = [d for _, some, _ in rounds for d in some], {name: r for *_, answers in rounds for name, r in answers.items()}
    [model] = ec.read_models([pr.MODEL])
    path = ec.LOCAL / f"{NAME}_answers.json"
    with patch.object(raters, "AGREEMENT_RULES_PATH", PROMPT), ec.only_one() if run else nullcontext():
        mark = ec.fingerprint(documents)
        state = ec.load_state(path, mark)
        if state["fingerprint"] != mark:
            raise Problem("The prompt or the paragraphs changed after this try had started. Put them back to go on.")
        todo, spent = ec.missing(documents, state, model), state["spent_usd"] + state["open_usd"]
        calls, expected = ec.estimate(todo, model)
        print(f"{sum(len(d.picked()) for d in todo)} paragraphs of {len(todo)} documents, {calls} calls to do, with {PROMPT.name}\n"
              f"{model.id}, ${model.price_in * 1e6:.3f} in and ${model.price_out * 1e6:.3f} out per million, no backup model\n"
              f"already spent ${spent:.2f}. Expected now ${expected:.2f}, from the real length of the texts and a guess for the replies.\n"
              f"It stops before ${most or MOST:.2f}.")
        if spent + expected > MOST:
            raise Problem(f"That is more than ${MOST:.2f} in all, so it does not start.")
        if not run:
            print("\nNothing was sent to a model. To start, add: --run --most 2")
            return 0
        if todo:
            budget = ec.Budget(state, most, path)
            try:
                ec.run_missing(documents, [model], budget)
            except KeyboardInterrupt:
                budget.stop("by you")
            print(f"  Stopped: {budget.stopped}" if budget.stopped else "")
        if todo := ec.missing(documents, state, model):
            print(f"\nNot finished, so nothing is counted yet: {len(todo)} documents are missing. The same command goes on.")
            return 1
    report = {
        "check": "idea A: my guide in the main prompt, try 1 of 3", "date": date.today().isoformat(), "model": model.id, "prompt": PROMPT.name,
        "goals": {"caught_at_least": lb.CATCH, "extra_at_most": lb.EXTRA, "wanted_at_least": three.WANTED}, "fingerprint": mark,
        "cost_usd": round(state["spent_usd"], 4), "result": score(practice, rows, wanted, state["rated"][model.id]),
        "today": score(practice, rows, wanted, today)}
    ec.ft.write(done, report)
    return show(report)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--most", type=float, metavar="DOLLARS")
    try:
        return check(**vars(parser.parse_args(argv)))
    except Problem as e:
        print(e)
        return 1


if __name__ == "__main__":
    sys.exit(main())
