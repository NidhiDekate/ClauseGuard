# sort_check.py
# Does the new sorting of the app keep the bad ones in Watch out? The goal is in accuracy_rules.md,
# "Watch out, or good to know", and it was written before any run.
#   python evaluation/sort_check.py                    # the calls and the cost. free
#   python evaluation/sort_check.py --run --most 1     # real calls. the same command goes on
#   python evaluation/sort_check.py --old              # the same two for the picker from before the four flags.
#   python evaluation/sort_check.py --old --run --most 1       # "The four flags against the version before them"
# It sorts the paragraphs that g2 flags in the 9 practice documents, from the saved answers, with the prompt,
# the input and the reading of src/read_first.py. One call for each document, as in the app, but without the
# backup model. It runs one time: when the report is there, both commands only show it.
# The replies stay in data/processed/, which git ignores. The report has only counts and ids.

import argparse
import hashlib
import json
import os
import subprocess
import sys
import types
from contextlib import nullcontext
from datetime import date
from unittest.mock import patch

if __name__ == "__main__" and "--run" not in sys.argv:  # the plan needs no key, so .env is not read
    os.environ["PYTHON_DOTENV_DISABLED"] = "1"

from langchain_core.messages import HumanMessage, SystemMessage

import explanation_check as x
import practice_results as pr
import read_first as rf
from agreement_splitter import Piece
from document_types import TERMS
from relabel import Problem

ec, ft, llm, raters = x.ec, x.ft, x.llm, x.raters

# set before any result was seen
NAME, MOST = "sort_check_1", 1.0  # dollars for all starts together
WATCH_NEEDED, WATCH_MOST = 9, 6  # in 10: of the must-watch group, and of all flagged ones
MUST = 24  # the size of the group
TOKENS_OUT = 4_000  # for one document, thinking included. a guess, nobody has measured this call
# --old: the last commit before the four flags. its read_first.py uses read_first_v1.txt, which is still there
OLD_NAME, OLD_COMMIT, OLD_FILE = "sort_check_old", "a15f3da", "src/read_first.py"
OLD_NEEDED = 21  # of the 24. the four flags kept 21, so with as many the old version is published


def is_must(row):
    """Clearly unfair for the experts, and not only because of the court."""
    return any(level == ec.CLEARLY for kind, level in row["types"].items() if kind != "j")


def pieces_of(rows):
    """The pieces as the app has them. The sentence that leads into one gets a piece of its own."""
    out = []
    for r in rows:
        before = f"before {r['id']}" if r["lead_in"] else ""
        out += [Piece(before, r["lead_in"])] * bool(before) + [Piece(r["id"], r["text"], r["number"], r["heading"], before or None)]
    return out


def old_picker():
    """read_first.py as it was in OLD_COMMIT."""
    try:
        code = subprocess.run(["git", "show", f"{OLD_COMMIT}:{OLD_FILE}"], cwd=ec.cr.ROOT, capture_output=True,
                              text=True, encoding="utf-8", check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        raise Problem(f"The old picker of commit {OLD_COMMIT} could not be read from git.") from None
    module = types.ModuleType("read_first_then")
    module.__file__ = str(ec.cr.ROOT / OLD_FILE)  # it finds its prompt from here
    exec(compile(code, f"{OLD_COMMIT}:{OLD_FILE}", "exec"), module.__dict__)
    return module


def items_of(flagged, old=None):
    """One for each document: {id, ratings, messages}, with exactly what the app sends. The old picker
    sends nothing for a document with 12 flagged paragraphs or fewer, so messages is empty there."""
    items = []
    for name in dict.fromkeys(r["document"] for r in flagged):
        rows = [r for r in flagged if r["document"] == name]
        ratings = [raters.Rating(r["id"], r["text"], r["label"], r["harm"], reason=r["reason"]) for r in rows]
        pieces = pieces_of(rows)
        if old is None:
            messages = rf.messages_for(ratings, pieces, TERMS)
        else:
            messages = [SystemMessage(old.load_rules(TERMS)), HumanMessage(old._as_input(ratings, pieces))] if len(ratings) > old.MOST else []
        items.append({"id": name, "ratings": ratings, "messages": messages, "picker": old or rf})
    return items


def longest_cost(item, model):
    # no model makes more than one token of 2.5 letters of plain English
    return sum(len(m.content) for m in item["messages"]) / 2.5 * model.most_in + item["picker"].MOST_TOKENS * model.price_out


def ask(item, model, budget):
    """In the place of the ask() of explanation_check.py: the call of the app inside the budget."""
    most, picker = longest_cost(item, model), item["picker"]
    budget.reserve(most)
    cost = most  # until it is known. a call that was cut off may be billed
    try:
        reply = llm.invoke_with_fallback(
            lambda m: m.model_copy(update={"max_tokens": picker.MOST_TOKENS}), item["messages"], model_name=model.id,
            provider="openrouter", fallback_model="", label="sort flags", timeout=picker.MOST_SECONDS, paragraphs=len(item["ratings"]))
        usage = reply.usage_metadata or {}
        cost = ((reply.response_metadata.get("token_usage") or {}).get("cost")
                or usage.get("input_tokens", 0) * model.most_in + usage.get("output_tokens", 0) * model.price_out or most)
        return {"reply": str(reply.text), "cost_usd": cost}
    except Exception as e:
        status = getattr(e, "status_code", None) or 0
        if 400 <= status < 500 and status != 408:
            cost = 0.0  # refused before a model saw it
        raise ft.NotSent(ec.cr.scrub(f"{type(e).__name__}: {e}")) from None
    finally:
        budget.settle(most, cost)


def score(items, must, replies):
    """replies: {document: text}. A reply that can not be used is all watch out, as in the app."""
    watch, good, unusable = [], [], []
    for item in items:
        try:
            found = rf.read_levels(replies[item["id"]], item["ratings"])
        except ValueError:
            found = rf.by_rule(item["ratings"])
            unusable.append(item["id"])
        watch += [f"{item['id']} {i}" for i in found]
        good += [f"{item['id']} {r.id}" for r in item["ratings"] if r.id not in found]
    kept = [k for k in must if k in watch]
    goals = {"must_watch_kept": 10 * len(kept) >= WATCH_NEEDED * len(must), "watch_out_is_short": 10 * len(watch) <= WATCH_MOST * (len(watch) + len(good))}
    return {"flagged": len(watch) + len(good), "watch_out": len(watch), "good_to_know": len(good),
            "must_watch": {"of": len(must), "in_watch_out": len(kept), "in_good_to_know_ids": [k for k in must if k in good]},
            "goals_reached": goals, "passed": all(goals.values()), "reply_could_not_be_used": unusable, "watch_out_ids": watch, "good_to_know_ids": good}


def score_old(items, must, replies):
    """The same for the old picker. A reply that can not be used is chosen by its rule, as in the app then."""
    first, later, unusable = [], [], []
    for item in items:
        old = item["picker"]
        old.ask_once = lambda *_, reply=replies.get(item["id"]): reply  # the saved reply, never a call
        picks, rule_chose = old.pick_first(item["ratings"], [], TERMS)
        found = [p.id for p in picks]
        unusable += [item["id"]] * rule_chose
        first += [f"{item['id']} {i}" for i in found]
        later += [f"{item['id']} {r.id}" for r in item["ratings"] if r.id not in found]
    kept = [k for k in must if k in first]
    no_call = [i["id"] for i in items if not i["messages"]]
    return {"flagged": len(first) + len(later), "read_first": len(first), "worth_knowing": len(later),
            "must_watch": {"of": len(must), "in_read_first": len(kept), "in_worth_knowing_ids": [k for k in must if k in later],
                           "in_read_first_without_a_call": sum(k.split()[0] in no_call for k in kept)},
            "publish": "the old version" if len(kept) >= OLD_NEEDED else "the four flags",
            "documents_without_a_call": no_call, "reply_could_not_be_used": unusable, "read_first_ids": first, "worth_knowing_ids": later}


def show_old(report):
    r, must = report["result"], report["result"]["must_watch"]
    print(f"\nmust-watch ones in Read first   {must['in_read_first']} of {must['of']}. The old version needs {OLD_NEEDED}.\n"
          f"flagged ones in Read first      {r['read_first']} of {r['flagged']}\n\n"
          f"PUBLISH {r['publish'].upper()}. The test of the four flags still counts as failed.\n"
          f"Must-watch ones in Worth knowing: {', '.join(must['in_worth_knowing_ids']) or 'none'}\n"
          f"No call, so the rule chose: {', '.join(r['documents_without_a_call']) or 'none'}. {must['in_read_first_without_a_call']} of the must-watch ones "
          f"are in Read first because of that.\nThe saved answers do not have \"first\", so the rule took all of them. The app may have taken fewer.\n"
          f"Documents whose reply could not be used, so the rule chose: {', '.join(r['reply_could_not_be_used']) or 'none'}\n"
          f"Cost ${report['cost_usd']:.2f}. Saved in evaluation/reports/{OLD_NAME}.json.")
    return 0


def show(report):
    r, must = report["result"], report["result"]["must_watch"]
    def line(words, count, of, goal, reached):
        print(f"{words:34}{f'{count} of {of}':>12}{f'{count / of:.0%}':>6}   goal: {goal}. {'Reached' if reached else 'NOT reached'}.")

    print()
    line("must-watch ones in Watch out", must["in_watch_out"], must["of"], f"at least {WATCH_NEEDED} in 10", r["goals_reached"]["must_watch_kept"])
    line("flagged ones in Watch out", r["watch_out"], r["flagged"], f"at most {WATCH_MOST} in 10", r["goals_reached"]["watch_out_is_short"])
    print(f"\nTHE TEST {'PASSED' if r['passed'] else 'DID NOT PASS'}.\n"
          f"Must-watch ones in Good to know: {', '.join(must['in_good_to_know_ids']) or 'none'}\n"
          f"Documents whose reply could not be used, so all is Watch out: {', '.join(r['reply_could_not_be_used']) or 'none'}\n"
          f"Cost ${report['cost_usd']:.2f}. Saved in evaluation/reports/{NAME}.json.")
    return 0


def check(run, most, old=False):
    name, show_it = (OLD_NAME, show_old) if old else (NAME, show)
    if (done := ec.REPORTS / f"{name}.json").exists():
        print("This test has already run. It runs only once.")
        return show_it(json.loads(done.read_text(encoding="utf-8")))
    if run and not (most and 0 < most <= MOST):
        raise Problem(f"--run needs --most, the most it may cost in dollars, and not more than {MOST:g}.")
    flagged = [r for r in pr.rated_rows() if r["label"] == "concerning"]
    picker = old_picker() if old else rf
    items, must = items_of(flagged, picker if old else None), [r["key"] for r in flagged if is_must(r)]
    if len(must) != MUST:
        raise Problem(f"The must-watch group must have {MUST} paragraphs, and it has {len(must)}.")
    [model] = ec.read_models([llm.AGREEMENT_MODEL])
    calls = [i for i in items if i["messages"]]
    sent = [[m.content for m in i["messages"]] for i in calls]
    mark = hashlib.sha256(json.dumps([model.id, picker.MOST_TOKENS, sent]).encode()).hexdigest()[:12]
    path = ec.LOCAL / f"{name}_answers.json"
    with ec.only_one() if run else nullcontext():
        state = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"fingerprint": mark, "spent_usd": 0.0, "open_usd": 0.0, "judged": {}}
        if state["fingerprint"] != mark:
            raise Problem("The prompt or the paragraphs changed after this test had started. Put them back to go on.")
        todo = x.missing(calls, state)
        expected = sum(sum(len(m.content) for m in i["messages"]) / 4 * model.price_in + TOKENS_OUT * model.price_out for i in todo)
        print(f"{len(flagged)} flagged paragraphs in {len(items)} documents, {len(must)} of them must-watch. {len(todo)} calls to do.\n"
              f"{model.id}, ${model.price_in * 1e6:.3f} in and ${model.price_out * 1e6:.3f} out per million, no backup model\n"
              f"already spent ${state['spent_usd'] + state['open_usd']:.2f}. Expected now ${expected:.2f}, with a guess for the length of the replies. "
              f"With only the longest replies ${sum(longest_cost(i, model) for i in todo):.2f}.\nIt stops before ${most or MOST:.2f}.")
        if not run:
            return print("\nNothing was sent to a model. To start, add: --run --most 1") or 0
        if todo:
            budget = ec.Budget(state, most, path)
            with patch.object(x, "ask", ask):
                x.run_missing(calls, model, budget)
            if todo := x.missing(calls, state):
                return print(f"\nNot finished, so nothing is counted yet: {len(todo)} documents are missing. {budget.stopped or ''} "
                             "The same command goes on.") or 1
        about = {"check": "the version before the four flags: are the bad ones in read first", "picker": f"{OLD_FILE} of commit {OLD_COMMIT}",
                 "goals": {"must_watch_in_read_first_to_publish_the_old_version": OLD_NEEDED}} if old else {
                 "check": "watch out, or good to know: do the bad ones stay in watch out",
                 "goals": {"must_watch_in_watch_out_at_least": WATCH_NEEDED / 10, "flagged_in_watch_out_at_most": WATCH_MOST / 10}}
        report = {**about, "date": date.today().isoformat(), "model": model.id, "prompt": picker.PROMPT_PATH.name, "fingerprint": mark,
                  "result": (score_old if old else score)(items, must, {i: a["reply"] for i, a in state["judged"].items()}),
                  "cost_usd": round(state["spent_usd"], 4)}
        ft.write(done, report)
        return show_it(report)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true", help="real calls, costs money")
    parser.add_argument("--most", type=float, metavar="DOLLARS", help="the hard stop, over all starts together")
    parser.add_argument("--old", action="store_true", help="the picker from before the four flags")
    try:
        return check(**vars(parser.parse_args(argv)))
    except Problem as e:
        return print(e) or 1


if __name__ == "__main__":
    sys.exit(main())
