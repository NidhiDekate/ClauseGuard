# short_lines.py
# One short line above each new explanation of better_explanations.py: what does this mean for me, and
# why would I want to know it before I accept? The explanations are not written again. They are the details.
#   python evaluation/short_lines.py                    # only the plan and the cost. free
#   python evaluation/short_lines.py --run --most 1     # real calls. the same command goes on
# Gemini writes the line from the paragraph, and Claude Sonnet checks it. If it is not good, Gemini writes
# one more time and sees what was wrong. If that is not good either, there is no short line. No judge: a
# person reads them in short_lines_1.txt in data/processed/. The report has only counts, ids and the cost.

import argparse
import hashlib
import json
import os
import sys
from contextlib import nullcontext
from datetime import date
from unittest.mock import patch

if __name__ == "__main__" and "--run" not in sys.argv:  # the plan needs no key, so .env is not read
    os.environ["PYTHON_DOTENV_DISABLED"] = "1"

import better_explanations as be
from parsing import extract_json
from relabel import Problem

ec, ft, x, WRITER, CHECKER = be.ec, be.ft, be.x, be.WRITER, be.CHECKER

NAME = "short_lines_1"
MOST, MOST_WORDS = 1.0, 25  # dollars for all starts together, and words in one line
EACH = {WRITER: 0.004, CHECKER: 0.0037}  # dollars for one call, as measured in better_explanations.py

WRITE = f"""A person is about to accept an agreement. They do not know legal language, and they may read only one line about each paragraph. You write this line for one paragraph.

You get the paragraph inside <paragraph> tags, and sometimes the heading and the sentence that come before it inside <context> tags. Sometimes you also get your first line inside <first_try> tags and what was wrong with it inside <problem> tags. Then write a better one. {be.DATA}

The line answers: what does this mean for me, and why would I want to know it before I accept?

- {MOST_WORDS} words at most. Speak to the person as "you".
- The most important thing for the person comes first. That is often not the first sentence of the paragraph.
- No legal words. If you need one, say what it means. For example, arbitration means that a private person decides and not a court.
- The line must be true for somebody who reads only this line. If a condition changes the meaning, put it in the line, like "if you have a free account" or "unless you cancel".
- Never use stronger words than the paragraph, and say only what it says. No advice.

Return only JSON: {{"line": "your line"}}"""
CHECK = f"""You check one short line about a paragraph of an agreement. A person who does not know legal language reads only this line before they accept the agreement.

You get the paragraph inside <paragraph> tags, sometimes the heading and the sentence that come before it inside <context> tags, and the line inside <explanation> tags. {be.DATA}

- "true": would a person who reads only this line believe nothing that is not true? It is false when the line says more than the paragraph, or when a condition is missing that changes the meaning.
- "most_important": is the line about the thing in the paragraph that matters most to the person before they accept?
- "easy_words": are all words easy, and is every legal word explained?

The line can not say everything. A missing detail is only a problem when the person would believe something that is not true.

Return only JSON: {{"true": true or false, "most_important": true or false, "easy_words": true or false, "problem": "one short sentence that says what to fix, or empty"}}"""


def read_line(reply, item):
    try:
        return {"text": " ".join(str(extract_json(reply, required_key="line")["line"] or "").split())}
    except ValueError:
        return {"text": ""}


def read_check(reply, item):
    """{"problem"}. It is empty only with three times a clear yes, and when the line is short enough."""
    try:
        said = extract_json(reply, required_key="true")
    except ValueError:
        said = {}
    good = all(said.get(question) is True for question in ("true", "most_important", "easy_words"))
    count = len(item["reason"].split())
    problems = ["" if good else str(said.get("problem") or "").strip() or "The check did not say yes to all three questions.",
                f"The line has {count} words, and {MOST_WORDS} is the most." if count > MOST_WORDS else ""]
    return {"problem": " ".join(filter(None, problems))}


write, compare = (WRITER, WRITE, be.writer_input, read_line), (CHECKER, CHECK, x.as_input, read_check)
STEPS = {"write 1": write, "check 1": compare, "write 2": write, "check 2": compare}


def read_details():
    """[{id, text, context, details}]: the paragraphs with a new explanation, from the finished try 1."""
    saved = [ec.LOCAL / f"{be.NAME}_answers.json", ec.REPORTS / f"{be.NAME}.json"]
    if not all(path.exists() for path in saved):
        raise Problem("The new explanations are not there. Run better_explanations.py first.")
    state, report = [json.loads(path.read_text(encoding="utf-8")) for path in saved]
    if state["fingerprint"] != report["fingerprint"]:
        raise Problem("The saved explanations and their report do not belong together.")
    items = x.all_items(be.pr.rated_rows())[:x.COUNT]
    rows = [{"id": i["id"], "text": i["text"], "context": i["context"], "details": be.shown(state["judged"], i["id"])} for i in items]
    return [r for r in rows if r["details"]]


def for_reading(b, line):
    parts = b["id"], f"SHORT LINE: {line or '(none, only the details)'}", f"DETAILS: {b['details']}", "THE PARAGRAPH:"
    return "\n\n".join([*parts, *filter(None, [b["context"]]), b["text"]]) + "\n"


def check(run, most):
    if run and not (most and 0 < most <= MOST):
        raise Problem(f"--run needs --most, the most it may cost in dollars, and not more than {MOST:g}.")
    base, path = read_details(), ec.LOCAL / f"{NAME}_answers.json"
    models = {m.id: m for m in ec.read_models(list(EACH))}
    mark = hashlib.sha256(json.dumps([[s[:2] for s in STEPS.values()], base]).encode()).hexdigest()[:12]
    with ec.only_one() if run else nullcontext():
        state = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"fingerprint": mark, "spent_usd": 0.0, "open_usd": 0.0, "judged": {}}
        if state["fingerprint"] != mark:
            raise Problem("The rules or the explanations changed after this test had started. Put them back to go on.")
        said, second = state["judged"], len(base) // 3  # a guess, about as many as in better_explanations.py
        longest = sum(ec.longest_cost(models[m], len(rules) + len(be.writer_input(b)) + 500, 1) for m, rules, *_ in STEPS.values() for b in base)
        print(f"{len(base)} paragraphs with a new explanation. {WRITER} writes, {CHECKER} checks. No judge and no backup model.\n"
              f"calls: {2 * len(base)} when every first line is good, {4 * len(base)} at most. {len(said)} are done, for ${state['spent_usd'] + state['open_usd']:.2f}\n"
              f"expected ${(len(base) + second) * sum(EACH.values()):.2f} in all, with {second} second tries. It stops before ${most or MOST:.2f}. "
              f"With only the longest replies ${longest:.2f}")
        if not run:
            return print("\nNothing was sent to a model. To start, add: --run --most 1") or 0
        budget = ec.Budget(state, most, path)
        for step, (model, rules, as_input, read_reply) in STEPS.items():
            items = be.items_for(step, base, said)
            with patch.multiple(x, RULES=rules, as_input=as_input, read_reply=read_reply, LABEL=step):
                x.run_missing(items, models[model], budget)  # only what has no answer yet
            if todo := x.missing(items, state):
                return print(f"\nNot finished: {len(todo)} answers of \"{step}\" are missing. {budget.stopped or ''} The same command goes on.") or 1
    lines = {b["id"]: be.shown(said, b["id"]) for b in base}
    report = {
        "check": "a short line above each new explanation", "date": date.today().isoformat(), "fingerprint": mark, "writer": WRITER, "checker": CHECKER,
        "paragraphs": len(base), "with_a_short_line": sum(map(bool, lines.values())), "second_try": [i for i in lines if f"{i} write 2" in said],
        "no_short_line": [i for i, line in lines.items() if not line],
        "cost_usd": {"each_paragraph": round(sum(a["cost_usd"] for a in said.values()) / len(base), 5), "all": round(state["spent_usd"], 4)}}
    ft.write(ec.REPORTS / f"{NAME}.json", report)
    path.with_name(f"{NAME}.txt").write_text(f"\n{'-' * 80}\n".join(for_reading(b, lines[b["id"]]) for b in base), encoding="utf-8")
    return print(f"\nwith a short line: {report['with_a_short_line']} of {len(base)}\nneeded a second try: {len(report['second_try'])}\n"
                 f"no short line: {len(report['no_short_line'])}\ncost ${report['cost_usd']['all']:.2f}, ${report['cost_usd']['each_paragraph']:.4f} for each paragraph\n"
                 f"Saved in evaluation/reports/{NAME}.json. To read: data/processed/claudette/{NAME}.txt") or 0


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--most", type=float, metavar="DOLLARS")
    try:
        return check(**vars(parser.parse_args(argv)))
    except Problem as e:
        return print(e) or 1


if __name__ == "__main__":
    sys.exit(main())
