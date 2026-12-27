# better_explanations_2.py
# Goal: 2 or fewer misleading short lines of the 40 new ones, decided by reading, set before the run
# Better explanations, try 2: a short line and the details, and a reader who sees only the short line.
#   python evaluation/better_explanations_2.py                      # only the plan and the cost. free
#   python evaluation/better_explanations_2.py --run --most 1.20    # real calls. the same command goes on
# Gemini writes both parts. A second model reads only the short line and says what it believes now. Claude Sonnet
# compares that and both parts with the paragraph. If something is wrong, Gemini writes both one more time and sees
# what was wrong. A part that is never good is not shown: then there are only the details, or only the original words.
# 40 paragraphs are new. 8 had known problems and are counted by themselves, and no prompt speaks of them.
# The texts stay in data/processed/, which git ignores. The report has only counts, ids and the cost.

import hashlib
import json
import os
import random
import re
import sys
from contextlib import nullcontext
from datetime import date
from unittest.mock import patch

if __name__ == "__main__" and "--run" not in sys.argv:  # the plan needs no key, so .env is not read
    os.environ["PYTHON_DOTENV_DISABLED"] = "1"

import better_explanations as be
from parsing import extract_json
from relabel import Problem

ec, ft, pr, x = be.ec, be.ft, be.pr, be.x

# set before any result was seen
NAME, SEED = "better_explanations_2", 2031
NEW, MY_CHECK, MOST = 40, 20, 1.20  # paragraphs, short lines that I check, dollars for all starts together
KNOWN = [k.replace(" ", " piece ") for k in "Booking 31, Booking 16, Dropbox 18, Dropbox 21, LindenLab 27, LindenLab 30, Headspace 24, Crowdtangle 20".split(", ")]
WRITER, READER, CHECKER = be.WRITER, x.JUDGE, be.CHECKER
EACH = {WRITER: 0.0045, READER: 0.0025, CHECKER: 0.005}  # dollars for one call. a guess, from what try 1 and the judge cost
WORDS, TOO_LONG = {"line": 25, "details": 60}, {"line": 28, "details": 80}  # what Gemini is asked for, and above this it is a failure
QUESTIONS = {"line": ("beliefs_true", "nothing_missing", "line_easy"), "details": ("details_true", "details_complete", "details_easy")}

WRITE = f"""You explain one paragraph of an agreement to a person who is about to accept it. They do not know legal language, and many people read only your short line.
You get the paragraph inside <paragraph> tags, and sometimes the heading and the sentence that come before it inside <context> tags. Sometimes you also get your first answer inside <first_try> tags and what was wrong with it inside <problem> tags. Then write both parts again, and better. {be.DATA}
Write two parts:
1. The short line, {WORDS['line']} words at most. It answers: what does this mean for me, and what is the worst thing I should know before I accept?
2. The details, {WORDS['details']} words at most, with every condition and every exception that matters.
- The short line must be true for somebody who reads nothing else. If the text covers only some losses, some people or some cases, the short line says so. If the text is unusually broad, the short line says that too.
- Use only everyday words. Replace a legal or technical word, or explain it.
- Speak to the person as "you". Say "the company" or its name, and never "we", "us" or "our" for the company.
- Never use stronger or weaker words than the paragraph. "May" is not "will", and "some" is not "all".
- Say only what the paragraph says. No advice.
Return only JSON: {{"line": "the short line", "details": "the details"}}"""
READ = f"""You are a normal person who is about to accept an agreement. You do not know legal language. You did not read the agreement. You read only one short line about one part of it.
You get the line inside <line> tags. {be.DATA}
- "believes": what do you believe now? Say what can happen to you, who it is about, when it happens and how far it goes. Take the line as it is written: if it names no limit and no exception, you believe that there is none. Do not add what you know about agreements, companies or the law. Three short sentences at most.
- "unclear": the words in the line that a normal person may not understand. An empty list if there are none.
Return only JSON: {{"believes": "what you believe now", "unclear": ["word"]}}"""
CHECK = f"""You check an explanation of one paragraph of an agreement before a person sees it. It has a short line and details. Many people read only the short line.
You get the paragraph inside <paragraph> tags, sometimes the heading and the sentence that come before it inside <context> tags, the two parts inside <line> and <details> tags, and what a reader who saw only the short line believes now inside <believes> tags. The words that were not clear to them, if there are any, are inside <unclear> tags. {be.DATA}
About the short line:
- "beliefs_true": is everything that the reader believes true to the paragraph? If the short line made them believe something that is not true, it is false.
- "nothing_missing": is nothing missing in the short line that would change what the person thinks about accepting? For example that only some losses, people or cases are covered, that the text is unusually broad, or that something worse is in the paragraph.
- "line_easy": are all its words everyday words, or explained?
About the details:
- "details_true": is everything in them true to the paragraph, with nothing stronger, nothing weaker and the right people?
- "details_complete": is every condition and every exception there that would change what a normal person thinks or does?
- "details_easy": are all their words everyday words, or explained?
The same meaning in simpler words is fine. The short line can not say everything, and a detail that would change nothing for the person is not missing.
Return only JSON: {{"beliefs_true": true or false, "nothing_missing": true or false, "line_easy": true or false, "line_problem": "one short sentence that says what to fix in the short line, or empty", "details_true": true or false, "details_complete": true or false, "details_easy": true or false, "details_problem": "one short sentence that says what to fix in the details, or empty"}}"""


def tagged(*names):  # a function that sends these parts of an item and nothing else. no text can end its own tag
    return lambda item: "\n\n".join(f"<{name}>\n{x.raters._plain(item[key])}\n</{name}>" for name in names
                                    if item[key := "text" if name == "paragraph" else name])


def read_json(reply, *keys):  # {key: its text in one line}, empty when it is not there
    try:
        said = extract_json(reply, required_key=keys[0])
    except ValueError:
        said = {}
    return said, {k: " ".join((", ".join(map(str, v)) if isinstance(v := said.get(k), list) else str(v or "")).split()) for k in keys}


def read_both(reply, item):  # one part without the other is no answer
    parts = read_json(reply, "line", "details")[1]
    return parts if all(parts.values()) else dict.fromkeys(parts, "")


def read_check(reply, item):  # {"line", "details"}: what is wrong with each part. empty only after three times a clear yes
    said, told = read_json(reply, "line_problem", "details_problem")
    wrong = {"line": [] if item["believes"] else ["The reader could not say what the short line means."], "details": []}
    for part, found in wrong.items():
        if not all(said.get(question) is True for question in QUESTIONS[part]):
            found.append(told[f"{part}_problem"] or "The check did not say yes to all three questions.")
        if (count := len(item[part].split())) > TOO_LONG[part]:
            found.append(f"It has {count} words, and {WORDS[part]} is the most.")
        if re.search(r"\b([Ww]e|us|[Oo]urs?)\b", item[part]):
            found.append('It says "we", "us" or "our". Say "the company" or its name.')
    return {part: " ".join(found) for part, found in wrong.items()}


CALLS = {"write": (WRITER, WRITE, be.writer_input, read_both),
         "read": (READER, READ, tagged("line"), lambda reply, item: read_json(reply, "believes", "unclear")[1]),
         "check": (CHECKER, CHECK, tagged("context", "paragraph", "line", "details", "believes", "unclear"), read_check)}
STEPS = {f"{what} {n}": call for n in (1, 2) for what, call in CALLS.items()}


def attempt(said, key, n):  # both parts, what the reader believes, and what is wrong with each part
    none = {"believes": "", "unclear": "", "wrong": dict.fromkeys(WORDS, "There was no answer.")}
    return none | said[f"{key} write {n}"] | said.get(f"{key} read {n}", {}) | ({"wrong": said[f"{key} check {n}"]} if f"{key} check {n}" in said else {})


def shown(said, key):  # {"line", "details"}: the newest try where this part is good, or None. no short line without details
    tries = [attempt(said, key, n) for n in (2, 1) if f"{key} write {n}" in said]
    good = {part: next((t for t in tries if not t["wrong"][part]), None) for part in WORDS}
    return good if good["details"] else dict.fromkeys(WORDS)


def items_for(step, base, said):  # the calls of one step. the steps before it are finished
    items, n = [], step[-1]
    for b in base:
        key, more = b["id"], {}
        if step == "write 2":
            first = attempt(said, key, 1)
            more["first_try"], more["problem"] = ("\n".join(f"{p}: {text[p]}" for p in WORDS if text[p]) for text in (first, first["wrong"]))
        elif step != "write 1" and f"{key} write {n}" in said:
            more = attempt(said, key, n)
        if step == "write 1" or more.get("problem") or more.get("line"):
            items.append(b | more | {"id": f"{key} {step}"})
    return items


def choose(rows):  # the 40 new ones, and then the 8 with known problems
    by_key, before = {r["key"]: r for r in rows}, {r["key"] for r in x.choose(rows)[0]}
    fresh = [r for r in rows if r["label"] == "concerning" and r["reason"] and r["key"] not in before | set(KNOWN)]
    return [{"id": r["key"], "text": r["text"], "context": x.seen(r)} for r in pr.draw(fresh, NEW, random.Random(SEED)) + [by_key[k] for k in KNOWN]]


def save(base, said, mark, spent):  # the report and the two text files
    parts, by_id, between = {b["id"]: shown(said, b["id"]) for b in base}, {b["id"]: b for b in base}, f"\n{'-' * 80}\n"
    good = [k for k in list(parts)[:NEW] if parts[k]["line"]]
    mine = random.Random(f"{SEED} my check").sample(good, min(MY_CHECK, len(good)))
    costs = {k: round(sum(said[f"{k} {step}"]["cost_usd"] for step in STEPS if f"{k} {step}" in said), 5) for k in parts}

    def counts(keys):
        return {"paragraphs": len(keys), "with_a_short_line": sum(bool(parts[k]["line"]) for k in keys), "second_try": [k for k in keys if f"{k} write 2" in said],
                "only_the_details": [k for k in keys if parts[k]["details"] and not parts[k]["line"]], "only_the_original_words": [k for k in keys if not parts[k]["details"]]}

    def to_read(k, number=None):  # with a number it has only the short line and the paragraph
        line, details = parts[k].values()
        more = [] if number else [f"DETAILS: {details['details'] if details else '(none, only the original words)'}",
                                  f"WHAT THE READER BELIEVED: {line['believes'] if line else '(there is no short line)'}" + (f" Not clear: {line['unclear']}" if line and line["unclear"] else "")]
        return "\n\n".join(filter(None, [number or k + (", one of the 8 with known problems" if k in KNOWN else ""), f"SHORT LINE: {line['line'] if line else '(none)'}",
                                         *more, "THE PARAGRAPH:", by_id[k]["context"], by_id[k]["text"]])) + "\n"

    report = {"check": "better explanations, try 2", "date": date.today().isoformat(), "fingerprint": mark, "writer": WRITER, "reader": READER, "checker": CHECKER,
              "new": counts(list(parts)[:NEW]), "known_problems": counts(KNOWN), "my_check": mine,
              "cost_usd": {"all": round(spent, 4), "average": round(sum(costs.values()) / len(costs), 5), "each_paragraph": costs}}
    for name, texts in ((NAME, map(to_read, parts)), (f"{NAME}_my_check", (to_read(k, f"{n} of {len(mine)}") for n, k in enumerate(mine, 1)))):
        (ec.LOCAL / f"{name}.txt").write_text(between.join(texts), encoding="utf-8")
    ft.write(ec.REPORTS / f"{NAME}.json", report)
    for name in ("new", "known_problems"):
        print(f"{name}: " + ", ".join(f"{k} {v if isinstance(v, int) else len(v)}" for k, v in report[name].items()).replace("_", " "))
    print(f"cost ${spent:.2f}, ${report['cost_usd']['average']:.4f} for each paragraph\nSaved in evaluation/reports/{NAME}.json. "
          f"To read, in data/processed/claudette/: {NAME}.txt and {NAME}_my_check.txt")


def check(run, most):
    if run and not (most and 0 < most <= MOST):
        raise Problem(f"--run needs --most, the most it may cost in dollars, and not more than {MOST:.2f}.")
    base, path = choose(pr.rated_rows()), ec.LOCAL / f"{NAME}_answers.json"
    models = {m.id: m for m in ec.read_models(list(EACH))}
    mark = hashlib.sha256(json.dumps([[s[:2] for s in STEPS.values()], base]).encode()).hexdigest()[:12]
    with ec.only_one() if run else nullcontext():
        state = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"fingerprint": mark, "spent_usd": 0.0, "open_usd": 0.0, "judged": {}}
        if state["fingerprint"] != mark:
            raise Problem("The rules or the paragraphs changed after this test had started. Put them back to go on.")
        one, half = sum(EACH.values()), len(base) // 2  # half is a guess
        print(f"{NEW} new paragraphs and {len(KNOWN)} with known problems. {WRITER} writes, {READER} reads the short line, {CHECKER} checks. No backup model.\n"
              f"calls: {3 * len(base)} when every first try is good, {6 * len(base)} at most. {len(state['judged'])} are done, for ${state['spent_usd'] + state['open_usd']:.2f}\n"
              f"expected ${(len(base) + half) * one:.2f} in all with {half} second tries, ${2 * len(base) * one:.2f} when all need one. It stops before ${most or MOST:.2f}.")
        if not run:
            return print(f"\nNothing was sent to a model. To start, add: --run --most {MOST:.2f}") or 0
        budget = ec.Budget(state, most, path)
        for step, (model, rules, as_input, read_reply) in STEPS.items():
            items = items_for(step, base, state["judged"])
            with patch.multiple(x, RULES=rules, as_input=as_input, read_reply=read_reply, LABEL=step):
                x.run_missing(items, models[model], budget)  # only what has no answer yet
            if todo := x.missing(items, state):
                return print(f"\nNot finished: {len(todo)} answers of \"{step}\" are missing. {budget.stopped or ''} The same command goes on.") or 1
        return save(base, state["judged"], mark, state["spent_usd"]) or 0


def main(argv=None):  # the arguments of try 1
    with patch.object(be, "check", check):
        return be.main(argv)


if __name__ == "__main__":
    sys.exit(main())
