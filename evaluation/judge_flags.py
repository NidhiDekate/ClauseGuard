# judge_flags.py
# The app flagged 60 of 133 paragraphs that the experts had not marked. Which of these flags
# would a normal person want? People answer that on a page, and this counts their answers.
#
# usage, from anywhere:
#   python evaluation/judge_flags.py --page            # makes the page
#   python evaluation/judge_flags.py FILE [FILE ...]   # counts the answers of one or more people
#
# The page shows 80 paragraphs: 50 that the app flagged, 20 that it did not, and 10 of these
# 70 a second time, to see how sure a person is. The page itself does not say any of this.
# Everybody gets the same 80 in the same order. None of them was marked by the experts.
#
# It reads the file of practice_results.py, never the splitter. No models, no cost.
# The report has counts and ids. No names, no notes and no text.

import argparse
import json
import random
import sys
from collections import Counter
from itertools import combinations

import expert_check as ec
import judge_page as jp
import practice_results as pr
from relabel import Problem

SEED = 2028
FLAGGED, QUIET, TWICE = 50, 20, 10
APART = 35  # at least this many places between the first and the second time
PAGE = "warn_me_1"
YES, NO, UNSURE = "yes", "no", "not sure"
NOT_A_HEADING = {"LindenLab piece 38"}  # "Return to top", a link of the website
REPORT = "judge_flags.json"
QUIET_GROUP = "not flagged"


def key_path():
    return ec.LOCAL / "warn_me_key.json"


def choose(rows):
    """[row] in the order of the page. Ten of them are in it twice."""
    dice = random.Random(SEED)
    others = [r for r in rows if not r["marked"]]
    flagged = pr.draw([r for r in others if r["label"] == "concerning"], FLAGGED, dice)
    order = flagged + pr.draw([r for r in others if r["label"] != "concerning"], QUIET, dice)
    dice.shuffle(order)
    # the first time in the first part, so there is room for the second time
    for place in sorted(dice.sample(range(len(order) - APART), TWICE)):
        order.insert(dice.randint(place + APART, len(order)), order[place])
    return order


def make_page(name, page, file, items):
    """The page that asks "Do you want a warning?" about these items. Returns its path."""
    path = jp.FOLDER / name
    jp.make_page(path, {
        "page": page, "file": file, "title": "Would you want a warning?", "from": jp.FROM,
        "intro": [f"You see {len(items)} short pieces from the terms of websites and apps, one at a time. "
                  "For each one, say if you would want a warning about it.",
                  "Think of yourself, not of the law. There are no right or wrong answers. You can stop and go on later."],
        "question": "You are about to accept this. Do you want a warning about this paragraph?",
        "answers": [{"value": YES, "text": "Yes, warn me"}, {"value": NO, "text": "No, this is normal"},
                    {"value": UNSURE, "text": "Not sure"}],
        "items": items})
    return path


def make():
    order = choose(pr.rated_rows())
    codes = jp.codes(len(order), random.Random(f"{SEED} ids"))
    items = [{"id": code, "heading": "" if r["key"] in NOT_A_HEADING else jp.heading_to_show(r["text"], r["heading"]),
              "lead": r["lead_in"], "text": r["text"]} for code, r in zip(codes, order)]
    path = make_page("warn_me.html", PAGE, "warn_me_answers", items)
    ec.ft.write(key_path(), {
        "about": "What each id of warn_me.html is. Do not send this to the people who fill it in.", "page": PAGE, "seed": SEED,
        "items": {code: {"key": r["key"], "flagged": r["label"] == "concerning", "harm": r["harm"]} for code, r in zip(codes, order)}})
    return path


def read_key():
    if not key_path().exists():
        raise Problem("The list of ids is not there. Make the page first: python evaluation/judge_flags.py --page")
    return json.loads(key_path().read_text(encoding="utf-8"))["items"]


# ---------- the counts ----------

def _group(item):
    return (item["harm"] or "no harm given") if item["flagged"] else QUIET_GROUP


def _tally(answers):
    found = Counter(answers)
    return {"want": found[YES], "do_not_want": found[NO], "not_sure": found[UNSURE]}


def _with_groups(rows, count):
    """count() of all of them, and by harm. rows are (group, value)."""
    groups = [*ec.raters.AGREEMENT_HARMS, "no harm given", QUIET_GROUP]
    return {"all": count([v for _, v in rows]),
            "by_harm": {g: count([v for group, v in rows if group == g]) for g in groups if any(group == g for group, _ in rows)}}


def places_of(key):
    """{paragraph: its ids, in the order of the page}"""
    places = {}
    for code, item in key.items():
        places.setdefault(item["key"], []).append(code)
    return places


def first_answers(key, answers):
    """{paragraph: answer}. For one that came twice, the first time counts."""
    return {name: answers[codes[0]][0] for name, codes in places_of(key).items() if codes[0] in answers}


def one_person(key, answers):
    items = {item["key"]: item for item in key.values()}
    said = first_answers(key, answers)
    twice = [(_group(items[name]), answers[codes[0]][0] == answers[codes[1]][0])
             for name, codes in places_of(key).items() if len(codes) == 2 and set(codes) <= set(answers)]
    return {
        "answered": len(answers), "of": len(key),
        "same_answer_twice": _with_groups(twice, lambda some: {"same": sum(some), "of": len(some)}),
        "flagged": _with_groups([(_group(items[n]), a) for n, a in said.items() if items[n]["flagged"]], _tally),
        "not_flagged": _tally(a for n, a in said.items() if not items[n]["flagged"]),
        "flagged_not_wanted_ids": [n for n, a in said.items() if items[n]["flagged"] and a == NO],
        "quiet_but_wanted_ids": [n for n, a in said.items() if not items[n]["flagged"] and a == YES]}


def _compare(answers):
    """What the answers of some people about one paragraph are together."""
    return "not_sure" if UNSURE in answers else "agree" if len(set(answers)) == 1 else "differ"


def together(key, people):
    items = {item["key"]: item for item in key.values()}
    said = [first_answers(key, answers) for answers in people]

    def compare(some):
        rows = {n: _compare([s[n] for s in some]) for n in items if all(n in s for s in some)}

        def count(values):
            found = Counter(values)
            return {"agree": found["agree"], "differ": found["differ"], "not_sure": found["not_sure"], "of": len(values)}
        return rows, _with_groups([(_group(items[n]), v) for n, v in rows.items()], count)

    rows, counts = compare(said)
    return {"everybody": counts,
            "pairs": {f"person {a + 1} and person {b + 1}": compare([said[a], said[b]])[1]["all"]
                      for a, b in combinations(range(len(said)), 2)} if len(said) > 2 else {},
            "differ_ids": [n for n, v in rows.items() if v == "differ"],
            "not_sure_ids": [n for n, v in rows.items() if v == "not_sure"]}


def make_report(key, people):
    return {"check": "do people want these warnings", "page": PAGE, "model": pr.MODEL,
            "about": "A paragraph that came twice counts one time, with the first answer.",
            "people": {f"person {n}": one_person(key, answers) for n, answers in enumerate(people, 1)},
            "together": together(key, people) if len(people) > 1 else None}


# ---------- the screen ----------

def show(report, names):
    def line(words, t):
        print(f"  {words:32}{t['want']:>4} want it{t['do_not_want']:>5} do not{t['not_sure']:>5} not sure")

    for (person, r), name in zip(report["people"].items(), names):
        print(f"\n{person} ({name}): {r['answered']} of {r['of']} answered")
        twice = r["same_answer_twice"]
        print(f"  the same answer the second time: {twice['all']['same']} of {twice['all']['of']}")
        for harm, t in twice["by_harm"].items():
            print(f"    {harm:30}{t['same']:>4} of {t['of']}")
        line("flagged by the app", r["flagged"]["all"])
        for harm, t in r["flagged"]["by_harm"].items():
            line(f"  {harm}", t)
        line("not flagged by the app", r["not_flagged"])
    if both := report["together"]:
        def agree(words, t):
            print(f"  {words:32}{t['agree']:>4} agree{t['differ']:>5} do not{t['not_sure']:>5} with a \"not sure\", of {t['of']}")
        print("\nall people together")
        agree("all paragraphs", both["everybody"]["all"])
        for harm, t in both["everybody"]["by_harm"].items():
            agree(f"  {harm}", t)
        for pair, t in both["pairs"].items():
            agree(pair, t)
        print(f"  they do not agree about: {', '.join(both['differ_ids']) or 'nothing'}")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="*", metavar="FILE", help="the answers that people downloaded")
    parser.add_argument("--page", action="store_true", help="make the page")
    args = parser.parse_args(argv)
    try:
        if args.page:
            print(f"Made: {make()}\nThe list that says what each id is stays in data/processed/claudette/{key_path().name}. Do not send it.")
            return 0
        if not args.files:
            raise Problem("Give the files with the answers, or --page to make the page.")
        key = read_key()
        people = [jp.read_answers(f, PAGE, key, (YES, NO, UNSURE)) for f in args.files]
        report = make_report(key, people)
        show(report, [jp.Path(f).name for f in args.files])
        ec.ft.write(ec.REPORTS / REPORT, report)
        print(f"\nThe counts and ids are in evaluation/reports/{REPORT}, without names.")
        return 0
    except Problem as e:
        print(e)
        return 1


if __name__ == "__main__":
    sys.exit(main())
