# sorting.py
# Sorting instead of removing, see accuracy_rules.md. A flag that the second look of try 3 took
# away is not removed: it moves from "read first" to "worth knowing". How long is "read first" then?
#
#   python evaluation/sorting.py     # free. it only counts the saved result of second_look_3.py
#
# The report has only counts and ids.

import os
import sys
from datetime import date
from unittest.mock import patch

if __name__ == "__main__":  # nothing here needs a key, so .env is not read
    os.environ["PYTHON_DOTENV_DISABLED"] = "1"

import second_look_3 as three
from relabel import Problem

sl, ec, jf, lb, pr = three.sl, three.ec, three.jf, three.lb, three.pr

NAME = "sorting_1"
PLAINLY = ("This test can not fail on accuracy, because nothing is removed. The question it answers is how long \"read first\" is.",
           "My guide was written after I saw these documents, so only the exam on the 10 locked documents is fully fair.",
           "In the app \"read first\" is never longer than 12 paragraphs. Here it has no such limit.")


def read_try_3():
    """The report of try 3, checked with the saved answers that it was made from."""
    report, state = sl.read(ec.REPORTS / f"{three.NAME}.json"), sl.read(ec.LOCAL / f"{three.NAME}_answers.json")
    result = report["results"][three.DECIDES]
    gone = {*result["taken_away_unfair"], *result["taken_away_extra"]}
    if report["fingerprint"] != state["fingerprint"] or gone != {i for i, a in state["judged"].items() if a["answer"] == sl.NORMAL}:
        raise Problem("The saved answers of try 3 do not fit its report.")
    return report, gone


def sort(practice, flags, gone, said, today):
    """flags: all that are shown. gone: the ones that move. today: how many flags are shown today."""
    def one_list(some):
        return {"unfair": sum(r["marked"] for r in some), "extra": sum(not r["marked"] for r in some),
                "wanted": [r["key"] for r in some if not r["marked"] and r["label"] == "concerning" and said.get(r["key"]) == jf.YES],
                "whole_contract": three.whole_contract(practice, some)}

    first, also = one_list([r for r in flags if r["key"] not in gone]), one_list([r for r in flags if r["key"] in gone])
    shown = first["unfair"] + first["extra"] + also["unfair"] + also["extra"]
    goals = {
        "a": ("unfair paragraphs in either list", first["unfair"] + also["unfair"], f"{lb.CATCH} or more", first["unfair"] + also["unfair"] >= lb.CATCH),
        "b": ("warnings I want in either list", len(first["wanted"] + also["wanted"]), f"{three.LEFT}", len(first["wanted"] + also["wanted"]) == three.LEFT),
        "c": ('extra flags in "read first"', first["extra"], f"{lb.EXTRA} or fewer", first["extra"] <= lb.EXTRA),
        "d": ('unfair paragraphs in "read first"', first["unfair"], f"{lb.CATCH} or more", first["unfair"] >= lb.CATCH),
        "e": ("flags shown in all", shown, f"{max(today, len(flags))} or more", shown >= max(today, len(flags)))}
    return {"goals": {k: dict(zip(("what", "found", "goal", "reached"), g)) for k, g in goals.items()}, "read_first": first, "worth_knowing": also,
            "moved_unfair": [r["key"] for r in flags if r["key"] in gone and r["marked"]]}


def show(report):
    for version, r in report["results"].items():
        print(f"\n{version}{'' if version == report['only_this_counts'] else ', only for information'}")
        for k, g in r["goals"].items():
            print(f"  {k}) {g['what']:36}{g['found']:>5}   goal {g['goal']:14}{'reached' if g['reached'] else 'NOT REACHED'}")
        print(f"  Of the {three.LEFT} that I want, {len(r['read_first']['wanted'])} are in \"read first\" and {len(r['worth_knowing']['wanted'])} in \"worth knowing\".")
    r = report["results"][report["only_this_counts"]]
    lists = [report["today"], r["read_first"]["whole_contract"], r["worth_knowing"]["whole_contract"]]
    print(f"\n{'Flags in the whole document. AN ESTIMATE':44}{'today':>8}{'read first':>12}{'worth knowing':>15}")
    for name, d in lists[0]["documents"].items():
        a, b, c = (round(w["documents"][name]["on_marked"] + w["documents"][name]["on_others"]) for w in lists)
        print(f"  {f'{name}, {d['paragraphs']} paragraphs':42}{a:>8}{b:>12}{c:>15}")
    a, b, c = (w["flags"] for w in lists)
    print(f"  {'all 9 together':42}{a:>8}{b:>12}{c:>15}\n\n" + "\n".join(report["plainly"]) + f"\nSaved in evaluation/reports/{NAME}.json.")


def main():
    try:
        try_3, gone = read_try_3()
        practice = pr.load()
        rows = pr.rated_rows(practice)
        with patch.object(jf.jp, "read_answers", three.read_changed):
            said = sl.my_answers()
        today = [r for r in rows if r["label"] == "concerning"]
        flags = [r for r in rows if r in today or r["key"] in try_3["added_by_legal_bert"]]
        report = {
            "check": "sorting instead of removing, with the saved result of second look try 3", "date": date.today().isoformat(), "cost_usd": 0,
            "from": {"report": f"{three.NAME}.json", "fingerprint": try_3["fingerprint"]}, "plainly": PLAINLY, "only_this_counts": three.DECIDES,
            "results": {three.DECIDES: sort(practice, flags, gone, said, len(today)), "Gemini": sort(practice, today, gone, said, len(today))},
            "today": three.whole_contract(practice, today)}
    except Problem as e:
        print(e)
        return 1
    ec.ft.write(ec.REPORTS / f"{NAME}.json", report)
    show(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
