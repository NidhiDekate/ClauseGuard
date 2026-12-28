# second_look_3.py
# Idea B of accuracy_rules.md, try 3 of 3, the last one. Two things differ from try 2
# (second_look_2.py): the second look gets my own guide, warning_guide.txt, and all my answers as
# examples, not only the similar ones. 7 of my answers changed before this try, see CHANGED.
#
#   python evaluation/second_look_3.py                   # the free checks, the calls and the cost
#   python evaluation/second_look_3.py --run --most 2    # real calls. the same command goes on
#
# It runs one time. When the report is there, both commands only show it.
# The texts and answers stay in data/processed/. The report has only counts and ids.

import argparse
import os
import sys
from unittest.mock import patch

if __name__ == "__main__" and "--run" not in sys.argv:  # the plan needs no key, so .env is not read
    os.environ["PYTHON_DOTENV_DISABLED"] = "1"

import second_look_2 as two
from relabel import Problem

sl, ec, jf, lb, pr = two.sl, two.ec, two.jf, two.lb, two.pr

# set before any result of this try was seen
NAME = "second_look_3"
CHANGED = {jf.PAGE: ("swfr3", "tvx9c", "k9t8q", "bpqp9"), two.PAGE: ("v8h96", "z5h64", "bm7gs")}  # from warn to normal
EXAMPLES = {sl.WARN: 42, sl.NORMAL: 87}  # with the changed answers
LEFT, WANTED = 17, 15  # of the 21 extra flags that I wanted, 17 are left, and 15 of them must stay
DECIDES = "with Legal-BERT"
GUIDE = ec.cr.ROOT / "evaluation" / "warning_guide.txt"
GROUPS = GUIDE.parent / "datasets" / "extra_flag_groups.json"

BEFORE, END = sl.RULES.split("Return only JSON:")
RULES = f"""{BEFORE}All the examples are answers of one person. The same person wrote this guide:

<guide>
{GUIDE.read_text(encoding="utf-8").strip()}
</guide>

When the guide and an example do not agree, the example wins. When you are not sure, answer "warn".

Return only JSON:{END}"""

read_as_saved, count_as_before = jf.jp.read_answers, sl.results


def read_changed(file, page, ids, allowed):
    """read_answers() with my changed answers. The files stay as they are."""
    said = read_as_saved(file, page, ids, allowed)
    for code in CHANGED[page]:
        if (old := said.get(code, ("missing",))[0]) != jf.YES:
            raise Problem(f'The old answer of {code} in {page} must be "{jf.YES}", and it is "{old}". Nothing was sent.')
    return said | {code: (jf.NO, said[code][1]) for code in CHANGED[page]}


def all_examples(flags, known):
    """The items of sl.add_examples(), but each with all my answers, in one order. Never one from its own document."""
    return [{"id": r["key"], "text": r["text"], "context": sl.x.seen(r), "examples": [e for e in known if e["document"] != r["document"]]}
            for r in flags]


def whole_contract(practice, flags):
    """An estimate. All marked paragraphs were rated, but only a random part of the others, so an
    extra flag stands for more than one."""
    documents = {}
    for d in practice:
        rated = [p["rated"]["marked"] for p in d["paragraphs"] if "rated" in p]
        mine = [r["marked"] for r in flags if r["document"] == d["name"]]
        others = len(d["paragraphs"]) - sum(rated)
        documents[d["name"]] = {"paragraphs": len(d["paragraphs"]), "on_marked": sum(mine),
                                "on_others": round(mine.count(False) * others / rated.count(False), 1)}
    marked, extra = (sum(d[k] for d in documents.values()) for k in ("on_marked", "on_others"))
    return {"about": "An estimate, from a random part of the paragraphs that the experts did not mark.", "documents": documents,
            "flags": round(marked + extra), "on_marked": marked, "percent_on_marked": round(100 * marked / (marked + extra))}


def by_group(flags):
    groups = sl.read(GROUPS)["groups"]
    extra = [r["key"] for r in flags if not r["marked"]]
    if lost := set(extra) - {k for keys in groups.values() for k in keys}:
        raise Problem(f"These extra flags are in no group: {', '.join(sorted(lost))}.")
    return {group: sum(k in keys for k in extra) for group, keys in groups.items()}


def show_checks(columns):
    """columns: {title: {"whole_contract", "extra_by_group"}}"""
    def line(words, values):
        print(f"{words:44}" + "".join(f"{v:>12}" for v in values))

    checks = list(columns.values())
    line("\nFlags in the whole document. AN ESTIMATE", columns)
    for name in checks[0]["whole_contract"]["documents"]:
        places = [c["whole_contract"]["documents"][name] for c in checks]
        line(f"  {name}, {places[0]['paragraphs']} paragraphs", [round(p["on_marked"] + p["on_others"]) for p in places])
    line("  all 9 together", [c["whole_contract"]["flags"] for c in checks])
    line("  of these, marked by the experts", [f"{c['whole_contract']['on_marked']} ({c['whole_contract']['percent_on_marked']}%)" for c in checks])
    line("\nExtra flags, by what they are about", columns)
    for group in checks[0]["extra_by_group"]:
        line(f"  {group}", [c["extra_by_group"][group] for c in checks])


def show_counts(words, r):
    print(f"{words:34}{r['after']['caught']:>8}{r['after']['extra']:>8}{r['wanted_of_the_17']:>13}{r['wanted_of_the_21_old_answers']:>18}")


def show(report, name):
    new, again = report["results"][DECIDES], report["try_2_again"]
    show_checks({"today": report["today"], "try 3": new})
    print(f"\n{'':34}{'caught':>8}{'extra':>8}{f'wanted of {LEFT}':>13}{'old count, of 21':>18}\n"
          f"{'goals':34}{f'{lb.CATCH}+':>8}{f'{lb.EXTRA}-':>8}{f'{WANTED}+':>13}")
    show_counts("try 3, with Legal-BERT", new)
    show_counts("try 3, only Gemini, for information", report["results"]["Gemini"])
    show_counts("try 2 again, only to compare", again)
    print(f"\nTRY 3 {'PASSED' if new['goals_reached'] else 'DID NOT PASS'}. No clear answer, so the flag stays: {len(report['no_clear_answer'])}. "
          f"Cost ${report['cost_usd']:.2f}. Saved in evaluation/reports/{name}.json.")
    return 0


def third_look(run, most):
    if (done := ec.REPORTS / f"{NAME}.json").exists():
        print("Try 3 has already run. It runs only once.")
        return show(sl.read(done), NAME)
    practice, old = pr.load(), sl.my_answers()
    rows = pr.rated_rows(practice)
    with patch.object(jf.jp, "read_answers", read_changed):
        said, known = sl.my_answers(), two.new_answers()
    known = sl.my_examples(rows, said) + known
    scores, cutoff, added = sl.legal_bert(rows)
    today = [r for r in rows if r["label"] == "concerning"]
    flags = [r for r in rows if r["label"] == "concerning" or r["key"] in added]
    examples = {a: sum(k["answer"] == a for k in known) for a in EXAMPLES}
    left = sl.count(today, said)["wanted"]
    if (examples, left) != (EXAMPLES, LEFT):
        raise Problem(f"There must be {EXAMPLES} answers and {LEFT} wanted flags, and there are {examples} and {left}.")
    stay, last = [r["key"] for r in flags if scores[r["key"]] >= cutoff], sl.read(ec.REPORTS / f"{two.NAME}.json")
    if stay != last["stay_because_of_the_score"]:
        raise Problem("The flags that stay because of the score are not the ones of try 2.")

    def checks(some):
        return {"whole_contract": whole_contract(practice, some), "extra_by_group": by_group(some)}

    def results(some, answers_of_mine, answers):
        r = count_as_before(some, answers_of_mine, answers)
        return r | {"wanted_of_the_17": r.pop("wanted_of_the_21"),
                    "wanted_of_the_21_old_answers": count_as_before(some, old, answers)["wanted_of_the_21"],
                    **checks([f for f in some if answers[f["key"]] != sl.NORMAL])}

    with patch.multiple(sl, RULES=RULES, WANTED=WANTED, results=results, show=show):  # its calls, its money and its report
        gone = last["results"][DECIDES]
        again = results(flags, said, dict.fromkeys((r["key"] for r in flags), sl.WARN)
                        | dict.fromkeys([*gone["taken_away_unfair"], *gone["taken_away_extra"]], sl.NORMAL))
        again = {"about": "Try 2 with my changed answers, only to compare. It does not count as a pass."} | again
        del again["goals_reached"]
        if not run:
            show_checks({"today": checks(today)})
            print(f"\n{'':34}{'caught':>8}{'extra':>8}{f'wanted of {LEFT}':>13}{'old count, of 21':>18}")
            show_counts("try 2 again, only to compare", again)
        print(f"\nB, try 3: {len(stay)} flags stay because of the score. My answers: {examples[sl.WARN]} warn, {examples[sl.NORMAL]} normal.")
        return sl.look_again(NAME, "", flags, added, said, all_examples([r for r in flags if r["key"] not in stay], known), run, most,
                             check="idea B: a second look with my guide and all my answers as examples, try 3 of 3", only_this_counts=DECIDES,
                             stay_because_of_the_score=stay, examples=examples, changed_to_normal=[c for codes in CHANGED.values() for c in codes],
                             today=checks(today), try_2_again=again)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--most", type=float, metavar="DOLLARS")
    try:
        return third_look(**vars(parser.parse_args(argv)))
    except Problem as e:
        print(e)
        return 1


if __name__ == "__main__":
    sys.exit(main())
