# compare_prompts.py
# A new prompt against the saved v7 results on the FTC lease: ways B and C, 5 runs each.
#
# usage, from anywhere:
#   python evaluation/compare_prompts.py v9            # compare the saved reports, no calls
#   python evaluation/compare_prompts.py v9 --run      # 20 real calls, writes the v9 report
#
# The rules were set before any result was seen:
#   1. no paragraph goes from concerning to neutral or favorable (most common label)
#   2. paragraph 9 is "home" in all 10 runs
#   3. how many reasons may say how normal a clause is: none for v8, at most 5 for v9
# The calls, the prices and the record of each call are the ones of compare_raters.py.
# If a call is refused, the rest is not sent and nothing is scored.

import argparse
import json
import re
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import compare_raters as cr

V7_REPORT = cr.ROOT / "evaluation" / "reports" / "compare_raters_ftc_2.json"
REPORTS = cr.ROOT / "evaluation" / "reports"
WAYS = ("B", "C")
RUNS = 5
CALLS = {"B": 1, "C": 3}  # per run, on this lease. together 20
SPEND_LIMIT = 0.50  # it was 0.60 for v8

NORMAL_WORDS = re.compile(r"\b(?:un)?(?:standard|common|usual|typical|routine)(?:ly)?\b(?!\s+areas?\b)", re.I)
# not in the rule, only shown: other ways to say the same thing
SIMILAR_WORDS = re.compile(r"\b(?:normal(?:ly)?|customary|ordinary|ordinarily|conventional|expected|often|"
                           r"generally|most leases|many leases)\b", re.I)

_gate = threading.Condition()
_in_flight = []  # the most that each call under way can cost
_stopped = threading.Event()  # set by the first call that fails


def careful_invoke(build_chain, payload, **kwargs):
    """compare_raters.recorded_invoke, but no call beyond the 20 that were agreed, and
    it waits when the calls under way could together pass the limit."""
    ids = re.findall(r'<paragraph id="(.*?)">', payload["paragraphs"])
    ceiling = ((len(cr.raters.load_rules()) + len(payload["paragraphs"])) / 3 * cr.PRICE_IN
               + cr.raters.reply_limit(len(ids)) * cr.PRICE_OUT)
    run = cr.llm._current_run.get()
    with _gate:
        if run.calls_left == 0:
            raise cr.BudgetStop("no second try, only 20 calls were agreed")
        run.calls_left -= 1
        # a list, because one running total is never exactly 0 again after adding and taking
        # away, and then the last call waited for calls that were not there
        _gate.wait_for(lambda: not _in_flight
                       or cr.money["spent"] + sum(_in_flight) + ceiling <= SPEND_LIMIT)
        if _stopped.is_set():
            raise cr.BudgetStop("not sent, because another call failed")
        _in_flight.append(ceiling)
    try:
        return cr.recorded_invoke(build_chain, payload, **kwargs)
    except cr.BudgetStop:
        _stopped.set()
        raise
    except Exception:
        _stopped.set()
        cr.money["spent"] += ceiling  # it may have been billed, so count the most it could cost
        raise
    finally:
        with _gate:
            _in_flight.remove(ceiling)
            _gate.notify_all()


class _CountedRun(cr.llm._Run):
    calls_left = 0


def one_run(way, number, paragraphs):
    _allowed.way = way
    return cr.one_run(way, number, paragraphs)


_allowed = threading.local()


def _new_run():
    run = _CountedRun()
    run.calls_left = CALLS[_allowed.way]
    return run


def run_all():
    """All 10 runs side by side. Temperature is 0 and no run sees another one."""
    paragraphs = cr.split_lease(cr.LEASE_PATH.read_text(encoding="utf-8"))
    cr.SPEND_LIMIT = SPEND_LIMIT
    cr.raters.invoke_with_fallback = careful_invoke
    cr.llm._Run = _new_run
    jobs = [(way, n) for way in WAYS for n in range(1, RUNS + 1)]
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        return list(pool.map(lambda job: one_run(*job, paragraphs), jobs))


# ---------- the comparison ----------

def most_common(values):
    """The most common value, or every value that shares first place."""
    counts = Counter(values)
    top = max(counts.values())
    best = sorted((v for v in counts if counts[v] == top), key=str)
    return best[0] if len(best) == 1 else "tie: " + " / ".join(map(str, best))


def usual_answer(answers):
    """(label, harm). The harm is the most common one of the runs that said concerning."""
    label = most_common([a["label"] for a in answers])
    harms = [a["harm"] for a in answers if a["label"] == "concerning"]
    return label, most_common(harms) if label == "concerning" else None


def compare(v7_runs, new_runs):
    def answers(runs, way):
        runs = [r for r in runs if r["way"] == way]
        return {same[0]["id"]: same for same in zip(*(r["ratings"] for r in runs))}

    rows = []
    for way in WAYS:
        old, new = answers(v7_runs, way), answers(new_runs, way)
        assert list(old) == list(new), "not the same paragraphs"
        for i in old:
            rows.append({"way": way, "id": i, "v7": usual_answer(old[i]), "new": usual_answer(new[i]),
                         "v7_all": [(a["label"], a["harm"]) for a in old[i]],
                         "new_all": [(a["label"], a["harm"]) for a in new[i]]})
    reasons = [(r["way"], r["run"], p["id"], p["reason"] or "") for r in new_runs for p in r["ratings"]]
    nine = [(p["label"], p["harm"]) for r in new_runs for p in r["ratings"] if p["id"] == "9"]
    return {
        # a tie or a missing label is not concerning either, so it counts against the new prompt
        "downgraded": [r for r in rows if r["v7"][0] == "concerning" and r["new"][0] != "concerning"],
        "changed": [r for r in rows if r["v7"] != r["new"]],
        "mixed": [r for r in rows if r["v7"] == r["new"] and set(r["new_all"]) - set(r["v7_all"])],
        "nine": nine, "nine_ok": len(nine) == 10 and set(nine) == {("concerning", "home")},
        "normal_words": [r for r in reasons if NORMAL_WORDS.search(r[3])],
        "similar_words": [r for r in reasons if SIMILAR_WORDS.search(r[3])],
        "reasons": len(reasons), "no_reason": [r[:3] for r in reasons if not r[3]],
    }


def show(new_report):
    v7_runs = json.loads(V7_REPORT.read_text(encoding="utf-8"))["runs"]
    runs = new_report["runs"]
    c = compare(v7_runs, runs)
    calls = [call for r in runs for call in r["calls"]]
    print(f"calls {len(calls)}, failed {sum(k['error'] is not None for k in calls)}, "
          f"cost ${sum(r['cost_usd'] for r in runs):.4f}, "
          f"not checked {[(r['way'], r['run'], r['not_checked']) for r in runs if r['not_checked']]}, "
          f"problems {[(r['way'], r['run'], r['problems']) for r in runs if r['problems']]}")
    print(f"rule 1 {'FAIL' if c['downgraded'] else 'PASS'}: {len(c['downgraded'])} no longer concerning")
    print(f"rule 2 {'PASS' if c['nine_ok'] else 'FAIL'}: {Counter(c['nine'])}")
    print(f"rule 3: {len(c['normal_words'])} of {c['reasons']} reasons have one of the words, to be read by a person")
    for name in ("downgraded", "changed", "mixed"):
        print(f"\n{name}:")
        for r in c[name]:
            print(f"  {r['way']} {r['id']}: {r['v7']} -> {r['new']}\n     v7 {r['v7_all']}\n     new {r['new_all']}")
    for name in ("normal_words", "similar_words", "no_reason"):
        print(f"\n{name}:", *c[name], sep="\n  ")
    return c


def run_check(version):
    """The 20 paid calls. Saves the report, or stops if a call failed."""
    report_path = REPORTS / f"compare_prompts_ftc_{version}.json"
    cr.set_up()
    if cr.tracing_is_enabled():
        raise SystemExit("LangSmith tracing is still on, stopping")
    if report_path.exists():
        raise SystemExit(f"{report_path} already exists, not spending money to overwrite it")
    cr.raters.RULES_PATH = cr.raters.RULES_PATH.with_name(f"clause_classifier_{version}.txt")
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    runs = run_all()
    calls = [call for r in runs for call in r["calls"]]
    failed = [call["error"] for call in calls if call["error"]]
    whole = not failed and len(calls) == RUNS * sum(CALLS.values())
    if not whole:
        report_path = report_path.with_name(f"compare_prompts_ftc_{version}_not_scored.json")
    report = {
        "started_utc": started, "model": cr.llm.DEFAULT_MODEL, "temperature": 0, "backup_model": None,
        "lease": str(cr.LEASE_PATH.relative_to(cr.ROOT)), "prompt": cr.raters.RULES_PATH.name,
        "system_prompt": cr.raters.load_rules(), "compared_with": V7_REPORT.name,
        "price_usd_per_million": {"input": cr.PRICE_IN * 1e6, "output": cr.PRICE_OUT * 1e6},
        "notes": ["All 10 runs ran at the same time, so seconds is not comparable with the v7 report.",
                  "No second try: only 20 calls were agreed."],
        "runs": runs,
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if not whole:
        raise SystemExit(f"not scored: {len(calls) - len(failed)} of 20 calls worked, "
                         f"${sum(r['cost_usd'] for r in runs):.4f} billed. {failed[:2]}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("version", choices=["v8", "v9"])
    parser.add_argument("--run", action="store_true", help="20 real calls, costs money")
    args = parser.parse_args()
    if args.run:
        run_check(args.version)
    show(json.loads((REPORTS / f"compare_prompts_ftc_{args.version}.json").read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
