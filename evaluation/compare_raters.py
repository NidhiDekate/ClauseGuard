# compare_raters.py
# Batch 3: src/raters.py on the FTC lease, 5 runs of each way (A, B and C), prompt v7.
#
# usage, from anywhere:
#   python evaluation/compare_raters.py          # cost estimate only, no calls
#   python evaluation/compare_raters.py --run    # real calls, writes the report
#
# This runs the raters as the app would, second try included, but with no backup
# model: a run half on another model would be scored under the wrong name.
# It counts. It does not say which way is better.

import argparse
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src" / "rag")]

import llm  # noqa: E402
import raters  # noqa: E402
from langsmith.utils import tracing_is_enabled  # noqa: E402
from splitter import split_lease  # noqa: E402

LEASE_PATH = ROOT / "data" / "sample_docs" / "ftc_lease_sample.txt"
# the first run is in compare_raters_ftc.json. v7 had another open_cost rule then.
REPORT_PATH = ROOT / "evaluation" / "reports" / "compare_raters_ftc_2.json"
WATCHED = ("1", "9")
WAYS = tuple(raters.PARAGRAPHS_PER_CALL)
RUNS = 5

# USD per token. OpenRouter's public price list, checked 2026-12-23
PRICE_IN, PRICE_OUT = 0.75e-6, 3.75e-6
SPEND_LIMIT = 1.05

# output tokens per paragraph in the first run, compare_raters_ftc.json, thinking
# included. each way rated 15 paragraphs 5 times. C has never run, so it is a guess
# halfway between the two.
PAST_OUT = {"A": 85_014 / 75, "B": 37_461 / 75}
PAST_OUT["C"] = (PAST_OUT["A"] + PAST_OUT["B"]) / 2

money = {"spent": 0.0, "reserved": 0.0}
_lock = threading.Lock()
_real_invoke = raters.invoke_with_fallback


class BudgetStop(Exception):
    pass


def scrub(text):
    """Error text with every secret in the environment removed."""
    for name, value in os.environ.items():
        if value and len(value) >= 8 and re.search(r"KEY|TOKEN|SECRET|PASSWORD", name.upper()):
            text = text.replace(value, "[hidden]")
    return re.sub(r"\s+", " ", re.sub(r"\b(sk|gsk|pcsk|hf|lsv2)[-_][\w-]{6,}", "[hidden]", text))[:300]


def recorded_invoke(build_chain, payload, **kwargs):
    """invoke_with_fallback, plus a record of the call in the run it belongs to.
    Nothing is sent if the longest possible reply could pass the limit."""
    text = payload["paragraphs"]
    ids = re.findall(r'<paragraph id="(.*?)">', text)
    room = raters.reply_limit(len(ids))
    # chars / 3 overstates English input tokens, so this is a ceiling
    ceiling = (len(raters.load_rules()) + len(text)) / 3 * PRICE_IN + room * PRICE_OUT
    record = {"ids": ids, "error": None, "reply": None, "input_tokens": 0, "output_tokens": 0,
              "finish_reason": None, "cost_usd": 0.0, "billed_usd": None}
    start = time.monotonic()
    try:
        with _lock:
            if money["spent"] + money["reserved"] + ceiling > SPEND_LIMIT:
                ceiling = 0.0
                raise BudgetStop(f"could pass the ${SPEND_LIMIT:.2f} limit")
            money["reserved"] += ceiling
        reply = _real_invoke(build_chain, payload, **kwargs)
        usage, meta = reply.usage_metadata or {}, reply.response_metadata or {}
        record.update(reply=str(reply.text), finish_reason=meta.get("finish_reason"),
                      input_tokens=usage.get("input_tokens", 0), output_tokens=usage.get("output_tokens", 0),
                      billed_usd=(meta.get("token_usage") or {}).get("cost"))
        record["cost_usd"] = record["input_tokens"] * PRICE_IN + record["output_tokens"] * PRICE_OUT
        return reply
    except Exception as e:
        record["error"] = scrub(f"{type(e).__name__}: {e}")
        raise
    finally:
        record["seconds"] = round(time.monotonic() - start, 2)
        with _lock:
            money["reserved"] -= ceiling
            money["spent"] += record["billed_usd"] or record["cost_usd"]
            llm._current_run.get().calls.append(record)


def set_up():
    """One model, no backup, no tracing. Not at import, so that a test which
    imports this file does not change the settings of the other tests."""
    os.environ.update({"CLAUSEGUARD_MODEL": llm.DEFAULT_MODEL, "CLAUSEGUARD_PROVIDER": llm.DEFAULT_PROVIDER})
    for name in ("LANGSMITH_TRACING", "LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING", "LANGCHAIN_TRACING_V2"):
        os.environ[name] = "false"
    llm.FALLBACK_MODEL = ""
    raters.invoke_with_fallback = recorded_invoke


def one_run(way, number, paragraphs):
    with llm.fallback_run():  # the worker threads know this run, so each call finds its own list
        calls = llm._current_run.get().calls = []
        start = time.monotonic()
        result = raters.rate_lease(paragraphs, way)
        seconds = time.monotonic() - start
    ratings = result.ratings
    run = {
        "way": way, "run": number, "seconds": round(seconds, 1),
        "not_checked": [r.id for r in ratings if r.label is None],
        "worst_first": [r.id for r in raters.concerning_worst_first(ratings)],
        "topics_not_found": raters.topics_not_found(ratings),
        "cost_usd": sum(c["billed_usd"] or c["cost_usd"] for c in calls),
        "problems": [{**p, "detail": p["detail"] and scrub(p["detail"])} for p in result.problems],
        "ratings": [{k: v for k, v in r._asdict().items() if k != "text"} for r in ratings],
        "calls": calls,
    }
    print(f"  {way} run {number}: {run['seconds']}s, {len(calls)} calls, "
          f"{len(run['not_checked'])} not checked, ${run['cost_usd']:.4f}", flush=True)
    return run


def run_all(runs=RUNS):
    """All ways side by side, each one run at a time. On the FTC lease that is at most
    10 calls at once: 6 of A, 1 of B, 3 of C."""
    paragraphs = split_lease(LEASE_PATH.read_text(encoding="utf-8"))
    with ThreadPoolExecutor(max_workers=len(WAYS)) as lanes:
        done = lanes.map(lambda way: [one_run(way, n, paragraphs) for n in range(1, runs + 1)], WAYS)
        return [run for lane in done for run in lane]


# ---------- what is counted ----------

def changes_between(runs):
    """({id: labels}, {id: harms}) of the paragraphs where they were not the same in
    every run. The harm is only compared between runs that said concerning."""
    labels, harms = {}, {}
    for same in zip(*(r["ratings"] for r in runs)):
        if len({r["label"] for r in same}) > 1:
            labels[same[0]["id"]] = [r["label"] for r in same]
        if len({r["harm"] for r in same if r["label"] == "concerning"}) > 1:
            harms[same[0]["id"]] = [r["harm"] for r in same]
    return labels, harms


def summarise(runs, way):
    runs = [r for r in runs if r["way"] == way]
    labels, harms = changes_between(runs)

    def per_run(count):
        return [count(r) for r in runs]

    def harm_count(harm):
        return per_run(lambda r: sum(p["label"] == "concerning" and p["harm"] == harm for p in r["ratings"]))

    return {
        "not_checked": per_run(lambda r: r["not_checked"]),
        "watched": {i: [p["label"] for r in runs for p in r["ratings"] if p["id"] == i] for i in WATCHED},
        "label_changes": labels, "harm_changes": harms,
        "concerning": per_run(lambda r: len(r["worst_first"])),
        "harms": {harm or "none given": harm_count(harm) for harm in (*raters.HARMS, None)},
        "not_found": per_run(lambda r: r["topics_not_found"]),
        "calls": per_run(lambda r: len(r["calls"])),
        "failed_calls": per_run(lambda r: sum(c["error"] is not None for c in r["calls"])),
        "problems": per_run(lambda r: [(p["kind"], p["ids"]) for p in r["problems"]]),
        "cost_usd": per_run(lambda r: round(r["cost_usd"], 4)),
        "seconds": per_run(lambda r: r["seconds"]),
    }


def estimate():
    paragraphs = split_lease(LEASE_PATH.read_text(encoding="utf-8"))
    by_id = {p.id: p for p in paragraphs}
    total = 0
    for way in WAYS:
        groups = raters.in_groups(paragraphs, way)
        sent = sum(len(raters.load_rules()) + len(raters._as_input(g, by_id)) for g in groups) / 4
        out = len(paragraphs) * PAST_OUT[way]
        cost = RUNS * (sent * PRICE_IN + out * PRICE_OUT)
        total += cost
        print(f"  {way}: {RUNS * len(groups)} calls, ${cost:.3f}")
    print(f"estimated cost ${total:.2f}. no call is sent if it could pass ${SPEND_LIMIT:.2f}")
    return total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true", help="real calls, costs money")
    args = parser.parse_args()
    set_up()
    if tracing_is_enabled():
        raise SystemExit("LangSmith tracing is still on, stopping")
    expected = estimate()
    if not args.run:
        return
    if expected >= SPEND_LIMIT:
        raise SystemExit("the estimate is not under the limit, stopping")
    if REPORT_PATH.exists():
        raise SystemExit(f"{REPORT_PATH} already exists, not spending money to overwrite it")

    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    runs = run_all()
    report = {
        "started_utc": started, "model": llm.DEFAULT_MODEL, "temperature": 0, "backup_model": None,
        "lease": str(LEASE_PATH.relative_to(ROOT)), "prompt": raters.RULES_PATH.name,
        "system_prompt": raters.load_rules(), "estimated_cost_usd": round(expected, 4),
        "price_usd_per_million": {"input": PRICE_IN * 1e6, "output": PRICE_OUT * 1e6},
        "notes": ["All ways ran at the same time, each one run at a time.",
                  f"One run sends at most {raters.WORKERS} calls at a time. seconds is real waiting time.",
                  "A paragraph with no complete rating was asked once more, as in the app."],
        "summary": {way: summarise(runs, way) for way in WAYS}, "runs": runs,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"saved to {REPORT_PATH.relative_to(ROOT)}, total ${sum(r['cost_usd'] for r in runs):.4f}")


if __name__ == "__main__":
    main()
