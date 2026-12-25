# final_test.py
# The frozen test of the every-clause app: ways B and C on the rows I labelled, one time.
#
# usage, from anywhere:
#   python evaluation/final_test.py          # only a look: rows, calls, cost, what is left on the key
#   python evaluation/final_test.py --run    # the paid test. the same command continues a stopped one
#
# The rules were set before any result was seen. They are in RULES and printed with the result.
#
# It rates as the app does, and also asks once more about a row that came back without a
# complete rating. The one difference: there is no backup model, so a call that fails
# stops the test, and a test that is not whole is never scored.
#
# The lease is copyrighted. Everything about a single row stays in notes/, which git
# ignores. The report in evaluation/reports/ has only counts.

import argparse
import fcntl
import hashlib
import io
import json
import math
import os
import re
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext, redirect_stdout
from datetime import date

import httpx

import compare_raters as cr
from relabel import COLUMNS, LABELS, NOTES, UNSURE, Problem, read_csv
from splitter import Paragraph

raters = cr.raters

SOURCE = NOTES / "pa_private_labels.csv"
SAVED = NOTES / "final_test_runs.json"  # every finished run, and what was spent
FULL = NOTES / "final_test_full.json"   # the result of every row
LOCK = NOTES / "final_test.lock"
V9_REPORT = cr.ROOT / "evaluation" / "reports" / "compare_prompts_ftc_v9.json"
PUBLIC = cr.ROOT / "evaluation" / "reports" / "final_test.json"

ROWS, WAYS, RUNS = 84, ("B", "C"), 5
MODEL = "google/gemini-3.6-flash"
PROMPT_VERSION = "v9"
# of the prompt as it is sent, topics included. the same text is in V9_REPORT
PROMPT_SHA256 = "cda99bb2bd28d281013a8777b31a2dc07597bd59363c8b322fb4fc848d4614e5"
MARGIN = 1.3  # it may cost the expected amount plus 30%, never more
SAFER_FIRST = (*raters.LABELS, None)  # None is not checked
WORST_HARM_FIRST = (*raters.HARMS, None)

RULES = """The rules, set before the test:
  - The label of a row is the most common one of 5 runs. In a tie the safer one counts:
    concerning first, then neutral.
  - The winner is the way that misses fewer of my concerning rows. If they are within 1, it is C.
  - The app is ready if the winner catches at least 90% of my concerning rows."""


class NotSent(Exception):
    pass


# ---------- before it runs ----------

def joined(row):
    """The heading on its own line above the text, as in a paragraph of split_lease()."""
    heading, text = row["heading"].strip(), row["text"].strip()
    if not heading or text.split("\n")[0].strip() == heading:
        return text
    return f"{heading}\n{text}"


def read_rows():
    """(rows with label and harm cleaned, their paragraphs, what is wrong with them)"""
    rows = read_csv(SOURCE, COLUMNS)
    for row in rows.values():
        row["label"] = LABELS.get(row["label"].strip().casefold())
        if "harm" in row:
            row["harm"] = row["harm"].strip().lower()

    def ids(test):
        return ", ".join(i for i, row in rows.items() if test(i, row))

    concerning = [row for row in rows.values() if row["label"] == "concerning"]
    same_id = Counter(raters._plain_id(i) for i in rows)
    checks = [
        (len(rows) != ROWS and str(len(rows)), "There are {} rows, not " + f"{ROWS}."),
        (ids(lambda i, r: r["label"] in (None, UNSURE)), "The label is UNSURE or unknown in: {}."),
        (not concerning and "no", "There are {} concerning rows, so nothing could be caught."),
        (ids(lambda i, r: not r["text"].strip()), "The text is empty in: {}."),
        (ids(lambda i, r: re.search(r'["<>\n]', i) or same_id[raters._plain_id(i)] > 1),
         "The app could not tell the answers for these ids apart: {}."),
        (ids(lambda i, r: "harm" in r and r["label"] == "concerning" and r["harm"] not in raters.HARMS),
         f"A concerning row needs a harm ({', '.join(raters.HARMS)}). It is missing or unknown in: {{}}."),
    ]
    paragraphs = [Paragraph(i, joined(row)) for i, row in rows.items()]
    return rows, paragraphs, [text.format(found) for found, text in checks if found]


def prompt_problems():
    if raters.RULES_PATH.name != f"clause_classifier_{PROMPT_VERSION}.txt":
        return [f"The app's prompt is {raters.RULES_PATH.name}, not {PROMPT_VERSION}."]
    if hashlib.sha256(raters.load_rules().encode()).hexdigest() != PROMPT_SHA256:
        return [f"The {PROMPT_VERSION} prompt, or its list of topics, has been changed."]
    if cr.llm.DEFAULT_MODEL != MODEL:
        return [f"The app's model is {cr.llm.DEFAULT_MODEL}, not {MODEL}."]
    return []


def estimate(paragraphs):
    """({way: calls}, expected cost). The input is counted on these rows. The output is
    what one paragraph took, thinking included, in the v9 check on the FTC lease."""
    past = [(r["way"], c) for r in json.loads(V9_REPORT.read_text(encoding="utf-8"))["runs"] for c in r["calls"]]
    by_id = {p.id: p for p in paragraphs}
    calls, cost = {}, 0
    for way in WAYS:
        groups = raters.in_groups(paragraphs, way)
        sent = sum(len(raters.load_rules()) + len(raters._as_input(g, by_id)) for g in groups) / 4
        out = (sum(c["output_tokens"] for w, c in past if w == way)
               / sum(len(c["ids"]) for w, c in past if w == way) * len(paragraphs))
        calls[way] = RUNS * len(groups)
        cost += RUNS * (sent * cr.PRICE_IN + out * cr.PRICE_OUT)
    return calls, cost


def key_left():
    """Dollars left on the OpenRouter key, None when it has no limit. This is free."""
    try:
        reply = httpx.get("https://openrouter.ai/api/v1/key", timeout=20,
                          headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"})
        reply.raise_for_status()
        left = reply.json()["data"]["limit_remaining"]
        return None if left is None else float(left)
    except Exception as e:
        # only the type: the rest could hold the key
        raise Problem(f"What is left on the OpenRouter key could not be read ({type(e).__name__}).") from None


def fingerprint(rows, paragraphs):
    """Changes when anything that decides the result does."""
    parts = [[[p.id, p.text, rows[p.id]["label"], rows[p.id].get("harm")] for p in paragraphs],
             PROMPT_SHA256, MODEL, [raters.PARAGRAPHS_PER_CALL[way] for way in WAYS]]
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


# ---------- the run ----------

def write(path, content):
    # a new file that takes the old one's place, so a crash can not leave half a file
    new = path.with_name(path.name + ".new")
    new.write_text(json.dumps(content, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(new, path)


def load_state(mark):
    if not SAVED.exists():
        return {"date": date.today().isoformat(), "fingerprint": mark, "spent_usd": 0.0, "open_usd": 0.0, "runs": []}
    state = json.loads(SAVED.read_text(encoding="utf-8"))
    if state["fingerprint"] != mark:
        raise Problem("The rows, their labels or the app's settings changed after the test had started. "
                      "Put them back as they were to continue.")
    return state


def missing_runs(state):
    done = {(r["way"], r["run"]) for r in state["runs"]}
    return [(way, n) for way in WAYS for n in range(1, RUNS + 1) if (way, n) not in done]


@contextmanager
def only_one():
    with open(LOCK, "w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Problem("The test is already running in another window.") from None
        yield


class Budget:
    """What was spent, over every start of this test. It is on disk before a call is sent,
    with the most that call can cost, so a crash can not make it forget one."""

    def __init__(self, state, limit):
        self.state, self.limit = state, limit
        state["spent_usd"] += state["open_usd"]  # calls that a crash cut off
        state["open_usd"] = 0.0
        self.open = []
        self.stopped = None  # why, in words
        self.used_up = False
        self.changed = threading.Condition()

    def _fits(self, amount):
        return self.state["spent_usd"] + sum(self.open) + amount <= self.limit

    def _save(self):
        self.state["open_usd"] = sum(self.open)
        write(SAVED, self.state)

    def stop(self, why):
        with self.changed:
            self.stopped = self.stopped or why
            self.changed.notify_all()

    def reserve(self, amount):
        """Waits while the calls under way could together pass the limit."""
        with self.changed:
            self.changed.wait_for(lambda: self.stopped or not self.open or self._fits(amount))
            if not self.stopped and not self._fits(amount):
                self.used_up = True
                self.stop(f"the next call could pass the limit of ${self.limit:.2f}")
            if self.stopped:
                raise NotSent(self.stopped)
            self.open.append(amount)
            self._save()

    def settle(self, amount, cost):
        with self.changed:
            self.open.remove(amount)
            self.state["spent_usd"] += cost
            self._save()
            self.changed.notify_all()

    def keep(self, run):
        with self.changed:
            self.state["runs"].append(run)
            self._save()


def careful_invoke(budget):
    """compare_raters.recorded_invoke inside the budget. The first call that fails stops the rest."""
    def invoke(build_chain, payload, **kwargs):
        text = payload["paragraphs"]
        room = raters.reply_limit(len(re.findall(r'<paragraph id="', text)))
        # chars / 3 overstates English input tokens, so this is the most it can cost
        most = (len(raters.load_rules()) + len(text)) / 3 * cr.PRICE_IN + room * cr.PRICE_OUT
        budget.reserve(most)
        cost = most  # until it is known. a call that was cut off may be billed
        try:
            reply = cr.recorded_invoke(build_chain, payload, **kwargs)
            usage = reply.usage_metadata or {}
            cost = ((reply.response_metadata.get("token_usage") or {}).get("cost")
                    or usage.get("input_tokens", 0) * cr.PRICE_IN + usage.get("output_tokens", 0) * cr.PRICE_OUT
                    or most)
            return reply
        except Exception as e:
            status = getattr(e, "status_code", None) or 0
            if 400 <= status < 500 and status != 408:
                cost = 0.0  # refused before a model saw it
            why = cr.scrub(f"{type(e).__name__}: {e}")
            budget.stop(f"a call failed. {why}")
            raise NotSent(why) from None
        finally:
            budget.settle(most, cost)
    return invoke


def run_missing(paragraphs, budget):
    """B and C side by side, each one run at a time, so the seconds are what a visitor waits."""
    screen = sys.stdout
    cr.set_up()
    if cr.tracing_is_enabled():
        raise Problem("LangSmith tracing is still on, and it would send the lease to another service.")
    cr.SPEND_LIMIT = math.inf  # the budget here counts more than that one does
    raters.invoke_with_fallback = careful_invoke(budget)
    missing = missing_runs(budget.state)

    def lane(way):
        for number in [n for w, n in missing if w == way]:
            if budget.stopped:
                return
            run = cr.one_run(way, number, paragraphs)
            if any(p["kind"] == "failed_call" for p in run["problems"]):
                return
            budget.keep(run)
            print(f"  {way} run {number} of {RUNS} saved: {run['seconds']:.0f}s, ${run['cost_usd']:.4f}",
                  file=screen, flush=True)

    # what the raters print has row ids in it. it is saved with each run instead
    with redirect_stdout(io.StringIO()), ThreadPoolExecutor(max_workers=len(WAYS)) as pool:
        try:
            for done in [pool.submit(lane, way) for way in WAYS]:
                done.result()
        except BaseException:
            budget.stop("it was stopped")
            print("  Stopping. Waiting for the calls that are under way, they are paid for.", file=screen, flush=True)
            raise


# ---------- the score ----------

def most_common(values, order):
    """In a tie, the one that comes first in order."""
    counts = Counter(values)
    return min(counts, key=lambda v: (-counts[v], order.index(v)))


def usual_ratings(runs, way):
    """{id: what 5 runs said, and the usual label and harm}"""
    out = {}
    for same in zip(*(r["ratings"] for r in runs if r["way"] == way)):
        labels = [a["label"] for a in same]
        usual = most_common(labels, SAFER_FIRST)
        harms = [a["harm"] for a in same if a["label"] == "concerning"]
        out[same[0]["id"]] = {
            "usual": usual, "usual_harm": most_common(harms, WORST_HARM_FIRST) if usual == "concerning" else None,
            "labels": labels, "harms": [a["harm"] for a in same], "reasons": [a["reason"] for a in same]}
    return out


def count(rows, usual, runs):
    """The numbers of one way. A row that is not checked is not caught."""
    pairs = [(row, usual[i]) for i, row in rows.items()]
    concerning = [(row, u) for row, u in pairs if row["label"] == "concerning"]
    caught = [(row, u) for row, u in concerning if u["usual"] == "concerning"]
    out = {
        "concerning": len(concerning), "caught": len(caught), "missed": len(concerning) - len(caught),
        "false_alarms": sum(u["usual"] == "concerning" != row["label"] for row, u in pairs),
        "matches": sum(u["usual"] == row["label"] for row, u in pairs),
        "not_checked": sum(u["usual"] is None for _, u in pairs),
        "not_checked_in_some_run": sum(None in u["labels"] for _, u in pairs),
        "changed": sum(len(set(u["labels"])) > 1 for _, u in pairs),
        "cost_usd": round(sum(r["cost_usd"] for r in runs), 4),
        "seconds_per_run": round(sum(r["seconds"] for r in runs) / len(runs), 1),
    }
    if "harm" in next(iter(rows.values())):
        out["harm_matches"] = sum(row["harm"] == u["usual_harm"] for row, u in caught)
    return out


def decide(ways):
    """(winner, ready), by RULES."""
    b, c = ways["B"]["missed"], ways["C"]["missed"]
    winner = "B" if b < c - 1 else "C"
    best = ways[winner]
    return winner, best["caught"] * 10 >= best["concerning"] * 9


def save_result(rows, state):
    usual = {way: usual_ratings(state["runs"], way) for way in WAYS}
    public = {
        "date": state["date"], "prompt_version": PROMPT_VERSION, "rows": len(rows), "runs_per_way": RUNS,
        "total_cost_usd": round(state["spent_usd"], 4),
        "ways": {way: count(rows, usual[way], [r for r in state["runs"] if r["way"] == way]) for way in WAYS},
    }
    write(FULL, {**public, "rows": [
        {"id": i, "my_label": row["label"], "my_harm": row.get("harm"), "my_reason": row["reason"],
         **{way: usual[way][i] for way in WAYS}} for i, row in rows.items()]})
    write(PUBLIC, public)  # last, because this file is what says that the test is done
    return public


def show(report):
    b, c = (report["ways"][way] for way in WAYS)
    print(f"\nFinal test, {report['date']}, prompt {report['prompt_version']}, {report['rows']} rows, "
          f"{report['runs_per_way']} runs each\n\n{'':34}{'B':>9}{'C':>9}")
    lines = [(f"caught, of {b['concerning']} concerning", "caught", ""), ("missed", "missed", ""),
             ("false alarms", "false_alarms", ""), (f"all matches, of {report['rows']}", "matches", ""),
             ("harm matches, of the caught", "harm_matches", ""), ("not checked", "not_checked", ""),
             ("not checked in at least one run", "not_checked_in_some_run", ""),
             ("label changed between runs", "changed", ""), ("cost of 5 runs", "cost_usd", ".2f"),
             ("seconds for one run", "seconds_per_run", ".0f")]
    for words, name, form in lines:
        if name in b:
            print(f"{words:34}{b[name]:>9{form}}{c[name]:>9{form}}")
    winner, ready = decide(report["ways"])
    best = report["ways"][winner]
    print(f"\nSpent in all: ${report['total_cost_usd']:.2f}\n\n{RULES}\n\nWinner: {winner}. "
          f"It caught {best['caught']} of {best['concerning']}, {best['caught'] / best['concerning']:.1%}. "
          f"The app is {'ready' if ready else 'not ready'}.")


# ---------- all of it ----------

def look(calls, expected, limit, state, problems):
    """Shows what the test would do. Adds to problems what is wrong with the key."""
    used = state["spent_usd"] + state["open_usd"]
    try:
        left = key_left()
        on_key = "no limit is set on this key" if left is None else f"${left:.2f}"
        if left is not None and left < limit - used:
            problems.append(f"The key has ${left:.2f} left, and ${limit - used:.2f} is needed.")
    except Problem as e:
        on_key = "unknown"
        problems.append(str(e))
    print(f"\nrows              {len(state['rows'])}\nprompt version    {raters.RULES_PATH.stem.rpartition('_')[2]}\n"
          f"calls             {sum(calls.values())} calls: {calls['B']} for B, {calls['C']} for C\n"
          f"                  a row without a complete answer is asked once more, as in the app\n"
          f"expected cost     ${expected:.2f}\nmost it may cost  ${limit:.2f}\nleft on the key   {on_key}")
    if state["runs"] or used:
        print(f"already done      {len(state['runs'])} of {len(WAYS) * RUNS} runs, ${used:.2f} spent")


def test(run):
    if PUBLIC.exists():
        report = json.loads(PUBLIC.read_text(encoding="utf-8"))
        show(report)
        print("\nThis test has already run. It runs only once.")
        return 1
    rows, paragraphs, problems = read_rows()
    problems += prompt_problems()
    calls, expected = estimate(paragraphs)
    limit = expected * MARGIN
    with only_one() if run else nullcontext():
        state = load_state(fingerprint(rows, paragraphs))
        if missing_runs(state):
            look(calls, expected, limit, {**state, "rows": rows}, problems)
        if problems:
            print("\nIt can not run:", *problems, sep="\n  - ")
            return 1
        if not run:
            print("\nNothing was sent to a model. To start: .venv/bin/python evaluation/final_test.py --run")
            return 0
        if missing_runs(state):
            try:
                typed = input('\nThis costs money and can be done one time. Type "run once" to start: ')
            except (KeyboardInterrupt, EOFError):
                typed = ""
            if typed.strip() != "run once":
                print("\nNot started.")
                return 1
            budget = Budget(state, limit)
            try:
                run_missing(paragraphs, budget)
            except KeyboardInterrupt:
                pass
            if missing_runs(state):
                print(f"\nNot scored: {budget.stopped}\n{len(state['runs'])} of {len(WAYS) * RUNS} runs are saved, "
                      f"${state['spent_usd']:.2f} counted as spent.")
                print("The limit is used up, so the same command will not get further." if budget.used_up
                      else "The same command continues with the missing runs.")
                return 1
        show(save_result(rows, state))
        print(f"\nEvery row is in notes/{FULL.name}. The counts are in {PUBLIC.name}.")
        return 0


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true", help="the paid test, one time only")
    args = parser.parse_args(argv)
    try:
        return test(args.run)
    except Problem as e:
        print(e)
        return 1


if __name__ == "__main__":
    sys.exit(main())
