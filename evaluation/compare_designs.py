# compare_designs.py
# Two ways to rate every paragraph of the FTC sample lease, same model, temp 0.
#
#   A  project chunker, then the existing classifier once per piece, no fallback
#   B  one call with the whole lease, asking for a JSON list, one row per paragraph
#
# usage, from anywhere:
#   python evaluation/compare_designs.py --fake   # scripted replies, no network
#   python evaluation/compare_designs.py          # cost estimate only, no calls
#   python evaluation/compare_designs.py --run    # real calls, writes the report
#
# Nothing is retried. A failed call or an unreadable reply is counted and leaves
# its paragraph missing, because hiding it would flatter whichever design had it.

import os

# before any langchain import: load_dotenv does not override what is already set,
# so these win over LANGSMITH_TRACING in .env.
for _name in ("LANGSMITH_TRACING", "LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING", "LANGCHAIN_TRACING_V2"):
    os.environ[_name] = "false"
MODEL = "google/gemini-3.6-flash"
os.environ.update({
    "CLAUSEGUARD_MODEL": MODEL,
    "CLAUSEGUARD_PROVIDER": "openrouter",
    "CLAUSEGUARD_PROMPT_VERSION": "v6",
    "CLAUSEGUARD_FEW_SHOT": "0",
    "CLAUSEGUARD_FALLBACK": "",   # no fallback model
})

import argparse
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)  # classify_clause.py reads its prompt from a relative path
sys.path[:0] = [str(ROOT / "src" / "prompts"), str(ROOT / "src" / "rag")]

import classify_clause as cc  # noqa: E402
from chunking import chunk_document  # noqa: E402
from tokenizer_util import token_counter  # noqa: E402
from langchain_core.callbacks import BaseCallbackHandler  # noqa: E402
from langchain_core.messages import HumanMessage, SystemMessage  # noqa: E402
from langsmith.utils import tracing_is_enabled  # noqa: E402

LEASE_PATH = Path("data/sample_docs/ftc_lease_sample.txt")
TEST_SET_PATH = Path("evaluation/datasets/test_set.json")
PAST_RUN_PATH = Path("evaluation/reports/model_selection_v6_zeroshot.json")
REPORT_PATH = Path("evaluation/reports/compare_designs_ftc.json")
FTC_DOC_ID = "lease_ftc_001"

PARAGRAPHS = list(range(1, 15))
WATCHED = (1, 9)
RUNS = 5
WORKERS = 6              # same as MAX_CONCURRENT_CALLS in src/agents/graph.py
B_MAX_OUTPUT = 16384     # A keeps the classifier's 2048. B writes 14 answers in one reply
SEVERITY = {"favorable": 0, "neutral": 1, "concerning": 2}

# USD per token. OpenRouter's public price list, checked 2026-12-23
PRICE_IN, PRICE_OUT = 0.75e-6, 3.75e-6
SPEND_LIMIT = 0.50


# ---------- one model call: usage, budget, errors ----------

_current = threading.local()
_lock = threading.Lock()
_money = {"spent": 0.0, "reserved": 0.0}


class BudgetStop(Exception):
    pass


class Recorder(BaseCallbackHandler):
    """Keeps the token counts of a reply even when the reply cannot be parsed.
    classify_clause raises in that case and its usage would be lost."""
    replied = False
    usage = None
    meta = None

    def on_llm_end(self, response, **kwargs):
        message = response.generations[0][0].message
        self.replied = True
        self.usage = dict(message.usage_metadata or {})
        self.meta = dict(message.response_metadata or {})


_real_build_model = cc._build_model


def _recording_build_model(model_name, provider=None):
    model = _real_build_model(model_name, provider)
    recorder = getattr(_current, "recorder", None)
    return model.model_copy(update={"callbacks": [recorder]}) if recorder else model


cc._build_model = _recording_build_model  # in memory only, the file is untouched


def scrub(text):
    """Error text with every secret in the environment removed."""
    for name, value in os.environ.items():
        if value and len(value) >= 8 and re.search(r"KEY|TOKEN|SECRET|PASSWORD", name.upper()):
            text = text.replace(value, "[hidden]")
    text = re.sub(r"\b(sk|gsk|pcsk|hf|lsv2)[-_][\w-]{6,}", "[hidden]", text)
    return re.sub(r"\s+", " ", text)[:300]


def one_call(fn, input_chars, max_output):
    """Run fn and return a record: outcome is ok, failed_call, unreadable_reply
    or not_sent. Never raises for a model problem."""
    # chars / 3 overstates English input tokens, so the reservation is a ceiling
    ceiling = input_chars / 3 * PRICE_IN + max_output * PRICE_OUT
    recorder = Recorder()
    record = {"outcome": None, "value": None, "error": None}
    start = time.monotonic()
    try:
        with _lock:
            if _money["spent"] + _money["reserved"] + ceiling > SPEND_LIMIT:
                ceiling = 0.0
                raise BudgetStop(f"could pass the ${SPEND_LIMIT:.2f} limit")
            _money["reserved"] += ceiling
        _current.recorder = recorder
        record["value"] = fn()
        record["outcome"] = "ok"
    except BudgetStop as e:
        record.update(outcome="not_sent", error=str(e))
    except Exception as e:
        record.update(outcome="unreadable_reply" if recorder.replied else "failed_call",
                      error=scrub(f"{type(e).__name__}: {e}"))
    finally:
        _current.recorder = None

    usage, meta = recorder.usage or {}, recorder.meta or {}
    record["seconds"] = round(time.monotonic() - start, 3)
    record["input_tokens"] = usage.get("input_tokens")
    record["output_tokens"] = usage.get("output_tokens")
    record["reasoning_tokens"] = (usage.get("output_token_details") or {}).get("reasoning")
    record["cached_input_tokens"] = (usage.get("input_token_details") or {}).get("cache_read")
    record["finish_reason"] = meta.get("finish_reason")
    record["model_reported"] = meta.get("model_name")
    record["cost_usd"] = ((record["input_tokens"] or 0) * PRICE_IN
                          + (record["output_tokens"] or 0) * PRICE_OUT)
    record["provider_cost_usd"] = (meta.get("token_usage") or {}).get("cost")
    with _lock:
        _money["reserved"] -= ceiling
        _money["spent"] += record["cost_usd"]
    return record


# ---------- the lease ----------

def flat(text):
    return re.sub(r"\s+", " ", text).strip()


def source_paragraphs(lease):
    parts = re.split(r"\n(?=\d+\.\s)", lease)
    found = {int(m.group(1)): flat(p) for p in parts if (m := re.match(r"(\d+)\.\s", p))}
    if sorted(found) != PARAGRAPHS:
        raise SystemExit(f"expected paragraphs 1 to 14 in the lease, found {sorted(found)}")
    return found


def map_pieces(pieces, paragraphs):
    """[(piece, paragraph number)]. The number on the front of the piece must agree
    with where its text really sits in the lease, otherwise stop."""
    mapped = []
    for piece in pieces:
        m = re.match(r"(\d+)\.\s+(.*)", flat(piece), re.DOTALL)
        body = m.group(2) if m else flat(piece)
        homes = [n for n, text in paragraphs.items() if body in text]
        if len(homes) != 1 or (m and int(m.group(1)) != homes[0]):
            raise SystemExit(f"cannot place this piece in one paragraph: {piece[:80]!r}")
        mapped.append((piece, homes[0]))
    return mapped


# ---------- design B: prompt and reply ----------

def build_b_prompt():
    """clause_classifier_v6.txt with only its input and output sentences changed.
    Definitions and rules are reused from the file, so they cannot drift."""
    text = cc.SYSTEM_PROMPT_PATH.read_text(encoding="utf-8")
    swaps = [
        ("You will be given a single clause extracted from a real document. "
         "Classify it into exactly one of three categories:",
         "You will be given the full text of a real document. Treat each numbered "
         "paragraph as one clause. Classify every numbered paragraph into exactly one "
         "of three categories:"),
        ("- Output only valid JSON in the following format, with no other text before or after it:",
         "- Output only a valid JSON list in the following format, with one object for every "
         "numbered paragraph in the document and no other text before or after it:"),
        ('{"label": "concerning" | "neutral" | "favorable", "reason": "one sentence explanation"}',
         '[{"paragraph": <paragraph number>, "label": "concerning" | "neutral" | "favorable", '
         '"reason": "one sentence explanation"}, ...]'),
    ]
    for old, new in swaps:
        if text.count(old) != 1:
            raise SystemExit(f"v6 prompt no longer contains exactly once: {old[:60]!r}")
        text = text.replace(old, new)
    return text


def extract_list(content):
    """src/parsing.py only returns single objects, so B needs its own reader.
    Same tolerance: drops think blocks and code fences, then takes the last list
    of objects that parses. A list cut off halfway is unreadable, not salvaged."""
    text = re.sub(r"<think>.*?</think>", "", content or "", flags=re.DOTALL)
    decoder, found, i = json.JSONDecoder(), None, text.find("[")
    while i != -1:
        try:
            value, end = decoder.raw_decode(text, i)
        except json.JSONDecodeError:
            end = i + 1
        else:
            if isinstance(value, list) and value and all(isinstance(v, dict) for v in value):
                found = value
        i = text.find("[", end)
    if found is None:
        raise ValueError(f"no complete JSON list in reply of {len(content or '')} characters")
    return found


def read_b_rows(rows):
    """Split rows into usable and rejected, by the rules classify_clause applies:
    a valid label and a reason, plus a paragraph number that exists."""
    good, bad = [], []
    for row in rows:
        m = re.fullmatch(r"\s*(\d+)\.?\s*", str(row.get("paragraph")))
        number = int(m.group(1)) if m else None
        label = row.get("label")
        usable = (number in PARAGRAPHS and isinstance(label, str)
                  and label in cc.VALID_LABELS and row.get("reason"))
        if usable:
            good.append({"paragraph": number, "label": label, "reason": row["reason"]})
        else:
            bad.append(row)
    return good, bad


# ---------- the two designs ----------

def finish_run(design, number, calls, ratings, wall, unreadable_rows=()):
    labels = {}
    for r in ratings:  # more than one rating for a paragraph: keep the worst
        old = labels.get(r["paragraph"])
        if old is None or SEVERITY[r["label"]] > SEVERITY[old]:
            labels[r["paragraph"]] = r["label"]
    count = lambda outcome: sum(c["outcome"] == outcome for c in calls)  # noqa: E731
    billed = [c["provider_cost_usd"] for c in calls]
    replied = [c for c in calls if c["outcome"] in ("ok", "unreadable_reply")]
    return {
        "design": design, "run": number,
        "labels": {str(n): labels.get(n) for n in PARAGRAPHS},
        "missing": [n for n in PARAGRAPHS if n not in labels],
        "concerning": sum(v == "concerning" for v in labels.values()),
        "calls": len(calls),
        "failed_calls": count("failed_call"),
        "unreadable_replies": count("unreadable_reply"),
        "not_sent_budget": count("not_sent"),
        "unreadable_rows": list(unreadable_rows),
        "replies_without_token_counts": sum(c["input_tokens"] is None for c in replied),
        "input_tokens": sum(c["input_tokens"] or 0 for c in calls),
        "output_tokens": sum(c["output_tokens"] or 0 for c in calls),
        "cost_usd": sum(c["cost_usd"] for c in calls),
        "provider_cost_usd": sum(billed) if all(b is not None for b in billed) else None,
        "wall_seconds": round(wall, 2),
        "summed_call_seconds": round(sum(c["seconds"] for c in calls), 2),
        "ratings": ratings, "call_records": calls,
    }


def run_a(number, mapped):
    prompt_chars = len(cc.SYSTEM_PROMPT_PATH.read_text(encoding="utf-8"))

    def rate(item):
        piece, paragraph = item
        call = one_call(lambda: cc.classify_clause(piece, model_name=MODEL),
                        prompt_chars + len(piece), cc.MAX_OUTPUT_TOKENS)
        return {"paragraph": paragraph, **call}

    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        calls = list(pool.map(rate, mapped))
    wall = time.monotonic() - start
    ratings = [{"paragraph": c["paragraph"], "label": c["value"]["label"],
                "reason": c["value"]["reason"]} for c in calls if c["outcome"] == "ok"]
    run = finish_run("A", number, calls, ratings, wall)
    rated = {r["paragraph"] for r in ratings}
    run["partly_rated"] = sorted({c["paragraph"] for c in calls if c["outcome"] != "ok"} & rated)
    return run


def run_b(number, prompt, lease):
    raw = {}

    def ask():
        model = cc._build_model(MODEL).model_copy(update={"max_tokens": B_MAX_OUTPUT})
        reply = model.invoke([SystemMessage(prompt), HumanMessage(f"Document:\n\n{lease}")])
        raw["reply"] = reply.content if isinstance(reply.content, str) else reply.text
        return extract_list(raw["reply"])

    start = time.monotonic()
    call = one_call(ask, len(prompt) + len(lease), B_MAX_OUTPUT)
    wall = time.monotonic() - start
    good, bad = read_b_rows(call["value"] or [])
    call["value"] = None
    call["raw_reply"] = raw.get("reply")
    run = finish_run("B", number, [call], good, wall, bad)
    numbers = [r["paragraph"] for r in good]
    run["repeated_paragraphs"] = sorted({n for n in numbers if numbers.count(n) > 1})
    return run


def summarise(runs, gold):
    def across(n):
        return [r["labels"][str(n)] for r in runs]

    changed = {str(n): across(n) for n in PARAGRAPHS
               if len({v for v in across(n) if v}) > 1}
    billed = [r["provider_cost_usd"] for r in runs]
    return {
        "missing_per_run": [r["missing"] for r in runs],
        "watched": {str(n): {"in_all_runs": all(across(n)), "labels": across(n)} for n in WATCHED},
        "changed_label_count": len(changed), "changed_label": changed,
        "concerning_per_run": [r["concerning"] for r in runs],
        "correct_per_run": [sum(r["labels"][n] == label for n, label in gold.items()) for r in runs],
        "gold_total": len(gold),
        "wrong_or_missing_per_run": [{n: r["labels"][n] for n, label in gold.items()
                                      if r["labels"][n] != label} for r in runs],
        "calls": sum(r["calls"] for r in runs),
        "failed_calls": sum(r["failed_calls"] for r in runs),
        "unreadable_replies": sum(r["unreadable_replies"] for r in runs),
        "unreadable_rows": sum(len(r["unreadable_rows"]) for r in runs),
        "not_sent_budget": sum(r["not_sent_budget"] for r in runs),
        "replies_without_token_counts": sum(r["replies_without_token_counts"] for r in runs),
        "input_tokens": sum(r["input_tokens"] for r in runs),
        "output_tokens": sum(r["output_tokens"] for r in runs),
        "cost_usd_per_run": [round(r["cost_usd"], 6) for r in runs],
        "cost_usd_total": round(sum(r["cost_usd"] for r in runs), 6),
        "provider_cost_usd_total": (round(sum(billed), 6)
                                    if all(b is not None for b in billed) else None),
        "wall_seconds_per_run": [r["wall_seconds"] for r in runs],
        "summed_call_seconds_per_run": [r["summed_call_seconds"] for r in runs],
    }


def print_table(summary):
    def row(name, fn):
        print(f"| {name} | {fn(summary['A'])} | {fn(summary['B'])} |")

    def listed(values):
        return " / ".join(map(str, values))

    def watched(n):
        return lambda s: (f"{'yes' if s['watched'][n]['in_all_runs'] else 'NO'}: "
                          + listed(v or "missing" for v in s["watched"][n]["labels"]))

    print("\n| per run: 1 / 2 / 3 / 4 / 5 | A: chunks + classifier | B: one call |\n|---|---|---|")
    row("missing paragraphs", lambda s: listed(m or "none" for m in s["missing_per_run"]))
    row("paragraph 1 in all runs", watched("1"))
    row("paragraph 9 in all runs", watched("9"))
    row("paragraphs that changed label", lambda s: f"{s['changed_label_count']} "
        + (f"({', '.join(s['changed_label'])})" if s["changed_label"] else ""))
    row("rated concerning", lambda s: listed(s["concerning_per_run"]))
    row("correct vs FTC labels", lambda s: listed(f"{c}/{s['gold_total']}" for c in s["correct_per_run"]))
    row("calls / failed / unreadable", lambda s: listed(
        [s["calls"], s["failed_calls"], s["unreadable_replies"]]))
    row("unreadable rows, calls not sent", lambda s: f"{s['unreadable_rows']}, {s['not_sent_budget']}")
    row("tokens in / out, all runs", lambda s: f"{s['input_tokens']:,} / {s['output_tokens']:,}")
    row("cost per run", lambda s: listed(f"${c:.4f}" for c in s["cost_usd_per_run"]))
    row("cost, all runs", lambda s: f"${s['cost_usd_total']:.4f}")
    row("seconds per run", lambda s: listed(f"{t:.1f}" for t in s["wall_seconds_per_run"]))


# ---------- estimate, fake replies, main ----------

def estimate(mapped, b_prompt, lease):
    """Expected cost from the token counts of the project's own last v6 run on this
    model. B assumes output grows with the number of paragraphs, thinking included."""
    past = next(r for r in json.loads(PAST_RUN_PATH.read_text(encoding="utf-8"))["results"]
                if r["model"] == MODEL)
    out_per_clause = past["tokens_out"] / past["answered"]
    system_chars = len(cc.SYSTEM_PROMPT_PATH.read_text(encoding="utf-8"))
    a_in = sum(system_chars + len(p) for p, _ in mapped) / 4
    a = RUNS * (a_in * PRICE_IN + len(mapped) * out_per_clause * PRICE_OUT)
    b_in = (len(b_prompt) + len(lease)) / 4
    b = RUNS * (b_in * PRICE_IN + len(PARAGRAPHS) * out_per_clause * PRICE_OUT)
    print(f"estimated cost: A ${a:.3f} ({RUNS * len(mapped)} calls) + B ${b:.3f} "
          f"({RUNS} calls) = ${a + b:.3f}")
    print(f"  based on {out_per_clause:.0f} output tokens per clause in {PAST_RUN_PATH.name}")
    print(f"  hard stop: no call is sent if it could take the total past ${SPEND_LIMIT:.2f}")
    return a + b


def install_fake(mapped):
    """Replace the model with scripted replies that include every kind of trouble."""
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    first_line = {p.split("\n")[0][:60]: (i, n) for i, (p, n) in enumerate(mapped)}
    state = {"run": 0}

    def reply_a(clause):
        i, n = next(v for k, v in first_line.items() if clause.startswith(k))
        run = state["run"]
        if (run, n) == (2, 9):
            raise ConnectionError("fake outage, key sk-or-fakefakefake")
        if (run, n) == (3, 1):
            return '{"label": "neutral", "reason": "cut off'
        if (run, n) == (4, 2):
            return '{"label": "risky", "reason": "not a label"}'
        label = "neutral"
        if n in (5, 9) or (n == 13 and mapped[i][0].startswith("13. If")):
            label = "concerning"      # 13 is split: one neutral and one concerning piece
        if (run, n) == (5, 3):
            label = "favorable"       # changes between runs
        return "```json\n" + json.dumps({"label": label, "reason": "fake."}) + "\n```"

    def reply_b():
        run = state["run"]
        rows = [{"paragraph": n, "label": "concerning" if n in (5, 9) else "neutral",
                 "reason": "fake [with brackets]."} for n in PARAGRAPHS]
        if run == 1:
            return "```json\n" + json.dumps(rows) + "\n```"
        if run == 2:
            return json.dumps(rows)[:-30]                               # cut off
        if run == 3:
            raise TimeoutError("fake timeout")
        if run == 4:
            rows[1]["label"] = "risky"                                  # bad row, 2 missing
            rows.append({"paragraph": 1, "label": "concerning", "reason": "again"})  # repeat
            rows.append({"paragraph": 99, "label": "neutral", "reason": "no such one"})
            return "Here is [the list]: " + json.dumps(rows)
        return json.dumps([r for r in rows if r["paragraph"] != 9])     # 9 left out

    class FakeModel(BaseChatModel):
        max_tokens: int = 2048

        @property
        def _llm_type(self):
            return "fake"

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            human = messages[-1].content
            is_b = human.startswith("Document:")
            assert self.max_tokens == (B_MAX_OUTPUT if is_b else 2048)
            text = reply_b() if is_b else reply_a(human.removeprefix("Clause: "))
            return ChatResult(generations=[ChatGeneration(message=AIMessage(
                content=text, response_metadata={"finish_reason": "stop"},
                usage_metadata={"input_tokens": 1000, "output_tokens": 100, "total_tokens": 1100}))])

    global _real_build_model
    _real_build_model = lambda name, provider=None: FakeModel()  # noqa: E731
    return state


def check_fake(s, runs):
    a, b = s["A"], s["B"]
    per_call = 1000 * PRICE_IN + 100 * PRICE_OUT
    checks = {
        "A missing": a["missing_per_run"] == [[], [9], [1], [2], []],
        "A failed, unreadable": (a["failed_calls"], a["unreadable_replies"]) == (1, 2),
        "A split paragraph takes worst label": all(
            r["labels"]["13"] == "concerning" for r in runs if r["design"] == "A"),
        "A changed": list(a["changed_label"]) == ["3"],
        "A concerning": a["concerning_per_run"] == [3, 2, 3, 3, 3],
        "A correct": a["correct_per_run"] == [5, 4, 4, 5, 5],
        "A paragraphs 1 and 9 not in all": not any(w["in_all_runs"] for w in a["watched"].values()),
        "A cost keeps unreadable replies": abs(a["cost_usd_total"] - 74 * per_call) < 1e-9,
        "B missing": b["missing_per_run"] == [[], PARAGRAPHS, PARAGRAPHS, [2], [9]],
        "B failed, unreadable": (b["failed_calls"], b["unreadable_replies"]) == (1, 1),
        "B bad rows": b["unreadable_rows"] == 2,
        "B repeated paragraph takes worst label": b["watched"]["1"]["labels"][3] == "concerning",
        "B changed": list(b["changed_label"]) == ["1"],
        "B correct": b["correct_per_run"] == [5, 0, 0, 4, 4],
        "B cost keeps unreadable replies": abs(b["cost_usd_total"] - 4 * per_call) < 1e-9,
        "no key in output": "fakefakefake" not in json.dumps(runs),
    }
    for name, ok in checks.items():
        print(f"  {'ok  ' if ok else 'FAIL'} {name}")

    _money["spent"] = SPEND_LIMIT
    sent = []
    stopped = one_call(lambda: sent.append(1), 100, 100)
    ok = stopped["outcome"] == "not_sent" and not sent
    print(f"  {'ok  ' if ok else 'FAIL'} budget stop sends nothing")
    if not (ok and all(checks.values())):
        raise SystemExit("fake test FAILED")
    print("fake test passed")


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fake", action="store_true", help="scripted replies, no network, no report")
    mode.add_argument("--run", action="store_true", help="real calls, costs money")
    args = parser.parse_args()

    if tracing_is_enabled():
        raise SystemExit("LangSmith tracing is still on, stopping")
    print("LangSmith tracing: off")

    lease = LEASE_PATH.read_text(encoding="utf-8")
    pieces, strategy = chunk_document(lease, token_counter=token_counter())  # as in retriever.py
    mapped = map_pieces(pieces, source_paragraphs(lease))
    numbers = [n for _, n in mapped]
    split = sorted({n for n in numbers if numbers.count(n) > 1})
    print(f"A: {len(pieces)} pieces via '{strategy}'. Paragraphs in more than one piece, "
          f"worst label used: {split or 'none'}")
    if no_piece := [n for n in PARAGRAPHS if n not in numbers]:
        print(f"A: paragraphs with no piece at all: {no_piece}")

    b_prompt = build_b_prompt()
    doc = next(d for d in json.loads(TEST_SET_PATH.read_text(encoding="utf-8"))["documents"]
               if d["doc_id"] == FTC_DOC_ID)
    gold = {c["clause_ref"]: c["label"] for c in doc["clauses"]}
    expected = estimate(mapped, b_prompt, lease)

    if not (args.fake or args.run):
        return
    if args.run:
        if expected >= SPEND_LIMIT:
            raise SystemExit(f"estimate is not under ${SPEND_LIMIT:.2f}, stopping")
        if REPORT_PATH.exists():
            raise SystemExit(f"{REPORT_PATH} already exists, not spending money to overwrite it")
    fake_state = install_fake(mapped) if args.fake else None

    runs = []
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for number in range(1, RUNS + 1):  # A and B alternate, so both see the same conditions
        if fake_state:
            fake_state["run"] = number
        for run in (run_a(number, mapped), run_b(number, b_prompt, lease)):
            runs.append(run)
            print(f"  {run['design']} run {number}: {run['wall_seconds']}s, "
                  f"{14 - len(run['missing'])}/14 rated, {run['failed_calls']} failed, "
                  f"{run['unreadable_replies']} unreadable, ${run['cost_usd']:.4f}", flush=True)

    summary = {d: summarise([r for r in runs if r["design"] == d], gold) for d in "AB"}
    if args.run:  # before the table, so a printing bug cannot lose paid results
        REPORT_PATH.write_text(json.dumps({
            "started_utc": started, "model": MODEL, "temperature": 0, "runs_per_design": RUNS,
            "lease": str(LEASE_PATH), "prompt_version": cc.PROMPT_VERSION, "fallback": None,
            "price_usd_per_million": {"input": PRICE_IN * 1e6, "output": PRICE_OUT * 1e6},
            "estimated_cost_usd": round(expected, 4),
            "notes": [
                "No call was retried.",
                "A paragraph with more than one rating takes its worst label: "
                "concerning, then neutral, then favorable.",
                f"A sends {WORKERS} calls at a time, as the app does. wall_seconds is real "
                "waiting time, summed_call_seconds is the time one at a time.",
                f"Output limit: A {cc.MAX_OUTPUT_TOKENS} per call, B {B_MAX_OUTPUT}.",
                "cost_usd is token counts times list price. A failed call has no token count.",
                "FTC labels were written for excerpts. Both designs rate whole paragraphs or pieces.",
            ],
            "a_pieces": [{"paragraph": n, "text": p} for p, n in mapped],
            "a_split_paragraphs": split, "b_system_prompt": b_prompt,
            "gold": gold, "summary": summary, "runs": runs,
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"saved to {REPORT_PATH}")
    print_table(summary)
    if args.fake:
        print()
        check_fake(summary, runs)


if __name__ == "__main__":
    main()
