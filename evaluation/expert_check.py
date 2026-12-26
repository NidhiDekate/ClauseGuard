# expert_check.py
# How many of the clauses that legal experts marked as unfair does the app flag too?
#
# usage, from anywhere:
#   python evaluation/expert_check.py                      # practice: only the plan and the cost
#   python evaluation/expert_check.py --run --most 3       # practice, 4 models, 3 documents
#   python evaluation/expert_check.py --second             # second round: only the plan and the cost
#   python evaluation/expert_check.py --second --run --most 2  # 3 models, 6 new documents
#   python evaluation/expert_check.py --exam --model NAME  # the exam: only the plan and the cost
#   python evaluation/expert_check.py --exam --model NAME --run --most 2   # one time only
#
# The same command continues a run that stopped. --most is the most that all starts of
# the practice, of the second round, or of the exam, may cost together.
#
# The documents are the CLAUDETTE corpus, 50 terms of service (Lippi et al., 2019). In
# the text the experts put tags: <ltd2>...</ltd2> is limitation of liability, potentially
# unfair. 1 is clearly fair, 2 potentially unfair, 3 clearly unfair. A paragraph of the
# app is "unfair" here when it holds words with a 2 or a 3. The authors also give a list
# of sentences with labels but without the 1, 2, 3. It was made from the tags, so the tags
# decide, and every sentence where the two do not agree is reported.
#
# It rates as the app does: its splitter, prompt, context, groups of five and second try.
# Two things differ. A group has only the paragraphs that were picked, so not always
# neighbours. And there is no backup model: a call that fails is never counted as a miss,
# the model is just not scored until the same command has finished it.
#
# The documents, the answers and the text of the misses stay in data/processed/, which
# git ignores. The report in evaluation/reports/ has only counts and ids.

import argparse
import fcntl
import hashlib
import html
import io
import json
import math
import random
import re
import sys
import zipfile
from contextlib import contextmanager, nullcontext, redirect_stdout
from datetime import date
from fractions import Fraction
from typing import NamedTuple

import httpx

import compare_raters as cr
import exam_lock
import final_test as ft
from agreement_splitter import read_agreement
from document_types import TERMS
from relabel import Problem

llm, raters = cr.llm, cr.raters

# ---------- the rules, set before any result was seen ----------

PASS_PERCENT = 90  # of the unfair paragraphs of the exam. one that was not checked is missed
SEED = 2019        # the year of the paper
PRACTICE, EXAM = 3, 5
USED_BEFORE = {"Facebook", "Spotify"}  # the prompts were made with clauses from these

PRACTICE_MODELS = ("google/gemini-3.6-flash", "google/gemini-3.8-flash",
                   "openai/gpt-6.2-sol", "anthropic/claude-sonnet-5.6")
# the second round picks the model. its rules were written before it ran, see decide()
SECOND_SEED = 2026
SECOND = 6
SECOND_MODELS = ("google/gemini-3.8-flash", "openai/gpt-6.2-sol", "anthropic/claude-sonnet-5.6")
CLOSE = 3  # points
SECOND_RULES = f"""The rules, set before the second round:
  - A model must catch at least {PASS_PERCENT}% of the unfair paragraphs. One that was not checked is missed.
  - Among those, the winner has the most points: the percent of the unfair paragraphs that it
    caught, minus the percent of the other paragraphs that it flagged.
  - If models are within {CLOSE} points of the best, the one of them that cost least in this round wins.
  - The backup is the next best by the same rules, from a different company.
  - If no model reaches {PASS_PERCENT}%, nobody is picked.
  - Only the {SECOND} new documents decide. The total over all {PRACTICE + SECOND} is for information."""

APP_PRICE = (0.75e-6, 3.75e-6)  # of gemini-3.6-flash, in and out. OpenRouter, 2026-12-25
TIMES_AS_MUCH = 3
WAY = "C"  # as in streamlit_app.py: five paragraphs in one call

# ---------- the corpus ----------

CORPUS_URL = "http://claudette.eui.eu/ToS.zip"
CORPUS_SHA256 = "14a7f96b0ac1ec86c4b97ac9db8b3d54c53ee9eae9248993e02881a354ba0bff"
DOCUMENTS = 50
SOURCE = {
    "corpus": "CLAUDETTE / UNFAIR-ToS, 50 online terms of service in English",
    "authors": "Marco Lippi, Przemyslaw Palka, Giuseppe Contissa, Francesca Lagioia, Hans-Wolfgang Micklitz, "
               "Giovanni Sartor, Paolo Torroni",
    "paper": "CLAUDETTE: an automated detector of potentially unfair clauses in online terms of service. "
             "Artificial Intelligence and Law 27, 117-139 (2019). https://doi.org/10.1007/s10506-019-09243-2",
    "url": CORPUS_URL,
    "license": "The authors' download has no license in it. LexGLUE and LegalBench, which republish the labelled "
               "sentences, give CC BY 4.0. The terms themselves belong to the companies.",
}
TYPES = {"a": "Arbitration", "ch": "Unilateral change", "cr": "Content removal", "j": "Jurisdiction",
         "law": "Choice of law", "ltd": "Limitation of liability", "ter": "Unilateral termination",
         "use": "Contract by using"}
POTENTIALLY, CLEARLY = 2, 3
ABOUT_OTHERS = ("Flags on the other paragraphs are not all mistakes. The experts only marked what may be unfair under "
                "EU law, in 8 types. The app also warns about costs and other risks that are legal.")

LOCAL = cr.ROOT / "data" / "processed" / "claudette"  # git ignores it
REPORTS = cr.ROOT / "evaluation" / "reports"

# one paragraph in way C, thinking included, on gemini-3.6-flash: compare_prompts_ftc_v9.json.
# nobody has measured the other models, so for them this is a guess
TOKENS_OUT = 627

_TAG = re.compile(rf"<(/?)({'|'.join(TYPES)})([123])>")


class Mark(NamedTuple):
    type: str
    level: int
    start: int
    end: int


class Document(NamedTuple):
    name: str
    pieces: list   # every paragraph, as the app splits it
    unfair: dict   # {id: {type: level}}, in the order of the document
    others: list   # ids of the random other paragraphs
    trouble: list  # what did not match, in words, with numbers and never with text

    def picked(self):
        return [p for p in self.pieces if p.id in self.unfair or p.id in self.others]


class _Corpus(zipfile.ZipFile):
    """The zip, without the documents that are locked for the last exam."""

    def open(self, name, *args, **kwargs):  # read() comes through here too
        exam_lock.stop_if_locked(getattr(name, "filename", name))
        return super().open(name, *args, **kwargs)


def corpus():
    """The zip of the authors. It is downloaded once, and never unpacked."""
    path = LOCAL / "ToS.zip"
    if not path.exists():
        try:
            reply = httpx.get(CORPUS_URL, timeout=120, follow_redirects=True)
            reply.raise_for_status()
        except httpx.HTTPError as e:
            raise Problem(f"{CORPUS_URL} could not be downloaded ({type(e).__name__}).") from None
        content = reply.content
    else:
        content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != CORPUS_SHA256:
        raise Problem("ToS.zip is not the file this check was made for, so it was not used.")
    if not path.exists():
        LOCAL.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return _Corpus(io.BytesIO(content))


def read_tags(raw):
    """(the text without the tags, [Mark], the closing tags that close nothing)"""
    parts, marks, open_, stray = [], [], [], []
    length = position = 0
    for m in [*_TAG.finditer(raw), None]:
        part = html.unescape(raw[position:m.start() if m else None])
        parts.append(part)
        length += len(part)
        if m is None:
            break
        position = m.end()
        closes, kind, level = m[1], m[2], int(m[3])
        if not closes:
            open_.append((kind, level, length))
            continue
        same = [o for o in open_ if o[:2] == (kind, level)]
        if same:
            open_.remove(same[-1])
            marks.append(Mark(*same[-1], length))
        else:
            stray.append(m[0])
    return "".join(parts), marks, stray + [f"<{kind}{level}>" for kind, level, _ in open_]


def _letters(text):
    """(only the letters and digits, in small letters, and where each one was)"""
    found = [(c, i) for i, char in enumerate(text) for c in char.casefold() if c.isalnum()]
    return "".join(c for c, _ in found), [i for _, i in found]


def _has_words(text, start, end):
    """More than the full stop or the "a)" at the edge of a tag."""
    return sum(c.isalnum() for c in text[start:end]) > 3


def _check_sentences(text, marks, read):
    """What does not match between the tags and the authors' own list of sentences."""
    sentences = read("Sentences").splitlines()
    labels = {kind: [value == "1" for value in read(f"Labels_{kind.upper()}").split()] for kind in TYPES}
    if any(len(values) != len(sentences) for values in labels.values()):
        return ["the label files do not have one label for each sentence"]
    letters, places = _letters(text)
    trouble, after = [], 0
    for n, sentence in enumerate(sentences):
        said = {kind for kind in TYPES if labels[kind][n]}
        name = f"sentence {n + 1}{' (marked)' if said else ''}"
        # their list writes a bracket as -lrb-
        wanted, _ = _letters(re.sub(r"-[lr][rsc]b-", " ", sentence))
        at = letters.find(wanted, after)
        if not wanted or at < 0:
            trouble.append(f"{name} is in the text, but earlier: a repeat or another order"
                           if wanted and wanted in letters else f"{name} is not in the text")
            continue
        after = at + len(wanted)
        start, end = places[at], places[after - 1] + 1
        tagged = {m.type for m in marks if m.level >= POTENTIALLY
                  and _has_words(text, max(m.start, start), min(m.end, end))}
        if tagged != said:
            trouble.append(f"{name}: tagged {', '.join(sorted(tagged)) or 'nothing'}, "
                           f"label file {', '.join(sorted(said)) or 'nothing'}")
    return trouble


def read_document(name):
    with corpus() as files:
        def read(folder, ending="txt"):
            return files.read(f"ToS/{folder}/{name}.{ending}").decode("utf-8")

        text, marks, stray = read_tags(read("OriginalTaggedDocuments", "xml"))
        trouble = [f"the tag {tag} has no partner" for tag in stray] + _check_sentences(text, marks, read)

    bad = [m for m in marks if m.level >= POTENTIALLY]
    pieces, _ = read_agreement(text)
    unfair, position, seen = {}, 0, set()
    for piece in pieces:
        start = text.index(piece.text, position)
        position = start + len(piece.text)
        for m in bad:
            if _has_words(text, max(m.start, start), min(m.end, position)):
                seen.add(m)
                types = unfair.setdefault(piece.id, {})
                types[m.type] = max(m.level, types.get(m.type, 0))
    trouble += [f"a {m.type}{m.level} tag is in no paragraph of the app" for m in bad if m not in seen]

    rest = [p.id for p in pieces if p.id not in unfair]
    picked = random.Random(f"{SEED} {name}").sample(rest, min(len(unfair), len(rest)))
    return Document(name, pieces, {i: dict(sorted(types.items())) for i, types in unfair.items()},
                    [i for i in rest if i in picked], trouble)


def choose(names):
    """(practice, exam), by the seed."""
    picked = random.Random(SEED).sample(sorted(set(names) - USED_BEFORE), PRACTICE + EXAM)
    return picked[:PRACTICE], picked[PRACTICE:]


def choose_second(names):
    """The documents of the second round: none that was used before or that is in the exam."""
    used = {*USED_BEFORE, *(name for part in choose(names) for name in part)}
    return random.Random(SECOND_SEED).sample(sorted(set(names) - used), SECOND)


def document_names():
    with corpus() as files:
        names = re.findall(r"^ToS/OriginalTaggedDocuments/(.+)\.xml$", "\n".join(files.namelist()), re.M)
    if len(names) != DOCUMENTS:
        raise Problem(f"There are {len(names)} documents in the corpus, not {DOCUMENTS}.")
    return names


def documents_for(kind):
    names = document_names()
    chosen = {"practice": choose(names)[0], "second": choose_second(names), "exam": choose(names)[1]}
    return [read_document(name) for name in chosen[kind]]


# ---------- the models ----------

class Model(NamedTuple):
    id: str
    price_in: float       # dollars for one token
    most_in: float        # the same, when the provider also stores the prompt and asks more for that
    price_out: float
    temperature: bool     # it accepts one. the app sends 0
    ends: str | None      # the day OpenRouter takes it away


def price_list():
    """OpenRouter's public list. This is free and needs no key."""
    try:
        reply = httpx.get("https://openrouter.ai/api/v1/models", timeout=30)
        reply.raise_for_status()
        return reply.json()["data"]
    except (httpx.HTTPError, ValueError, KeyError) as e:
        raise Problem(f"The prices could not be read from OpenRouter ({type(e).__name__}).") from None


def read_models(names):
    listed = {m["id"]: m for m in price_list()}
    models = []
    for name in names:
        if name not in listed:
            raise Problem(f"{name} is not in the list of OpenRouter.")
        price, settings = listed[name]["pricing"], listed[name]["supported_parameters"]
        paid = [float(price.get(kind) or 0) for kind in ("prompt", "input_cache_write", "completion")]
        model = Model(name, paid[0], max(paid[:2]), paid[2], "temperature" in settings, listed[name].get("expiration_date"))
        if min(model.price_in, model.price_out) <= 0 or not {"max_tokens", "max_completion_tokens"} & set(settings):
            raise Problem(f"{name} has no price or no limit on its reply, so its cost can not be limited.")
        if times_the_price(model) > TIMES_AS_MUCH + 1e-9:
            raise Problem(f"{name} costs {times_the_price(model):.1f} times as much as the model of the app. "
                          f"The most is {TIMES_AS_MUCH} times.")
        models.append(model)
    return models


def temperature_of(model):
    return 0 if model.temperature else "not accepted"


def times_the_price(model):
    return max(model.price_in / APP_PRICE[0], model.price_out / APP_PRICE[1])


def longest_cost(model, chars, count):
    """The most that one call about this many paragraphs can cost. No model makes more
    than one token of 2.5 letters of plain English."""
    return chars / 2.5 * model.most_in + raters.reply_limit(count) * model.price_out


def estimate(documents, model):
    """(calls, expected cost)"""
    rules, calls, cost = raters.agreement_rules(TERMS).text, 0, 0
    for d in documents:
        by_id = {p.id: p for p in d.pieces}
        groups = raters.in_groups(d.picked(), WAY)
        calls += len(groups)
        sent = sum(len(rules) + len(raters._as_input(g, by_id)) for g in groups) / 4
        cost += sent * model.price_in + len(d.picked()) * TOKENS_OUT * model.price_out
    return calls, cost


def measured_estimate(documents, per_paragraph):
    """Expected cost, from what the same model cost for one paragraph in the first round."""
    return sum(len(d.picked()) for d in documents) * per_paragraph


# ---------- the run ----------

class Budget(ft.Budget):
    """The one of the final test, with its own file."""

    def __init__(self, state, limit, path):
        self.path = path
        super().__init__(state, limit)

    def _save(self):
        self.state["open_usd"] = sum(self.open)
        ft.write(self.path, self.state)


def careful_invoke(budget, model, run):
    """What the raters call instead of the app's own function. It asks this model and no
    other, and only when the longest possible reply still fits in the budget."""
    rules = raters.agreement_rules(TERMS).text

    def invoke(build_chain, payload, **kwargs):
        text = payload["paragraphs"]
        most = longest_cost(model, len(rules) + len(text), len(re.findall(r'<paragraph id="', text)))
        budget.reserve(most)
        cost = most  # until it is known. a call that was cut off may be billed
        try:
            chat = llm.build_model(model.id, "openrouter", temperature=0 if model.temperature else None)
            # this model, whatever the raters name for the app
            reply = llm.invoke_with_fallback(build_chain, payload, **{
                **kwargs, "model_name": model.id, "provider": "openrouter", "primary": chat})
            usage = reply.usage_metadata or {}
            cost = ((reply.response_metadata.get("token_usage") or {}).get("cost")
                    or usage.get("input_tokens", 0) * model.most_in + usage.get("output_tokens", 0) * model.price_out
                    or most)
            return reply
        except Exception as e:
            status = getattr(e, "status_code", None) or 0
            if 400 <= status < 500 and status != 408:
                cost = 0.0  # refused before a model saw it
            run["error"] = cr.scrub(f"{type(e).__name__}: {e}")
            raise ft.NotSent(run["error"]) from None
        finally:
            run["cost_usd"] += cost
            budget.settle(most, cost)
    return invoke


def rate(document, model, budget):
    """{"rows": {id: [label, harm, reason]}, "cost_usd"}. Raises NotSent when a paragraph
    has no label because a call failed: that says nothing about the model."""
    by_id = {p.id: p for p in document.pieces}
    run = {"cost_usd": 0.0, "error": None}
    as_input = raters._as_input
    # the sentence that leads into a paragraph can be in one that was not picked
    raters._as_input = lambda group, _: as_input(group, by_id)
    raters.invoke_with_fallback = careful_invoke(budget, model, run)
    try:
        with redirect_stdout(io.StringIO()):  # the raters print every problem with the raw error
            result = raters.rate_agreement(document.picked(), TERMS, WAY)
    finally:
        raters._as_input = as_input
    failed = {i for p in result.problems if p["kind"] == "failed_call" for i in p["ids"]}
    if budget.stopped or any(r.label is None and r.id in failed for r in result.ratings):
        raise ft.NotSent(budget.stopped or f"a call failed. {run['error']}")
    return {"rows": {r.id: [r.label, r.harm, r.reason] for r in result.ratings}, "cost_usd": run["cost_usd"]}


def missing(documents, state, model):
    return [d for d in documents if d.name not in state["rated"].get(model.id, {})]


def run_missing(documents, models, budget):
    """One document after another. Says why when a model could not be finished."""
    cr.set_up()  # no backup model and no tracing
    if cr.tracing_is_enabled():
        raise Problem("LangSmith tracing is still on, so nothing was sent.")
    for model in models:
        for d in missing(documents, budget.state, model):
            try:
                done = rate(d, model, budget)
            except ft.NotSent as e:
                print(f"  {model.id}: stopped at {d.name}, {e}")
                break
            budget.state["rated"].setdefault(model.id, {})[d.name] = done
            ft.write(budget.path, budget.state)
            print(f"  {model.id}: {d.name} saved, ${done['cost_usd']:.4f}", flush=True)
        if budget.stopped:
            return


@contextmanager
def only_one():
    LOCAL.mkdir(parents=True, exist_ok=True)
    with open(LOCAL / "lock", "w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Problem("This check is already running in another window.") from None
        yield


# ---------- the counts ----------

def tally(rows):
    """rows are (id, types, label)"""
    caught = sum(label == "concerning" for _, _, label in rows)
    return {"paragraphs": len(rows), "caught": caught, "missed": len(rows) - caught}


def passed(unfair):
    return unfair["caught"] * 100 >= unfair["paragraphs"] * PASS_PERCENT


def score(documents, rated):
    rows, others = [], []
    for d in documents:
        answers = rated[d.name]["rows"]
        rows += [(f"{d.name} {i}", types, answers[i][0]) for i, types in d.unfair.items()]
        others += [(f"{d.name} {i}", answers[i][0]) for i in d.others]

    def clearly(some, kind=None):
        return [r for r in some if CLEARLY in ([r[1][kind]] if kind else r[1].values())]

    by_type = {kind: [r for r in rows if kind in r[1]] for kind in TYPES}
    return {
        "unfair": tally(rows), "clearly_unfair": tally(clearly(rows)),
        "types": {kind: {"name": TYPES[kind], "all": tally(some), "clearly_unfair": tally(clearly(some, kind))}
                  for kind, some in by_type.items() if some},
        "misses": [{"id": i, "types": types, "answer": label or "not checked"}
                   for i, types, label in rows if label != "concerning"],
        "others": {"paragraphs": len(others), "flagged": sum(label == "concerning" for _, label in others),
                   "not_checked": sum(label is None for _, label in others),
                   "flagged_ids": [i for i, label in others if label == "concerning"]},
        "cost_usd": round(sum(r["cost_usd"] for r in rated.values()), 4),
    }


def points(r):
    """Percent of the unfair caught, minus percent of the others flagged. Exact, not rounded."""
    unfair, others = r["unfair"], r["others"]
    return 100 * (Fraction(unfair["caught"], unfair["paragraphs"]) - Fraction(others["flagged"], others["paragraphs"]))


def best(results):
    """The name of the model that wins by SECOND_RULES, None when nobody reaches the pass mark."""
    able = {name: r for name, r in results.items() if passed(r["unfair"])}
    if not able:
        return None
    top = max(points(r) for r in able.values())
    close = [name for name, r in able.items() if top - points(r) <= CLOSE]
    return min(close, key=lambda name: (able[name]["cost_usd"], -points(able[name])))


def decide(results):
    def company(name):
        return name.split("/")[0]

    winner = best(results)
    backup = best({name: r for name, r in results.items() if company(name) != company(winner)}) if winner else None
    return {"winner": winner, "backup": backup, "points": {name: round(float(points(r)), 1) for name, r in results.items()}}


def add_up(first, second):
    """Both rounds of one model together."""
    return {part: {key: first[part][key] + second[part][key] for key in second[part] if key != "flagged_ids"}
            for part in ("unfair", "others")}


def first_round():
    """The report of the first round. It has to be finished, with the prompt and the splitter of now."""
    path = report_path("practice", fingerprint(documents_for("practice")))
    report = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"models": {}}
    if absent := [name for name in SECOND_MODELS if name not in report["models"]]:
        raise Problem("The second round needs the first round, finished with the same prompt. "
                      f"There is no result of it for {', '.join(absent)}.")
    return report


def make_report(kind, documents, models, state, first=None):
    report = {
        "check": kind, "date": date.today().isoformat(), "source": SOURCE,
        "prompt": raters.AGREEMENT_RULES_PATH.name, "fingerprint": state["fingerprint"],
        "seed": SECOND_SEED if kind == "second" else SEED,
        "rules": {"flagged": "the app says concerning", "pass_percent": PASS_PERCENT,
                  "levels": {"2": "potentially unfair", "3": "clearly unfair"}, "others": ABOUT_OTHERS},
        "documents": {d.name: {"paragraphs": len(d.pieces), "unfair": len(d.unfair), "others": len(d.others),
                               "not_matched": d.trouble} for d in documents},
        "models": {m.id: {"temperature": temperature_of(m),
                          **score(documents, state["rated"][m.id])} for m in models},
    }
    if kind == "second":
        report["rules"]["decision"] = SECOND_RULES
        report["decision"] = decide(report["models"])
        report["all_9_for_information"] = {name: add_up(first["models"][name], r) for name, r in report["models"].items()}
    return report


def save_misses(path, documents, models, state):
    """The text of every miss, for the person who wants to read them. Stays on this computer."""
    out = []
    for m in models:
        for d in documents:
            for p in d.pieces:
                label, _, reason = state["rated"][m.id][d.name]["rows"].get(p.id, (None, None, None))
                if p.id in d.unfair and label != "concerning":
                    out.append(f"{m.id}\n{d.name} {p.id}, {in_words(d.unfair[p.id])}\n"
                               f"The app: {label or 'not checked'}. {reason or ''}\n\n{p.text}\n")
    path.write_text(("\n" + "-" * 80 + "\n").join(out), encoding="utf-8")


# ---------- the screen ----------

def in_words(types):
    return ", ".join(f"{TYPES[kind]} ({'clearly' if level == CLEARLY else 'potentially'} unfair)"
                     for kind, level in types.items())


def show_plan(documents, models, state, most, first=None):
    print(f"\n{'document':18}{'paragraphs':>11}{'unfair':>8}{'clearly':>9}{'others':>8}")
    for d in documents:
        clearly = sum(CLEARLY in types.values() for types in d.unfair.values())
        print(f"{d.name:18}{len(d.pieces):>11}{len(d.unfair):>8}{clearly:>9}{len(d.others):>8}")
    total = sum(len(d.unfair) for d in documents)
    print(f"{'together':18}{sum(len(d.pieces) for d in documents):>11}{total:>8}")
    for d in documents:
        for line in d.trouble:
            print(f"  {d.name}: {line}")
    print(f"\n{'model':30}{'$ in / out per million':>24}{'times':>7}{'calls':>7}{'expected':>10}   settings")
    expected = 0
    for m in models:
        calls, cost = estimate(documents, m)
        if first:
            r = first["models"][m.id]
            cost = measured_estimate(documents, r["cost_usd"] / (r["unfair"]["paragraphs"] + r["others"]["paragraphs"]))
        expected += cost
        done = len(documents) - len(missing(documents, state, m))
        notes = ["temperature 0" if m.temperature else "accepts no temperature", "its own default thinking",
                 f"goes away on {m.ends}" if m.ends else "", f"{done} of {len(documents)} documents done" if done else ""]
        print(f"{m.id:30}{f'{m.price_in * 1e6:.3f} / {m.price_out * 1e6:.3f}':>24}{times_the_price(m):>7.2f}{calls:>7}"
              f"{f'${cost:.2f}':>10}   {', '.join(filter(None, notes))}")
    how = ("From what each model cost for one paragraph in the first round, as measured." if first else
           "For a model other than gemini-3.6-flash it is a guess, because nobody has measured how long it thinks.")
    print(f"\nexpected in all ${expected:.2f}. {how}\nA paragraph without a complete answer is asked once more, as in the app.")
    if used := state["spent_usd"] + state["open_usd"]:
        print(f"already spent ${used:.2f}")
    if most:
        print(f"the most it may cost ${most:.2f}")
    if first:
        print(f"\n{SECOND_RULES}")


def show_report(report):
    for name, r in report["models"].items():
        def line(words, t):
            share = f"{t['caught'] / t['paragraphs']:.0%}" if t["paragraphs"] else ""
            return f"  {words:42}{t['caught']:>4} of {t['paragraphs']:<4}{share:>6}{t['missed']:>5} missed"

        print(f"\n{name}, prompt {report['prompt']}, ${r['cost_usd']:.4f}")
        print(line("unfair paragraphs caught", r["unfair"]))
        print(line("only the clearly unfair", r["clearly_unfair"]))
        for t in r["types"].values():
            print(line(f"  {t['name']}", t["all"]))
            if t["clearly_unfair"]["paragraphs"]:
                print(line("    only the clearly unfair", t["clearly_unfair"]))
        for miss in r["misses"]:
            print(f"  missed: {miss['id']}, {in_words(miss['types'])}: {miss['answer']}")
        o = r["others"]
        print(f"  other paragraphs flagged: {o['flagged']} of {o['paragraphs']}, {o['not_checked']} not checked")
        if report["check"] == "exam":
            print(f"\n{'PASSED' if passed(r['unfair']) else 'NOT PASSED'}. The pass mark is {report['rules']['pass_percent']}% "
                  "of the unfair paragraphs, set before the exam.")
    if report["check"] == "second":
        show_decision(report)
    print(f"\n{ABOUT_OTHERS}\nDocuments: {SOURCE['corpus']}, by {SOURCE['authors']} (2019).")


def show_decision(report):
    def share(count, t):
        return f"{count} of {t['paragraphs']} ({count / t['paragraphs']:.1%})"

    def table(title, results):
        print(f"\n{title}\n{'model':30}{'unfair caught':>20}{'others flagged':>20}{'points':>8}")
        for name, r in results.items():
            print(f"{name:30}{share(r['unfair']['caught'], r['unfair']):>20}"
                  f"{share(r['others']['flagged'], r['others']):>20}{float(points(r)):>8.1f}")

    decision = report["decision"]
    table(f"the {SECOND} new documents, which decide", report["models"])
    table(f"all {PRACTICE + SECOND} documents, only for information", report["all_9_for_information"])
    print(f"\n{report['rules']['decision']}\n")
    if decision["winner"]:
        print(f"Winner: {decision['winner']}\nBackup: {decision['backup'] or 'none, no model of another company reached '
              f'{PASS_PERCENT}%'}")
    else:
        print(f"No model reached {PASS_PERCENT}%, so nobody is picked.")


# ---------- all of it ----------

def fingerprint(documents):
    """Changes when anything that decides the result does."""
    parts = [CORPUS_SHA256, raters.agreement_rules(TERMS).text, raters.PARAGRAPHS_PER_CALL[WAY],
             [[d.name, d.pieces, d.unfair, d.others] for d in documents]]
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:12]


def load_state(path, mark):
    if not path.exists():
        return {"fingerprint": mark, "spent_usd": 0.0, "open_usd": 0.0, "rated": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def version_of(kind, mark):
    # a new prompt is a new practice, with its own files. there is only one exam
    return "exam" if kind == "exam" else f"{kind}_{raters.AGREEMENT_RULES_PATH.stem.rpartition('_')[2]}_{mark}"


def report_path(kind, mark):
    return REPORTS / f"expert_check_{version_of(kind, mark)}.json"


def check(kind, names, run, most):
    exam, second = kind == "exam", kind == "second"
    if run and not (most and math.isfinite(most) and most > 0):
        raise Problem("--run needs --most, the most it may cost in dollars, like --most 2.")
    done = REPORTS / "expert_check_exam.json"
    if exam and done.exists():
        show_report(json.loads(done.read_text(encoding="utf-8")))
        print("\nThe exam has already run. It runs only once.")
        return 1
    if exam and len(names) != 1:
        raise Problem("The exam is for one model. Name it with --model.")
    if second and names:
        raise Problem("The second round is always for the same 3 models, so it takes no --model.")

    documents = documents_for(kind)
    first = first_round() if second else None
    models = read_models(dict.fromkeys(names or (SECOND_MODELS if second else PRACTICE_MODELS)))
    for m in models if second else ():
        if first["models"][m.id]["temperature"] != temperature_of(m):
            raise Problem(f"{m.id} no longer takes the same temperature as in the first round.")
    mark = fingerprint(documents)
    path = LOCAL / f"{version_of(kind, mark)}.json"
    public = report_path(kind, mark)

    with only_one() if run else nullcontext():
        state = load_state(path, mark)
        if state["fingerprint"] != mark:
            raise Problem("The prompt, the splitter or the documents changed after the exam had started. "
                          "Put them back as they were to continue.")
        if exam and state.get("model", names[0]) != names[0]:
            raise Problem(f"The exam has started with {state['model']}, so it can only go on with that model.")
        show_plan(documents, models, state, most, first)
        todo = any(missing(documents, state, m) for m in models)
        if not run:
            print("\nNothing was sent to a model. To start, add: --run --most DOLLARS")
            return 0
        if todo:
            left = ft.key_left()
            needed = most - state["spent_usd"] - state["open_usd"]
            if left is not None and left < needed:
                raise Problem(f"The key has ${left:.2f} left, and ${needed:.2f} is needed.")
            if exam:
                try:
                    typed = input('\nThe exam can be done one time. Type "run once" to start: ')
                except (KeyboardInterrupt, EOFError):
                    typed = ""
                if typed.strip() != "run once":
                    print("\nNot started.")
                    return 1
                state["model"] = names[0]
            budget = Budget(state, most, path)
            try:
                run_missing(documents, models, budget)
            except KeyboardInterrupt:
                budget.stop("by you")
            if budget.stopped:
                print(f"  Stopped: {budget.stopped}")
        finished = [m for m in models if not missing(documents, state, m)]
        if second and len(finished) < len(models):
            print(f"\nNothing is decided or shown until all {len(models)} models are finished. "
                  f"${state['spent_usd']:.2f} counted as spent. The same command continues.")
            return 1
        if exam and not finished:
            print(f"\nNot scored. ${state['spent_usd']:.2f} counted as spent. The same command continues.")
            return 1
        if finished:
            report = make_report(kind, documents, finished, state, first)
            if kind == "practice" and public.exists():  # keep the models of an earlier command
                report["models"] = {**json.loads(public.read_text(encoding="utf-8"))["models"], **report["models"]}
            save_misses(path.with_name(f"{path.stem}_misses.txt"), documents, finished, state)
            show_report(report)
            ft.write(public, report)  # last, because for the exam this file says that it is done
            print(f"\nCounts and ids are in {public.name}. The text of the misses is in {path.stem}_misses.txt "
                  f"in {LOCAL.name}/, which git ignores.")
        if len(finished) < len(models):
            print(f"\nNot scored: {', '.join(m.id for m in models if m not in finished)}. The same command continues.")
            return 1
        return 0


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--second", action="store_true", help="6 new practice documents, 3 models, picks one")
    parser.add_argument("--exam", action="store_true", help="the 5 exam documents, one time only, for one model")
    parser.add_argument("--model", nargs="+", default=[], metavar="NAME", help="as on OpenRouter")
    parser.add_argument("--run", action="store_true", help="real calls, costs money")
    parser.add_argument("--most", type=float, metavar="DOLLARS", help="the hard stop, over all starts together")
    args = parser.parse_args(argv)
    try:
        if args.exam and args.second:
            raise Problem("--second and --exam are two different checks. Take one of them.")
        return check("exam" if args.exam else "second" if args.second else "practice", args.model, args.run, args.most)
    except Problem as e:
        print(e)
        return 1


if __name__ == "__main__":
    sys.exit(main())
