# legal_bert.py
# Idea C of accuracy_rules.md, try 1 of 3: does Legal-BERT, trained on the labels of the
# experts, help against the extra flags?
#
# usage, from anywhere:
#   python evaluation/legal_bert.py     # free. a start that stopped goes on with the same command
#
# It trains on "examples_and_training" and is tested on the rated paragraphs of the 9 practice
# documents. 5 training documents are kept aside: only they choose when to stop and the cutoff.
# TF-IDF with logistic regression, the simplest thing that could work, gets the same data.
# The weights and scores stay in data/processed/. The report has only counts and ids.

import hashlib
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter
from datetime import date
from importlib.metadata import version

if __name__ == "__main__":  # nothing here needs a key, so .env is not read
    os.environ["PYTHON_DOTENV_DISABLED"] = "1"

import exam_lock
import practice_results as pr
from relabel import Problem

ec = pr.ec

# ---------- set before any result was seen ----------

MODEL, REVISION = "nlpaueb/legal-bert-base-uncased", "15b570cbf88259610b082a167dacc190124f60f6"
ASIDE, ASIDE_SEED = 5, 2026
SEEDS = (1, 2, 3)
EPOCHS, BATCH, RATE, MOST_TOKENS = 5, 16, 2e-5, 512  # the best of the 5 epochs is kept
SAME = 0.8  # of the 5-word groups of the shorter paragraph, and it counts as a copy
CATCH, EXTRA = 121, 40  # the goals
NAME = "legal_bert_1"


def word_groups(text):
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[i:i + 5]) for i in range(max(1, len(words) - 4))}


def is_copy(groups, others):
    return any(len(groups & o) >= SAME * min(len(groups), len(o)) for o in others)


def read_training(practice):
    """(rows to train on, rows of the 5 documents kept aside, ids of the copies taken out)"""
    names = json.loads(exam_lock.PATH.read_text(encoding="utf-8"))["examples_and_training"]
    aside = set(random.Random(ASIDE_SEED).sample(sorted(names), ASIDE))
    seen = [word_groups(p["text"]) for d in practice for p in d["paragraphs"]]
    train, kept, copies = [], [], []
    for name in names:
        document = ec.read_document(name)
        for p in document.pieces:
            row = {"key": f"{name} {p.id}", "document": name, "text": p.text, "marked": p.id in document.unfair}
            (copies if is_copy(word_groups(p.text), seen) else kept if name in aside else train).append(row)
    return train, kept, copies


def train_tfidf(train, aside, test):
    """(scores of aside, scores of test). Every setting is a usual one, nothing was chosen."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                          LogisticRegression(class_weight="balanced", max_iter=2000))
    model.fit([r["text"] for r in train], [r["marked"] for r in train])
    return [model.predict_proba([r["text"] for r in rows])[:, 1].tolist() for rows in (aside, test)]


def train_bert(train, aside, test, seed):
    """(scores of aside, scores of test, what to remember about the training)"""
    import torch
    from sklearn.metrics import average_precision_score
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, logging
    logging.set_verbosity_error()
    torch.manual_seed(seed)
    dice, began = random.Random(seed), time.time()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    words = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, revision=REVISION, num_labels=1, use_safetensors=False).to(device)

    def logits(rows):
        ready = words([r["text"] for r in rows], truncation=True, max_length=MOST_TOKENS, padding=True, return_tensors="pt")
        return model(**ready.to(device)).logits[:, 0]

    def scores(rows):
        model.eval()
        with torch.no_grad():
            return [s for i in range(0, len(rows), 32) for s in torch.sigmoid(logits(rows[i:i + 32])).tolist()]

    marked = sum(r["marked"] for r in train)
    loss_of = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(train) - marked) / marked, device=device))
    steps = EPOCHS * math.ceil(len(train) / BATCH)
    learner = torch.optim.AdamW(model.parameters(), lr=RATE, weight_decay=0.01)
    pace = torch.optim.lr_scheduler.LambdaLR(learner, lambda n: min((n + 1) / (steps / 10), (steps - n) / (steps * 0.9)))
    best, by_epoch = None, []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = dice.sample(train, len(train))
        for i in range(0, len(order), BATCH):
            rows = order[i:i + BATCH]
            loss = loss_of(logits(rows), torch.tensor([float(r["marked"]) for r in rows], device=device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            learner.step()
            pace.step()
            learner.zero_grad()
        a = scores(aside)
        by_epoch.append(round(float(average_precision_score([r["marked"] for r in aside], a)), 4))
        print(f"  seed {seed}, epoch {epoch} of {EPOCHS}: {by_epoch[-1]} on the 5 documents, {time.time() - began:.0f} s", flush=True)
        if by_epoch[-1] > max(by_epoch[:-1], default=0):
            best = (a, scores(test), epoch)
            torch.save(model.state_dict(), ec.LOCAL / NAME / f"seed_{seed}.pt")
    cut = sum(len(words(r["text"])["input_ids"]) > MOST_TOKENS for r in train + aside + test)
    return *best[:2], {"seed": seed, "epoch": best[2], "by_epoch": by_epoch, "device": device,
                       "seconds": round(time.time() - began), "cut_at_512_tokens": cut}


def saved_or_trained(train, aside, test, seed):
    """One seed. When it is finished its scores are saved, and the next start uses them."""
    path = ec.LOCAL / NAME / f"seed_{seed}.json"
    data = [[(r["text"], r["marked"]) for r in rows] for rows in (train, aside, test)]
    mark = hashlib.sha256(json.dumps([MODEL, REVISION, EPOCHS, BATCH, RATE, MOST_TOKENS, seed, data]).encode()).hexdigest()[:12]
    if path.exists() and (state := json.loads(path.read_text(encoding="utf-8")))["mark"] == mark:
        return state["aside"], state["test"], state["about"]
    a, t, about = train_bert(train, aside, test, seed)
    ec.ft.write(path, {"mark": mark, "aside": a, "test": t, "about": about})
    return a, t, about


def cutoff_for(scores, marked, keep):
    """The highest cutoff that keeps this many of the unfair ones. It is half way between the
    last one that is kept and the next score below it."""
    last = sorted((s for s, m in zip(scores, marked) if m), reverse=True)[keep - 1]
    return (last + max((s for s in scores if s < last), default=0)) / 2


def two(rows):
    caught, extra = sum(r["marked"] for r in rows), sum(not r["marked"] for r in rows)
    return {"caught": caught, "extra": extra, "goals_reached": caught >= CATCH and extra <= EXTRA}


def results(aside, aside_scores, test, scores):
    from sklearn.metrics import roc_auc_score
    rows = [r | {"score": s, "flag": r["label"] == "concerning"} for r, s in zip(test, scores, strict=True)]
    marked = [r["marked"] for r in aside]
    cutoff = cutoff_for(aside_scores, marked, math.ceil(sum(marked) * CATCH / 133))  # catches the same part there as the goal
    in_hindsight = cutoff_for(scores, [r["marked"] for r in rows], CATCH)
    flags, stay, cutoffs = [r for r in rows if r["flag"]], [], {}
    for name in sorted({r["document"] for r in rows}):  # the cutoff never sees the document it is used on
        others = [r for r in flags if r["document"] != name]
        cutoffs[name] = cutoff_for([r["score"] for r in others], [r["marked"] for r in others], sum(r["marked"] for r in others))
        stay += [r for r in flags if r["document"] == name and r["score"] > cutoffs[name]]
    gone = [r for r in flags if r not in stay]
    missed = [r for r in rows if r["marked"] and not r["flag"]]
    found = [r for r in missed if r["score"] > cutoff]
    added = [r for r in rows if not r["marked"] and not r["flag"] and r["score"] > cutoff]
    return {
        "alone": two([r for r in rows if r["score"] > cutoff]) | {
            "cutoff": cutoff, "area_under_curve": round(float(roc_auc_score([r["marked"] for r in rows], scores)), 4),
            f"extra_when_{CATCH}_are_caught_in_hindsight": sum(r["score"] > in_hindsight and not r["marked"] for r in rows)},
        "second_opinion": two(stay) | {
            "cutoffs": cutoffs, "taken_away_extra": [r["key"] for r in gone if not r["marked"]],
            "taken_away_unfair": [r["key"] for r in gone if r["marked"]],
            "by_harm": {harm: {"flags": n, "taken_away_extra": sum(r["harm"] == harm and not r["marked"] for r in gone),
                               "taken_away_unfair": sum(r["harm"] == harm and r["marked"] for r in gone)}
                        for harm, n in Counter(r["harm"] for r in flags).most_common()}},
        "missed_by_gemini": {"missed": len(missed), "found": [r["key"] for r in found], "extra_flags_added": len(added),
                             "together": two([r for r in rows if r["flag"]] + found + added)}}


def show(report):
    print(f"\n{'':34}{'caught of 133':>14}{'extra of 133':>14}   goals: {CATCH} or more, {EXTRA} or fewer")
    print(f"{'Gemini today':34}{pr.COUNTS['marked_flagged']:>14}{pr.COUNTS['others_flagged']:>14}   no")
    for name, r in report["results"].items():
        for what, x in (("alone", r["alone"]), ("second opinion", r["second_opinion"]), ("added to Gemini", r["missed_by_gemini"]["together"])):
            print(f"{name + ', ' + what:34}{x['caught']:>14}{x['extra']:>14}   {'yes' if x['goals_reached'] else 'no'}")


def main():
    try:
        practice = pr.load()
        test = pr.rated_rows(practice)
        train, aside, copies = read_training(practice)
        (ec.LOCAL / NAME).mkdir(parents=True, exist_ok=True)
        print(f"{len(train)} paragraphs to train on, {len(aside)} aside, {len(copies)} copies taken out", flush=True)
        a, t = train_tfidf(train, aside, test)
        runs = [saved_or_trained(train, aside, test, seed) for seed in SEEDS]
    except Problem as e:
        print(e)
        return 1
    average = [[sum(x) / len(x) for x in zip(*(run[i] for run in runs))] for i in (0, 1)]
    of = {"Legal-BERT": results(aside, average[0], test, average[1]), "TF-IDF": results(aside, a, test, t)}
    of |= {f"Legal-BERT seed {run[2]['seed']}": results(aside, run[0], test, run[1]) for run in runs}
    report = {
        "check": "idea C: a small trained model, try 1 of 3", "date": date.today().isoformat(),
        "goals": {"caught_at_least": CATCH, "extra_at_most": EXTRA}, "gemini_today": pr.COUNTS,
        "data": {"train": sorted({r["document"] for r in train}), "aside": sorted({r["document"] for r in aside}),
                 "train_paragraphs": len(train), "train_unfair": sum(r["marked"] for r in train), "aside_paragraphs": len(aside),
                 "aside_unfair": sum(r["marked"] for r in aside), "copies_taken_out": [r["key"] for r in copies]},
        "settings": {"model": MODEL, "revision": REVISION, "aside_seed": ASIDE_SEED, "epochs": EPOCHS, "batch": BATCH, "rate": RATE},
        "training": [run[2] for run in runs],
        "versions": {"python": sys.version.split()[0], **{p: version(p) for p in ("torch", "transformers", "scikit-learn", "numpy")}},
        "results": of}
    ec.ft.write(ec.REPORTS / f"{NAME}.json", report)
    show(report)
    print(f"\nSaved in evaluation/reports/{NAME}.json.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
