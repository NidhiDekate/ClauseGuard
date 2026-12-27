# tosdr_check.py
# Can the badges of ToS;DR replace answers from people? For each of my 129 answers it takes the 5 most
# similar ToS;DR sentences, and their majority says "warn" or "normal". Free, no AI model.
# usage: python evaluation/tosdr_check.py     (the report has only counts and ids, the screen has examples)

import csv
import hashlib
import json
import os
import random
import re
import sys
import textwrap
import time
from collections import Counter

if __name__ == "__main__":  # nothing here needs a key, so .env is not read
    os.environ["PYTHON_DOTENV_DISABLED"] = "1"

import requests
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

import second_look_2 as two
from relabel import Problem

ec, lb, pr, sl = two.ec, two.lb, two.pr, two.sl

# set before any result was seen
RULE = {sl.WARN: (35, 49), sl.NORMAL: (56, 80)}  # at least this many, of this many answers
MEANS = {"bad": sl.WARN, "blocker": sl.WARN, "good": sl.NORMAL, "neutral": sl.NORMAL}
NEAREST, SHOWN, SEED = 5, 10, 2031
PRIVACY_TOPICS = {"Trackers", "Personal Data", "Types of Information Collected", "Advertising", "Logs", "Anonymity", "Law and Government Requests", "Third Parties"}
PRIVACY_TITLE = re.compile(r"personal|\bdata\b|privacy policy|GDPR|CCPA|LGPD|information (is used|they collect)", re.I)
FOLDER = ec.LOCAL.parent / "tosdr"
SENTENCES = "https://zenodo.org/api/records/15014823/files/training_tosdr_all_data.csv/content"
MD5 = "8d4d618bce46037fbed213f4f109516c"  # as Zenodo gives it
CASES = "https://api.tosdr.org/case/v2?page={}"  # with a "/" before the "?" it answers 404


def download(wait=3):
    """(the sentences, the cases). What is there already is not downloaded again."""
    table, saved, cases, page, last = FOLDER / "training_tosdr_all_data.csv", FOLDER / "cases.json", [], 1, 1
    FOLDER.mkdir(parents=True, exist_ok=True)
    try:
        content = table.read_bytes() if table.exists() else requests.get(SENTENCES, timeout=60).content
        if hashlib.md5(content).hexdigest() != MD5:
            raise Problem("The download did not work: the sentences are not the file of Zenodo.")
        table.write_bytes(content)
        while not saved.exists() and page <= last:
            time.sleep(wait)
            found = requests.get(CASES.format(page), timeout=60).json()["parameters"]  # an error page has no "parameters"
            cases, last, total, page = cases + found["cases"], found["_page"]["end"], found["_page"]["total"], page + 1
    except (requests.RequestException, KeyError, TypeError, ValueError) as e:
        raise Problem(f"The download did not work, or a field is missing: {type(e).__name__} {e}") from None
    if not saved.exists():
        if len({c["id"] for c in cases}) != total:
            raise Problem("The download did not work: some cases are missing.")
        ec.ft.write(saved, cases)
    return list(csv.DictReader(table.open(newline="", encoding="utf-8"))), sl.read(saved)


def plain(text):
    """ToS;DR's file has most common words taken out, so they go out of every text, or no copy would be found."""
    return " ".join(w for w in re.findall(r"\w\w+", text.lower()) if w not in ENGLISH_STOP_WORDS)


def sort_out(rows, cases, mine):
    """Every sentence with its badge, and with "why" it is left out, or None. No copy of a text in mine may stay."""
    badges, mine = {str(c["id"]): c["classification"] for c in cases}, [lb.word_groups(plain(t)) for t in mine]
    seen, out = set(), []
    for r in rows:
        badge, words = badges.get(r["case_id"]), plain(r["sentence"])
        once = (words, MEANS.get(badge))
        why = ("no badge" if badge not in MEANS else
               "privacy only" if r["topic_title"] in PRIVACY_TOPICS or PRIVACY_TITLE.search(r["case_title"]) else
               "copy of my paragraphs" if lb.is_copy(lb.word_groups(words), mine) else
               "the same sentence again" if once in seen else None)
        seen |= set() if why else {once}
        out.append({"sentence": r["sentence"], "title": r["case_title"], "badge": badge, "plain": words, "means": once[1], "why": why})
    return out


def compare(answers, sentences):
    """Each answer with its nearest sentences and what most of them say. TF-IDF is set as in legal_bert.py."""
    words = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    table = words.fit_transform([s["plain"] for s in sentences])
    near = (words.transform([plain(a["text"]) for a in answers]) @ table.T).toarray()
    best = [[sentences[i] for i in sorted(range(len(sentences)), key=lambda i: -row[i])[:NEAREST]] for row in near]
    return [a | {"near": b, "warn": (n := sum(s["means"] == sl.WARN for s in b)), "says": sl.WARN if n > NEAREST / 2 else sl.NORMAL}
            for a, b in zip(answers, best)]


def main():
    try:
        (rows, cases), practice = download(), pr.load()
        answers = sl.my_examples(pr.rated_rows(practice), sl.my_answers()) + two.new_answers()
        if Counter(a["answer"] for a in answers) != {a: of for a, (_, of) in RULE.items()}:
            raise Problem("The rule was written for 49 warn and 80 normal answers, and the files have other counts.")
        rows = sort_out(rows, cases, [p["text"] for d in practice for p in d["paragraphs"]] + [a["text"] for a in answers])
        result = compare(answers, kept := [r for r in rows if not r["why"]])
    except (Problem, KeyError) as e:  # a KeyError is a field that is missing
        print(f"Stopped: {type(e).__name__} {e}")
        return 1
    differ = [a for a in result if a["says"] != a["answer"]]
    agrees = {a: {"agrees": of - sum(d["answer"] == a for d in differ), "of": of, "at_least": least} for a, (least, of) in RULE.items()}
    report = {"check": "can the badges of ToS;DR replace answers from people", "badges": Counter(str(r["badge"]) for r in rows),
              "left_out": Counter(r["why"] for r in rows if r["why"]), "badges_used": Counter(r["badge"] for r in kept), "agrees": agrees,
              "use_tosdr": all(r["agrees"] >= r["at_least"] for r in agrees.values()), "differ_ids": [d["key"] for d in differ]}
    ec.ft.write(ec.REPORTS / "tosdr_check.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "differ_ids"}, indent=1))
    for a in random.Random(SEED).sample(differ, min(SHOWN, len(differ))):
        print(f"\n{a['key']}: I say {a['answer']}, ToS;DR says {a['says']} ({a['warn']} of {NEAREST} warn), nearest is \"{a['near'][0]['badge']}\"")
        for text in (a["text"], a["near"][0]["sentence"], a["near"][0]["title"]):  # data: no control signs reach the terminal
            print("  -", textwrap.shorten("".join(c if c.isprintable() else " " for c in text), 300))
    return 0


if __name__ == "__main__":
    sys.exit(main())
