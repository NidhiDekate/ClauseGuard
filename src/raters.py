# raters.py
# Rates every paragraph of a lease, and accounts for every one.
#
# Other agreements go the same way, with their own rules: prompt g2, its list of
# harms, what to read first, and no topics. See rate_agreement() and agreement_rules().
#
# Three ways, chosen by CLAUSEGUARD_RATER. None is the default, because nobody has
# picked a winner:
#   A  one call for each paragraph
#   B  one call with the whole lease
#   C  one call for every few paragraphs, in lease order
#
# The only difference is how many paragraphs go into one call. The prompt, the
# model, the reading of the reply and the second try are the same code.
#
# The answer is built from the paragraphs, not from what the model returned. So
# whatever a model skips, repeats, invents or cuts off, the paragraph is there:
# rated, or with no label, which means "not checked".

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, NamedTuple

from langchain_core.messages import SystemMessage
from langchain_core.prompts import ChatPromptTemplate

from lease_topics import OTHER, TOPICS
import llm
from llm import SlowBackup, app_backup, error_name, in_this_run, invoke_with_fallback

RULES_PATH = Path(__file__).resolve().parent / "prompts" / "system_prompts" / "clause_classifier_v9.txt"

# worst first. the order is a product decision, and the prompt states the same one.
HARMS = ("home", "open_cost", "right", "landlord_alone", "fixed_cost")
LABELS = ("concerning", "neutral", "favorable")  # worst first too

# the same for agreements that are not leases
AGREEMENT_RULES_PATH = RULES_PATH.with_name("agreement_classifier_g2.txt")
AGREEMENT_HARMS = ("essential", "open_cost", "right", "they_decide", "fixed_cost")

# a harm in both lists has the same place in both, so one ranking works for both
HARM_RANK = {harm: n for harms in (HARMS, AGREEMENT_HARMS) for n, harm in enumerate(harms)}

# the only thing that differs between the ways. None is the whole lease.
PARAGRAPHS_PER_CALL = {"A": 1, "B": None, "C": 5}

WORKERS = 6  # same as MAX_CONCURRENT_CALLS in src/agents/graph.py

# how long the backup model may take for one document, counted from when it is first needed.
# streamlit_app.py tells the visitor "3 minutes". a run on Gemini has no limit as a whole,
# only each call has one: MAIN_SECONDS in src/llm.py.
BACKUP_SECONDS = 180

# room for the answer, thinking included. on the FTC lease the longest replies were
# 2,351 tokens for one paragraph and 9,966 for all 15. this is more than double
# both. it only stops a runaway: tokens that are not used cost nothing.
TOKENS_PER_CALL = 4_000
TOKENS_PER_PARAGRAPH = 1_200
MOST_OUTPUT_TOKENS = 65_536  # the most that both gemini models allow. the backup allows more

# way A pays for one call per paragraph, so a very long lease has to stop somewhere.
MOST_PARAGRAPHS_WAY_A = 150


class TooManyParagraphs(ValueError):
    """The message is written for the person who uploaded the lease."""


class Rating(NamedTuple):
    id: str
    text: str
    label: str | None = None   # None means not checked
    harm: str | None = None    # only when concerning
    topics: tuple = ()         # one or more of TOPICS, or only OTHER
    reason: str | None = None
    common: str | None = None  # whether the term is common. only for saved results, never shown
    first: bool | None = None  # only when concerning, and never for a lease. None means the AI did not say

    @property
    def complete(self):
        return bool(self.label and self.reason and self.topics and (self.harm or self.label != "concerning"))


class Result(NamedTuple):
    ratings: list   # one Rating for every paragraph, in lease order
    problems: list  # {"kind", "ids", "detail"}. unknown ids are words of the AI, so never print those
    limit: bool = False  # nothing was checked, because both models refused for a limit or for credit

    @property
    def failed(self):
        """The paragraphs that are not checked because no model worked, also not the backup."""
        ids = {i for p in self.problems if p["kind"] == "failed_call" for i in p["ids"]}
        return [r.id for r in self.ratings if r.label is None and r.id in ids]


class Rules(NamedTuple):
    text: str  # the system prompt
    read: Callable  # makes a Rating of one row of the reply
    model: dict = {}  # arguments for invoke_with_fallback(). empty is the model for leases


def made_by(lease):
    """The main model and the version of the prompt, like v9 or g2, for the end of the PDF
    and for the request log. The version is the end of the name of the prompt file."""
    path = RULES_PATH if lease else AGREEMENT_RULES_PATH
    return llm.main_model() if lease else llm.AGREEMENT_MODEL, path.stem.rpartition("_")[2]


def load_rules():
    topics = "\n".join(f"- {topic}" for topic in (*TOPICS, OTHER))
    return RULES_PATH.read_text(encoding="utf-8").replace("{topics}", topics)


def agreement_rules(document_type):
    """Prompt g2 for this type. The type is one from our own list in document_types.py,
    never words from the document."""
    text = AGREEMENT_RULES_PATH.read_text(encoding="utf-8")
    text = text.replace("{document_type}", document_type.name).replace("{person}", document_type.person)
    return Rules(text, _as_agreement_rating, {"model_name": llm.AGREEMENT_MODEL, "provider": llm.DEFAULT_PROVIDER})


# ---------- what is sent ----------

def _parent_id(paragraph_id):
    """8 for 8(C), 4 for 4.2, 1.7 for 1.7.D. None for a main number."""
    parent = re.sub(r"(\([A-Z]\)|\.\w+)$", "", paragraph_id)
    return None if parent == paragraph_id else parent


def _lead_in(parent):
    """The sentence that leads into the paragraphs under this one, with its title.
    For a long section that is the first and the last block, not all of it."""
    blocks = [b.strip() for b in re.split(r"\n\s*\n", parent.text) if b.strip()]
    return "\n\n".join(blocks if len(blocks) <= 2 else [blocks[0], blocks[-1]])


def _plain(text):
    """Lease text with no tags in it. Otherwise a lease that contains </paragraph>
    could end its own paragraph and start one we never asked for."""
    return text.replace("<", "&lt;").replace(">", "&gt;")


def _piece_context(piece, asked, by_id):
    """The heading of its section and the sentence that leads into it, without what
    the AI can already see in this call."""
    heading = "" if piece.heading in piece.text else piece.heading
    lead_in = _lead_in(by_id[piece.parent]) if piece.parent and piece.parent not in asked else ""
    return lead_in if heading in lead_in else "\n\n".join(filter(None, (heading, lead_in)))


def _as_input(group, by_id):
    asked = {p.id for p in group}
    parts = []
    for p in group:
        if hasattr(p, "heading"):  # a Piece from agreement_splitter.py, not a Paragraph of a lease
            if context := _piece_context(p, asked, by_id):
                parts.append(f"<context>{_plain(context)}</context>")
            parts.append(f'<paragraph id="{p.id}">\n{_plain(p.text)}\n</paragraph>')
            continue
        parent = _parent_id(p.id)
        # not every lease has one, and no need to repeat it when it is in this call too
        if parent in by_id and parent not in asked:
            parts.append(f"<context>{_plain(_lead_in(by_id[parent]))}</context>")
        parts.append(f'<paragraph id="{p.id}">\n{_plain(p.text)}\n</paragraph>')
    return "\n\n".join(parts)


def reply_limit(count):
    """The most tokens a reply about this many paragraphs may use."""
    return min(TOKENS_PER_CALL + TOKENS_PER_PARAGRAPH * count, MOST_OUTPUT_TOKENS)


def _ask(group, by_id, slow_backup, rules):
    """One call. Returns (reply text, None) or (None, error)."""
    prompt = ChatPromptTemplate.from_messages([SystemMessage(rules.text), ("human", "{paragraphs}")])
    room = reply_limit(len(group))
    try:
        reply = invoke_with_fallback(
            lambda model: prompt | model.model_copy(update={"max_tokens": room}),
            {"paragraphs": _as_input(group, by_id)}, label="rater", slow_backup=slow_backup,
            paragraphs=len(group), **rules.model, **app_backup())
        return str(reply.text), None
    except Exception as e:
        # any failure costs this call, never the paragraphs in it.
        return None, error_name(e)


# ---------- what comes back ----------

def _read_rows(reply):
    """Every complete JSON object with an id, wherever it is in the reply.

    Not json.loads on the whole reply, because one cut-off at the end would then
    lose the paragraphs that did arrive.
    """
    # a draft inside the thinking is not an answer, also when the thinking was cut off
    text = re.sub(r"<think>.*?(</think>|$)", "", reply, flags=re.DOTALL)
    decoder, rows, i = json.JSONDecoder(), [], text.find("{")
    while i != -1:
        end = i + 1
        try:
            value, stop = decoder.raw_decode(text, i)
            if "id" in value:
                rows.append(value)
                end = stop
        except (json.JSONDecodeError, RecursionError):
            pass
        i = text.find("{", end)
    return rows


def _plain_id(value):
    """9 (b), "Section 9(B)" and 9(B). are all the same id."""
    return re.sub(r"^(section|paragraph)|\.$", "", "".join(str(value).split()).casefold())


def _word(row, name, allowed):
    value = row.get(name)
    value = value.strip().lower() if isinstance(value, str) else None
    return value if value in allowed else None


def _sentence(row, name):
    value = row.get(name)
    return value.strip() or None if isinstance(value, str) else None


def _in_list_order(names):
    """Each topic once. "other" only when nothing else fits."""
    return tuple(t for t in TOPICS if t in names) or tuple(t for t in (OTHER,) if t in names)


def _topics(row):
    """The valid ones. A name that is not in the list is ignored."""
    value = row.get("topics")
    value = value if isinstance(value, list) else [value]
    return _in_list_order({v.strip().lower() for v in value if isinstance(v, str)})


def _as_rating(paragraph, row, harms=HARMS):
    """None when the row has no usable label. Other gaps stay visible as None."""
    label = _word(row, "label", LABELS)
    if label is None:
        return None
    return Rating(
        paragraph.id, paragraph.text, label,
        harm=_word(row, "harm", harms) if label == "concerning" else None,
        topics=_topics(row),
        reason=_sentence(row, "reason"), common=_sentence(row, "common"))


def _yes_or_no(row, name):
    """True or False, also when it is written as a word. Anything else is None."""
    return {"true": True, "false": False}.get(str(row.get(name)).strip().lower())


def _as_agreement_rating(piece, row):
    """The same with the other harms. g2 has no topic list, so no rating can miss one."""
    rating = _as_rating(piece, row, AGREEMENT_HARMS)
    return rating and rating._replace(
        topics=(OTHER,), first=_yes_or_no(row, "first") if rating.label == "concerning" else None)


def _worst(ratings):
    """The one to keep when a paragraph has more than one rating. The label decides
    first, so a second answer can never talk a concern away. The topics of all of
    them count, so a topic that was found is not lost with the rating that named it.
    One yes to "read this first" is enough, for the same reason."""
    worst = min(ratings, key=lambda r: (
        LABELS.index(r.label), not r.complete, HARM_RANK.get(r.harm, len(HARMS))))
    said = [r.first for r in ratings if r.first is not None]
    return worst._replace(topics=_in_list_order({t for r in ratings for t in r.topics}),
                          first=any(said) if said else None)


# ---------- what the report needs ----------

def concerning_worst_first(ratings):
    """The concerning ones, by harm and then in the order of the document. One that still has no
    usable harm after the second try comes last, but it is always there."""
    return sorted((r for r in ratings if r.label == "concerning"),
                  key=lambda r: HARM_RANK.get(r.harm, len(HARMS)))


def topics_not_found(ratings):
    """The topics that no paragraph has. When some paragraphs were not checked, the
    report must say so next to this list, because the topic could be in one of them."""
    found = {topic for r in ratings for topic in r.topics}
    return [topic for topic in TOPICS if topic not in found]


# ---------- all of it ----------

def in_groups(paragraphs, way):
    """The paragraphs of each call, in lease order."""
    size = PARAGRAPHS_PER_CALL[way] or max(len(paragraphs), 1)
    return [paragraphs[i:i + size] for i in range(0, len(paragraphs), size)]


def _wait_for(calls, slow_backup, on_wait):
    """Until every call is done. Runs on_wait once, on this thread, as soon as the
    backup model has to wait. Returns what is left to tell: on_wait or None."""
    if on_wait is None:
        return None
    for done in as_completed([*calls, slow_backup.first_wait]):
        if done is slow_backup.first_wait:
            on_wait()
            return None
        if all(call.done() for call in calls):
            return on_wait


def rate_lease(paragraphs, way=None, on_wait=None):
    """Rate every paragraph from split_lease(). Returns a Result.

    Paragraphs with no complete rating are asked once more. After that, one with no
    label at all is "not checked", and one with only a part keeps that part.

    on_wait() is called once if the backup model has to wait for its rate limit, on
    the thread that called this, because Streamlit only shows what that one writes.
    """
    return _rate(paragraphs, Rules(load_rules(), _as_rating), way, on_wait)


def rate_agreement(pieces, document_type, way=None, on_wait=None):
    """The same for the pieces from split_agreement(), with prompt g2."""
    return _rate(pieces, agreement_rules(document_type), way, on_wait)


def _rate(paragraphs, rules, way, on_wait):
    way = way or os.environ.get("CLAUSEGUARD_RATER")
    if way not in PARAGRAPHS_PER_CALL:
        raise ValueError(f"CLAUSEGUARD_RATER must be one of {', '.join(PARAGRAPHS_PER_CALL)}, not {way!r}")
    if way == "A" and len(paragraphs) > MOST_PARAGRAPHS_WAY_A:
        raise TooManyParagraphs(
            f"This lease has {len(paragraphs)} paragraphs. The most that can be checked one by one "
            f"is {MOST_PARAGRAPHS_WAY_A}, so nothing was checked.")

    by_id = {p.id: p for p in paragraphs}
    found = {p.id: [] for p in paragraphs}
    problems = []
    slow_backup = SlowBackup(BACKUP_SECONDS)

    def problem(kind, ids, detail=None):
        problems.append({"kind": kind, "ids": ids, "detail": detail})

    waiting = list(paragraphs)
    for _ in range(2):
        if not waiting:
            break
        groups = in_groups(waiting, way)
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            ask = in_this_run(lambda group: _ask(group, by_id, slow_backup, rules))
            calls = [pool.submit(ask, group) for group in groups]
            on_wait = _wait_for(calls, slow_backup, on_wait)
            replies = [call.result() for call in calls]

        for group, (reply, error) in zip(groups, replies):
            ids = [p.id for p in group]
            if error:
                problem("failed_call", ids, error)
                continue
            asked = {_plain_id(p.id): p for p in group}
            got = {}
            unknown = []
            for row in _read_rows(reply):
                paragraph = asked.get(_plain_id(row["id"]))
                if paragraph is None:
                    unknown.append(str(row["id"])[:40])
                    continue
                rating = rules.read(paragraph, row)
                if rating:
                    got.setdefault(paragraph.id, []).append(rating)
            if unknown:
                problem("unknown_id", unknown)
            if not got:
                problem("unreadable_reply", ids)
            repeated = [i for i, ratings in got.items() if len(ratings) > 1]
            if repeated:
                problem("repeated", repeated)
            for i, ratings in got.items():
                found[i] += ratings

        waiting = [p for p in paragraphs if not any(r.complete for r in found[p.id])]

    ratings = [_worst(found[p.id]) if found[p.id] else Rating(p.id, p.text) for p in paragraphs]
    if not_checked := [r.id for r in ratings if r.label is None]:
        problem("not_checked", not_checked)
    if incomplete := [r.id for r in ratings if r.label and not r.complete]:
        problem("incomplete", incomplete)
    for p in problems:
        # an id that does not exist was made up by the AI, and can be words of the document
        ids = len(p["ids"]) if p["kind"] == "unknown_id" else ", ".join(p["ids"])
        print(f"  [rating {p['kind']}: {ids} {p['detail'] or ''}]", flush=True)
    result = Result(ratings, problems)
    # "failed" leaves out a paragraph that a model did answer about, but in a way that we cannot use
    return result._replace(limit=bool(ratings) and len(result.failed) == len(ratings) and llm.both_refused())
