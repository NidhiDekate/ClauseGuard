# report_words.py
# What the report says, once, for the screen and for the PDF.
#
# report_screen.py and report_pdf.py only decide how it looks. A sentence written
# in one of them instead of here could be on the screen and not in the PDF.

import re
from typing import NamedTuple

from agreement_splitter import address_lines, is_contact, quiet, without_number
from document_types import LEASE, TERMS
from lease_topics import TOPICS, is_mentioned
from raters import Rating, concerning_worst_first, topics_not_found
from read_first import by_rule

HARM_HEADINGS = {  # worst first, the order of HARMS in raters.py
    "home": "You could lose your home",
    "open_cost": "You could owe money with no upper limit",
    "right": "You give up a right",
    "landlord_alone": "The landlord decides alone",
    "fixed_cost": "You could owe a set amount",
    None: "Other concerns",  # the AI said concerning, but not why
}
AGREEMENT_HEADINGS = {  # worst first, the order of AGREEMENT_HARMS in raters.py
    "essential": "You could lose something you depend on",
    "open_cost": "You could owe money with no upper limit",
    "right": "You give up a right",
    "they_decide": "The other side decides alone",
    "fixed_cost": "You could owe a set amount",
    None: "Other concerns",
}
# what each paragraph is, in the order of the legend. every paragraph has one level.
# "also" is only for agreements that are not leases. there the concerning ones have two levels, see read_first.py.
LEVEL_WORDS = {"first": "Watch out", "also": "Good to know", "neutral": "Neutral",
               "favorable": "Favorable", "unchecked": "Not checked"}
LEASE_LEVEL_WORDS = {"first": "Concerning", "neutral": "No concern found", "favorable": "In your favor", "unchecked": "Not checked"}

# the box at the start of the report of an agreement
MEANINGS_TITLE = "What the flags mean"
MEANINGS = {"first": "One-sided. It can take something from you or cost you, without fair notice, a limit or a choice.",
            "also": "A normal rule, but it can cost you money, or there is something you must do.",
            "neutral": "Basic information. Nothing to worry about.",
            "favorable": "This one helps you. It gives you a protection or an advantage."}

# the counts below the big number. every harm of both lists is in one of them.
GROUPS = {"lose": ("You could lose", ("home", "essential")),
          "pay": ("You could pay", ("open_cost", "fixed_cost")),
          "give_up": ("You give up", ("right",)),
          "alone": ("They decide alone", ("landlord_alone", "they_decide")),
          "other": ("Other", (None,))}  # the AI said concerning, but not why

CONCERNING_MEANS = ("Concerning means the paragraph could cost you money, your home, or a right you would want to keep. "
                    "A common term can still be concerning.")
AGREEMENT_CONCERNING_MEANS = "Common rules can be one-sided too."
MAY_NOT_BE_A_LEASE = "This may not be a lease, so these results may be wrong."

# the last line of the report. the numbers are from evaluation/reports/expert_check_exam.json,
# which only had terms of service in it.
TESTED_ON_TERMS = (
    "We tested ClauseGuard on 5 online terms of service. It flagged 65 of the 72 paragraphs that legal experts had "
    "marked as possibly unfair, and missed 7. It also flagged 45 of 72 other paragraphs that they had not marked. "
    "Check anything important yourself.")
NOT_FINISHED_TESTING = ("We have not finished testing ClauseGuard on this kind of document, "
                        "so check anything important yourself.")
NOT_AN_AGREEMENT_LINE = "This does not look like an agreement or a contract."
MAY_BE_WRONG = "These results may be wrong."

WORST_FIRST = "Worst first"
# right under it, and under "Watch out"
READ_THE_WORDS = "Read the original words too. An explanation can leave out an exception."
SHOW_THE_WORDS = "Show the original words"  # on the screen
READ_THESE_TOO = "Read these too. Sometimes a serious one ends up here."  # right under "Good to know"
ALSO_LINE = MEANINGS["also"]
NOT_CHECKED = "Not checked"
NOT_CHECKED_LINE = "The AI gave no rating for these, so we cannot say anything about them. Read them yourself."
REST = "Everything else we read"
REST_LINE = "Shorter, because we found nothing concerning here."
LIMIT_REACHED = ("ClauseGuard has reached its limit for today.",
                 "Please try again tomorrow. This says nothing about your document.")
# only with the new explanations, see explanations.py
NO_EXPLANATION = "There is no checked explanation for this paragraph. Read the original words."
NOTHING_FOUND = "Nothing concerning was found. The AI can miss things, so read the important parts yourself."


class Words(NamedTuple):
    """The words that depend on what was read."""
    thing: str
    report_title: str
    headings: dict
    concerning_means: str
    worst_first: str  # the heading above the ones in the big number
    count_line: str   # the words right after the big number
    levels: dict      # {level: its words}
    meanings: dict    # {level: one line}, for the box at the start. empty for a lease

    @property
    def map_title(self):
        return f"The whole {self.thing}, paragraph by paragraph"

    @property
    def source(self):
        return f"From the {self.thing}"


LEASE_WORDS = Words("lease", "Lease report", HARM_HEADINGS,
                    CONCERNING_MEANS, WORST_FIRST, "{paragraphs} to read before signing.", LEASE_LEVEL_WORDS, {})
AGREEMENT_WORDS = Words("agreement", "Agreement report", AGREEMENT_HEADINGS, AGREEMENT_CONCERNING_MEANS, LEVEL_WORDS["first"],
                        "to watch out for, {also} good to know.", LEVEL_WORDS, MEANINGS)


class Notice(NamedTuple):
    kind: str  # "error", "warning" or "info"
    head: str  # shown in bold
    body: str


NOT_SORTED = Notice("warning", "The AI could not sort the flags, so all of them are in Watch out.", "")


def type_is_a_guess(document_type):
    return Notice("warning", "The kind of document is a guess.",
                  f"We could not find out what it is, so we took it for: {document_type.name}. "
                  "If that is wrong, choose the kind of document yourself and check it again.")


class Report(NamedTuple):
    ratings: list      # every paragraph, in lease order
    big: str           # the big number: how many to watch out for, or in a lease how many are concerning. empty
                       # when nothing was checked, because 0 would say that there is nothing to read
    big_line: str      # the words under it
    groups: list       # [(key in GROUPS, its words, how many)]. together they are the big number
    levels: dict       # {id: level}
    counts: list       # [(level, how many)]
    worst_first: list  # [(heading, [ratings])]. not a lease: one group with no heading, the ones to watch out for
    also: list         # concerning too, but only good to know. never in a lease
    also_line: str     # for the PDF
    not_checked: list  # the paragraphs with no label
    rest: list         # neutral and favorable
    rest_line: str
    not_found: list    # topics
    notices: list
    numbers: dict      # {id: what stands in the box}
    titles: dict       # {id: title}
    words: Words
    own_numbers: bool  # False when the document has none, and the numbers are ours
    kind: str = ""     # what it was read as
    person: str = ""   # and for whom
    top_line: str = ""  # shown above everything else, or empty
    read_as: str = ""  # what kind of agreement it was read as. empty for a lease
    end_notes: tuple = ()  # the last lines of the report

    @property
    def headline(self):
        return f"{self.big} {self.big_line}".strip()

    @property
    def first(self):
        """The paragraphs in the big number, in the order to read them."""
        return [r for _, group in self.worst_first for r in group]

    def place(self, rating):
        """Where it is, for a sentence. The title says it when there is no number."""
        number = self.numbers[rating.id]
        return self.titles[rating.id] if number in ("Intro", "\u2013") else f"paragraph {number}"

    def not_explained(self, rating, where):
        """What a list says when there is no checked explanation: the title and the harm, and where to read
        it, like " on page 3". None when there is an explanation."""
        if rating.reason != NO_EXPLANATION:
            return None
        harm = self.words.headings[rating.harm]
        return " ".join(f"{self.titles[rating.id]}: {harm[:1].lower()}{harm[1:]}. There is no checked explanation. "
                        f"Read the original words{where}.".split())


def _no_numbers(ratings):
    """True when the splitter found no numbering and made "piece 1", "piece 2"."""
    return any(r.id.startswith("piece ") for r in ratings)


def number_of(rating):
    """What stands in the box: the lease's own number."""
    return "Intro" if rating.id == "intro" else rating.id.removeprefix("piece ")


def title_of(rating):
    """The paragraph's own title. Without one, its first words."""
    if rating.id == "intro":
        return "Opening of the lease"
    # 5. or XIV. or (B) or 1.7.D, also twice, as in "C. C. If it appears"
    body = re.sub(r"^(?:\d+(?:\.(?:\d+|[A-Z]))+[.):]?\s+|\(?(?:\d+|[IVXLC]+|[A-Z])[.):]\s*)+", "",
                  rating.text.strip())
    capitals = re.match(r"([A-Z][A-Z0-9 ,;/&'\u2019()\-]{3,70})(?:[:.]|\s*\n|(?=[A-Z][a-z])|$)", body)
    if capitals:
        title = capitals[1].strip()
        rest = set(re.findall(r"\b[A-Z]{2,}\b", body[capitals.end():]))
        # a word the text also writes in capitals is a name, like BHA
        words = [w if w.strip("(),;") in rest else w.lower() for w in title.split()]
        return " ".join(words)[:1].upper() + " ".join(words)[1:]
    words = body.split()
    if not words:
        return f"Paragraph {number_of(rating)}"
    # "Definition of Smoking. The term means" has a title too, in small letters
    end = next((n for n, w in enumerate(words[:8], start=1) if w[-1] in ".:;"), None)
    short = " ".join(words[:end or 7])
    if end or len(words) <= 7:
        short = short.rstrip(".:;")
    else:
        short = short.rstrip(".,:;") + "..."
    # one "word" can be a whole line of underscores
    short = short if len(short) <= 80 else short[:77] + "..."
    return short[:1].upper() + short[1:]


def reason_of(rating):
    return rating.reason or "The AI gave no reason. Read this paragraph yourself."


def _big_number(count, also, read, total, words):
    """(the big number, the words under it)"""
    if not read:
        return "", (f"None of the {total} paragraphs could be checked." if total > 1 else
                    "The only paragraph could not be checked.")
    if read < total:
        checked = f"{read} of {total} {'was' if read == 1 else 'were'} checked."
    else:
        checked = f"All {total} were checked." if total > 1 else "It has only 1 paragraph, and that was checked."
    line = f"{words.count_line.format(paragraphs='paragraph' if count == 1 else 'paragraphs', also=also)} {checked}"
    return str(count), line if count or also else f"{line} {NOTHING_FOUND}"


def _name_of(text):
    """One line that says which part of the agreement this was."""
    lines = [" ".join(line.split()) for line in text.split("\n") if line.strip()]
    return " ".join(lines) if len(lines) <= 2 else f"{lines[0]} ... {lines[-1]}"


def _notices(ratings, not_checked, not_found, left_out, used_backup, checked_anyway, words, numbers, titles,
             own_numbers, failed, limit):
    out = []

    def names(some):
        out = [numbers[r.id] for r in some]
        if words is not LEASE_WORDS:  # a dash says nothing about which one it is
            out = [titles[r.id] if name in ("Intro", "\u2013") else name for r, name in zip(some, out)]
        return ", ".join(dict.fromkeys(out))

    if used_backup:
        out.append(Notice("warning", "One of the AI models was not available, so a backup model did its work.",
                          "Results may differ from a normal run."))
    # a paragraph that was not checked could be the one that shows it is a lease.
    # with checked_anyway, the line at the top already says this
    if (words is LEASE_WORDS and not checked_anyway and not not_checked
            and len(topics_not_found(ratings)) == len(TOPICS)):
        out.append(Notice("warning", "This document may not be a lease.",
                          "We did not find any of the usual lease topics."))
    if limit and len(not_checked) == len(ratings):
        out.append(Notice("error", *LIMIT_REACHED))
    elif len(not_checked) == len(ratings):
        why = "None of the AI models worked." if len(failed) == len(ratings) else "The AI models gave no usable answer."
        out.append(Notice("error", "Nothing was checked.", f"{why} That says nothing about your {words.thing}."))
    else:
        if some := [r for r in not_checked if r.id in failed]:
            out.append(Notice("warning", "Not checked, because none of the AI models worked.",
                              f"Read these yourself: {names(some)}."))
        if some := [r for r in not_checked if r.id not in failed]:
            out.append(Notice("warning", "Not checked.", f"Read these yourself: {names(some)}."))
    if not own_numbers:
        out.append(Notice("info", "About the numbers.", f"We could not find paragraph numbers in this {words.thing}, "
                                                        "so we numbered its parts ourselves."))
    if left_out:
        out.append(Notice("info", "Not rated, because there is nothing in them to rate:",
                          "; ".join(_name_of(text) for _, text in left_out) + "."))
    if not_found:
        it, them = ("It", "it") if len(not_found) == 1 else ("They", "them")
        body = f"{'; '.join(not_found)}. {it} may still be in your lease, so check for {them} yourself."
        if not_checked:
            body += " Some paragraphs were not checked, and they could be about this."
        out.append(Notice("info", "We did not find anything about:", body))
    out.append(Notice("info", "How to read this.",
                      f"{words.concerning_means} AI can miss things or get them wrong. "
                      "This is not legal advice."))
    return out


def build_report(ratings, lease_text, used_backup=False, checked_anyway=False, failed=(), limit=False):
    """Everything the screen and the PDF show, from the ratings of rate_lease().

    checked_anyway: the text did not look like a lease, and the visitor said it is one.
    failed: ids of the paragraphs for which no model worked.
    limit: True when that is because the money or the limit for today is used up.
    """
    # which topics a paragraph gets changes between runs, so the lease's own words
    # must agree before we say that nothing was found.
    not_found = [t for t in topics_not_found(ratings) if not is_mentioned(t, lease_text)]
    if all(r.label is None for r in ratings):
        not_found = []  # nothing was read, so nothing was looked for
    return _report(ratings, LEASE_WORDS, {r.id: number_of(r) for r in ratings}, {r.id: title_of(r) for r in ratings},
                   not _no_numbers(ratings), used_backup, checked_anyway, not_found, failed=failed, limit=limit,
                   kind=LEASE.name, person=LEASE.person, end_notes=(NOT_FINISHED_TESTING,),
                   top_line=MAY_NOT_BE_A_LEASE if checked_anyway else "")


def _first_words(text):
    """title_of() for an agreement: "U.S." does not end it, and a phone number, an email,
    an address or a link is not one."""
    lines = without_number(text).split("\n")
    skip = address_lines(lines)
    lines = [line for i, line in enumerate(lines) if i not in skip]
    while any(line.strip() for line in lines):
        title = title_of(Rating("", quiet("\n".join(lines)))).replace("\u2024", ".")
        if not is_contact(title):
            return title
        lines = lines[1:]
    return "Contact details"


def _titles(piece):
    """The heading of its section, and its own first words when the heading is not in it."""
    words = _first_words(piece.text)
    if not piece.heading:
        return words
    return piece.heading if piece.heading in piece.text else f"{piece.heading}: {words}"


def build_agreement_report(ratings, pieces, document_type, left_out=(), used_backup=False, checked_anyway=False,
                           failed=(), limit=False, watch_out=None):
    """The same for the ratings of rate_agreement(). pieces and left_out are from read_agreement().

    checked_anyway: the text did not look like an agreement, and the visitor ticked the box.
    watch_out: the ids from sort_flags(), in order. Without them, all the concerning ones.
    """
    by_id = {r.id: r for r in ratings}
    first = [by_id[i] for i in (by_rule(ratings) if watch_out is None else watch_out)]
    own_numbers = any(p.number for p in pieces)
    numbers = {p.id: (p.number or ("Intro" if n == 1 else "\u2013")) if own_numbers else str(n)
               for n, p in enumerate(pieces, start=1)}
    titles = {p.id: _titles(p) for p in pieces}
    return _report(ratings, AGREEMENT_WORDS, numbers, titles, own_numbers, used_backup,
                   checked_anyway, not_found=[], left_out=left_out, failed=failed, limit=limit, first=first,
                   kind=document_type.name, person=document_type.person,
                   read_as=f"Read as: {document_type.name}, for {document_type.person}.",
                   end_notes=(*([f"{NOT_AN_AGREEMENT_LINE} {MAY_BE_WRONG}"] if checked_anyway else []),
                              TESTED_ON_TERMS if document_type is TERMS else NOT_FINISHED_TESTING))


def _report(ratings, words, numbers, titles, own_numbers, used_backup, checked_anyway, not_found, left_out=(),
            failed=(), limit=False, first=None, **more):
    """first: the ones to watch out for, in order. None is a lease, which shows all of them by harm."""
    not_checked = [r for r in ratings if r.label is None]
    concerning = concerning_worst_first(ratings)
    if first is None:
        worst_first = [(heading, group) for harm, heading in words.headings.items()
                       if (group := [r for r in concerning if r.harm == harm])]
        also = []
    else:
        worst_first = [("", first)] if first else []
        also = [r for r in ratings if r.label == "concerning" and r not in first]
    waits = {r.id for r in also}
    levels = {r.id: "unchecked" if r.label is None else "also" if r.id in waits else
              "first" if r.label == "concerning" else r.label for r in ratings}
    in_big = [r for _, group in worst_first for r in group]
    big, big_line = _big_number(len(in_big), len(also), len(ratings) - len(not_checked), len(ratings), words)
    groups = [(key, name, sum(r.harm in harms for r in in_big)) for key, (name, harms) in GROUPS.items()]
    counts = [(level, list(levels.values()).count(level)) for level in words.levels]
    number_line = f" The number is the paragraph in your {words.thing}." if own_numbers else ""
    return Report(
        ratings=ratings, big=big, big_line=big_line, levels=levels,
        groups=[g for g in groups if g[2] or g[0] != "other"] if in_big else [],
        counts=[(level, n) for level, n in counts if n or level != "unchecked"],
        worst_first=worst_first, also=also,
        also_line=f"{READ_THESE_TOO}\n{ALSO_LINE}" + (f"{number_line} Read the original words there." if own_numbers else
                               f" Read the original words in your {words.thing}."),
        not_checked=not_checked,
        rest=[r for r in ratings if r.label not in (None, "concerning")],
        rest_line=REST_LINE + number_line,
        not_found=not_found,
        notices=_notices(ratings, not_checked, not_found, left_out, used_backup, checked_anyway, words, numbers,
                         titles, own_numbers, failed, limit),
        numbers=numbers, titles=titles, words=words, own_numbers=own_numbers, **more)
