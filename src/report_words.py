# report_words.py
# What the report says, once, for the screen and for the PDF.
#
# streamlit_app.py and report_pdf.py only decide how it looks. A sentence written
# in one of them instead of here could be on the screen and not in the PDF.

import re
from typing import NamedTuple

from agreement_splitter import address_lines, is_contact, quiet, without_number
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
LABEL_WORDS = {"concerning": "Concerning", "neutral": "Neutral", "favorable": "Favorable", None: "Not checked"}

CONCERNING_MEANS = ("means the paragraph could cost you money, your home, or a right you would want to keep. "
                    "A common term can still be concerning.")
AGREEMENT_CONCERNING_MEANS = (
    "means the paragraph could cost you money, something you depend on, like your home, job or account, "
    "or a right you would want to keep. A common term can still be concerning.")
MAY_NOT_BE_A_LEASE = "This may not be a lease, so these results may be wrong."

# at the end of the report, and only for agreements that are not leases
NOT_TESTED = ("We have tested ClauseGuard on leases. We have not tested it on this kind of document yet, "
              "so check anything important yourself.")
NOT_AN_AGREEMENT_LINE = "This does not look like an agreement or a contract."
MAY_BE_WRONG = "These results may be wrong."

WORST_FIRST = "Worst first"
READ_FIRST = "Read these first"
ALSO = "Also worth knowing"
ALSO_LINE = "These are concerning too, but less urgent. Their full text is in your agreement."
NOT_CHECKED = "Not checked"
NOT_CHECKED_LINE = "The AI gave no rating for these, so we cannot say anything about them. Read them yourself."
REST = "Everything else we read"
REST_LINE = "Shorter, because we found nothing concerning here."


class Words(NamedTuple):
    """The words that depend on what was read."""
    thing: str
    report_title: str
    map_line: str
    headings: dict
    concerning_means: str
    worst_first: str  # the heading above the concerning ones that are shown in full

    @property
    def source(self):
        return f"From the {self.thing}"


LEASE_WORDS = Words("lease", "Lease report", "One box per paragraph, in lease order", HARM_HEADINGS,
                    CONCERNING_MEANS, WORST_FIRST)
AGREEMENT_WORDS = Words("agreement", "Agreement report", "One box per paragraph, in order",
                        AGREEMENT_HEADINGS, AGREEMENT_CONCERNING_MEANS, READ_FIRST)


class Notice(NamedTuple):
    kind: str  # "error", "warning" or "info"
    head: str  # shown in bold
    body: str


class Report(NamedTuple):
    ratings: list      # every paragraph, in lease order
    headline: str
    counts: list       # [(label, how many)]
    worst_first: list  # [(heading, [ratings])]. not a lease: one group with no heading, in the order to read
    also: list         # concerning too, but not one to read first. never in a lease
    also_line: str
    not_checked: list  # the paragraphs with no label
    rest: list         # neutral and favorable
    rest_line: str
    not_found: list    # topics
    notices: list
    numbers: dict      # {id: what stands in the box}
    titles: dict       # {id: title}
    words: Words
    top_line: str = ""  # shown above everything else, or empty
    read_as: str = ""  # what kind of agreement it was read as. empty for a lease
    end_notes: tuple = ()  # the last lines of the report
    reasons: tuple = ()  # the reasons of the ones to read first, for the list at the top. empty for a lease
    same: dict = {}    # {id: a sentence about where else the same point is}


def _no_numbers(ratings):
    """True when the splitter found no numbering and made "piece 1", "piece 2"."""
    return any(r.id.startswith("piece ") for r in ratings)


def number_of(rating):
    """What stands in the box: the lease's own number, a dash for the opening."""
    return "\u2013" if rating.id == "intro" else rating.id.removeprefix("piece ")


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


def _headline(ratings, concerning, read, also, words):
    total = len(ratings)
    if not read:
        return f"None of the {total} paragraphs could be checked."
    if read < total:
        start = f"We read {read} of {total} paragraphs"
    else:
        start = f"We read all {total} paragraphs" if total > 1 else "We read 1 paragraph"
    if not concerning:
        return f"{start} and found nothing concerning."
    start = f"{start}. {concerning} {'is' if concerning == 1 else 'are'} concerning"
    if words is LEASE_WORDS or not also:
        return f"{start}."
    return f"{start}: {concerning - also} to read first, and {also} also worth knowing."


def _name_of(text):
    """One line that says which part of the agreement this was."""
    lines = [" ".join(line.split()) for line in text.split("\n") if line.strip()]
    return " ".join(lines) if len(lines) <= 2 else f"{lines[0]} ... {lines[-1]}"


def _notices(ratings, not_checked, not_found, left_out, used_backup, checked_anyway, words, numbers, titles,
             own_numbers, failed):
    out = []

    def names(some):
        out = [numbers[r.id] for r in some]
        if words is not LEASE_WORDS:  # a dash says nothing about which one it is
            out = [titles[r.id] if name == "\u2013" else name for r, name in zip(some, out)]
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
    if len(not_checked) == len(ratings):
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
                      f"Concerning {words.concerning_means} AI can miss things or get them wrong. "
                      "This is not legal advice."))
    return out


def build_report(ratings, lease_text, used_backup=False, checked_anyway=False, failed=()):
    """Everything the screen and the PDF show, from the ratings of rate_lease().

    checked_anyway: the text did not look like a lease, and the visitor said it is one.
    failed: ids of the paragraphs for which no model worked.
    """
    # which topics a paragraph gets changes between runs, so the lease's own words
    # must agree before we say that nothing was found.
    not_found = [t for t in topics_not_found(ratings) if not is_mentioned(t, lease_text)]
    if all(r.label is None for r in ratings):
        not_found = []  # nothing was read, so nothing was looked for
    return _report(ratings, LEASE_WORDS, {r.id: number_of(r) for r in ratings}, {r.id: title_of(r) for r in ratings},
                   not _no_numbers(ratings), used_backup, checked_anyway, not_found, failed=failed,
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


def _same_points(picks, numbers, titles):
    """{id: "The same point is also in: 4.1, 9."}. The title says it when the number does not."""
    def name(i, pick):
        return titles[i] if numbers[i] in ("\u2013", numbers[pick.id]) else numbers[i]

    return {p.id: f"The same point is also in: {', '.join(dict.fromkeys(name(i, p) for i in p.same))}."
            for p in picks if p.same}


def build_agreement_report(ratings, pieces, document_type, left_out=(), used_backup=False, checked_anyway=False,
                           failed=(), picks=None):
    """The same for the ratings of rate_agreement(). pieces and left_out are from read_agreement().

    checked_anyway: the text did not look like an agreement, and the visitor ticked the box.
    picks: what to read first, from pick_first(). Without them, by the rule in read_first.py.
    """
    picks = by_rule(ratings) if picks is None else picks
    by_id = {r.id: r for r in ratings}
    first = [by_id[p.id] for p in picks]
    own_numbers = any(p.number for p in pieces)
    numbers = {p.id: (p.number or "\u2013") if own_numbers else str(n) for n, p in enumerate(pieces, start=1)}
    titles = {p.id: _titles(p) for p in pieces}
    return _report(ratings, AGREEMENT_WORDS, numbers, titles, own_numbers, used_backup,
                   checked_anyway, not_found=[], left_out=left_out, failed=failed, first=first,
                   reasons=tuple(" ".join(reason_of(r).split()) for r in first), same=_same_points(picks, numbers, titles),
                   read_as=f"Read as: {document_type.name}, for {document_type.person}.",
                   end_notes=(NOT_TESTED, *([f"{NOT_AN_AGREEMENT_LINE} {MAY_BE_WRONG}"] if checked_anyway else [])))


def _report(ratings, words, numbers, titles, own_numbers, used_backup, checked_anyway, not_found, left_out=(),
            failed=(), first=None, **more):
    """first: the ones to read first, in order. None is a lease, which shows all of them by harm."""
    not_checked = [r for r in ratings if r.label is None]
    concerning = concerning_worst_first(ratings)
    if first is None:
        worst_first = [(heading, group) for harm, heading in words.headings.items()
                       if (group := [r for r in concerning if r.harm == harm])]
        also = []
    else:
        worst_first = [("", first)] if first else []
        also = [r for r in ratings if r.label == "concerning" and r not in first]
    number_line = f" The number is the paragraph in your {words.thing}." if own_numbers else ""
    counts = [(label, sum(r.label == label for r in ratings)) for label in LABEL_WORDS]
    return Report(
        ratings=ratings,
        headline=_headline(ratings, len(concerning), len(ratings) - len(not_checked), len(also), words),
        counts=[(label, n) for label, n in counts if n or label],
        worst_first=worst_first, also=also, also_line=ALSO_LINE + number_line,
        not_checked=not_checked,
        rest=[r for r in ratings if r.label not in (None, "concerning")],
        rest_line=REST_LINE + number_line,
        not_found=not_found,
        notices=_notices(ratings, not_checked, not_found, left_out, used_backup, checked_anyway, words, numbers,
                         titles, own_numbers, failed),
        numbers=numbers, titles=titles, words=words, **more)
