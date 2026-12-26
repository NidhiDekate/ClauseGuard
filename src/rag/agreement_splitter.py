# agreement_splitter.py
# Splits an agreement that is not a lease into pieces. Leases have their own
# splitter, splitter.py, which this file does not change.
#
# Agreements come in more shapes than leases: numbers (1, 1.1, (a)), letters (A, B),
# headings with no numbers, bullets, or no structure at all. What always holds:
#   - every character is in exactly one piece, or in the short list of what was left
#     out: a table of contents, and a title with nothing under it. nothing here
#     rewrites text, it only decides where pieces start and end.
#   - two sections never share a piece. a heading stays with the text under it.
#   - a list with bullets or (i) (ii) stays with the line above it, if it fits.
#   - every piece knows the heading of its section.
#   - points (a) to (i) of one agreement keep its name, whatever is between them.
#   - a file can hold more than one agreement, each numbered from 1. the numbers of one
#     agreement count on across its headings, so after 12.6 comes 13.

import re
from collections import Counter
from typing import NamedTuple

from splitter import _MENTION, _letter_value, _main_sequence, _roman_value

# a piece longer than GOOD_CHARS is cut at its empty lines. one that is still longer
# than MOST_CHARS is cut inside, between bullets or sentences.
GOOD_CHARS = 700
MOST_CHARS = 1_200
FEW_CHARS = 80  # too little to be a piece of its own when it can stay with the rest


class Piece(NamedTuple):
    id: str              # "piece 1", for the AI and for our own lists
    text: str
    number: str = ""     # the agreement's own number, like 4.1 or 4.1(a), if it has one
    heading: str = ""    # the heading of the section it is in, if there is one
    parent: str | None = None  # id of the piece with the sentence that leads into this one


class Split(NamedTuple):
    pieces: list    # every Piece to rate, in order
    left_out: list  # [(how many pieces come before it, text)], with nothing in it to rate


# ---------- the lines ----------

_BEFORE = r"^[^\S\n]*(?:#{1,6}[^\S\n]+)?(?:\*\*|__)?"
_NAME = r"(?:(?i:section|article|clause)[^\S\n]+)?"
_AFTER = r"(?:\*\*|__)?(?=\s|$)"
_NOT_AN_AMOUNT = r"(?!\s+(?i:USD|dollars?\b|percent\b|%|[ap]\.?m\b))"
_NUMBERING = {kind: re.compile(_BEFORE + pattern) for kind, pattern in {
    "dotted": rf"{_NAME}(\d{{1,3}}(?:\.\d{{1,3}})+)[.):]?{_AFTER}{_NOT_AN_AMOUNT}",
    "number": rf"{_NAME}(\d{{1,3}})(?:(?:[.):]|[^\S\n]+[-\u2013\u2014]){_AFTER}|[.)](?=[A-Z]))",
    "roman": rf"{_NAME}([IVXLC]+)(?:[.):]|[^\S\n]+[-\u2013\u2014]){_AFTER}",
    "capital": rf"\(?([A-Z])[.)]{_AFTER}",
    "small": rf"\(?([a-z])[.)]{_AFTER}",
    "bracket": rf"\((\d{{1,2}})\){_AFTER}",
}.items()}
# "4 Payment" and "Section 4". only believed when the line looks like a title
_BARE_NUMBER = re.compile(_BEFORE + _NAME + r"(\d{1,3})(?=[^\S\n]+[A-Z]|[^\S\n]*$)")
_VALUE = {"number": int, "bracket": int, "roman": _roman_value, "capital": _letter_value,
          "small": lambda letter: ord(letter) - ord("a") + 1}
_BULLET = re.compile(r"^\s*(?:[-*\u2022\u00b7\u25cf\u25cb\u25aa\u2013\u2014]\s|\((?:[ivx]+)\)\s|o\s)")

_TITLE_CHARS, _TITLE_WORDS = 100, 12
_NOT_IN_A_TITLE = re.compile(r"_{3}|\.{3}|\b(?:19|20)\d\d\b")
_STREET = (r"(?i:street|st|avenue|ave|road|rd|way|lane|ln|drive|dr|boulevard|blvd|court|ct|place|pl|square|sq|parkway|pkwy"
           r"|highway|hwy|loop|terrace|circle)")
# a place where a letter can go
_POSTAL = "|".join((
    r"\b(?:\d{1,6}[A-Za-z]?|(?i:one|two|three|four|five|six|seven|eight|nine|ten))\s+(?:[A-Z][\w.'-]*\s+){1,4}"
    + _STREET + r"\b(?=\.?\s*(?:$|[,;\d]))",                                # 1 Example Loop
    r"\b(?i:p\.?\s?o\.?\s+box|suite)\s+#?\d",
    r"\b[A-Z]{2},?\s+\d{5}(?:-\d{4})?\b|\b[A-Z]{1,2}\d[A-Z\d]?\s+\d[A-Z]{2}\b",  # CA 95014, SW1A 1AA
))
# a line that only an address has: "Attn: Copyright Agent", "MS: 1IPL"
_ADDRESS_ONLY = (r"^\W*(?:(?i:attn|c/o|mail\s?stop)\b|(?:MS\b|M/S\b):?\s*[\w-]*\d"
                 r"|(?i:attention:?\s+(?:[\w&]+\s+){0,3}(?:agent|department|dept|team|office|officer|counsel|manager)\s*$))")
_CONTACT = re.compile("|".join((
    r"@|(?i:https?:|www\.)",
    r"(?<![\w.])[\w-]{2,}(?:\.[\w-]{2,})*\.[A-Za-z]{2,}(?!\w)",             # zipp.com, also with /legal after it
    r"(?<![\w.,$])\+?(?:[().\s-]*\d){7,}(?![\w,])",                        # 7 digits or more: a phone number
    r"\b8\d\d-[A-Z\d-]{6,}",                                               # 1-800-MY-PHONE
    _POSTAL, _ADDRESS_ONLY)))
# "Contact Us" right above an address is a title, "Copyright Agent" is who it goes to
_ABOUT_AN_ADDRESS = re.compile(r"(?i:\b(?:contact|address|notices?|reach|write|mail|questions?|where|how)\b)")

# "U.S." and "Pte. Ltd." have a full stop, but the title or the sentence goes on
_COMPANY = r"(?i:pte|ltd|inc|corp|co|pty|sdn|bhd)\."
_SHORT_FORM = re.compile(rf"\b(?:(?:[A-Z]\.){{2,}}|{_COMPANY}|(?i:e\.g|i\.e)\.)")
_SENTENCE_STARTS = {"you", "we", "i", "it", "if", "this", "these", "they", "there"}


class _Line:
    def __init__(self, start, text):
        self.start, self.text = start, text
        self.blank = not text.strip()
        self.bullet = bool(_BULLET.match(text))
        self.marks = {}       # {kind: (value, the number as written)}
        self.rest = text      # the text after the number
        self.heading = ""     # the title, when the line is a heading with no number
        self.inside = False   # that heading is between two points of one agreement
        self.contents = False  # it is in a table of contents
        self.address = False   # it is a line of an address


def quiet(text):
    """The same text and length, without the full stops that end nothing."""
    return _SHORT_FORM.sub(lambda m: m[0].replace(".", "\u2024"), text)


def is_contact(text):
    """True when there is a phone number, an email, an address or a web link in it."""
    return bool(_CONTACT.search(text))


def address_lines(texts):
    """The positions of the lines that are part of an address: the ones with a street, a box
    or a postal code, and the short lines around them, like the name and "Copyright Agent"."""
    def short(text):
        said = quiet(text.strip())
        return bool(said) and len(said) <= 60 and len(said.split()) <= 8 and not re.search(r"[.;:!?]$", said)

    found, first = set(), 0
    while first < len(texts):
        last = first
        while last < len(texts) and short(texts[last]):
            last += 1
        postal = [i for i in range(first, last) if re.search(_POSTAL, texts[i])]
        if postal:  # what comes below the last one can be the next title
            start = first + (postal[0] > first and bool(_ABOUT_AN_ADDRESS.search(texts[first])))
            found.update(range(start, postal[-1] + 1))
        first = last + 1
    return found | {i for i, text in enumerate(texts) if re.search(_ADDRESS_ONLY, text)}


def _plain(text):
    return text.strip().strip("#*_").strip(" \t:").strip("#*_").strip()


def _title(text, after):
    """"strong" for a title in capitals or Like This, "weak" for a short line like
    "How we use your data", or None. after is the line right below it, if any."""
    plain, end = _plain(text), text.strip().strip("*_").strip()
    words = plain.split()
    if (not plain or len(plain) > _TITLE_CHARS or len(words) > _TITLE_WORDS or quiet(end).endswith((".", ",", ";"))
            or not (plain[0].isupper() or plain[0].isdigit()) or _NOT_IN_A_TITLE.search(plain)
            or is_contact(plain) or re.search(rf"\b{_COMPANY}$", end)):
        return None
    after = after.strip()
    goes_on = after[:1].islower() and (len(plain) >= 30 or not all(w[0].isupper() for w in words))
    if goes_on or (plain.isupper() and after.isupper() and len(after.split()) > 2):
        return None  # a sentence that goes on
    if text.strip().startswith(("#", "**", "__")) or plain.isupper():
        return "strong"
    long_words = [w for w in words if len(w) > 3 and w[0].isalpha()] or words
    if all(w[0].isupper() for w in long_words):
        return "strong"
    return "weak" if len(plain) <= 60 and not re.search(r"[.!?]\s", quiet(plain)) else None


def _title_of_a_number(text, after):
    """The same, for the text after a number. "You must not:" is not a title there,
    it leads into (a) and (b)."""
    kind = _title(text, after)
    if kind and text.rstrip().rstrip("*_").endswith(":"):
        if kind == "weak" or _plain(text).split()[0].lower() in _SENTENCE_STARTS:
            return None
    return kind


def _title_with_a_stop(text, weak=False):
    """The title in "4. Hosting on Zipp.", without the full stop. "" when it is a sentence.
    weak: also for "Ending and other steps", which can be a sentence as well."""
    said = text.strip().rstrip("*_").rstrip()
    title = said[:-1]
    if not said.endswith(".") or title.endswith(".") or re.search(r"[.!?;]\s", quiet(title)):
        return ""
    kind = _title(title, "")
    return _plain(title) if kind == "strong" or (weak and kind) else ""


def _text_of(lines, i, end):
    """The text of line i, or nothing when a list or another section starts there."""
    return lines[i].text if i < end and not lines[i].marks and not lines[i].bullet else ""


def _read_lines(text):
    lines = [_Line(m.start(), m.group().rstrip("\n")) for m in re.finditer(r"[^\n]*\n|[^\n]+$", text)]

    def right_after(i):
        return _text_of(lines, i + 1, len(lines))

    for i in address_lines([line.text for line in lines]):
        lines[i].address = True
    for i, line in enumerate(lines):
        for kind, pattern in _NUMBERING.items():
            if m := pattern.match(line.text):
                name, line.rest = m.group(1), line.text[m.end():]
                if kind == "dotted":
                    value = tuple(int(part) for part in name.split("."))
                    if len(value) == 2 and value[1] == 0:  # 4.0 is just 4
                        kind, value, name = "number", value[0], str(value[0])
                else:
                    value = _VALUE[kind](name)
                line.marks[kind] = (value, name)
    bare = {i: m for i, line in enumerate(lines) if not line.marks and not line.address
            and (m := _BARE_NUMBER.match(line.text))}
    values = {int(m.group(1)) for m in bare.values()}
    for i, line in enumerate(lines):  # after the rest, because it looks at the next line
        if m := bare.get(i):
            rest = line.text[m.end():]
            # "25 North Wall Quay, Dublin 1" is a house, when no other number near it is written like this
            if "," in rest and re.search(r"\d", rest) and not {int(m.group(1)) - 1, int(m.group(1)) + 1} & values:
                line.address = True
                continue
            if _title(rest, right_after(i)) or not rest.strip():
                line.marks["number"], line.rest = (int(m.group(1)), m.group(1)), rest

    _find_headings(lines, right_after)
    for before, line in zip(lines, lines[1:]):
        if not line.marks or before.blank or before.heading:
            continue
        # "see section" or "a fee of", and the number is on the next line
        said = before.text.rstrip()
        goes_on = (line.rest.lstrip()[:1].islower() and len(said) > 40
                   and not re.search(r"(?:[.;:,!?)]|\band|\bor)$", said))
        if (_MENTION.search(said) and not _title(before.rest, "")) or goes_on:
            line.marks, line.rest = {}, line.text
    _find_contents(lines)
    _find_points(lines)
    return lines


def _find_headings(lines, right_after):
    """Mark the lines that are a heading with no number."""
    filled = [i for i, line in enumerate(lines) if not line.blank]
    run = []  # headings with nothing between them
    for i, below in zip(filled, filled[1:] + [None]):
        line, above = lines[i], lines[i - 1] if i else None
        # with nothing under it, it is not the heading of anything
        kind = _title(line.text, right_after(i)) if below and not (line.marks or line.bullet or line.address) else None
        if kind and line.text.rstrip().rstrip("*_").endswith(":"):  # "You must not:" leads into a list
            if lines[below].bullet or lines[below].marks or len(line.text.split()) > 6 or (above and not above.blank):
                kind = None
        if kind and above and not above.blank and not above.heading:
            said = above.text.rstrip()
            # "...by the law of the U.S." and REFUNDS on the next line
            capitals = said.endswith(".") and line.text.isupper() and not said.isupper()
            ended = quiet(said).endswith((".", ";", "!", "?")) or above.bullet or capitals
            if kind == "weak" or not ended:
                kind = None
        if kind:
            line.heading = _plain(line.text)
            run.append(line)
            continue
        # a title and a subtitle, or a chapter and its first section. more than that is
        # a list, and only the last line can be the heading of the text under it
        if len(run) > 2:
            for item in run[:-1]:
                item.heading = ""
        run = []


_CONTENTS_NAMES = {"contents", "table of contents", "index"}


def _find_contents(lines):
    """Mark the lines of a table of contents: titles with no text between them, that
    all come again later, in the same order, as the titles of the sections. A list of
    rules or of data must never be taken for one, because it would not be rated."""
    _mark_contents(lines)
    _mark_contents(lines, many=True)


def _mark_contents(lines, many=False):
    """many: also in a file with more than one agreement, where a title comes again in each
    of them. Then the next time counts and not the last. And "8. Reviews." is a title too."""
    filled = [line for line in lines if not line.blank and not line.contents]
    names = [_plain(_BULLET.sub("", line.text) if line.bullet else line.rest) for line in filled]
    if many:
        names = [line.marks and _title_with_a_stop(line.rest, weak=True) or name for line, name in zip(filled, names)]
    times = Counter(name.casefold() for name in names)

    def title(line, name):
        if times[name.casefold()] == 1:  # then a number at the end can be the page, and not a part of the title
            name = re.sub(r"[\s.\u2026]*\d*$", "", name)
        leads_in = line.text.rstrip().rstrip("*_").endswith(":")
        return name.casefold() if _title(name, "") and not leads_in else ""

    titles = [title(line, name) for line, name in zip(filled, names)]
    places = {}  # where each title is the title of a section
    for n, (t, line) in enumerate(zip(titles, filled)):
        # with many, the line above can be the last title of a list, and then this one is not a heading
        if t and (line.marks or line.heading or many) and not line.bullet:
            places.setdefault(t, []).append(n)

    def comes_later(n):
        return n < len(titles) and places.get(titles[n], [-1])[-1] > n

    def other_words(n):
        """One title may be written in another way in the section itself. "3. No pets." may not."""
        return titles[n] and not (many and filled[n].text.rstrip().endswith(".") and _IS_A_RULE.search(names[n]))

    def is_named(name):
        return name in _CONTENTS_NAMES or (many and name.startswith("table of contents") and len(name) <= _TITLE_CHARS
                                             and not name.endswith((".", ",", ";", ":")))

    def is_a_list(some):
        """"HOST TERMS, 4. Hosting, 4.1 Hosts" is the start of a real section, also when all of it
        comes again in the next agreement. So two of the numbers must be next to each other, like
        4 and 5, or 4.1 and 4.2. With many it takes three, like 4, 5, 6."""
        for kind in _NUMBERING:
            values = [line.marks[kind][0] for line in some if kind in line.marks]
            values = [v if isinstance(v, tuple) else (v,) for v in values]
            follows = [a[:-1] == b[:-1] and b[-1] == a[-1] + 1 for a, b in zip(values, values[1:])]
            if (any(a and b for a, b in zip(follows, follows[1:])) if many else any(follows)):
                return True
        return not many and sum(not line.marks for line in some) >= 3

    n = 0
    while n < len(filled):
        named = is_named(names[n].casefold())
        first = end = n + named
        seen = set()
        while end < len(filled) and titles[end] not in seen:
            if not comes_later(end) and not (other_words(end) and seen and comes_later(end + 1)
                                             and titles[end + 1] not in seen):
                break
            seen.add(titles[end])
            end += 1
        found = []
        for t in titles[first:end]:
            later = [place for place in places.get(t, []) if place >= end]
            if later:
                found.append(next((place for place in later if place > max(found, default=0)), later[-1]) if many else later[-1])
        # in a section there is text, maybe below another title. in a list that comes twice there is none
        with_text = sum(any(not t for t in titles[a + 1:b]) for a, b in zip(found, [*found[1:], None]))
        if (len(found) >= (2 if named else 3) and found == sorted(found) and with_text * 2 >= len(found)
                and ((named and not many) or is_a_list(filled[first:end]))):
            for line in lines[lines.index(filled[n]):lines.index(filled[end - 1]) + 1]:
                line.contents, line.marks, line.rest, line.heading = True, {}, line.text, ""
        n = max(end, n + 1)


# a heading that is the name of an agreement, not of a part of one
_AGREEMENT = re.compile(r"\b(?:agreement|licen[sc]e|eula|terms|conditions|contract|policy|addendum)\b", re.IGNORECASE)


def _find_points(lines):
    """Mark the headings between (a) and (i) of one agreement. They do not start a new
    section, or (d) would no longer be a point of the agreement that (c) is in."""
    named = False      # the last title is the name of an agreement
    after, between = 0, []  # the letter that comes next, and the headings since the last one
    for line in lines:
        letter = line.marks.get("small", (0,))[0]
        title = line.heading or (_plain(line.rest) if line.marks and not letter and _title_of_a_number(line.rest, "") else "")
        if letter and letter == after:
            for heading in between:
                heading.inside = True
            after, between = after + 1, []
        elif letter == 1:
            after, between = 2 if named else 0, []
        elif title:
            named = bool(_AGREEMENT.search(title))
            if named or not line.heading:
                after = 0
            between.append(line)


# ---------- the sections ----------

class _Section(NamedTuple):
    line: int            # where it starts
    number: str
    heading: str
    parent: int | None   # position in the list of sections


class _Cut(NamedTuple):
    line: int
    kind: str
    value: object
    name: str


def _steps_up(cuts, last):
    """The dotted numbers that count on from last: 4.1, 4.2, 4.2.1, 4.3."""
    kept = []
    for i, cut in enumerate(cuts):
        key = cut.value
        if key <= last or (kept and key[:1] < last[:1]):
            continue
        if last:
            same = next((n for n, (a, b) in enumerate(zip(last, key)) if a != b), min(len(last), len(key)))
            steps = [key[same] - (last[same] if same < len(last) else 0), *key[same + 1:]]
            if max(steps) > 3 or (steps[0] > 1 and any(last < later.value < key for later in cuts[i + 1:])):
                continue
        kept.append(cut)
        last = key
    return kept


def _without_lists(cuts, lines):
    """The numbers without the lists in small letters: "1. do this; 2. do that;" under a
    section like "4. Your Duties". A list can count further than the sections did."""
    kept = []
    for cut in cuts:
        small = lines[cut.line].rest.lstrip()[:1].islower()
        in_list = small and kept and (cut.value == 1 or (dropped and cut.value == dropped + 1))
        dropped = cut.value if in_list else 0
        if not in_list:
            kept.append(cut)
    return kept


class _Splitter:
    def __init__(self, lines):
        self.lines, self.sections = lines, []
        self.last_number = 0

    def _counted(self, kind, first, end, key, go_on):
        """The lines in this range that are numbered in this way, without the ones
        that only happen to start with a number."""
        cuts = [_Cut(i, kind, *self.lines[i].marks[kind]) for i in range(first, end) if kind in self.lines[i].marks]
        if kind == "dotted":
            cuts = _steps_up([c for c in cuts if c.value[:len(key)] == key], key)
            shortest = min((len(c.value) for c in cuts), default=0)
            return [c for c in cuts if len(c.value) == shortest], cuts
        if kind == "number":
            cuts = _without_lists(cuts, self.lines)
        values = [c.value for c in cuts]
        kept = [cuts[i] for i in _main_sequence(values)]
        if go_on and kind == "number" and self.last_number:
            before = self.last_number
            longer = [cuts[i - before] for i in _main_sequence([*range(1, before + 1), *values]) if i >= before]
            kept = max(kept, longer, key=len)
        return kept, cuts

    def _agreements(self, kind, first, end, headings):
        """Where the agreements in this range start, when the numbers begin again from 1 in the
        next one. A heading between two numbers of one agreement is a part of it, and starts
        nothing. [] when there is only one, or when no heading is between its numbers."""
        cuts = [_Cut(i, kind, *self.lines[i].marks[kind]) for i in range(first, end) if kind in self.lines[i].marks]
        if kind == "dotted":  # only 1 of 1.1, 1.2 and 1.3
            cuts = [c._replace(value=c.value[0]) for c in cuts]
            cuts = [c for before, c in zip([None, *cuts], cuts) if not before or before.value != c.value]
        elif kind == "number":
            cuts = _without_lists(cuts, self.lines)
        values = [c.value for c in cuts]
        titles = [h.line for h in headings]

        def titled(a, b):
            return any(a < line < b for line in titles)

        def with_dot(value, lines):
            """The first of these lines that has a number like 5.1, when the value is 5."""
            return next((i for i in lines if self.lines[i].marks.get("dotted", ((0,),))[0][0] == value), None)

        def another(start, new):
            """True when the 1 at this place is not a list inside the agreement that starts at start."""
            old = [start + i for i in _main_sequence(values[start:])]
            before, later = [i for i in old if i < new], [i for i in old if i > new]
            count = [new + i for i in _main_sequence(values[new:])]
            if len(before) < 2:
                return False
            above, line = cuts[new - 1].line, cuts[new].line
            has_title = titled(above, line)
            next_line = cuts[count[1]].line if len(count) > 1 else end
            has_dotted = kind == "number" and with_dot(1, range(line + 1, next_line)) is not None
            # 5.3, a list, 5.4: the section goes on after it, so it is a list
            now = values[before[-1]]
            again, so_far = with_dot(now, range(line + 1, end)), with_dot(now, range(line - 1, first - 1, -1))
            if again and (not any(cuts[i].line < again for i in count if values[i] == now) or (
                    so_far and self.lines[again].marks["dotted"][0] > self.lines[so_far].marks["dotted"][0])):
                return False
            if not has_title and any({"roman", "capital"} & set(self.lines[i].marks) for i in range(above + 1, line)):
                return False  # the next one of A, B, C
            if not later:
                return has_title or has_dotted
            # "2. [1. 2.] 3." or a new agreement that is longer than the one before it
            goes_past = now in [values[i] for i in count] and set(later) <= set(count)
            return goes_past and (has_dotted or (has_title and titled(line, cuts[count[-1]].line)))

        starts = [i for i, value in enumerate(values) if value == 1][:1]
        for i in range(starts[0] + 1 if starts else 0, len(values)):
            if values[i] == 1 and another(starts[-1], i):
                starts.append(i)
        if len(starts) < 2:
            return []

        counts, untitled = [], []  # the first and the last line of each count
        for start, stop in zip(starts, [*starts[1:], len(cuts)]):
            last = cuts[start + _main_sequence(values[start:stop])[-1]]
            below = range(last.line, cuts[stop].line if stop < len(cuts) else end)
            if counts and not titled(counts[-1][1], cuts[start].line):
                untitled.append(_Cut(cuts[start].line, "agreement", None, ""))
            counts.append((cuts[start].line, with_dot(last.value, reversed(below)) or last.line))
        outside = [h for h in headings if not any(a < h.line < b for a, b in counts)]
        if len(outside) == len(headings) and not untitled:
            return []
        return sorted([h._replace(kind="agreement") for h in outside] + untitled)

    def _is_around(self, outer, inner, all_inner):
        """True when these numbers or headings are the sections, and the inner
        numbers are inside them."""
        first, last = inner[0].line, inner[-1].line
        lines = [c.line for c in outer]
        starts_first = lines[0] < first
        if (outer[0].kind == "heading" or starts_first) and inner[0].kind != "dotted":
            # the inner ones count from 1 in one outer section, and from 1 again in the next
            edges = [-1, *lines, len(self.lines)]
            counts = [[c.value for c in all_inner if a < c.line < b] for a, b in zip(edges, edges[1:])]
            counts = [values for values in counts if values]
            if len(counts) > 1 and all(v[0] == 1 and len(_main_sequence(v)) == len(v) for v in counts):
                return True
            # or they do so after the last of the ones that count through
            for previous, cut in zip(all_inner, all_inner[1:]):
                starts_again = cut.value == 1 and cut.line > last
                if starts_again and any(previous.line < line < cut.line for line in lines):
                    return True
        if not starts_first or any(first < line < last for line in lines):
            return False
        if outer[0].kind == "heading" and inner[0].kind == "small":
            return True  # all the letters are under the last heading
        return lines[-1] > last or len(outer) >= len(inner)

    def _goes_on_inside(self, outer, inner):
        """A. YOUR COVER 1. 2. B. YOUR DUTIES 3. 4."""
        numbered = {c.line for c in inner}
        return (len(outer) > 1 and any(c.line > inner[0].line for c in outer)
                and all(self._next_filled(c.line) in numbered for c in outer))

    def _next_filled(self, i):
        return next((n for n in range(i + 1, len(self.lines)) if not self.lines[n].blank), None)

    def _cuts(self, first, end, used, key, go_on):
        """(the lines where the sections of this range start, whether numbers go on
        from one section into the next)."""
        found, everything = {}, {}
        for kind in ("number", "dotted", "roman", "capital", "small", "bracket"):
            if kind in used and kind != "dotted" or (kind == "dotted" and key is None):
                continue
            kept, cuts = self._counted(kind, first, end, key or (), go_on)
            # one is enough only when it must be next: 4.1 in section 4, or 3 after 2
            if len(kept) > 1 or (kept and ((kind == "dotted" and key) or (go_on and kind == "number"))):
                found[kind], everything[kind] = kept, cuts
        if key and "dotted" in found:
            return found["dotted"], False
        # a heading between (c) and (d) only counts inside (c)
        headings = [_Cut(i, "heading", None, "") for i in range(first, end) if self.lines[i].heading
                    and ("small" in used if self.lines[i].inside else "heading" not in used)]
        if not used and (counted := [k for k in found if k in ("number", "dotted", "roman", "capital")]):
            outermost = min(counted, key=lambda k: found[k][0].line)
            if agreements := self._agreements(outermost, first, end, headings):
                return agreements, False
        if headings:
            found["heading"] = headings
        if not found:
            return [], False

        kind, goes_on = next(iter(found)), False
        for other in found:
            if other == kind or kind == "heading":
                continue
            if self._is_around(found[other], found[kind], everything[kind]):
                kind = other
            elif other in ("roman", "capital") and kind == "number" and self._goes_on_inside(found[other], found[kind]):
                kind, goes_on = other, True
        return found[kind], goes_on

    def _only_titles(self, first, end, inside=False):
        """inside: these lines are above the first number inside a section, like "4. Hosting
        on Zipp." above 4.1."""
        filled = [line for line in self.lines[first:end] if not line.blank and not line.contents]
        # "Last updated: May 4, 2026" under the title says nothing on its own either
        filled = [line for line in filled if not re.fullmatch(r"[^.]{0,40}\b(?:19|20)\d\d\s*", line.text)]
        return len(filled) <= 4 and all(
            line.heading or _title_of_a_number(line.rest, "") or (line.marks and not line.rest.strip())
            or (inside and line.marks and _title_with_a_stop(line.rest, weak=True)) for line in filled)

    def _own_heading(self, i, end):
        """The title of the numbered section that starts on line i."""
        rest, after = self.lines[i].rest, _text_of(self.lines, i + 1, end)
        below = self._next_filled(i)
        if not rest.strip() and below is not None and below < end:  # the number is alone on its line
            if self.lines[below].marks:
                return ""
            i, rest, after = below, self.lines[below].text, _text_of(self.lines, below + 1, end)
            below = self._next_filled(i)
        if below is not None and below < end and _title_of_a_number(rest, after):
            return _plain(rest)
        if below is not None and below < end and (title := _title_with_a_stop(rest)):
            return title  # "4. Hosting on Zipp." with the text below it
        # "Late Fees. You pay" or "LAW: this"
        if m := re.match(r"\s*([^.:;\n]{2,60})[.:](?:\*\*)?(?=\s*\S)", quiet(rest)):
            title = rest[m.start(1):m.end(1)]
            words = _plain(title).split()
            if words and (_title(title, "") == "strong"
                          or (len(words) <= 3 and words[0][0].isupper() and words[0].lower() not in _SENTENCE_STARTS)):
                return _plain(title)
        return ""

    def walk(self, start, first, end, number="", heading="", parent=None, used=frozenset(), key=(), go_on=False):
        """Add the sections of lines[start:end]. What it is made of is looked for from first on."""
        cuts, goes_on = self._cuts(first, end, used, key, go_on)
        if not cuts:
            self.sections.append(_Section(start, number, heading, parent))
            return
        kind = cuts[0].kind
        by_title = kind in ("heading", "agreement")
        starts = []
        for before, cut in zip([None, *cuts], cuts):
            line = cut.line
            if not by_title:  # a heading right above a number belongs to it
                above = [i for i in range(starts[-1] + 1 if starts else first, line) if not self.lines[i].blank]
                if before and above and not self.lines[before.line].rest.strip():
                    above = above[1:]  # but this one is the title of the number before it, alone on its line
                while above and self.lines[above[-1]].heading:
                    line = above.pop()
            starts.append(line)

        lead = None
        opening = range(start, starts[0])
        if any(not self.lines[i].blank for i in opening):
            if self._only_titles(start, starts[0], inside=bool(number) and kind == "dotted"):
                starts[0] = start  # a title alone is nothing to rate
            else:
                self.walk(start, first, starts[0], number, heading, parent, used | {kind},
                          None if kind == "dotted" else key)
                lead = len(self.sections) - 1

        carried = None  # a heading with only another heading under it
        for cut, line, stop in zip(cuts, starts, [*starts[1:], end]):
            begin = line if carried is None else carried
            carried = None
            if by_title:
                if stop != end and self._only_titles(cut.line, stop):
                    carried = begin
                    continue
                if kind == "agreement":
                    self.last_number = 0
                title = self.lines[cut.line].heading  # an agreement can start with its 1 and no title
                self.walk(begin, cut.line + bool(title), stop, "" if self.lines[cut.line].inside else number,
                          title, None, used | {kind}, key, go_on)
                continue
            if kind == "number":
                self.last_number = cut.value
            pulled = next((above.heading for above in reversed(self.lines[line:cut.line]) if above.heading), "")
            # which numbers with a dot may come inside: 4.1 in section 4, any in section A, none in 4(a)
            next_key = {"number": (cut.value,), "dotted": cut.value}.get(kind, None if number else ())
            # 4 and 5 are both under the heading above 4, until the next one. above 1 it can be the
            # name of the whole agreement, which says nothing about 5
            if pulled and kind == "number" and not (cut is cuts[0] and _AGREEMENT.search(pulled)):
                heading = pulled
            title = self._own_heading(cut.line, stop) or pulled or heading
            if kind == "small" and _AGREEMENT.search(heading):
                title = heading  # whose point it is says more than its own title, which is in its text
            self.walk(begin, cut.line + 1, stop, self._full_number(number, cut, go_on), title, lead if number else None,
                      used | {kind}, next_key, goes_on)

    @staticmethod
    def _full_number(number, cut, go_on):
        """How a person would say it: 4, 4.1, 4.1(a), A, A.1."""
        if cut.kind == "dotted" or not number or go_on:
            return f"({cut.name})" if cut.kind in ("small", "bracket") and not number else cut.name
        return f"{number}.{cut.name}" if cut.kind == "number" else f"{number}({cut.name})"


# ---------- long sections ----------

_EMPTY_LINE = re.compile(r"\n\s*\n(?=\s*\S)")
_INSIDE = [re.compile(p) for p in (
    r"\n(?=\s*(?:[-*\u2022\u00b7\u25cf\u25cb\u25aa]\s|\([a-z]+\)\s))",   # before a bullet
    r"(?<=[.;:!?])\s*\n|(?<=[.;!?])[\"'\u201d)]*\s+(?=[A-Z(\"'\u201c])",  # after a sentence
    r"\s+")]


def _part_starts(text):
    """Where the parts of one section start."""
    first_line = text.lstrip().split("\n", 1)[0]
    heading_end = text.find(first_line) + len(first_line) if _title(first_line, "") else 0
    starts = [0]
    while True:
        here = starts[-1]
        left = len(text) - here
        if left <= GOOD_CHARS:
            return starts
        least = max(FEW_CHARS, heading_end + 2 if here == 0 else 0)
        # not between a list and the line above it, and not between its bullets
        blocks = [m.end() - here for m in _EMPTY_LINE.finditer(text, here)
                  if not _BULLET.match(text[m.end():m.end() + 9]) and text[m.start() - 1] != ":"]
        blocks = [b for b in blocks if least <= b <= MOST_CHARS and left - b >= FEW_CHARS]
        cut = max((b for b in blocks if b <= GOOD_CHARS), default=min(blocks, default=None))
        if cut is None:
            if left <= MOST_CHARS:
                return starts
            window = quiet(text[here:here + MOST_CHARS])
            for pattern in _INSIDE:
                ends = [m.end() for m in pattern.finditer(window) if least <= m.end() < len(window)]
                if ends:
                    cut = ends[-1]
                    break
            else:
                cut = MOST_CHARS
        starts.append(here + cut)


# a line like a title that is a rule of its own, like "No Refunds" or "Late Fee $50"
_IS_A_RULE = re.compile(
    r"[$%\u20ac\u00a3]|(?<!schedule )(?<!annex )(?<!appendix )(?<!exhibit )(?<!part )(?<!section )(?<!article )\b\d"
    r"|\b(?:no|non|not|never|nothing|none|without|must|may|shall|will|can|cannot|only|all|any|every|always|is|are|be|as is"
    r"|you|we|i|they|it|pays?|paid|unpaid|owes?|lose|waive[ds]?|waiver|agrees?|accepts?|final|binding|mandatory|required"
    r"|prohibited|forbidden|excluded|included|automatic|automatically|unlimited|limited|non-?refundable|refundable)\b",
    re.IGNORECASE)


def _nothing_to_rate(lines):
    """True for a section title with nothing under it. An item of a list is not one."""
    filled = [line for line in lines if not line.blank]
    return len(filled) <= 3 and not filled[0].bullet and not {"small", "bracket", "dotted"} & set(filled[0].marks) and all(
        not line.rest.strip() or (_title_of_a_number(line.rest, "") == "strong" and not _IS_A_RULE.search(line.rest))
        for line in filled)


def read_agreement(text):
    """Split(pieces, left_out). Every character of the agreement is in one of the two."""
    if not text or not text.strip():
        return Split([], [])
    lines = _read_lines(text)
    splitter = _Splitter(lines)
    splitter.walk(0, 0, len(lines))
    sections = splitter.sections

    chunks = []  # (position in the list of sections, first line, end)
    for n, (section, after) in enumerate(zip(sections, [*sections[1:], None])):
        end = after.line if after else len(lines)
        edges = [i for i in range(section.line + 1, end) if lines[i].contents != lines[i - 1].contents]
        chunks += [(n, a, b) for a, b in zip([section.line, *edges], [*edges, end])]
    chunks = [(n, a, b) for n, a, b in chunks if any(not line.blank for line in lines[a:b])]
    contents = {c for c in chunks if lines[c[1]].contents}
    empty = [c not in contents and _nothing_to_rate(lines[c[1]:c[2]]) for c in chunks]
    before = [None] + [next(line.text.rstrip() for line in reversed(lines[a:b]) if not line.blank) for _, a, b in chunks]
    # two in a row, or one after "You pay us for:", are a list, and an item can matter
    titles = {c for c, alone, *beside, above in zip(chunks, empty, [False, *empty], [*empty[1:], False], before)
              if alone and not any(beside) and not (above and above.endswith(":"))}
    skip = contents | titles
    if len(skip) == len(chunks):
        skip = set()

    pieces, left_out, last_part = [], [], {}
    for chunk in chunks:
        n, first, end = chunk
        section = sections[n]
        whole = text[lines[first].start:lines[end].start if end < len(lines) else len(text)]
        if chunk in skip:
            left_out.append((len(pieces), whole.strip()))
            continue
        starts = _part_starts(whole)
        for part, stop in zip(starts, [*starts[1:], len(whole)]):
            if body := whole[part:stop].strip():
                parent = last_part.get(section.parent) if part == 0 and n not in last_part else None
                last_part[n] = f"piece {len(pieces) + 1}"
                pieces.append(Piece(last_part[n], body, section.number, section.heading, parent))
    return Split(pieces, left_out)


def split_agreement(text):
    """Every piece to rate, in order, as Piece(id, text, number, heading, parent)."""
    return read_agreement(text).pieces


def without_number(text):
    """The text of a piece without the number it starts with."""
    for pattern in _NUMBERING.values():
        if m := pattern.match(text):
            return text[m.end():].strip()
    return text.strip()
