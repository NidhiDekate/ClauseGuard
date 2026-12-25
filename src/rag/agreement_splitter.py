# agreement_splitter.py
# Splits an agreement that is not a lease into pieces. Leases have their own
# splitter, splitter.py, which this file does not change.
#
# Agreements come in more shapes than leases: numbers (1, 1.1, (a)), letters (A, B),
# headings with no numbers, bullets, or no structure at all. What always holds:
#   - every character is in exactly one piece. nothing here collects or rewrites
#     text, it only decides where pieces start, and each runs up to the next start.
#   - two sections never share a piece. a heading stays with the text under it.
#   - a list with bullets or (i) (ii) stays with the line above it, if it fits.
#   - every piece knows the heading of its section.

import re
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
_NOT_IN_A_TITLE = re.compile(r"_{3}|\.{3}|@|https?:|\b(?:19|20)\d\d\b")
_SENTENCE_STARTS = {"you", "we", "i", "it", "if", "this", "these", "they", "there"}


class _Line:
    def __init__(self, start, text):
        self.start, self.text = start, text
        self.blank = not text.strip()
        self.bullet = bool(_BULLET.match(text))
        self.marks = {}       # {kind: (value, the number as written)}
        self.rest = text      # the text after the number
        self.heading = ""     # the title, when the line is a heading with no number


def _plain(text):
    return text.strip().strip("#*_").strip(" \t:").strip("#*_").strip()


def _title(text, after):
    """"strong" for a title in capitals or Like This, "weak" for a short line like
    "How we use your data", or None. after is the line right below it, if any."""
    plain, end = _plain(text), text.strip().strip("*_").strip()
    words = plain.split()
    if (not plain or len(plain) > _TITLE_CHARS or len(words) > _TITLE_WORDS or end.endswith((".", ",", ";"))
            or not (plain[0].isupper() or plain[0].isdigit()) or _NOT_IN_A_TITLE.search(plain)):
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
    return "weak" if len(plain) <= 60 and not re.search(r"[.!?]\s", plain) else None


def _title_of_a_number(text, after):
    """The same, for the text after a number. "You must not:" is not a title there,
    it leads into (a) and (b)."""
    kind = _title(text, after)
    if kind and text.rstrip().rstrip("*_").endswith(":"):
        if kind == "weak" or _plain(text).split()[0].lower() in _SENTENCE_STARTS:
            return None
    return kind


def _text_of(lines, i, end):
    """The text of line i, or nothing when a list or another section starts there."""
    return lines[i].text if i < end and not lines[i].marks and not lines[i].bullet else ""


def _read_lines(text):
    lines = [_Line(m.start(), m.group().rstrip("\n")) for m in re.finditer(r"[^\n]*\n|[^\n]+$", text)]

    def right_after(i):
        return _text_of(lines, i + 1, len(lines))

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
    for i, line in enumerate(lines):  # after the rest, because it looks at the next line
        if not line.marks and (m := _BARE_NUMBER.match(line.text)):
            rest = line.text[m.end():]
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
    _forget_contents(lines)
    return lines


def _find_headings(lines, right_after):
    """Mark the lines that are a heading with no number."""
    filled = [i for i, line in enumerate(lines) if not line.blank]
    run = []  # headings with nothing between them
    for i, below in zip(filled, filled[1:] + [None]):
        line, above = lines[i], lines[i - 1] if i else None
        # with nothing under it, it is not the heading of anything
        kind = _title(line.text, right_after(i)) if below and not line.marks and not line.bullet else None
        if kind and line.text.rstrip().rstrip("*_").endswith(":"):  # "You must not:" leads into a list
            if lines[below].bullet or lines[below].marks or len(line.text.split()) > 6 or (above and not above.blank):
                kind = None
        if kind and above and not above.blank and not above.heading:
            ended = above.text.rstrip().endswith((".", ";", "!", "?")) or above.bullet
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


def _forget_contents(lines):
    """A table of contents has the same numbers and titles as the sections after it."""
    def key(line):
        title = re.sub(r"[\s.]*\d*\s*$", "", _plain(line.rest)) if not line.rest.rstrip().endswith(".") else ""
        return next(iter(line.marks.values()))[1], title.casefold() if _title(title, "") else ""

    marked = [line for line in lines if line.marks]
    last = {key(line): n for n, line in enumerate(marked)}
    place = {id(line): n for n, line in enumerate(marked)}
    run = []
    for line in [line for line in lines if not line.blank] + [None]:
        if line and line.marks and key(line)[1] and place[id(line)] < last[key(line)]:
            run.append(line)
            continue
        if len(run) >= 3:
            for item in run:
                item.marks, item.rest = {}, item.text
        run = []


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
        values = [c.value for c in cuts]
        kept = [cuts[i] for i in _main_sequence(values)]
        if go_on and kind == "number" and self.last_number:
            before = self.last_number
            longer = [cuts[i - before] for i in _main_sequence([*range(1, before + 1), *values]) if i >= before]
            kept = max(kept, longer, key=len)
        return kept, cuts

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
        if "heading" not in used:
            headings = [_Cut(i, "heading", None, "") for i in range(first, end) if self.lines[i].heading]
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

    def _only_titles(self, first, end):
        filled = [line for line in self.lines[first:end] if not line.blank]
        # "Last updated: May 4, 2026" under the title says nothing on its own either
        filled = [line for line in filled if not re.fullmatch(r"[^.]{0,40}\b(?:19|20)\d\d\s*", line.text)]
        return len(filled) <= 4 and all(
            line.heading or _title_of_a_number(line.rest, "") or (line.marks and not line.rest.strip())
            for line in filled)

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
        # "Late Fees. You pay" or "LAW: this"
        if m := re.match(r"\s*([^.:;\n]{2,60})[.:](?:\*\*)?(?=\s*\S)", rest):
            words = _plain(m[1]).split()
            if words and (_title(m[1], "") == "strong"
                          or (len(words) <= 3 and words[0][0].isupper() and words[0].lower() not in _SENTENCE_STARTS)):
                return _plain(m[1])
        return ""

    def walk(self, start, first, end, number="", heading="", parent=None, used=frozenset(), key=(), go_on=False):
        """Add the sections of lines[start:end]. What it is made of is looked for from first on."""
        cuts, goes_on = self._cuts(first, end, used, key, go_on)
        if not cuts:
            self.sections.append(_Section(start, number, heading, parent))
            return
        kind = cuts[0].kind
        starts = []
        for cut in cuts:
            line = cut.line
            if kind != "heading":  # a heading right above a number belongs to it
                above = [i for i in range(starts[-1] + 1 if starts else first, line) if not self.lines[i].blank]
                while above and self.lines[above[-1]].heading:
                    line = above.pop()
            starts.append(line)

        lead = None
        opening = range(start, starts[0])
        if any(not self.lines[i].blank for i in opening):
            if self._only_titles(start, starts[0]):
                starts[0] = start  # a title alone is nothing to rate
            else:
                self.walk(start, first, starts[0], number, heading, parent, used | {kind},
                          None if kind == "dotted" else key)
                lead = len(self.sections) - 1

        carried = None  # a heading with only another heading under it
        for cut, line, stop in zip(cuts, starts, [*starts[1:], end]):
            begin = line if carried is None else carried
            carried = None
            if kind == "heading":
                if stop != end and self._only_titles(cut.line, stop):
                    carried = begin
                    continue
                self.walk(begin, cut.line + 1, stop, number, self.lines[cut.line].heading, None,
                          used | {kind}, key, go_on)
                continue
            if kind == "number":
                self.last_number = cut.value
            pulled = next((above.heading for above in reversed(self.lines[line:cut.line]) if above.heading), "")
            # which numbers with a dot may come inside: 4.1 in section 4, any in section A, none in 4(a)
            next_key = {"number": (cut.value,), "dotted": cut.value}.get(kind, None if number else ())
            self.walk(begin, cut.line + 1, stop, self._full_number(number, cut, go_on),
                      self._own_heading(cut.line, stop) or pulled or heading, lead if number else None,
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
            window = text[here:here + MOST_CHARS]
            for pattern in _INSIDE:
                ends = [m.end() for m in pattern.finditer(window) if least <= m.end() < len(window)]
                if ends:
                    cut = ends[-1]
                    break
            else:
                cut = MOST_CHARS
        starts.append(here + cut)


def split_agreement(text):
    """Every piece of an agreement, in order, as Piece(id, text, number, heading, parent)."""
    if not text or not text.strip():
        return []
    lines = _read_lines(text)
    splitter = _Splitter(lines)
    splitter.walk(0, 0, len(lines))

    pieces, last_part = [], {}
    sections = splitter.sections
    for n, (section, after) in enumerate(zip(sections, [*sections[1:], None])):
        begin = lines[section.line].start
        whole = text[begin:lines[after.line].start if after else len(text)]
        starts = _part_starts(whole)
        for part, stop in zip(starts, [*starts[1:], len(whole)]):
            if body := whole[part:stop].strip():
                last_part[n] = f"piece {len(pieces) + 1}"
                pieces.append(Piece(last_part[n], body, section.number, section.heading,
                                    last_part.get(section.parent) if part == 0 else None))
    return pieces


def without_number(text):
    """The text of a piece without the number it starts with."""
    for pattern in _NUMBERING.values():
        if m := pattern.match(text):
            return text[m.end():].strip()
    return text.strip()
