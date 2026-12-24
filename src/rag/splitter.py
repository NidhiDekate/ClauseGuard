# splitter.py
# Splits a lease into its own paragraphs, under its own numbers: 7, XIV, 9(B), 4.1.
#
# chunking.py makes pieces that suit a search engine. It may drop a title, repeat
# a number, or cut a clause in two. This makes pieces to account for: every
# character of the lease is in exactly one paragraph.
#
# That holds by construction. Nothing here collects or rewrites text. It only
# decides where paragraphs start, and each one runs up to the next start.

import re
from typing import NamedTuple

from chunking import MAX_CHUNK_CHARS, _worked, chunk_document


class Paragraph(NamedTuple):
    id: str
    text: str


# a number at the start of a line. the next word may not start with a small
# letter, which is how a sentence that wrapped after "Section" gives itself away.
_NUMBER = re.compile(r"^[ \t]*(\d{1,3})[.)](?=\s+[^\sa-z]|[A-Z])", re.MULTILINE)
_ROMAN = re.compile(r"^[ \t]*([IVXLC]+)[.)](?=\s+[^\sa-z])", re.MULTILINE)

# only capital letters. in all three leases this was built on, small letters and
# numbers in brackets are lists inside a paragraph.
_LETTER = re.compile(r"^[ \t]*\(?([A-Z])[.)](?=\s+\S)", re.MULTILINE)

# 4.1, 2.12, 1.7.D. a sum like "2.50 Dollars" or a time like "9.30 AM" is not one,
# and a date like 12.31.2027 does not match, because no part may have four digits.
_DOTTED = re.compile(
    r"^[ \t]*(\d{1,3}(?:\.(?:\d{1,3}|[A-Z]))+)[.):]?(?=\s+[^\sa-z])"
    r"(?!\s+(?i:USD|dollars?\b|percent\b|%|[ap]\.?m\b))", re.MULTILINE | re.ASCII)

# what comes right before a number that is only mentioned: "see section", "2.1 and",
# "a fee of $", "on". then the line is a sentence that wrapped, not a new paragraph.
_MENTION = re.compile(
    r"(?:\b(?:sections?|sec\.?|subsections?|paragraphs?|clauses?|articles?|see|under|in|of|to|on|by|from|at"
    r"|until|before|after|since|than|about|per|with|is|are)|[§$(]"
    r"|\d[.A-Z\d)]*\s*(?:,|,?\s*(?:and|or|through)))$", re.IGNORECASE)

# a title is one short line that does not end like a sentence or a lead-in.
_TITLE_CHARS = 100

# see _is_list_in_prose
_SHORT_ITEM_CHARS = 200


def _roman_value(numeral):
    values = [{"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}[c] for c in numeral]
    return sum(-v if v < after else v for v, after in zip(values, values[1:] + [0]))


def _main_sequence(values):
    """Which of these numbers are the lease's own numbering, as positions.

    The rest are lists inside a paragraph, or lines that happen to start with a
    number. The main numbering counts 1, 2, 3 through the whole lease, so a new
    "1" is a list inside the current paragraph.
    """
    kept, last, i = [], 0, 0
    while i < len(values):
        if values[i] == 1 and last:
            end = i
            while end + 1 < len(values) and values[end + 1] == values[end] + 1:
                end += 1
            follows = values[end + 1] if end + 1 < len(values) else None
            if values[end] <= last or follows == last + 1:
                i = end + 1  # the whole count is a list
            else:
                i += last    # "2. [1. 2.] 3. 4." reads as one count. the list ends at 2
            continue
        # a lease may skip a number, but only believe that if it never comes later.
        skipped = range(last + 1, values[i])
        if last < values[i] <= last + 3 and not any(v in skipped for v in values[i + 1:]):
            kept.append(i)
            last = values[i]
        i += 1
    return kept


def _marks(pattern, text):
    """[(position, number as written)] of every line that seems to start a paragraph."""
    return [(m.start(), m.group(1)) for m in pattern.finditer(text)
            if not _MENTION.search(text[max(0, m.start() - 40):m.start()].rstrip())]


def _starts(pattern, value_of, text):
    """The marks that are the main numbering, by one pattern."""
    marks = _marks(pattern, text)
    return [marks[i] for i in _main_sequence([value_of(name) for _, name in marks])]


def _letter_value(letter):
    return ord(letter) - ord("A") + 1


def _dotted_starts(text, last=()):
    """[(position, number as written, key)] for numbers like 4.1, where the key of
    1.7.D is (1, 7, 4). last is the key of the section this text belongs to.

    Keys must keep going up, and by small steps, so 4.50 after 4.1 is a sum.
    """
    marks = []
    for position, name in _marks(_DOTTED, text):
        key = tuple(int(part) if part.isdigit() else _letter_value(part) for part in name.split("."))
        if key[:1] == last[:1] or not last:
            before = text[:position][-40:].rstrip()
            marks.append((position, name, key, not before or before[-1] in ".;:!?"))

    kept = []
    for i, (position, name, key, after_sentence) in enumerate(marks):
        if key <= last:
            continue
        # in the middle of a sentence, and the same number comes later after a
        # finished one: that later one is the paragraph, this is a mention of it.
        if not after_sentence and any(later == key and clean for _, _, later, clean in marks[i + 1:]):
            continue
        same = next((n for n, (a, b) in enumerate(zip(last, key)) if a != b), min(len(last), len(key)))
        steps = [key[same] - (last[same] if same < len(last) else 0)] + list(key[same + 1:])
        if not last:
            steps = [1]  # a lease may be pasted from 4.2 on
        # 2.14 right after 2.1 is a big step. believe it only after an empty line, and
        # never a step as big as cents make: "2.50 Each key".
        own_line = len(key) == 2 and same == 1 and re.search(r"\n\s*\n\s*$", text[:position][-40:])
        if max(steps) > (15 if own_line else 3):
            continue
        # as for the main numbers: a skipped number must not come later.
        if any(step != 1 for step in steps) or not last:
            if any(last < later < key for _, _, later, _ in marks[i + 1:]):
                continue
        kept.append((position, name, key))
        last = key
    return kept


def _is_title(text):
    text = text.strip()
    return len(text) <= _TITLE_CHARS and "\n" not in text and not text.endswith((".", ":", ";", ","))


def _is_list_in_prose(section, letters):
    """True when lettered lines are a short list at the end of a long section,
    rather than the paragraphs the section is made of.

    Boston section 3 is pages of plain paragraphs that end with what a notice must
    contain: "A. The new rental amount and the date it will be effective". Alone,
    such an item says nothing.
    """
    blocks = [b for b in re.split(r"\n\s*\n", section[:letters[0][0]]) if b.strip()]
    average = (len(section) - letters[0][0]) / len(letters)
    return len(blocks) > 2 and average < _SHORT_ITEM_CHARS


def _split_letters(number, section):
    """[(offset, id)] for one numbered paragraph, by its lettered paragraphs."""
    letters = _starts(_LETTER, _letter_value, section)
    if len(letters) < 2 or _is_list_in_prose(section, letters):
        return [(0, number)]
    out = [(offset, f"{number}({letter})") for offset, letter in letters]
    if _is_title(section[:letters[0][0]]):
        return [(0, out[0][1])] + out[1:]  # a title alone is nothing to rate
    return [(0, number)] + out


def _all_starts(text, marks):
    """[(position, id)] of every paragraph, from [(position, number, key)]."""
    out = []
    title = None  # where a title began that still waits for its first paragraph
    for (start, number, key), after in zip(marks, marks[1:] + [None]):
        section = text[start:after[0] if after else len(text)]
        has_children = after is not None and after[2][:len(key)] == key
        if has_children and _is_title(section):
            title = start if title is None else title
            continue
        starts = [(start + offset, name) for offset, name in _split_letters(number, section)]
        if title is not None:
            starts[0] = (title, starts[0][1])
            title = None
        out += starts
    if out and text[:out[0][0]].strip():
        out.insert(0, (0, "intro"))
    return out


def _numbered_starts(text):
    """By main numbers with 4.1 inside 4, or by numbers like 4.1 alone. Whichever
    finds more: a lease with only 4.1 may still hold small lists of 1, 2, 3."""
    main = []
    for pattern, value_of in ((_NUMBER, int), (_ROMAN, _roman_value)):
        sections = _starts(pattern, value_of, text)
        if len(sections) >= 2 and len(sections) > len(main):
            main = [(start, name, (value_of(name),)) for start, name in sections]
    marks = []
    for (start, name, key), after in zip(main, main[1:] + [None]):
        marks.append((start, name, key))
        section = text[start:after[0] if after else len(text)]
        marks += [(start + offset, sub, sub_key) for offset, sub, sub_key in _dotted_starts(section, key)]

    dotted = _dotted_starts(text)
    if len(dotted) >= 2 and len(dotted) > len(marks):
        marks = dotted
    return _all_starts(text, marks)


def _unnumbered_starts(text):
    """Where the current chunker would start its pieces. Only the positions are
    used, because it drops titles and overlaps the pieces of one long block."""
    pieces, strategy = chunk_document(text, token_counter=lambda s: 0, drop_non_clause=False)
    if strategy == "fixed_size_fallback":
        return _sentence_starts(text)
    starts = []
    for piece in pieces:
        # its first line, because the chunker may change the blank lines after it
        found = text.find(piece.split("\n")[0], starts[-1] + 1 if starts else 0)
        if found >= 0:
            starts.append(found)
    return starts


def _sentence_starts(text):
    """One block with no structure: cut before a sentence, else a word, else anywhere."""
    starts = [0]
    while len(text) - starts[-1] > MAX_CHUNK_CHARS:
        window = text[starts[-1]:starts[-1] + MAX_CHUNK_CHARS]
        cuts = ([m.end() for m in re.finditer(r"[.;:]\s+(?=[A-Z(\"'])", window)]
                or [m.end() for m in re.finditer(r"\s+", window) if m.end() > 1])
        starts.append(starts[-1] + (cuts[-1] if cuts else MAX_CHUNK_CHARS))
    return starts


def _cut(text, starts):
    """Paragraphs from [(position, id)]. Each runs up to the next start."""
    ends = [position for position, _ in starts[1:]] + [len(text)]
    return [Paragraph(name, text[start:end].strip()) for (start, name), end in zip(starts, ends)]


def split_lease(text):
    """Every paragraph of a lease, in order, as Paragraph(id, text).

    The id is the lease's own number, like "9", "9(B)" or "4.1". Text before the first
    number is "intro". Without usable numbering the ids are "piece 1", "piece 2".
    """
    if not text or not text.strip():
        return []

    paragraphs = _cut(text, _numbered_starts(text))
    # the same test the chunker uses. one paragraph holding most of the lease means
    # the numbers were not its numbering, for example a table of contents.
    if _worked([p.text for p in paragraphs], text):
        return paragraphs

    starts = [0] + [s for s in _unnumbered_starts(text)[1:] if text[:s].strip()]
    pieces = [p for p in _cut(text, [(s, "") for s in starts]) if p.text]
    return [Paragraph(f"piece {n}", p.text) for n, p in enumerate(pieces, start=1)]
