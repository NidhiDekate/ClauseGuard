# report_pdf.py
# Turns a finished report into a PDF. It returns bytes, so no copy is saved on
# the server.
#
# People will forward the PDF without the app, so it must say everything the
# screen says. If you add a message to the screen, add it here too.
# tests/test_export.py checks this.
#
# Nothing here rates or scores anything. Every graphic is counted from the
# report or read from the lease text.

import re
from pathlib import Path

from fpdf import FPDF

# Carlito ("Sans") is for our words, Caladea ("Lease") for the lease's words.
FONTS = Path(__file__).resolve().parents[1] / "assets" / "fonts"

INK, GREY, LINE, PANEL = (24, 32, 46), (92, 100, 114), (216, 220, 227), (244, 246, 249)
NAVY, SKY, WHITE = (20, 40, 74), (178, 200, 232), (255, 255, 255)
BLUE, QUOTE = (38, 92, 170), (60, 68, 82)
STYLE = {  # what we call it, strong colour, pale colour. listed in print order
    "concerning": ("Concerning", (190, 48, 40), (252, 233, 231)),
    "unrated": ("Not rated", (160, 104, 10), (253, 242, 217)),
    "neutral": ("Neutral", (88, 100, 122), (234, 237, 242)),
    "favorable": ("Favorable", (24, 122, 78), (226, 244, 234)),
    "failed": ("Not checked", (160, 104, 10), (253, 242, 217)),
    "missing": ("Not found", (150, 158, 172), (240, 242, 245)),
}
ORDER = list(STYLE)
MARGIN, BOTTOM = 18, 20  # mm

UNPRINTABLE = ("Some characters could not be printed and show as empty boxes. "
               "Read those parts in the original document.")
COVERS = ("What this covers. ClauseGuard only checks leases. It looks for 8 topics, not everything in "
          "the document: late fees, early termination, security deposit, landlord entry, guests, repairs, "
          "liability, and renewal or rent increases.")


def _clean(text):
    """Keep every readable character. Drop only control codes and soft hyphens."""
    text = re.sub(r"\r\n?|[\f\v\u2028\u2029]", "\n", str(text)).replace("\t", "    ")
    text = text.replace("\u2011", "-")  # looks the same, and neither font has it
    return re.sub(r"[\x00-\x09\x0b-\x1f\x7f\u00ad]", "", text)


def _cap(text):
    return text[:1].upper() + text[1:]


def _kind(finding):
    return {"found_unclassified": "unrated", "error": "failed",
            "not_addressed": "missing"}.get(finding["status"]) or finding["label"]


def key_numbers(clause):
    """The first 6 amounts and time limits, copied out of the clause. The whole
    clause is printed below them, so nothing is lost."""
    flat = " ".join(clause.split())
    found = re.findall(r"\$\d+(?:,\d{3})*(?:\.\d+)?(?: (?:thousand|million)\b)?"
                       r"(?: (?:per|a) (?:day|week|month|year)\b)?"
                       r"|(?<![\w.,$-])\d+\)? (?:working |business |calendar )?(?:day|week|month|hour)s?\b",
                       flat, re.IGNORECASE)
    numbers = []
    for n in found:
        n = n.replace(")", "").lower()
        # "3 day grace period" reads better as "3 days"
        if n[0] != "$" and not n.startswith("1 ") and not n.endswith("s"):
            n += "s"
        numbers.append(n)
    return list(dict.fromkeys(numbers))[:6]


def place(clause, document_text):
    """How far into the lease the clause starts, 0 to 1. None if it is not
    there, or is there more than once, because then the spot is a guess."""
    lease = " ".join(document_text.split())
    clause = " ".join(clause.split())
    # when the chunker splits a long clause it repeats the clause number on
    # every piece, so a later piece only matches without it.
    without_number = re.sub(r"^(?:[IVXLCDM]+|\d+(?:\.\d+)*)[.)] ", "", clause)
    for words in (clause, without_number):
        if words and words in lease:
            at = lease.find(words)
            return at / len(lease) if lease.find(words, at + 1) < 0 else None
    return None


class _Report(FPDF):
    total_pages = 0

    def footer(self):
        self.set_y(-13)
        self.set_font("Sans", "", 8.5)
        self.set_text_color(*GREY)
        self.cell(0, 5, "ClauseGuard report. Not legal advice.")
        self.set_x(MARGIN)
        self.cell(0, 5, f"Page {self.page_no()} of {self.total_pages}", align="R")


def make_pdf(name, date, elapsed, counts, notices, report, backup_warning, document_text):
    """counts is {label: number}. notices is a list of sentences.
    backup_warning is None when none showed on screen."""
    args = (name, date, elapsed, counts, notices, report, backup_warning, document_text)
    # the first pass finds the page each topic lands on, the second prints it
    _, pages, total = _draw(*args, {}, 0)
    return _draw(*args, pages, total)[0]


def _draw(name, date, elapsed, counts, notices, report, backup_warning, document_text, pages, total):
    pdf = _Report(format="letter", unit="mm")
    pdf.total_pages = total
    pdf.alias_nb_pages(None)
    pdf.set_title("ClauseGuard lease report")
    pdf.set_margins(MARGIN, 16, MARGIN)
    pdf.set_auto_page_break(True, BOTTOM)
    pdf.c_margin = 0
    pdf.add_font("Sans", "", FONTS / "Carlito-Regular.ttf")
    pdf.add_font("Sans", "B", FONTS / "Carlito-Bold.ttf")
    pdf.add_font("Lease", "", FONTS / "Caladea-Regular.ttf")
    # a character one font does not have is taken from the other
    pdf.set_fallback_fonts(["Sans", "Lease"], exact_match=False)
    known = {ord("\n")}.union(*(font.cmap for font in pdf.fonts.values()))
    boxes = []

    def printable(s):
        """Caladea prints nothing at all for a character it does not have, so
        put a box there and remember to say so."""
        s = _clean(s)
        out = "".join(c if ord(c) in known else "\u25a1" for c in s)
        if out != s:
            boxes.append(s)
        return out

    name = " ".join(printable(name).split())
    items = []
    for f in sorted(report, key=lambda f: ORDER.index(_kind(f))):
        spot = place(f["clause"], document_text) if f.get("clause") else None
        # only what gets printed. reasons for topics not found stay off the page
        shown = {k: printable(f[k]) for k in ("clause", "reason") if k in f and f["status"] != "not_addressed"}
        items.append({"category": f["category"], "kind": _kind(f), "spot": spot, **shown})

    pdf.add_page()
    width, landed = pdf.epw, {}
    right = MARGIN + width

    # ---------- drawing helpers

    def font(size, bold=False, color=INK, face="Sans"):
        pdf.set_font(face, "B" if bold else "", size)
        pdf.set_text_color(*color)

    def text(s, size, h, bold=False, color=INK, face="Sans", x=MARGIN, w=None):
        pdf.set_x(x)
        font(size, bold, color, face)
        pdf.multi_cell(w or right - x, h, s, align="L", new_x="LMARGIN", new_y="NEXT")

    def height(s, size, h, face="Sans", w=width, bold=False):
        font(size, bold, face=face)
        return h * len(pdf.multi_cell(w, h, s, align="L", dry_run=True, output="LINES"))

    def box(x, y, w, h, color, r=1.6):
        pdf.set_fill_color(*color)
        pdf.rect(x, y, w, h, style="F", round_corners=r > 0, corner_radius=r)

    def at(x, y, w, h, s, size, bold=False, color=INK, align="L", link=""):
        font(size, bold, color)
        pdf.set_xy(x, y)
        pdf.cell(w, h, s, align=align, link=link)

    def badge(n, x, y, color, link="", r=3.1):
        pdf.set_fill_color(*color)
        pdf.set_draw_color(*WHITE)
        pdf.set_line_width(0.5)
        pdf.ellipse(x - r, y - r, 2 * r, 2 * r, style="DF")
        pdf.set_line_width(0.2)
        at(x - r, y - r, 2 * r, 2 * r, str(n), 10, True, WHITE, "C", link)

    def heading(s, size=15):
        text(s, size, 7, True, NAVY)
        pdf.ln(1.5)

    def make_room(h):
        if pdf.get_y() + h > pdf.h - BOTTOM:
            pdf.add_page()

    findings = [f for f in items if f["kind"] not in ("failed", "missing")]
    failed = [f for f in items if f["kind"] == "failed"]
    missing = [f for f in items if f["kind"] == "missing"]
    for i, f in enumerate(items, 1):
        f["number"] = i if f in findings else None
        f["link"] = pdf.add_link()

    # ---------- page 1: the whole report at a glance

    about = f"{name}   |   {date}   |   Analyzed in {elapsed:.1f}s"
    about_h = height(about, 11, 5)
    box(0, 0, pdf.w, 38 + about_h, NAVY, 0)
    at(MARGIN, 9.5, 100, 5, "ClauseGuard", 11.5, True, SKY)
    at(MARGIN, 9.5, width, 5, "Not legal advice", 10.5, True, WHITE, "R")
    at(MARGIN, 14.5, width, 5, "Educational AI engineering project.", 9.5, False, SKY, "R")
    at(MARGIN, 15.5, 100, 11, "Lease report", 27, True, WHITE)
    pdf.set_y(29.5)
    text(about, 11, 5, color=SKY)

    pdf.set_y(46 + about_h)
    n, checked = counts["Concerning"], len(items) - len(failed)
    text(f"{n} of the {checked} topics we checked {'is' if n == 1 else 'are'} concerning" if checked
         else "None of the topics could be checked", 18, 8, True)
    text("Concerning means the clause could cost you money, your home, or a right you would want to keep. "
         "A common clause can still be concerning.", 10.5, 5, color=GREY)
    pdf.ln(3.5)

    # one block per topic
    gap, y = 1.6, pdf.get_y()
    block = (width - gap * (len(items) - 1)) / len(items)
    for i, f in enumerate(items):
        x = MARGIN + i * (block + gap)
        box(x, y, block, 9, STYLE[f["kind"]][1])
        if f["number"]:
            at(x, y, block, 9, str(f["number"]), 12, True, WHITE, "C", f["link"])
    y += 12
    x = MARGIN
    legend = {**counts, "Not checked": len(failed)}
    for word, strong, _ in STYLE.values():
        if word == "Not checked" and not failed:
            continue
        box(x, y + 1, 3, 3, strong, 0.7)
        s = f"{legend[word]} {word.lower()}"
        at(x + 4.4, y, 40, 5, s, 10.5)
        x += 4.4 + pdf.get_string_width(s) + 7
    pdf.set_y(y + 10)

    # where the clauses sit in the lease. a clause we could not locate has no dot
    spots = sorted((f for f in findings if f["spot"] is not None), key=lambda f: f["spot"])
    if spots:
        heading("Where they are in your lease")
        x0, track = MARGIN + 13, width - 26
        rows = []  # the last x in each row. dots that would overlap stack upwards
        for f in spots:
            x = x0 + f["spot"] * track
            row = next((i for i, last in enumerate(rows) if x - last >= 6.4), len(rows))
            rows[row:row + 1] = [x]
            f["dot"] = x, row
        y = pdf.get_y() + 8 + 6.2 * max(0, len(rows) - 2)
        at(MARGIN, y - 2.5, 12, 5, "Start", 9.5, color=GREY)
        at(right - 12, y - 2.5, 12, 5, "End", 9.5, color=GREY, align="R")
        box(x0, y - 1, track, 2, LINE, 1)
        for f in spots:
            x, row = f["dot"]
            badge(f["number"], x, y - 6.2 * row, STYLE[f["kind"]][1], f["link"])
        pdf.set_y(y + 8)

    heading(f"The {len(items)} topics")
    for f in items:
        make_room(8.4)
        y = pdf.get_y()
        word, strong, pale = STYLE[f["kind"]]
        if f["number"]:
            badge(f["number"], MARGIN + 3.1, y + 4.1, strong, f["link"], 2.8)
        else:
            pdf.set_draw_color(*strong)
            pdf.ellipse(MARGIN + 0.9, y + 1.9, 4.4, 4.4)
        at(MARGIN + 9, y, 100, 8.2, _cap(f["category"]), 11.5, f["kind"] == "concerning", link=f["link"])
        box(right - 47, y + 1.3, 25, 5.6, pale)
        at(right - 47, y + 1.3, 25, 5.6, word, 9.5, True, GREY if f["kind"] == "missing" else strong, "C")
        at(right - 18, y, 18, 8.2, f"Page {pages.get(f['category'], '')}", 10, False, BLUE, "R", f["link"])
        pdf.set_draw_color(*LINE)
        pdf.line(MARGIN, y + 8.3, right, y + 8.3)
        pdf.set_y(y + 8.4)
    pdf.ln(3)

    notes = [f"Backup model used. {backup_warning}"] if backup_warning else []
    notes += notices
    if boxes:
        notes.append(UNPRINTABLE)
    for note in notes + [COVERS]:
        # the first sentence is bold. measured all in bold, which is never too short
        first, _, rest = note.partition(". ")
        h = height(note, 10, 4.7, w=width - 9, bold=True) + 5
        make_room(h)
        y = pdf.get_y()
        box(MARGIN, y, width, h, PANEL if note == COVERS else STYLE["unrated"][2])
        pdf.set_left_margin(MARGIN + 4.5)
        pdf.set_right_margin(MARGIN + 4.5)
        pdf.set_xy(MARGIN + 4.5, y + 2.5)
        font(10, True)
        pdf.write(4.7, f"{first}. ")
        font(10)
        pdf.write(4.7, rest)
        pdf.set_left_margin(MARGIN)
        pdf.set_right_margin(MARGIN)
        pdf.set_y(y + h + 2.2)

    # ---------- the findings

    def mark(f):
        """This is where the links to the topic go."""
        pdf.set_link(f["link"], y=max(pdf.get_y() - 4, 0), page=pdf.page_no())
        landed[f["category"]] = pdf.page_no()

    def chips(numbers, y, draw=True):
        """Draw the numbers, and return how tall they are."""
        if not numbers:
            return 0
        font(9.5, color=GREY)
        left = MARGIN + indent + pdf.get_string_width("In this clause") + 3
        if draw:
            at(MARGIN + indent, y + 2.4, 40, 6, "In this clause", 9.5, color=GREY)
        x, top = left, y + 2.4
        for s in numbers:
            font(10.5, True)
            w = pdf.get_string_width(s) + 6
            if x + w > right:
                x, top = left, top + 7.5
            if draw:
                box(x, top, w, 6, PANEL)
                at(x, top, w, 6, s, 10.5, True, NAVY, "C")
            x += w + 2
        return top + 7 - y

    indent = 10
    if findings:
        if pdf.page_no() == 1:
            pdf.add_page()
        else:  # the notes ran over onto page 2, so carry on below them
            pdf.ln(5)
            make_room(70)
        pdf.start_section("What we found")
        heading("What we found", 19)
        pdf.ln(1)
    for f in findings:
        word, strong, pale = STYLE[f["kind"]]
        reason = f.get("reason") or "Found, but could not be rated. Read this clause yourself."
        numbers = key_numbers(f["clause"])
        head = 9 + height(reason, 12.5, 6, w=width - indent) + chips(numbers, 0, draw=False) + 8
        body = height(f["clause"], 10, 4.9, "Lease", width - indent - 4)
        room = pdf.h - BOTTOM - pdf.t_margin
        # keep a clause on one page unless it is long
        make_room(head + (body if head + body < room * 0.6 else min(body, 30)))
        mark(f)
        pdf.start_section(_cap(f["category"]), level=1)
        y = pdf.get_y()
        badge(f["number"], MARGIN + 3.4, y + 3.3, strong, r=3.4)
        font(9.5, True)
        tag = pdf.get_string_width(word) + 7
        box(right - tag, y + 0.4, tag, 6, pale)
        at(right - tag, y + 0.4, tag, 6, word, 9.5, True, strong, "C")
        pdf.set_y(y)
        text(_cap(f["category"]), 14, 6.8, True, x=MARGIN + indent, w=width - indent - tag - 3)
        pdf.ln(1)
        text(reason, 12.5, 6, x=MARGIN + indent)
        y = pdf.get_y()
        pdf.set_y(y + chips(numbers, y) + 2)

        first_page, top = pdf.page_no(), pdf.get_y()
        text("From the lease", 9, 4.6, True, GREY, x=MARGIN + indent + 4)
        text(f["clause"], 10, 4.9, color=QUOTE, face="Lease", x=MARGIN + indent + 4)
        last_page, end = pdf.page_no(), pdf.get_y()
        for p in range(first_page, last_page + 1):  # the side line, on every page the clause touches
            pdf.page = p
            y1 = top if p == first_page else pdf.t_margin
            y2 = end if p == last_page else pdf.h - BOTTOM
            pdf.set_fill_color(*WHITE)  # forces the colour to be written again on this page
            box(MARGIN + indent, y1, 0.9, y2 - y1, strong, 0)
        pdf.set_y(end + 9)

    # ---------- the topics with nothing to show

    for title, line, group in (
            ("Not found", "These may still be in your lease, so check for them yourself.", missing),
            ("Could not be checked",
             "The analysis failed for these, so nothing can be said about them either way.", failed)):
        if not group:
            continue
        h = 21 + 8 * len(group)
        make_room(h)
        y0 = pdf.get_y()
        pdf.start_section(title)
        box(MARGIN, y0, width, h, PANEL, 2)
        pdf.set_y(y0 + 4)
        text(title, 14, 6.5, True, NAVY, x=MARGIN + 6)
        text(line, 11, 5.6, color=GREY, x=MARGIN + 6)
        pdf.ln(1.5)
        for f in group:
            mark(f)
            y = pdf.get_y()
            pdf.set_draw_color(*GREY)
            pdf.set_fill_color(*WHITE)
            pdf.rect(MARGIN + 6, y + 1.8, 3.6, 3.6, style="DF", round_corners=True, corner_radius=0.6)
            text(_cap(f["category"]), 12, 7.4, x=MARGIN + 13)
            pdf.set_y(y + 8)
        pdf.set_y(y0 + h + 5)

    return bytes(pdf.output()), landed, pdf.pages_count
