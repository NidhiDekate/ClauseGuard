# report_pdf.py
# Turns a finished report into a PDF. It returns bytes, so no copy is saved on
# the server.
#
# People will forward the PDF without the app, so it must say everything the
# screen says. The words come from report_words.py, which the screen uses too.
# tests/test_export.py checks this. Two things are not in it, both only for agreements that
# are not leases: the text of what is "also worth knowing", which is behind a click on the
# screen, and the reasons of what is not concerning.
#
# Nothing here rates or scores anything.

import re
from pathlib import Path

from fpdf import FPDF

from report_words import (ALSO, LABEL_WORDS, LEASE_WORDS, NOT_CHECKED, NOT_CHECKED_LINE, REST, Notice,
                          reason_of)

# Carlito ("Sans") is for our words, Caladea ("Lease") for the lease's words.
FONTS = Path(__file__).resolve().parents[1] / "assets" / "fonts"

INK, GREY, LINE, PANEL = (24, 32, 46), (92, 100, 114), (216, 220, 227), (244, 246, 249)
NAVY, SKY, WHITE = (20, 40, 74), (178, 200, 232), (255, 255, 255)
BLUE, QUOTE = (38, 92, 170), (60, 68, 82)
COLORS = {  # strong, pale
    "concerning": ((190, 48, 40), (252, 233, 231)),
    "neutral": ((128, 138, 155), (236, 239, 244)),
    "favorable": ((24, 122, 78), (226, 244, 234)),
    None: ((176, 116, 12), (253, 242, 217)),
}
MARGIN, BOTTOM = 18, 20  # mm
REASONS = ((11.5, 5.3, 2.4), (10.5, 4.8, 1.8), (9.5, 4.4, 1.4))  # letters, line and space on page 1, if it fits
INDENT = 18              # where the text beside a box starts

UNPRINTABLE = Notice("warning", "Some characters could not be printed and show as empty boxes.",
                     "Read those parts in the original document.")


def _clean(text):
    """Keep every readable character. Drop only control codes and soft hyphens."""
    text = re.sub(r"\r\n?|[\f\v\u2028\u2029]", "\n", str(text)).replace("\t", "    ")
    text = text.replace("\u2011", "-")  # looks the same, and neither font has it
    return re.sub(r"[\x00-\x09\x0b-\x1f\x7f\u00ad]", "", text)


class _Report(FPDF):
    total_pages = 0

    def footer(self):
        self.set_y(-13)
        self.set_font("Sans", "", 8.5)
        self.set_text_color(*GREY)
        self.cell(0, 5, "ClauseGuard report. Not legal advice.")
        self.set_x(MARGIN)
        self.cell(0, 5, f"Page {self.page_no()} of {self.total_pages}", align="R")


def make_pdf(name, date, elapsed, report):
    """report is a Report from report_words.py."""
    # the first pass finds the page each paragraph lands on, the second prints it
    _, pages, total = _draw(name, date, elapsed, report, {}, 0)
    return _draw(name, date, elapsed, report, pages, total)[0]


def _draw(name, date, elapsed, report, pages, total):
    pdf = _Report(format="letter", unit="mm")
    pdf.total_pages = total
    pdf.alias_nb_pages(None)
    pdf.set_title(f"ClauseGuard {report.words.report_title.lower()}")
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

    # everything is made printable before drawing, because page 1 has to say
    # whether a box shows up anywhere.
    name = " ".join(printable(name).split())
    titles = {r.id: printable(report.titles[r.id]) for r in report.ratings}
    reasons = {r.id: printable(reason_of(r)) for r in report.ratings if r.label}
    top_reasons = [printable(reason) for reason in report.reasons]
    same = {i: printable(line) for i, line in report.same.items()}
    concerning = [r for _, group in report.worst_first for r in group]  # the ones in full
    last = (concerning + report.also + report.not_checked + report.rest)[-1]
    texts = {r.id: printable(r.text.strip()) for r in concerning + report.not_checked}

    pdf.add_page()
    width, landed = pdf.epw, {}
    right = MARGIN + width
    links = {r.id: pdf.add_link() for r in report.ratings}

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

    def box(x, y, w, h, color, r=1.4):
        pdf.set_fill_color(*color)
        pdf.rect(x, y, w, h, style="F", round_corners=r > 0, corner_radius=r)

    def at(x, y, w, h, s, size, bold=False, color=INK, align="L", link=""):
        font(size, bold, color)
        pdf.set_xy(x, y)
        pdf.cell(w, h, s, align=align, link=link)

    def fit(s, size, w):
        """Cut to one line. Only for the list on page 1. The whole title comes later."""
        font(size)
        if pdf.get_string_width(s) <= w:
            return s
        while s and pdf.get_string_width(s + "...") > w:
            s = s[:-1]
        return s.rstrip(" .,") + "..."

    def tile(r, x, y, w, h, size=10.0):
        box(x, y, w, h, COLORS[r.label][0], 1.2)
        s = report.numbers[r.id]
        font(size, True)
        while pdf.get_string_width(s) > w - 1 and size > 4:
            size -= 0.5
            font(size, True)
        at(x, y, w, h, s, size, True, WHITE, "C", links[r.id])

    def rule(x, y):
        pdf.set_draw_color(*LINE)
        pdf.line(x, y, right, y)

    def make_room(h):
        if pdf.get_y() + h > pdf.h - BOTTOM:
            pdf.add_page()

    def note_height(head, body=""):
        # measured all in bold, which is never too short
        return height(f"{head} {body}", 10, 4.7, w=width - 9, bold=True) + 5

    # what has to fit below the last paragraph, so that the last notes are never alone on a page
    closing = sum(3 + note_height(line) + 2 for line in report.end_notes)

    def note(kind, head, body=""):
        h = note_height(head, body)
        make_room(h)
        y = pdf.get_y()
        box(MARGIN, y, width, h, PANEL if kind == "info" else COLORS[None][1])
        pdf.set_left_margin(MARGIN + 4.5)
        pdf.set_right_margin(MARGIN + 4.5)
        pdf.set_xy(MARGIN + 4.5, y + 2.5)
        font(10, True)
        pdf.write(4.7, f"{head} ")
        font(10)
        pdf.write(4.7, body)
        pdf.set_left_margin(MARGIN)
        pdf.set_right_margin(MARGIN)
        pdf.set_y(y + h + 2)

    # ---------- page 1: the whole report at a glance

    about = f"{name}   |   {date}   |   Analyzed in {elapsed:.1f}s"
    about_h = height(about, 11, 5)
    box(0, 0, pdf.w, 35 + about_h, NAVY, 0)
    at(MARGIN, 8.5, 100, 5, "ClauseGuard", 11.5, True, SKY)
    at(MARGIN, 8.5, width, 5, "Not legal advice", 10.5, True, WHITE, "R")
    at(MARGIN, 13.5, width, 5, "Educational AI engineering project.", 9.5, False, SKY, "R")
    at(MARGIN, 14, 120, 11, report.words.report_title, 26, True, WHITE)
    pdf.set_y(27.5)
    text(about, 11, 5, color=SKY)

    pdf.set_y(42 + about_h)
    if report.top_line:
        note("warning", report.top_line)
        pdf.ln(2)
    if report.read_as:
        text(report.read_as, 12, 5.8, color=GREY)
        pdf.ln(2)
    text(report.headline, 17, 7.6, True)
    pdf.ln(3)

    short = len(report.ratings) <= 45

    def the_map():
        """One box for each paragraph, in the order of the document."""
        per_row, tile_h, tile_size = (15, 8.2, 10.5) if short else (20, 6.6, 8)
        gap = 1.4
        tile_w = (width - gap * (per_row - 1)) / per_row
        for start in range(0, len(report.ratings), per_row):
            make_room(tile_h + gap)
            y = pdf.get_y()
            for i, r in enumerate(report.ratings[start:start + per_row]):
                tile(r, MARGIN + i * (tile_w + gap), y, tile_w, tile_h, tile_size)
            pdf.set_y(y + tile_h + gap)
        make_room(10)
        y, x = pdf.get_y() + 1, MARGIN
        for label, n in report.counts:
            box(x, y + 1, 3, 3, COLORS[label][0], 0.7)
            s = f"{n} {LABEL_WORDS[label].lower()}"
            at(x + 4.4, y, 40, 5, s, 10.5)
            x += 4.4 + pdf.get_string_width(s) + 7
        at(MARGIN, y, width, 5, report.words.map_line, 9.5, False, GREY, "R")
        pdf.set_y(y + 9)

    red = COLORS["concerning"][0]

    def the_list(most):
        """The concerning ones that are in full on the next pages, with their page."""
        make_room(24)
        text(report.words.worst_first, 15, 7, True, NAVY)
        pdf.ln(0.5)
        shown, row_h = 0, 7.8
        for heading, group in report.worst_first:
            for i, r in enumerate(group[:most - shown]):
                make_room(row_h if i else 8.2 + row_h)
                if i == 0:
                    pdf.ln(1.6)
                    text(heading, 11.5, 5.6, True, red)
                    pdf.ln(0.6)
                y = pdf.get_y()
                tile(r, MARGIN, y + 0.9, 12, row_h - 2, 9.5)
                at(MARGIN + 16, y, 100, row_h - 0.2, fit(titles[r.id], 11.5, width - 38), 11.5, link=links[r.id])
                at(right - 20, y, 20, row_h - 0.2, f"Page {pages.get(r.id, '')}", 10, False, BLUE, "R", links[r.id])
                rule(MARGIN, y + row_h - 0.1)
                pdf.set_y(y + row_h)
                shown += 1
        if len(concerning) > shown:
            pdf.ln(1.5)
            text(f"And {len(concerning) - shown} more, on the next pages.", 10.5, 5, color=GREY)
        pdf.ln(4)

    def the_reasons():
        """What to read first, in whole sentences, with the page where the rest of it is."""
        make_room(24)
        text(report.words.worst_first, 15, 7, True, NAVY)
        pdf.ln(1.5)
        room = pdf.h - BOTTOM - pdf.get_y()
        size, h, space = next((s for s in REASONS if sum(height(reason, s[0], s[1], w=width - 28) + s[2]
                                                         for reason in top_reasons) <= room), REASONS[-1])
        for n, (r, reason) in enumerate(zip(concerning, top_reasons), start=1):
            make_room(height(reason, size, h, w=width - 28) + space)
            y, page = pdf.get_y(), pdf.page_no()
            at(MARGIN, y, 7, h, f"{n}.", size, True, red)
            text(reason, size, h, x=MARGIN + 8, w=width - 28)
            end = pdf.get_y()
            if pdf.page_no() == page:
                at(right - 18, y, 18, h, f"Page {pages.get(r.id, '')}", min(size, 10), False, BLUE, "R", links[r.id])
            pdf.set_y(end + space)
        pdf.ln(3)

    if report.words is LEASE_WORDS:
        the_map()
        if concerning:
            the_list(12 if short else 8)  # a long lease has a taller map, so less of the list fits
    else:
        if concerning:
            the_reasons()
        rows = -(-len(report.ratings) // (15 if short else 20))
        make_room(min(rows * (9.6 if short else 8) + 10, 200))  # all of the map on one page
        the_map()

    for kind, head, body in report.notices + ([UNPRINTABLE] if boxes else []):
        note(kind, head, body)

    # ---------- the paragraphs

    def mark(r):
        """This is where the links to the paragraph go."""
        pdf.set_link(links[r.id], y=max(pdf.get_y() - 4, 0), page=pdf.page_no())
        landed[r.id] = pdf.page_no()

    def below(r):
        """What has to fit below this one on the same page."""
        return closing if r is last else 0

    def in_full(r, reason, before=0, draw_before=None):
        """A paragraph with its text from the lease. before is the height of a
        heading that has to stay on the same page as this."""
        title, body = titles[r.id], texts[r.id]
        head = height(title, 13.5, 6.6, w=width - INDENT, bold=True) + 8
        if reason:
            head += height(reason, 12, 5.8, w=width - INDENT)
        body_h = height(body, 10, 4.9, "Lease", width - INDENT - 4)
        if r.id in same:
            body_h += 2 + height(same[r.id], 10.5, 5, w=width - INDENT)
        room = pdf.h - BOTTOM - pdf.t_margin
        after, end_lines = below(r) and below(r) + 8, None
        # keep it on one page unless it is long
        if head + body_h + after < room * 0.6:
            make_room(before + head + body_h + after)
        else:
            make_room(before + head + min(body_h, 30))
            if after:  # its last lines go to the next page together with what comes below
                font(10, face="Lease")
                lines = pdf.multi_cell(width - INDENT - 4, 4.9, body, align="L", dry_run=True, output="LINES")
                body, end_lines = "\n".join(lines[:-5]), "\n".join(lines[-5:])
        if draw_before:
            draw_before()
        mark(r)
        y = pdf.get_y()
        tile(r, MARGIN, y + 0.2, 13.5, 6.4, 10.5)
        pdf.set_y(y)
        text(title, 13.5, 6.6, True, x=MARGIN + INDENT)
        pdf.ln(0.6)
        if reason:
            text(reason, 12, 5.8, x=MARGIN + INDENT)
        pdf.ln(2)

        first_page, top = pdf.page_no(), pdf.get_y()
        text(report.words.source, 9, 4.6, True, GREY, x=MARGIN + INDENT + 4)
        if body:
            text(body, 10, 4.9, color=QUOTE, face="Lease", x=MARGIN + INDENT + 4)
        if end_lines:
            make_room(6 * 4.9 + after)
            text(end_lines, 10, 4.9, color=QUOTE, face="Lease", x=MARGIN + INDENT + 4)
        last_page, end = pdf.page_no(), pdf.get_y()
        for p in range(first_page, last_page + 1):  # the side line, on every page the text touches
            pdf.page = p
            y1 = top if p == first_page else pdf.t_margin
            y2 = end if p == last_page else pdf.h - BOTTOM
            pdf.set_fill_color(*WHITE)  # forces the colour to be written again on this page
            box(MARGIN + INDENT, y1, 0.9, y2 - y1, COLORS[r.label][0], 0)
        pdf.set_y(end)
        if r.id in same:
            pdf.ln(2)
            text(same[r.id], 10.5, 5, color=GREY, x=MARGIN + INDENT)
        pdf.set_y(pdf.get_y() + 8)

    def section(title, line):
        pdf.start_section(title)
        text(title, 17, 8, True, NAVY)
        text(line, 10.5, 5.2, color=GREY)
        pdf.ln(3)

    if concerning and pdf.page_no() == 1:
        pdf.add_page()
    elif concerning:  # the notes ran over onto page 2, so carry on below them
        pdf.ln(5)
    for heading, group in report.worst_first:
        def band(heading=heading or report.words.worst_first):
            pdf.start_section(heading)
            y = pdf.get_y()
            box(MARGIN, y, width, 9, COLORS["concerning"][1])
            at(MARGIN + 4, y, width, 9, heading, 13, True, red)
            pdf.set_y(y + 13)

        for i, r in enumerate(group):
            in_full(r, reasons[r.id], 0 if i else 14, None if i else band)

    label_w = 26

    def in_short(title, line, group):
        """Only the title, the label and the reason of each."""
        make_room(40 + below(group[0]))
        section(title, line)
        for r in group:
            title, reason = titles[r.id], reasons[r.id]
            title_h = height(title, 11.5, 5.8, w=width - INDENT - label_w, bold=True)
            h = title_h + height(reason, 10.5, 5, w=width - INDENT) + 3.4
            make_room(h + below(r))
            mark(r)
            y = pdf.get_y()
            tile(r, MARGIN, y + 0.3, 13.5, 5.8, 9.5)
            pdf.set_y(y)
            text(title, 11.5, 5.8, True, x=MARGIN + INDENT, w=width - INDENT - label_w)
            at(MARGIN, y, width, 5.8, LABEL_WORDS[r.label], 9.5, True, COLORS[r.label][0], "R")
            pdf.set_y(y + title_h)
            text(reason, 10.5, 5, color=GREY, x=MARGIN + INDENT)
            rule(MARGIN + INDENT, y + h - 1.6)
            pdf.set_y(y + h)

    def in_a_list(title, line, group):
        """Only the number and the title of each, in two columns."""
        make_room(40 + below(group[0]))
        section(title, line)
        w = (width - 6) / 2
        for i in range(0, len(group), 2):
            pair = group[i:i + 2]
            h = max(height(titles[r.id], 10, 4.7, w=w - 14) for r in pair) + 2.2
            make_room(h + below(pair[-1]))
            y = pdf.get_y()
            for r, x in zip(pair, (MARGIN, MARGIN + w + 6)):
                pdf.set_y(y)
                mark(r)
                tile(r, x, y + 0.1, 11, 4.6, 8.5)
                pdf.set_y(y)
                text(titles[r.id], 10, 4.7, x=x + 14, w=w - 14)
            pdf.set_y(y + h)

    if report.also:
        in_short(ALSO, report.also_line, report.also)
        pdf.ln(5)

    for i, r in enumerate(report.not_checked):
        in_full(r, None, 0 if i else 22,
                None if i else lambda: section(NOT_CHECKED, NOT_CHECKED_LINE))

    if report.rest:
        (in_short if report.words is LEASE_WORDS else in_a_list)(REST, report.rest_line, report.rest)

    for line in report.end_notes:
        pdf.ln(3)
        note("warning", line)

    return bytes(pdf.output()), landed, pdf.pages_count
