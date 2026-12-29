# report_pdf.py
# Turns a finished report into a PDF. It returns bytes, so no copy is saved on
# the server.
#
# People will forward the PDF without the app, so it must say everything the
# screen says. The words come from report_words.py, which the screen uses too.
# tests/test_export.py checks this. Two things are not in it, only for agreements that are not
# leases, so that it stays short: the reasons of what is not concerning, and the original words
# of what is only good to know. The screen has the whole agreement next to them.
#
# Nothing here rates or scores anything.

import re
from pathlib import Path

from fpdf import FPDF

from report_words import (LEASE_WORDS, MEANINGS_TITLE, NO_EXPLANATION, NOT_CHECKED, NOT_CHECKED_LINE, READ_THE_WORDS, REST, Notice,
                          reason_of)

# Carlito ("Sans") is for our words, Caladea ("Lease") for the lease's words.
FONTS = Path(__file__).resolve().parents[1] / "assets" / "fonts"

INK, GREY, LINE, PANEL = (24, 32, 46), (92, 100, 114), (216, 220, 227), (244, 246, 249)
NAVY, SKY, WHITE = (15, 34, 64), (180, 196, 220), (255, 255, 255)
BLUE, QUOTE = (28, 74, 134), (60, 68, 82)
ORANGE, BRIGHT, RUST, PEACH = (201, 80, 15), (255, 143, 77), (154, 58, 8), (252, 229, 214)
AMBER = (255, 243, 214)  # behind a warning
# the same colours as in look.css, for each level in report_words.py:
# the box, its number, the word beside a paragraph, and how high the box is on the map
LEVELS = {
    "first": (ORANGE, WHITE, RUST, 1),
    "also": ((230, 217, 184), (69, 58, 28), (99, 84, 42), 0.8),
    "neutral": ((198, 210, 227), (38, 54, 77), GREY, 0.62),
    "favorable": ((43, 103, 181), WHITE, (43, 103, 181), 0.62),
    "unchecked": (WHITE, INK, INK, 0.62),  # with a broken line around it
}
MARGIN, BOTTOM = 18, 20  # mm
REASONS = ((11.5, 5.3, 2.4), (10.5, 4.8, 1.8), (9.5, 4.4, 1.4))  # letters, line and space on page 1, if it fits
MOST_ON_PAGE_1 = 12      # in the list there. all of them are on the next pages
INDENT = 18              # where the text beside a box starts
# the words of the document: letters, line, colour, and how wide the line on their left is. outside a lease they
# are smaller and grey, so that nobody takes them for the explanation
LEASE_QUOTE, QUOTE_BELOW = (10, 4.9, QUOTE, 0.9), (9, 4.4, GREY, 0.3)
FEW = 5  # lines at the end that stay together

UNPRINTABLE = Notice("warning", "Some characters could not be printed and show as empty boxes.",
                     "Read those parts in the original document.")


def _clean(text):
    """Keep every readable character. Drop only control codes and soft hyphens."""
    text = re.sub(r"\r\n?|[\f\v\u2028\u2029]", "\n", str(text)).replace("\t", "    ")
    text = text.replace("\u2011", "-")  # looks the same, and neither font has it
    return re.sub(r"[\x00-\x09\x0b-\x1f\x7f\u00ad]", "", text)


class _Report(FPDF):
    total_pages = 0
    made_with = ""

    def footer(self):
        if self.made_with and self.page_no() == self.total_pages:
            # between the text and the last line of the page, so it never needs a new page
            self.set_y(-17.5)
            self.set_font("Sans", "", 8)
            self.set_text_color(*GREY)
            self.cell(0, 4, self.made_with)
        self.set_y(-13)
        self.set_font("Sans", "", 8.5)
        self.set_text_color(*GREY)
        self.cell(0, 5, "ClauseGuard report. Not legal advice.")
        self.set_x(MARGIN)
        self.cell(0, 5, f"Page {self.page_no()} of {self.total_pages}", align="R")


def make_pdf(name, date, elapsed, report, made_with=""):
    """report is a Report from report_words.py. made_with is one small line at the very end."""
    # the first pass finds the page each paragraph lands on, the second prints it
    _, pages, total = _draw(name, date, elapsed, report, {}, 0, made_with)
    pdf, landed, count = _draw(name, date, elapsed, report, pages, total, made_with)
    if (landed, count) != (pages, total):  # a page number inside a sentence can move what is below it
        pdf = _draw(name, date, elapsed, report, landed, count, made_with)[0]
    return pdf


def _draw(name, date, elapsed, report, pages, total, made_with):
    pdf = _Report(format="letter", unit="mm")
    pdf.total_pages, pdf.made_with = total, made_with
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
    level = report.levels
    reasons = {r.id: printable(reason_of(r)) for r in report.ratings if r.label}
    top_reasons = [printable(report.not_explained(r, f" on page {pages.get(r.id, 0)}") or " ".join(reason_of(r).split()))
                   for r in report.first[:MOST_ON_PAGE_1]]
    concerning = report.first
    last = (concerning + report.also + report.not_checked + report.rest)[-1]
    texts = {r.id: printable(r.text.strip()) for r in concerning + report.also + report.not_checked}
    quote_size, quote_h, quote_color, bar = LEASE_QUOTE if report.words is LEASE_WORDS else QUOTE_BELOW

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

    def swatch(name, x, y, w, h, r=1.2):
        box(x, y, w, h, LEVELS[name][0], r)
        if name == "unchecked":
            pdf.set_draw_color(*GREY)
            pdf.set_line_width(0.35)
            pdf.set_dash_pattern(dash=1, gap=0.7)
            pdf.rect(x + 0.2, y + 0.2, w - 0.4, h - 0.4, style="D", round_corners=True, corner_radius=r)
            pdf.set_dash_pattern()
            pdf.set_line_width(0.2)

    def tile(r, x, y, w, h, size=10.0):
        swatch(level[r.id], x, y, w, h)
        s = report.numbers[r.id]
        font(size, True)
        while pdf.get_string_width(s) > w - 1 and size > 4:
            size -= 0.5
            font(size, True)
        at(x, y, w, h, s, size, True, LEVELS[level[r.id]][1], "C", links[r.id])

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
        box(MARGIN, y, width, h, PANEL if kind == "info" else AMBER)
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
    about_h = height(about, 11, 5) + (5.4 if report.read_as else 0)
    # the big number, its words on the right of it, and the counts on the far right
    font(58, True)
    number_w = pdf.get_string_width(report.big) + 5 if report.big else 0
    counts_w = 56 if report.groups else 0
    line_w = width - number_w - (counts_w and counts_w + 8)
    top_h = height(report.top_line, 12, 5.6, bold=True) + 3 if report.top_line else 0
    number_h = max(19 if report.big else 0, height(report.big_line, 14, 6.2, w=line_w), 6.2 * len(report.groups))
    band_h = 33 + about_h + top_h + number_h + 6

    box(0, 0, pdf.w, band_h, NAVY, 0)
    at(MARGIN, 8.5, 100, 5, "ClauseGuard", 11.5, True, SKY)
    at(MARGIN, 8.5, width, 5, "Not legal advice", 10.5, True, WHITE, "R")
    at(MARGIN, 13.5, width, 5, "Educational AI engineering project.", 9.5, False, SKY, "R")
    at(MARGIN, 14, 120, 11, report.words.report_title, 26, True, WHITE)
    pdf.set_y(27.5)
    text(about, 11, 5, color=SKY)
    if report.read_as:
        text(report.read_as, 11, 5.4, color=SKY)
    y = 33 + about_h
    if report.top_line:
        pdf.set_y(y)
        text(report.top_line, 12, 5.6, True, AMBER)
        y += top_h
    if report.big:
        at(MARGIN, y, number_w, 17, report.big, 58, True, BRIGHT if report.first else WHITE)
    pdf.set_y(y + 1)
    text(report.big_line, 14, 6.2, color=WHITE, x=MARGIN + number_w, w=line_w)
    for n, (_, words, count) in enumerate(report.groups):
        row = y + 6.2 * n
        at(right - counts_w, row, counts_w, 6, words, 11.5, False, WHITE)
        at(right - counts_w, row, counts_w, 6, str(count), 12, True, WHITE, "R")

    pdf.set_y(band_h + 6)

    total_boxes = len(report.ratings)
    short = total_boxes <= 45
    per_row, tile_h, tile_size = (15, 9.2, 10.5) if short else (20, 7, 8) if total_boxes <= 160 else (25, 5.6, 7)

    def the_meanings():
        """What the flags mean, with the colours of the map."""
        x, name_w = MARGIN + 4.5, 24
        lines_h = [height(line, 10, 4.5, w=width - 14 - name_w) + 0.6 for line in report.words.meanings.values()]
        y = pdf.get_y()
        box(MARGIN, y, width, 10.6 + sum(lines_h), PANEL)
        at(x, y + 2, width, 5.5, MEANINGS_TITLE, 12, True, NAVY)
        y += 8.4
        for (name, line), h in zip(report.words.meanings.items(), lines_h):
            swatch(name, x, y + 0.75, 3, 3, 0.7)
            at(x + 5, y, name_w, 4.5, report.words.levels[name], 10, True)
            pdf.set_y(y)
            text(line, 10, 4.5, x=x + 5 + name_w, w=width - 14 - name_w)
            y += h
        pdf.set_y(y + 7)

    def the_map():
        """One box for each paragraph, in the order of the document."""
        text(report.words.map_title, 13, 6, True, NAVY)
        pdf.ln(1.5)
        gap = 1.4
        tile_w = (width - gap * (per_row - 1)) / per_row
        for start in range(0, total_boxes, per_row):
            make_room(tile_h + gap)
            y = pdf.get_y()
            for i, r in enumerate(report.ratings[start:start + per_row]):
                h = tile_h * LEVELS[level[r.id]][3]
                tile(r, MARGIN + i * (tile_w + gap), y + tile_h - h, tile_w, h, tile_size)
            pdf.set_y(y + tile_h + gap)
        make_room(10)
        y, x = pdf.get_y() + 1, MARGIN
        for name, n in report.counts:
            s = f"{n} {report.words.levels[name].lower()}"
            font(10.5)
            if x + 4.4 + pdf.get_string_width(s) > right:
                x, y = MARGIN, y + 5.5
            swatch(name, x, y + 1, 3, 3, 0.7)
            at(x + 4.4, y, 40, 5, s, 10.5)
            x += 4.4 + pdf.get_string_width(s) + 6
        pdf.set_y(y + 9)

    red = RUST

    def list_heading():
        text(report.words.worst_first, 15, 7, True, NAVY)
        text(READ_THE_WORDS, 10.5, 5)

    def the_list(most):
        """The concerning ones that are in full on the next pages, with their page."""
        make_room(29)
        list_heading()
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
        """The worst ones to watch out for, in whole sentences, with the page where the rest of it is.
        It may go on to the next page, but a sentence is never cut in two."""
        make_room(13.5 + height(top_reasons[0], REASONS[1][0], REASONS[1][1], w=width - 28))
        list_heading()
        pdf.ln(1.5)
        room = pdf.h - BOTTOM - pdf.get_y()
        size, h, space = next((s for s in REASONS if sum(height(reason, s[0], s[1], w=width - 28) + s[2]
                                                         for reason in top_reasons) <= room), REASONS[1])
        for n, (r, reason) in enumerate(zip(concerning, top_reasons), start=1):
            make_room(height(reason, size, h, w=width - 28) + space)
            y, page = pdf.get_y(), pdf.page_no()
            at(MARGIN, y, 7, h, f"{n}.", size, True, red)
            text(reason, size, h, x=MARGIN + 8, w=width - 28)
            end = pdf.get_y()
            if pdf.page_no() == page:
                at(right - 18, y, 18, h, f"Page {pages.get(r.id, '')}", min(size, 10), False, BLUE, "R", links[r.id])
            pdf.set_y(end + space)
        if len(concerning) > len(top_reasons):
            text(f"And {len(concerning) - len(top_reasons)} more, on the next pages.", 10.5, 5, color=GREY)
        pdf.ln(3)

    if report.words.meanings:
        the_meanings()
    the_map()
    if concerning and report.words is LEASE_WORDS:
        the_list(12 if short else 8)  # a long lease has a taller map, so less of the list fits
    elif concerning:
        the_reasons()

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

    def harm_of(r):
        """In a lease the harm is the heading above it."""
        return "" if report.words is LEASE_WORDS or level[r.id] not in ("first", "also") else report.words.headings[r.harm]

    def in_full(r, reason, before=0, draw_before=None):
        """A paragraph with its text from the document. before is the height of a
        heading that has to stay on the same page as this."""
        title, body = titles[r.id], texts[r.id]
        head = height(title, 13.5, 6.6, w=width - INDENT, bold=True) + 8
        if reason:
            head += height(reason, 12, 5.8, w=width - INDENT) + (4.8 if harm_of(r) else 0)
        body_h = height(body, quote_size, quote_h, "Lease", width - INDENT - 4)
        room = pdf.h - BOTTOM - pdf.t_margin
        after, end_lines = below(r) and below(r) + 8, None
        # keep it on one page unless it is long
        if head + body_h + after < room * 0.6:
            make_room(before + head + body_h + after)
        else:
            make_room(before + head + min(body_h, 30))
            if after:  # its last lines go to the next page together with what comes below
                font(quote_size, face="Lease")
                lines = pdf.multi_cell(width - INDENT - 4, quote_h, body, align="L", dry_run=True, output="LINES")
                if len(lines) > FEW + 2:  # so the label above them is never alone
                    body, end_lines = "\n".join(lines[:-FEW]), "\n".join(lines[-FEW:])
                else:
                    make_room(before + head + body_h + after)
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
            if harm_of(r):
                text(harm_of(r), 10, 4.8, color=GREY, x=MARGIN + INDENT)
        pdf.ln(2)

        first_page, top = pdf.page_no(), pdf.get_y()
        text(report.words.source, 9, 4.6, True, GREY, x=MARGIN + INDENT + 4)
        text(body, quote_size, quote_h, color=quote_color, face="Lease", x=MARGIN + INDENT + 4)
        if end_lines:
            make_room((FEW + 1) * quote_h + after)
            text(end_lines, quote_size, quote_h, color=quote_color, face="Lease", x=MARGIN + INDENT + 4)
        last_page, end = pdf.page_no(), pdf.get_y()
        for p in range(first_page, last_page + 1):  # the side line, on every page the text touches
            pdf.page = p
            y1 = top if p == first_page else pdf.t_margin
            y2 = end if p == last_page else pdf.h - BOTTOM
            pdf.set_fill_color(*WHITE)  # forces the colour to be written again on this page
            box(MARGIN + INDENT, y1, bar, y2 - y1, ORANGE if r.label and report.words is LEASE_WORDS else GREY, 0)
        pdf.set_y(end)
        pdf.set_y(pdf.get_y() + 8)

    def section(title, line):
        pdf.start_section(title)
        text(title, 17, 8, True, NAVY)
        text(line, 10.5, 5.2, color=GREY)
        pdf.ln(3)

    if (concerning or report.also) and pdf.page_no() == 1:
        pdf.add_page()
    elif concerning or report.also:  # the notes ran over onto page 2, so carry on below them
        pdf.ln(5)
    for heading, group in report.worst_first:
        def band(heading=heading or report.words.worst_first):
            pdf.start_section(heading)
            y = pdf.get_y()
            box(MARGIN, y, width, 9, PEACH)
            at(MARGIN + 4, y, width, 9, heading, 13, True, red)
            pdf.set_y(y + 13)

        for i, r in enumerate(group):
            in_full(r, reasons[r.id], 0 if i else 14, None if i else band)

    def only_explained(r, before=0, draw_before=None):
        """The number and the explanation, without the original words. The title only when the number
        does not say where it is."""
        title = "" if report.own_numbers and report.place(r) != report.titles[r.id] else titles[r.id]
        title_h = height(title, 11.5, 5.6, w=width - INDENT, bold=True) if title else 0
        h = max(title_h + height(reasons[r.id], 11.5, 5.4, w=width - INDENT), 6.4) + 3.6
        make_room(before + h + below(r))
        if draw_before:
            draw_before()
        mark(r)
        y = pdf.get_y()
        tile(r, MARGIN, y, 13.5, 5.8, 9.5)
        pdf.set_y(y)
        if title:
            text(title, 11.5, 5.6, True, x=MARGIN + INDENT)
        text(reasons[r.id], 11.5, 5.4, x=MARGIN + INDENT)
        pdf.set_y(y + h)

    def in_short(title, line, group):
        """Only the title, what it is, and the reason of each. Only in a lease."""
        label_w = 32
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
            at(MARGIN, y, width, 5.8, report.words.levels[level[r.id]], 9.5, True, LEVELS[level[r.id]][2], "R")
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

    for i, r in enumerate(report.also):
        start = (0, None) if i else (27, lambda: section(report.words.levels["also"], report.also_line))
        if r.reason and r.reason != NO_EXPLANATION:
            only_explained(r, *start)
        else:
            in_full(r, reasons[r.id], *start)

    for i, r in enumerate(report.not_checked):
        in_full(r, None, 0 if i else 22,
                None if i else lambda: section(NOT_CHECKED, NOT_CHECKED_LINE))

    if report.rest:
        (in_short if report.words is LEASE_WORDS else in_a_list)(REST, report.rest_line, report.rest)

    for line in report.end_notes:
        pdf.ln(3)
        note("warning", line)

    return bytes(pdf.output()), landed, pdf.pages_count
