# screen_html.py
# The HTML of the screen: the top of the first screen, the dark panel, the map, the
# findings and the agreement. The words come from report_words.py and the colours from
# look.css. The boxes, buttons and tabs a visitor uses are real Streamlit parts, in
# streamlit_app.py.
#
# Two rules, checked in tests/test_new_look.py:
#   - text from a document or from the AI only gets in here through safe() or lines().
#   - an HTML id never has a word or a number from the document in it. Paragraph n is p-n.
#
# A click on a box or a card is a normal link to #p-n. The browser scrolls there, and
# the rules in _selected() colour the clause, its box and its card. So nothing reruns.

import html
import re

from report_words import (ALSO_LINE, GROUPS, MEANINGS_TITLE, NOT_CHECKED, NOT_CHECKED_LINE, NOTHING_FOUND, READ_THE_WORDS,
                          READ_THESE_TOO, REST, SHOW_THE_WORDS, reason_of)

LOGO = ('<svg aria-hidden="true" width="26" height="26" viewBox="0 0 26 26" fill="none"><path d="M13 2.5 22.5 6v7c0 5.2-3.9 '
        '9-9.5 10.5C7.4 22 3.5 18.2 3.5 13V6z" fill="#e8651a"></path><path d="M8.5 10h9M8.5 13.5h9M8.5 17h5" '
        'stroke="#ffffff" stroke-width="1.7" stroke-linecap="round"></path></svg>')
ICONS = {  # one for each of GROUPS in report_words.py
    "lose": "M7 11V8a5 5 0 0 1 10 0v3M5 11h14v9H5zM12 14.5v2.5",
    "pay": "M3 7h18v11H3zM3 11h18M7 15h4",
    "give_up": "M12 4v16M7 20h10M5 7h14M5 7l-3 7h6zM19 7l-3 7h6z",
    "alone": "M4 7h9M17 7h3M4 17h3M11 17h9M15 5v4M9 15v4",
    "other": "M12 7v6M12 16.5v.5M12 3a9 9 0 1 0 0 18a9 9 0 1 0 0-18z",
}
MANY = 30  # with more paragraphs than this, the boxes of the map are small
MOST = 12  # cards in Watch out. the others are there after a click
LONG, SHOWN = 700, 450  # characters. a longer paragraph shows this much, and the rest after a click


def safe(text):
    """Text on one line as it is, never as HTML. An empty line would end the HTML for Streamlit.
    And it changes some words between colons, like :material/home:, also inside HTML, so a
    colon is written as its code."""
    return html.escape(" ".join(str(text).split()), quote=True).replace(":", "&#58;")


def lines(text):
    """The same, with its line breaks."""
    return "<br>".join(safe(line) for line in text.splitlines() if line.strip())


def icon(key):
    return (f'<svg aria-hidden="true" width="21" height="21" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            f'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="{ICONS[key]}"></path></svg>')


def heading(level, text):
    """Not <h2>, because Streamlit gives those an id made of their words."""
    return f'<div class="cg-h{level}" role="heading" aria-level="{level}">{text}</div>'


def how_many(count):
    return f"{count} paragraph{'' if count == 1 else 's'}"


# ---------- the first screen

FIRST_TOP = (
    f'<div class="cg-head"><div class="cg-in"><div class="cg-top"><div class="cg-logo">{LOGO}<span>ClauseGuard</span></div>'
    f'<div class="cg-not">Not legal advice</div></div>'
    f'{heading(1, "See what could cost you before you sign or click Accept")}'
    '<p class="cg-lead">Use it for a lease, terms and conditions, a job contract, an insurance policy or another contract. '
    'ClauseGuard reads every paragraph and shows what you could lose, pay or give up.</p></div></div>')
BEFORE_YOU_START = (
    f'<div class="cg-before">{heading(2, "Before you start")}'
    '<p>This is an early version. It still warns too often, and an explanation can leave out an exception. Always read the '
    'original words.</p>'
    '<p>Remove names, addresses and account numbers. The text is sent to outside AI providers.</p>'
    '<p>Do not use client documents.</p>'
    '<p>AI can miss things or get them wrong. This shows what a clause could cost, not whether it is legal in your '
    'state.</p><p>This is an educational AI engineering project.</p></div>')


# ---------- the dark panel

def panel(report, name):
    """All of it above the two buttons."""
    rows = "".join(f'<div class="cg-group">{icon(key)}<span>{words}</span><b>{count}</b></div>'
                   for key, words, count in report.groups)
    big = f'<div class="cg-big{"" if report.first else " cg-none"}">{report.big}</div>' if report.big else ""
    return (f'<div class="cg-panel"><div class="cg-logo">{LOGO}<span>ClauseGuard</span></div>'
            f'<div>{heading(1, safe(report.kind.capitalize()))}<p class="cg-for">Read for {safe(report.person)}</p>'
            f'<p class="cg-name" title="{safe(name)}">{safe(name)}</p></div>'
            + (f'<div class="cg-alert" role="note"><b>{safe(report.top_line)}</b></div>' if report.top_line else "")
            + f'<div>{big}<p class="cg-under">{report.big_line}</p></div>'
            + (f'<div>{rows}</div>' if rows else "") + '</div>')


def panel_end(elapsed):
    return f'<div class="cg-panel-end"><p>Not legal advice</p><p>Analyzed in {elapsed:.1f}s</p></div>'


# ---------- the box with the meanings, and the map

def _meanings(report):
    """What the flags mean, with the colours of the map. Not in a lease."""
    rows = "".join(f'<p><i class="cg-{level}" aria-hidden="true"></i><span><b>{report.words.levels[level]}</b> {line}</span></p>'
                   for level, line in report.words.meanings.items())
    return f'<div class="cg-white cg-meanings">{heading(2, MEANINGS_TITLE)}{rows}</div>' if rows else ""


def _map(report):
    boxes = "".join(
        f'<a class="cg-box cg-{report.levels[r.id]} s-{n}" href="#p-{n}" '
        f'title="Paragraph {safe(report.numbers[r.id])}: {report.words.levels[report.levels[r.id]]}" '
        f'aria-label="Paragraph {safe(report.numbers[r.id])}, {report.words.levels[report.levels[r.id]].lower()}">'
        f'{safe(report.numbers[r.id])}</a>' for n, r in enumerate(report.ratings))
    legend = "".join(f'<span><i class="cg-{level}" aria-hidden="true"></i>{count} {report.words.levels[level].lower()}</span>'
                     for level, count in report.counts)
    small = " cg-many" if len(report.ratings) > MANY else ""
    if small and max(len(report.numbers[r.id]) for r in report.ratings) > 5:  # like 12.4(a)
        small += " cg-wide"
    return (f'<div class="cg-white cg-map"><div class="cg-map-top">'
            f'{heading(2, report.words.map_title)}<div class="cg-legend">{legend}</div>'
            f'</div><div class="cg-boxes{small}">{boxes}</div></div>')


# ---------- the findings

def _group_of(report, rating):
    return next(key for key, (_, harms) in GROUPS.items() if rating.harm in harms)


def _card(report, n, rating, short=False):
    """One finding. It is a link to its clause. Below it, not in a lease, are the original words after a click."""
    place, title = report.place(rating), report.titles[rating.id]
    if report.words.levels.get("also"):
        under = f"{report.words.headings[rating.harm]}, {safe(place)}"
    else:  # in a lease the harm is the heading above it
        under = safe(place[:1].upper() + place[1:]) + ("" if place == title else f", {safe(title)}")
    under = f'<span class="cg-sub">{under}</span>'
    instead = report.not_explained(rating, "" if place == title else f" in {place}")
    if instead:  # it says the harm and the place already
        under = ""
    card = (f'<a class="cg-card{" cg-short" if short else ""} s-{n}" href="#p-{n}">'
            f'<span class="cg-icon">{icon(_group_of(report, rating))}</span><span class="cg-text">'
            f'<span class="cg-reason">{safe(instead or reason_of(rating))}</span>{under}</span></a>')
    if not report.words.levels.get("also"):
        return card
    return f'<div class="cg-item">{card}{_original(report, rating, is_open=bool(instead))}</div>'


def _original(report, rating, is_open):
    """The words of the agreement. Open from the start when there is no explanation to read."""
    return (f'<details class="cg-original"{" open" if is_open else ""}><summary>{SHOW_THE_WORDS}</summary><div class="cg-quote">'
            f'<p class="cg-from">{report.words.source}</p><p>{lines(rating.text)}</p></div></details>')


def _plain_card(report, n, rating):
    """For what is not concerning, or not checked: where it is, its title, and the reason if there is one."""
    place, title = report.place(rating), report.titles[rating.id]
    name = safe(title) if place == title else f"{safe(report.numbers[rating.id])}&ensp;{safe(title)}"
    more = f"{report.words.levels[report.levels[rating.id]]}"
    more += f". {safe(reason_of(rating))}" if rating.label else ""
    return (f'<a class="cg-card cg-short cg-plain s-{n}" href="#p-{n}"><span class="cg-text"><span class="cg-reason">{name}</span>'
            f'<span class="cg-sub">{more}</span></span></a>')


def _fold(title, line, cards, is_open=False, under=""):
    """under: a line that is there before the click too."""
    under = f'<span class="cg-under">{under}</span>' if under else ""
    return (f'<details class="cg-fold"{" open" if is_open else ""}><summary>{title}{under}</summary><p class="cg-line">{line}</p>'
            f'<div class="cg-cards">{cards}</div></details>')


def _findings(report, places):
    out = []
    if report.first:
        out.append(f"{heading(2, report.words.worst_first)}<p>{READ_THE_WORDS}</p>")
    elif report.big and not report.also:
        out.append(heading(2, "What we found") + f'<div class="cg-white cg-nothing">{NOTHING_FOUND}</div>')
    for head, group in report.worst_first:
        cards = [_card(report, places[r.id], r) for r in group]
        most = MOST if report.words.meanings else len(cards)  # a lease shows all of them
        out.append((heading(3, head) if head else "") + f'<div class="cg-cards">{"".join(cards[:most])}</div>')
        if cards[most:]:
            out.append(f'<details class="cg-more-cards"><summary>Show {len(cards) - most} more</summary>'
                       f'<div class="cg-cards">{"".join(cards[most:])}</div></details>')
    if report.also:
        out.append(_fold(f"{report.words.levels['also']}: {how_many(len(report.also))}", ALSO_LINE,
                         "".join(_card(report, places[r.id], r, short=True) for r in report.also), is_open=not report.first,
                         under=READ_THESE_TOO))
    if report.not_checked:
        cards = "".join(_plain_card(report, places[r.id], r) for r in report.not_checked)
        # folded, because the message above the map already has all their numbers
        out.append(_fold(f"{NOT_CHECKED}: {how_many(len(report.not_checked))}", NOT_CHECKED_LINE, cards))
    if report.rest:
        out.append(_fold(f"{REST}: {how_many(len(report.rest))}", report.rest_line,
                         "".join(_plain_card(report, places[r.id], r) for r in report.rest)))
    notes = "".join(f"<p><b>{n.head}</b> {safe(n.body)}</p>" for n in report.notices if n.kind == "info")
    out.append(f'<div class="cg-notes">{notes}</div>')
    return f'<div class="cg-findings">{"".join(out)}</div>'


# ---------- the agreement

def cut(text):
    """(what is shown, what opens after a click). Together they are the whole text."""
    if len(text) <= LONG:
        return text, ""
    space = [m.start() for m in re.finditer(r"\s", text[:SHOWN])]
    # one "word" can be a whole line of underscores
    at = space[-1] if space and space[-1] > SHOWN // 2 else SHOWN
    return text[:at], text[at:]


def _without_its_number(text, number):
    """The number stands beside the text already. Only when the text starts with just that
    number, so "2 cats" keeps its 2."""
    end = r"[.):]*" if "." in number else r"[.):]+"
    return re.sub(rf"^{re.escape(number)}{end}\s+(?=\S)", "", text)


def _clause(report, n, rating):
    level = report.levels[rating.id]
    start, rest = cut(_without_its_number(rating.text.strip(), report.numbers[rating.id]))
    more = (f'<details class="cg-more"><summary>Show the rest of this paragraph</summary><p>{lines(rest)}</p></details>'
            if rest else "")
    why = ""
    if level == "unchecked":
        why = "<b>Not checked.</b> Read this one yourself."
    elif level != "neutral":
        why = f"<b>{report.words.levels[level]}.</b> {safe(reason_of(rating))}"
    return (f'<div class="cg-para cg-{level}" id="p-{n}"><span class="cg-num">{safe(report.numbers[rating.id])}</span>'
            f'<div class="cg-words"><p>{lines(start)}</p>{more}{f"""<p class="cg-why">{why}</p>""" if why else ""}</div></div>')


def _selected(report, places):
    """The clause that was clicked, its box and its card. Before any click, the first one to watch out for."""
    def look(when, n):
        return (f"{when} .cg-card.s-{n}{{background:#0f2240;color:#fff;box-shadow:0 14px 30px rgba(15,34,64,.32)}}"
                f"{when} .cg-card.s-{n} .cg-sub{{color:#c3d1e6}}"
                f"{when} .cg-card.s-{n} .cg-icon{{background:#c9500f;color:#fff}}"
                f"{when} .cg-box.s-{n}{{box-shadow:0 0 0 2px #fff,0 0 0 5px #0f2240;z-index:1}}"
                f"{when} #p-{n}{{box-shadow:0 0 0 2px #0f2240,0 8px 20px rgba(15,34,64,.2)}}")

    rules = "".join(look(f"body:has(#p-{n}:target)", n) for n in range(len(report.ratings)))
    if report.first:
        rules += look("body:not(:has(.cg-para:target))", places[report.first[0].id])
    return f"<style>{rules}</style>"


def main(report):
    """Everything beside the dark panel."""
    places = {r.id: n for n, r in enumerate(report.ratings)}
    top = [f'<div class="cg-alert cg-{n.kind}" role="note"><b>{n.head}</b> {safe(n.body)}</div>'
            for n in report.notices if n.kind != "info"]
    clauses = "".join(_clause(report, n, r) for n, r in enumerate(report.ratings))
    end = "".join(f"<p>{line}</p>" for line in report.end_notes)
    return (f'<div class="cg-main">{_selected(report, places)}{"".join(top)}{_meanings(report)}{_map(report)}'
            f'<div class="cg-two">{_findings(report, places)}<div class="cg-agreement">'
            f'{heading(2, f"In the {report.words.thing}")}<div class="cg-paper">{clauses}</div></div></div>'
            f'<div class="cg-end">{end}</div></div>')
