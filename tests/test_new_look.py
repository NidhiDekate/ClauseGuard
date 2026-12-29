# The report screen of design F: the big number and its four counts, the two levels, the
# map, and the links between a finding and its clause. And that text from a document or
# from the AI can never become HTML.
#
# How it looks can only be seen in a browser. This checks what is on it.
#
# Models are faked, see test_failures.py. No network, no cost.
# Run: python -m pytest tests/test_new_look.py

import json
import re
from html.parser import HTMLParser

import pytest

from long_agreement import long_agreement, long_rows
from test_any_agreement import TERMS, TESTED, UNFINISHED, check, paste
from test_export import downloads, pdf_text, squash  # noqa: F401
from test_failures import (FTC, ROOT, asked, clauses_of, map_of, models, page_html, page_text, rate_limit,  # noqa: F401
                           rows, start, text_of)
from test_not_a_lease import PA
from test_screen import choose, new_review, open_app, upload

import guardrails
import raters
import screen_html
from agreement_splitter import Piece, split_agreement
from document_types import OTHER, TERMS as TERMS_TYPE
from raters import AGREEMENT_HARMS, HARMS, Rating
from report_words import GROUPS, NO_EXPLANATION, NOTHING_FOUND, build_agreement_report, build_report
from splitter import split_lease

BAD = '''<script>alert("x")</script> <img src=x onerror='alert(1)'> "quotes" & 'more' </div><style>*{display:none}</style>'''
KINDS = {"lease": "Lease", "agreement": "Terms and conditions"}


class Reader(HTMLParser):
    """The tags, the ids and the attributes that a browser would find."""

    def __init__(self, markup):
        super().__init__()
        self.tags, self.ids, self.names, self.open = [], [], set(), []
        self.feed(markup)

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        self.names |= {name for name, _ in attrs}
        self.ids += [value for name, value in attrs if name == "id"]
        if tag != "br":
            self.open.append(tag)

    def handle_endtag(self, tag):
        assert self.open.pop() == tag, f"</{tag}> closes something else"


def numbered(count, words="You pay $5 for this, and you can not get it back."):
    return "\n\n".join(f"{n}. RULE {n}. {words}" for n in range(1, count + 1))


def rated(count, label="neutral", harm=None, first=None, text="Some text.", reason="A plain reason."):
    pieces = [Piece(f"piece {n}", f"{n}. {text}", str(n)) for n in range(1, count + 1)]
    return [Rating(p.id, p.text, label, harm, ("other",), reason, first=first) for p in pieces], pieces


def screen(report, name="Pasted text"):
    return screen_html.panel(report, name) + screen_html.main(report)


def agreement(ratings, pieces, kind=TERMS_TYPE, **more):
    return build_agreement_report(ratings, pieces, kind, **more)


# --- nothing from a document or from the AI becomes html ---

@pytest.mark.parametrize("label", ["concerning", "neutral", "favorable"])
@pytest.mark.parametrize("kind", KINDS)
def test_a_clause_and_a_reason_with_a_script_and_quotes(models, kind, label):  # noqa: F811
    models.reply = lambda node, provider, text: rows(text, label=label, reason=BAD, harm="right") if node == "rater" else None
    app = check(numbered(3, words=BAD), KINDS[kind])
    markup = page_html(app)
    assert "<script" not in markup and "<img" not in markup and "*{display" not in re.sub(r"\*\{display&", "", markup)
    page = Reader(markup)
    assert page.open == [], "every tag is closed, so no text closed one of ours"
    assert not {"onerror", "src"} & page.names and "script" not in page.tags
    assert page.tags.count("style") == 1
    # and all of it can still be read
    for _, _, _, text in clauses_of(app):
        assert squash(BAD) in squash(text)
    assert page_text(app).count(BAD) >= 6


def test_a_title_a_name_and_a_heading_with_a_script():
    ratings, pieces = rated(2, "concerning", "right")
    pieces = [p._replace(heading=BAD, number=BAD if n else p.number) for n, p in enumerate(pieces)]
    ratings.append(Rating("piece 3", "x", None))
    pieces.append(Piece("piece 3", "x", "", BAD))
    report = agreement(ratings, pieces, left_out=[(0, BAD)])
    page = Reader(screen(report, name=f'{BAD}.txt'))
    assert page.open == [] and not {"onerror", "src"} & page.names and "script" not in page.tags


def test_words_that_streamlit_changes_stay_as_they_are():
    """Streamlit reads :material/home: as an icon, also inside html. And an empty line ends the html."""
    assert ":" not in screen_html.safe(":material/home: :red[x] :smile:")
    ratings, pieces = rated(1, "concerning", "right", text="one\n\n\ntwo\r\n\r\nthree\u2028\u2028four", reason="a\n\nb")
    report = agreement(ratings, pieces, left_out=[(0, "a\n\nb")])
    assert "\n\n" not in screen(report) and screen_html.lines("one\n\n\ntwo\r\n\r\nthree") == "one<br>two<br>three"


def test_the_ids_are_only_numbers(models):  # noqa: F811
    app = check(TERMS)
    ids = Reader(page_html(app)).ids
    assert ids == [f"p-{n}" for n in range(15)]


# --- the big number and the counts ---

def test_every_harm_is_in_exactly_one_count():
    grouped = [harm for _, harms in GROUPS.values() for harm in harms]
    assert sorted(grouped, key=str) == sorted({*HARMS, *AGREEMENT_HARMS, None}, key=str)
    assert set(screen_html.ICONS) == set(GROUPS)
    assert {key: harms for key, (_, harms) in GROUPS.items()} == {
        "lose": ("home", "essential"), "pay": ("open_cost", "fixed_cost"), "give_up": ("right",),
        "alone": ("landlord_alone", "they_decide"), "other": (None,)}


@pytest.mark.parametrize("picked", [1, 5, 12])
@pytest.mark.parametrize("kind", KINDS)
def test_the_counts_add_up_to_the_big_number(kind, picked):
    harms = [*(HARMS if kind == "lease" else AGREEMENT_HARMS), None]
    ratings, pieces = rated(40, "neutral")
    ratings = [r._replace(label="concerning", harm=harms[n % 6], first=n < picked) if n < 30 else r for n, r in enumerate(ratings)]
    report = build_report(ratings, "x") if kind == "lease" else agreement(ratings, pieces)
    assert int(report.big) == (30 if kind == "lease" else picked) == len(report.first)
    assert sum(n for _, _, n in report.groups) == int(report.big)
    page = text_of(screen_html.panel(report, "x"))
    for _, words, n in report.groups:
        assert f"\n{words}\n{n}" in page


def test_other_is_only_there_when_a_harm_is_not_known():
    ratings, pieces = rated(2, "concerning", "right")
    assert [words for _, words, _ in agreement(ratings, pieces).groups] == [
        "You could lose", "You could pay", "You give up", "They decide alone"]
    ratings[1] = ratings[1]._replace(harm=None)
    assert agreement(ratings, pieces).groups[-1] == ("other", "Other", 1)


# --- the sizes ---

def test_100_paragraphs(models, downloads):  # noqa: F811
    text = "\n\n".join(long_agreement(17).split("\n\n")[:-2])
    pieces = split_agreement(text)
    assert len(pieces) == 100
    models.reply = lambda node, provider, prompt: long_rows(asked(prompt), 100) if node == "rater" else None
    app = check(text, "Terms and conditions")
    assert "\n12\nto read first, 43 more worth knowing. All 100 were checked.\n" in page_text(app)
    boxes = map_of(app)
    assert [number for number, _ in boxes] == [p.number for p in pieces]
    assert [sum(level == name for _, level in boxes) for name in ("Read first", "Worth knowing")] == [12, 43]
    assert "12 read first\n43 worth knowing\n45 no concern found\n0 in your favor\n" in page_text(app)
    assert 'class="cg-boxes cg-many"' in page_html(app), "small boxes"
    clauses = clauses_of(app)
    assert [number for _, _, number, _ in clauses] == [p.number for p in pieces]
    for p, (_, _, _, shown) in zip(pieces, clauses):
        assert squash(p.text)[-80:] in squash(shown)
    for text in (page_text(app), pdf_text(downloads[-1])):
        assert "are concerning" not in text


@pytest.mark.parametrize("kind", KINDS)
def test_nothing_concerning(models, downloads, kind):  # noqa: F811
    models.reply = lambda node, provider, text: rows(text, label="neutral", harm=None, reason="Fine.") if node == "rater" else None
    app = check(numbered(5), KINDS[kind])
    for text in (squash(page_text(app)), pdf_text(downloads[-1])):
        assert {"lease": "0 paragraphs to read before signing.", "agreement": "0 to read first, 0 more worth knowing."}[kind] in text
        assert f"All 5 were checked. {NOTHING_FOUND}" in text
        assert "You could lose" not in text, "no row of zeros"
    assert NOTHING_FOUND.startswith("Nothing concerning was found. The AI can miss things")
    assert 'class="cg-big cg-none"' in page_html(app), "not the orange of a finding"
    assert "body:not(" not in page_html(app), "no finding to select"


@pytest.mark.parametrize("label", ["concerning", "neutral", None])
@pytest.mark.parametrize("kind", KINDS)
def test_one_paragraph(models, downloads, kind, label):  # noqa: F811
    models.reply = lambda node, provider, text: (
        "I do not know." if label is None else rows(text, label=label, harm="right" if label == "concerning" else None)
    ) if node == "rater" else None
    app = check("You pay all of our costs, whatever they are, and also when you did nothing wrong.", KINDS[kind])
    assert len(map_of(app)) == len(clauses_of(app)) == 1
    one, none = {"lease": ("1 paragraph to read before", "0 paragraphs to read before"),
                 "agreement": ("1 to read first, 0 more", "0 to read first, 0 more")}[kind]
    expected = {"concerning": one, "neutral": none, None: "The only paragraph could not be checked."}
    for text in (squash(page_text(app)), pdf_text(downloads[-1])):
        assert expected[label] in text and "All 1" not in text


@pytest.mark.parametrize("kind", KINDS)
def test_some_not_checked(models, downloads, kind):  # noqa: F811
    skipped = {"lease": {"2": None, "4": None}, "agreement": {"piece 2": None, "piece 4": None}}[kind]
    models.reply = lambda node, provider, text: rows(text, skipped, harm="right") if node == "rater" else None
    app = check(numbered(5), KINDS[kind])
    for text in (squash(page_text(app)), pdf_text(downloads[-1])):
        assert "3 of 5 were checked." in text and "All 5" not in text
        assert "Not checked. Read these yourself: 2, 4." in text
    assert [level for _, level in map_of(app)][1::2] == ["Not checked"] * 2
    assert page_html(app).count('class="cg-box cg-unchecked') == 2
    css = (ROOT / "src/look.css").read_text(encoding="utf-8")
    assert re.search(r"\.cg-map \.cg-unchecked \{[^}]*repeating-linear-gradient[^}]*dashed", css), "stripes and a broken line, not only a colour"


@pytest.mark.parametrize("kind", KINDS)
def test_nothing_checked(models, downloads, kind):  # noqa: F811
    models.reply = lambda node, provider, text: RuntimeError("down")
    app = check(numbered(5), KINDS[kind])
    for text in (squash(page_text(app)), pdf_text(downloads[-1])):
        assert "None of the 5 paragraphs could be checked." in text and "Nothing was checked." in text
        assert "to read first" not in text and "to read before signing" not in text and NOTHING_FOUND not in text
    assert "cg-big" not in page_html(app), "a 0 would say that there is nothing to read"
    assert len(clauses_of(app)) == 5


@pytest.mark.parametrize("kind", KINDS)
def test_the_line_about_the_original_words_is_right_under_the_heading(models, downloads, kind):  # noqa: F811
    app = check(numbered(5), KINDS[kind])
    line, heading = "Read the original words too. An explanation can leave out an exception.", {
        "lease": "Worst first", "agreement": "Read these first"}[kind]
    assert f">{heading}</div><p>{line}</p>" in page_html(app)
    assert f"{heading} {line}" in pdf_text(downloads[-1])
    assert page_text(app).count(line) == pdf_text(downloads[-1]).count(line) == 1


@pytest.mark.parametrize("kind", KINDS)
def test_without_a_finding_there_is_no_line_about_it(models, downloads, kind):  # noqa: F811
    models.reply = lambda node, provider, text: rows(text, label="neutral", harm=None) if node == "rater" else None
    app = check(numbered(5), KINDS[kind])
    assert "Read the original words too" not in page_text(app) + pdf_text(downloads[-1])


def test_more_than_12_concerning(models, downloads):  # noqa: F811
    """12 big cards, and the others are short and folded. Nothing is lost."""
    models.reply = lambda node, provider, text: rows(text, harm="right", first=True) if node == "rater" else None
    app = check(numbered(20))
    markup = page_html(app)
    big = markup[:markup.index('<details class="cg-fold">')]
    assert big.count('<a class="cg-card s-') == 12
    [fold] = re.findall(r'<details class="cg-fold"><summary>Worth knowing: 8 paragraphs</summary>.*?<div class="cg-notes">', markup)
    assert fold.count('<a class="cg-card cg-short s-') == 8
    assert [level for _, level in map_of(app)].count("Worth knowing") == 8
    assert "12 read first\n8 worth knowing\n" in page_text(app)
    assert "12 read first 8 worth knowing" in pdf_text(downloads[-1])


def test_a_lease_has_no_second_level(models, downloads):  # noqa: F811
    models.reply = lambda node, provider, text: rows(text)
    app = check(PA)
    assert {level for _, level in map_of(app)} == {"Concerning"} and len(map_of(app)) == 51
    assert page_html(app).count('<a class="cg-card s-') == 51
    assert squash(page_text(app)).count("51 paragraphs to read before signing. All 51 were checked.") == 1
    for text in (page_text(app), pdf_text(downloads[-1])):
        assert "worth knowing" not in text.lower()


LONG_TITLE = " ".join(["A very long heading about everything you owe us"] * 7)[:300]


def test_a_title_of_300_letters(models, downloads):  # noqa: F811
    assert len(LONG_TITLE) == 300
    ratings, pieces = rated(3, "concerning", "right")
    pieces = [p._replace(heading=LONG_TITLE) for p in pieces]
    report = agreement([ratings[0], ratings[1]._replace(label="neutral", harm=None), ratings[2]._replace(label=None)], pieces)
    assert LONG_TITLE in text_of(screen(report))
    import report_pdf
    assert LONG_TITLE in pdf_text({"data": report_pdf.make_pdf("x", "today", 1.0, report)})
    # and the name of a file
    name = "n" * 296 + ".txt"
    app = start(upload(choose(open_app(), "Upload file"), numbered(3).encode(), name))
    assert not app.exception and name in page_text(app)
    assert name in pdf_text(downloads[-1]).replace(" ", "")


# --- the explanation and the original words ---

def original_words(markup):
    """[(is it open, its words)] below each card."""
    return [(bool(is_open), text_of(words)) for is_open, words in re.findall(
        r'<details class="cg-original"( open)?><summary>Show the original words</summary>(.*?)</details>', markup)]


def test_the_original_words_are_hidden_and_open_without_an_explanation():
    ratings, pieces = rated(4, "concerning", "right", first=True, text="WE MAY <b>END</b> IT.\nAnd keep $5.")
    ratings[1] = ratings[1]._replace(reason=NO_EXPLANATION)
    ratings[2:] = [r._replace(first=False) for r in ratings[2:]]
    ratings[3] = ratings[3]._replace(reason=NO_EXPLANATION)
    report = agreement(ratings, pieces)
    markup = screen_html.main(report)
    assert (len(report.first), len(report.also)) == (2, 2)
    assert original_words(markup) == [
        (n in (2, 4), f"From the agreement\n{n}. WE MAY <b>END</b> IT. And keep $5.") for n in range(1, 5)]
    assert "<b>END" not in markup and NO_EXPLANATION in text_of(markup)
    assert not re.search(r"<a [^>]*>(?:(?!</a>).)*<details", markup), "a link inside a link does not work"


def test_bad_original_words_stay_text():
    ratings, pieces = rated(1, "concerning", "right", first=True, text=BAD)
    markup = screen_html.main(agreement(ratings, pieces))
    page = Reader(markup)
    assert page.open == [] and not {"onerror", "src"} & page.names and "script" not in page.tags
    assert original_words(markup) == [(False, f"From the agreement\n1. {BAD}")]


def test_a_lease_has_no_hidden_words():
    ratings, _ = rated(3, "concerning", "right")
    assert "cg-original" not in screen_html.main(build_report(ratings, "x"))


# --- the clause, its box and its card ---

def test_a_box_and_a_card_lead_to_the_same_clause(models):  # noqa: F811
    app = check(TERMS)
    markup, clauses = page_html(app), clauses_of(app)
    boxes = re.findall(r'<a class="cg-box cg-\w+ s-(\d+)" href="#(p-\d+)"[^>]*>(.*?)</a>', markup)
    assert [(int(n), target) for n, target, _ in boxes] == [(n, i) for n, (i, *_) in enumerate(clauses)]
    assert [number for *_, number in boxes] == [number for _, _, number, _ in clauses]
    cards = re.findall(r'<a class="cg-card[^"]* s-(\d+)" href="#p-(\d+)">', markup)
    assert len(cards) == 15 and all(a == b for a, b in cards)
    assert "target=" not in markup, "no new tab"


def test_the_first_finding_is_selected_before_a_click(models):  # noqa: F811
    models.reply = lambda node, provider, text: (
        rows(text, {"piece 9": {"label": "concerning", "harm": "essential"}}, label="concerning", harm="fixed_cost")
        if node == "rater" else None)
    markup = page_html(check(TERMS))
    assert re.search(r'<a class="cg-card s-(\d+)"', markup)[1] == "8"
    assert set(re.findall(r"body:not\(:has\(\.cg-para:target\)\) #p-(\d+)", markup)) == {"8"}
    for n in range(15):
        for part in (f".cg-card.s-{n}", f".cg-box.s-{n}", f"#p-{n}"):
            assert f"body:has(#p-{n}:target) {part}{{" in markup


def test_the_reason_is_next_to_the_words(models):  # noqa: F811
    models.reply = lambda node, provider, text: (
        json.dumps([{**r, "reason": f"Reason for {r['id']}!"} for r in json.loads(rows(text, harm="right"))])
        if node == "rater" else None)
    for n, (_, _, _, text) in enumerate(clauses_of(check(TERMS)), 1):
        assert text.endswith(f"Reason for piece {n}!")


@pytest.mark.parametrize("text", ["word " * 400, "x" * 3000, "_" * 800 + " end", "a\n\n" * 500, "short", "y" * 700])
def test_a_long_paragraph_is_cut_and_nothing_is_lost(text):
    shown, rest = screen_html.cut(text)
    assert shown + rest == text
    assert (rest == "") == (len(text) <= screen_html.LONG)
    ratings, pieces = rated(1, "concerning", "right", text=text)
    markup = screen_html.main(agreement(ratings, pieces))
    assert ("<summary>Show the rest of this paragraph</summary>" in markup) == bool(rest)
    whole = text_of(markup).replace("Show the rest of this paragraph", "")
    assert "".join(text.split()) in "".join(whole.split())


@pytest.mark.parametrize("text, number, shown", [
    ("1.2 You pay.", "1.2", "You pay."), ("3. Our rights", "3", "Our rights"), ("XIV. DEPOSIT", "XIV", "DEPOSIT"),
    ("2 cats are allowed.", "2", "2 cats are allowed."), ("1.25 dollars", "1.2", "1.25 dollars"), ("4.", "4", "4."),
    ("(a) sell it", "1.2(a)", "(a) sell it"), ("I. PARTIES", "I", "PARTIES"), ("I agree", "I", "I agree")])
def test_the_number_is_not_there_twice(text, number, shown):
    assert screen_html._without_its_number(text, number) == shown


# --- a new review ---

def test_a_new_review_is_empty_and_not_a_check(models):  # noqa: F811
    app = check(TERMS, "Terms and conditions")
    calls = len(models.calls)
    app = new_review(app)
    assert not app.exception and not map_of(app) and "saved" not in app.session_state
    assert app.radio[0].value == "Paste text" and app.text_area[0].value == ""
    assert app.selectbox[0].value == "Find out for me" and not app.error
    assert len(models.calls) == calls and guardrails._runs["started"] == 1 and app.session_state["analyses_started"] == 1
    assert map_of(start(paste(FTC, app=app))) and guardrails._runs["started"] == 2


def test_the_page_goes_to_the_top_once_for_each_screen(models):  # noqa: F811
    """A phone would show the report from halfway. But a download must not move the page."""
    def scripts(app):
        return [e for e in app.main if e.type == "html"]

    app = check(TERMS)
    assert len(scripts(app)) == 1
    app = app.download_button[0].click().run()
    assert map_of(app) and not scripts(app)
    app = new_review(app)
    assert len(scripts(app)) == 1 and not scripts(app.run())


# --- the last line ---

@pytest.mark.parametrize("kind", ["terms", "other", "lease"])
def test_the_last_line(kind):
    ratings, pieces = rated(3)
    report = (build_report(ratings, "x") if kind == "lease" else
              agreement(ratings, pieces, kind=TERMS_TYPE if kind == "terms" else OTHER))
    assert report.end_notes == (TESTED if kind == "terms" else UNFINISHED,)
    assert text_of(screen(report)).endswith(report.end_notes[-1])


def test_the_numbers_in_the_last_line_are_from_the_exam():
    exam = json.loads((ROOT / "evaluation/reports/expert_check_exam.json").read_text(encoding="utf-8"))
    [model] = exam["models"].values()
    assert len(exam["documents"]) == 5
    assert sum(d["unfair"] for d in exam["documents"].values()) == sum(d["others"] for d in exam["documents"].values()) == 72
    assert len(model["misses"]) == 7 == 72 - 65
    assert "65 of the 72" in TESTED and "missed 7" in TESTED and "45 of 72 other" in TESTED


def test_nothing_says_that_leases_were_tested():
    for name in ("streamlit_app.py", "src/report_words.py", "src/report_pdf.py", "src/screen_html.py"):
        source = (ROOT / name).read_text(encoding="utf-8")
        assert not re.search(r"tested[^.\n]*\bon leases", source, re.IGNORECASE), name


# --- renter's insurance ---

STORE = """HOLIDAY HOMES TERMS
1. BOOKING. You rent a home from its owner. We are not a party to that, and the premises are not ours.
2. {0}. We can sell you {0}. Your {0} is a contract with the insurer.
3. ENDING. You must vacate the home on the last day. You may not sublet it.
"""


@pytest.mark.parametrize("words", ["renter's insurance", "renter\u2019s insurance", "renters insurance", "Renters Insurance",
                                   "renters' insurance", "renters\u2019 insurance", "RENTER\u2019S\n  INSURANCE"])
def test_renters_insurance_is_not_a_tenant(words):
    text = STORE.format(words)
    assert guardrails.looks_like_a_lease(text), "the other words are there"
    assert not guardrails.is_a_lease(text)


@pytest.mark.parametrize("words", ["renter", "renters", "the renter's home", "renters and insurance"])
def test_a_renter_still_is(words):
    assert guardrails.is_a_lease(STORE.format(words))


def test_terms_with_renters_insurance_are_read_as_terms(models):  # noqa: F811
    app = check(STORE.format("renter's insurance"))
    assert ("type", "openrouter") in models.calls and "Terms and conditions\nRead for the customer" in page_text(app)


@pytest.mark.parametrize("lease", [FTC, PA], ids=["FTC", "PA"])
def test_the_samples_are_still_leases(lease):
    assert guardrails.is_a_lease(lease) and guardrails.is_a_lease(lease + " Tenant must have renter's insurance.")
    assert len(split_lease(lease)) in (15, 51) and raters.HARMS == HARMS
