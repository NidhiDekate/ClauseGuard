# The splitter for agreements that are not leases: no text is lost, two sections
# never share a piece, a heading stays with its text, and every piece knows the
# heading of its section.
#
# No models, no network. The documents are made up.
# Run: python -m pytest tests/test_agreement_splitter.py

import re

import pytest

from test_splitter import BOSTON, FTC, PA, PROSE, ROOT, squash

from agreement_splitter import MOST_CHARS, _title, read_agreement, split_agreement

DOCUMENTS = {p.stem: p.read_text(encoding="utf-8") for p in (ROOT / "tests" / "documents").glob("*.txt")}
SENTENCE = "You pay for the service and we do our best to keep it running every day. "


def pieces(text):
    """Split, and check what must hold for every text."""
    out, left_out = read_agreement(text)
    assert out == split_agreement(text)
    parts = [p.text for p in out]
    for before, words in reversed(left_out):  # not rated, but it is known what and where
        parts.insert(before, words)
    assert squash("".join(parts)) == squash(text), "text was lost, repeated or moved"
    assert all(p.text.strip() for p in out), "an empty piece"
    assert [p.id for p in out] == [f"piece {n}" for n in range(1, len(out) + 1)]
    known = {p.id for p in out}
    assert all(p.parent is None or p.parent in known for p in out)
    assert all(len(p.text) <= MOST_CHARS for p in out)
    return out


def outline(text):
    return [(p.number, p.heading) for p in pieces(text)]


def numbers(text):
    return [p.number for p in pieces(text)]


def find(text, words):
    [piece] = [p for p in pieces(text) if words in p.text]
    return piece


# --- the made-up documents. written down by reading them, not by running the code ---

ACCOUNT, PAYMENT = "YOUR ACCOUNT", "PRICE AND PAYMENT"
EXPECTED = {
    "terms": [
        ("", "STREAMBOX TERMS AND CONDITIONS"), ("1.1", ACCOUNT), ("1.2", ACCOUNT), ("1.2(a)", ACCOUNT),
        ("1.2(b)", ACCOUNT), ("1.2(c)", ACCOUNT), ("1.3", ACCOUNT), ("2.1", PAYMENT), ("2.2", PAYMENT),
        ("2.3", PAYMENT), ("3", "Our responsibility"), ("4", "Changes to these terms"), ("5.1", "DISPUTES"),
        ("5.2", "DISPUTES"), ("", "CONTACT US")],
    "job": [
        ("", "EMPLOYMENT AGREEMENT"), ("A.1", "THE JOB"), ("A.2", "THE JOB"), ("B.1", "PAY"), ("B.2", "PAY"),
        ("B.3", "PAY"), ("C", "ENDING THE JOB"), ("D.1", "AFTER THE JOB"), ("D.2", "AFTER THE JOB"),
        ("E", "GENERAL")],
    "insurance": [("", h) for h in (
        "GADGETSAFE PHONE INSURANCE POLICY", "WHAT IS COVERED", "WHAT IS NOT COVERED", "MAKING A CLAIM",
        "CANCELLING", "COMPLAINTS")],
    "privacy": [("", h) for h in (
        "FitPal Privacy Policy", "What information do we collect?", "How we use your information",
        "Who we share it with", "How long we keep it", "Your choices")],
}


@pytest.mark.parametrize("name", EXPECTED)
def test_the_made_up_documents(name):
    assert outline(DOCUMENTS[name]) == EXPECTED[name]


@pytest.mark.parametrize("name", DOCUMENTS)
def test_windows_line_ends_change_nothing(name):
    text = DOCUMENTS[name]
    assert outline(text.replace("\n", "\r\n")) == outline(text)


def test_a_heading_stays_with_its_text():
    assert find(DOCUMENTS["terms"], "1.1 You must").text.startswith("1. YOUR ACCOUNT\n1.1")
    assert find(DOCUMENTS["job"], "starts on March 2").text.startswith("A. THE JOB\n1. The")
    assert find(DOCUMENTS["privacy"], "to show you ads").text.startswith("How we use your information")


def test_bullets_stay_with_the_line_above_them():
    covered = find(DOCUMENTS["insurance"], "dropped or cracked").text
    assert covered.startswith("WHAT IS COVERED") and covered.endswith("stolen by force")
    not_covered = find(DOCUMENTS["insurance"], "without watching").text  # empty lines between the bullets
    assert "We do not pay if:" in not_covered and not_covered.endswith("show us the receipt")


def test_a_reference_is_not_a_new_section():
    assert "See section\n2.3 for how to pay it." in find(DOCUMENTS["terms"], "a fee of $15").text


def test_a_sub_section_knows_the_piece_that_leads_into_it():
    text = DOCUMENTS["terms"]
    by_id = {p.id: p for p in pieces(text)}
    assert by_id[find(text, "share your password").parent].number == "1.2"
    assert find(text, "The plan costs").parent is None  # section 2 is only a heading


# --- numbered ---

def join(*parts, gap="\n\n"):
    return gap.join(parts)


@pytest.mark.parametrize("style", ["{}. ", "{}) ", "{}: ", "Section {}. ", "Article {} - ", "Clause {}: ", "## {}. ",
                                   "**{}.** ", "{}.0 ", "  {}. ", "{}.\t"])
@pytest.mark.parametrize("gap", ["\n", "\n\n"])
def test_ways_to_number_a_section(style, gap):
    text = join(*[f"{style.format(n)}Part Number {w}. {SENTENCE}" for n, w in enumerate(("One", "Two", "Three"), 1)],
                gap=gap)
    assert numbers(text) == ["1", "2", "3"]


def test_a_number_and_a_heading_with_no_full_stop():
    text = join("1 Definitions\n1.1 " + SENTENCE + "\n1.2 " + SENTENCE, "2 Payment\n" + SENTENCE, "3 Law\n" + SENTENCE)
    assert outline(text) == [("1.1", "Definitions"), ("1.2", "Definitions"), ("2", "Payment"), ("3", "Law")]


def test_a_bare_number_with_letters_right_below():
    text = join(*[f"{n} {h}\na) {SENTENCE}\nb) {SENTENCE}" for n, h in ((1, "Work"), (2, "Fees we ask"), (3, "Law"))])
    assert numbers(text) == ["1(a)", "1(b)", "2(a)", "2(b)", "3(a)", "3(b)"]


def test_a_number_alone_on_its_line():
    text = join(*[f"{n}.\n{h}\n{SENTENCE}" for n, h in enumerate(("Payment", "Refunds", "Law"), 1)])
    assert outline(text) == [("1", "Payment"), ("2", "Refunds"), ("3", "Law")]


def test_clauses_that_start_with_a_small_letter():
    text = "1. DUTIES\nThe Employee agrees:\n1.1 to work hard;\n1.2 to be on time; and\n1.3 to be kind.\n2. PAY\n" + SENTENCE
    assert numbers(text) == ["1", "1.1", "1.2", "1.3", "2"]


def test_only_numbers_with_a_dot():
    text = "\n".join(f"{n} {SENTENCE}" for n in ("1.1", "1.2", "1.2.1", "1.2.2", "2.1", "2.2"))
    assert numbers(text) == ["1.1", "1.2", "1.2.1", "1.2.2", "2.1", "2.2"]


def test_three_levels_and_brackets():
    text = ("1. FEES\n1.1 You pay:\n1.1.1 the price; and\n1.1.2 the fees below:\n(a) a late fee; and\n"
            "(b) a card fee.\n1.2 " + SENTENCE + "\n2. LAW\n" + SENTENCE)
    assert numbers(text) == ["1.1", "1.1.1", "1.1.2", "1.1.2(a)", "1.1.2(b)", "1.2", "2"]


@pytest.mark.parametrize("style", ["({}) ", "{}) ", "{}. "])
def test_small_letters_directly_under_a_number(style):
    items = "\n".join(style.format(c) + SENTENCE for c in "abcdefghij")  # i is also a roman number
    text = join("1. RULES. You agree:\n" + items, "2. LAW. " + SENTENCE)
    assert numbers(text) == ["1"] + [f"1({c})" for c in "abcdefghij"] + ["2"]


def test_small_letters_start_again_in_every_section():
    part = "You agree:\n(a) one thing;\n(b) another thing."
    assert numbers(join(*[f"{n}. PART {n}\n{part}" for n in (1, 2, 3)])) == [
        "1", "1(a)", "1(b)", "2", "2(a)", "2(b)", "3", "3(a)", "3(b)"]


def test_a_roman_list_stays_inside_its_section():
    text = "1. RULES\n(a) You may not:\n(i) copy it;\n(ii) sell it.\n(b) You may use it.\n2. LAW\n" + SENTENCE
    assert numbers(text) == ["1(a)", "1(b)", "2"]
    assert "(ii) sell it." in find(text, "You may not:").text


def test_letters_in_brackets_inside_a_sentence_are_not_sections():
    text = join("1. DATA. We keep (a) your name, (b) your age and (c) your city.", "2. LAW. " + SENTENCE)
    assert numbers(text) == ["1", "2"]


def test_a_list_with_its_own_numbers_stays_in_its_section():
    text = join("1. RULES. You may not:\n1. copy it,\n2. sell it,\n3. rent it.", "2. PAY. " + SENTENCE,
                "3. LAW. " + SENTENCE)
    assert numbers(text) == ["1", "2", "3"]


@pytest.mark.parametrize("line", ["30 days is the limit.", "2. That is all we say about June", "12.50 dollars a month."])
def test_a_line_that_happens_to_start_with_a_number(line):
    text = join("1. ONE. " + SENTENCE, "2. TWO. " + SENTENCE, "3. THREE. This is a sentence that goes on\n" + line,
                "4. FOUR. " + SENTENCE)
    assert numbers(text) == ["1", "2", "3", "4"]


def test_a_table_of_contents_does_not_swallow_the_sections():
    names = ["Your Plan", "Payment", "Refunds", "Law", "Contact"]
    contents = "\n".join(f"{n}. {name} ..... {n}" for n, name in enumerate(names, 1))
    text = "CONTENTS\n" + contents + "\n\n" + join(*[f"{n}. {name}\n{SENTENCE * 2}" for n, name in enumerate(names, 1)])
    assert outline(text) == [(str(n), name) for n, name in enumerate(names, 1)]


def test_the_parties_in_brackets_before_the_first_section():
    text = ("SERVICE AGREEMENT\nThis agreement is between:\n(1) Brightline Ltd; and\n(2) Sam Reed.\n\n"
            + join(*[f"{n}. PART {n}. {SENTENCE}" for n in range(1, 5)]))
    assert numbers(text)[-4:] == ["1", "2", "3", "4"]


# --- parts, letters, roman numbers ---

def test_lettered_sections():
    text = join(*[f"{c}. Part {c}\n{SENTENCE}" for c in "ABCD"])
    assert outline(text) == [(c, f"Part {c}") for c in "ABCD"]


def test_roman_sections_with_numbers_inside():
    text = join(*[f"{r}. PART {r}\n1. {SENTENCE}\n2. {SENTENCE}" for r in ("I", "II", "III", "IV")])
    assert numbers(text) == [f"{r}.{n}" for r in ("I", "II", "III", "IV") for n in (1, 2)]


def test_numbers_that_go_on_in_the_next_part():
    text = join("PART A - YOUR COVER", "1. FIRE. " + SENTENCE, "2. WATER. " + SENTENCE, "PART B - YOUR DUTIES",
                "3. LOCKS. " + SENTENCE, "4. CARE. " + SENTENCE)
    assert numbers(text) == ["1", "2", "3", "4"]
    assert find(text, "3. LOCKS").text.startswith("PART B - YOUR DUTIES")


def test_numbers_that_go_on_under_the_next_letter():
    text = join("A. YOUR COVER", "1. FIRE. " + SENTENCE, "2. WATER. " + SENTENCE, "B. YOUR DUTIES",
                "3. LOCKS. " + SENTENCE, "4. CARE. " + SENTENCE)
    assert find(text, "3. LOCKS").text.startswith("B. YOUR DUTIES")
    assert len(pieces(text)) == 4


def test_numbers_that_start_again_under_every_heading():
    text = join(*[f"{h}\n1. {SENTENCE}\n2. {SENTENCE}" for h in ("Your Plan", "Your Money", "Our Rights")])
    assert outline(text) == [(n, h) for h in ("Your Plan", "Your Money", "Our Rights") for n in ("1", "2")]


@pytest.mark.parametrize("counts", [(2, 3, 2), (3, 2, 4), (1, 2, 3), (2, 2), (5, 2), (2, 5)])
@pytest.mark.parametrize("style", ["{}\n", "{}\n\n", "{}\nA short line first.\n"])
def test_lists_of_any_length_under_headings_never_mix(counts, style):
    names = ["Your Loan", "If you pay late", "Ending early"]
    text = "Loan Agreement\n\nThis is a loan.\n\n" + join(*[
        style.format(h) + "\n".join(f"{n}. {SENTENCE}" for n in range(1, count + 1)) for h, count in zip(names, counts)])
    for piece in pieces(text):
        assert sum(h in piece.text for h in names) <= 1
        assert piece.text.count("You pay for") <= 1 or 1 in counts, "two numbers in one piece"
    assert [h for h in dict.fromkeys(h for _, h in outline(text)) if h in names] == names[:len(counts)]


def test_parts_with_small_letters_that_start_again():
    text = join("SECTION I - DEFINITIONS\na. You means the customer.\nb. We means Safe Co.",
                f"SECTION II - LIABILITY\na. {SENTENCE}\nb. {SENTENCE}", f"SECTION III - LAW\n{SENTENCE}")
    assert outline(text) == [("I(a)", "DEFINITIONS"), ("I(b)", "DEFINITIONS"), ("II(a)", "LIABILITY"), ("II(b)", "LIABILITY"),
                             ("III", "LAW")]


def test_a_short_heading_above_a_line_that_starts_small():
    text = join("1. Payment\n" + SENTENCE, "2. Contact\nlegal@zipp.example")
    assert outline(text) == [("1", "Payment"), ("2", "Contact")]


def test_a_title_and_a_date_are_not_a_piece():
    text = join("TERMS OF USE\nLast updated: May 4, 2026", "1. Payment\n" + SENTENCE, "2. Law\n" + SENTENCE)
    assert outline(text) == [("1", "Payment"), ("2", "Law")]


def test_a_schedule_after_the_last_section():
    text = join("1. ONE. " + SENTENCE, "2. TWO. " + SENTENCE, "SCHEDULE 1\n1. " + SENTENCE + "\n2. " + SENTENCE)
    assert find(text, "SCHEDULE 1").text.startswith("SCHEDULE 1") and len(pieces(text)) == 4


# --- headings with no numbers ---

HEADINGS = {
    "capitals": ("YOUR PLAN", "YOUR MONEY", "OUR RIGHTS"),
    "title": ("Your Plan", "Your Money", "Our Rights"),
    "sentence": ("How we use your data", "Cancelling your plan", "When we may close your account"),
    "question": ("What do you pay?", "Can I get my money back?", "Who are we?"),
    "colon": ("Your plan:", "Your money:", "Our rights:"),
    "markdown": ("## Your plan", "## Your money", "## Our rights"),
    "bold": ("**Your plan**", "**Your money**", "**Our rights**"),
}


@pytest.mark.parametrize("style", HEADINGS)
@pytest.mark.parametrize("gap", ["\n", "\n\n"], ids=["tight", "empty line"])
def test_headings_with_no_numbers(style, gap):
    text = join(*[f"{h}{gap}{SENTENCE * 2}{gap}{SENTENCE}" for h in HEADINGS[style]])
    found = outline(text)
    assert [h for _, h in found] == [h.strip("#* :") for h in HEADINGS[style]]


def test_a_numbered_list_under_one_heading():
    text = join("Your Plan\n" + SENTENCE, "Your Duties\nYou must:\n1. pay\n2. be kind\n3. say sorry",
                "Our Rights\n" + SENTENCE, "The Law\n" + SENTENCE)
    headings = [h for _, h in outline(text)]
    assert headings == sorted(headings, key=["Your Plan", "Your Duties", "Our Rights", "The Law"].index)
    assert set(headings) == {"Your Plan", "Your Duties", "Our Rights", "The Law"}


def test_headings_inside_a_numbered_section():
    text = join("1. COVER", "What is covered\n" + SENTENCE, "What is not covered\n" + SENTENCE,
                "2. CLAIMS", "How to claim\n" + SENTENCE, "When we refuse\n" + SENTENCE)
    assert [h for _, h in outline(text)] == ["What is covered", "What is not covered", "How to claim", "When we refuse"]
    assert numbers(text) == ["1", "1", "2", "2"]


def test_a_list_that_lost_its_bullets_stays_where_it_is():
    text = join("What We Collect\nWe collect:\nName\nEmail Address\nPhone Number\nDate Of Birth",
                "How We Use It\n" + SENTENCE)
    assert [h for _, h in outline(text)] == ["What We Collect", "How We Use It"]
    assert "Date Of Birth" in find(text, "We collect:").text


def test_capitals_in_running_text_are_not_a_heading():
    text = join("LIABILITY", "EXCEPT WHERE THE LAW SAYS SOMETHING ELSE, WE ARE NOT\nRESPONSIBLE FOR ANY LOSS OF ANY KIND THAT\n"
                             "YOU HAVE. " + SENTENCE, "LAW\n" + SENTENCE)
    assert [h for _, h in outline(text)] == ["LIABILITY", "LAW"]


# --- lines that are never a title ---

CONTACT = ["1-800-555-0142", "(408) 555-0100", "+44 20 7946 0958", "Call 800.555.0142", "Legal@Zipp.example", "Write To help@zipp.example",
           "https://zipp.example/legal", "www.zipp.example", "Zipp.com/legal", "Zipp.example/Terms", "1 Example Loop", "One Example Park Way",
           "12 Long Example Street", "Springfield, CA 95014", "P.O. Box 123", "PO Box 9", "Suite 400", "London SW1A 1AA",
           "Zipp Services Pte. Ltd.", "Zipp Inc."]


@pytest.mark.parametrize("line", CONTACT)
@pytest.mark.parametrize("upper", [False, True], ids=["as is", "capitals"])
def test_a_contact_line_is_never_a_title(line, upper):
    line = line.upper() if upper else line
    text = join("Your Plan\n\n" + SENTENCE * 2, f"{line}\n\n{SENTENCE * 2}", "Our Rights\n\n" + SENTENCE * 2)
    assert set(h for _, h in outline(text)) == {"Your Plan", "Our Rights"}
    assert _title(line, "") is None


def test_a_contact_block_stays_with_its_section():
    text = join("Payment\n" + SENTENCE, "Contact Us\n\nZipp Services Pte. Ltd.\n12 Example Street\nSpringfield, CA 95014\n\n"
                                       "1-800-555-0142\n\nhelp@zipp.example", "Our Rights\n" + SENTENCE)
    assert [h for _, h in outline(text)] == ["Payment", "Contact Us", "Our Rights"]


ADDRESS = ["Zipp Inc.", "Attn: Copyright Agent", "One Example Park Way", "MS: 1IPL", "Springfield, CA 95014"]


@pytest.mark.parametrize("line", ["MS: 1IPL", "MS: 169-3IPL", "M/S 12-B", "Attn: Copyright Agent", "ATTN: LEGAL", "Attn Legal Department",
                                  "Attention: Copyright Agent", "c/o Zipp Media", "Mail Stop 4"])
def test_a_line_that_only_an_address_has_is_never_a_title(line):
    """Also with an empty line around it, as in text that was copied from a web page."""
    text = join("Your Plan\n\n" + SENTENCE * 2, f"Zipp Inc.\n\n{line}\n\n{SENTENCE * 2}", "Our Rights\n\n" + SENTENCE * 2)
    assert set(h for _, h in outline(text)) == {"Your Plan", "Our Rights"}


@pytest.mark.parametrize("block", [
    ADDRESS, ADDRESS[1:], [ADDRESS[0], "Legal Department", *ADDRESS[2:]], ["Copyright Agent", *ADDRESS[2:]],
    ["Copyright Agent", "Zipp, Inc.", "12 Example Street", "Springfield, CA 95014"], ["Zipp Media Group", "Example House", "2 Example Loop"],
    ["COPYRIGHT AGENT", "ZIPP MEDIA", "P.O. Box 12"], [*ADDRESS, "United States"][1:-1]])
def test_no_line_of_an_address_is_a_title(block):
    text = join("Your Plan\n\n" + SENTENCE * 2, "Copyright\n\nSend your claim to this address.\n\n" + "\n".join(block), "Our Rights\n\n" + SENTENCE * 2)
    assert [h for _, h in outline(text)] == ["Your Plan", "Copyright", "Our Rights"]


@pytest.mark.parametrize("title", ["Contact Us", "NOTICES", "Our Address", "How To Reach Us"])
def test_the_title_right_above_an_address_stays(title):
    text = join("Your Plan\n\n" + SENTENCE * 2, title + "\n" + "\n".join(ADDRESS), "Our Rights\n\n" + SENTENCE * 2)
    assert [h for _, h in outline(text)] == ["Your Plan", title, "Our Rights"]


def test_a_house_number_is_not_the_number_of_a_section():
    text = join("1. PLAN\n" + SENTENCE, "Zipp Media\n2 Example Loop\nSpringfield, CA 95014", "2. RIGHTS\n" + SENTENCE, "3. LAW\n" + SENTENCE)
    assert [h for _, h in outline(text)] == ["PLAN", "RIGHTS", "LAW"]


@pytest.mark.parametrize("title", ["Our 3 Promises", "Attention To Detail", "MS Office Users", "ATTENTION: READ THIS FIRST", "Right of Way", "Payment 100", "The 7 Day Trial", "Your Way", "Place of Work",
                                   "Terms for U.S. Customers", "Customers in the U.S.", "Road Rules"])
def test_these_are_still_titles(title):
    assert _title(title, SENTENCE)


# --- a short form with full stops does not end anything ---

@pytest.mark.parametrize("name", ["Sales in the U.S. and Canada", "U.S. Customers", "Customers in the U.S."])
@pytest.mark.parametrize("style", ["{n}. {h}\n{s}", "{n}. {h}\n\n{s}", "{h}\n\n{s}"])
def test_a_title_with_us_is_whole(name, style):
    text = join(*[style.format(n=n, h=h, s=SENTENCE) for n, h in enumerate(("Your Plan", name, "The Law"), 1)])
    assert [h for _, h in outline(text)] == ["Your Plan", name, "The Law"]


def test_a_title_on_the_line_of_its_text_is_whole_too():
    text = join("1. PLAN. " + SENTENCE, "2. U.S. Export Rules. " + SENTENCE, "3. Zipp Pte. Ltd. Services. " + SENTENCE)
    assert [h for _, h in outline(text)] == ["PLAN", "U.S. Export Rules", "Zipp Pte. Ltd. Services"]


def test_a_company_name_does_not_make_the_next_line_a_title():
    text = join("Your Plan\n" + SENTENCE, "Who We Are\nThe service is sold to you by Zipp Services Pte. Ltd.\nZipp Media Group\nand "
                                         "all of its partners.", "The Law\n" + SENTENCE)
    assert [h for _, h in outline(text)] == ["Your Plan", "Who We Are", "The Law"]


def test_a_section_in_capitals_right_below_us_is_still_a_section():
    text = "YOUR PLAN\n" + SENTENCE + "\nIt is governed by the law of the U.S.\nREFUNDS\n" + SENTENCE + "\nTHE LAW\n" + SENTENCE
    assert [h for _, h in outline(text)] == ["YOUR PLAN", "REFUNDS", "THE LAW"]


@pytest.mark.parametrize("short", ["U.S. Customers", "Pte. Ltd. Services", "Ltd. Company"])
def test_a_long_text_is_not_cut_after_a_short_form(short):
    text = f"We do our best to keep it running every day. You pay for all that we sell to the {short} of this service. " * 60
    found = pieces(text)
    assert len(found) > 4 and all(p.text.endswith(("day.", "service.")) for p in found)


# --- what is not a paragraph to rate ---

EULA = "LICENSED APPLICATION END USER LICENSE AGREEMENT"
SECTIONS = ["Your Plan", "Payment Methods", "Refunds", "Our Rights", "The Law"]


def left_out(text):
    pieces(text)
    return [words for _, words in read_agreement(text).left_out]


@pytest.mark.parametrize("head", ["", "CONTENTS\n", "Table of Contents\n\n", "**Contents:**\n"])
@pytest.mark.parametrize("entry", ["{t}", "{l}. {t}", "- {t}", "{t} ........ {n}", "{l}. {t}\t{n}"])
@pytest.mark.parametrize("gap", ["\n", "\n\n"], ids=["tight", "empty line"])
@pytest.mark.parametrize("section", ["{l}. {u}\n\n{s}", "{t}\n\n{s}"])
def test_a_table_of_contents_is_not_rated(head, entry, gap, section):
    def lines(style, between):
        return between.join(style.format(l="ABCDE"[n], n=n + 1, t=t, u=t.upper(), s=SENTENCE * 2) for n, t in enumerate(SECTIONS))
    opening = "ZIPP TERMS\n\nThese terms are an agreement between you and Zipp, and you accept them by using the service."
    text = join(opening, head + lines(entry, gap), lines(section, "\n\n"))
    found = pieces(text)
    assert found[0].text == opening
    assert [p.heading.lower() for p in found[1:]] == [t.lower() for t in SECTIONS]
    assert len(left_out(text)) == 1


CHAPTERS = {"A": ("INTRODUCTION TO OUR SERVICES", []), "B": ("USING OUR SERVICES", ["PAYMENTS, TAXES, AND REFUNDS", "FAMILY SHARING"]),
            "C": ("YOUR CONTENT", []), "D": ("ADDITIONAL TERMS", ["MUSIC", EULA]), "E": ("MISCELLANEOUS TERMS", ["DEFINITIONS", "CHANGES"])}


def test_the_shape_of_the_terms_of_a_big_company():
    """Contents, chapters that start with a smaller title, and an agreement inside with points a. to i."""
    parts = ["Zipp Media Terms and Conditions\n\nThese terms are a contract between you and Zipp.",
             "TABLE OF CONTENTS\n\n" + "\n".join(f"{c}. {name}" for c, (name, _) in CHAPTERS.items())]
    expected = [("", "Zipp Media Terms and Conditions")]
    for c, (name, smaller) in CHAPTERS.items():
        parts.append(f"{c}. {name}")
        for title in smaller or [None]:
            parts += [title, SENTENCE * 2] if title else [SENTENCE * 2]
            expected.append((c, title or name))
            if title == EULA:
                parts.append(points("IMPORTANT NOTICE", "{}. "))
                expected += [(f"D({point})", EULA) for point in "abcdefghi"]
    text = join(*parts)
    assert outline(text) == expected
    assert left_out(text) == [parts[1]]
    for c, (name, _) in CHAPTERS.items():
        assert find(text, f"{c}. {name}").number == c


def test_a_long_table_of_contents_is_not_rated():
    names = [f"Rules About Thing Number {n}" for n in range(1, 61)]
    text = "Table of Contents\n" + "\n".join(f"{n}. {t}" for n, t in enumerate(names, 1)) + "\n\n" + join(
        *[f"{n}. {t}\n{SENTENCE}" for n, t in enumerate(names, 1)])
    assert numbers(text) == [str(n) for n in range(1, 61)]


def test_a_list_that_comes_twice_is_not_a_table_of_contents():
    """What the company collects must be rated, also when the same list comes again."""
    items = "\nName\nEmail Address\nPhone Number\nDate Of Birth"
    text = join("What We Collect\nWe collect:" + items, "What We Sell\nWe sell:" + items, "The Law\n" + SENTENCE)
    assert left_out(text) == [] and "Phone Number" in find(text, "We collect:").text


def test_rules_that_come_twice_are_not_a_table_of_contents():
    """A lead-in and its bullets must be rated, also when all of these words come again."""
    rules = "A. Claims\nYou pay us for:\n- Late Claims\n- Lost Cards\n- Legal Costs"
    text = join(rules, "B. FEES\n" + SENTENCE, rules.replace("A.", "C."), "D. LAW\n" + SENTENCE)
    assert left_out(text) == [] and numbers(text) == ["A", "B", "C", "D"]


def test_short_rules_that_come_again_in_another_order_are_rated():
    text = join("Our Promise\nLate Fees\nLegal Costs\nLost Cards", "Lost Cards\n" + SENTENCE, "Legal Costs\n" + SENTENCE,
                "Late Fees\n" + SENTENCE)
    assert left_out(text) == []


@pytest.mark.parametrize("alone", ["4. Schedules", "4. SCHEDULES AND ANNEXES", "4.\nSchedules"])
def test_a_section_title_with_nothing_under_it_is_not_rated(alone):
    text = join("1. ONE. " + SENTENCE, "2. TWO. " + SENTENCE, "3. THREE. " + SENTENCE, alone, "5. FIVE. " + SENTENCE)
    assert numbers(text) == ["1", "2", "3", "5"]
    assert left_out(text) == [alone]


@pytest.mark.parametrize("rule", ["4. No Refunds", "4. All Sales Are Final", "4. You Pay Our Legal Costs", "4. Late Fee $50", "4. Refunds Never Given",
                                  "4. We May Close Your Account", "4. Arbitration Only"])
def test_a_short_rule_that_looks_like_a_title_is_still_rated(rule):
    text = join("1. ONE. " + SENTENCE, "2. TWO. " + SENTENCE, "3. THREE. " + SENTENCE, rule, "5. FIVE. " + SENTENCE)
    assert numbers(text) == ["1", "2", "3", "4", "5"] and left_out(text) == []


@pytest.mark.parametrize("text", [FTC, PA, BOSTON, *DOCUMENTS.values()], ids=["FTC", "PA", "Boston", *DOCUMENTS])
def test_nothing_is_left_out_of_real_texts(text):
    assert left_out(text) == []


@pytest.mark.parametrize("items", [
    "(1) In writing; and\n(2) Signed by you.", "1. Passport\n2. Proof Of Address", "(a) Legal Costs\n(b) Late Fees",
    "3.1 Legal Costs\n3.2 Late Fees", "3.1 Legal Costs", "(a) Legal Costs", "A. Legal Costs\nB. " + SENTENCE])
def test_a_short_item_of_a_list_is_always_rated(items):
    """What you pay for can be two words long."""
    text = join("1. ONE. " + SENTENCE, "2. TWO. " + SENTENCE, "3. THREE. You pay us for:\n" + items, "4. FOUR. " + SENTENCE)
    assert left_out(text) == []


def test_a_chapter_title_stays_with_its_first_section():
    text = join("PART ONE\n\n1. ONE. " + SENTENCE, "2. TWO. " + SENTENCE, "PART TWO\n\n3. THREE. " + SENTENCE)
    assert left_out(text) == [] and find(text, "3. THREE").text.startswith("PART TWO")


@pytest.mark.parametrize("text", ["Payment Rules And Fees", "1. Fees\n2. Refunds\n3. Law", "TITLE\n\nOTHER TITLE"])
def test_a_text_with_only_titles_is_rated_after_all(text):
    assert pieces(text) and left_out(text) == []


# --- lettered points under one agreement ---

OWN = ["Scope of License", "Consent to Use of Data", "Termination", "External Services", "NO WARRANTY", "Limitation of Liability",
       "Export", "Commercial Items", "Governing Law"]


def points(between=None, style="{}. "):
    """(a) to (i), with something between (c) and (d), and between (f) and (g)."""
    out = [f"{style.format(c)}{name}: {SENTENCE}" for c, name in zip("abcdefghi", OWN)]
    if between:
        out[6:6] = [between]
        out[3:3] = [between.replace("Notice", "Other Notice")]
    return "\n\n".join(out)


@pytest.mark.parametrize("style", ["{}. ", "({}) ", "{}) "])
@pytest.mark.parametrize("last", [True, False], ids=["at the end", "with more after it"])
@pytest.mark.parametrize("before", ["", "A. YOUR PLAN\n\n" + SENTENCE + "\n\nB. FEES\n\n" + SENTENCE + "\n\n",
                                    "Your Plan\n\n" + SENTENCE + "\n\nFees\n\n" + SENTENCE + "\n\n"], ids=["alone", "letters", "titles"])
@pytest.mark.parametrize("between", [None, "Important Notice", "IMPORTANT NOTICE", "Important Notice\n\n" + SENTENCE],
                         ids=["nothing", "title", "capitals", "title with text"])
def test_lettered_points_keep_the_name_of_their_agreement(style, last, before, between):
    text = (before + EULA + "\n\nThe apps are licensed, not sold, to you. " + SENTENCE + "\n\n" + points(between, style)
            + ("" if last else "\n\nCONTACT US\n\n" + SENTENCE))
    lettered = [p for p in pieces(text) if re.search(r"\([a-i]\)$", p.number) and any(f"{name}: " in p.text for name in OWN)]
    assert [p.number[-2] for p in lettered] == list("abcdefghi")
    assert {p.heading for p in lettered} == {EULA}
    if not last:
        assert find(text, "CONTACT US").heading == "CONTACT US"


def test_text_under_a_heading_between_the_points_is_not_part_of_a_point():
    text = EULA + "\n\n" + SENTENCE + "\n\n" + points("Important Notice\n\nYou must read this notice.")
    notices = [p for p in pieces(text) if "You must read this notice." in p.text]
    assert [p.heading for p in notices] == ["Important Other Notice", "Important Notice"]
    assert all(p.number == "" and "You pay for" not in p.text for p in notices)


def test_letters_under_headings_that_are_no_agreement_stay_with_their_heading():
    text = join("YOUR COVER\n(a) " + SENTENCE + "\n(b) " + SENTENCE, "YOUR DUTIES\n(a) " + SENTENCE + "\n(b) " + SENTENCE)
    assert outline(text) == [("(a)", "YOUR COVER"), ("(b)", "YOUR COVER"), ("(a)", "YOUR DUTIES"), ("(b)", "YOUR DUTIES")]


def test_two_agreements_with_letters_do_not_mix():
    text = join("APP LICENSE AGREEMENT\n\n(a) " + SENTENCE + "\n\n(b) " + SENTENCE,
                "MUSIC TERMS OF USE\n\n(a) " + SENTENCE + "\n\n(b) " + SENTENCE + "\n\n(c) " + SENTENCE)
    assert [h for _, h in outline(text)] == ["APP LICENSE AGREEMENT"] * 2 + ["MUSIC TERMS OF USE"] * 3


# --- long text ---

@pytest.mark.parametrize("text", [
    SENTENCE * 60, "word " * 1500, "x" * 5000, "\n\n".join([SENTENCE * 3] * 20), "\n".join([SENTENCE * 3] * 20),
], ids=["one block", "no sentences", "no spaces", "paragraphs", "lines"])
def test_long_text_with_no_structure(text):
    found = pieces(text)
    assert len(found) >= len(text) / MOST_CHARS
    assert len(found) <= len(text) / 350, "too many small pieces cost money and say little"
    assert {p.heading for p in found} == {""}


def test_long_text_is_cut_between_sentences():
    assert all(p.text.startswith("You pay") and p.text.endswith("day.") for p in pieces(SENTENCE * 60))


def test_every_part_of_a_long_section_has_its_number_and_heading():
    text = join("1. YOUR PLAN\n" + SENTENCE, "2. LIABILITY\n\n" + "\n\n".join([SENTENCE * 4] * 8), "3. LAW\n" + SENTENCE)
    parts = [p for p in pieces(text) if p.number == "2"]
    assert len(parts) > 2 and {p.heading for p in parts} == {"LIABILITY"}
    assert parts[0].text.startswith("2. LIABILITY\n\nYou pay"), "a heading is never alone"


def test_a_long_list_is_cut_between_its_bullets():
    text = "WHAT WE COLLECT\n\nWe collect:\n" + "\n".join(f"- thing number {n}, with a few more words about it" for n in range(80))
    found = pieces(text)
    assert len(found) > 2
    assert all(p.text.startswith("- thing") for p in found[1:])


# --- nothing is lost, whatever the text is ---

@pytest.mark.parametrize("text", [FTC, PA, BOSTON], ids=["FTC", "PA", "Boston"])
def test_real_leases_lose_nothing_here_either(text):
    assert len(pieces(text)) > 10


@pytest.mark.parametrize("text", ["", " \n\t "])
def test_an_empty_text_gives_nothing(text):
    assert split_agreement(text) == []


@pytest.mark.parametrize("text", ["Hello", "1.", "1.\n2.\n3.", "A.\nB.", "TITLE", "TITLE\n\nOTHER TITLE", "(a)\n(b)", "- a\n- b",
                                  "1. A\n1. B\n1. C", "9.\n8.\n7.", "I. A\nI. B", "\u2022", "1.1\n1.1.1\n1", "##", "****"])
def test_odd_little_texts_lose_nothing(text):
    pieces(text)


def test_random_mixes_lose_nothing():
    import random
    dice = random.Random(7)
    lines = ["1. ONE", "2. Two is here.", "3. " + SENTENCE, "1.1 " + SENTENCE, "1.2 to pay;", "2.1 x", "(a) this;", "(b) that.",
             "A. PART", "B. PART", "I. ROMAN", "II. ROMAN", "- bullet", "\u2022 bullet", "", "", "", "HEADING", "Some Heading",
             "What is this?", "PART A", "SCHEDULE 1", SENTENCE * 4, "lower case line", "x" * 1500, "\t", "(i) one", "Section 4",
             "\x0c", "\u00a0", "4 Payment", "**Bold**", "# Head", "CONTENTS", "LICENSE AGREEMENT", "(c) more.", "d. more",
             "1-800-555-0142", "Zipp Pte. Ltd.", "In the U.S. Only"]
    for _ in range(1500):
        pieces("\n".join(dice.choices(lines, k=dice.randint(1, 25))))


WORDS = "you we pay the service fee account data time law claim cover money refund notice work party".split()
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII"]
MAIN = {"1.": lambda i: f"{i + 1}.", "1)": lambda i: f"{i + 1})", "A.": lambda i: f"{chr(65 + i)}.", "I.": lambda i: f"{ROMAN[i]}.",
        "Section 1.": lambda i: f"Section {i + 1}.", "1": lambda i: f"{i + 1}", "no number": lambda i: ""}
UNDER = {"none": None, "1.1": lambda i, j: f"{i + 1}.{j + 1}", "(a)": lambda i, j: f"({chr(97 + j)})", "a)": lambda i, j: f"{chr(97 + j)})",
         "1.": lambda i, j: f"{j + 1}.", "A.": lambda i, j: f"{chr(65 + j)}.", "(1)": lambda i, j: f"({j + 1})"}


@pytest.mark.parametrize("main, under", [(m, u) for m in MAIN for u in UNDER if not (
    (m == "A." and u == "A.") or (m in ("1.", "1)", "Section 1.", "1") and u == "1.") or (m in ("A.", "I.", "no number") and u == "1.1"))])
def test_two_sections_never_share_a_piece(main, under):
    """40 agreements in every mix of numbering, with one marked sentence in every section."""
    import random
    dice = random.Random(f"{main} {under}")

    def sentence():
        return " ".join(dice.choices(WORDS, k=dice.randint(5, 22))).capitalize() + "."

    for _ in range(40):
        sections = ["THE BIG AGREEMENT\n\n" + sentence()] if dice.random() < .6 else []
        for i in range(dice.randint(3, 8)):
            style = dice.choice([str.upper, str.title, str.capitalize])
            count = dice.choice([0, 2, 3, 5]) if UNDER[under] else 0
            body = [f"{sentence()} MARK {sentence()}"] if not count or dice.random() < .4 else []
            if dice.random() < .3:
                body.append(sentence()[:-1] + ":\n- one thing\n- two things")
            body += [f"{UNDER[under](i, j)} {sentence()} MARK {sentence()}" for j in range(count)]
            head = f"{MAIN[main](i)} {style(' '.join(dice.choices(WORDS, k=dice.randint(1, 4))))}".strip()
            sections.append(head + dice.choice(["\n", "\n\n"]) + dice.choice(["\n", "\n\n"]).join(body))
        text = ("\n\n" if main == "no number" else dice.choice(["\n", "\n\n"])).join(sections)
        assert all(p.text.count("MARK") <= 1 for p in pieces(text)), text


def test_a_very_long_document_is_fast():
    import time
    text = "\n\n".join(f"{n}. PART {n}\n" + "\n".join(f"{n}.{m} {SENTENCE * 2}" for m in range(1, 7)) for n in range(1, 101))
    start = time.monotonic()
    found = pieces(text[:100_000])
    assert time.monotonic() - start < 5
    assert len({p.number for p in found}) == len(found)
    assert re.match(r"\d+\.\d", found[-1].number)


# --- more than one agreement in a file, each numbered from 1 ---
# The shape is the one of a real document that was cut badly. The words are made up.

CARE = "Be Kind and Treat Others With Care"
REGIONS = {  # {section: its smaller sections}
    "North": {1: 2, 2: 2, 3: 0, 4: 3, 5: 2, 6: 2, 7: 0, 8: 0, 9: 0, 10: 0, 11: 3, 12: 6, 13: 0, 14: 0, 15: 2, 16: 12, 17: 0},
    "South": {1: 3, 2: 0, 3: 0, 4: 2, 5: 7, 6: 2, 7: 0, 8: 0, 9: 0, 10: 0, 11: 2, 12: 2, 13: 4, 14: 0, 15: 2, 16: 0, 17: 0, 18: 2, 19: 0},
    "West": {1: 2, 2: 0, 3: 2, 4: 0, 5: 0, 6: 2, 7: 0, 8: 0, 9: 0, 10: 0, 11: 2, 12: 0, 13: 0, 14: 3},
}
CHAPTERS_OF = {1: "Rider Terms", 4: "Owner Terms", 8: "General Terms"}
WORDS = ["Finding", "Ending", "Paying", "Sharing", "Listing", "Changing", "Reporting", "Reviewing", "Storing", "Helping"]


def section_title(region, n):
    return f"{WORDS[n % 10]} Bikes and other {region} Things" if n == 12 else f"{WORDS[n % 10]} Bikes {n} on Zipp"


def three_agreements(stop=".", gap="\n\n", regions=REGIONS):
    """(text, {words of a sentence: (number, section title or heading)})"""
    out, expected = ["Help\n\nHome\n\nAll topics"], {}
    for region, sections in regions.items():
        out += [f"Terms of Service for {region} Users", f"These {region} terms are a contract. {SENTENCE}",
                f"Table of Contents for {region} Users"]
        for n in sections:
            out += [CHAPTERS_OF.get(n)] * (n in CHAPTERS_OF) + [f"{n}. {section_title(region, n)}{stop}"]
        out.append("Schedule 1 - Companies")
        for n, smaller in sections.items():
            out += [CHAPTERS_OF.get(n)] * (n in CHAPTERS_OF) + [f"{n}. {section_title(region, n)}{stop}"]
            for m in range(1, smaller + 1):
                words = f"{region} rule {n} dot {m}"
                out += [f"{n}.{m} Part {WORDS[m % 10]}{stop}", f"This is {words}. {SENTENCE}"]
                expected[words + "."] = (f"{n}.{m}", f"Part {WORDS[m % 10]}")
                if (n, m) == (11, 1):
                    out += [CARE, f"Do not lie in {region}. {SENTENCE}", f"Do not shout in {region}. {SENTENCE}"]
                    expected[f"lie in {region}."] = expected[f"shout in {region}."] = ("11.1", CARE)
            if not smaller:
                words = f"{region} rule {n} alone"
                out.append(f"This is {words}. {SENTENCE}")
                # "Paying Bikes and other Things." can be a sentence, so there the chapter is the heading
                expected[words + "."] = (str(n), "General Terms" if n == 12 and stop else section_title(region, n))
        out += ["Schedule 1 - Companies", f"The company in {region} is Zipp. {SENTENCE}",
                "25 North Example Quay, Dublin 1, D01 H104, Ireland"]
        expected[f"company in {region} is"] = ("", "Schedule 1 - Companies")
    return gap.join(out), expected


def found(text, words):
    """(number, heading) of the piece with these words"""
    piece = find(text, words)
    return piece.number, piece.heading


@pytest.mark.parametrize("stop", [".", ""])
@pytest.mark.parametrize("gap", ["\n", "\n\n"])
def test_three_agreements_in_one_file(stop, gap):
    text, expected = three_agreements(stop, gap)
    assert {words: found(text, words) for words in expected} == expected


def test_after_12_6_comes_13_and_its_heading_ends():
    text, _ = three_agreements()
    assert numbers(text)[numbers(text).index("12.6") + 1] == "13"
    assert found(text, "North rule 13 alone.") == ("13", "Sharing Bikes 13 on Zipp")
    assert found(text, "North rule 16 dot 12.")[0] == "16.12"
    assert not any(p.heading == CARE for p in pieces(text) if p.number != "11.1")


def test_one_agreement_alone_is_read_in_the_same_way():
    for region in REGIONS:
        text, expected = three_agreements(regions={region: REGIONS[region]})
        # in the last section nobody can know where the agreement ends, so a schedule can keep its number
        assert {w: found(text, w) for w in expected if "company" not in w} == {
            w: e for w, e in expected.items() if "company" not in w}


def test_the_lists_of_contents_are_left_out_and_nothing_else():
    text, _ = three_agreements()
    pieces(text)  # nothing is lost
    left_out = read_agreement(text).left_out
    assert [words.split("\n")[0] for _, words in left_out] == [f"Table of Contents for {r} Users" for r in REGIONS]
    assert not any(SENTENCE.strip() in words or "rule" in words for _, words in left_out)


@pytest.mark.parametrize("stop", [".", ""])
def test_the_start_of_a_section_is_not_a_list_of_contents(stop):
    """The same three titles start the section in every agreement of the file."""
    part = f"Owner Terms\n4. Renting Bikes{stop}\n4.1 Owners{stop}\n"
    text = "\n".join(f"Terms for {r} Users\nRider Terms\n1. Finding Bikes{stop}\nRiders in {r} pay. {SENTENCE}\n"
                     f"2. Ending Rides{stop}\n{SENTENCE}\n3. Paying Zipp{stop}\n{SENTENCE}\n{part}Owners in {r} pay. {SENTENCE}\n"
                     f"5. Closing Accounts{stop}\n{SENTENCE}" for r in ("North", "South", "West"))
    assert not read_agreement(text).left_out
    for region in ("North", "South", "West"):
        assert found(text, f"Riders in {region}")[0] == "1"
        assert found(text, f"Owners in {region}")[0] == "4.1"


def test_rules_that_look_like_titles_are_not_left_out():
    rules = "1. No Refunds.\n2. No Pets.\n3. No Smoking."
    text = "\n\n".join(f"Rules for {r} Users\n{rules}" for r in ("North", "South", "West")) + "\n\nThe End\n" + SENTENCE
    assert not read_agreement(text).left_out
    assert "".join(p.text for p in pieces(text)).count("No Pets.") == 3


def test_the_second_agreement_can_be_longer_than_the_first():
    def one(region, count):
        return f"Terms for {region} Users\n{SENTENCE}\n" + "\n".join(
            f"{n}. Part {n} Rules\n{n}.1 Scope\n{region} rule {n} is here. {SENTENCE}" for n in range(1, count + 1))
    text = one("North", 4) + "\n" + one("South", 9) + "\n" + one("West", 6)
    for region, count in (("North", 4), ("South", 9), ("West", 6)):
        assert [found(text, f"{region} rule {n} is")[0] for n in range(1, count + 1)] == [f"{n}.1" for n in range(1, count + 1)]


def test_a_second_agreement_without_a_title():
    one = "\n".join(f"{n}. Part {n} Rules\n{n}.1 Scope\nXX rule {n} is here. {SENTENCE}" for n in range(1, 6))
    text = "\n".join(one.replace("XX", r) for r in ("North", "South"))
    assert [found(text, f"South rule {n} is")[0] for n in range(1, 6)] == [f"{n}.1" for n in range(1, 6)]


@pytest.mark.parametrize("item", ["do thing number {};", "Do Thing Number {}"])
def test_a_list_in_a_section_is_not_a_new_agreement(item):
    """Also when it counts further than the sections did, and there is a heading above it."""
    items = "\n".join(f"{n}. {item.format(n)}" for n in range(1, 6))
    text = join("1. Scope\n1.1 One\n" + SENTENCE, "2. Duties\n2.1 Two\n" + SENTENCE,
                f"3. Rules\n3.1 Three\n{SENTENCE}\n{CARE}\nYou promise:\n{items}\n3.2 Later\nThis comes later. {SENTENCE}",
                "4. Law\nThe law is here. " + SENTENCE)
    assert found(text, "This comes later.")[0] == "3.2"
    assert found(text, "The law is here.")[0] == "4"


def test_a_house_number_is_not_a_section():
    text = join("1. ONE\n" + SENTENCE, "2. TWO\n" + SENTENCE, "3. THREE\n" + SENTENCE + "\n\n5 North Example Quay, Dublin 1, D01 H104")
    assert numbers(text)[:3] == ["1", "2", "3"] and "5" not in numbers(text)
    bare = join(*[f"{n} Part {n}, Rules and Fees\n{SENTENCE}" for n in range(1, 5)])  # here all of them are written like that
    assert numbers(bare) == ["1", "2", "3", "4"]


def test_sections_under_a_chapter_have_its_name_until_the_next_chapter():
    text = join("RIDERS\n1. You pay for every ride that you take with us. " + SENTENCE, "2. You park with care. " + SENTENCE,
                "OWNERS\n3. You repair your bikes when they are broken. " + SENTENCE, "4. You answer to every rider. " + SENTENCE)
    assert [(p.number, p.heading) for p in pieces(text)] == [("1", "RIDERS"), ("2", "RIDERS"), ("3", "OWNERS"), ("4", "OWNERS")]
