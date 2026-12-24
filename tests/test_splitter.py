# The splitter must account for every word of a lease, once, under the lease's
# own numbers.
#
# No models, no network. Needs pypdf for the Boston lease: pip install pypdf
# Run: python -m pytest tests/test_splitter.py

import json
import sys
from pathlib import Path

import pytest
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src" / "rag"))

from splitter import split_lease  # noqa: E402
from test_chunking import DECIMAL  # noqa: E402

FTC = (ROOT / "data/sample_docs/ftc_lease_sample.txt").read_text(encoding="utf-8")
PA = (ROOT / "data/sample_docs/pa_lease_sample.txt").read_text(encoding="utf-8")
BOSTON = "\n".join(page.extract_text() for page in
                   PdfReader(ROOT / "data/held_out/bha_public_housing_lease.pdf").pages)

# written down by reading the leases, not by running the code
FTC_IDS = ["intro"] + [str(n) for n in range(1, 15)]
PA_IDS = ["intro"] + """I II III IV V VI VII VIII IX X XI XII XIII XIV XV XVI XVII XVIII XIX XX
    XXI XXII XXIII XXIV XXV XXVI XXVII XXVIII XXIX XXX XXXI XXXII XXXIII XXXIV XXXV XXXVI XXXVII
    XXXVIII XXXIX XL XLI XLII XLIII XLIV XLV XLVI XLVII XLVIII XLIX L""".split()


def lettered(number, last, lead_in=False):
    letters = [f"{number}({chr(c)})" for c in range(ord("A"), ord(last) + 1)]
    return ([str(number)] if lead_in else []) + letters


BOSTON_IDS = (["intro", "1", "2", "3", "4", "5"] + lettered(6, "D", lead_in=True)
              + lettered(7, "N", lead_in=True) + lettered(8, "V", lead_in=True) + lettered(9, "F")
              + lettered(10, "B") + lettered(11, "D") + ["12"] + lettered(13, "D", lead_in=True)
              + lettered(14, "C") + ["15", "16", "17"] + lettered(18, "H")
              + lettered(19, "B", lead_in=True) + ["20"])

PROSE = "The tenant agrees to keep the home clean and to pay on time. The landlord may visit after a call. "


def ids(text):
    return [p.id for p in split_lease(text)]


def by_id(text):
    return {p.id: p.text for p in split_lease(text)}


def squash(text):
    return "".join(text.split())


def assert_nothing_lost_or_repeated(text):
    """Every character except spaces, in the same order, exactly once."""
    paragraphs = split_lease(text)
    assert squash("".join(p.text for p in paragraphs)) == squash(text)
    assert all(p.text.strip() for p in paragraphs), "an empty paragraph"
    names = [p.id for p in paragraphs]
    assert len(names) == len(set(names)), "two paragraphs share an id"


# --- the three leases ---

@pytest.mark.parametrize("text, expected", [(FTC, FTC_IDS), (PA, PA_IDS), (BOSTON, BOSTON_IDS)],
                         ids=["FTC", "PA template", "Boston"])
def test_ids_are_the_numbers_in_the_lease(text, expected):
    assert ids(text) == expected


@pytest.mark.parametrize("text", [FTC, PA, BOSTON, FTC.replace("\n", "\r\n")],
                         ids=["FTC", "PA template", "Boston", "FTC with Windows line ends"])
def test_no_text_is_lost_or_repeated(text):
    assert_nothing_lost_or_repeated(text)


def test_boston_paragraphs_hold_the_clauses_recorded_under_those_numbers():
    """held_out_clauses.json was made long before the splitter: 28 clauses with
    their section number, such as "Section 8(K)"."""
    clauses = json.loads((ROOT / "evaluation/datasets/held_out_clauses.json").read_text(encoding="utf-8"))["clauses"]
    paragraphs = by_id(BOSTON)
    assert len(clauses) == 28
    for clause in clauses:
        number = clause["clause_ref"].removeprefix("Section ")
        assert squash(clause["text"])[:80] in squash(paragraphs[number]), clause["clause_ref"]


@pytest.mark.parametrize("text, number, parts", [
    (FTC, "11", ["SERVICES. Landlord shall be", "All other utilities"]),       # unnumbered paragraphs
    (FTC, "13", ["PETS:", "If problems with pets", "Constant barking"]),
    (PA, "IV", ["a.) Mailing", "d.) Bathroom", "leased wholly"]),              # small letters
    (PA, "XXXV", ["(a) Tenant does not", "(g) as otherwise"]),                 # inside a sentence
    (PA, "XXIII", ["Landlord's / Agent's", "- Other."]),
    (BOSTON, "3", ["A. The new rental amount", "C. Resident's right to"]),     # what a notice must say
    (BOSTON, "8(K)", ["Install no lock", "Any alteration or addition"]),       # a second paragraph
    (BOSTON, "9(B)", ["(1) Nonpayment", "(8) Commission", "(b) Any violent", "(17) Failure"]),
    (BOSTON, "9(F)", ["(1) An incident", "(6) Nothing in this section"]),      # across two pages
    (BOSTON, "10(A)", ["(1) In writing", "(d) by such other means"]),
    (BOSTON, "11(D)", ["(3) Resident is liable", "BHA may make reasonable"]),  # text after the list
])
def test_sub_lists_stay_inside_their_paragraph(text, number, parts):
    for part in parts:
        assert part in by_id(text)[number]


def test_a_title_goes_with_the_first_letter_and_a_lead_in_stands_alone():
    paragraphs = by_id(BOSTON)
    assert paragraphs["9(A)"].startswith("9.  TERMINATION / NON-RENEWAL OF LEASE")
    assert "This lease may be terminated by Resident" in paragraphs["9(A)"]
    assert "Resident agrees to:" in paragraphs["8"] and "8(A)" in paragraphs


# --- numbering that could fool it ---

def lease(*sections):
    return "\n\n".join(sections)


def test_a_numbered_list_inside_a_paragraph_does_not_steal_its_numbers():
    text = lease("1. RENT. " + PROSE,
                 "2. RULES. The tenant agrees to:\n1. No smoking.\n2. No parties.\n3. No pets.\n4. No signs.",
                 "3. DEPOSIT. " + PROSE,
                 "4. KEYS. Bring back:\n1. The door key.\n2. The mail key.",
                 "5. LAW. " + PROSE)
    assert ids(text) == ["1", "2", "3", "4", "5"]
    assert "4. No signs." in by_id(text)["2"] and "2. The mail key." in by_id(text)["4"]
    assert_nothing_lost_or_repeated(text)


@pytest.mark.parametrize("items", range(1, 8))
@pytest.mark.parametrize("section", range(1, 6))
def test_a_numbered_list_of_any_length_in_any_paragraph(section, items):
    """The hard case is a list that ends just before the number of the next paragraph."""
    sections = [f"{n}. PART. {PROSE}" for n in range(1, 7)]
    sections[section - 1] += "\n" + "\n".join(f"{n}. Item." for n in range(1, items + 1))
    assert ids(lease(*sections)) == ["1", "2", "3", "4", "5", "6"]
    assert by_id(lease(*sections))[str(section)].count("Item.") == items


def test_a_number_that_comes_too_early_is_not_a_paragraph():
    text = lease("1. TERM. " + PROSE, "2. RENT. It is due by June\n4. The landlord may agree to more. " + PROSE,
                 "3. KEYS. " + PROSE, "4. LAW. " + PROSE)
    assert ids(text) == ["1", "2", "3", "4"]
    assert by_id(text)["4"].startswith("4. LAW.")


def test_a_line_that_happens_to_start_with_a_number_is_not_a_paragraph():
    text = lease("1. TERM. The lease ends in June\n2013. The tenant must leave. See Section\n9. below for more.",
                 "2. RENT. Rent rises on July\n1. The tenant is told by May\n30. " + PROSE,
                 "3. LAW. " + PROSE)
    assert ids(text) == ["1", "2", "3"]
    assert_nothing_lost_or_repeated(text)


def test_a_number_the_lease_skips_does_not_stop_it():
    text = lease(*[f"{n}. PART. {PROSE}" for n in (1, 2, 4, 5)])
    assert ids(text) == ["1", "2", "4", "5"]


def test_a_number_the_lease_uses_twice_loses_nothing():
    text = lease(*[f"{n}. PART. {PROSE}" for n in (1, 2, 2, 3)])
    assert ids(text) == ["1", "2", "3"]
    assert_nothing_lost_or_repeated(text)


@pytest.mark.parametrize("style", ["{}. ", "({}) ", "{}) "])
def test_lettered_paragraphs_in_other_styles(style):
    body = "\n".join(style.format(letter) + PROSE for letter in "ABC")
    text = lease("1. RENT. " + PROSE, "2. RULES\n" + body, "3. LAW. " + PROSE)
    assert ids(text) == ["1", "2(A)", "2(B)", "2(C)", "3"]


def test_letters_that_are_also_roman_numerals():
    body = "\n".join(f"{chr(c)}. {PROSE}" for c in range(ord("A"), ord("K")))
    text = lease("I. RENT. " + PROSE, "II. RULES\n" + body, "III. LAW. " + PROSE)
    assert ids(text) == ["I"] + [f"II({chr(c)})" for c in range(ord("A"), ord("K"))] + ["III"]


def test_numbers_alone_on_a_line_or_without_a_space():
    assert ids(lease("1.\nRENT. " + PROSE, "2.DEPOSIT. " + PROSE, "3) LAW. " + PROSE)) == ["1", "2", "3"]


def test_a_table_of_contents_does_not_swallow_the_lease():
    contents = "\n".join(f"{n}. Part {n} ........ {n}" for n in range(1, 6))
    text = contents + "\n\n" + lease(*[f"{n}. PART {n}. {PROSE * 3}" for n in range(1, 6)])
    assert max(len(p.text) for p in split_lease(text)) < len(text) / 2
    assert_nothing_lost_or_repeated(text)


# --- numbers like 4.1 and 1.7.D ---
# These leases are made up.

ONLY_DOTTED = """RESIDENTIAL LEASE
This lease is between Oak Homes and Sam Reed.

1.1 Term. The lease runs for one year from the start date.
1.2 Renewal. It renews every month unless someone gives notice.

2.1 Rent. Rent is $950.00, due on the first of the month. See section
4.1. The tenant pays by check.
2.2 Late fee. A late payment costs
4.50 per day, up to a limit of
2.50 Dollars per hundred of rent.

3.1 Entry. The landlord may enter from
9.30 AM on any working day after a call, starting
1.15.27 The tenant may ask for another time.

4.1 Repairs. The tenant reports damage by
12.31.2027 The landlord repairs it, subject to sections 2.1 and
2.2. The tenant pays for damage by guests.
4.2 Keys. Every key comes back on the last day.
"""

UNDER_MAIN = """1. TERM
1.1 The lease runs for one year.
1.2 It renews every month.

2. RENT. Rent pays for the home and the parking space.
2.1 Rent is $4.10 per square foot.
2.2 Late fees are listed in section 4.1 below.

3. PETS. No pets without written permission.

4. HOUSE RULES. The tenant agrees to these rules:
4.1 Quiet hours start at 10 in the evening.
4.2 The tenant will:
1. lock the door,
2. close the windows,
3. turn off the heat.
4.3 No smoking.

5. LAW
5.1 State law applies.
"""

DEEP = """1.6 Parking. One space comes with the home.

1.7 Upkeep. The tenant must do the following:
1.7.A Keep the home clean.
1.7.B Take out the trash.
1.7.C Report leaks. See
1.7.D The rule about filters is there too.
1.7.D Change the filters.

1.8 Storage. The basement is shared.

2.1 Deposit
2.1.1 The deposit is one month of rent.
2.1.2 It is returned in 30 days.
"""


def test_a_lease_with_only_dotted_numbers():
    assert ids(ONLY_DOTTED) == ["intro", "1.1", "1.2", "2.1", "2.2", "3.1", "4.1", "4.2"]
    assert_nothing_lost_or_repeated(ONLY_DOTTED)


def test_money_dates_and_references_stay_in_the_paragraph_they_are_in():
    paragraphs = by_id(ONLY_DOTTED)
    for number, part in [("2.1", "4.1. The tenant pays by check."), ("2.2", "4.50 per day"),
                         ("2.2", "2.50 Dollars"), ("3.1", "9.30 AM"), ("3.1", "1.15.27 The tenant"),
                         ("4.1", "12.31.2027 The landlord"), ("4.1", "2.2. The tenant pays")]:
        assert part in paragraphs[number]


def test_dotted_numbers_under_a_main_number():
    # 1 and 5 are only a title, so they go with 1.1 and 5.1, as 9 goes with 9(A)
    assert ids(UNDER_MAIN) == ["1.1", "1.2", "2", "2.1", "2.2", "3", "4", "4.1", "4.2", "4.3", "5.1"]
    paragraphs = by_id(UNDER_MAIN)
    assert paragraphs["1.1"].startswith("1. TERM") and paragraphs["5.1"].startswith("5. LAW")
    assert "3. turn off the heat." in paragraphs["4.2"]
    assert_nothing_lost_or_repeated(UNDER_MAIN)


def test_a_jump_to_a_much_higher_number():
    assert ids(DECIMAL) == ["intro", "1.1", "1.2", "2.1", "2.14"]


def test_a_third_level():
    assert ids(DEEP) == ["1.6", "1.7", "1.7.A", "1.7.B", "1.7.C", "1.7.D", "1.8", "2.1.1", "2.1.2"]
    assert by_id(DEEP)["1.7.D"] == "1.7.D Change the filters."
    assert_nothing_lost_or_repeated(DEEP)


def test_dotted_numbers_pass_ten():
    names = [f"2.{n}" for n in range(1, 15)]
    text = lease("1.1 TERM. " + PROSE, *[f"{n} PART. {PROSE}" for n in names])
    assert ids(text) == ["1.1"] + names


def test_dotted_numbers_under_a_roman_number():
    text = lease("I. TERM. " + PROSE, f"II. RENT\n2.1 {PROSE}\n2.2 {PROSE}", "III. LAW. " + PROSE)
    assert ids(text) == ["I", "2.1", "2.2", "III"]


def test_letters_under_a_dotted_number():
    text = lease("1.1 RENT. " + PROSE, f"1.2 RULES. The tenant will:\nA. {PROSE}\nB. {PROSE}", "1.3 LAW. " + PROSE)
    assert ids(text) == ["1.1", "1.2", "1.2(A)", "1.2(B)", "1.3"]


def test_a_numbered_list_in_a_lease_with_only_dotted_numbers():
    text = lease("1.1 RENT. " + PROSE, "1.2 RULES. " + PROSE + "\n1. No smoking.\n2. No parties.\n3. No pets.",
                 "1.3 KEYS. " + PROSE, "1.4 LAW. " + PROSE)
    assert ids(text) == ["1.1", "1.2", "1.3", "1.4"]


@pytest.mark.parametrize("style", ["{} ", "{}. ", "{}) ", "{}: ", "{}\t", "{}\n", "  {} "])
def test_ways_to_write_a_dotted_number(style):
    names = ["1.1", "1.2", "2.1"]
    text = "\n".join(style.format(n) + PROSE for n in names)
    assert ids(text) == names
    assert_nothing_lost_or_repeated(text)


@pytest.mark.parametrize("before", ["see section", "See Section", "under paragraph", "sections 1.1,", "sections 1.1 and",
                                    "clauses 1.1 through", "(see", "in", "§", "a fee of $", "a rate of", "Article"])
@pytest.mark.parametrize("gap", ["\n", " ", "\n\n"])
@pytest.mark.parametrize("main", [True, False], ids=["under a main number", "only dotted"])
def test_a_reference_to_the_very_next_number(before, gap, main):
    """The hard case: the number is the one expected next, and a capital follows it."""
    text = lease(("1. RENT\n" if main else "") + f"1.1 {PROSE}", f"1.2 The tenant pays {before}{gap}1.3 The rest is due later.",
                 f"1.3 KEYS. {PROSE}", ("2. LAW\n" if main else "") + f"2.1 {PROSE}")
    assert ids(text) == ["1.1", "1.2", "1.3", "2.1"]
    assert by_id(text)["1.3"].startswith("1.3 KEYS.")
    assert_nothing_lost_or_repeated(text)


def test_a_fee_on_its_own_line_is_not_a_paragraph():
    text = lease("1.1 RENT. " + PROSE, "2.1 FEES. The fees are listed here", "2.50 Each key", "2.75 Each visit",
                 "3.1 LAW. " + PROSE)
    assert ids(text) == ["1.1", "2.1", "3.1"]
    assert "2.75 Each visit" in by_id(text)["2.1"]


@pytest.mark.parametrize("amount", ["1.3 Percent", "1.3 USD", "1.3 Dollars", "1.3 AM", "1.3 P.M."])
def test_an_amount_that_looks_like_the_next_number(amount):
    text = f"1.1 {PROSE}\n1.2 The number:\n\n{amount} and no more.\n2.1 {PROSE}"
    assert ids(text) == ["1.1", "1.2", "2.1"]


def test_a_dotted_number_that_comes_too_early():
    text = f"1.1 The fees are these.\n1.3 Each key.\n1.2 {PROSE}\n1.3 {PROSE}"
    assert ids(text) == ["1.1", "1.2", "1.3"]
    assert "Each key" in by_id(text)["1.1"]


def test_the_middle_of_a_sentence_loses_to_the_real_paragraph():
    text = "1.1 " + PROSE + "\n1.2 The rule that repeats\n1.3 The rest is due later.\n1.3 KEYS. " + PROSE
    assert ids(text) == ["1.1", "1.2", "1.3"]
    assert by_id(text)["1.3"].startswith("1.3 KEYS.")


def test_dotted_titles_without_a_full_stop():
    text = "1.1 Rent and Fees\n1.2 Pets\n1.3 Terms of Use\n1.4 " + PROSE + "\n1.5 " + PROSE
    assert ids(text) == ["1.1", "1.2", "1.3", "1.4", "1.5"]


def test_dotted_numbers_after_a_table_of_contents():
    names = ["1.1", "1.2", "2.1", "2.2"]
    text = "CONTENTS\n" + "\n".join(f"{n} Part ..... {n[0]}" for n in names) + "\n\n" + lease(
        *[f"{n} PART. {PROSE * 3}" for n in names])
    assert ids(text) == ["intro"] + names
    assert "....." not in by_id(text)["2.2"]


def test_a_reference_to_a_main_number_is_not_that_paragraph():
    text = lease("1. TERM. " + PROSE, "2. RENT. The tenant pays the fee in Section\n3. The rest is due later.",
                 "3. KEYS. " + PROSE)
    assert by_id(text)["3"].startswith("3. KEYS.")


def test_items_that_end_with_and_are_still_separate():
    text = "1.1 The tenant will pay rent; and\n1.2 The tenant will keep the home clean; or\n1.3 Leave. " + PROSE
    assert ids(text) == ["1.1", "1.2", "1.3"]


# --- no numbering at all ---

HEADINGS = "\n".join(f"{name}\n{PROSE * 3}\n" for name in ("Rent And Fees", "Deposit Rules", "House Rules"))


@pytest.mark.parametrize("text", [
    "Welcome to your new home.\n\n" + HEADINGS,
    "\n \n".join([PROSE * 2] * 6),
    PROSE * 40,                      # one block, no line breaks
    "word " * 600,                   # not even a sentence
    "x" * 3000,                      # not even a word
    "A short note about rent, due on the first day of each month.",
    "1. RENT. " + PROSE,
], ids=["headings", "paragraphs", "one block", "no sentences", "no spaces", "one line", "one number"])
def test_a_lease_without_numbering_still_works(text):
    assert_nothing_lost_or_repeated(text)
    paragraphs = split_lease(text)
    assert [p.id for p in paragraphs] == [f"piece {n}" for n in range(1, len(paragraphs) + 1)]
    if len(text) > 1000:
        assert len(paragraphs) > 1


def test_one_long_block_is_cut_between_sentences():
    for p in split_lease(PROSE * 40):
        assert p.text.startswith("The ") and p.text.endswith(".")


@pytest.mark.parametrize("text", ["", "  \n\t "])
def test_an_empty_text_gives_nothing(text):
    assert split_lease(text) == []
