# The free word check that finds a lease, and what happens to text that is not one
# when the AI says that it is no agreement either: it is stopped before the
# expensive part, and the visitor can still have it checked.
#
# The cases where it is another kind of agreement are in test_any_agreement.py.
#
# Models are faked, see test_failures.py. No network, no cost.
# Run: python -m pytest tests/test_not_a_lease.py

import pytest

from test_export import downloads, pdf_text  # noqa: F401
from test_failures import FTC, ROOT, analyze, assert_full_report, click, map_of, models, page_text  # noqa: F401
from test_screen import choose, open_app, upload

import guardrails
import test_failures
from agreement_splitter import split_agreement

PA = (ROOT / "data/sample_docs/pa_lease_sample.txt").read_text(encoding="utf-8")
MOVIE_TERMS = """STREAMBOX TERMS AND CONDITIONS
1. RENTALS. When you rent a movie you have 48 hours to finish it. Renting a movie does not mean you own it.
2. PAYMENT. We charge your card when you rent. Rent is not refunded once the movie has started.
3. CHANGES. We may change these terms at any time. By using the service you accept the current terms.
"""
OTHER_TERMS = MOVIE_TERMS.replace("STREAMBOX", "FILMHUT")
LESSOR_LEASE = """AGREEMENT
1. PARTIES. The Lessor gives the use of the house at 12 Example Road to the Lessee for one year.
2. RENT. The Lessee pays the Lessor $900 on the first day of each month.
"""
ONE_CLAUSE = "Tenant shall pay a late fee of $50 if the rent is not received by the fifth day of the month."

NOT_AN_AGREEMENT = "This does not look like an agreement or a contract."
TICK = "Check it anyway."
MAY_BE_WRONG = "This may not be a lease, so these results may be wrong."
VISIT_MESSAGE = "You have used your 5 checks for this visit."


def paste(text, app=None):
    app = app or choose(open_app(), "Paste text")
    return app.text_area[0].set_value(text).run()


@pytest.fixture(autouse=True)
def the_ai_says_no(monkeypatch):
    """Here the AI calls everything that is not a lease "not an agreement"."""
    monkeypatch.setitem(test_failures.GOOD_REPLIES, "type", '{"type": "not an agreement"}')


def rated(models):  # noqa: F811
    """How many calls rated something. The small call about the type is not one."""
    return sum(node == "rater" for node, _ in models.calls)


def assert_whole_report(app, text):
    assert not app.exception
    assert [i for i, _ in map_of(app)] == [p.number for p in split_agreement(text)]


def errors(app):
    return [e.value for e in app.error]


def ticks(app):
    """[(label, ticked)] of every checkbox on the screen."""
    return [(c.label, c.value) for c in app.checkbox]


def tick(app):
    return app.checkbox[0].check().run()


def assert_blocked(app, models):  # noqa: F811
    assert not app.exception
    assert errors(app) == [NOT_AN_AGREEMENT]
    assert ticks(app) == [(TICK, False)]
    assert not map_of(app) and rated(models) == 0
    assert guardrails._runs["started"] == 0
    assert "analyses_started" not in app.session_state


def assert_normal(app, lease):
    assert_full_report(app, lease)
    assert errors(app) == [] and ticks(app) == []
    assert MAY_BE_WRONG not in page_text(app)


# --- which words count ---

GROUPS = [
    ["landlord", "lessor", "Landlords", "LESSORS", "landlord's"],
    ["tenant", "lessee", "renter", "tenants", "Lessees", "renters"],
    ["rent", "RENT", "rents"],
    ["lease", "rental agreement", "tenancy", "leases", "Rental  Agreements", "rental\nagreement", "tenancies"],
    ["premises", "dwelling", "apartment", "dwellings", "apartments"],
    ["security deposit", "Security Deposits", "security\n  deposit"],
    ["evict", "eviction", "evictions"],
    ["move-in", "move-out", "vacate", "Move-Ins", "move-outs", "move\u2011in", "move\u2013out"],
    ["sublet", "sublease", "sublets", "subleases"],
    ["occupant", "occupancy", "occupants", "occupancies"],
]


@pytest.mark.parametrize("group, word", [(n, word) for n, words in enumerate(GROUPS) for word in words])
def test_every_word_counts_for_its_own_group(group, word):
    others = [words[0] for n, words in enumerate(GROUPS) if n != group][:2]
    assert not guardrails.looks_like_a_lease(" / ".join(others))
    assert guardrails.looks_like_a_lease(" / ".join([*others, word]))


def test_there_are_10_groups_and_3_are_needed():
    assert len(guardrails.LEASE_WORDS) == 10
    assert guardrails.MIN_LEASE_WORDS == 3


@pytest.mark.parametrize("words", GROUPS)
def test_many_words_of_one_group_count_once(words):
    assert not guardrails.looks_like_a_lease(" / ".join(words * 3))


@pytest.mark.parametrize("word", ["parent", "current", "rental", "renting", "release", "leased", "lieutenants",
                                  "subtenant", "security", "deposit", "rental car agreement", "premise", "moving"])
def test_part_of_a_word_does_not_count(word):
    assert not guardrails.looks_like_a_lease(f"the landlord may evict / {word}")


def test_a_word_beside_a_form_blank_counts():
    assert guardrails.looks_like_a_lease("Landlord_______ Tenant_______ _rent_ $____")


# --- it only decides when a landlord or a tenant is named twice ---

APP_TERMS = """CALM APP TERMS
1. RENT. You may rent a course for a week. You may not sublease or sublet your account.
2. ENDING. When we close your account you must vacate the community premises at once.
"""


@pytest.mark.parametrize("words", ["landlord ... landlord", "Tenant and Landlord", "LESSOR / lessee's", "renters, renter", "Landlord____ Tenant____"])
def test_two_in_all_are_enough(words):
    assert guardrails.is_a_lease(f"{words}. The rent and the premises.")


@pytest.mark.parametrize("words", ["", "landlord", "one tenant", "parent, subtenant, tenancy, tenant", "renting a rental"])
def test_fewer_than_two_are_not(words):
    text = f"{words}. The rent, the premises, eviction and the sublease."
    assert guardrails.looks_like_a_lease(text) and not guardrails.is_a_lease(text)


def test_two_are_not_enough_without_the_other_words():
    assert not guardrails.is_a_lease("The landlord of the pub is not a tenant of this story.")


@pytest.mark.parametrize("answer, lease", [("terms and conditions", False), ("lease", True)])
def test_then_the_ai_is_asked(models, monkeypatch, answer, lease):  # noqa: F811
    assert guardrails.looks_like_a_lease(APP_TERMS)
    monkeypatch.setitem(test_failures.GOOD_REPLIES, "type", f'{{"type": "{answer}"}}')
    app = click(paste(APP_TERMS), "Analyze")
    assert [node for node, _ in models.calls].count("type") == 1
    assert ("Read as: terms and conditions" in page_text(app)) != lease
    assert MAY_BE_WRONG not in page_text(app)


def test_a_lease_chosen_by_hand_gets_no_new_warning(models):  # noqa: F811
    """Many real leases say Owner and Resident. The words decide less now, but the warning
    "this may not be a lease" is for the same texts as before."""
    text = "1. RENT. Resident pays the rent to Owner.\n2. USE. The premises are a home.\n3. ENDING. Resident may not sublet."
    assert MAY_BE_WRONG not in page_text(analyze_as_lease(text))


# --- the cases on the screen ---

@pytest.mark.parametrize("sample, lease", [("FTC sample lease", FTC), ("PA lease template", PA)], ids=["FTC", "PA"])
def test_both_samples_run_as_normal(models, downloads, sample, lease):  # noqa: F811
    app = click(open_app().selectbox[0].set_value(sample).run(), "Analyze")
    assert_normal(app, lease)
    assert MAY_BE_WRONG not in pdf_text(downloads[-1])


def test_a_lease_that_says_lessor_and_lessee_runs_as_normal(models):  # noqa: F811
    assert_normal(click(paste(LESSOR_LEASE), "Analyze"), LESSOR_LEASE)


@pytest.mark.parametrize("text", [MOVIE_TERMS, ONE_CLAUSE], ids=["movie terms", "one clause"])
def test_other_text_is_blocked_until_the_box_is_ticked(models, downloads, text):  # noqa: F811
    app = paste(text)
    assert errors(app) == [] and ticks(app) == [], "nothing is said before Analyze is clicked"
    app = click(app, "Analyze")
    assert_blocked(app, models)

    app = tick(app)
    assert ticks(app) == [(TICK, True)]
    assert rated(models) == 0, "the tick alone must not start a run"

    app = click(app, "Analyze")
    assert not app.exception
    assert len(map_of(app)) == len(split_agreement(text))
    assert "We read" in page_text(app)
    assert rated(models) and guardrails._runs["started"] == 1
    assert app.session_state["analyses_started"] == 1


def test_an_uploaded_file_is_checked_too(models):  # noqa: F811
    app = upload(choose(open_app(), "Upload my own"), MOVIE_TERMS.encode(), "terms.txt")
    assert_blocked(click(app, "Analyze"), models)


# --- a blocked try is free ---

def test_blocked_tries_use_up_nothing(models):  # noqa: F811
    app = paste(MOVIE_TERMS)
    for _ in range(7):
        app = click(app, "Analyze")
        assert_blocked(app, models)
    app = tick(app)
    for _ in range(5):  # all 5 checks of the visit are still there
        app = click(app, "Analyze")
        assert VISIT_MESSAGE not in errors(app)
    assert guardrails._runs["started"] == 5
    assert VISIT_MESSAGE in errors(click(app, "Analyze"))


# --- the tick belongs to one document ---

def test_the_tick_goes_away_when_the_document_changes(models):  # noqa: F811
    app = tick(click(paste(MOVIE_TERMS), "Analyze"))
    app = paste(OTHER_TERMS, app)
    assert ticks(app) == [] and errors(app) == []
    assert_blocked(click(app, "Analyze"), models)
    app = paste(MOVIE_TERMS, app)  # back to the text that was ticked before
    assert_blocked(click(app, "Analyze"), models)


def test_new_text_and_a_click_at_the_same_moment(models):  # noqa: F811
    """Typing and then clicking Analyze can reach the app as one step."""
    app = tick(click(paste(MOVIE_TERMS), "Analyze"))
    app.text_area[0].set_value(OTHER_TERMS)
    app = click(app, "Analyze")
    assert_blocked(app, models)
    assert_blocked(app.run(), models)


def test_the_tick_is_gone_after_looking_at_a_sample(models):  # noqa: F811
    app = upload(choose(open_app(), "Upload my own"), MOVIE_TERMS.encode(), "terms.txt")
    app = choose(tick(click(app, "Analyze")), "Try a sample")
    assert ticks(app) == [] and errors(app) == []
    app = upload(choose(app, "Upload my own"), MOVIE_TERMS.encode(), "terms.txt")
    assert_blocked(click(app, "Analyze"), models)


def test_the_tick_and_the_report_stay_while_the_document_does(models):  # noqa: F811
    app = click(tick(click(paste(MOVIE_TERMS), "Analyze")), "Analyze")
    app = app.download_button[0].click().run()
    assert_whole_report(app, MOVIE_TERMS)
    assert ticks(app) == [(TICK, True)]
    # without the tick it is blocked again, and the finished report stays
    calls = len(models.calls)
    app = click(app.checkbox[0].uncheck().run(), "Analyze")
    assert_whole_report(app, MOVIE_TERMS)
    assert len(models.calls) == calls and guardrails._runs["started"] == 1


def test_the_tick_stays_when_a_run_fails(models, monkeypatch):  # noqa: F811
    import raters

    def refuse(*args, **kwargs):
        raise raters.TooManyParagraphs("too many")

    monkeypatch.setattr(raters, "rate_agreement", refuse)
    app = click(tick(click(paste(MOVIE_TERMS), "Analyze")), "Analyze")
    assert "too many" in errors(app)
    assert ticks(app.run()) == [(TICK, True)]


# --- when only the visitor says that it is a lease, the lease report says so at the top ---

def analyze_as_lease(text):
    app = paste(text)
    return click(app.selectbox(key="kind").set_value("Lease").run(), "Analyze")


def test_the_screen_and_the_pdf_say_it_above_the_result(models, downloads):  # noqa: F811
    app = analyze_as_lease(MOVIE_TERMS)
    shown = [str(getattr(e, "value", "")) for e in app.main]
    report = shown.index("2. Your report")
    headline = next(n for n, value in enumerate(shown) if value.startswith("#### We read"))
    assert report < shown.index(MAY_BE_WRONG) < headline
    text = pdf_text(downloads[-1])
    assert text.count(MAY_BE_WRONG) == 1
    assert text.index("Analyzed in") < text.index(MAY_BE_WRONG) < text.index("We read all")


def test_it_is_not_said_twice(models, downloads):  # noqa: F811
    """No usual topic was found either, which has a note of its own."""
    from test_failures import rows
    models.reply = lambda node, provider, text: rows(text, topics=["other"])
    app = analyze_as_lease(MOVIE_TERMS)
    for text in (page_text(app), pdf_text(downloads[-1])):
        assert MAY_BE_WRONG in text and "This document may not be a lease." not in text


# --- too short and too long come first ---

@pytest.mark.parametrize("text, message", [
    ("Rent a movie.", "This text is empty or too short to check."),
    ("rent a movie " * 8_000, "This document is too long. It has 104,000 characters, "
                              "and ClauseGuard can read up to 100,000."),
], ids=["short", "long"])
def test_the_length_messages_come_first(models, text, message):  # noqa: F811
    app = click(paste(text), "Analyze")
    assert errors(app) == [message]
    assert ticks(app) == [] and models.calls == []


# --- plain pytest ---

def test_plain_pytest_only_collects_the_tests_folder(pytestconfig):
    """Without this, evaluation/final_test.py is picked up because of its name."""
    assert pytestconfig.getini("testpaths") == ["tests"]
