# Whatever the model does, every paragraph of the lease comes back exactly once,
# in lease order: rated, or openly "not checked".
#
# Models are faked. No network, no cost.
# Run: python -m pytest tests/test_raters.py

import json
import re
import sys
import threading

import pytest
from langchain_core.messages import AIMessage
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI

from test_failures import ROOT, rate_limit  # also sets fake keys
from test_splitter import BOSTON, FTC, UNDER_MAIN

import graph

sys.path.append(str(ROOT / "src" / "rag"))
import raters  # noqa: E402
from lease_topics import TOPICS  # noqa: E402
from llm import fallback_run  # noqa: E402
from splitter import Paragraph, split_lease  # noqa: E402

BOTH = pytest.mark.parametrize("way", ["A", "B"])
FIVE = [Paragraph(str(n), f"{n}. Paragraph number {n}.") for n in range(1, 6)]
DEPOSIT = "security deposit terms"


def row(id, label="neutral", harm=None, topic="other", reason="A reason."):
    return {"id": id, "label": label, "harm": harm, "topic": topic, "reason": reason}


@pytest.fixture
def model(monkeypatch):
    """A model that rates everything it is asked, unless a test changes it.

    model.reply(ids, attempt) returns rows, raw text or an exception. attempt is 1
    the first time these ids are asked. model.calls lists every call.
    """
    class Model:
        calls, lock = [], threading.Lock()

        @staticmethod
        def reply(ids, attempt):
            return [row(i) for i in ids]

    Model.calls = []

    def invoke_on(provider):
        def invoke(self, prompt, config=None, **kwargs):
            system, human = prompt.to_messages()
            ids = re.findall(r'<paragraph id="(.*?)">', human.content)
            with Model.lock:
                attempt = 1 + sum(c["provider"] == provider and set(ids) <= set(c["ids"]) for c in Model.calls)
                Model.calls.append({"provider": provider, "ids": ids, "system": system.content,
                                    "human": human.content, "model": self})
            answer = Model.reply(ids, attempt)
            if isinstance(answer, Exception):
                raise answer
            return AIMessage(content=answer if isinstance(answer, str) else json.dumps(answer))
        return invoke

    monkeypatch.setattr(ChatOpenAI, "invoke", invoke_on("openrouter"))
    monkeypatch.setattr(ChatGroq, "invoke", invoke_on("groq"))
    return Model


def rate(paragraphs, way):
    """Rate, and check the promise that holds whatever happened."""
    result = raters.rate_lease(paragraphs, way)
    assert [(r.id, r.text) for r in result.ratings] == [tuple(p) for p in paragraphs]
    for r in result.ratings:
        assert r.label in (None, "concerning", "neutral", "favorable")
        assert r.harm is None or (r.label == "concerning" and r.harm in raters.HARMS)
    return result


def labels(result):
    return {r.id: r.label for r in result.ratings}


def kinds(result):
    return [(p["kind"], p["ids"]) for p in result.problems]


# --- a normal run ---

@BOTH
@pytest.mark.parametrize("text", [FTC, BOSTON], ids=["FTC", "Boston"])
def test_every_paragraph_of_a_real_lease_is_rated(model, way, text):
    paragraphs = split_lease(text)
    result = rate(paragraphs, way)
    assert set(labels(result).values()) == {"neutral"}
    assert result.problems == []
    assert len(model.calls) == (len(paragraphs) if way == "A" else 1)


@BOTH
def test_what_a_rating_holds(model, way):
    model.reply = lambda ids, attempt: [
        row(i, "concerning", "home", DEPOSIT, "You could lose your home.") if i == "2" else row(i) for i in ids]
    result = rate(FIVE, way)
    assert result.ratings[1] == raters.Rating("2", FIVE[1].text, "concerning", "home", DEPOSIT,
                                              "You could lose your home.")
    assert result.ratings[0].harm is None


@BOTH
def test_nothing_to_rate(model, way):
    assert rate([], way) == ([], [])
    assert model.calls == []


# --- the setting ---

def test_the_setting_chooses_the_way(model, monkeypatch):
    for way, calls in (("A", 5), ("B", 1)):
        model.calls.clear()
        monkeypatch.setenv("CLAUSEGUARD_RATER", way)
        raters.rate_lease(FIVE)
        assert len(model.calls) == calls


@pytest.mark.parametrize("value", [None, "", "C"])
def test_there_is_no_default_way(model, monkeypatch, value):
    monkeypatch.delenv("CLAUSEGUARD_RATER", raising=False)
    if value is not None:
        monkeypatch.setenv("CLAUSEGUARD_RATER", value)
    with pytest.raises(ValueError, match="CLAUSEGUARD_RATER"):
        raters.rate_lease(FIVE)
    assert model.calls == []


# --- a skipped paragraph ---

@BOTH
def test_a_skipped_paragraph_is_asked_once_more(model, way):
    model.reply = lambda ids, attempt: [row(i) for i in ids if i != "3" or attempt == 2]
    result = rate(FIVE, way)
    assert None not in labels(result).values()
    assert [c["ids"] for c in model.calls][-1] == ["3"]
    assert len(model.calls) == (6 if way == "A" else 2)


@BOTH
def test_a_paragraph_skipped_twice_is_not_checked(model, way):
    model.reply = lambda ids, attempt: [row(i) for i in ids if i != "3"]
    result = rate(FIVE, way)
    assert [i for i, label in labels(result).items() if label is None] == ["3"]
    assert ("not_checked", ["3"]) in kinds(result)
    assert sum("3" in c["ids"] for c in model.calls) == 2, "once more, and no more than that"


# --- a repeated paragraph ---

@BOTH
@pytest.mark.parametrize("order", [1, -1])
def test_a_repeated_paragraph_keeps_its_worst_rating(model, way, order):
    model.reply = lambda ids, attempt: [r for i in ids for r in (
        [row(i), row(i, "concerning", "fixed_cost"), row(i, "concerning", "home", reason="Worst."),
         row(i, "favorable")][::order] if i == "4" else [row(i)])]
    result = rate(FIVE, way)
    assert (result.ratings[3].label, result.ratings[3].harm, result.ratings[3].reason) == (
        "concerning", "home", "Worst.")
    assert ("repeated", ["4"]) in kinds(result)


# --- an invented id ---

@BOTH
def test_an_invented_id_is_reported_and_never_used(model, way):
    model.reply = lambda ids, attempt: [row(i) for i in ids] + [row("99", "concerning", "home")]
    result = rate(FIVE, way)
    assert set(labels(result).values()) == {"neutral"}
    assert ("unknown_id", ["99"]) in kinds(result)


@BOTH
def test_an_invented_id_in_place_of_a_real_one(model, way):
    model.reply = lambda ids, attempt: [row("5(Z)" if i == "5" else i) for i in ids]
    result = rate(FIVE, way)
    assert labels(result)["5"] is None
    assert ("not_checked", ["5"]) in kinds(result)


def test_a_rating_for_a_paragraph_that_was_not_asked_is_not_used(model):
    """In way A the model also sees the lead-in of 8, but only 8(C) is asked."""
    model.reply = lambda ids, attempt: [row(i) for i in ids] + ([row("1", "concerning", "home")] if ids == ["2"] else [])
    assert labels(rate(FIVE, "A"))["1"] == "neutral"


@pytest.mark.parametrize("written", ["9(B)", "9 (B)", " 9(b) ", "9(B).", "Section 9(B)", "paragraph 9(B)"])
def test_an_id_written_a_little_differently(model, written):
    paragraphs = [Paragraph("9(A)", "A."), Paragraph("9(B)", "B.")]
    model.reply = lambda ids, attempt: [row("9(A)"), row(written, "concerning", "right")]
    assert labels(rate(paragraphs, "B")) == {"9(A)": "neutral", "9(B)": "concerning"}


def test_an_id_given_as_a_number(model):
    model.reply = lambda ids, attempt: [row(int(i)) for i in ids]
    assert None not in labels(rate(FIVE, "B")).values()


# --- a cut-off or unreadable reply ---

def test_a_cut_off_reply_keeps_what_is_complete_and_asks_for_the_rest(model):
    def reply(ids, attempt):
        text = json.dumps([row(i, reason='It says "}" and [this].') for i in ids])
        return text[:text.index('"id": "4"') + 30] if len(ids) == 5 else text

    model.reply = reply
    result = rate(FIVE, "B")
    assert None not in labels(result).values()
    assert [c["ids"] for c in model.calls] == [["1", "2", "3", "4", "5"], ["4", "5"]]


@BOTH
def test_every_place_a_reply_can_be_cut(model, way):
    full = json.dumps([row(p.id, "concerning", "home") for p in FIVE])
    for end in range(0, len(full), 7):
        model.reply = lambda ids, attempt: full[:end]
        result = rate(FIVE, way)
        complete = full[:end].count("}")
        if way == "B":
            assert sum(label is not None for label in labels(result).values()) == complete


@BOTH
@pytest.mark.parametrize("text", ["", "I cannot help with that.", "null", "[]", "[1, 2]", '"3"', "{", '{"id": ',
                                  '[{"id": null, "label": "neutral"}]', '[{"id": ["1"], "label": "neutral"}]',
                                  '[{"id": "1", "label": ["neutral"]}]', '[{"id": "1"}]', "[" * 5000])
def test_an_unreadable_reply_leaves_everything_not_checked(model, way, text):
    model.reply = lambda ids, attempt: text
    result = rate(FIVE, way)
    assert set(labels(result).values()) == {None}
    assert ("not_checked", ["1", "2", "3", "4", "5"]) in kinds(result)


@BOTH
@pytest.mark.parametrize("wrap", ["```json\n{}\n```", "Here is the list [as asked]: {}\nDone.",
                                  '<think>maybe {{"id": "1", "label": "favorable"}}</think>{}', '{{"ratings": {}}}'])
def test_a_wrapped_reply_is_still_read(model, way, wrap):
    model.reply = lambda ids, attempt: wrap.format(json.dumps([row(i) for i in ids]))
    result = rate(FIVE, way)
    assert set(labels(result).values()) == {"neutral"}
    assert result.problems == []


def test_a_draft_is_not_an_answer_when_the_thinking_was_cut_off(model):
    model.reply = lambda ids, attempt: '<think>first idea: ' + json.dumps([row(i, "favorable") for i in ids])
    assert set(labels(rate(FIVE, "B")).values()) == {None}


# --- a failed call ---

@BOTH
def test_a_failed_call_is_asked_once_more(model, way):
    model.reply = lambda ids, attempt: rate_limit() if attempt == 1 and "3" in ids else [row(i) for i in ids]
    result = rate(FIVE, way)
    assert None not in labels(result).values()


@BOTH
def test_when_every_call_fails_every_paragraph_is_still_there(model, way):
    model.reply = lambda ids, attempt: rate_limit()
    result = rate(FIVE, way)
    assert set(labels(result).values()) == {None}
    assert "failed_call" in [kind for kind, _ in kinds(result)]


def test_one_failed_call_does_not_touch_the_others(model):
    model.reply = lambda ids, attempt: rate_limit() if ids == ["3"] else [row(i) for i in ids]
    assert [i for i, label in labels(rate(FIVE, "A")).items() if label is None] == ["3"]


@BOTH
def test_the_backup_model_and_its_warning_still_work(model, way):
    def reply(ids, attempt):
        return rate_limit() if model.calls[-1]["provider"] == "openrouter" else [row(i) for i in ids]

    # one worker at a time, so that calls[-1] is this call
    model.reply = reply
    with fallback_run() as fallbacks:
        result = rate(FIVE[:1], way)
    assert labels(result) == {"1": "neutral"}
    assert [(f["label"], f["used"]) for f in fallbacks] == [("rater", "openai/gpt-oss-120b")]


def test_worker_threads_know_that_gemini_failed_in_this_run(model, monkeypatch):
    monkeypatch.setattr(raters, "WORKERS", 1)
    model.reply = lambda ids, attempt: (
        rate_limit() if model.calls[-1]["provider"] == "openrouter" else [row(i) for i in ids])
    with fallback_run():
        rate(FIVE, "A")
    assert [c["provider"] for c in model.calls] == ["openrouter"] + ["groq"] * 5


# --- a rating with something missing ---

@BOTH
def test_an_incomplete_rating_is_asked_once_more(model, way):
    model.reply = lambda ids, attempt: [
        row(i, "concerning", "wrong word" if attempt == 1 else "right", reason="New." if attempt == 2 else "Old.")
        for i in ids]
    result = rate(FIVE, way)
    assert {(r.harm, r.reason) for r in result.ratings} == {("right", "New.")}


@BOTH
def test_a_concern_is_kept_even_when_the_rest_never_comes(model, way):
    model.reply = lambda ids, attempt: [{"id": i, "label": "concerning"} for i in ids]
    result = rate(FIVE, way)
    assert {tuple(r[2:]) for r in result.ratings} == {("concerning", None, None, None)}
    assert ("incomplete", ["1", "2", "3", "4", "5"]) in kinds(result)


@BOTH
def test_a_second_answer_cannot_talk_a_concern_away(model, way):
    model.reply = lambda ids, attempt: [
        {"id": i, "label": "concerning"} if attempt == 1 else row(i, "neutral") for i in ids]
    assert set(labels(rate(FIVE, way)).values()) == {"concerning"}


@BOTH
def test_harm_on_a_paragraph_that_is_not_concerning_is_dropped(model, way):
    model.reply = lambda ids, attempt: [row(i, "favorable", "home") for i in ids]
    result = rate(FIVE, way)
    assert {(r.label, r.harm) for r in result.ratings} == {("favorable", None)}
    assert result.problems == []


def test_capital_letters_do_not_matter(model):
    model.reply = lambda ids, attempt: [row(i, "Concerning", "HOME", DEPOSIT.title()) for i in ids]
    assert {tuple(r[2:5]) for r in rate(FIVE, "B").ratings} == {("concerning", "home", DEPOSIT)}


# --- what the model is sent ---

def sent(model, id):
    return next(c["human"] for c in model.calls if c["ids"] == [id])


def test_way_a_sends_the_lead_in_as_context(model):
    rate(split_lease(BOSTON), "A")
    text = sent(model, "8(C)")
    context = re.search(r"<context>(.*?)</context>", text, re.DOTALL).group(1)
    assert "Resident agrees to:" in context and "8.  RESIDENT OBLIGATIONS" in context
    assert text.index("</context>") < text.index("<paragraph")
    assert "Keep the Apartment" in text and "Keep the Apartment" not in context
    assert "<context>" not in sent(model, "8"), "the lead-in itself is rated once, on its own"
    assert "<context>" not in sent(model, "9(B)"), "section 9 has no lead-in"
    assert "<context>" not in sent(model, "12")


def test_a_lead_in_works_for_dotted_numbers_too(model):
    rate(split_lease(UNDER_MAIN), "A")
    assert "agrees to these rules:</context>" in sent(model, "4.2")


def test_only_the_lead_in_of_a_long_section_is_context(model):
    prose = "\n\n".join(f"Plain paragraph {n}." for n in range(5))
    rate([Paragraph("7", f"7. REPAIRS\n\n{prose}\n\nThe tenant must also:"), Paragraph("7(A)", "A. Paint.")], "A")
    context = re.search(r"<context>(.*?)</context>", sent(model, "7(A)"), re.DOTALL).group(1)
    assert context == "7. REPAIRS\n\nThe tenant must also:"


def test_way_b_sends_the_whole_lease_once(model):
    paragraphs = split_lease(BOSTON)
    rate(paragraphs, "B")
    [call] = model.calls
    assert call["ids"] == [p.id for p in paragraphs]
    assert "<context>" not in call["human"], "every lead-in is already there as a paragraph"
    assert all(p.text in call["human"] for p in paragraphs)


def test_way_b_adds_the_lead_in_when_it_asks_again(model):
    model.reply = lambda ids, attempt: [row(i) for i in ids if i != "8(C)" or attempt == 2]
    rate(split_lease(BOSTON), "B")
    assert "Resident agrees to:" in sent(model, "8(C)")


def test_both_ways_use_the_same_rules_model_and_temperature(model):
    rate(FIVE, "A")
    rate(FIVE, "B")
    assert len({c["system"] for c in model.calls}) == 1
    assert {(c["model"].model_name, c["model"].temperature) for c in model.calls} == {("google/gemini-3.6-flash", 0)}


def test_a_long_reply_has_room(model):
    rate(split_lease(BOSTON), "B")
    rate(FIVE[:1], "A")
    long, short = [c["model"].max_tokens for c in model.calls]
    assert long >= 85 * 300 and short >= 2048


def test_braces_in_a_lease_are_just_text(model):
    paragraphs = [Paragraph("1", "1. Pay {amount} and {{more}} by { date.")]
    assert labels(rate(paragraphs, "B")) == {"1": "neutral"}
    assert paragraphs[0].text in model.calls[0]["human"]


# --- the prompt ---

def test_the_ranking_order_is_the_one_in_the_brief():
    assert raters.HARMS == ("home", "open_cost", "right", "landlord_alone", "fixed_cost")
    assert re.findall(r"^- (\w+): (?:they|the landlord)", raters.load_rules(), re.MULTILINE) == list(raters.HARMS)


def test_the_topics_are_the_eight_the_app_uses_today():
    assert list(TOPICS) == graph.LEASE_CONCERN_CATEGORIES
    rules = raters.load_rules()
    assert all(f"\n- {topic}\n" in rules for topic in TOPICS)
    assert "{" not in rules.split("[{")[0], "a placeholder was left in"


def test_the_live_app_still_uses_v6():
    import classify_clause
    assert classify_clause.PROMPT_VERSION == "v6"
