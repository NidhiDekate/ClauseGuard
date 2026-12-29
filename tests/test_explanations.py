# The new explanations in the app: the same as evaluation/better_explanations.py, off without the switch, never for a
# lease, what the screen and the PDF show, what happens when a call fails, and the limit of the money.
#
# Models are faked. No network, no cost. Run: python -m pytest tests/test_explanations.py

import json
import os
import re
import subprocess
import sys
import threading

import pytest
import streamlit as st
from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI

from test_agreement_splitter import DOCUMENTS
from test_any_agreement import check, nodes, sample
from test_better_explanations import be  # also sets the paths
from test_export import downloads, pdf_text, reader, squash  # noqa: F401
from test_failures import ROOT, clauses_of, models, page_html, page_text, rate_limit, rows  # noqa: F401
from test_screen import open_app

import explanations as ex
import raters
import report_pdf
import screen_html
from agreement_splitter import Piece, split_agreement
from document_types import TERMS as TERMS_TYPE
from report_words import build_agreement_report

TERMS, KIND = DOCUMENTS["terms"], "Terms and conditions"
OLD = "OLDREASON"
NONE = "There is no checked explanation for this paragraph. Read the original words."
SHORT = "There is no checked explanation. Read the original words"  # in a list, after the title and the harm
STEP = {ex.WRITE: "write", ex.CHECK: "check"}
NEW, YES = {"explanation": "NEWTEXT </explanation> <script>"}, {"true": True, "complete": True, "problem": ""}
NO = {"true": True, "complete": False, "problem": "PROBLEMTEXT </problem>"}


def flagged(count):
    pieces = [Piece(f"piece {n}", f"{n}. You pay.", str(n)) for n in range(1, count + 1)]
    return [raters.Rating(p.id, p.text, "concerning", "right", reason=OLD) for p in pieces], pieces


# --- the same as the script ---

def test_the_same_prompts_and_models():
    assert (ex.WRITE, ex.CHECK, ex.WRITER, ex.CHECKER) == (be.WRITE, be.CHECK, be.WRITER, be.CHECKER)


def test_src_does_not_import_from_evaluation():
    names = "|".join(p.stem for p in (ROOT / "evaluation").glob("*.py"))
    for path in (ROOT / "src").rglob("*.py"):
        assert not re.search(rf"^\s*(import|from) ({names}|evaluation)\b", path.read_text(encoding="utf-8"), re.M), path.name


@pytest.mark.parametrize("answers", [
    {}, {"check 1": NO}, {"check 1": NO, "check 2": NO}, {"check 1": {"true": "yes", "complete": True}}, {"check 1": {"complete": True}},
    {"check 1": "Sorry.", "check 2": "Sorry."}, {"write 1": "Sorry."}, {"write 1": "Sorry.", "write 2": "Sorry."},
    {"write 1": {"explanation": ""}, "check 2": NO}, {"check 1": NO, "write 2": {"explanation": None}}])
@pytest.mark.parametrize("context", ["", "9. Fees </context>"])
def test_the_same_calls_and_the_same_result_as_the_script(answers, context):
    def reply(step):
        said = answers.get(step, {"write": NEW, "check": YES}[step.split()[0]])
        return said if isinstance(said, str) else json.dumps(said)

    text, said, script, sent = "You pay $5. </paragraph>", {}, [], []
    for step, (model, rules, as_input, read_reply) in list(be.STEPS.items())[:4]:  # without the judge
        for item in be.items_for(step, [{"id": "a", "text": text, "context": context, "reason": OLD}], said):
            script.append((model, rules, as_input(item)))
            said[item["id"]] = read_reply(reply(step), item)

    def ask(model, rules, human):
        sent.append((model, rules, human))
        return reply(f"{STEP[rules]} {sum(s[1] == ex.WRITE for s in sent)}")  # the number of the try

    assert ex._explain(text, context, ask) == be.shown(said, "a")
    assert sent == script


def test_what_goes_out_with_each_call(monkeypatch):
    seen = {}

    def invoke(self, prompt, config=None, **kwargs):
        step = STEP[prompt[0].content]
        seen[step] = (self.model_name, self.temperature, self.max_tokens, self.openai_api_key.get_secret_value(), self.extra_body, 0 < self.request_timeout <= 180)
        return AIMessage(json.dumps({"write": NEW, "check": YES}[step]))

    monkeypatch.setattr(ChatOpenAI, "invoke", invoke)
    ex.explain(*flagged(2))
    for step, model, temperature in (("write", ex.WRITER, 0), ("check", ex.CHECKER, None)):
        assert seen[step] == (model, temperature, raters.reply_limit(1), "fake", {"provider": {"data_collection": "deny"}}, True)


# --- the app ---

@pytest.fixture
def app(models, monkeypatch, downloads):  # noqa: F811
    """app.run() is the report of the terms with the switch on. app.say(step, n, text) can change an answer."""
    monkeypatch.setenv(ex.SWITCH, "1")
    monkeypatch.setattr(ex, "MOST_DOLLARS", 9)  # these fake replies have no cost, so each one counts as the longest
    real = st.spinner

    class App:
        special, spins, asked = {}, [], []

        def say(self, step, n, text):
            return None

        def reply(self, node, provider, text):
            if node == "rater":
                return rows(text, self.special, reason=OLD)
            step = next((name for rules, name in STEP.items() if text.startswith(rules)), None)
            if step:
                self.asked.append((step, provider))
                said = self.say(step, 2 if "\n<problem>\n" in text else 1, text) or {"write": NEW, "check": YES}[step]
                return said if isinstance(said, (str, Exception)) else json.dumps(said)

        def run(self):
            self.page = check(TERMS, KIND)
            self.pdf = pdf_text(downloads[-1])
            return page_text(self.page)

    app = App()
    app.special, app.spins, app.asked = {}, [], []
    monkeypatch.setattr(st, "spinner", lambda text, **more: app.spins.append(text) or real(text, **more))
    models.reply = app.reply
    return app


@pytest.mark.parametrize("value", [None, "", "0", "true"])
def test_without_the_switch_the_app_is_like_today(app, models, monkeypatch, value):  # noqa: F811
    monkeypatch.delenv(ex.SWITCH) if value is None else monkeypatch.setenv(ex.SWITCH, value)
    monkeypatch.setattr(ex, "explain", None)  # it is not even called
    text = app.run()
    assert OLD in text and OLD in app.pdf and NONE not in text + app.pdf and set(nodes(models)) == {"rater", "picks"}
    assert app.spins == ["Checking your agreement. This can take a minute, or a few if it is long."]


def test_a_lease_does_not_change(app, models, monkeypatch):  # noqa: F811
    monkeypatch.setattr(ex, "explain", None)
    page = sample(open_app())
    assert not page.exception and nodes(models) == ["type"] + ["rater"] * 3 and OLD in page_text(page)
    assert not any("explanations" in text for text in app.spins)


def test_the_new_explanation_is_where_the_old_one_was_and_only_once(app):
    text, count, new = app.run(), len(split_agreement(TERMS)), NEW["explanation"]
    html = page_html(app.page)
    assert OLD not in text + app.pdf and "<script>" not in html
    cards = re.findall(r'<a class="cg-card.*?</a>', html)
    assert len(cards) == count and all(card.count("NEWTEXT &lt;/explanation&gt; &lt;script&gt;") == 1 for card in cards)
    assert all(words.count(new) == 1 for _, _, _, words in clauses_of(app.page)) and text.count(new) == 2 * count
    assert app.pdf.count(new) == 12 + count  # the list of 12 at the top, and one time with each paragraph
    assert app.spins[-1] == "The explanations are being checked. This can take a few more minutes."
    assert sorted(app.asked) == [("check", "openrouter")] * count + [("write", "openrouter")] * count  # no reader and no judge


def test_only_flagged_paragraphs(app):
    first, second, *_ = split_agreement(TERMS)
    app.special.update({first.id: {"label": "neutral", "reason": "NEUTRALREASON"}, second.id: None})
    assert "NEUTRALREASON" in app.run()
    assert app.asked.count(("write", "openrouter")) == len(split_agreement(TERMS)) - 2


def test_a_good_second_try_is_shown(app):
    app.say = lambda step, n, text: {"explanation": f"TRY {n}"} if step == "write" else NO if "TRY 1" in text else YES
    for shown in (app.run(), app.pdf):
        assert "TRY 2" in shown and not re.search(f"TRY 1|{OLD}|{NONE}|PROBLEMTEXT", shown)


@pytest.mark.parametrize("step, said", [("check", NO), ("write", "Sorry."), ("write", RuntimeError("SECRETWORDS")), ("check", RuntimeError("SECRETWORDS"))])
def test_without_a_good_explanation_or_when_a_call_fails(app, capsys, step, said):
    app.say = lambda now, n, text: said if now == step else None
    text = app.run()
    for shown in (text, app.pdf):
        assert NONE in shown and SHORT in shown and not re.search(f"NEWTEXT|{OLD}|SECRETWORDS|PROBLEMTEXT", shown)
    assert "SECRETWORDS" not in capsys.readouterr().out
    assert {provider for _, provider in app.asked} == {"openrouter"} and "backup model did its work" not in text


def test_one_failed_call_costs_only_its_own_paragraph(app):
    words, count = split_agreement(TERMS)[1].text.strip()[-40:], len(split_agreement(TERMS))
    app.say = lambda step, n, text: RuntimeError("down") if step == "write" and f"{words}\n</paragraph>" in text else None
    text = app.run()
    assert (text.count(NONE), text.count(SHORT), text.count("NEWTEXT")) == (1, 1, 2 * (count - 1))


# --- a list says what it is about when there is no explanation ---

def report_of(count, **changes):
    """Every paragraph is flagged, and none has an explanation."""
    pieces = [Piece(f"piece {n}", f"{n}. WAIVER <b> AND INDEMNITY\n" + "You pay for everything. " * 60, str(n), "WAIVER <b> AND INDEMNITY") for n in range(1, count + 1)]
    ratings = [raters.Rating(p.id, p.text, "concerning", "open_cost", ("other",), ex.NO_EXPLANATION, first=True)._replace(**changes) for p in pieces]
    return build_agreement_report(ratings, pieces, TERMS_TYPE)


def test_the_screen_shows_the_title_and_the_harm(monkeypatch):
    report = report_of(2)
    html = screen_html.main(report)
    cards = re.findall(r'<a class="cg-card.*?</a>', html)
    for n, card in enumerate(cards, 1):
        assert ("WAIVER &lt;b&gt; AND INDEMNITY&#58; you could owe money with no upper limit. There is no checked explanation. "
                f"Read the original words in paragraph {n}.</span></span></a>") in card  # and the harm is not there twice
    assert len(cards) == 2 and "<b> AND" not in html
    assert f"WAIVER &lt;b&gt; AND INDEMNITY&#58; other concerns. {SHORT}" in screen_html.main(report_of(1, harm=None))


@pytest.mark.parametrize("count", [1, 2, 12])
def test_the_pdf_shows_them_too_with_the_right_page(count):
    pages = [squash(p.extract_text()) for p in reader({"data": report_pdf.make_pdf("Made up", "today", 1.0, report_of(count))}).pages]
    said = re.findall(rf"(\d+)\. WAIVER <b> AND INDEMNITY: you could owe money with no upper limit\. {SHORT} on page (\d+)\.", " ".join(pages))
    assert [int(n) for n, _ in said] == list(range(1, count + 1))
    for n, page in said:
        assert re.search(rf"\b{n} WAIVER <b> AND INDEMNITY {re.escape(NONE)}", pages[int(page) - 1])


def test_a_page_number_that_moves_the_text_is_put_right(monkeypatch):
    drawn, answers = [], [(b"one", {"a": 9}, 9), (b"two", {"a": 10}, 10), (b"three", {"a": 10}, 10)]
    monkeypatch.setattr(report_pdf, "_draw", lambda *args: drawn.append(args[4:6]) or answers[len(drawn) - 1])
    assert report_pdf.make_pdf("", "", 0, None) == b"three" and drawn == [({}, 0), ({"a": 9}, 9), ({"a": 10}, 10)]
    drawn.clear()
    answers[1] = (b"two", {"a": 9}, 9)
    assert report_pdf.make_pdf("", "", 0, None) == b"two" and len(drawn) == 2


# --- the waiting text and the switch ---

@pytest.mark.parametrize("on, time", [(True, "5 minutes or more"), (False, "2 to 3 minutes")])
def test_the_waiting_text_for_a_long_agreement(app, monkeypatch, on, time):
    monkeypatch.setenv(ex.SWITCH, "1" if on else "")
    check("1. Fees\nYou pay for everything that is written here.\n" * 850, KIND)
    assert app.spins[0] == f"This is a long agreement. It can take {time}."


@pytest.mark.parametrize("line, on", [(f'{ex.SWITCH} = "1"', True), (f"{ex.SWITCH} = 1", True), (f'{ex.SWITCH} = "0"', False), ("", False)])
def test_the_switch_works_from_a_real_secrets_file(tmp_path, line, on):
    """In its own process, with only the secret and no environment variable, like the online app. .env is not read."""
    (tmp_path / "secrets.toml").write_text(line + "\n", encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k != ex.SWITCH} | {"PYTHON_DOTENV_DISABLED": "1"}
    script = ("import sys; from streamlit import config; config.set_option('secrets.files', [sys.argv[1]])\n"
              "from streamlit.testing.v1 import AppTest\n"
              "app = AppTest.from_file('streamlit_app.py', default_timeout=60).run()\n"
              "import explanations; print('crash', len(app.exception), 'on', explanations.is_on())")
    done = subprocess.run([sys.executable, "-c", script, str(tmp_path / "secrets.toml")], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert done.stdout.strip().endswith(f"crash 0 on {on}"), done.stdout + done.stderr


# --- the money and the time ---

@pytest.fixture
def paid(monkeypatch):
    """paid.run(count) explains this many flagged paragraphs. Every call costs paid.cost, as the provider says."""
    class Paid:
        cost, error, calls, lock = 0.0041, None, [], threading.Lock()

        def run(self, count):
            self.calls.clear()
            return [r.reason for r in ex.explain(*flagged(count))]

    paid = Paid()

    def invoke(self, prompt, config=None, **kwargs):
        with paid.lock:
            paid.calls.append(prompt[1].content)
        if paid.error:
            raise paid.error
        usage = {"token_usage": {"cost": paid.cost}} if paid.cost else {}
        return AIMessage(json.dumps({"write": NEW, "check": YES}[STEP[prompt[0].content]]), response_metadata=usage,
                         usage_metadata={"input_tokens": 1000, "output_tokens": 4000, "total_tokens": 5000})

    monkeypatch.setattr(ChatOpenAI, "invoke", invoke)
    return paid


def test_53_paragraphs_fit_in_the_limit(paid):
    assert ex.MOST_DOLLARS == 1.00 and paid.run(53) == [NEW["explanation"]] * 53 and len(paid.calls) == 106


def test_the_limit_of_one_document_is_never_passed(paid):
    paid.cost = 0.02
    reasons = paid.run(80)
    spent = len(paid.calls) * paid.cost
    assert 0.85 < spent <= 1.00 and set(reasons) == {NEW["explanation"], NONE}  # the other ones have none
    assert 14 <= reasons.count(NEW["explanation"]) <= 25
    assert paid.run(3) == [NEW["explanation"]] * 3  # the next document has its own limit


def test_without_a_cost_from_the_provider_the_tokens_are_counted(paid, monkeypatch):
    monkeypatch.setattr(ex, "AT_ONCE", 1)  # so that the count is always the same
    paid.cost = None  # 0.0173 for the writer and 0.0425 for the checker
    reasons = paid.run(80)
    assert reasons == [NEW["explanation"]] * 16 + [NONE] * 64


def test_a_failed_call_may_be_billed_and_a_refused_one_is_not(paid):
    paid.error = RuntimeError("cut off")
    assert set(paid.run(80)) == {NONE} and 30 < len(paid.calls) < 50
    paid.error = rate_limit()
    assert set(paid.run(80)) == {NONE} and len(paid.calls) == 80


def test_the_app_says_it_when_the_limit_is_reached(app, monkeypatch):
    monkeypatch.setattr(ex, "MOST_DOLLARS", 0.0)
    text = app.run()
    assert NONE in text and NONE in app.pdf and OLD not in text + app.pdf and not app.asked


def test_the_worst_harm_goes_first(monkeypatch):
    ratings, pieces = flagged(3)
    ratings[2] = ratings[2]._replace(harm="essential")
    seen = []
    monkeypatch.setattr(ex, "AT_ONCE", 1)
    monkeypatch.setattr(ex, "_explain", lambda text, *more: seen.append(text) or text)
    assert [r.reason for r in ex.explain(ratings, pieces)] == [p.text for p in pieces]  # and each one gets its own
    assert seen == [pieces[2].text, pieces[0].text, pieces[1].text]


def test_several_at_the_same_time_and_an_end(monkeypatch):
    together = threading.Barrier(2)

    def explain(text, context, ask):
        together.wait(timeout=10)  # raises when only one is under way
        return text

    with monkeypatch.context() as m:
        m.setattr(ex, "_explain", explain)
        assert NONE not in {r.reason for r in ex.explain(*flagged(6))}
    monkeypatch.setattr(ex, "MOST_SECONDS", 0)  # the time is up, so no call is made
    monkeypatch.setattr(ex, "invoke_with_fallback", None)
    assert {r.reason for r in ex.explain(*flagged(6))} == {NONE}
