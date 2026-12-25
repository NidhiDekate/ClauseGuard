# The check against the experts: which paragraphs count, what is sent, what is counted,
# that the exam runs once, and that it never passes its limit.
#
# Every document here is made up. The real corpus is never opened.
# Models are faked. No network, no cost.
# Run: python -m pytest tests/test_expert_check.py

import hashlib
import json
import re
import subprocess
import sys
import threading
import zipfile

import pytest
from langchain_core.messages import AIMessage
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI

from test_failures import ROOT  # also sets fake keys

sys.path.append(str(ROOT / "evaluation"))
import expert_check as ec  # noqa: E402

GEMINI, SONNET = "google/gemini-3.6-flash", "anthropic/claude-sonnet-5.6"
SECRET = "ZEBRAWORD"  # in every paragraph, so a test can see that no text got out


def section(n, title, *sentences):
    return f"{n}. {title}\n" + " ".join(f"{s} Here is {SECRET} text of part {n} of this document." for s in sentences)


# (text with tags). 2, 4, 6 and 8 are unfair, 2 and 8 clearly. 5 is only tagged as clearly fair.
SECTIONS = [
    section(1, "WELCOME", "These terms are between you and us."),
    section(2, "LIABILITY", "This is plain.", "<ltd3>We are never liable for anything at all.</ltd3>"),
    section(3, "ACCOUNTS", "You can open an account with an email address."),
    section(4, "ENDING", "<ter2>We may close the account for these reasons.</ter2>"),
    section(5, "COURTS", "<j1>You can go to court where you live.</j1>"),
    section(6, "CHANGES", "<ch2><use2>We may change the terms, and using it means yes.</use2></ch2>"),
    section(7, "SUPPORT", "Our support team answers on every working day."),
    section(8, "DISPUTES", "<a3>All disputes go to an arbitrator.</a3>", "<ltd2>We pay ten dollars at most.</ltd2>"),
    section(9, "CONTACT", "Write to us with any question that you have."),
    section(10, "PAYMENT", "You pay each month with the card that you gave."),
    section(11, "NOTICES", "We send notices to the address in the account."),
]
CLEAN = [re.sub(r"</?[a-z]+\d>", "", s) for s in SECTIONS]


def tokens(sentence):
    """As in the Sentences files: small letters, and a space around every mark."""
    return re.sub(r"\s+", " ", re.sub(r"([.,])", r" \1 ", sentence.lower())).strip()


def files_of(tagged):
    """{folder: content} for one document, made the way the authors did."""
    lines, labels = [], {code: [] for code in ec.TYPES}
    for block in tagged.split("\n"):
        if re.match(r"\d+\. [A-Z]+$", block):
            continue  # they left the headings out
        open_ = set()
        for part in re.findall(r"[^.]+\.(?:</[a-z]+\d>)*", block):
            open_ |= {m for m in re.findall(r"<([a-z]+\d)>", part)}
            lines.append(tokens(re.sub(r"</?[a-z]+\d>", "", part)))
            for code in ec.TYPES:
                labels[code].append("1" if {f"{code}2", f"{code}3"} & open_ else "-1")
            open_ -= set(re.findall(r"</([a-z]+\d)>", part))
    out = {"OriginalTaggedDocuments": tagged, "Sentences": "\n".join(lines) + "\n"}
    return out | {f"Labels_{code.upper()}": "\n".join(rows) + "\n" for code, rows in labels.items()}


NAMES = [f"Shop{n:02}" for n in range(48)] + ["Facebook", "Spotify"]


@pytest.fixture
def tool(monkeypatch, tmp_path, capsys):
    """tool.run("--run", "--most", "5") runs it. tool.app(model, text) is the fake answer about
    a paragraph: a label, None to skip it, or an exception to fail the call."""
    for name in ("LANGSMITH_TRACING", "LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING", "LANGCHAIN_TRACING_V2",
                 "CLAUSEGUARD_MODEL", "CLAUSEGUARD_PROVIDER"):
        monkeypatch.setenv(name, "set by the script")  # so that it is put back afterwards
    for owner, name in ((ec.llm, "FALLBACK_MODEL"), (ec.raters, "invoke_with_fallback"), (ec.raters, "_as_input"),
                        (ec.raters, "AGREEMENT_RULES_PATH")):
        monkeypatch.setattr(owner, name, getattr(owner, name))

    class Tool:
        local, reports, corpus = tmp_path / "local", tmp_path / "reports", tmp_path / "local" / "ToS.zip"
        typed, left, cost = "run once", 100.0, 0.001
        special = {}  # {name: tagged text, or {folder: content}}

        @staticmethod
        def app(model, text):
            return "concerning"

        def save_corpus(self, names=NAMES):
            with zipfile.ZipFile(self.corpus, "w") as z:
                for name in names:
                    made = self.special.get(name, "\n\n".join(SECTIONS))
                    for folder, content in (made if isinstance(made, dict) else files_of(made)).items():
                        ending = "xml" if folder == "OriginalTaggedDocuments" else "txt"
                        z.writestr(f"ToS/{folder}/{name}.{ending}", content)
            monkeypatch.setattr(ec, "CORPUS_SHA256", hashlib.sha256(self.corpus.read_bytes()).hexdigest())

        def run(self, *args):
            self.calls.clear()
            self.asked.clear()
            self.code = ec.main(list(args))
            return capsys.readouterr().out

        def report(self, kind="practice"):
            found = list(self.reports.glob(f"expert_check_{kind}*.json"))
            return json.loads(found[0].read_text()) if found else None

    tool = Tool()
    tool.calls, tool.asked, tool.special = [], [], {}
    tool.prices = [
        {"id": i, "pricing": {"prompt": a, "completion": b}, "supported_parameters": settings, "expiration_date": ends}
        for i, a, b, settings, ends in (
            (GEMINI, "0.00000075", "0.00000375", ["max_tokens", "temperature"], "2027-01-28"),
            ("google/gemini-3.8-flash", "0.000000825", "0.000004125", ["max_tokens", "temperature"], None),
            ("openai/gpt-6.2-sol", "0.000002", "0.00001", ["max_tokens"], None),
            (SONNET, "0.000002", "0.00001", ["max_tokens"], None),
            ("openai/too-dear", "0.000001", "0.0000113", ["max_tokens"], None))]
    lock = threading.Lock()

    def invoke(self, prompt, config=None, **kwargs):
        system, human = prompt.to_messages()
        asked = re.findall(r'<paragraph id="(.*?)">\n(.*?)\n</paragraph>', human.content, re.DOTALL)
        with lock:
            tool.calls.append({"ids": [i for i, _ in asked], "system": system.content, "human": human.content,
                               "model": self, "name": self.model_name})
        said = {i: tool.app(self.model_name, text) for i, text in asked}
        for value in said.values():
            if isinstance(value, BaseException):
                raise value
        rows = [{"id": i, "label": v, "harm": "right" if v == "concerning" else None, "first": False,
                 "reason": f"AIREASON {i}", "common": "Standard."} for i, v in said.items() if v]
        return AIMessage(json.dumps(rows), response_metadata={"token_usage": {"cost": tool.cost}},
                         usage_metadata={"input_tokens": 1, "output_tokens": 1, "total_tokens": 2})

    def backup(self, *args, **kwargs):
        raise AssertionError("the backup model was called")

    def typed(prompt=""):
        tool.asked.append(prompt)
        return tool.typed

    monkeypatch.setattr(ChatOpenAI, "invoke", invoke)
    monkeypatch.setattr(ChatGroq, "invoke", backup)
    monkeypatch.setattr("builtins.input", typed)
    monkeypatch.setattr(ec, "price_list", lambda: tool.prices)
    monkeypatch.setattr(ec.ft, "key_left", lambda: tool.left)
    monkeypatch.setattr(ec, "LOCAL", tool.local)
    monkeypatch.setattr(ec, "REPORTS", tool.reports)
    tool.local.mkdir()
    tool.reports.mkdir()
    tool.save_corpus()
    return tool


PRACTICE = ("--run", "--most", "5")
EXAM = ("--exam", "--model", GEMINI)
SECOND = ("--second", "--run", "--most", "5")


def is_part(text, *numbers):
    return any(text.startswith(f"{n}. ") for n in numbers)


# --- the documents ---

def test_tags_become_places_in_clean_text():
    text, marks, stray = ec.read_tags("One. <a2><law1>Two &amp; two.</law1> Three.</a2> Four.</j2>")
    assert text == "One. Two & two. Three. Four."
    assert {(m.type, m.level, text[m.start:m.end]) for m in marks} == {
        ("law", 1, "Two & two."), ("a", 2, "Two & two. Three.")}
    assert stray == ["</j2>"]


def test_other_angle_brackets_stay():
    assert ec.read_tags("See <b>this</b> and <https://a.example>.")[0] == "See <b>this</b> and <https://a.example>."


def test_the_draw_is_fixed_and_practice_is_never_in_the_exam():
    practice, exam = ec.choose(NAMES)
    assert (len(practice), len(exam), len({*practice, *exam})) == (3, 5, 8)
    assert not {"Facebook", "Spotify"} & {*practice, *exam}
    assert ec.choose(NAMES[::-1]) == (practice, exam), "the order of the files does not matter"


def test_another_number_of_documents_or_another_file_is_refused(tool, monkeypatch):
    tool.save_corpus(NAMES[1:])
    assert "49" in tool.run() and tool.code == 1
    tool.save_corpus()
    monkeypatch.setattr(ec, "CORPUS_SHA256", "0" * 64)
    assert "not the file" in tool.run() and tool.code == 1


# --- which paragraphs ---

def test_unfair_is_what_the_experts_tagged_two_or_three(tool):
    d = ec.read_document("Shop01")
    text = {p.id: p.text for p in d.pieces}
    assert [text[i].split(".")[0] for i in d.unfair] == ["2", "4", "6", "8"]
    assert list(d.unfair.values()) == [{"ltd": 3}, {"ter": 2}, {"ch": 2, "use": 2}, {"a": 3, "ltd": 2}]
    assert d.trouble == [] and all("<" not in t for t in text.values())


def test_as_many_random_others_and_always_the_same(tool):
    d = ec.read_document("Shop01")
    assert len(d.others) == 4 and not set(d.others) & set(d.unfair)
    assert ec.read_document("Shop01") == d
    assert len({tuple(ec.read_document(name).others) for name in NAMES[:8]}) > 1, "not the same places in each"


def test_when_there_are_too_few_others_it_takes_them_all(tool):
    tool.special["Shop01"] = "\n\n".join([SECTIONS[0], *(SECTIONS[n] for n in (1, 3, 5))])
    tool.save_corpus()
    d = ec.read_document("Shop01")
    assert len(d.unfair) == 3 and len(d.others) == 1


def test_a_sentence_that_the_splitter_cut_makes_both_parts_unfair(tool):
    long = "We are not liable for " + "one thing or another thing, " * 60 + "or this."
    tool.special["Shop01"] = "\n\n".join([SECTIONS[0], f"2. LIABILITY\n<ltd2>{long}</ltd2>", *SECTIONS[2:]])
    tool.save_corpus()
    d = ec.read_document("Shop01")
    parts = [p.id for p in d.pieces if "one thing or another" in p.text]
    assert len(parts) > 1 and set(parts) <= set(d.unfair)


def test_a_sentence_that_can_not_be_matched_is_reported(tool):
    files = files_of("\n\n".join(SECTIONS))
    lines = files["Sentences"].splitlines()
    lines[4] = "we are never liable for something that is not there . "
    lines[5] = lines[0]
    files["Sentences"] = "\n".join(lines) + "\n"
    tool.special["Shop01"] = files
    tool.save_corpus()
    trouble = " | ".join(ec.read_document("Shop01").trouble)
    assert "sentence 5 (marked) is not in the text" in trouble and "sentence 6 is in the text, but earlier" in trouble
    assert "sentence 1 " not in trouble
    assert "liable" not in trouble, "ids only"


def test_a_label_that_does_not_agree_with_the_tag_is_reported(tool):
    files = files_of("\n\n".join(SECTIONS))
    files["Labels_LTD"] = files["Labels_LTD"].replace("1", "-1").replace("--", "-")
    tool.special["Shop01"] = files
    tool.save_corpus()
    d = ec.read_document("Shop01")
    assert any("ltd" in line and "label file" in line for line in d.trouble)
    assert {"ltd": 3} in d.unfair.values(), "the tag decides"


# --- what is sent ---

def test_it_sends_what_the_app_sends(tool):
    tool.run(*PRACTICE, "--model", GEMINI)
    assert tool.code == 0
    practice, _ = ec.choose(NAMES)
    assert len(tool.calls) == 3 * 2 and all(len(c["ids"]) in (5, 3) for c in tool.calls), "8 a document"
    rules = ec.raters.agreement_rules(ec.TERMS).text
    for c in tool.calls:
        assert c["system"] == rules and "terms and conditions" in rules
        assert c["model"].max_tokens == ec.raters.reply_limit(len(c["ids"]))
        assert not re.search(r"</?(?:a|ch|cr|j|law|ltd|ter|use)\d>|unfair", c["human"])
        numbers = [int(i.split()[1]) for i in c["ids"]]
        assert numbers == sorted(numbers)
    assert re.search(r'^WAY = "C"$', (ROOT / "streamlit_app.py").read_text(), re.M) and ec.WAY == "C"


def test_the_context_comes_from_the_whole_document(tool):
    """Also when the paragraph that leads in is not one of the rated ones."""
    points = "\n".join(f"({c}) {'<ter2>' if c == 'b' else ''}We may do thing {c} to your account, and {SECRET} "
                       f"{'this goes on for some time ' * 12}as we said.{'</ter2>' if c == 'b' else ''}" for c in "abc")
    lead = "In each of these cases the account is at risk:"
    tool.special = dict.fromkeys(NAMES, "\n\n".join([SECTIONS[0], f"2. ENDING\n{lead}\n{points}", *SECTIONS[2:3]]))
    tool.save_corpus()
    d = ec.read_document("Shop01")
    b = next(p for p in d.pieces if p.id in d.unfair)
    assert b.parent and lead in {p.id: p.text for p in d.pieces}[b.parent]
    tool.run(*PRACTICE, "--model", GEMINI)
    alone = [c for c in tool.calls if b.parent not in c["ids"]]
    assert tool.code == 0 and alone
    assert all(re.search(rf"<context>[^<]*{lead}[^<]*</context>\n\n<paragraph id=\"{b.id}\">", c["human"]) for c in alone)


def test_temperature_only_where_it_is_accepted_and_no_backup(tool):
    tool.run(*PRACTICE)
    assert tool.code == 0
    sent = {c["name"]: c["model"]._get_request_payload([]) for c in tool.calls}
    assert list(dict.fromkeys(c["name"] for c in tool.calls)) == list(ec.PRACTICE_MODELS) and len(sent) == 4
    assert sent[GEMINI]["temperature"] == 0 and "temperature" not in sent[SONNET]
    assert ec.llm.FALLBACK_MODEL == ""


@pytest.mark.parametrize("model, part", [("openai/too-dear", "3 times"), ("openai/none", "not in the list")])
def test_a_model_that_is_too_dear_or_unknown(tool, model, part):
    assert part in tool.run(*PRACTICE, "--model", model)
    assert tool.code == 1 and tool.calls == []


# --- the counts ---

def some_missed(model, text):
    """8 is not answered, 4 is neutral, and of the others 3 and 9 are flagged."""
    if is_part(text, 8):
        return None
    return "concerning" if is_part(text, 2, 6, 3, 9) else "neutral"


def test_what_is_counted(tool):
    tool.app = some_missed
    said = tool.run(*PRACTICE, "--model", GEMINI)
    r = tool.report()["models"][GEMINI]
    assert r["unfair"] == {"paragraphs": 12, "caught": 6, "missed": 6}
    assert r["clearly_unfair"] == {"paragraphs": 6, "caught": 3, "missed": 3}
    assert r["types"]["ltd"]["all"] == {"paragraphs": 6, "caught": 3, "missed": 3}
    assert r["types"]["ltd"]["clearly_unfair"] == {"paragraphs": 3, "caught": 3, "missed": 0}
    assert r["types"]["ter"]["all"] == {"paragraphs": 3, "caught": 0, "missed": 3}
    assert r["types"]["use"]["all"]["caught"] == r["types"]["ch"]["all"]["caught"] == 3
    assert "cr" not in r["types"] or r["types"]["cr"]["all"]["paragraphs"] == 0
    assert len(r["misses"]) == 6 and {m["answer"] for m in r["misses"]} == {"neutral", "not checked"}
    assert all(m["id"] in said for m in r["misses"])

    practice, _ = ec.choose(NAMES)
    others = [(name, p.id) for name in practice for d in [ec.read_document(name)] for p in d.pieces
              if p.id in d.others and is_part(p.text, 3, 9)]
    assert r["others"]["paragraphs"] == 12
    assert r["others"]["flagged"] == len(others) and r["others"]["flagged_ids"] == [f"{n} {i}" for n, i in others]
    assert "not all mistakes" in said and "EU law" in said


def test_the_report_has_no_text_and_names_the_authors(tool):
    tool.app = some_missed
    tool.run(*PRACTICE, "--model", GEMINI)
    saved = next(tool.reports.iterdir()).read_text()
    assert SECRET not in saved and "AIREASON" not in saved and "arbitrator" not in saved
    assert "Lippi" in saved and "license" in saved and "claudette.eui.eu" in saved


def test_the_documents_stay_out_of_git():
    for path in (ec.LOCAL / "ToS.zip", ec.LOCAL / "exam.json", ec.LOCAL / "practice_misses.txt"):
        assert subprocess.run(["git", "check-ignore", "-q", path], cwd=ROOT).returncode == 0, path
        assert "notes" not in path.parts


# --- money ---

def test_without_run_it_only_shows_the_plan(tool):
    for args in ((), EXAM):
        said = tool.run(*args)
        assert tool.code == 0 and tool.calls == [] and tool.asked == [] and not list(tool.reports.iterdir())
        assert "expected" in said and re.search(r"\$\d\.\d\d", said) and "Nothing was sent" in said
        practice, exam = ec.choose(NAMES)
        assert all(name in said for name in (exam if args else practice))


def test_run_needs_a_limit(tool):
    assert "--most" in tool.run("--run") and tool.code == 1 and tool.calls == []


@pytest.mark.parametrize("most", ["0", "-1", "nan", "inf"])
def test_a_limit_that_is_no_limit(tool, most):
    assert "--most" in tool.run("--run", f"--most={most}") and tool.code == 1 and tool.calls == []


def test_it_never_goes_over_the_limit(tool):
    """Every call costs the most it can. It stops in time, also over several starts."""
    model = ec.read_models([SONNET])[0]
    tool.cost = 0.1
    assert ec.longest_cost(model, 20_000, 5) > tool.cost
    spent = 0
    for _ in range(4):
        said = tool.run("--run", "--most", "0.35", "--model", SONNET)
        assert tool.code == 1 and "not scored" in said.lower()
        spent += len(tool.calls) * tool.cost
        assert spent <= 0.35
    assert tool.calls == [] and spent > 0.1 and tool.report() is None


def test_a_key_with_too_little_left(tool):
    tool.left = 1.0
    assert "key" in tool.run(*PRACTICE) and tool.code == 1 and tool.calls == []


def test_a_failed_call_is_never_a_miss_and_the_same_command_continues(tool):
    practice, _ = ec.choose(NAMES)
    calls = []

    def second_document_fails(model, text):
        calls.append(text)
        return ConnectionError("cut off sk-or-abcdefgh123") if len(calls) > 8 else "concerning"

    tool.app = second_document_fails
    said = tool.run(*PRACTICE, "--model", GEMINI)
    assert tool.code == 1 and "not scored" in said.lower() and "abcdefgh123" not in said
    assert tool.report() is None

    tool.app = lambda model, text: "concerning"
    tool.run(*PRACTICE, "--model", GEMINI)
    assert tool.code == 0 and len(tool.calls) == 2 * 2, "the first document is not paid for again"
    assert tool.report()["models"][GEMINI]["unfair"]["caught"] == 12
    tool.run(*PRACTICE, "--model", GEMINI)
    assert tool.code == 0 and tool.calls == []


def test_ctrl_c_keeps_what_was_paid_for(tool):
    seen = []

    def interrupted(model, text):
        seen.append(text)
        return KeyboardInterrupt() if len(seen) == 12 else "concerning"

    tool.app = interrupted
    said = tool.run(*PRACTICE, "--model", GEMINI)
    assert tool.code == 1 and "not scored" in said.lower() and tool.report() is None
    tool.app = lambda model, text: "concerning"
    tool.run(*PRACTICE, "--model", GEMINI)
    assert tool.code == 0 and len(tool.calls) == 2 * 2


# --- the exam ---

def test_the_exam_runs_once_for_one_model(tool):
    said = tool.run(*EXAM, *PRACTICE)
    assert tool.code == 0 and len(tool.asked) == 1 and "run once" in tool.asked[0]
    assert {c["name"] for c in tool.calls} == {GEMINI} and "PASSED" in said
    report = tool.report("exam")
    assert list(report["models"]) == [GEMINI] and set(report["documents"]) == set(ec.choose(NAMES)[1])
    before = next(tool.reports.iterdir()).read_text()
    for args in ((*EXAM, *PRACTICE), ("--exam", "--model", SONNET, *PRACTICE), EXAM):
        said = tool.run(*args)
        assert tool.code == 1 and tool.calls == [] and tool.asked == [] and "already run" in said
    assert next(tool.reports.iterdir()).read_text() == before


@pytest.mark.parametrize("models", [(), ("--model", GEMINI, SONNET)])
def test_the_exam_needs_exactly_one_model(tool, models):
    assert "one model" in tool.run("--exam", *models, *PRACTICE)
    assert tool.code == 1 and tool.calls == []


def test_anything_but_run_once_does_nothing(tool):
    tool.typed = "yes"
    tool.run(*EXAM, *PRACTICE)
    assert tool.calls == [] and tool.report("exam") is None
    tool.typed = "run once"
    tool.run("--exam", "--model", SONNET, *PRACTICE)
    assert tool.code == 0, "nothing had started, so the model was still free to choose"


def test_an_exam_that_stopped_only_goes_on_with_the_same_model_and_prompt(tool, tmp_path):
    tool.app = lambda model, text: ConnectionError("cut off")
    said = tool.run(*EXAM, *PRACTICE)
    assert tool.code == 1 and "PASSED" not in said and "caught" not in said
    tool.app = lambda model, text: "concerning"
    assert GEMINI in tool.run("--exam", "--model", SONNET, *PRACTICE) and tool.code == 1 and tool.calls == []
    rules, changed = ec.raters.AGREEMENT_RULES_PATH, tmp_path / "agreement_classifier_g3.txt"
    changed.write_text(rules.read_text() + " ")
    ec.raters.AGREEMENT_RULES_PATH = changed
    assert "changed" in tool.run(*EXAM, *PRACTICE) and tool.code == 1 and tool.calls == []
    ec.raters.AGREEMENT_RULES_PATH = rules
    tool.run(*EXAM, *PRACTICE)
    assert tool.code == 0


@pytest.mark.parametrize("caught, passed", [(18, True), (17, False)])
def test_the_pass_mark_is_90_percent(caught, passed):
    """18 of 20 is exactly 90%."""
    assert ec.PASS_PERCENT == 90 and ec.passed({"paragraphs": 20, "caught": caught}) is passed


def test_practice_does_not_use_up_the_exam(tool):
    tool.run(*PRACTICE)
    assert tool.code == 0 and tool.report("exam") is None and "PASSED" not in tool.run()


# --- the second round of practice ---

FLASH, SOL = "google/gemini-3.8-flash", "openai/gpt-6.2-sol"
# what the code drew before there was a second round
FIRST_DRAW = ["Shop09", "Shop15", "Shop31", "Shop10", "Shop46", "Shop41", "Shop43", "Shop20"]


@pytest.fixture
def ready(tool):
    """The first round is done, and its calls are forgotten."""
    tool.run(*PRACTICE)
    assert tool.code == 0
    tool.calls.clear()
    return tool


def result(caught, flagged, cost=1.0, paragraphs=100):
    return {"unfair": {"paragraphs": paragraphs, "caught": caught, "missed": paragraphs - caught},
            "others": {"paragraphs": paragraphs, "flagged": flagged}, "cost_usd": cost}


def test_the_second_round_has_six_documents_that_nobody_used():
    practice, exam = ec.choose(NAMES)
    second = ec.choose_second(NAMES)
    assert len(second) == len(set(second)) == 6
    assert not {*practice, *exam, "Facebook", "Spotify"} & set(second)
    assert ec.choose_second(NAMES[::-1]) == second and ec.SECOND_SEED != ec.SEED


def test_the_first_draw_is_the_one_from_before():
    """The exam must not move because a round was added."""
    assert ec.choose(NAMES) == (FIRST_DRAW[:3], FIRST_DRAW[3:])


def test_the_second_round_compares_three_models_as_before(ready):
    first = ready.report()
    ready.run(*SECOND)
    assert ready.code == 0
    assert list(dict.fromkeys(c["name"] for c in ready.calls)) == [FLASH, SOL, SONNET]
    assert len(ready.calls) == 3 * 6 * 2
    assert {c["system"] for c in ready.calls} == {ec.raters.agreement_rules(ec.TERMS).text}
    report = ready.report("second")
    assert set(report["documents"]) == set(ec.choose_second(NAMES)) and report["seed"] == ec.SECOND_SEED
    assert report["prompt"] == first["prompt"]
    for name, r in report["models"].items():
        assert r["temperature"] == first["models"][name]["temperature"]
        assert r["unfair"]["paragraphs"] == 6 * 4
    assert ready.report() == first, "the first round stays as it was"
    assert ready.report("exam") is None and not (ready.local / "exam.json").exists()


def test_the_second_round_needs_the_first_with_the_same_prompt_and_settings(tool, tmp_path):
    for args in (("--second",), SECOND):
        assert "first round" in tool.run(*args) and tool.code == 1 and tool.calls == []
    tool.run(*PRACTICE)
    rules, changed = ec.raters.AGREEMENT_RULES_PATH, tmp_path / "agreement_classifier_g3.txt"
    changed.write_text(rules.read_text() + " ")
    ec.raters.AGREEMENT_RULES_PATH = changed
    assert "first round" in tool.run(*SECOND) and tool.code == 1 and tool.calls == []
    ec.raters.AGREEMENT_RULES_PATH = rules
    next(m for m in tool.prices if m["id"] == SONNET)["supported_parameters"].append("temperature")
    assert "temperature" in tool.run(*SECOND) and tool.code == 1 and tool.calls == []


def test_the_second_round_is_not_for_other_models_and_not_the_exam(ready):
    assert "--model" in ready.run(*SECOND, "--model", GEMINI) and ready.code == 1 and ready.calls == []
    assert "--exam" in ready.run(*SECOND, "--exam", "--model", GEMINI) and ready.code == 1 and ready.calls == []


# --- the rules of the second round ---

def test_a_model_below_90_percent_can_not_win():
    d = ec.decide({FLASH: result(89, 0), SOL: result(90, 80), SONNET: result(89, 5)})
    assert (d["winner"], d["backup"]) == (SOL, None)


def test_nobody_is_picked_when_nobody_reaches_90_percent():
    d = ec.decide({FLASH: result(89, 0), SOL: result(80, 0), SONNET: result(0, 0)})
    assert (d["winner"], d["backup"]) == (None, None)


def test_the_largest_difference_wins_also_when_it_costs_more():
    d = ec.decide({FLASH: result(91, 40, 0.1), SOL: result(98, 60, 0.2), SONNET: result(95, 30, 9)})
    assert d["points"] == {FLASH: 51.0, SOL: 38.0, SONNET: 65.0}
    assert (d["winner"], d["backup"]) == (SONNET, FLASH)


@pytest.mark.parametrize("flagged, winner", [(33, SOL), (34, SONNET)])
def test_within_3_points_the_cheapest_wins(flagged, winner):
    """Exactly 3 points is still within 3."""
    d = ec.decide({FLASH: result(90, 80, 0.1), SOL: result(95, flagged, 0.2), SONNET: result(95, 30, 9)})
    assert d["winner"] == winner


def test_3_points_are_counted_from_the_best_and_not_from_the_next():
    """62, 60 and 58: the last is within 3 of the middle one, but not of the best."""
    d = ec.decide({FLASH: result(92, 34, 0.1), SOL: result(92, 32, 0.2), SONNET: result(92, 30, 9)})
    assert (d["winner"], d["backup"]) == (SOL, SONNET)


def test_the_backup_is_from_another_company_and_follows_the_same_rules():
    models = {FLASH: result(95, 30), GEMINI: result(95, 34), SOL: result(95, 50, 5), SONNET: result(95, 52, 1)}
    d = ec.decide(models)
    assert (d["winner"], d["backup"]) == (FLASH, SONNET), "within 3 points of each other, and cheaper"
    assert ec.decide({**models, SOL: result(89, 0), SONNET: result(89, 0)})["backup"] is None


def test_only_the_new_documents_decide_and_the_total_is_shown(ready):
    """In the first round everybody flagged everything. Now only one of them does not."""
    def app(model, text):
        return "concerning" if model != SOL or is_part(text, 2, 4, 6, 8) else "neutral"

    ready.app = app
    said = ready.run(*SECOND)
    report = ready.report("second")
    assert report["decision"]["points"] == {FLASH: 0, SOL: 100, SONNET: 0}
    assert (report["decision"]["winner"], report["decision"]["backup"]) == (SOL, FLASH)
    total = report["all_9_for_information"][SOL]
    assert total == {"unfair": {"paragraphs": 36, "caught": 36, "missed": 0},
                     "others": {"paragraphs": 36, "flagged": 12, "not_checked": 0}}
    assert "winner" in said.lower() and "all 9" in said and "for information" in said
    assert ec.SECOND_RULES in said and report["rules"]["decision"] == ec.SECOND_RULES


def test_it_says_so_when_nobody_reaches_90_percent(ready):
    ready.app = lambda model, text: "neutral"
    said = ready.run(*SECOND)
    assert ready.code == 0 and "No model reached 90%" in said
    assert ready.report("second")["decision"]["winner"] is None


def test_nothing_is_decided_until_all_three_are_finished(ready):
    ready.app = lambda model, text: ConnectionError("cut off") if model == SONNET else "concerning"
    said = ready.run(*SECOND)
    assert ready.code == 1 and "winner" not in said.lower().replace(ec.SECOND_RULES.lower(), "")
    assert ready.report("second") is None
    ready.app = lambda model, text: "concerning"
    ready.run(*SECOND)
    assert ready.code == 0 and {c["name"] for c in ready.calls} == {SONNET}
    assert ready.report("second")["decision"]["winner"]


# --- the money of the second round ---

def test_the_plan_of_the_second_round_uses_the_measured_costs(ready):
    """A call cost 0.001 and had 4 paragraphs on average. There are 48 now."""
    said = ready.run("--second")
    assert ready.code == 0 and ready.calls == [] and ready.asked == [] and ready.report("second") is None
    assert not list(ready.local.glob("second*"))
    assert all(name in said for name in ec.choose_second(NAMES)) and ec.SECOND_RULES in said
    assert "Nothing was sent" in said and "measured" in said and "guess" not in said
    documents = ec.documents_for("second")
    per_paragraph = {name: r["cost_usd"] / 24 for name, r in ready.report()["models"].items()}
    assert ec.measured_estimate(documents, per_paragraph[SONNET]) == pytest.approx(0.012)


def test_the_second_round_has_its_own_stop(ready):
    """What the first round spent does not count here, and what this one spends does, over all starts."""
    assert "--most" in ready.run("--second", "--run") and ready.code == 1 and ready.calls == []
    first = next(ready.local.glob("practice*.json"))
    before, ready.cost, spent = first.read_text(), 0.05, 0
    for _ in range(4):
        ready.run("--second", "--run", "--most", "0.35")
        assert ready.code == 1
        spent += len(ready.calls) * 5  # cents
        assert spent <= 35
    assert ready.calls == [] and spent > 10 and ready.report("second") is None
    assert first.read_text() == before


def test_the_second_report_has_no_text(ready):
    ready.app = some_missed
    ready.run(*SECOND)
    saved = next(ready.reports.glob("expert_check_second*")).read_text()
    assert SECRET not in saved and "AIREASON" not in saved
