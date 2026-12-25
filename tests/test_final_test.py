# The final test: it runs once, sends only the heading and the text, never passes its
# limit, never scores half a test, and puts nothing but counts in the public report.
#
# Every row is made up, in a temporary folder. Nothing here opens notes/.
# Models are faked. No network, no cost.
# Run: python -m pytest tests/test_final_test.py

import csv
import json
import re
import sys
import threading
from collections import Counter

import httpx
import pytest
from langchain_core.messages import AIMessage
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI

from test_failures import ROOT  # also sets fake keys

sys.path.append(str(ROOT / "evaluation"))
import final_test as ft  # noqa: E402

COLUMNS = ["id", "heading", "text", "label", "reason"]
REAL_KEY_LEFT = ft.key_left


def my_label(n):
    """40 concerning, 34 neutral, 10 favorable."""
    return "concerning" if n <= 40 else "neutral" if n <= 74 else "favorable"


def made_up(count=84, label=my_label):
    return [[f"ROW{n}", f"HEADING {n}:", f"Lease words number {n}, with a comma.", label(n), f"MYREASON{n}"]
            for n in range(1, count + 1)]


def answer(i, label, harm="right"):
    return {"id": i, "label": label, "harm": harm if label == "concerning" else None,
            "topics": ["other"], "reason": f"AIREASON {i}", "common": "Standard."}


def number(i):
    return int(i.removeprefix("ROW"))


@pytest.fixture
def tool(monkeypatch, tmp_path, capsys):
    """tool.run("--run") runs it. tool.app(way, run, n) is the fake answer for row n:
    a label, a (label, harm), None to skip the row, or an exception to fail the call."""
    for name in ("LANGSMITH_TRACING", "LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING", "LANGCHAIN_TRACING_V2",
                 "CLAUSEGUARD_MODEL", "CLAUSEGUARD_PROVIDER"):
        monkeypatch.setenv(name, "set by the script")  # so that it is put back afterwards
    for owner, name in ((ft.cr.llm, "FALLBACK_MODEL"), (ft.raters, "invoke_with_fallback"),
                        (ft.raters, "RULES_PATH"), (ft.cr, "SPEND_LIMIT")):
        monkeypatch.setattr(owner, name, getattr(owner, name))
    monkeypatch.setattr(ft.cr, "money", {"spent": 0.0, "reserved": 0.0})

    class Tool:
        source, saved, full, public = (tmp_path / name for name in (
            "labels.csv", "runs.json", "full.json", "public.json"))
        calls, asked, lock = [], [], threading.Lock()
        typed, left, cost = "run once", 100.0, 0.001

        @staticmethod
        def app(way, run, n):
            return my_label(n)

        def rows(self, rows, columns=COLUMNS):
            with open(self.source, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerows([columns, *rows])

        def run(self, *args):
            self.calls.clear()
            self.asked.clear()
            self.code = ft.main(list(args))
            return capsys.readouterr().out

        def runs(self):
            return [(r["way"], r["run"]) for r in json.loads(self.saved.read_text())["runs"]]

        def result(self):
            return json.loads(self.public.read_text())

    tool = Tool()
    tool.calls, tool.asked = [], []
    seen = Counter()

    def invoke(self, prompt, config=None, **kwargs):
        system, human = prompt.to_messages()
        ids = re.findall(r'<paragraph id="(.*?)">', human.content)
        with tool.lock:
            seen[tuple(ids)] += 1
            run = seen[tuple(ids)]
            tool.calls.append({"ids": ids, "system": system.content, "human": human.content, "model": self})
        way = "B" if len(ids) > 5 else "C"
        said = {i: tool.app(way, run, number(i)) for i in ids}
        for value in said.values():
            if isinstance(value, BaseException):
                raise value
        rows = [answer(i, *(v if isinstance(v, tuple) else (v,))) for i, v in said.items() if v]
        return AIMessage(json.dumps(rows), response_metadata={"token_usage": {"cost": tool.cost}},
                         usage_metadata={"input_tokens": 1, "output_tokens": 1, "total_tokens": 2})

    def backup(self, *args, **kwargs):
        raise AssertionError("the backup model was called")

    def typed(prompt=""):
        tool.asked.append(prompt)
        if isinstance(tool.typed, type):
            raise tool.typed
        return tool.typed

    monkeypatch.setattr(ChatOpenAI, "invoke", invoke)
    monkeypatch.setattr(ChatGroq, "invoke", backup)
    monkeypatch.setattr("builtins.input", typed)
    monkeypatch.setattr(ft, "key_left", lambda: tool.left)
    monkeypatch.setattr(ft, "SOURCE", tool.source)
    monkeypatch.setattr(ft, "SAVED", tool.saved)
    monkeypatch.setattr(ft, "FULL", tool.full)
    monkeypatch.setattr(ft, "LOCK", tmp_path / "lock")
    monkeypatch.setattr(ft, "PUBLIC", tool.public)
    tool.rows(made_up())
    return tool


def fail_on(way, run, error=None):
    """Every call of this run and way fails, the rest is right."""
    return lambda w, r, n: (error or ConnectionError("cut off")) if (w, r) == (way, run) else my_label(n)


# --- 1. without --run ---

def test_without_run_it_only_looks(tool):
    said = tool.run()
    assert tool.code == 0 and tool.calls == [] and tool.asked == []
    assert "84" in said and "v9" in said and "90 calls" in said and "$100.00" in said
    assert re.search(r"expected cost +\$\d\.\d\d", said)
    assert not tool.saved.exists() and not tool.public.exists()


def test_the_estimate_gives_back_what_the_v9_check_cost():
    """On the same lease as that check, so the answer is known."""
    lease = ft.cr.split_lease(ft.cr.LEASE_PATH.read_text(encoding="utf-8"))
    report = json.loads(ft.V9_REPORT.read_text(encoding="utf-8"))
    calls, cost = ft.estimate(lease)
    assert calls == {"B": 5, "C": 15}
    assert cost == pytest.approx(sum(r["cost_usd"] for r in report["runs"]), rel=0.03)


# --- 2. when it refuses ---

def refused(tool, *parts):
    for args in ((), ("--run",)):
        said = tool.run(*args)
        assert tool.code == 1 and tool.calls == [] and tool.asked == []
        for part in parts:
            assert part in said, said
    assert not tool.saved.exists() and not tool.public.exists()


def test_another_prompt_version(tool, monkeypatch):
    monkeypatch.setattr(ft.raters, "RULES_PATH", ft.raters.RULES_PATH.with_name("clause_classifier_v8.txt"))
    refused(tool, "not v9", "prompt version    v8")


def test_a_changed_v9(tool, monkeypatch, tmp_path):
    changed = tmp_path / "clause_classifier_v9.txt"
    changed.write_text(ft.raters.RULES_PATH.read_text() + " ")
    monkeypatch.setattr(ft.raters, "RULES_PATH", changed)
    refused(tool, "changed")


def test_changed_topics_are_a_changed_prompt(tool, monkeypatch):
    monkeypatch.setattr(ft.raters, "TOPICS", ft.raters.TOPICS[1:])
    refused(tool, "changed")


@pytest.mark.parametrize("label", ["UNSURE", "unsure", "", "concering"])
def test_a_label_that_is_unsure_or_unknown(tool, label):
    tool.rows(made_up(label=lambda n: label if n == 7 else my_label(n)))
    refused(tool, "ROW7")


def test_a_key_with_too_little_left(tool):
    _, expected = ft.estimate(ft.read_rows()[1])
    tool.left = expected * 1.3 - 0.001
    refused(tool, "key")
    tool.left = expected * 1.3 + 0.001
    tool.run("--run")
    assert tool.code == 0


def test_a_key_that_can_not_be_read(tool):
    def unreadable():
        raise ft.Problem("What is left on the OpenRouter key could not be read.")
    ft.key_left = unreadable  # put back by the fixture
    refused(tool, "could not be read")


def test_a_key_with_no_limit_is_fine(tool):
    tool.left = None
    assert "no limit" in tool.run()
    assert tool.code == 0


@pytest.mark.parametrize("rows, part", [
    (made_up(83), "83 rows"), (made_up(label=lambda n: "neutral"), "no concerning"),
    ([["ROW1", "", " ", "neutral", ""], *made_up()[1:]], "ROW1"),
    ([['ROW"1', "a", "b", "neutral", ""], *made_up()[1:]], 'ROW"1'),
    ([["Section ROW2", "a", "b", "neutral", ""], *made_up()[1:]], "ROW2")])
def test_rows_that_would_spoil_the_only_run(tool, rows, part):
    tool.rows(rows)
    refused(tool, part)


@pytest.mark.parametrize("harm", ["", "house"])
def test_a_harm_that_is_not_usable(tool, harm):
    tool.rows([[*row, harm if row[0] == "ROW3" else "right"] for row in made_up()], [*COLUMNS, "harm"])
    refused(tool, "harm", "ROW3")


# --- 3. "run once" and the limit ---

@pytest.mark.parametrize("typed", ["", "yes", "run", "Run twice", EOFError, KeyboardInterrupt])
def test_anything_but_run_once_does_nothing(tool, typed):
    tool.typed = typed
    tool.run("--run")
    assert len(tool.asked) == 1 and "run once" in tool.asked[0]
    assert tool.calls == [] and not tool.saved.exists()


def test_it_never_goes_over_the_limit(tool):
    """Every call costs the most it can. It stops in time, also over several starts."""
    _, expected = ft.estimate(ft.read_rows()[1])
    tool.cost = 0.036
    spent = 0
    for _ in range(4):
        assert "not scored" in tool.run("--run").lower()
        assert tool.code == 1
        spent += len(tool.calls) * tool.cost
        assert spent <= expected * 1.3
    assert tool.calls == [] and spent > expected and not tool.public.exists()


def test_calls_under_way_count_toward_the_limit(tool, monkeypatch):
    budget = ft.Budget({"spent_usd": 0.0, "open_usd": 0.0, "runs": []}, limit=1.0)
    budget.reserve(0.6)
    waiting = threading.Thread(target=budget.reserve, args=(0.6,), daemon=True)
    waiting.start()
    waiting.join(0.1)
    assert waiting.is_alive()
    budget.settle(0.6, 0.1)
    waiting.join(2)
    assert not waiting.is_alive()


# --- 4. what is sent ---

def test_ways_b_and_c_five_times_on_gemini(tool):
    tool.run("--run")
    assert tool.code == 0
    assert Counter(len(c["ids"]) for c in tool.calls) == {84: 5, 5: 80, 4: 5}
    assert {c["model"].model_name for c in tool.calls} == {"google/gemini-3.6-flash"}
    assert ft.cr.llm.FALLBACK_MODEL == ""


def test_only_the_heading_and_the_text_are_sent(tool):
    tool.rows([[*row, "right"] for row in made_up()], [*COLUMNS, "harm"])
    tool.run("--run")
    whole = next(c for c in tool.calls if len(c["ids"]) == 84)
    assert whole["human"] == "\n\n".join(
        f'<paragraph id="ROW{n}">\nHEADING {n}:\nLease words number {n}, with a comma.\n</paragraph>'
        for n in range(1, 85))
    for c in tool.calls:
        assert c["system"] == ft.raters.load_rules()
        assert "MYREASON" not in c["human"] and "concerning" not in c["human"] and "right" not in c["human"]


@pytest.mark.parametrize("heading, text, sent", [
    ("2. RENT:", " You pay. ", "2. RENT:\nYou pay."), ("", "You pay.", "You pay."),
    ("2. RENT:", "2. RENT:\nYou pay.", "2. RENT:\nYou pay."), ("Rent", "Rent is due.", "Rent\nRent is due.")])
def test_how_the_two_are_joined(heading, text, sent):
    assert ft.joined({"heading": heading, "text": text}) == sent


def test_the_app_joins_a_title_the_same_way():
    rent = ft.cr.split_lease(ft.cr.LEASE_PATH.read_text(encoding="utf-8"))[2].text
    title, text = rent.split("\n", 1)
    assert title == "2. RENT:" and ft.joined({"heading": title, "text": text}) == rent


# --- 5. saving, stopping, continuing ---

def test_a_failed_call_stops_it_and_the_same_command_continues(tool):
    tool.app = fail_on("B", 3)
    said = tool.run("--run")
    assert tool.code == 1 and "not scored" in said.lower() and "missed" not in said
    assert not tool.public.exists() and not tool.full.exists()
    done = tool.runs()
    assert ("B", 1) in done and ("B", 2) in done and ("B", 3) not in done and len(done) < 10

    tool.app = lambda way, run, n: my_label(n)
    tool.run("--run")
    assert tool.code == 0 and sorted(tool.runs()) == [(w, n) for w in "BC" for n in range(1, 6)]
    missing = Counter(way for way, _ in set(tool.runs()) - set(done))
    assert Counter(len(c["ids"]) for c in tool.calls)[84] == missing["B"]
    assert len(tool.calls) == missing["B"] + 17 * missing["C"]


def test_nothing_more_is_sent_after_a_failed_call(tool):
    tool.app = lambda way, run, n: ConnectionError("cut off")
    tool.run("--run")
    assert len(tool.calls) <= 7, "only the calls that were already under way: 1 of B, 6 of C"
    assert tool.runs() == []


def test_a_failed_call_that_may_be_billed_counts_as_the_most_it_could_cost(tool):
    def spent(error):
        tool.saved.unlink(missing_ok=True)
        tool.app = lambda way, run, n: error
        tool.run("--run")
        return json.loads(tool.saved.read_text())["spent_usd"]

    refusal = ConnectionError("402 no credit")
    refusal.status_code = 402
    assert spent(refusal) == 0
    assert spent(ConnectionError("cut off")) > 0.03


def test_a_call_cut_off_by_a_crash_counts_too(tool):
    tool.app = fail_on("B", 1)
    tool.run("--run")
    state = json.loads(tool.saved.read_text())
    tool.saved.write_text(json.dumps({**state, "spent_usd": 0.0, "open_usd": 1000.0}))
    tool.app = lambda way, run, n: my_label(n)
    assert "not scored" in tool.run("--run").lower() and tool.calls == []


def test_ctrl_c_keeps_the_finished_runs(tool, monkeypatch):
    real = ft.Budget.keep

    def keep(self, run):
        real(self, run)
        if (run["way"], run["run"]) == ("B", 2):
            raise KeyboardInterrupt
    monkeypatch.setattr(ft.Budget, "keep", keep)
    said = tool.run("--run")
    assert tool.code == 1 and "same command" in said and ("B", 2) in tool.runs()
    assert not tool.public.exists()


def test_a_skipped_row_is_asked_once_more_as_in_the_app(tool):
    tool.app = lambda way, run, n: None if n == 9 and way == "B" else my_label(n)
    tool.run("--run")
    assert tool.code == 0 and sum(c["ids"] == ["ROW9"] for c in tool.calls) == 5
    assert tool.result()["ways"]["B"]["not_checked"] == 0


def test_it_does_not_run_a_second_time(tool):
    tool.run("--run")
    before = {p: p.read_bytes() for p in (tool.saved, tool.full, tool.public)}
    for args in ((), ("--run",)):
        assert "already" in tool.run(*args)
        assert tool.code == 1 and tool.calls == [] and tool.asked == []
    assert before == {p: p.read_bytes() for p in before}


def test_without_the_public_report_it_scores_the_saved_runs_and_calls_nothing(tool):
    tool.run("--run")
    first = tool.result()
    tool.public.unlink()
    tool.run("--run")
    assert tool.calls == [] and tool.asked == [] and tool.result() == first


@pytest.mark.parametrize("change", [
    lambda row: [row[0], row[1], row[2] + "!", *row[3:]], lambda row: [*row[:3], "favorable", row[4]]])
def test_rows_may_not_change_between_two_parts(tool, change):
    tool.app = fail_on("B", 3)
    tool.run("--run")
    rows = made_up()
    tool.rows([change(rows[0]), *rows[1:]])
    assert "changed" in tool.run("--run")
    assert tool.code == 1 and tool.calls == []


def test_two_at_the_same_time(tool):
    with ft.only_one():
        assert "already running" in tool.run("--run")
    assert tool.code == 1 and tool.calls == []


# --- 6. the score ---

@pytest.mark.parametrize("labels, usual", [
    (["neutral"] * 3 + ["concerning"] * 2, "neutral"),
    (["concerning", "concerning", "neutral", "neutral", "favorable"], "concerning"),
    (["favorable", "favorable", "neutral", "neutral", "concerning"], "neutral"),
    (["favorable", "favorable", "concerning", "concerning", "neutral"], "concerning"),
    ([None, None, "favorable", "favorable", "neutral"], "favorable"),
    ([None, None, None, "concerning", "concerning"], None)])
def test_the_most_common_label_and_a_tie(labels, usual):
    assert ft.most_common(labels, ft.SAFER_FIRST) == usual
    assert ft.most_common(labels[::-1], ft.SAFER_FIRST) == usual


def test_every_count(tool):
    def app(way, run, n):
        if way == "B":
            if n in (1, 2, 3):       # missed
                return "neutral"
            if n in (41, 75):        # false alarms
                return "concerning"
            if n == 42:              # changed, but the usual label is right
                return "favorable" if run == 1 else "neutral"
        return my_label(n)

    tool.app = app
    tool.run("--run")
    b, c = tool.result()["ways"]["B"], tool.result()["ways"]["C"]
    assert (b["concerning"], b["caught"], b["missed"], b["false_alarms"], b["matches"], b["changed"]) == (
        40, 37, 3, 2, 79, 1)
    assert (c["caught"], c["missed"], c["false_alarms"], c["matches"], c["changed"]) == (40, 0, 0, 84, 0)
    assert b["cost_usd"] == pytest.approx(0.005) and c["cost_usd"] == pytest.approx(0.085)
    assert b["seconds_per_run"] >= 0 and "harm_matches" not in b


def test_a_row_that_is_not_checked_is_missed(tool, monkeypatch):
    monkeypatch.setattr(ft.raters, "_as_rating", lambda p, row, real=ft.raters._as_rating:
                        None if p.id == "ROW1" else real(p, row))
    tool.run("--run")
    b = tool.result()["ways"]["B"]
    assert (b["not_checked"], b["missed"], b["matches"]) == (1, 1, 83)


def test_the_harm_when_there_is_a_harm_column(tool):
    tool.rows([[*row, "home" if row[0] == "ROW1" else "Right " if row[3] == "concerning" else ""]
               for row in made_up()], [*COLUMNS, "harm"])

    def app(way, run, n):
        if n == 2:  # 2 to 2 to 1. the worse harm wins, and mine is "right"
            return ("concerning", ["home", "home", "right", "right", "fixed_cost"][run - 1])
        return "neutral" if n == 3 else my_label(n)
    tool.app = app
    tool.run("--run")
    # 40 concerning rows, less ROW1 (mine is home), ROW2 (theirs is home) and ROW3 (missed)
    assert tool.result()["ways"]["C"]["harm_matches"] == 37


# --- 7. the winner ---

@pytest.mark.parametrize("b, c, winner", [(0, 1, "C"), (1, 0, "C"), (3, 3, "C"), (0, 2, "B"), (5, 1, "C")])
def test_the_winner(b, c, winner):
    ways = {way: {"concerning": 40, "caught": 40 - missed, "missed": missed} for way, missed in (("B", b), ("C", c))}
    assert ft.decide(ways)[0] == winner


@pytest.mark.parametrize("caught, of, ready", [(36, 40, True), (35, 40, False), (9, 10, True), (37, 42, False)])
def test_ready(caught, of, ready):
    way = {"concerning": of, "caught": caught, "missed": of - caught}
    assert ft.decide({"B": way, "C": way}) == ("C", ready)


def test_the_rules_are_printed_with_the_result(tool):
    said = tool.run("--run")
    for part in ("Winner: C", "ready", "misses fewer", "within 1", "90%"):
        assert part in said


# --- what is public ---

def test_the_public_report_has_only_counts(tool):
    tool.app = lambda way, run, n: "neutral" if n == 1 else my_label(n)
    tool.run("--run")
    text = tool.public.read_text()
    for private in ("ROW", "HEADING", "Lease words", "REASON", "Standard"):
        assert private not in text
    report = json.loads(text)
    assert set(report) == {"date", "prompt_version", "rows", "runs_per_way", "total_cost_usd", "ways"}
    assert report["prompt_version"] == "v9" and re.fullmatch(r"\d{4}-\d\d-\d\d", report["date"])
    assert all(isinstance(v, (int, float)) for way in report["ways"].values() for v in way.values())

    full = {r["id"]: r for r in json.loads(tool.full.read_text())["rows"]}
    assert full["ROW1"]["my_label"] == "concerning" and full["ROW1"]["my_reason"] == "MYREASON1"
    assert full["ROW1"]["C"]["usual"] == "neutral" and full["ROW1"]["C"]["reasons"] == ["AIREASON ROW1"] * 5
    assert "Lease words" not in tool.full.read_text() + tool.saved.read_text()


def test_the_private_files_are_in_notes():
    source = (ROOT / "evaluation" / "final_test.py").read_text()
    for line in ('SOURCE = NOTES / "pa_private_labels.csv"', 'SAVED = NOTES / "', 'FULL = NOTES / "',
                 '"evaluation" / "reports" / "final_test.json"'):
        assert line in source


# --- the key ---

@pytest.mark.parametrize("data, left", [
    ({"limit": 10, "limit_remaining": 7.5}, 7.5), ({"limit": None, "limit_remaining": None}, None)])
def test_what_is_left_on_the_key(monkeypatch, data, left):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-made-up")
    asked = []

    def get(url, headers, timeout):
        asked.append((url, headers))
        return httpx.Response(200, json={"data": {"label": "sk-or-...", **data}}, request=httpx.Request("GET", url))
    monkeypatch.setattr(httpx, "get", get)
    assert REAL_KEY_LEFT() == left
    assert asked == [("https://openrouter.ai/api/v1/key", {"Authorization": "Bearer sk-or-made-up"})]


@pytest.mark.parametrize("reply", [httpx.ConnectError("sk-or-made-up"), (401, {}), (200, {}), (200, {"data": {}})])
def test_a_key_problem_never_shows_the_key(monkeypatch, reply):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-made-up")

    def get(url, **kwargs):
        if isinstance(reply, Exception):
            raise reply
        return httpx.Response(reply[0], json=reply[1], request=httpx.Request("GET", url))
    monkeypatch.setattr(httpx, "get", get)
    with pytest.raises(ft.Problem) as e:
        REAL_KEY_LEFT()
    assert "made-up" not in str(e.value) and "could not be read" in str(e.value)


def test_the_key_is_never_printed_or_saved(tool, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "a-very-secret-value")
    tool.app = lambda way, run, n: ConnectionError("bad key a-very-secret-value")
    said = tool.run("--run")
    assert "bad key [hidden]" in said and "a-very-secret" not in said
    assert "a-very-secret" not in tool.saved.read_text()
