# The relabel tool: it shows no old label, picks once, saves every answer, and never
# touches the original file.
#
# Every row is made up, in a temporary folder. Nothing here opens notes/.
# Run: python -m pytest tests/test_relabel.py

import csv
import sys
from datetime import date
from pathlib import Path

import pytest

sys.path.append(str(Path(__file__).resolve().parents[1] / "evaluation"))
import relabel  # noqa: E402

OPEN_DAY = date(2026, 12, 28)
COLUMNS = ["id", "heading", "text", "label", "reason"]
KEYS = {"concerning": "c", "neutral": "n", "favorable": "f", "UNSURE": "u"}


def write(path, rows, columns=COLUMNS, encoding="utf-8"):
    with open(path, "w", newline="", encoding=encoding) as f:
        csv.writer(f).writerows([columns, *rows])


def made_up(count=20, label=lambda n: "neutral"):
    return [[f"p{n}", f"Heading {n}.", f"Text number {n}, with a comma.\nAnd a second line.", label(n), f"OLDREASON{n}"]
            for n in range(1, count + 1)]


@pytest.fixture
def tool(monkeypatch, tmp_path, capsys):
    """tool.run(answer) runs it. answer(n) gives what is typed for the row "Heading n."."""
    class Tool:
        source, saved = tmp_path / "labels.csv", tmp_path / "relabel_answers.csv"

        def run(self, answer=lambda n: "n", today=OPEN_DAY):
            self.shown = []

            def typed(prompt=""):
                screen = capsys.readouterr().out
                self.screens.append(screen)
                if "Heading " in screen:
                    self.shown.append(int(screen.split("Heading ")[1].split(".")[0]))
                reply = answer(self.shown[-1])
                if isinstance(reply, type):
                    raise reply
                return reply

            self.screens = []
            monkeypatch.setattr("builtins.input", typed)
            self.code = relabel.main(today)
            return " ".join(capsys.readouterr().out.split())

        def answers(self):
            with open(self.saved, newline="", encoding="utf-8") as f:
                return {r["id"]: r["answer"] for r in csv.DictReader(f)}

    tool = Tool()
    monkeypatch.setattr(relabel, "SOURCE", tool.source)
    monkeypatch.setattr(relabel, "ANSWERS", tool.saved)
    write(tool.source, made_up())
    return tool


# --- 1. the date ---

@pytest.mark.parametrize("today", [date(2026, 12, 25), date(2026, 12, 27)])
def test_too_early(tool, today):
    tool.source.unlink()  # it stops before it opens anything
    assert tool.run(today=today) == "Too early. Come back on December 28."
    assert tool.shown == [] and not tool.saved.exists()


@pytest.mark.parametrize("today", [OPEN_DAY, date(2027, 1, 5)])
def test_not_too_early(tool, today):
    tool.run(today=today)
    assert len(tool.shown) == 15


# --- 2 and 4. picked once, saved after every answer ---

def test_fifteen_different_rows_are_picked(tool):
    tool.run()
    assert len(set(tool.shown)) == 15 and set(tool.shown) <= set(range(1, 21))


def test_the_pick_is_random(tool):
    picks = set()
    for _ in range(5):
        tool.run()
        picks.add(tuple(tool.shown))
        tool.saved.unlink()
    assert len(picks) > 1


@pytest.mark.parametrize("stop", [KeyboardInterrupt, EOFError])
def test_stop_and_continue(tool, stop):
    seen = []

    def four_then_stop(n):
        # what is on disk already has every answer before this one
        assert sum(bool(a) for a in tool.answers().values()) == len(seen)
        if len(seen) == 4:
            return stop
        seen.append(n)
        return "c"

    assert "Run the same command to continue" in tool.run(four_then_stop)
    picked = list(tool.answers())
    assert len(picked) == 15 and [p for p in picked if tool.answers()[p]] == [f"p{n}" for n in seen]
    tool.run()
    assert [f"p{n}" for n in tool.shown] == picked[4:], "the same rows, and none asked twice"
    assert list(tool.answers()) == picked
    assert list(tool.answers().values()) == ["concerning"] * 4 + ["neutral"] * 11


def test_stopping_before_the_first_answer_keeps_the_pick(tool):
    tool.run(lambda n: KeyboardInterrupt)
    picked = list(tool.answers())
    tool.run()
    assert list(tool.answers()) == picked


def test_when_done_it_only_shows_the_result_again(tool):
    first = tool.run()
    assert "Your labels hold" in first
    assert "Your labels hold" in tool.run() and tool.shown == []


# --- 3. what is on the screen ---

def test_only_the_heading_and_the_text_are_shown(tool):
    write(tool.source, made_up(label=lambda n: "Favorable"))
    tool.run()
    for n, screen in zip(tool.shown, tool.screens):
        assert f"Heading {n}." in screen
        assert f"Text number {n}, with a comma.\nAnd a second line." in screen
        assert "OLDREASON" not in screen and f"p{n}" not in screen
        assert "Favorable" not in screen


@pytest.mark.parametrize("typed, saved", [
    ("c", "concerning"), ("n", "neutral"), ("f", "favorable"), ("u", "UNSURE"), (" C ", "concerning")])
def test_the_four_keys(tool, typed, saved):
    tool.run(lambda n: typed)
    assert set(tool.answers().values()) == {saved}


def test_another_key_is_asked_again(tool):
    typed = iter(["x", "", "concerning", "c"] + ["n"] * 14)
    tool.run(lambda n: next(typed))
    assert list(tool.answers().values()) == ["concerning"] + ["neutral"] * 14


# --- 5. the original file ---

def test_the_original_is_never_changed(tool):
    before = tool.source.read_bytes()
    tool.run(lambda n: "c")
    tool.run()
    assert tool.source.read_bytes() == before
    assert {p.name for p in tool.source.parent.iterdir()} == {"labels.csv", "relabel_answers.csv"}


# --- 6. the result ---

def wrong_for(count):
    """Wrong for the first rows shown, right for the rest."""
    seen = []

    def answer(n):
        seen.append(n)
        return "c" if len(seen) <= count else "n"
    answer.seen = seen
    return answer


@pytest.mark.parametrize("wrong", [0, 2])
def test_thirteen_or_more_hold(tool, wrong):
    answer = wrong_for(wrong)
    said = tool.run(answer)
    assert f"{15 - wrong} of 15 match" in said and "Your labels hold" in said
    assert "Label all rows again" not in said
    ids = [f"p{n}" for n in sorted(answer.seen[:wrong])]
    assert (f"Look at these again: {', '.join(ids)}" if ids else "Nothing to look at again") in said


def test_twelve_or_fewer_do_not(tool):
    said = tool.run(wrong_for(3))
    assert "12 of 15 match" in said and said.endswith("Label all rows again, slowly.")
    assert "hold" not in said


def test_unsure_is_never_a_match(tool):
    write(tool.source, made_up(label=lambda n: "unsure"))
    assert "0 of 15 match" in tool.run(lambda n: "u")


def test_every_unsure_row_of_the_file_is_listed_once(tool):
    # 20 is UNSURE. it is listed when it was picked and when it was not
    write(tool.source, made_up(label=lambda n: "Unsure" if n == 20 else "neutral"))
    for _ in range(12):
        said = tool.run()
        assert said.endswith("Look at these again: p20")
        tool.saved.unlink()


def test_letter_case_does_not_matter(tool):
    write(tool.source, made_up(label=lambda n: ["CONCERNING", "Concerning ", "concerning"][n % 3]))
    assert "15 of 15 match" in tool.run(lambda n: "c")


# --- 7. files that are not what it expects ---

def refused(tool, *parts):
    said = tool.run()
    assert tool.code == 1 and tool.shown == []
    for part in parts:
        assert part in said, said
    return said


def test_no_file(tool):
    tool.source.unlink()
    refused(tool, "labels.csv", "not found")


@pytest.mark.parametrize("missing", COLUMNS)
def test_a_missing_column(tool, missing):
    write(tool.source, [], [c for c in COLUMNS if c != missing])
    refused(tool, f"missing: {missing}")
    assert not tool.saved.exists()


def test_a_wrong_label_names_the_row_but_not_the_label(tool):
    write(tool.source, made_up(label=lambda n: {3: "concering", 5: ""}.get(n, "neutral")))
    said = refused(tool, "p3, p5", "concerning, neutral, favorable or UNSURE")
    assert "concering" not in said.split()
    assert not tool.saved.exists()


def test_an_id_that_is_missing_or_there_twice(tool):
    rows = made_up()
    rows[4][0] = "p1"
    write(tool.source, rows)
    refused(tool, "more than once", "p1")
    rows[4][0] = " "
    write(tool.source, rows)
    refused(tool, "no id")


def test_a_comma_without_quotes(tool):
    tool.source.write_text(tool.source.read_text() + "p21,Rent,You pay, always,neutral,because\n")
    refused(tool, "p21", "5 columns")


def test_fewer_than_fifteen_rows(tool):
    write(tool.source, made_up(14))
    refused(tool, "14 rows", "15")


def test_a_file_that_is_not_utf8(tool):
    write(tool.source, [["p0", "Caf\u00e9", "x", "neutral", "x"]] + made_up(), encoding="latin-1")
    refused(tool, "UTF-8")


def test_a_file_saved_by_excel(tool):
    """It starts with a mark that is not visible, and can end in empty rows."""
    write(tool.source, made_up() + [[""] * 5], encoding="utf-8-sig")
    assert "15 of 15 match" in tool.run()


@pytest.mark.parametrize("content", ["", "id,answer\np1,neutral\n", "id,label\np1,x\n",
                                     "id,answer\n" + "".join(f"p{n},maybe\n" for n in range(1, 16)),
                                     "id,answer\n" + "p1,neutral\n" * 15])
def test_a_broken_answers_file_is_left_alone(tool, content):
    tool.saved.write_text(content)
    refused(tool, "relabel_answers.csv")
    assert tool.saved.read_text() == content


def test_a_picked_row_that_is_gone(tool):
    tool.run(lambda n: KeyboardInterrupt)
    gone = next(iter(tool.answers()))
    write(tool.source, [r for r in made_up() if r[0] != gone])
    refused(tool, gone, "no longer")


def test_the_real_paths_and_no_network():
    source = Path(relabel.__file__).read_text()
    assert 'NOTES / "pa_private_labels.csv"' in source and 'NOTES / "relabel_answers.csv"' in source
    imported = {line.split()[1] for line in source.splitlines() if line.startswith(("import ", "from "))}
    assert imported <= {"csv", "os", "random", "shutil", "sys", "textwrap", "datetime", "pathlib"}
