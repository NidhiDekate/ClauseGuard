# relabel.py
# Are my own labels steady? It shows 15 of the rows I labelled, without my old label,
# and compares what I say now with what I said then.
#
# usage, from anywhere:
#   python evaluation/relabel.py      # Ctrl+C to stop, the same command to continue
#
# No AI and no network. The original file is only ever read. The picked rows and the
# answers are in one other file, which is saved after every answer.

import csv
import os
import random
import shutil
import sys
import textwrap
from datetime import date
from pathlib import Path

NOTES = Path(__file__).resolve().parents[1] / "notes"
SOURCE = NOTES / "pa_private_labels.csv"
ANSWERS = NOTES / "relabel_answers.csv"

OPEN_DAY = date(2026, 12, 28)
ROWS, ENOUGH = 15, 13
COLUMNS = ("id", "heading", "text", "label", "reason")
UNSURE = "UNSURE"
KEYS = {"c": "concerning", "n": "neutral", "f": "favorable", "u": UNSURE}
LABELS = {label.casefold(): label for label in KEYS.values()}


class Problem(Exception):
    """A file is not what it should be. The message is what the person sees."""


def read_csv(path, columns):
    """The rows as dicts, without the empty ones."""
    try:
        with open(path, newline="", encoding="utf-8-sig") as f:  # -sig: Excel adds a hidden mark
            rows = list(csv.reader(f))
    except FileNotFoundError:
        raise Problem(f"{path} was not found.")
    except UnicodeDecodeError:
        raise Problem(f"{path.name} is not UTF-8 text. Save it again as \"CSV UTF-8\".")
    except (OSError, csv.Error) as e:
        raise Problem(f"{path.name} could not be read: {e}")
    header = [name.strip() for name in rows[0]] if rows else []
    if missing := [c for c in columns if c not in header]:
        raise Problem(f"{path.name} has a column missing: {', '.join(missing)}. "
                      f"It should have: {', '.join(columns)}.")
    out = []
    for cells in rows[1:]:
        if not any(cell.strip() for cell in cells):
            continue
        if len(cells) != len(header):
            raise Problem(f"{path.name}: the row with id {cells[0]!r} has {len(cells)} cells, but there are "
                          f"{len(header)} columns. Text with a comma in it needs quotes around it.")
        out.append(dict(zip(header, cells)))
    ids = [row["id"].strip() for row in out]
    if "" in ids:
        raise Problem(f"{path.name}: a row has no id.")
    if twice := [i for i in dict.fromkeys(ids) if ids.count(i) > 1]:
        raise Problem(f"{path.name}: an id is there more than once: {', '.join(twice)}.")
    return dict(zip(ids, out))


def read_labels():
    """({id: row}, {id: old label}), in the order of the file."""
    rows = read_csv(SOURCE, COLUMNS)
    labels = {i: LABELS.get(row["label"].strip().casefold()) for i, row in rows.items()}
    # does not say what the label is, because that row could be one of the 15
    if wrong := [i for i, label in labels.items() if label is None]:
        raise Problem(f"{SOURCE.name}: the label is not concerning, neutral, favorable or UNSURE in the rows "
                      f"with these ids: {', '.join(wrong)}.")
    if len(rows) < ROWS:
        raise Problem(f"{SOURCE.name} has {len(rows)} rows, and at least {ROWS} are needed.")
    return rows, labels


def save(answers):
    # a new file that takes the old one's place, so a crash can not leave half a file
    new = ANSWERS.with_name(ANSWERS.name + ".new")
    with open(new, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([("id", "answer"), *answers.items()])
    os.replace(new, ANSWERS)


def load_or_pick(rows):
    """{id: answer} of the picked rows. "" is not answered yet. Picks only once."""
    if not ANSWERS.exists():
        answers = dict.fromkeys(random.sample(list(rows), ROWS), "")
        save(answers)
        return answers
    answers = {i: row["answer"].strip() for i, row in read_csv(ANSWERS, ("id", "answer")).items()}
    if len(answers) != ROWS or not set(answers.values()) <= {"", *LABELS.values()}:
        raise Problem(f"{ANSWERS.name} is not as this tool saved it, so it was left alone. "
                      f"It needs {ROWS} rows, each with an answer from this tool or none.")
    if gone := [i for i in answers if i not in rows]:
        raise Problem(f"These picked ids are no longer in {SOURCE.name}: {', '.join(gone)}.")
    return answers


def show(row, number):
    width = min(shutil.get_terminal_size().columns, 90)
    print(f"\n{'-' * width}\n{number} of {ROWS}\n")
    for part in (row["heading"], row["text"]):
        for line in part.strip().splitlines():
            print(textwrap.fill(line, width))
        print()


def ask():
    print("c = concerning   n = neutral   f = favorable   u = unsure")
    while (key := input("Your label: ").strip().lower()) not in KEYS:
        print("Please type c, n, f or u.")
    return KEYS[key]


def print_result(labels, answers):
    match = {i for i, answer in answers.items() if answer == labels[i] != UNSURE}
    print(f"\n{len(match)} of {ROWS} match.")
    if len(match) < ENOUGH:
        print("Label all rows again, slowly.")
        return
    print("Your labels hold.")
    again = [i for i, label in labels.items() if label == UNSURE or (i in answers and i not in match)]
    print(f"Look at these again: {', '.join(again)}" if again else "Nothing to look at again.")


def main(today=None):
    if (today or date.today()) < OPEN_DAY:
        print("Too early. Come back on December 28.")
        return 0
    try:
        rows, labels = read_labels()
        answers = load_or_pick(rows)
        for number, (i, answer) in enumerate(answers.items(), start=1):
            if not answer:
                show(rows[i], number)
                answers[i] = ask()
                save(answers)
        print_result(labels, answers)
        return 0
    except Problem as e:
        print(e)
    except OSError as e:
        print(f"{ANSWERS.name} could not be saved: {e}")
    except (KeyboardInterrupt, EOFError):
        print("\nStopped. Your answers are saved. Run the same command to continue.")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
