# The 10 documents of the last exam: always the same ones, all of them new, and no code can
# read one of them.
#
# Only names. The corpus here is made up.
# Run: python -m pytest tests/test_exam_lock.py

import json
import re

import pytest

from test_expert_check import ROOT, ec, tool  # noqa: F401  also sets the paths

import exam_lock as lock  # noqa: E402

LISTS = json.loads(lock.PATH.read_text(encoding="utf-8"))
EXAM, OTHERS = LISTS["final_exam"], LISTS["examples_and_training"]
USED = {"Dropbox", "Headspace", "Supercell", "Crowdtangle", "Oculus", "Uber", "YouTube", "Booking", "LindenLab",
        "Duolingo", "eBay", "WhatsApp", "Yahoo", "Microsoft"}


def test_the_lists_hold_every_document_that_was_not_used():
    assert len(EXAM) == len(set(EXAM)) == 10 and len(OTHERS) == 26
    assert len({*EXAM, *OTHERS, *USED}) == 50
    assert not {"Airbnb", "Apple", "Facebook", "Spotify"} & set(EXAM)
    assert {"Airbnb", "Facebook", "Spotify"} <= set(OTHERS)


def test_the_10_are_the_ones_of_the_seed():
    assert lock.SEED == LISTS["seed"] == 2027
    assert lock.split([*EXAM, *OTHERS, *USED], USED) == (EXAM, OTHERS)
    assert ec.choose([*EXAM, *OTHERS, *USED])[0] == ["Dropbox", "Headspace", "Supercell"]  # the names are complete


@pytest.mark.parametrize("name", EXAM)
def test_nobody_reads_one_of_the_10(tool, name):  # noqa: F811
    tool.save_corpus([*EXAM, *OTHERS, *USED])
    with pytest.raises(ec.Problem, match="locked for the last exam"):
        ec.read_document(name)
    with ec.corpus() as files:
        for path in (n for n in files.namelist() if n.split("/")[-1].startswith(f"{name}.")):
            for read in (files.read, files.open, lambda p: files.read(files.getinfo(p))):
                with pytest.raises(ec.Problem, match="locked"):
                    read(path)


def test_the_others_can_still_be_read(tool):  # noqa: F811
    tool.save_corpus([*EXAM, *OTHERS, *USED])
    assert ec.read_document("Dropbox").pieces and ec.read_document("Airbnb").pieces


@pytest.mark.parametrize("content", [None, "{", '{"final_exam": []}', json.dumps(LISTS | {"final_exam": EXAM[1:] + ["Airbnb"]})])
def test_without_the_right_list_nothing_is_read(tool, monkeypatch, tmp_path, content):  # noqa: F811
    path = tmp_path / "list.json"
    if content:
        path.write_text(content, encoding="utf-8")
    monkeypatch.setattr(lock, "PATH", path)
    with pytest.raises(ec.Problem, match="Nothing was read"):
        ec.read_document("Shop01")


def test_the_list_is_made_one_time(capsys):
    before = lock.PATH.read_bytes()
    assert lock.main() == 1
    assert lock.PATH.read_bytes() == before and "only one time" in capsys.readouterr().out


def test_no_other_code_opens_the_corpus():
    for path in [*(ROOT / "evaluation").rglob("*.py"), *(ROOT / "src").rglob("*.py")]:
        if path.name not in ("expert_check.py",):
            assert not re.search(r"ZipFile|ToS\.zip", path.read_text(encoding="utf-8")), path.name


def test_the_rules_were_written_down():
    rules = (ROOT / "evaluation" / "accuracy_rules.md").read_text(encoding="utf-8")
    for words in ("Written on December 26, 2026, before any of the new ideas was tested.", "Extra flags: 40 or fewer of the 133",
                  "121 or more of 133", "1 in 20 or fewer", "three tries at most", "$15: $12 for this work and $3 for the lease test"):
        assert words in rules
