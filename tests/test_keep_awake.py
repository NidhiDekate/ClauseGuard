# .github/workflows/keep-awake.yml waits for the button that starts a check. When that button
# got a new name, the job failed and the app could fall asleep. This compares the two.
#
# No browser, no network, no cost.
# Run: python -m pytest tests/test_keep_awake.py

import re

import pytest

from test_failures import ROOT, models  # noqa: F401
from test_screen import open_app

JOB = (ROOT / ".github/workflows/keep-awake.yml").read_text(encoding="utf-8")
[PATTERN] = re.findall(r'START = re\.compile\(r"(.*)"\)', JOB)


def test_the_job_finds_the_button_of_the_app(models):  # noqa: F811
    assert "name=START" in JOB
    assert [b.label for b in open_app().button if re.search(PATTERN, b.label)] == ["Check my document"]


@pytest.mark.parametrize("name, found", [("Check my document", True), ("Start review", True), ("Analyze", True),
                                         ("Check another document", False), ("Yes, get this app back up!", False)])
def test_the_names_it_accepts(name, found):
    assert bool(re.search(PATTERN, name)) is found
