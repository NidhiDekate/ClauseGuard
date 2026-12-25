# At most 5 analyses per visit and 25 per day for the whole app.
#
# Models are faked, see test_failures.py. No network, no cost.
# Run: python -m pytest tests/test_limits.py

import sys
import threading
import time
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from test_failures import ROOT, assert_full_report, click, map_of, models  # noqa: F401
from test_screen import choose, open_app

import guardrails
import raters

sys.path.append(str(ROOT))
import api.main  # noqa: E402

DAY_MESSAGE = "ClauseGuard has reached its limit for now. Please try again tomorrow."
VISIT_MESSAGE = "You have used your 5 checks for this visit."
LEASE = "1. RENT. Rent is $900 a month, due on the first day to the Landlord. " * 3


@pytest.fixture(autouse=True)
def fresh_day(monkeypatch):
    monkeypatch.setattr(guardrails, "_runs", {"day": None, "started": 0})


@pytest.fixture
def clock(monkeypatch):
    """Set clock.now to move time. Refuses to give a time without a time zone."""
    class Clock:
        now = datetime(2026, 3, 1, 12, tzinfo=timezone.utc)

    class FakeDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            assert tz is not None, "the server's local time must not decide the reset"
            return Clock.now.astimezone(tz)

    monkeypatch.setattr(guardrails, "datetime", FakeDatetime)
    return Clock


def use_up_the_day():
    for _ in range(guardrails.MAX_ANALYSES_PER_DAY):
        guardrails.start_analysis()


def errors(app):
    return [e.value for e in app.error]


# --- the counter ---

def test_the_numbers():
    assert guardrails.MAX_ANALYSES_PER_VISIT == 5
    assert guardrails.MAX_ANALYSES_PER_DAY == 25


def test_the_26th_run_of_the_day_is_refused(clock):
    use_up_the_day()
    with pytest.raises(guardrails.UsageLimitError, match=DAY_MESSAGE):
        guardrails.start_analysis()


def test_a_refused_visitor_does_not_use_up_the_day(clock):
    for _ in range(50):
        with pytest.raises(guardrails.UsageLimitError, match=VISIT_MESSAGE):
            guardrails.start_analysis(used_this_visit=5)
    use_up_the_day()  # all 25 are still there


def test_two_people_at_once_never_pass_the_limit(clock, monkeypatch):
    class SlowCount(dict):
        """Pauses after every read, so without the lock everyone reads the same number."""
        def __getitem__(self, key):
            value = super().__getitem__(key)
            time.sleep(0.001)
            return value

    monkeypatch.setattr(guardrails, "_runs", SlowCount(day=None, started=0))
    together = threading.Barrier(60)
    results = []

    def visitor():
        together.wait()
        try:
            guardrails.start_analysis()
            results.append("started")
        except guardrails.UsageLimitError:
            results.append("refused")

    threads = [threading.Thread(target=visitor) for _ in range(60)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert (results.count("started"), results.count("refused")) == (25, 35)


def test_the_day_resets_at_midnight_utc(clock):
    # 23:59:59 UTC, written as the time in India, where it is already tomorrow
    india = timezone(timedelta(hours=5, minutes=30))
    clock.now = datetime(2026, 3, 1, 23, 59, 59, tzinfo=timezone.utc).astimezone(india)
    use_up_the_day()
    with pytest.raises(guardrails.UsageLimitError):
        guardrails.start_analysis()
    clock.now += timedelta(seconds=1)
    use_up_the_day()
    with pytest.raises(guardrails.UsageLimitError):
        guardrails.start_analysis()


# --- the live app ---

def test_the_6th_check_of_a_visit_makes_no_model_calls(models):  # noqa: F811
    app = open_app()
    for _ in range(5):
        app = click(app, "Analyze")
        assert_full_report(app)
        assert errors(app) == []
    before = len(models.calls)
    app = click(app, "Analyze")
    assert errors(app) == [VISIT_MESSAGE]
    assert len(models.calls) == before
    assert_full_report(app)  # the report they already have stays on screen
    # another visitor is not affected
    assert_full_report(click(open_app(), "Analyze"))


def test_over_the_daily_limit_makes_no_model_calls(models):  # noqa: F811
    use_up_the_day()
    app = click(open_app(), "Analyze")
    assert errors(app) == [DAY_MESSAGE]
    assert not app.exception and not map_of(app)
    assert models.calls == []


def test_a_run_that_fails_still_counts(models, monkeypatch):  # noqa: F811
    def refuse(paragraphs, way, **kwargs):
        raise raters.TooManyParagraphs("too many")

    monkeypatch.setattr(raters, "rate_lease", refuse)
    app = open_app()
    for _ in range(5):
        app = click(app, "Analyze")
        assert errors(app) == ["too many"]
    assert errors(click(app, "Analyze")) == [VISIT_MESSAGE]
    for _ in range(20):
        guardrails.start_analysis()
    with pytest.raises(guardrails.UsageLimitError):
        guardrails.start_analysis()


def test_a_document_that_cannot_run_does_not_count(models):  # noqa: F811
    app = choose(open_app(), "Paste text")
    app = app.text_area[0].set_value("Too short.").run()
    for _ in range(7):
        app = click(app, "Analyze")
        assert errors(app) == ["This text is empty or too short to check."]
    use_up_the_day()  # all 25 are still there


# --- the api and its frontend, the other way this app is hosted ---

@pytest.fixture
def client(models, monkeypatch):  # noqa: F811
    monkeypatch.setattr(api.main, "log_request", lambda *args, **kwargs: None)
    return TestClient(api.main.app)


def test_the_api_stops_at_the_daily_limit(models, client):  # noqa: F811
    assert client.post("/analyze", json={"document_text": LEASE}).status_code == 200
    assert client.post("/analyze", json={"document_text": "short"}).status_code == 400
    for _ in range(24):
        guardrails.start_analysis()
    before = len(models.calls)
    response = client.post("/analyze", json={"document_text": LEASE})
    assert (response.status_code, response.json()["detail"]) == (429, DAY_MESSAGE)
    assert len(models.calls) == before


@pytest.fixture
def frontend(monkeypatch):
    """The frontend with a fake API. Set api.status and api.body to change its answer."""
    class Api:
        status, body, posts = 200, {"decision_report": []}, 0

    def post(*args, **kwargs):
        Api.posts += 1

        class Response:
            status_code = Api.status

            def json(self):
                return Api.body
        return Response()

    monkeypatch.setattr("requests.post", post)
    monkeypatch.chdir(ROOT)
    app = AppTest.from_file(str(ROOT / "frontend" / "app.py"), default_timeout=60).run()
    return Api, click(app, "Load sample")


def test_the_frontend_stops_after_5_checks(frontend):
    fake_api, app = frontend
    for _ in range(5):
        app = click(app, "Analyze")
        assert errors(app) == []
    app = click(app, "Analyze")
    assert errors(app) == [VISIT_MESSAGE]
    assert fake_api.posts == 5


def test_the_frontend_shows_the_daily_message_and_does_not_count_it(frontend):
    fake_api, app = frontend
    fake_api.status, fake_api.body = 429, {"detail": DAY_MESSAGE}
    for _ in range(6):
        app = click(app, "Analyze")
        assert errors(app) == [DAY_MESSAGE]
    fake_api.status, fake_api.body = 200, {"decision_report": []}
    assert errors(click(app, "Analyze")) == []
