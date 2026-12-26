# After a run, the document must be gone from memory, but never while another
# run is still using it.
#
# Real chunker, real Chroma, real MCP tool. Models and embeddings are faked, so
# no network and no cost. Run: python -m pytest tests/test_forget.py

import threading

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

import test_failures  # noqa: F401  sets fake keys before the app loads
import graph

REAL_SEARCH = graph._search_all_categories  # the models fixture replaces it

import clause_search_server as server  # noqa: E402
import guardrails  # noqa: E402
import retriever  # noqa: E402
from test_export import downloads, pdf_text  # noqa: E402, F401
from test_failures import assert_full_report, click, models, page_text, rate_limit, start  # noqa: E402, F401
from test_screen import FTC, choose, open_app  # noqa: E402

OTHER = FTC.replace("$685", "$990")


@pytest.fixture
def stores(models, monkeypatch):  # noqa: F811
    """Every Chroma store built, as (document, store)."""
    built = []
    real = server.build_retriever

    def spy(document_text, *args, **kwargs):
        store = real(document_text, *args, **kwargs)
        built.append((document_text, store))
        return store

    monkeypatch.setattr(retriever, "HuggingFaceEmbeddings",
                        lambda model_name: DeterministicFakeEmbedding(size=32))
    monkeypatch.setattr(retriever, "token_counter", lambda: lambda text: len(text) // 4)
    monkeypatch.setattr(server, "build_retriever", spy)
    monkeypatch.setattr(graph, "_search_all_categories", REAL_SEARCH)
    server._retriever_cache.clear()
    return built


def run(document):
    return graph.graph.invoke({"document_text": document, "document_type": "lease"})


def in_chroma(stores):
    """Documents from this test whose collection still exists in Chroma."""
    if not stores:
        return []
    names = {c.name for c in stores[0][1]._client.list_collections()}
    return [document for document, store in stores if store._collection_name in names]


def assert_forgotten(stores, builds=1):
    assert len(stores) == builds
    assert in_chroma(stores) == []
    assert server._retriever_cache == {}


def in_threads(*jobs):
    """Run each job in its own thread. Returns (threads, errors)."""
    failures = []

    def guarded(job):
        try:
            job()
        except BaseException as e:
            failures.append(e)

    threads = [threading.Thread(target=guarded, args=(job,), daemon=True) for job in jobs]
    [t.start() for t in threads]
    return threads, failures


# --- after one run ---

def test_forgotten_after_a_run_and_built_once(stores):
    report = run(FTC)["decision_report"]
    assert len(report) == 8
    for finding in report:  # the end of the clause, because a split clause repeats its number in front
        assert " ".join(finding["clause"].split())[-60:] in " ".join(FTC.split())
    assert_forgotten(stores)


def test_the_app_puts_nothing_in_a_store(stores, downloads):  # noqa: F811
    """It rates the paragraphs directly, so no copy of the lease goes to Chroma."""
    app = start(choose(open_app(), "Use a sample"))
    assert_forgotten(stores, builds=0)
    for _ in range(2):  # the second time is the page redrawing, as a download click does
        assert_full_report(app)
        assert "This could cost you money." in page_text(app)
        assert "FTC sample lease" in pdf_text(downloads[-1])
        app = app.run()


def test_forgotten_when_search_fails(stores, monkeypatch):
    real, calls = server.retrieve_clauses, []

    def fail_on_the_third(*args, **kwargs):
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("search broke")
        return real(*args, **kwargs)

    monkeypatch.setattr(server, "retrieve_clauses", fail_on_the_third)
    with pytest.raises(Exception, match="search broke"):
        run(FTC)
    assert_forgotten(stores)


def test_forgotten_when_every_model_fails(stores, models):  # noqa: F811
    models.reply = lambda node, provider, text: rate_limit()
    assert {f["status"] for f in run(FTC)["decision_report"]} == {"error"}
    assert_forgotten(stores)


def test_forgotten_when_a_later_step_crashes(stores, monkeypatch):
    def crash(*args):
        raise RuntimeError("later step broke")

    monkeypatch.setattr(graph, "_classify_one", crash)
    with pytest.raises(RuntimeError, match="later step broke"):
        run(FTC)
    assert_forgotten(stores)


def test_forgotten_when_the_tool_is_called_outside_a_run(stores):
    assert server.clause_search(FTC, "rent", k=2)
    assert_forgotten(stores)


def test_a_failed_delete_does_not_cost_the_report(stores, monkeypatch, capsys):
    from langchain_chroma import Chroma

    def broken(self):
        raise RuntimeError("chroma is stuck")

    monkeypatch.setattr(Chroma, "delete_collection", broken)
    assert len(run(FTC)["decision_report"]) == 8
    assert server._retriever_cache == {}
    assert "could not delete" in capsys.readouterr().out


# --- two runs at once ---

@pytest.fixture
def slow_run(stores, monkeypatch):
    """Start a run that stops halfway through its searches until released."""
    class Slow:
        halfway, release = threading.Event(), threading.Event()

    real, me = server.retrieve_clauses, {}

    def start(document):
        def job():
            me["searches"] = 0
            me["report"] = run(document)["decision_report"]
        me["document"] = document
        threads, Slow.failures = in_threads(job)
        assert Slow.halfway.wait(20), Slow.failures
        return threads[0]

    def search(store, query, k=3):
        # only the first run to arrive is held, at its 4th search
        if not Slow.halfway.is_set():
            me["searches"] += 1
            if me["searches"] == 4:
                Slow.halfway.set()
                assert Slow.release.wait(20)
        return real(store, query, k=k)

    monkeypatch.setattr(server, "retrieve_clauses", search)
    Slow.start, Slow.me = staticmethod(start), me
    yield Slow
    Slow.release.set()


@pytest.mark.parametrize("second", [FTC, OTHER], ids=["same document", "different document"])
def test_a_finished_run_leaves_the_other_run_alone(stores, slow_run, second):
    thread = slow_run.start(FTC)
    assert len(run(second)["decision_report"]) == 8
    assert in_chroma(stores) == [FTC], "the first run is still using this document, and only this one"
    assert len(server._retriever_cache) == 1
    slow_run.release.set()
    thread.join(20)
    assert not slow_run.failures
    assert len(slow_run.me["report"]) == 8
    assert_forgotten(stores, builds=1 if second == FTC else 2)


def test_many_runs_at_once_leave_nothing_behind(stores):
    reports = []
    together = threading.Barrier(8)

    def job(document):
        def go():
            together.wait(20)
            for _ in range(3):
                reports.append(run(document)["decision_report"])
        return go

    threads, failures = in_threads(*[job(FTC if i % 2 else OTHER) for i in range(8)])
    [t.join(60) for t in threads]
    assert failures == []
    assert len(reports) == 24
    assert all(f["status"] == "found" for r in reports for f in r)
    assert in_chroma(stores) == [] and server._retriever_cache == {}
