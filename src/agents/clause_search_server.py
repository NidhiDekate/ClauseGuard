# clause_search_server.py
# custom mcp server exposing clause_search as a tool - this is what makes
# ClauseGuard's retrieval an actual mcp tool an agent can call, instead of
# just a python function only this codebase knows about.
#
# install: pip install fastmcp --break-system-packages
# run standalone to sanity check: python src/agents/clause_search_server.py

import hashlib
import sys
import threading
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "rag"))
from retriever import build_retriever, retrieve_clauses  # noqa: E402

from fastmcp import FastMCP

mcp = FastMCP("clauseguard-retrieval")

# cache retrievers by document hash so we don't re-embed the same document
# on every single query during one document's analysis - the planner will
# likely call this several times per document (once per concern category)
_retriever_cache = {}

# how many runs are using each document right now. two people can analyze the
# same document at once, and they share one retriever.
_in_use = Counter()

# covers building and deleting too. without it, two runs could both build the same
# document, and the copy that lost would stay in chroma with nothing pointing to it.
_lock = threading.Lock()


def _key(document_text):
    return hashlib.sha256(document_text.encode()).hexdigest()


@contextmanager
def document_in_use(document_text):
    """Keep a document's retriever while this block runs, then forget the document.

    The last user out removes it from the cache and deletes its chroma collection,
    whether the block worked or failed.
    """
    key = _key(document_text)
    with _lock:
        _in_use[key] += 1
    try:
        yield
    finally:
        with _lock:
            _in_use[key] -= 1
            if _in_use[key] == 0:
                del _in_use[key]
                retriever = _retriever_cache.pop(key, None)
                if retriever is not None:
                    try:
                        retriever.delete_collection()
                    except Exception as e:
                        # must not cost the visitor the report, but must be visible.
                        print(f"  [could not delete a document from chroma: {type(e).__name__}]", flush=True)


def _get_retriever(document_text):
    key = _key(document_text)
    with _lock:
        if key not in _retriever_cache:
            _retriever_cache[key] = build_retriever(document_text)
        return _retriever_cache[key]


@mcp.tool
def clause_search(document_text: str, query: str, k: int = 3) -> list[str]:
    """Search a document for clauses relevant to a query. Returns up to k matching clause texts, most relevant first."""
    # a run already holds the document, so this changes nothing there. it means a
    # call from outside a run, or one that outlives its run, leaves nothing behind.
    with document_in_use(document_text):
        retriever = _get_retriever(document_text)
        return retrieve_clauses(retriever, query, k=k)


if __name__ == "__main__":
    mcp.run()
