# ClauseGuard Architecture

> **This describes the older pipeline, which the API and `frontend/app.py` still use.**
> `streamlit_app.py` no longer does. It splits the lease into its own paragraphs
> (`src/rag/splitter.py`), rates every one (`src/raters.py`), and shows all of them, so its
> coverage is not bounded by a list of categories.

ClauseGuard is a pipeline, not a single prompt. A document is indexed, then walked through a
LangGraph state machine that ends in a report.

## Pipeline

```mermaid
flowchart TD
    A[Document upload] --> B[Chunking]
    B --> C[Embeddings]
    C --> D[Chroma vector store]
    D --> E[Planner]
    E --> F[Retriever]
    F --> G[Reviewer]
    G --> H[Calculator]
    H --> I[Decision report]
    I -.-> J["SQLite logging"]

    classDef pipeline fill:#E6F1FB,stroke:#185FA5,color:#042C53
    classDef gate fill:#FAEEDA,stroke:#854F0B,color:#412402
    classDef monitor fill:#F1EFE8,stroke:#5F5E5A,color:#2C2C2A,stroke-dasharray: 4 4

    class A,B,C,D,E,F,I pipeline
    class G,H gate
    class J monitor
```

This is a straight line, matching `src/agents/graph.py` exactly:

```
START → planner → retriever → reviewer → calculator → report → END
```

An earlier version of this document showed the Planner forking to the Retriever and the Calculator
in parallel, with both feeding the Reviewer. That was never the shipped graph, and it showed the
Calculator running before the Reviewer, which is the exact bug the reordering fixed. Diagrams drift
from code silently; this one is now generated from reading the edges.

## Nodes

**Chunking** — Splits the document into retrievable pieces. Tries clause numbering first, then
decimal numbering, lettered sections, headings, and paragraphs, using the first that genuinely
splits the text, with fixed-size slicing as a floor. Oversized chunks are split against the
embedding model's real 256-token limit rather than a character estimate. Titles, preambles and
signature blocks are filtered out. See `docs/08` for why clause chunking was kept and how narrow
its margin is over recursive splitting.

**Embeddings** — `sentence-transformers/all-MiniLM-L6-v2`, run locally. 256 word-piece token
limit, which is why chunk size is enforced against its tokenizer.

**Vector store** — Chroma, one collection per document per session. There is no persistent
cross-document index.

**Planner** — Validates the document, then sets up the eight risk categories to check. Coverage is
bounded by that list: a clause outside those categories is never examined. This is a checklist, not
a full document sweep.

**Retriever** — Similarity search over the current document's chunks, k=3. k was 2 until the
retrieval eval measured recall@1 at 75%, recall@2 at 83% and recall@3 at 100%. See `docs/04`.

**Reviewer** — An LLM-as-a-judge. Given a category and the k retrieved candidates, it picks the one
that best answers the category, or returns none if the category is genuinely not addressed. It was
originally an approve-or-reject gate on the top result, which could reject noise but could do
nothing about a miss. Choosing the best of k costs no extra API calls, since it was already one
call per category.

**It has now been evaluated as a judge.** 11/12 recall on categories the document does address, 3/4
on categories it does not, 92% precision on its picks, over 16 cases. Perfectly consistent across two
complete runs, which is worth noting on its own: the classifier moves by up to three clauses between
identical runs and the Reviewer did not move at all. See `docs/11`.

**Calculator** — Numeric work on fee and cost clauses, for example total exposure from an
escalating late fee. It runs after the Reviewer. An earlier version ran it first, and it produced a
confident dollar figure from a clause the Reviewer rejected as irrelevant moments later. That was
fixed by reordering the graph, not by changing either node.

**Decision report** — Findings grouped as concerning, neutral or favorable, each with a
one-sentence plain-language explanation and the source clause attached.

**Whether each explanation actually follows from its clause is now checked.** A different vendor's
model judges every explanation against the clause it cites: 47 of 53 fully grounded, 88.7%. Five carry
the right label and an unsupported claim, which every accuracy figure in this repository scores as a
win. See `docs/10`.

## Monitoring

A SQLite log records requests in structured form: counts, times, and which model, prompt and app
version made the report. It never holds any text of the document.

LangSmith tracing is off. A trace holds the whole text of a visitor's document, so the app and the
API turn it off themselves when they start (`src/no_tracing.py`), also when an environment variable
turns it on. Earlier versions could be traced.

The log does not influence pipeline behaviour. No evaluator or alert runs on top of it, and nothing
is measured from live traffic.

The traces of earlier versions did surface one thing the evaluation reports could not. Per-call latency ranges from
0.6s to 21.6s on clauses of near-identical length, so the averages in the experiment write-ups hide
a 30x spread that is mostly provider variance.

## Where the evidence lives

| Question | Answered in |
|---|---|
| Does clause chunking beat the alternatives? | `docs/08` |
| Does retrieval find the right clause? | `docs/04` |
| Which model, and why? | `docs/05`, `docs/07` |
| What does `concerning` mean? | `docs/06` |
| Do few-shot examples earn their place? | `docs/09` |
| Is the Reviewer any good? | `docs/11` |
| Do the explanations follow from the clauses? | `docs/10` |
| Does the answer address the question asked? | **nowhere, E4** |
| Is the pipeline worth it against one well-prompted call? | **nowhere, E9** |
