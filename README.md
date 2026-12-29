# ClauseGuard

> Give it a lease or another contract, and get back the paragraphs that could cost you, each one linked to the exact text it came from.

ClauseGuard reads every paragraph of a document, labels each one, puts the ones that could cost you the most first, and explains each in one plain sentence. This is an early version. It still warns too often, and an explanation can leave out an exception, so always read the original words. It uses AI, so it can miss things or get them wrong, and it is not legal advice.

The app checks leases, terms and conditions, privacy policies, job contracts, insurance policies, loans, service contracts and other agreements. `google/gemini-3.6-flash` rates leases, and `google/gemini-3.8-flash` rates everything else. If one of them fails, `anthropic/claude-sonnet-5.6` does its work.

**For the app as it is now, only online terms of service have been tested**, one time, on 5 documents that legal experts had marked. The result is under "Final test of the new app" below. The test for leases has not been run yet, and the other kinds of documents have no test. The older 53 clauses below also come from two Terms of Service documents, but they were used on the older pipeline.

## Live demo

https://clauseguard-ai.streamlit.app/

## What this project is for

This is an AI engineering case study. The application works, but the point of the repository is the set of questions behind it: how should a contract be chunked, does the retrieval actually find the right clause, which model should classify it, do few-shot examples earn their place, and how do you know any of the answers are real.

Every one of those was measured on the older pipeline rather than assumed, and the write-ups include the experiments that failed and the numbers that turned out to be wrong.

In August 2026 the whole project was re-audited from scratch. That audit found 67 defects in my own work, including a data leak that invalidated every accuracy number I had published. Those numbers are corrected below. The story of the audit is in `docs/12_what_i_learned.md`.

## Results

**These numbers are not from the new app.** The 53-clause, 28-clause, faithfulness and retrieval numbers below were measured on the older pipeline and older prompts. So were the other numbers in this section. The new app has new prompts (v9 for leases, g2 for everything else) and rates five paragraphs in one call, so these numbers do not say how good it is.

All figures are scored on 53 labelled clauses from 5 real documents: 3 leases and 2 Terms of Service. I labelled them by hand first. In August 2026, Claude, an AI model, applied the written rubric to all 53, and I reviewed the result. Five labels changed. The test set also holds 10 clauses from 3 synthetic documents; those are used only to check the pipeline runs end to end and are never scored.

**Always state the baseline.** The label distribution is 36 concerning, 11 neutral, 6 favorable, so a classifier that answers "concerning" every time scores 67.9%. Any number near that line has learned nothing.

**Clause classifier, prompt v6 zero-shot, three runs per model at temperature 0:**

| | `gemini-3.6-flash` (default then) | `gpt-oss-120b` (fallback then) |
|---|---|---|
| Correct, per run | 44, 44, 44 | 41, 41, 44 |
| Missed concerning clauses | **0, 0, 0** | 1, 1, 1 |
| Coverage | 100% | 100% |
| Cost per 53 clauses | $0.15 | $0.014 |
| Majority-class baseline | 67.9% | 67.9% |

The three `gpt-oss-120b` runs in this table went through OpenRouter. The script and the report it saved at the time say Groq, but that is wrong for these runs.

**On accuracy these two models are not distinguishable.** Both reach 44 of 53 and their ranges
overlap. Quoting a 3-point gap from any single pair of runs would be quoting noise.

**And a stable total is not a stable system.** Gemini scores 44 in all three runs, but two
clauses flip between runs in opposite directions, so nine are wrong every time and the errors
cancel. Only per-clause reporting shows that.

**On the safety metric they separate cleanly.** Gemini missed zero concerning clauses in all
three runs; the fallback missed exactly one in all three. No overlap, and both perfectly
consistent. Recall on `concerning` is the metric that matters here: a missed one-sided clause
reaches a person who trusted the tool to catch it, while a false alarm costs a few seconds of
reading.

**Single runs of this evaluation are unstable.** With the same prompt and the same clauses at
temperature 0, `gpt-oss-120b` has scored 41, 41, 43 and 44. Every number above
is reported as a range for that reason, and `evaluation/eval_models.py --repeat N` is how they
were produced.

**Held-out evaluation.** 28 clauses from a Boston Housing Authority lease used in no other part of this project at the time, labelled separately by me and by Claude, an AI model. `gemini-3.6-flash` scored 21/28, 75%, against a 50% baseline, with **zero missed concerning clauses**. The correct answers were settled between my labels and Claude's, with the reasons written down. No second person has labelled this set. Full write-up in `docs/07_held_out_evaluation.md`. Those figures were measured under prompt v5 and were not re-measured under v6, because a held-out set only works once.

**Latency is not a stable number.** LangSmith traces of the older pipeline showed per-call latency ranging from 0.6s to 21.6s on clauses of near-identical length and token count. The averages reported in the experiment write-ups hide a distribution with a 30x spread, most of it provider variance rather than model behaviour. Treat every latency comparison in this repository as weak.

**Faithfulness.** 47 of 53 explanations are fully grounded in their clause, 88.7%, judged by a
different model from a different vendor. **Five carry the right label and a claim the clause does
not support**, which every accuracy figure above scores as a win. Two shapes recur: stating that a
protection is absent when the clause is simply silent on it, and importing a term from a different
clause in the same document, so the sentence is true about the contract and false about the clause
it cites. Full write-up in `docs/10_faithfulness_evaluation.md`,
`docs/11_reviewer_as_judge.md`.

**Retrieval.** Every correct clause is within the top 3 retrieved chunks. Recall@1 75%, recall@2 83%, recall@3 100%, over 12 cases where an answer exists. The older pipeline fetches 3.

**Chunking.** Clause-boundary chunking finds every answer at k=3. Against recursive character splitting, which is what most production RAG uses, it is better on 4 of 12 cases and worse on none, which at n=12 is suggestive and not conclusive. It beats naive fixed-size slicing by a wide margin, but that is a weak baseline and the earlier version of this README oversold it.

**Few-shot examples.** Removed. They tied with zero-shot on accuracy, cost 55% more input tokens, and were the surface that leaked the test set into the prompt in the first place.

Write-ups: `docs/05_model_selection.md`, `docs/06_annotation_guidelines.md`, `docs/07_held_out_evaluation.md`, `docs/08_chunking_comparison.md`, `docs/09_few_shot_ablation.md`, `docs/10_faithfulness_evaluation.md`, `docs/11_reviewer_as_judge.md`. Earlier experiments in `docs/01` to `docs/03`, each carrying a banner where its numbers have been superseded.

## Final test of the new app

**Lease test:** Not run yet. The result will go here, good or bad.

### Expert exam, December 25, 2026

I tested the app one time on 5 terms of service that I had not used before: Duolingo, eBay,
WhatsApp, Yahoo and Microsoft. Legal experts had marked them for the CLAUDETTE dataset
(Lippi et al., 2019).

- It flagged 65 of the 72 paragraphs that the experts marked as possibly unfair. The pass
  mark was 65, and I set it before the test.
- It flagged 20 of the 21 that they marked as clearly unfair.
- It also flagged 45 of 72 other paragraphs. That is too many, and I am working on it now.

The experts only marked 8 kinds of terms under EU law, so not every extra flag is a mistake.
The documents are public, so the models may have seen them in training.

The explanations are not tested yet. An AI model compared 43 of them with the original text
and found 11 that left out an exception or said more than the text. I have not checked all
of them by hand.

## The finding this project is actually about

I labelled 28 clauses from a lease used nowhere else in this project at the time. Claude, an AI model, labelled the same 28 separately. We agreed on 15 of 28. Cohen's kappa 0.32.

I was labelling on harm, meaning what could cost this person money. Claude was given the definitions from my old prompt, and those asked what is unusual for this kind of document. So part of the gap came from the instructions. It does not show that two people would disagree, because no second person has labelled this set.

What it did show is that my prompt and my own judgement were asking different questions. I had never written down which one the project meant.

That single finding invalidated every number in the project and produced `docs/06_annotation_guidelines.md`, the annotation rubric that should have existed from the start.

## Architecture

The app is `streamlit_app.py`. It works like this:

1. It splits the document into its own paragraphs (`src/rag/splitter.py` for leases, `src/rag/agreement_splitter.py` for the rest). In an agreement that is not a lease, parts with nothing to rate are left out, and the report names them.
2. It sends them to the model five at a time, and asks it to rate each one (`src/raters.py`).
3. If a paragraph comes back without a full rating, it asks for that one once more. A paragraph that still has no rating is shown as "not checked".
4. It puts the concerning paragraphs first. In a lease, the worst harm is at the top. In another agreement, one last call gets the full text of all of them and gives each one a flag: "Watch out" for the one-sided ones, worst first, or "Good to know" for normal rules that can still cost you something (`src/read_first.py`). When the AI is not sure, leaves one out, or the call fails, it is "Watch out". Every flagged paragraph is in one of the two lists.
5. It shows every paragraph with its text on the screen. The PDF lists every paragraph too, but only the ones to watch out for, the ones without a checked explanation and the ones that were not checked have their text there. In a lease, that is every concerning one.

The order of harm in a lease is: you could lose your home, you could owe money with no upper limit, you give up a right, the landlord decides alone, you could owe a set amount. Home is first because it is the place where you stay and operate from. If you lose your home, you lose stability, safety and peace of mind.

All models go through OpenRouter: `gemini-3.6-flash` for leases, `gemini-3.8-flash` for other agreements and for finding out what kind of document it is, and `claude-sonnet-5.6` as the backup for everything. The backup has its own key, so it also works when the main key has no money left. It gets 3 minutes for a document, counted from when it is first needed. When it has to wait, the app says so on the screen. The report also says that a backup model was used, and when both models failed. When both refused because of a limit or credit, it says that the limit for today is reached.

The API and `frontend/app.py` still use the older pipeline. The Reviewer, the vector search, LangGraph and MCP are only used there:

```
Document → Chunking → Embeddings → Chroma
                                     ↓
        Planner → Retriever → Reviewer → Calculator → Report
```

The Reviewer runs before the Calculator because of a real bug: an earlier version ran the Calculator first and produced a confident dollar figure from a clause the Reviewer rejected as irrelevant moments later. Reordering the graph fixed it without changing either node.

The Reviewer is an LLM-as-a-judge, and it has now been evaluated as one: 11/12 recall, 92% precision, n=16. See `docs/11_reviewer_as_judge.md`.

## Core features

- Every paragraph with something to rate goes to the model, and every concerning one is shown on the screen next to its text
- Retrieval-augmented generation over an uploaded document (older API only)
- LangGraph workflow: Planner, Retriever, Reviewer, Calculator, Report (older API only)
- Structure-aware chunking with a fallback chain for documents that are not numbered
- Model selection across seven candidates (older pipeline), and a comparison of four models for the new app on terms of service that legal experts had marked
- No tracing of documents: the app turns LangSmith off when it starts, also when an environment variable or a secret turns it on
- Structured SQLite request logging: counts, times, and which model, prompt and app version made the report. Never any text of the document. The server log also has one line for each AI call: the step, the number of paragraphs, the seconds and the tokens
- Streamlit app, and a FastAPI backend with Docker for the older pipeline

## What this does not do

Listed because a project that names its own limits is easier to trust than one that does not.

- **The Reviewer is measured but thin.** Only the older API uses it. 11/12 recall and 3/4 on absent categories, n=16. One false positive on a document with no liability clause. See `docs/11_reviewer_as_judge.md`.
- **Faithfulness is measured but not fixed.** 88.7% of explanations are grounded. The six that are not have two named patterns and no remedy yet. This was measured on the older prompt. The new app has new prompts, and I have not tested its explanations yet. A first look by an AI model found problems in 11 of 43, see "Final test of the new app".
- **It warns too often.** In the expert exam it flagged 45 of 72 paragraphs that the experts had not marked.
- **It can miss things.** In the same exam it missed 7 of the 72 that they had marked. The app reads every paragraph, but a model rates it, and ratings change between runs. In five runs on the FTC lease, the automatic renewal clause was rated neutral four times and concerning once. The older pipeline behind the API still looks for eight fixed categories only.
- **The MCP server is not finished.** Only the older API uses it, inside its own process. It has never been run as a separate process.
- **Observability is a request log only.** LangSmith records no call of the app, because a trace would hold the whole text of a visitor's document. The app and the older API both turn it off themselves. No evaluator or alert runs on top of the log, and nothing is measured from live traffic.
- **Sample sizes are small.** 53 clauses, 28 held-out, 12 retrieval cases, and 5 documents in the expert exam. One case in the retrieval set is 8 percentage points. Most results here are suggestive.
- **The Groq free tier is a single point of failure for the Reviewer in the older API.** The new app has no Reviewer and does not use Groq. The older API runs `gemini-3.6-flash` on the classifier and `gpt-oss-120b` on the Reviewer, each falling back to the other's model. When Groq's daily limit is reached the Reviewer falls back to gemini, so both nodes run the same model and the Reviewer stops being an independent check. The older API does not tell you when this happens. This was found in production, not in testing, when the live app still used the older pipeline; see `ENGINEERING_JOURNAL.md` entry 31.

## Tech stack

LangGraph, LangChain, MCP (FastMCP), FastAPI, Streamlit, Docker, SQLite, Chroma, Pinecone, sentence-transformers (all-MiniLM-L6-v2), Groq, OpenRouter, fpdf2.

The app itself only uses Streamlit, LangChain, SQLite, fpdf2 and OpenRouter. The rest is for the older API and the experiments.

## Running it

The app:

```bash
pip install -r requirements.txt
cp .env.example .env          # add OPENROUTER_API_KEY, and OPENROUTER_BACKUP_API_KEY for the backup model
streamlit run streamlit_app.py
```

The tests, the evaluations and the API need the full list, which includes the first one. The API also needs `GROQ_API_KEY`:

```bash
pip install -r requirements-full.txt
```

Tests and evaluations, none of which need the app running:

```bash
python -m pytest tests/ -q                      # all tests, no network needed
python evaluation/eval_retrieval.py             # retrieval, no API calls
python evaluation/eval_models.py --only openai/gpt-oss-120b
python evaluation/eval_models.py --held-out evaluation/datasets/held_out_gold.json --only ...
```

## Roadmap

`ROADMAP.md` for status. `ENGINEERING_JOURNAL.md` for the decisions and the bugs behind them.

## Disclaimer

ClauseGuard is an educational AI engineering project. It does not provide legal advice.
