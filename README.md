# Filings Reasoning Engine

**An AI system that answers financial math questions about real SEC filings
by writing and running code — and refuses to guess when it isn't sure.**

![Python](https://img.shields.io/badge/Python-3.11-blue) ![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688) ![Next.js](https://img.shields.io/badge/Next.js-16-black) ![LangGraph](https://img.shields.io/badge/LangGraph-orchestration-purple) ![FAISS](https://img.shields.io/badge/FAISS-retrieval-orange) ![MLflow](https://img.shields.io/badge/MLflow-experiment%20tracking-0194E2) ![pytest](https://img.shields.io/badge/tests-49%20passing-brightgreen)

Built end-to-end: real SEC EDGAR ingestion → semantic retrieval over tables
and text → LLM-generated code execution in a sandbox → an independent
verifier → a working API + web UI. Every answer is measured against a
published financial-QA benchmark (FinQA), not just demoed on cherry-picked
examples.

**Confirmed answer, with full source-cell citation and verification trace:**
![Confirmed answer screenshot](docs/screenshots/confirmed-answer.png)

**Abstaining instead of guessing, when it can't verify the answer:**
![Abstention screenshot](docs/screenshots/abstention.png)

## Why this is more than a chatbot wrapper

Most "chat with your financial documents" projects pipe a table into an LLM
and hope the arithmetic is right — it usually isn't; hallucinated numbers
are the best-documented failure mode of LLMs on financial data. This project
fixes that by never letting the model do arithmetic in free text:

- The model writes **executable Python** that reads named cells — it can't
  invent a number, only read one.
- That code runs in a **restricted sandbox** (no network, no filesystem,
  hard timeout) — security-tested, not just assumed safe.
- An independent **verifier** checks the result against 5 concrete rules
  (right cells used, units/scale consistent, magnitude plausible) before
  it's shown as confirmed.
- When it can't verify, it **says so and explains why** instead of guessing
  — tracked as a first-class metric, not swept under the rug.
- Every reported number comes from an **actual benchmark run**, including a
  surprising result that didn't match expectations — investigated and
  explained rather than hidden (see below).

This is not "chat with your 10-K." The core problem is verifiable arithmetic
over financial tables — the documented #1 failure mode of financial LLMs.
Every answer traces back to the exact source cells it was computed from.

## The problem this targets

LLMs asked to read a financial table and "just answer" a math question
hallucinate numbers at a rate that makes them unsafe for unsupervised use in
finance. The usual mitigation — having the model write code instead of doing
arithmetic in free text (Program-of-Thought) — is well established in
research but rarely shipped with the two things that make it trustworthy in
practice: a sandbox that actually executes the code safely, and a verifier
that catches the cases where the program ran but used the wrong data. This
project builds both, measures whether they help, and reports what was
actually found — including the parts that didn't go as expected.

## Architecture

```
question
   │
   ▼
retrieve (FAISS, two indices: table cells + narrative text, cross-encoder reranked)
   │
   ▼
generate (LLM reasons, then writes Python that references retrieved cells by ID
          — never invents a number)
   │
   ▼
execute (restricted sandbox: separate process, hard timeout, import allowlist,
          no filesystem/network)
   │
   ▼
verify (checks cell relevance, unit/scale consistency, sign convention,
         magnitude plausibility)
   │
   ▼
confirmed answer  OR  abstain + human-readable reason
```

Wired end-to-end as a LangGraph graph (`src/graph/pipeline.py`).

## Results — measured, not claimed

**FinQA dev, n=100, `gemini-2.5-flash-lite`, 2026-06-17** (command:
`python -m eval.run_eval --n 100 --split dev`):

| System | Accuracy on answered | Abstention rate | Overall |
|---|---|---|---|
| Baseline (naive LLM, no PoT/verifier) | 71.4% | 2.0% | 70.0% |
| PoT, bare (unverified) | 54.1% | 2.0% | 53.0% |
| PoT, CoT-augmented (unverified) | 64.4% | 10.0% | 58.0% |
| Full system (CoT-PoT + verified) | **68.1%** | 31.0% | 47.0% |

**The honest story, not the first number we got:** an initial run showed the
verified system trailing the naive baseline by 17 points — the opposite of
the published finding that program-execution beats free-text reasoning on
this benchmark. Rather than report that or quietly retune until it looked
better, it was investigated:

1. **A fairness audit** (`eval/AUDIT_NOTES.md`) ruled out measurement
   artifacts — fabricated cell metadata fed only to the PoT path, and an
   unfair abstention-accounting comparison — before accepting the gap as
   real.
2. Even after those fixes, the gap mostly held. A follow-up experiment found
   the actual cause: the original prompt asked the model to emit code
   directly, with no reasoning step. Adding an explicit reason-then-code
   mode closed ~60% of the gap (54.1%→64.4%), confirmed by checking that the
   newly-fixed questions were exactly the predicted error class (sign flips,
   scale errors).
3. What's left (68.1% vs. baseline's 71.4%) is now characterized as
   *systematic* table-structure misreading, not random noise — which also
   means the obvious next fix (self-consistency voting) was reassessed as
   unlikely to help, and de-prioritized in favor of a more targeted one.

Full methodology, tables, and worked examples: `eval/AUDIT_NOTES.md`.

## What makes this different from "chat with your 10-K"

- **Every answer cites its source cells** — ticker, label, period, statement
  — not just a number.
- **Abstention is a tracked, first-class outcome.** The system says "cannot
  confirm" with a specific reason rather than guessing, and the abstention
  rate is reported alongside accuracy, not hidden.
- **The sandbox is real.** Generated code runs in a separate process with a
  hard timeout, an import allowlist, and no filesystem/network access —
  regression-tested against actual attack attempts, not just code review
  (`tests/test_sandbox.py`).
- **The verifier is explainable.** Five concrete, inspectable checks
  (relevance, units, scale, magnitude, cell provenance) — not a second LLM
  call grading the first one's homework.
- **Negative and surprising results are reported, not buried.** See
  `FAILURE_MODES.md` and `eval/AUDIT_NOTES.md`.

## Documentation map

| Doc | What's in it |
|---|---|
| `MODEL_CARD.md` | Intended use, what the verifier does and doesn't catch, known limitations |
| `FAILURE_MODES.md` | Taxonomy of every real bug found during development, with root cause and fix |
| `eval/AUDIT_NOTES.md` | Full methodology and results for the M5 fairness audit + CoT experiment |

## Stack

- Python 3.11, FastAPI, LangGraph
- Provider-agnostic LLM layer (`src/providers/`) — Gemini (default), Anthropic
  Claude, and a local Ollama provider (dev-iteration only; not the source of
  any reported number)
- `edgartools` for filing ingestion, real iXBRL-tagged 10-K data
- FAISS + sentence-transformers (`all-MiniLM-L6-v2`) for embeddings, a
  cross-encoder (`ms-marco-MiniLM-L-6-v2`) reranker, two separate indices
  (cells vs. narrative text) merged before reranking
- Restricted subprocess sandbox for model-generated Program-of-Thought code
- MLflow (sqlite backend) for eval run tracking
- Next.js 16 / React / Tailwind UI

## Quick start

```bash
# setup
brew install python@3.11
/opt/homebrew/bin/python3.11 -m venv .venv
.venv/bin/pip install -e ".[dev]"
cp .env.example .env       # fill in GEMINI_API_KEY, EDGAR_USER_AGENT

# tests (live-LLM tests skip automatically without GEMINI_API_KEY)
.venv/bin/python -m pytest

# eval harness — baseline vs PoT vs verified, with auto-categorized errors
.venv/bin/python -m eval.run_eval --n 8 --split dev

# API + UI
.venv/bin/uvicorn src.api.app:app --port 8000          # backend
cd ui && cp .env.local.example .env.local && npm install && npm run dev  # frontend, separate terminal
```

## Repo layout

```
src/
  config.py       settings from .env
  providers/      LLMProvider interface + Gemini/Anthropic/Ollama implementations
  ingest/         EDGAR fetch + XBRL parsing -> Cell/FilingDocument
  store/          embeddings, FAISS indices, cross-encoder reranker, retriever
  reasoning/      Program-of-Thought prompt (bare + CoT-augmented) + generation
  sandbox/        restricted subprocess executor
  verify/         verifier/abstention logic
  graph/          LangGraph wiring
  api/            FastAPI app
eval/
  datasets/       FinQA loader/adapter (ConvFinQA/TAT-QA/FinanceBench not yet built)
  run_eval.py     baseline vs. bare/CoT PoT vs. verified, with ablation
  AUDIT_NOTES.md  fairness audit + CoT experiment methodology and results
ui/               Next.js frontend
tests/            pytest suite (parsing, retrieval, sandbox, verifier, API, end-to-end)
```

## Principles

- Only measured numbers are reported, with the command and date that produced them.
- Train/dev splits are used for iteration; test splits are touched only for
  final reported numbers.
- Abstention ("cannot confirm") is a tracked first-class outcome, not a bug.
- Never tune on the test set; if a target looks unreachable, that's reported
  honestly rather than papered over.
- Surprising results get investigated, not buried or quietly re-run until
  they look better.
