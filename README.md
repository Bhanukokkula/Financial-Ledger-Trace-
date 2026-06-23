# Filings Reasoning Engine

An auditable numerical-reasoning engine over SEC filings. It answers quantitative
questions about real 10-K/10-Q filings (e.g. "What was the YoY change in
operating margin?") where the figure is produced by **executed code**, checked
by a **verifier**, and the system **abstains** when it cannot confirm the answer.

This is not "chat with your 10-K." The core problem is verifiable arithmetic
over financial tables — every answer is traceable back to the exact source
cells it was computed from.

## Status

Milestone M0 (scaffold, config, provider abstraction, git hygiene) complete.
No retrieval, reasoning, or evaluation results exist yet — those land in
later milestones. **No accuracy numbers are reported here until measured by
`eval/run_eval.py` on real benchmarks.**

## Stack

- Python 3.11, FastAPI, LangGraph
- Provider-agnostic LLM layer (`src/providers/`) — default Gemini 2.5 Flash
  (free tier), Anthropic Claude as a config swap
- `edgartools` + BeautifulSoup for filing ingestion, iXBRL-aware
- FAISS/ChromaDB + sentence-transformers for retrieval
- Restricted sandbox for model-generated Program-of-Thought execution
- MLflow for experiment tracking
- Next.js/React UI

## Setup

```bash
brew install python@3.11   # if not already installed
/opt/homebrew/bin/python3.11 -m venv .venv
.venv/bin/pip install -e ".[dev]"
cp .env.example .env       # fill in GEMINI_API_KEY
```

## Running tests

```bash
.venv/bin/python -m pytest
```

## Repo layout

See `src/` (engine), `eval/` (benchmark loaders + run scripts), `ui/`
(Next.js frontend), `tests/` (pytest suite). `FAILURE_MODES.md` tracks every
way the system has been observed to break, including abstentions.

## Principles

- Only measured numbers are reported, with the command and date that produced them.
- Train/dev splits are used for iteration; test splits are touched only for
  final reported numbers.
- Abstention ("cannot confirm") is a tracked first-class outcome, not a bug.
