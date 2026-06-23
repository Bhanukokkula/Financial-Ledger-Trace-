# Model Card — Filings Reasoning Engine

This is a system card, not a single-model card: the "model" here is a
pipeline (retrieval → Program-of-Thought generation → sandboxed execution →
verification), and the reasoning LLM is a swappable component behind
`src/providers/`, not a fixed weights file.

## Intended use

Answering quantitative questions about specific line items and simple
derived metrics (YoY change, margins, ratios) in real 10-K/10-Q filings,
where the answer must be traceable to specific reported cells and the
system should refuse to guess when it can't verify the computation.

**Not intended for:** open-ended financial advice, questions requiring
information outside the filing (market data, analyst estimates), or
qualitative/narrative summarization (the system is built for arithmetic over
tables, not prose generation).

## Components and their role

| Component | Role | Swappable? |
|---|---|---|
| Reasoning LLM | Generates Program-of-Thought code referencing retrieved cells | Yes — `LLM_PROVIDER` env var: `gemini` (default), `anthropic`, `ollama` |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` for retrieval | Not currently configurable |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Not currently configurable |
| Sandbox | Restricted subprocess: import allowlist (pandas/math/decimal/numpy), no filesystem/network builtins, hard timeout | N/A |
| Verifier | Heuristic checks: cell relevance (keyword overlap), unit consistency, XBRL-scale consistency, magnitude plausibility | N/A |

## What the verifier actually checks (and doesn't)

The verifier is deliberately simple and explainable, not a second LLM
grading the first's work:

- **Execution succeeded** — did the sandboxed program run without error.
- **Cells known** — did the program only reference cells it was actually given.
- **Used at least one cell** — did the program use any retrieved data at all.
- **Cells relevant to question** — keyword overlap between the question and
  the labels of cells the program actually accessed.
- **Units consistent** — do all accessed cells share a reported unit.
- **Scale consistent** — do all accessed cells share an XBRL `decimals`
  precision (only meaningful for real EDGAR cells; FinQA benchmark cells
  don't carry this metadata, so this check degrades to "always passes" there
  — see `FAILURE_MODES.md`).
- **Magnitude plausible** — is the answer within 10x the largest cell value
  used (a heuristic that tolerates ratios/margins, which shrink magnitude,
  while catching scale-mixing blowups).

It does **not** check: whether the program's arithmetic *logic* matches the
question's intent (e.g. it can't tell "margin" from "markup" if both use the
same cells), or anything about narrative/textual claims (it only reasons
over cells the sandbox actually touched).

## Known limitations

See `FAILURE_MODES.md` for the full, growing list. Headlines:

- Sandbox isolation is Python-level (restricted builtins/imports), not
  OS-level (no container/seccomp). See the M3 entry for what that does and
  doesn't protect against.
- A 7B local model (tested: `qwen2.5:7b`) does not reliably follow the
  cell-ID referencing contract that the configured default (Gemini) follows
  correctly — model capability is not interchangeable here without
  re-validating the PoT prompt's reliability.
- The verifier's relevance/scale/magnitude checks are heuristics tuned by
  hand against observed failure cases (M2/M4), not learned or formally
  validated against a labeled error-detection benchmark.

## Evaluation status

Measured on FinQA dev (n=100, `gemini-2.5-flash-lite`, paid tier, 2026-06-17;
command: `python -m eval.run_eval --n 100 --split dev`; raw results in
`eval/results/finqa_dev_n100.json`, audit trail in `eval/AUDIT_NOTES.md`):

| System | Accuracy on answered | Abstention rate | Overall accuracy |
|---|---|---|---|
| Baseline (naive LLM, no PoT/verifier) | 71.4% | 2.0% | 70.0% |
| PoT, bare (unverified) | 54.1% | 2.0% | 53.0% |
| PoT, CoT-augmented (unverified) | 64.4% | 10.0% | 58.0% |
| Full system (CoT-PoT + verifier-gated) | 68.1% | 31.0% | 47.0% |

**Headline, corrected after a follow-up experiment:** the original bare-PoT
prompt asked the model to emit code with no reasoning step, and that —
not the verifier — was the dominant cause of underperforming the naive
baseline. A CoT-augmented PoT variant (reason in natural language about
numerator/denominator/period/operation order, *then* write code) closed
~60% of that gap on its own (54.1%→64.4%), confirmed via a same-data,
same-grading flip analysis: 11/100 questions flipped from wrong to correct,
matching exactly the predicted error class (sign flips, scale errors,
numerator/denominator confusion). The verifier still adds real value on top
(64.4%→68.1%) but is a secondary effect, not the main story.

The remaining gap (68.1% vs baseline's 71.4%) traces to table-structure
misreadings (e.g. summing the wrong combination of component/total rows) —
spot-checked as systematic, not random, meaning self-consistency
(generate 2-3 times, vote) was reassessed as unlikely to fix them and
deprioritized; a table-structure-aware retrieval/presentation fix is the
better-targeted next candidate, not yet built.

This was investigated, not assumed: a fairness audit (`eval/AUDIT_NOTES.md`)
first ruled out harness asymmetries (fabricated cell metadata fed only to
the PoT path, unfair abstention accounting, grading asymmetry) before the
CoT experiment addressed the actual approach.

This is a FinQA-dev measurement, not a claim about the system's behavior on
real EDGAR filings (M1-M4's hand-written-question retrieval hit@5 was 100%,
but that's a 10-question sample, not a benchmark).
