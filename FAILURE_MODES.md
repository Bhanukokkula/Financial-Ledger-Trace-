# Failure Modes

A living taxonomy of ways this system has been observed to break, found during
development and evaluation. Each entry: what broke, why, how it's detected or
mitigated. This is a deliverable, not an afterthought — see `README.md` for
how it fits into the project's overall honesty principles.

## Contents

- [M1 — Ingestion / parsing](#m1--ingestion--parsing)
- [M2 — Retrieval](#m2--retrieval)
- [M3 — Sandbox / PoT execution](#m3--sandbox--pot-execution)
- [M5a — Evaluation harness infrastructure](#m5a--evaluation-harness-infrastructure)
- [M5b — Fairness audit & CoT experiment](#m5b--fairness-audit--cot-experiment)

## M1 — Ingestion / parsing

### Concept + period is not a unique key for a table cell
**What broke:** Naively keying a cell by `(concept, period)` collides in three
real cases observed in AAPL/KO 10-Ks:
1. Segment/geo breakdown rows reuse the parent concept and period as the total
   line (e.g. "Net sales" vs the "Products" sub-line both tag
   `us-gaap_RevenueFromContractWithCustomerExcludingAssessedTax` for the same
   fiscal year).
2. Cash flow statements reuse the *same instant XBRL fact* for both
   "beginning of period" and "ending of period" cash balance rows (the ending
   balance of FY N-1 literally is the beginning balance fact of FY N).
3. A balance-sheet line item (e.g. Apple's "Commercial paper") can be restated
   in a note disclosure under an identical label but a different (rounded)
   value, distinguished only by an XBRL dimension axis.

**Mitigation:** `Cell.cell_id` is built from
`ticker|accession|statement|concept|period_key|label_slug|segment_label_slug`.
Label and segment label are required disambiguators — concept+period alone is
provably insufficient. Regression-tested in `tests/test_ingest.py`.

### Sign convention is implicit, not in the number
**What broke:** Contra-equity accounts (e.g. Coca-Cola's `TreasuryStockValue`)
are stored as a *positive* magnitude even though they reduce stockholders'
equity. The only signal that a consumer must flip the sign before summing
into equity is the XBRL `balance` attribute ("debit") combined with knowing
the account sits in a normally-credit section.
**Mitigation:** `balance` is preserved as cell metadata so a downstream
verifier (M4) can check sign usage against it rather than trusting the raw
stored value's sign.

### `to_dataframe()` and `get_raw_data()` disagree on coverage
**What broke:** `Statement.to_dataframe()` rendered an iPhone/Mac/iPad product
breakdown for Apple's income statement; the same object's `get_raw_data()`
(which the parser actually consumes) does not surface that breakdown at all.
Relying on the dataframe view for "what facts exist" would overstate what the
parser can actually extract.
**Mitigation:** Parser and tests are built against `get_raw_data()` only —
the rendered/display view is not used as a source of truth.

## M2 — Retrieval

### Narrative text crowds numeric facts out of the candidate pool
**What broke:** MD&A/risk-factor text chunks vastly outnumber table cells per
filing (tens of chunks vs hundreds of cells, but each chunk repeats phrases
like "net sales increased" many times). With cells and text sharing one FAISS
index and a single top-N candidate pool, narrative chunks filled the entire
pool before the reranker ever saw the actual source cell — hit@5 on hand-written
questions measured **40%** with a shared index.
**Mitigation:** Cells and text are indexed separately (`Retriever.cell_index`,
`Retriever.text_index`), each searched with its own candidate pool, then
merged before reranking — so a numeric fact always gets a chance regardless
of how much narrative text exists. (This alone wasn't sufficient — see below.)

### Terse "key: value" cell text loses to fluent narrative text
**What broke:** After separating the indices, hit@5 only recovered to 20%, not
because cells weren't candidates but because the cross-encoder reranker
(trained on natural sentence-pair relevance) consistently preferred fluent
MD&A prose discussing "Net sales" over a terse `AAPL FY2025 income statement —
Net sales: 416,161,000,000 usd` string, even when the terse string was the
correct answer.
**Mitigation:** Cell text is rendered as a direct answer sentence ("Apple
Inc.'s Net sales for fiscal year 2025 ... was 416,161,000,000 usd") instead of
a key:value string. This alone took hit@5 to 60%.

### Ticker vs. legal company name mismatch loses to coincidental name overlap
**What broke:** Cell text used the ticker ("KO's Inventories...") while
questions use the natural company name ("Coca-Cola's inventories..."). The
embedding model had no lexical overlap on "Coca-Cola" between query and the
correct cell, but *did* have strong overlap with unrelated equity-method
investee cells whose labels literally contain "Coca-Cola" (e.g. "Coca-Cola
FEMSA", "Coca-Cola HBC AG") — these investee rows outranked the real KO
inventories cell and weren't even in the embedding stage's top-20.
**Mitigation:** `FilingDocument.company_name` (the SEC-registered legal name,
e.g. "COCA COLA CO") is captured at parse time and used in cell text instead
of the ticker. Combined with the above two fixes, hand-written-question
hit@5 reached **100%** (measured via `tests/test_retrieval.py`, logged to
`eval/results/m2_retrieval.json`). This is a 10-question sample, not a
benchmark result — real benchmark numbers are in `eval/AUDIT_NOTES.md`.

## M3 — Sandbox / PoT execution

### Sandbox is a Python-level policy, not OS-level isolation
**Scope boundary, not yet a failure:** `src/sandbox/executor.py` blocks
network/filesystem access by restricting builtins (no `open`) and import
allowlisting (only `pandas`, `math`, `decimal`, `numpy` importable), runs in
a separate process with a hard wall-clock timeout, and is regression-tested
against disallowed-import, filesystem-write, network-socket, and
infinite-loop attempts (`tests/test_sandbox.py`). It is **not** a defense
against process-level escapes (e.g. ctypes-free exploitation of a CPython
bug, fork bombs within the allowed-import surface, or resource exhaustion via
huge data structures — no memory/CPU `resource` limits are set). A production
deployment should add OS-level isolation (gVisor, Firecracker, a container
with dropped capabilities and a network namespace) rather than relying on
this allowlist alone.

### A 7B local model doesn't reliably follow the cell-ID referencing contract
**What broke:** `qwen2.5:7b` (via Ollama), given the same PoT prompt that
Gemini follows correctly, sometimes invents a simplified, fabricated cell ID
(e.g. `cells['2025_net_sales']`) instead of copying one of the exact IDs it
was given — producing a `KeyError` at execution time rather than a wrong
but executable answer.
**Mitigation:** This is exactly the failure category the sandbox + verifier
are designed to catch: the sandbox reports `execution failed: KeyError`, the
verifier's `execution_succeeded` check fails, and the system abstains rather
than guessing. No abstention-logic change needed — recorded here because it
reveals a real model-capability gap between the local dev-iteration model
and the configured production default (Gemini), worth knowing about before
trusting a smaller/cheaper model in production.

## M5a — Evaluation harness infrastructure

### Free-tier Gemini quota is far too low for eval-scale request volume
**What broke:** The Gemini API key/project used during early development was
capped at roughly 20 requests/day, shared across `gemini-2.5-flash`,
`gemini-2.5-flash-lite`, and apparently most other models on that key
(`gemini-2.0-flash` returned a hard `limit: 0` rather than a rate limit,
suggesting it isn't enabled on that tier/key at all). An eval run of even 15
examples needs ~30 calls (baseline + PoT generation per example) and reliably
exhausted the daily quota partway through, returning `429
RESOURCE_EXHAUSTED` for the remainder.
**Mitigation:** Added a third `LLMProvider` implementation,
`src/providers/ollama_provider.py`, wired through the same factory as
Gemini/Anthropic, to decouple dev-iteration from hosted quotas (not the
source of any reported number). The eventual fix for actual eval runs was
enabling billing on the Gemini key — the real dollar cost turned out to be a
few cents per 100-question run, far cheaper than the time lost working
around the free-tier cap.

### 8GB RAM rules out a local 7B model alongside the retrieval stack
**What broke:** Running `qwen2.5:7b` via Ollama *simultaneously* with the
retrieval stack (sentence-transformers + cross-encoder + faiss) in the same
process caused severe memory pressure, Apple Metal/GPU "Insufficient Memory"
errors, and extreme slowdown (confirmed, not assumed) on an 8GB MacBook.
**Mitigation:** None needed once the Gemini billing fix above was in place —
local-model dev-iteration was a workaround for the quota problem, not a
requirement once paid-tier Gemini was available.

### multiprocessing's "spawn" start method silently breaks the sandbox timeout
**What broke:** `execute_program` originally used `multiprocessing.get_context("spawn")`.
Spawn re-imports the parent's `__main__` module in the child process before
the sandboxed code ever runs. When the entry point transitively imports
`Retriever` (sentence-transformers, torch, faiss), that reimport alone can
take longer than the configured timeout — so every sandbox call from
`eval/run_eval.py` reported `timed out`, even for code that would have run
in milliseconds. This was invisible in `tests/test_sandbox.py` because that
test module has no heavy imports, so it never surfaced there.
**Mitigation:** Switched to `multiprocessing.get_context("fork")`, which
copies already-loaded parent memory instead of re-importing from scratch.
Verified this doesn't crash on macOS despite the documented fork-safety
caveats (Objective-C/Foundation frameworks) by re-running the full sandbox
test suite after the change.

### No request timeout on the Gemini client — a single hung call blocked a run for over an hour
**What broke:** `GeminiProvider` never configured a timeout on the
underlying `google.genai.Client`. During an eval re-run, a single request
stopped making progress (confirmed via `ps` — CPU time was flat for 2.5+
minutes of wall time) and blocked the entire batch indefinitely; killed
after over an hour with zero corresponding output.
**Mitigation:** Added `http_options=genai_types.HttpOptions(timeout=...)`
to the client constructor (90s, after also adding `504` to the retryable
status set once a later experiment showed `504 DEADLINE_EXCEEDED` occurs
legitimately on longer prompts). A hung or slow call now fails that one
example instead of blocking the whole run forever.

## M5b — Fairness audit & CoT experiment

Full methodology, tables, and worked examples are in `eval/AUDIT_NOTES.md`;
this section is the taxonomy-style summary of what broke and why.

### Context: a surprising initial result
A 30-question eval run showed the naive baseline beating the verified PoT
system — the opposite of the established FinQA finding that program
execution beats free-text reasoning. Investigated whether the harness was
unfair to the system before accepting that as a real result.

### Benchmark cell text fabricated metadata that real EDGAR cells actually have
**What broke:** `cell_to_text()` was written for real XBRL cells, which
always have a real period and unit. FinQA's adapter stamps benchmark cells
with placeholder values for those fields (`fiscal_year=0`,
`period_end=date(2000,1,1)`, `unit="usd"`) because the source plain-text
tables don't carry real ones — but the shared rendering function presented
those placeholders as if they were real, producing text like "as of the end
of fiscal year 0 (2000-01-01) ... was 637 usd" for a value whose label
already said "(billions)". This was **asymmetric**: the naive baseline's
context renderer builds text directly from `cell.label`/`cell.value` and
never hit this template, so only the PoT generation path saw the fabricated
metadata.
**Mitigation:** `cell_to_text()` now branches on `cell.statement ==
"benchmark_table"` and omits the fabricated fields entirely for those cells,
rendering only the label and value. Locked in by `tests/test_documents.py`.
Real and fixable, but turned out not to be the dominant cause (see below).

### Comparing "always answers" against "can abstain" on overall accuracy alone is unfair
**What broke:** The naive baseline cannot abstain — it always returns a
guess. The original headline metric compared baseline's accuracy directly
against the full system's *overall* accuracy, which folds abstentions in as
non-answers. That penalizes the full system for declining to answer
questions it correctly flagged as uncertain, while giving the baseline no
equivalent penalty for guessing on those same questions.
**Mitigation:** `eval/run_eval.py` now reports accuracy-on-answered and
abstention rate as the headline pair for every system, with overall
accuracy shown alongside rather than as the primary number.

### The actual dominant cause: under-prompted PoT generation, not the verifier
**What was found:** after the two fixes above narrowed but didn't close a
17-point gap between bare PoT and the baseline, a follow-up experiment found
the real cause: the bare-PoT prompt asked the model to emit code directly
with no reasoning step. A CoT-augmented variant (`POT_MODE=cot`,
`src/reasoning/prompt.py: build_cot_pot_prompt`) that asks the model to
reason in natural language first — identifying numerator vs denominator,
earlier vs later period, operation order — before writing code, on the
*same* retrieved cells and the *same* 100 questions, raised unverified
accuracy-on-answered from 54.1% to **64.4%**, closing ~60% of the gap. The
verifier still helps on top of this (64.4%→68.1%), but generation, not
verification, was always the larger contributor.
**Spot-check on the remaining wrong answers:** the residual errors are no
longer simple sign/scale slips (CoT fixed those) — they're table-structure
misreadings (e.g. summing the wrong combination of component/total rows in
a multi-row, multi-column table). These look systematic — the same
structural misunderstanding would likely recur across independent
generations of the same question, not vary randomly.
**Implication:** self-consistency (voting across repeated generations,
originally flagged as the next step) probably won't fix what's left, since
it only helps with random errors. A table-structure-aware retrieval or
presentation fix is the better-targeted next candidate — not built or
tested, flagging only.

### A 504 timeout wasn't covered by the retry logic
**What broke:** the CoT experiment's longer prompts (few-shot exemplars +
reasoning + code) occasionally triggered `504 DEADLINE_EXCEEDED`, which
wasn't in the retryable-status set (only `429`/`503` were).
**Mitigation:** added `504` to the retryable set and raised the timeout from
60s to 90s.
