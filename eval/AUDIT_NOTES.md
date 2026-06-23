# M5 Fairness Audit — 2026-06-17

Triggered by a surprising initial result: on 30 FinQA dev questions, the naive
baseline scored ~70-73% while the PoT+verifier system scored ~50-53% — the
opposite of the established finding that program-execution approaches beat
free-text reasoning on FinQA. Audited whether the harness was unfair to our
own system before accepting that as a real result.

## Phase A — what the audit found

1. **Context parity (A1):** the PoT generator's cell descriptions for FinQA
   benchmark questions included *fabricated* placeholder metadata — a fake
   date (`2000-01-01`), a fake `fiscal_year=0`, and a hardcoded `unit="usd"`
   tag that often contradicted the real scale already stated in the cell's
   own label (e.g. "(billions)"). This metadata is legitimate for real EDGAR
   cells (M1-M4) but invented for FinQA's plain-text tables, which carry no
   real dates/units. **Asymmetric**: the baseline's context renderer never
   used this template, so it never saw the fabricated metadata — only the
   PoT path was affected.
2. **Grading symmetry (A2):** confirmed `is_close()` is the single function
   used for all three systems' correctness — no separate normalization
   paths. Found one near-miss (`CME/2017/page_97.pdf-5`) where baseline and
   PoT independently made the *same* 1000x-scale error; not a grading bug
   (both systems treated identically), a genuine shared reasoning error.
   Decided not to add a 1000x tolerance variant, unlike the percent/decimal
   variant added earlier in M5, because the percent convention is a
   documented FinQA-wide convention and this is not.
3. **Abstention accounting (A3):** the baseline cannot abstain — it always
   guesses. Comparing baseline's accuracy against the full system's
   *overall* accuracy (which includes abstentions as non-answers) understates
   the full system unfairly. Switched the headline metric to
   accuracy-on-answered + abstention rate, with overall shown alongside.

## Phase B — fixes applied

- `src/store/documents.py`: `cell_to_text()` now branches on
  `cell.statement == "benchmark_table"` and renders only real metadata
  (label, value) for benchmark cells — no fabricated date/unit.
- `eval/run_eval.py`: metrics restructured — `{system}_accuracy_on_answered`,
  `{system}_abstention_rate`, `{system}_overall_accuracy` computed
  symmetrically for baseline, PoT-unverified, and the full system. Added a
  printed summary table.
- `tests/test_documents.py`: new regression tests locking in that benchmark
  cells don't leak placeholder metadata, and that real EDGAR cells are
  unaffected.
- **Found during this work, not anticipated by the audit plan:**
  `src/providers/gemini_provider.py` had no request timeout — a single
  hung connection during the n=100 run blocked the entire eval for over an
  hour with zero progress before it was caught and killed. Added a 60s
  timeout (`google.genai.types.HttpOptions(timeout=60_000)`); later raised
  to 90s and `504` added to the retryable-status set after the CoT
  experiment (below) hit legitimate `504 DEADLINE_EXCEEDED` responses on
  longer prompts.

## Phase C — fair-harness re-run results (before the CoT experiment)

Same 30 dev questions (`fetch_split('dev')[:n]`, deterministic), then
expanded to 100. `gemini-2.5-flash-lite`, paid tier (no daily quota cap).

| System (n=100, fair harness, bare PoT) | Accuracy on answered | Abstention rate | Overall |
|---|---|---|---|
| Baseline | 71.4% | 2.0% | 70.0% |
| PoT unverified (bare) | 54.1% | 2.0% | 53.0% |
| Full system (bare PoT + verified) | 57.5% | 27.0% | 42.0% |

n=100 confirmed n=30 (consistent point estimates) — the fairness fixes
narrowed the gap but did not close it. At the time, the cause was attributed
primarily to the verifier's blind spot for "right cells, wrong formula"
errors. **The CoT experiment below revises that attribution.**

---

## CoT-augmented PoT experiment — 2026-06-17 (same day, follow-up)

**Question:** was the 17-point PoT-generation gap (54.1% vs baseline's
71.4%) caused by under-prompting — the bare-PoT prompt asks the model to
emit code directly with no reasoning step — rather than a limitation of
program-based reasoning itself? The standard FinQA result has PoT *beating*
free-text reasoning; bare code emission, skipping the explicit reasoning
step the standard approach uses, is a plausible reason this implementation
didn't see that.

**What was built:** a second PoT generation mode (`src/reasoning/prompt.py`:
`build_cot_pot_prompt` / `COT_SYSTEM_PROMPT`), selectable via
`ProgramGenerator(provider, mode="cot")` or `POT_MODE=cot`, that instructs
the model to write a `Reasoning:` section (identify numerator/denominator,
earlier/later period, operation order) before the `Program:` code block,
with 3 few-shot exemplars (ratio, YoY change, multi-step average). The bare
mode is unchanged and still the default. Same sandbox/cell-ID contract,
same retrieved cells (CoT generation reuses the bare-mode run's retrieval
output — not a second independent retrieval — so the comparison isolates
the generation step only).

### Results (same 100 dev questions, same retrieval, same grading)

| System | Accuracy on answered | Abstention rate | Overall |
|---|---|---|---|
| Baseline (naive LLM) | 71.4% | 2.0% | 70.0% |
| PoT, bare (unverified) | 54.1% | 2.0% | 53.0% |
| PoT, CoT-augmented (unverified) | **64.4%** | 10.0% | 58.0% |
| Full system (CoT-PoT + verified) | **68.1%** | 31.0% | 47.0% |

Command: `python -m eval.run_eval --n 100 --split dev` (with `POT_MODE`
comparison built into the harness — both bare and CoT generation run in the
same pass over the same examples, not separate invocations).

### Flip analysis

Of the 100 questions: 11 flipped wrong→correct (bare wrong, CoT fixed), 6
flipped correct→wrong (bare right, CoT broke it), 47 stayed correct, 36
stayed wrong.

The 11 fixes are exactly the predicted error class — sign flips (e.g.
`LMT/2013/page_74.pdf-4`: bare got `1.9`, gold is `-1.9`), scale errors
(e.g. `ETR/2003/page_84.pdf-2`: bare got `1041531.0`, gold is `1041.531`),
and numerator/denominator confusion. The explicit reasoning step visibly
resolves these.

### Error-class spot-check on the 36 still wrong

These are no longer simple sign/scale slips. Inspecting the actual CoT
reasoning+code for several (`PNC/2013/page_207.pdf-1`, `ABMD/2006/page_75.pdf-1`,
`ETR/2011/page_341.pdf-3`): the residual errors are **table-structure
misreadings** — e.g. `PNC/2013` summed four different cells (two notional
values, two asset fair values, one liability fair value) into a
numerator/denominator pairing that doesn't match what the question actually
asks for; `ABMD/2006` selected a "total" row that wasn't the matching total
for the specific years being subtracted, producing an exact (wrong)
cancellation to `0.0`.

**These look systematic, not random.** The model consistently misreads
which rows are components vs. totals in multi-row, multi-column tables — a
structural misunderstanding it would likely repeat across independent
generations of the same question, not a varying arithmetic slip.

**Implication for self-consistency (flagged previously as the next
candidate fix):** voting across 2-3 independent generations only helps if
the residual errors are random rather than systematic. Based on this
spot-check, they look systematic — so self-consistency may not be the right
next investment. A more targeted fix (e.g. table-structure-aware retrieval,
or explicitly surfacing row/column relationships) would more directly
address what's actually happening. Not built or tested — flagging the
re-assessment, not implementing a new fix, per scope.

One new failure mode: CoT mode produced 4 execution errors (parser/format
deviations in the longer reasoning-then-code output) vs 0 for bare mode on
the same 100 questions — a real, small cost of the longer prompt format.

### Corrected cause attribution

The original (pre-CoT) writeup attributed the gap primarily to "the
verifier's blind spot for right-cells-wrong-formula errors." **That
underweighted the dominant cause**: most of the gap was in PoT *generation*
itself (bare code emission lacking a reasoning step), not the verifier. The
verifier's effect is real but secondary — it improves accuracy-on-answered
in both the bare (54.1%→57.5%) and CoT (64.4%→68.1%) cases, at a real
coverage cost (27%/31% abstention) and with some over-caution
(`verifier_overcautious`: 11/100 in both runs).
