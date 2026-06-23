"""Evaluation harness: naive-LLM baseline vs full system (PoT + sandbox +
verifier), with an ablation isolating the verifier's contribution, on a
sample of the FinQA dev split. Logs every run to MLflow; writes per-example
results + an error breakdown to eval/results/.

This evaluates on dev only — the test split is reserved for a final reported
number and is not touched here (see README "Principles").

Usage:
    .venv/bin/python -m eval.run_eval --n 30 --split dev
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mlflow

from eval.baseline import naive_baseline_answer
from eval.datasets.finqa import example_question_and_gold, example_to_filing_document, fetch_split
from src.config import settings
from src.graph.pipeline import build_cell_lookup, build_graph
from src.mlflow_utils import configure_mlflow
from src.providers.factory import get_provider
from src.reasoning.generator import ProgramGenerator
from src.sandbox.executor import execute_program
from src.store.retriever import Retriever
from src.verify.verifier import verify

RESULTS_DIR = Path(__file__).parent / "results"

TOLERANCE_REL = 0.01
TOLERANCE_ABS = 0.01

# FinQA's gold exe_ans for percentage-type questions is a decimal fraction
# (0.0935), but a model asked "what percentage" will naturally answer in
# percentage points (9.35) — both are mathematically correct, just different
# conventions. The official FinQA eval script accepts either scale; matching
# that here (not loosening tolerance, matching the established protocol).
_SCALE_VARIANTS = (1.0, 100.0, 0.01)


def is_close(answer: float | None, gold: float) -> bool:
    if answer is None:
        return False
    for scale in _SCALE_VARIANTS:
        scaled = answer * scale
        if abs(scaled - gold) <= max(TOLERANCE_ABS, abs(gold) * TOLERANCE_REL):
            return True
    return False


def gold_cell_ids_for_example(example: dict, doc) -> set[str]:
    gold_inds = example.get("qa", {}).get("gold_inds", {})
    gold_rows = {int(k.split("_")[1]) for k in gold_inds if k.startswith("table_")}
    return {c.cell_id for c in doc.cells if any(f"row{r}|" in c.cell_id for r in gold_rows)}


def categorize(retrieval_hit: bool, sandbox_success: bool, status: str, raw_correct: bool, verified_correct: bool) -> str:
    if not retrieval_hit:
        return "retrieval_miss"
    if not sandbox_success:
        return "execution_error"
    if status == "abstain":
        return "verifier_overcautious" if raw_correct else "correctly_abstained"
    if verified_correct:
        return "correct"
    return "verifier_missed_wrong_answer"


def run(n: int, split: str, k: int) -> dict:
    examples = fetch_split(split)[:n]
    provider = get_provider(settings)
    generator = ProgramGenerator(provider, mode="bare")
    cot_generator = ProgramGenerator(provider, mode="cot")

    per_example = []
    for example in examples:
        doc = example_to_filing_document(example)
        question, gold = example_question_and_gold(example)

        retriever = Retriever()
        retriever.index_filings([doc])
        cell_lookup = build_cell_lookup([doc])
        graph = build_graph(retriever, generator, cell_lookup)

        gold_ids = gold_cell_ids_for_example(example, doc)

        record = {"id": example["id"], "question": question, "gold": gold}

        try:
            baseline_answer = naive_baseline_answer(provider, question, doc)
        except Exception as exc:  # noqa: BLE001 - external API call, keep the run going
            baseline_answer = None
            record["baseline_error"] = str(exc)
        record["baseline_answer"] = baseline_answer
        record["baseline_correct"] = is_close(baseline_answer, gold)

        try:
            state = graph.invoke({"question": question, "k": k})
        except Exception as exc:  # noqa: BLE001
            record["graph_error"] = str(exc)
            per_example.append(record)
            continue

        sandbox_result = state.get("sandbox_result")
        retrieved_ids = {doc_.ref_id for doc_, _ in state.get("candidates", []) if doc_.kind == "cell"}
        retrieval_hit = bool(gold_ids & retrieved_ids) if gold_ids else True

        raw_answer = sandbox_result.answer if sandbox_result else None
        raw_correct = is_close(raw_answer, gold)
        verified_correct = state["status"] == "confirmed" and is_close(state.get("final_answer"), gold)

        record.update(
            {
                "retrieval_hit": retrieval_hit,
                "sandbox_success": bool(sandbox_result and sandbox_result.success),
                "raw_pot_answer": raw_answer,
                "raw_pot_correct": raw_correct,
                "status": state["status"],
                "final_answer": state.get("final_answer"),
                "verified_correct": verified_correct,
                "abstain_reason": state.get("abstain_reason"),
                "code": state.get("code"),
            }
        )
        record["category"] = categorize(retrieval_hit, record["sandbox_success"], state["status"], raw_correct, verified_correct)

        # CoT-augmented PoT (Step 1-2 of the CoT experiment): reuses the SAME retrieved
        # candidates as the bare-mode graph above — only the generation step differs —
        # so this is a controlled comparison, not a second independent retrieval.
        candidates = state.get("candidates", [])
        cot_cells = {doc.ref_id: cell_lookup[doc.ref_id].value for doc, _ in candidates if doc.kind == "cell" and doc.ref_id in cell_lookup}
        try:
            cot_code = cot_generator.generate(question, candidates)
            cot_sandbox_result = execute_program(cot_code, cot_cells)
        except Exception as exc:  # noqa: BLE001
            cot_code = None
            cot_sandbox_result = None
            record["cot_error"] = str(exc)

        cot_raw_answer = cot_sandbox_result.answer if cot_sandbox_result else None
        cot_raw_correct = is_close(cot_raw_answer, gold)
        cot_verification = verify(question, cot_sandbox_result, cell_lookup) if cot_sandbox_result else None
        cot_status = cot_verification.status if cot_verification else "abstain"
        cot_final_answer = cot_raw_answer if cot_status == "confirmed" else None
        cot_verified_correct = cot_status == "confirmed" and is_close(cot_final_answer, gold)

        record.update(
            {
                "cot_code": cot_code,
                "cot_sandbox_success": bool(cot_sandbox_result and cot_sandbox_result.success),
                "cot_raw_answer": cot_raw_answer,
                "cot_raw_correct": cot_raw_correct,
                "cot_status": cot_status,
                "cot_final_answer": cot_final_answer,
                "cot_verified_correct": cot_verified_correct,
            }
        )
        record["cot_category"] = categorize(retrieval_hit, record["cot_sandbox_success"], cot_status, cot_raw_correct, cot_verified_correct)
        per_example.append(record)

    n_total = len(per_example)

    def _system_metrics(prefix: str, correct_key: str, answer_key: str) -> dict:
        """Headline numbers are accuracy-on-answered + abstention rate, not a single
        blended 'overall' figure — a system that can decline to answer (full_system)
        isn't comparable to one that can't (baseline) on overall accuracy alone; see
        FAILURE_MODES.md 'abstention accounting' entry from the M5 fairness audit."""
        n_answered = sum(1 for r in per_example if r.get(answer_key) is not None)
        n_correct = sum(r.get(correct_key, False) for r in per_example)
        n_abstained = n_total - n_answered
        return {
            f"{prefix}_accuracy_on_answered": n_correct / n_answered if n_answered else 0.0,
            f"{prefix}_abstention_rate": n_abstained / n_total if n_total else 0.0,
            f"{prefix}_overall_accuracy": n_correct / n_total if n_total else 0.0,
        }

    categories: dict[str, int] = {}
    cot_categories: dict[str, int] = {}
    for r in per_example:
        cat = r.get("category", "error")
        categories[cat] = categories.get(cat, 0) + 1
        cot_cat = r.get("cot_category", "error")
        cot_categories[cot_cat] = cot_categories.get(cot_cat, 0) + 1

    metrics = {"n_total": n_total}
    metrics.update(_system_metrics("baseline", "baseline_correct", "baseline_answer"))
    metrics.update(_system_metrics("pot_unverified", "raw_pot_correct", "raw_pot_answer"))  # ablation: bare PoT, verifier off
    metrics.update(_system_metrics("full_system", "verified_correct", "final_answer"))  # bare PoT + verifier
    metrics.update(_system_metrics("pot_cot_unverified", "cot_raw_correct", "cot_raw_answer"))  # CoT-augmented PoT, verifier off
    metrics.update(_system_metrics("full_system_cot", "cot_verified_correct", "cot_final_answer"))  # CoT-augmented PoT + verifier
    metrics["categories"] = categories
    metrics["cot_categories"] = cot_categories
    return {"metrics": metrics, "examples": per_example}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=30, help="number of dev examples to evaluate")
    parser.add_argument("--split", type=str, default="dev", choices=["train", "dev"], help="never 'test' here")
    parser.add_argument("--k", type=int, default=8, help="retrieval top-k")
    args = parser.parse_args()

    configure_mlflow(experiment="finqa-dev-eval")
    started = time.strftime("%Y-%m-%d %H:%M:%S")

    with mlflow.start_run():
        mlflow.log_params({"n": args.n, "split": args.split, "k": args.k, "llm_provider": settings.llm_provider, "started": started})
        results = run(args.n, args.split, args.k)
        mlflow.log_metrics({k: v for k, v in results["metrics"].items() if isinstance(v, (int, float))})
        for cat, count in results["metrics"]["categories"].items():
            mlflow.log_metric(f"category_{cat}", count)
        for cat, count in results["metrics"]["cot_categories"].items():
            mlflow.log_metric(f"cot_category_{cat}", count)

        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        out_path = RESULTS_DIR / f"finqa_{args.split}_n{args.n}.json"
        out_path.write_text(json.dumps(results, indent=2, default=str))
        mlflow.log_artifact(str(out_path))

    print(json.dumps(results["metrics"], indent=2))
    print(f"\nFull results: {out_path}\n")
    print_summary_table(results["metrics"])


def print_summary_table(metrics: dict) -> None:
    rows = [
        ("Baseline (naive LLM)", "baseline"),
        ("PoT, bare (unverified)", "pot_unverified"),
        ("PoT, CoT-augmented (unverified)", "pot_cot_unverified"),
        ("Full system (CoT-PoT + verified)", "full_system_cot"),
    ]
    header = f"{'System':<30} {'Accuracy on answered':>20} {'Abstention rate':>16} {'Overall accuracy':>18}"
    print(header)
    print("-" * len(header))
    for label, prefix in rows:
        on_answered = metrics[f"{prefix}_accuracy_on_answered"]
        abstention = metrics[f"{prefix}_abstention_rate"]
        overall = metrics[f"{prefix}_overall_accuracy"]
        print(f"{label:<30} {on_answered:>19.1%} {abstention:>16.1%} {overall:>18.1%}")


if __name__ == "__main__":
    main()
