"""LangGraph wiring: retrieve -> generate -> execute -> verify -> abstain.

Each stage is a plain function over a shared state dict, which keeps every
node independently unit-testable outside the compiled graph.
"""
from __future__ import annotations

from typing import TypedDict

from langgraph.graph import END, StateGraph

from src.ingest.models import Cell, FilingDocument
from src.reasoning.generator import ProgramGenerator
from src.sandbox.executor import SandboxResult, execute_program
from src.store.documents import IndexDoc
from src.store.retriever import Retriever
from src.verify.verifier import VerificationResult, verify


class PipelineState(TypedDict, total=False):
    question: str
    k: int
    candidates: list[tuple[IndexDoc, float]]
    code: str
    exec_cells: dict[str, float]
    sandbox_result: SandboxResult
    verification: VerificationResult
    status: str  # "confirmed" | "abstain"
    final_answer: float | None
    abstain_reason: str | None


def build_cell_lookup(filings: list[FilingDocument]) -> dict[str, Cell]:
    lookup: dict[str, Cell] = {}
    for filing in filings:
        for cell in filing.cells:
            lookup[cell.cell_id] = cell
    return lookup


def build_graph(retriever: Retriever, generator: ProgramGenerator, cell_lookup: dict[str, Cell]):
    def retrieve_node(state: PipelineState) -> dict:
        candidates = retriever.retrieve(state["question"], k=state.get("k", 5))
        return {"candidates": candidates}

    def generate_node(state: PipelineState) -> dict:
        code = generator.generate(state["question"], state["candidates"])
        return {"code": code}

    def execute_node(state: PipelineState) -> dict:
        cells = {
            doc.ref_id: cell_lookup[doc.ref_id].value
            for doc, _ in state["candidates"]
            if doc.kind == "cell" and doc.ref_id in cell_lookup
        }
        result = execute_program(state["code"], cells)
        return {"exec_cells": cells, "sandbox_result": result}

    def verify_node(state: PipelineState) -> dict:
        verification = verify(state["question"], state["sandbox_result"], cell_lookup)
        if verification.status == "confirmed":
            return {"verification": verification, "status": "confirmed", "final_answer": state["sandbox_result"].answer, "abstain_reason": None}
        return {
            "verification": verification,
            "status": "abstain",
            "final_answer": None,
            "abstain_reason": "; ".join(verification.reasons),
        }

    graph = StateGraph(PipelineState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("generate", generate_node)
    graph.add_node("execute", execute_node)
    graph.add_node("verify", verify_node)
    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", "execute")
    graph.add_edge("execute", "verify")
    graph.add_edge("verify", END)
    return graph.compile()
