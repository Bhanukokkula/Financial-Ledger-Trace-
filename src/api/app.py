"""FastAPI app: ask a question against the indexed demo filings (AAPL, KO)
and get back the full auditable trace — generated program, executed result,
source cells, and verification/abstention status.
"""
from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.config import settings
from src.graph.pipeline import build_cell_lookup, build_graph
from src.ingest.models import FilingDocument
from src.providers.factory import get_provider
from src.reasoning.generator import ProgramGenerator
from src.store.retriever import Retriever
from src.api.schemas import AskRequest, AskResponse, SourceCell, VerificationChecks

FIXTURES_DIR = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "filings"

_pipeline: dict = {}


def _load_demo_filings() -> list[FilingDocument]:
    docs = []
    for path in FIXTURES_DIR.glob("*/*.json"):
        docs.append(FilingDocument.from_dict(json.loads(path.read_text())))
    return docs


@asynccontextmanager
async def lifespan(app: FastAPI):
    filings = _load_demo_filings()
    retriever = Retriever()
    retriever.index_filings(filings)
    cell_lookup = build_cell_lookup(filings)
    generator = ProgramGenerator(get_provider(settings))
    graph = build_graph(retriever, generator, cell_lookup)

    _pipeline["graph"] = graph
    _pipeline["cell_lookup"] = cell_lookup
    yield
    _pipeline.clear()


app = FastAPI(title="Filings Reasoning Engine", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"http://localhost:\d+",
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    graph = _pipeline["graph"]
    cell_lookup = _pipeline["cell_lookup"]

    try:
        state = graph.invoke({"question": request.question, "k": request.k})
    except Exception as exc:  # noqa: BLE001 - an upstream LLM/provider failure is an abstention, not a 500
        return AskResponse(
            question=request.question,
            code=None,
            status="abstain",
            final_answer=None,
            raw_sandbox_answer=None,
            abstain_reason=f"pipeline error: {type(exc).__name__}: {exc}",
            source_cells=[],
            verification=VerificationChecks(checks={}, reasons=[str(exc)]),
        )

    sandbox_result = state.get("sandbox_result")
    verification = state.get("verification")

    source_cells = []
    for cell_id in sorted((sandbox_result.accessed_cell_ids if sandbox_result else [])):
        cell = cell_lookup.get(cell_id)
        if cell is None:
            continue
        source_cells.append(
            SourceCell(
                cell_id=cell.cell_id,
                ticker=cell.ticker,
                label=cell.label,
                value=cell.value,
                unit=cell.unit,
                statement=cell.statement,
                fiscal_year=cell.fiscal_year,
                period_start=cell.period_start.isoformat() if cell.period_start else None,
                period_end=cell.period_end.isoformat(),
            )
        )

    return AskResponse(
        question=request.question,
        code=state.get("code"),
        status=state["status"],
        final_answer=state.get("final_answer"),
        raw_sandbox_answer=sandbox_result.answer if sandbox_result else None,
        abstain_reason=state.get("abstain_reason"),
        source_cells=source_cells,
        verification=VerificationChecks(
            checks=verification.checks if verification else {},
            reasons=verification.reasons if verification else [],
        ),
    )
