"""API tests using a deterministic stub provider so endpoint wiring/shape is
tested without depending on live LLM behavior (separately exercised by
tests/test_graph.py and tests/test_pot_end_to_end.py).
"""
from __future__ import annotations

from fastapi.testclient import TestClient

from src.providers.base import Completion, LLMProvider
from tests.test_ingest import load_parsed


class StubProvider(LLMProvider):
    def __init__(self, code: str) -> None:
        self.code = code

    def complete(self, prompt: str, *, system: str | None = None, temperature: float = 0.0) -> Completion:
        return Completion(text=f"```python\n{self.code}\n```", model="stub")


def _make_client(stub_code: str) -> TestClient:
    import src.api.app as app_module

    app_module._pipeline.clear()
    original_get_provider = app_module.get_provider
    app_module.get_provider = lambda settings: StubProvider(stub_code)
    try:
        client = TestClient(app_module.app)
        client.__enter__()  # triggers lifespan startup with the stubbed provider
    finally:
        app_module.get_provider = original_get_provider
    return client


def test_health():
    import src.api.app as app_module

    client = TestClient(app_module.app)
    with client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ask_confirms_correct_answer():
    aapl = load_parsed("AAPL", "0000320193-25-000079")
    net_sales = next(c for c in aapl.cells if c.label == "Net sales" and c.fiscal_year == 2025)

    client = _make_client(f"answer = cells['{net_sales.cell_id}']")
    response = client.post("/ask", json={"question": "What were Apple's net sales in fiscal year 2025?", "k": 5})
    client.close()

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "confirmed"
    assert body["final_answer"] == net_sales.value
    assert len(body["source_cells"]) == 1
    assert body["source_cells"][0]["cell_id"] == net_sales.cell_id


def test_ask_abstains_when_generated_code_references_a_cell_that_was_never_retrieved():
    """The model can hallucinate a cell ID that's real but irrelevant to the
    question and therefore wasn't part of what retrieval handed it — the
    sandbox can't resolve it, and the system must abstain rather than guess,
    not silently substitute something else."""
    aapl = load_parsed("AAPL", "0000320193-25-000079")
    treasury_like = next(c for c in aapl.cells if c.concept == "us-gaap_CommercialPaper")

    client = _make_client(f"answer = cells['{treasury_like.cell_id}']")
    response = client.post("/ask", json={"question": "What was Apple's research and development expense?", "k": 8})
    client.close()

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "abstain"
    assert body["final_answer"] is None
    assert body["abstain_reason"]
    assert body["verification"]["checks"]["execution_succeeded"] is False
