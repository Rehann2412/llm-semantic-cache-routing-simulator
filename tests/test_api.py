"""FastAPI endpoint tests for the LLM Semantic Cache & Model Routing dashboard."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.api import app

client = TestClient(app)


def test_overview_and_index_serve_cleanly():
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json() == {"status": "ok"}

    html_resp = client.get("/")
    assert html_resp.status_code == 200
    assert "LLM Semantic Cache" in html_resp.text

    ov = client.get("/api/overview")
    assert ov.status_code == 200
    payload = ov.json()
    assert payload["total_queries"] == 5000
    assert len(payload["sweep"]) > 0


def test_live_simulation_and_prompt_inspector():
    sim = client.post(
        "/api/simulate",
        json={"threshold": 0.90, "router_cutoff": 0.45, "escalation_rate": 0.08},
    )
    assert sim.status_code == 200
    sim_data = sim.json()
    assert sim_data["summary"]["cost_savings_pct"] > 50.0

    q = client.post(
        "/api/test-query",
        json={
            "prompt": "Give three tips for staying healthy.",
            "threshold": 0.90,
            "router_cutoff": 0.45,
        },
    )
    assert q.status_code == 200
    qd = q.json()
    assert qd["is_cache_hit"] is True
    assert qd["route"] == "cache_hit"
    assert len(qd["top_matches"]) == 3
