"""Integration tests for FastAPI SSE API, 14-event scenario, MCP server, and MeshBench."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi.testclient import TestClient

from apps.api.main import create_app
from apps.mcp_server.server import create_mcp_server
from benchmarks.meshbench.runner import run_meshbench_suite
from memorymesh.config import Settings
from memorymesh.domain.models import AuthorityTier
from memorymesh.providers.llm_router import ExtractedProposition, LLMRouter


def _create_offline_app():
    app = create_app(use_memory_store=True)
    offline_router = LLMRouter(
        settings=Settings(_env_file=None, groq_api_key="", gemini_api_key="", llm_cache_mode="live")
    )
    app.state.engine.llm_router = offline_router
    app.state.engine.er.llm_router = offline_router
    app.state.engine.classifier.llm_router = offline_router
    app.state.engine.retriever.llm_router = offline_router
    return app


def test_api_runs_14_event_companion_scenario_and_verifies_ledger() -> None:
    app = _create_offline_app()
    client = TestClient(app)

    health = client.get("/v1/health")
    assert health.status_code == 200
    assert health.json()["store_mode"] == "memory"

    scenarios_resp = client.get("/v1/scenarios")
    assert scenarios_resp.status_code == 200
    scenario_ids = [item["scenario_id"] for item in scenarios_resp.json()["scenarios"]]
    assert "founder_companion_14" in scenario_ids

    resp = client.post("/v1/scenarios/founder_companion_14/run")
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["events"]) == 14
    assert body["summary"]["rejected_count"] >= 2
    assert body["summary"]["cascade_stale_seen"] >= 1
    assert body["summary"]["reinstated_seen"] >= 1
    assert body["summary"]["coexist_count"] >= 2
    assert body["summary"]["modify_count"] >= 2
    assert body["summary"]["disputed_count"] >= 1

    audit = client.get("/v1/audit/verify").json()
    assert audit["valid"] is True
    assert audit["block_count"] >= 14

    # Check graph endpoint & bi-temporal filtering
    graph_all = client.get("/v1/graph").json()
    assert len(graph_all["nodes"]) >= 10
    assert len(graph_all["edges"]) >= 5
    assert graph_all["metrics"]["active_count"] >= 5

    # 2D time travel on Server A: Aug 19 as known on Sept 6 -> 3.10; as known on Sept 1 -> 3.12
    q_now = client.post(
        "/v1/memory/query",
        json={
            "query_text": "What Python runtime was Server A running in prod on Aug 19?",
            "mode": "AS_OF",
            "frame": {"env": "prod"},
            "t_valid": "2026-08-19T15:00:00Z",
            "t_tx": "2026-09-06T12:00:00Z",
            "entities": ["Server A"],
            "predicate_hints": ["runs_runtime"],
        },
    ).json()
    assert q_now["leak_count"] == 0
    assert any(c["claim"]["object_value"] == "3.10" for c in q_now["claims"])

    q_sept1 = client.post(
        "/v1/memory/query",
        json={
            "query_text": "What did the AI believe on Sept 1 about Server A in prod on Aug 19?",
            "mode": "AUDIT",
            "frame": {"env": "prod"},
            "t_valid": "2026-08-19T15:00:00Z",
            "t_tx": "2026-09-01T12:00:00Z",
            "entities": ["Server A"],
            "predicate_hints": ["runs_runtime"],
        },
    ).json()
    assert any(c["claim"]["object_value"] == "3.12" for c in q_sept1["claims"])

    # Naive RAG split-screen comparison shows zero leakage in MemoryMesh vs stale leaks in Naive RAG
    cmp = client.post(
        "/v1/rag-baseline/compare",
        json={
            "query_text": "What Python runtime is Server A running in prod right now?",
            "mode": "PRESENT",
            "frame": {"env": "prod"},
            "entities": ["Server A"],
            "top_k": 5,
        },
    )
    assert cmp.status_code == 200
    cmp_body = cmp.json()
    assert cmp_body["memorymesh"]["leak_count"] == 0
    assert len(cmp_body["naive_rag"]["results"]) >= 1
    assert cmp_body["naive_rag"]["stale_or_rejected_leaks"] >= 1

    # Conflicts & resolution
    conflicts = client.get("/v1/conflicts").json()
    assert len(conflicts["disputed_claims"]) >= 2
    winner_id = conflicts["disputed_claims"][0]["claim_id"]

    # Claim history & non-mutating simulation
    hist = client.get(f"/v1/claims/{winner_id}/history")
    assert hist.status_code == 200
    assert len(hist.json()["revisions"]) >= 1

    sim = client.post("/v1/simulations", json={"claim_ids": [winner_id]})
    assert sim.status_code == 200
    assert "impacted_ids" in sim.json()

    res = client.post(
        f"/v1/conflicts/{winner_id}/resolve",
        json={"actor_id": "founder", "rationale": "Select 90-day EU baseline"},
    )
    assert res.status_code == 200
    assert res.json()["resolved_claim_id"] == winner_id

    # Telemetry endpoint
    tel = client.get("/v1/telemetry").json()
    assert "llm" in tel and "local_ml" in tel and "store" in tel

    # Benchmark endpoint
    bench = client.post("/v1/benchmarks/run", json={"num_scenarios": 2, "seed": 42})
    assert bench.status_code == 200
    assert bench.json()["systems"]["memorymesh"]["stale_memory_leakage_rate"] == 0.0


def test_api_step_playback_tamper_retraction_and_sse() -> None:
    app = _create_offline_app()
    client = TestClient(app)

    # Incremental step playback: step 0 with reset=true, step 1 with reset=false
    s0 = client.post("/v1/scenarios/founder_companion_14/run?step_index=0&reset=true")
    assert s0.status_code == 200
    assert len(s0.json()["events"]) == 1

    s1 = client.post("/v1/scenarios/founder_companion_14/run?step_index=1&reset=false")
    assert s1.status_code == 200
    assert len(s1.json()["events"]) == 1

    # Tamper simulation breaks verification, restore heals it
    assert client.get("/v1/audit/verify").json()["valid"] is True
    tamper = client.post("/v1/audit/simulate-tamper")
    assert tamper.status_code == 200
    broken = client.get("/v1/audit/verify").json()
    assert broken["valid"] is False
    assert broken["tamper_active"] is True

    restore = client.post("/v1/audit/restore-tamper")
    assert restore.status_code == 200
    healed = client.get("/v1/audit/verify").json()
    assert healed["valid"] is True
    assert healed["tamper_active"] is False

    # Live observation without structured_hints calls llm_router.extract_propositions
    calls: list[str] = []

    def _fake_extract(text: str, t_ref: str = "", hints: dict[str, Any] | None = None) -> list[ExtractedProposition]:
        del t_ref, hints
        calls.append(text)
        return [
            ExtractedProposition(
                subject="Redis Cache",
                predicate_surface="runs_runtime",
                object_value="7.2",
                frame_hints={"env": "prod"},
                surface_text=text,
            )
        ]

    app.state.engine.llm_router.extract_propositions = _fake_extract  # type: ignore[method-assign]
    obs = client.post(
        "/v1/observations",
        json={
            "payload": "Redis Cache runs version 7.2 in prod.",
            "source_id": "infra_cmdb",
            "authority_tier": AuthorityTier.T1_SYSTEM_OF_RECORD.value,
        },
    )
    assert obs.status_code == 200
    assert len(calls) == 1
    created_claim_id = obs.json()["claims"][0]["claim_id"]

    # Retract the created claim via REST
    ret = client.post(
        f"/v1/evidence/{created_claim_id}/retract",
        json={"actor_id": "sre_lead", "reason": "Decommissioned cache cluster"},
    )
    assert ret.status_code == 200
    assert ret.json()["retracted_claim_id"] == created_claim_id

    # SSE stream emits valid event frames
    sse = client.get("/v1/events/stream?once=true")
    assert sse.status_code == 200
    assert "text/event-stream" in sse.headers["content-type"]
    assert "data:" in sse.text

    # Multi-turn /v1/chat tool execution (save_memory -> search_memory + naive RAG comparison)
    turn1 = client.post(
        "/v1/chat",
        json={
            "message": "Redis Cache runs version 7.2 in prod.",
            "history": [],
            "source_id": "infra_cmdb",
            "authority_tier": AuthorityTier.T1_SYSTEM_OF_RECORD.value,
            "context_frame": {"env": "prod"},
        },
    )
    assert turn1.status_code == 200
    t1_body = turn1.json()
    assert t1_body["tool_calls"][0]["tool_name"] == "save_memory"
    assert len(t1_body["highlighted_claim_ids"]) >= 1

    turn2 = client.post(
        "/v1/chat",
        json={
            "message": "What does Redis Cache run in prod?",
            "history": [
                {"role": "user", "content": "Redis Cache runs version 7.2 in prod."},
                {"role": "assistant", "content": t1_body["assistant_message"]},
            ],
            "context_frame": {"env": "prod"},
        },
    )
    assert turn2.status_code == 200
    t2_body = turn2.json()
    assert t2_body["tool_calls"][0]["tool_name"] == "search_memory"
    assert t2_body["tool_calls"][0]["result"]["leak_count"] == 0
    assert t2_body["naive_rag_comparison"] is not None
    assert "7.2" in t2_body["assistant_message"]


def test_mcp_server_exposes_all_six_tools_and_executes_epistemic_ops() -> None:
    mcp = create_mcp_server()
    tools = asyncio.run(mcp.list_tools())
    tool_names = {t.name for t in tools}
    assert tool_names == {
        "remember_observation",
        "recall_verified_beliefs",
        "inspect_memory_provenance",
        "query_historical_memory",
        "simulate_belief_change",
        "inspect_dependency_impact",
    }

    res_add = asyncio.run(
        mcp.call_tool(
            "remember_observation",
            {
                "payload": "Worker Node B runs Python 3.11 in prod.",
                "source_id": "cmdb",
                "authority_tier": "T1_SYSTEM_OF_RECORD",
                "structured_hints": [
                    {
                        "subject": "Worker Node B",
                        "predicate": "runs_runtime",
                        "object_value": "3.11",
                        "frame": {"env": "prod"},
                    }
                ],
            },
        )
    )
    add_text = res_add.content[0].text
    add_data = json.loads(add_text)
    claim_id = add_data["claims"][0]["claim_id"]

    res_recall = asyncio.run(
        mcp.call_tool(
            "recall_verified_beliefs",
            {
                "query_text": "Worker Node B Python version",
                "mode": "PRESENT",
                "frame": {"env": "prod"},
            },
        )
    )
    recall_data = json.loads(res_recall.content[0].text)
    assert recall_data["leak_count"] == 0
    assert any(c["claim"]["claim_id"] == claim_id for c in recall_data["claims"])

    res_prov = asyncio.run(mcp.call_tool("inspect_memory_provenance", {"claim_id": claim_id}))
    prov_data = json.loads(res_prov.content[0].text)
    assert prov_data["claim"]["claim_id"] == claim_id

    res_sim = asyncio.run(mcp.call_tool("simulate_belief_change", {"claim_ids": [claim_id]}))
    sim_data = json.loads(res_sim.content[0].text)
    assert "impacted_ids" in sim_data

    res_dep = asyncio.run(mcp.call_tool("inspect_dependency_impact", {"claim_id": claim_id}))
    dep_data = json.loads(res_dep.content[0].text)
    assert "impacted_ids" in dep_data

    res_hist = asyncio.run(
        mcp.call_tool(
            "query_historical_memory",
            {
                "query_text": "Worker Node B Python version",
                "mode": "AS_OF",
                "frame": {"env": "prod"},
            },
        )
    )
    hist_data = json.loads(res_hist.content[0].text)
    assert hist_data["leak_count"] == 0


def test_meshbench_runs_and_beats_naive_rag_on_leakage_and_cascades() -> None:
    report = run_meshbench_suite(num_scenarios=6, seed=42)
    mm = report["systems"]["memorymesh"]
    rag = report["systems"]["naive_vector_rag"]
    assert mm["stale_memory_leakage_rate"] == 0.0
    assert rag["stale_memory_leakage_rate"] > 0.1
    assert mm["cascade_f1"] > rag["cascade_f1"]
    assert mm["bitemporal_audit_em"] > rag["bitemporal_audit_em"]

    expected_systems = {
        "memorymesh",
        "naive_vector_rag",
        "append_only_graphrag",
        "mem0_style",
        "graphiti_style",
        "no_subjective_logic",
        "no_context_frames",
        "no_jtms",
        "always_accept_newest",
    }
    assert expected_systems.issubset(set(report["systems"].keys()))

    expected_metrics = {
        "contradiction_f1",
        "action_accuracy",
        "destructive_error_rate",
        "stale_memory_leakage_rate",
        "cascade_f1",
        "reinstatement_accuracy",
        "bitemporal_audit_em",
        "ece",
        "p50_ms",
        "p95_ms",
    }
    for metrics in report["systems"].values():
        assert expected_metrics.issubset(set(metrics.keys()))
