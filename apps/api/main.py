"""FastAPI SSE mission-control backend for MemoryMesh (SNH-AI-03)."""

from __future__ import annotations

import asyncio
import copy
import json
import re
import socket
import threading
import time
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from benchmarks.meshbench.baselines import NaiveVectorRAGStore
from benchmarks.meshbench.runner import run_meshbench_suite
from memorymesh.config import Settings, get_settings
from memorymesh.domain.models import (
    AuthorityTier,
    Claim,
    ClaimStatus,
    ContextFrame,
    Episode,
    QueryMode,
    QuerySpec,
)
from memorymesh.domain.registry import PredicateRegistry
from memorymesh.engine import IngestResult, MemoryMeshEngine, _INJECTION_RE
from memorymesh.frames.lattice import frames_overlap
from memorymesh.intent_router import build_chat_reply, classify_intent, is_diet_interest_correction
from memorymesh.chat_synthesis import (
    build_write_reply,
    format_facts_block,
    is_disputed_or_blocked_query,
    retrieve_claims_for_chat,
    synthesize_grounded_reply,
)
from memorymesh.provenance.ledger import GENESIS_HASH, LedgerVerifier
from memorymesh.providers.llm_router import ChatToolOp, LLMRouter
from memorymesh.providers.local_ml import LocalMLProvider
from memorymesh.storage.memory_store import InMemoryStore, PolyglotStore, claim_matches_visible

__all__ = ["app", "create_app"]

_ROOT_DIR = Path(__file__).resolve().parents[2]
_SCENARIOS_DIR = _ROOT_DIR / "scenarios"


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _parse_iso_dt(value: str | datetime | None) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)
    cleaned = value.strip()
    if not cleaned:
        return None
    normalized = cleaned.replace("Z", "+00:00").replace("z", "+00:00")
    normalized = re.sub(r"([+-])(\d):(\d{2})$", r"\g<1>0\2:\3", normalized)
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _default_registry() -> PredicateRegistry:
    candidates = [
        Path("predicates/default_companion.yaml"),
        _ROOT_DIR / "predicates" / "default_companion.yaml",
    ]
    for path in candidates:
        if path.exists():
            return PredicateRegistry.from_yaml(path)
    return PredicateRegistry()


def _tcp_reachable(host: str, port: int, timeout: float = 0.75) -> bool:
    candidates = [("127.0.0.1", port), ("::1", port)] if host.lower() == "localhost" else [(host, port)]
    for target_host, target_port in candidates:
        try:
            with socket.create_connection((target_host, target_port), timeout=timeout):
                return True
        except OSError:
            continue
    return False


def _probe_polyglot_store(settings: Settings) -> tuple[PolyglotStore | None, dict[str, bool]]:
    parsed = urlparse(settings.postgres_dsn)
    pg_host = parsed.hostname or "localhost"
    pg_port = parsed.port or 5432
    pg_tcp = _tcp_reachable(pg_host, pg_port, timeout=0.75)
    if not pg_tcp:
        return None, {"postgres": False, "falkordb": False}
    falkor_tcp = _tcp_reachable(settings.falkordb_host, settings.falkordb_port, timeout=0.75)
    if not falkor_tcp:
        return None, {"postgres": pg_tcp, "falkordb": False}

    try:
        poly = PolyglotStore.from_settings(settings)
        poly.postgres.connect_timeout = 2
        poly.falkordb.connect_timeout = 1.5
        if not poly.falkordb.is_available():
            return None, {"postgres": pg_tcp, "falkordb": False}
        poly.ensure_ready()
        return poly, {"postgres": True, "falkordb": True}
    except Exception:  # noqa: BLE001
        return None, {"postgres": False, "falkordb": False}


def _hf_models_cached(settings: Settings) -> bool:
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub"
    if not hub_dir.exists():
        return False
    emb_dir = hub_dir / f"models--{settings.embedding_model.replace('/', '--')}"
    nli_dir = hub_dir / f"models--{settings.nli_model.replace('/', '--')}"
    return emb_dir.exists() and nli_dir.exists()


class ObservationRequest(BaseModel):
    """REST payload for ingesting an Episode into MemoryMesh."""

    payload: str = Field(..., min_length=1)
    source_id: str = "api_user"
    root_origin_id: str | None = None
    authority_tier: AuthorityTier = AuthorityTier.T2_OWNER_OR_EXEC
    t_ref: datetime | None = None
    channel_auth: str = "verified"
    structured_hints: list[dict[str, Any]] | dict[str, Any] | None = None
    context_frame: dict[str, str] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    episode_id: str | None = None


class MemoryQueryRequest(BaseModel):
    """REST payload for executing bi-temporal view-gated queries."""

    query_text: str = Field(..., min_length=1)
    mode: QueryMode | None = None
    frame: dict[str, str] = Field(default_factory=dict)
    t_valid: datetime | None = None
    t_tx: datetime | None = None
    t_tx_compare: datetime | None = None
    entities: list[str] = Field(default_factory=list)
    predicate_hints: list[str] = Field(default_factory=list)
    top_k: int = Field(default=10, ge=1, le=200)
    include_proof: bool = True
    include_disputed: bool = True


class ResolveConflictRequest(BaseModel):
    """Operator conflict resolution decision payload."""

    winner_claim_id: str | None = None
    actor_id: str = "operator"
    rationale: str = "Operator epistemic conflict resolution"


class RetractRequest(BaseModel):
    """Evidence retraction payload."""

    actor_id: str = "operator"
    reason: str = "retracted_via_api"


class SimulationRequest(BaseModel):
    """Non-mutating shadow JTMS simulation payload."""

    claim_ids: list[str] = Field(default_factory=list)
    claim_id: str | None = None


class RagCompareRequest(BaseModel):
    """Side-by-side comparison payload for MemoryMesh vs Naive Vector RAG."""

    query_text: str = Field(..., min_length=1)
    mode: QueryMode = QueryMode.PRESENT
    frame: dict[str, str] = Field(default_factory=dict)
    t_valid: datetime | None = None
    t_tx: datetime | None = None
    entities: list[str] = Field(default_factory=list)
    predicate_hints: list[str] = Field(default_factory=list)
    top_k: int = Field(default=5, ge=1, le=50)


class BenchmarkRunRequest(BaseModel):
    """Configuration payload for running MeshBench from the API."""

    num_scenarios: int = Field(default=8, ge=1, le=50)
    seed: int = 42


class ChatTurnRequest(BaseModel):
    """Multi-turn conversational message processed via live MemoryMesh tool calls."""

    message: str = Field(..., min_length=1)
    history: list[dict[str, str]] = Field(default_factory=list)
    source_id: str = "user"
    authority_tier: AuthorityTier = AuthorityTier.T2_OWNER_OR_EXEC
    context_frame: dict[str, str] = Field(default_factory=dict)
    t_ref: datetime | None = None


def _build_engine(
    use_memory_store: bool | None,
    settings: Settings,
) -> tuple[MemoryMeshEngine, str, dict[str, bool]]:
    registry = _default_registry()
    use_fallback_ml = True if use_memory_store is True else (not _hf_models_cached(settings))
    local_ml = LocalMLProvider(settings=settings, use_fallback=use_fallback_ml)
    llm_router = LLMRouter(settings=settings)

    if use_memory_store is True:
        store: Any = InMemoryStore()
        return (
            MemoryMeshEngine(store=store, registry=registry, local_ml=local_ml, llm_router=llm_router),
            "memory",
            {"postgres": False, "falkordb": False},
        )

    if use_memory_store is False:
        poly = PolyglotStore.from_settings(settings)
        poly.ensure_ready()
        return (
            MemoryMeshEngine(store=poly, registry=registry, local_ml=local_ml, llm_router=llm_router),
            "polyglot",
            {"postgres": True, "falkordb": True},
        )

    poly, status = _probe_polyglot_store(settings)
    if poly is not None:
        return (
            MemoryMeshEngine(store=poly, registry=registry, local_ml=local_ml, llm_router=llm_router),
            "polyglot",
            status,
        )

    return (
        MemoryMeshEngine(store=InMemoryStore(), registry=registry, local_ml=local_ml, llm_router=llm_router),
        "memory_fallback",
        status,
    )


def _fallback_synthesized_answer(result_dict: dict[str, Any]) -> str | None:
    if result_dict.get("synthesized_answer"):
        return str(result_dict["synthesized_answer"])
    claims = result_dict.get("claims") or []
    if not claims:
        return None
    snippets = []
    for rc in claims[:3]:
        c = rc["claim"]
        snippets.append(f"[{c['claim_id']}] {c.get('surface_text') or (c['predicate'] + '=' + str(c['object_value']))} ({c['status']})")
    return "Verified beliefs: " + "; ".join(snippets)


def _claim_node_dict(
    claim: Claim,
    *,
    epistemic_debt: float = 0.0,
    visible_at_view: bool = True,
) -> dict[str, Any]:
    return {
        "id": claim.claim_id,
        "kind": "claim",
        "claim_id": claim.claim_id,
        "rev": claim.rev,
        "slot_key": claim.slot_key,
        "subject_uri": claim.subject_uri,
        "predicate": claim.predicate,
        "object_value": claim.object_value,
        "object_entity_id": claim.object_entity_id,
        "surface_text": claim.surface_text,
        "status": claim.status.value,
        "jtms_label": claim.jtms_label,
        "opinion": claim.opinion.model_dump(),
        "projected_probability": round(claim.opinion.projected_probability, 6),
        "context_frame": claim.context_frame.dimensions,
        "context_hash": claim.context_frame.context_hash,
        "t_valid_start": claim.t_valid_start.isoformat(),
        "t_valid_end": claim.t_valid_end.isoformat() if claim.t_valid_end else None,
        "t_tx_start": claim.t_tx_start.isoformat(),
        "t_tx_end": claim.t_tx_end.isoformat() if claim.t_tx_end else None,
        "authority_tier": claim.authority_tier.value,
        "primary_source_id": claim.primary_source_id,
        "is_grounded_premise": claim.is_grounded_premise,
        "epistemic_debt": epistemic_debt,
        "visible_at_view": visible_at_view,
        "json_patch_from": claim.json_patch_from,
        "qualifiers": claim.qualifiers,
    }


def create_app(use_memory_store: bool | None = None) -> FastAPI:
    """Create and configure the FastAPI MemoryMesh mission-control application."""
    settings = get_settings()
    engine, store_mode, backend_status = _build_engine(use_memory_store, settings)

    application = FastAPI(
        title="MemoryMesh Epistemic Control Plane API",
        version="0.1.0",
        description="Conflict-Aware Bi-Temporal Epistemic Memory Engine with JTMS & Subjective Logic",
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.state.settings = settings
    application.state.engine = engine
    application.state.store_mode = store_mode
    application.state.backend_status = backend_status
    application.state.naive_rag = NaiveVectorRAGStore()
    subscribers: dict[asyncio.Queue[dict[str, Any]], asyncio.AbstractEventLoop] = {}
    event_lock = threading.Lock()
    application.state.event_history: list[dict[str, Any]] = []
    application.state.stage_timings_history: dict[str, list[float]] = {}
    application.state.tamper_backup: dict[str, Any] | None = None
    application.state.scenario_runs: dict[str, dict[str, Any]] = {}
    application.state.last_benchmark_report: dict[str, Any] | None = None

    def _emit_sse(event_type: str, data: dict[str, Any]) -> None:
        packet = {
            "event": event_type,
            "timestamp": _utc_now().isoformat(),
            "data": data,
        }
        def _deliver(queue: asyncio.Queue[dict[str, Any]]) -> None:
            try:
                queue.put_nowait(packet)
            except asyncio.QueueFull:
                pass

        with event_lock:
            application.state.event_history.append(packet)
            del application.state.event_history[:-200]
            for queue, loop in subscribers.items():
                try:
                    loop.call_soon_threadsafe(_deliver, queue)
                except RuntimeError:
                    pass  # A disconnected subscriber's loop may already have closed.

    def _record_pipeline_timings(timings: dict[str, float]) -> None:
        hist: dict[str, list[float]] = application.state.stage_timings_history
        for stage, ms in timings.items():
            hist.setdefault(stage, []).append(float(ms))

    def _ingest_and_stream(ep: Episode) -> IngestResult:
        res = application.state.engine.ingest_episode(ep)
        application.state.naive_rag.ingest_episode(ep)
        _record_pipeline_timings(res.stage_timings_ms)

        for stage_key in ("S1_extract", "S2_discover", "S3_classify", "S4_resolve", "S5_jtms"):
            if stage_key in res.stage_timings_ms:
                _emit_sse(
                    stage_key.upper(),
                    {
                        "episode_id": res.episode_id,
                        "latency_ms": res.stage_timings_ms[stage_key],
                    },
                )

        _emit_sse(
            "INGEST_COMPLETE",
            {
                "episode_id": res.episode_id,
                "actions": [d.action.value for d in res.decisions],
                "claim_ids": [c.claim_id for c in res.claims],
                "jtms_transitions": res.jtms_transitions,
                "constraint_alerts": res.constraint_alerts,
                "state_hash": res.state_hash,
            },
        )
        return res

    def _reset_state() -> None:
        eng: MemoryMeshEngine = application.state.engine
        if not isinstance(eng.store, InMemoryStore):
            raise HTTPException(
                status_code=409,
                detail="Workspace reset is available in in-memory mode. The persistent store was preserved.",
            )
        eng.store.clear()
        application.state.engine = MemoryMeshEngine(
            store=eng.store,
            registry=eng.registry,
            local_ml=eng.local_ml,
            llm_router=eng.llm_router,
            policy=eng.policy,
        )
        application.state.naive_rag.clear()
        application.state.tamper_backup = None
        application.state.stage_timings_history.clear()
        with event_lock:
            application.state.event_history.clear()
        application.state.scenario_runs.clear()
        application.state.last_benchmark_report = None

    def _effective_audit_entries() -> list[Any]:
        entries = application.state.engine.store.all_audit_entries()
        backup = application.state.tamper_backup
        if backup is not None and not isinstance(application.state.engine.store, InMemoryStore):
            idx = int(backup["index"])
            if 0 <= idx < len(entries):
                entries[idx] = entries[idx].model_copy(
                    deep=True,
                    update={"payload": copy.deepcopy(backup["tampered_payload"])},
                )
        return entries

    def _list_scenario_paths() -> dict[str, Path]:
        if not _SCENARIOS_DIR.exists():
            return {}
        return {p.stem: p for p in sorted(_SCENARIOS_DIR.glob("*.json"))}

    def _load_scenario(name: str) -> dict[str, Any]:
        paths = _list_scenario_paths()
        path = paths.get(name)
        if path is None:
            raise HTTPException(status_code=404, detail=f"Unknown scenario: {name}")
        return json.loads(path.read_text(encoding="utf-8"))

    @application.get("/v1/health")
    def health() -> dict[str, Any]:
        eng: MemoryMeshEngine = application.state.engine
        entries = _effective_audit_entries()
        valid, bad_idx = LedgerVerifier.verify_chain(entries, public_keys=eng._public_keys)
        return {
            "status": "ok",
            "store_mode": application.state.store_mode,
            "backends": application.state.backend_status,
            "claim_count": len(eng.store.all_claims()),
            "entity_count": len(eng.store.all_entities()),
            "audit_count": len(entries),
            "ledger_valid": valid,
            "first_invalid_index": bad_idx,
            "state_hash": eng.get_state_hash(),
            "vram": eng.local_ml.vram_stats(),
        }

    @application.post("/v1/observations")
    def ingest_observation(req: ObservationRequest) -> dict[str, Any]:
        ep = Episode(
            episode_id=req.episode_id or Episode(payload=req.payload).episode_id,
            payload=req.payload,
            source_id=req.source_id,
            root_origin_id=req.root_origin_id or req.source_id,
            authority_tier=req.authority_tier,
            t_ref=req.t_ref or _utc_now(),
            channel_auth=req.channel_auth,
            structured_hints=req.structured_hints,
            context_frame=ContextFrame(dimensions=req.context_frame) if req.context_frame else None,
            metadata=req.metadata,
        )
        try:
            res = _ingest_and_stream(ep)
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        body = res.model_dump(mode="json")
        body["naive_rag_chunks"] = len(application.state.naive_rag.chunks)
        return body

    @application.post("/v1/memory/query")
    def query_memory(req: MemoryQueryRequest) -> dict[str, Any]:
        eng: MemoryMeshEngine = application.state.engine
        if req.mode is not None:
            mode = req.mode
            t_valid = req.t_valid
            t_tx = req.t_tx
            t_tx_compare = req.t_tx_compare
            entities = list(req.entities)
            pred_hints = list(req.predicate_hints)
            frame = ContextFrame(dimensions=req.frame)
        else:
            mode = QueryMode.PRESENT
            t_valid = req.t_valid
            t_tx = req.t_tx
            t_tx_compare = req.t_tx_compare
            entities = list(req.entities)
            pred_hints = list(req.predicate_hints)
            frame = ContextFrame(dimensions=req.frame)
            if eng.llm_router.available:
                try:
                    parsed = eng.llm_router.parse_query(req.query_text, t_now=_utc_now().isoformat())
                    mode = parsed.mode
                    t_valid = t_valid or parsed.t_valid
                    t_tx = t_tx or parsed.t_tx
                    t_tx_compare = t_tx_compare or parsed.t_tx_compare
                    entities = entities or parsed.entities
                    pred_hints = pred_hints or parsed.predicate_hints
                    if not req.frame and parsed.frame.dimensions:
                        frame = parsed.frame
                except Exception:  # noqa: BLE001
                    pass

        spec = QuerySpec(
            query_text=req.query_text,
            mode=mode,
            frame=frame,
            t_valid=t_valid,
            t_tx=t_tx,
            t_tx_compare=t_tx_compare,
            entities=entities,
            predicate_hints=pred_hints,
            top_k=req.top_k,
            include_proof=req.include_proof,
            include_disputed=req.include_disputed,
        )
        res = eng.query(spec)
        body = res.model_dump(mode="json")
        body["synthesized_answer"] = _fallback_synthesized_answer(body)
        _emit_sse(
            "QUERY_EXECUTED",
            {
                "mode": spec.mode.value,
                "query_text": spec.query_text,
                "returned": len(res.claims),
                "leak_count": res.leak_count,
                "epistemic_debt": res.epistemic_debt,
            },
        )
        return body

    @application.get("/v1/graph")
    def get_graph(
        t_valid: datetime | None = Query(default=None),
        t_tx: datetime | None = Query(default=None),
        include_history: bool | None = Query(default=None),
    ) -> dict[str, Any]:
        eng: MemoryMeshEngine = application.state.engine
        all_claims = eng.store.all_claims()
        all_entities = eng.store.all_entities()
        vt = _parse_iso_dt(t_valid)
        tt = _parse_iso_dt(t_tx)
        now = _utc_now()
        historical = vt is not None or tt is not None

        snapshot_statuses = {
            ClaimStatus.ACTIVE,
            ClaimStatus.MODIFIED,
            ClaimStatus.STALE_DEPENDENCY,
            ClaimStatus.DISPUTED,
        }
        if historical:
            snapshot_statuses.add(ClaimStatus.SUPERSEDED)

        filtered_claims: list[Claim] = []
        visibility_map: dict[str, bool] = {}
        show_history = include_history if include_history is not None else not historical
        for c in all_claims:
            is_vis = claim_matches_visible(
                c,
                t_valid=vt if historical else now,
                t_tx=tt or now,
                statuses=snapshot_statuses,
            )
            visibility_map[c.claim_id] = is_vis
            if show_history or is_vis:
                filtered_claims.append(c)

        nodes = [
            _claim_node_dict(
                c,
                epistemic_debt=eng.retriever.compute_epistemic_debt(c) if eng.retriever else 0.0,
                visible_at_view=visibility_map.get(c.claim_id, True),
            )
            for c in filtered_claims
        ]
        node_ids = {c.claim_id for c in filtered_claims}

        edge_records: list[dict[str, Any]] = []
        seen_edge_keys: set[tuple[str, str, str]] = set()
        for edge in eng.store.get_edges():
            if (vt is not None or tt is not None or include_history is False) and not (
                edge.src_id in node_ids and edge.dst_id in node_ids
            ):
                continue
            ek = (edge.src_id, edge.edge_type, edge.dst_id)
            if ek in seen_edge_keys:
                continue
            seen_edge_keys.add(ek)
            edge_records.append(
                {
                    "id": f"{edge.src_id}->{edge.edge_type}->{edge.dst_id}",
                    "src_id": edge.src_id,
                    "dst_id": edge.dst_id,
                    "edge_type": edge.edge_type,
                    "properties": edge.properties,
                }
            )

        for just in eng.store.all_justifications():
            if just.target_claim_id not in node_ids:
                continue
            for src_id in just.in_claims:
                if src_id in node_ids and (just.target_claim_id, "DEPENDS_ON", src_id) not in seen_edge_keys:
                    seen_edge_keys.add((just.target_claim_id, "DEPENDS_ON", src_id))
                    edge_records.append(
                        {
                            "id": f"{just.target_claim_id}->DEPENDS_ON->{src_id}",
                            "src_id": just.target_claim_id,
                            "dst_id": src_id,
                            "edge_type": "DEPENDS_ON",
                            "properties": {"rule_type": just.rule_type},
                        }
                    )

        status_counts = {st.value: 0 for st in ClaimStatus}
        for c in all_claims:
            status_counts[c.status.value] = status_counts.get(c.status.value, 0) + 1

        entries = _effective_audit_entries()
        ledger_valid, _ = LedgerVerifier.verify_chain(entries, public_keys=eng._public_keys)
        return {
            "nodes": nodes,
            "edges": edge_records,
            "entities": [e.model_dump(mode="json") for e in all_entities],
            "metrics": {
                "total_claims": len(all_claims),
                "visible_claims": sum(visibility_map.values()),
                "active_count": status_counts[ClaimStatus.ACTIVE.value],
                "superseded_count": status_counts[ClaimStatus.SUPERSEDED.value],
                "modified_count": status_counts[ClaimStatus.MODIFIED.value],
                "stale_count": status_counts[ClaimStatus.STALE_DEPENDENCY.value],
                "disputed_count": status_counts[ClaimStatus.DISPUTED.value],
                "rejected_count": status_counts[ClaimStatus.REJECTED.value],
                "entity_count": len(all_entities),
                "edge_count": len(edge_records),
                "total_epistemic_debt": eng.retriever.compute_epistemic_debt() if eng.retriever else 0.0,
                "ledger_valid": ledger_valid,
                "state_hash": eng.get_state_hash(),
            },
        }

    @application.get("/v1/claims/{claim_id}/history")
    def get_claim_history(claim_id: str) -> dict[str, Any]:
        eng: MemoryMeshEngine = application.state.engine
        claim = eng.store.get_claim(claim_id)
        if claim is None:
            raise HTTPException(status_code=404, detail=f"Unknown claim_id: {claim_id}")

        revisions = sorted(
            eng.store.get_slot_claims(claim.slot_key, include_superseded=True),
            key=lambda c: (c.t_tx_start, c.rev, c.claim_id),
        )
        rev_ids = {c.claim_id for c in revisions} | {claim_id}
        decisions = [
            d.model_dump(mode="json")
            for d in eng.store.all_decisions()
            if d.decision_id == claim.decision_id
            or d.incoming_claim_id in rev_ids
            or any(cid in rev_ids for cid in d.target_claim_ids)
        ]
        edges = [
            e.model_dump(mode="json")
            for e in eng.store.get_edges()
            if e.src_id in rev_ids or e.dst_id in rev_ids
        ]
        justifications = [
            j.model_dump(mode="json")
            for j in eng.store.all_justifications()
            if j.target_claim_id in rev_ids or any(cid in rev_ids for cid in (*j.in_claims, *j.out_claims))
        ]
        audit_entries = [
            a.model_dump(mode="json")
            for a in _effective_audit_entries()
            if a.claim_id in rev_ids
        ]
        cert = eng.retriever.build_proof_certificate(
            claim,
            QuerySpec(query_text=claim.surface_text or claim.predicate, mode=QueryMode.EXPLAIN),
        )
        return {
            "claim": claim.model_dump(mode="json"),
            "slot_key": claim.slot_key,
            "revisions": [c.model_dump(mode="json") for c in revisions],
            "decisions": decisions,
            "edges": edges,
            "justifications": justifications,
            "audit_entries": audit_entries,
            "proof_certificate": cert.model_dump(mode="json"),
        }

    @application.get("/v1/conflicts")
    def list_conflicts() -> dict[str, Any]:
        eng: MemoryMeshEngine = application.state.engine
        all_claims = eng.store.all_claims()
        disputed = [c.model_dump(mode="json") for c in all_claims
                    if c.status == ClaimStatus.DISPUTED and c.t_tx_end is None]
        stale = [c.model_dump(mode="json") for c in all_claims if c.status == ClaimStatus.STALE_DEPENDENCY]
        rejected = [c.model_dump(mode="json") for c in all_claims if c.status == ClaimStatus.REJECTED]
        witnesses = [
            c.model_dump(mode="json")
            for c in all_claims
            if c.predicate == "constraint_violation" and c.t_tx_end is None and c.status == ClaimStatus.ACTIVE
        ]
        clusters: dict[str, list[dict[str, Any]]] = {}
        for item in disputed:
            clusters.setdefault(item["slot_key"], []).append(item)

        return {
            "disputed_claims": disputed,
            "disputed_clusters": [{"slot_key": k, "claims": v} for k, v in clusters.items()],
            "stale_claims": stale,
            "constraint_alerts": witnesses,
            "rejected_claims": rejected,
        }

    def _resolve_conflict_core(
        winner_id: str,
        *,
        actor_id: str,
        rationale: str,
        conflict_id: str,
    ) -> dict[str, Any]:
        eng: MemoryMeshEngine = application.state.engine
        winner = eng.store.get_claim(winner_id)
        if winner is None:
            raise HTTPException(status_code=404, detail=f"Unknown claim_id: {winner_id}")
        if winner.status != ClaimStatus.DISPUTED or winner.t_tx_end is not None:
            raise HTTPException(status_code=409, detail="The winner must be an open disputed claim")

        now = max(_utc_now(), eng._latest_tx_time())
        peers = [
            c
            for c in eng.store.get_slot_claims(winner.slot_key, include_superseded=False)
            if c.claim_id != winner.claim_id
            and c.t_tx_end is None and c.status == ClaimStatus.DISPUTED
        ]
        for edge in eng.store.get_edges(node_id=winner.claim_id, edge_type="CONTRADICTS"):
            other_id = edge.dst_id if edge.src_id == winner.claim_id else edge.src_id
            other = eng.store.get_claim(other_id)
            if (other is not None and other.claim_id != winner.claim_id
                    and other.t_tx_end is None and other.status == ClaimStatus.DISPUTED
                    and all(p.claim_id != other.claim_id for p in peers)):
                peers.append(other)
        peers = [peer for peer in peers
                 if frames_overlap(peer.context_frame, winner.context_frame)
                 and (peer.t_valid_end is None or winner.t_valid_start < peer.t_valid_end)
                 and (winner.t_valid_end is None or peer.t_valid_start < winner.t_valid_end)]
        if conflict_id != winner_id and not any(peer.claim_id == conflict_id for peer in peers):
            raise HTTPException(status_code=409, detail="The winner does not belong to the requested conflict")

        superseded_ids: list[str] = []
        for peer in peers:
            closed = peer.model_copy(
                deep=True,
                update={
                    "status": ClaimStatus.SUPERSEDED,
                    "jtms_label": "OUT",
                    "t_tx_end": now,
                },
            )
            eng.store.upsert_claim(closed, functional=False)
            superseded_ids.append(peer.claim_id)

        promoted = winner.model_copy(
            deep=True,
            update={
                "status": ClaimStatus.ACTIVE,
                "jtms_label": "IN",
                "t_tx_end": None,
            },
        )
        eng.store.upsert_claim(promoted, functional=eng.registry.is_functional(promoted.predicate))
        for sid in superseded_ids:
            eng.store.add_edge(
                promoted.claim_id,
                "SUPERSEDES",
                sid,
                properties={"reason": "OPERATOR_RESOLUTION", "rationale": rationale},
            )

        eng._append_audit(
            "CONFLICT_RESOLVED",
            actor_id=actor_id,
            claim_id=promoted.claim_id,
            payload={
                "winner_claim_id": promoted.claim_id,
                "superseded_claim_ids": superseded_ids,
                "rationale": rationale,
            },
        )
        eng._sync_jtms_from_store()
        transitions = eng.jtms.propagate_change([promoted.claim_id, *superseded_ids])
        eng._persist_jtms_nodes(transitions, actor_id=actor_id)
        state_hash = eng.get_state_hash()

        _emit_sse(
            "CONFLICT_RESOLVED",
            {
                "resolved_claim_id": promoted.claim_id,
                "superseded_claim_ids": superseded_ids,
                "state_hash": state_hash,
            },
        )
        return {
            "resolved_claim_id": promoted.claim_id,
            "superseded_claim_ids": superseded_ids,
            "jtms_transitions": transitions,
            "state_hash": state_hash,
        }

    @application.post("/v1/conflicts/{claim_id}/resolve")
    def resolve_conflict_endpoint(
        claim_id: str,
        req: ResolveConflictRequest | None = None,
    ) -> dict[str, Any]:
        body = req or ResolveConflictRequest()
        eng: MemoryMeshEngine = application.state.engine
        with eng._master_lock:
            return _resolve_conflict_core(
                body.winner_claim_id or claim_id,
                actor_id=body.actor_id,
                rationale=body.rationale,
                conflict_id=claim_id,
            )

    @application.post("/v1/evidence/{claim_id}/retract")
    def retract_evidence(claim_id: str, req: RetractRequest | None = None) -> dict[str, Any]:
        eng: MemoryMeshEngine = application.state.engine
        body = req or RetractRequest()
        try:
            result = eng.retract_assertion(claim_id, actor_id=body.actor_id, reason=body.reason)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        _emit_sse("EVIDENCE_RETRACTED", result)
        return result

    @application.post("/v1/simulations")
    def simulate_blast_radius(req: SimulationRequest) -> dict[str, Any]:
        eng: MemoryMeshEngine = application.state.engine
        ids = list(req.claim_ids)
        if req.claim_id and req.claim_id not in ids:
            ids.append(req.claim_id)
        if not ids:
            raise HTTPException(status_code=400, detail="At least one claim_id is required.")

        sim = eng.simulate_change(ids)
        summaries: dict[str, Any] = {}
        for cid in sim.get("impacted_ids", []):
            claim = eng.store.get_claim(cid)
            if claim is not None:
                summaries[cid] = _claim_node_dict(claim)
        sim["claim_summaries"] = summaries
        sim["state_hash"] = eng.get_state_hash()
        return sim

    @application.get("/v1/audit/verify")
    def verify_audit() -> dict[str, Any]:
        eng: MemoryMeshEngine = application.state.engine
        entries = _effective_audit_entries()
        valid, first_invalid = LedgerVerifier.verify_chain(entries, public_keys=eng._public_keys)
        return {
            "valid": valid,
            "first_invalid_index": first_invalid,
            "block_count": len(entries),
            "root_hash": entries[-1].entry_hash if entries else GENESIS_HASH,
            "tamper_active": application.state.tamper_backup is not None,
            "entries": [e.model_dump(mode="json") for e in entries[-50:]],
        }

    @application.post("/v1/audit/simulate-tamper")
    def simulate_tamper(seq: int | None = Query(default=None)) -> dict[str, Any]:
        eng: MemoryMeshEngine = application.state.engine
        entries = eng.store.all_audit_entries()
        if not entries:
            raise HTTPException(status_code=400, detail="Audit ledger is empty; ingest an observation first.")
        if application.state.tamper_backup is not None:
            valid, first_invalid = LedgerVerifier.verify_chain(_effective_audit_entries(), public_keys=eng._public_keys)
            return {
                "tampered": True,
                "valid": valid,
                "first_invalid_index": first_invalid,
                "tampered_seq": application.state.tamper_backup["seq"],
            }

        idx = seq if (seq is not None and 0 <= seq < len(entries)) else min(len(entries) - 1, max(0, len(entries) // 2))
        original_payload = copy.deepcopy(entries[idx].payload)
        tampered_payload = {**original_payload, "__tamper_demo__": "UNAUTHORIZED_PAYLOAD_MUTATION"}

        application.state.tamper_backup = {
            "index": idx,
            "seq": entries[idx].seq,
            "original_payload": original_payload,
            "tampered_payload": tampered_payload,
        }
        if isinstance(eng.store, InMemoryStore):
            eng.store._audit_entries[idx] = eng.store._audit_entries[idx].model_copy(
                deep=True,
                update={"payload": copy.deepcopy(tampered_payload)},
            )

        valid, first_invalid = LedgerVerifier.verify_chain(_effective_audit_entries(), public_keys=eng._public_keys)
        _emit_sse(
            "TAMPER_SIMULATED",
            {"valid": valid, "first_invalid_index": first_invalid, "tampered_seq": entries[idx].seq},
        )
        return {
            "tampered": True,
            "valid": valid,
            "first_invalid_index": first_invalid,
            "tampered_seq": entries[idx].seq,
        }

    @application.post("/v1/audit/restore-tamper")
    def restore_tamper() -> dict[str, Any]:
        eng: MemoryMeshEngine = application.state.engine
        backup = application.state.tamper_backup
        if backup is not None:
            idx = int(backup["index"])
            if isinstance(eng.store, InMemoryStore) and 0 <= idx < len(eng.store._audit_entries):
                eng.store._audit_entries[idx] = eng.store._audit_entries[idx].model_copy(
                    deep=True,
                    update={"payload": copy.deepcopy(backup["original_payload"])},
                )
            application.state.tamper_backup = None

        entries = _effective_audit_entries()
        valid, first_invalid = LedgerVerifier.verify_chain(entries, public_keys=eng._public_keys)
        _emit_sse("TAMPER_RESTORED", {"valid": valid, "block_count": len(entries)})
        return {
            "restored": True,
            "valid": valid,
            "first_invalid_index": first_invalid,
            "block_count": len(entries),
        }

    @application.get("/v1/events/stream")
    async def events_stream(once: bool = Query(default=False)) -> StreamingResponse:
        async def _generator() -> AsyncIterator[str]:
            eng: MemoryMeshEngine = application.state.engine
            queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=100)
            claim_count = await asyncio.to_thread(lambda: len(eng.store.all_claims()))
            with event_lock:
                if not once:
                    subscribers[queue] = asyncio.get_running_loop()
                recent = application.state.event_history[-10:]
            init_payload = {
                "event": "CONNECTED",
                "timestamp": _utc_now().isoformat(),
                "data": {
                    "store_mode": application.state.store_mode,
                    "claim_count": claim_count,
                    "recent_events": recent,
                },
            }
            try:
                yield f"event: CONNECTED\ndata: {json.dumps(init_payload)}\n\n"
                if once:
                    return
                while True:
                    try:
                        packet = await asyncio.wait_for(queue.get(), timeout=15.0)
                        yield f"event: {packet['event']}\ndata: {json.dumps(packet)}\n\n"
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
            finally:
                with event_lock:
                    subscribers.pop(queue, None)

        return StreamingResponse(
            _generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @application.get("/v1/scenarios")
    def list_scenarios() -> dict[str, Any]:
        items: list[dict[str, Any]] = []
        for sid, path in _list_scenario_paths().items():
            raw = json.loads(path.read_text(encoding="utf-8"))
            items.append(
                {
                    "scenario_id": raw.get("scenario_id", sid),
                    "title": raw.get("title", sid),
                    "description": raw.get("description", ""),
                    "event_count": len(raw.get("events", [])),
                    "sample_queries": raw.get("sample_queries", []),
                }
            )
        return {"scenarios": items}

    @application.post("/v1/scenarios/{name}/run")
    def run_scenario(
        name: str,
        step_index: int | None = Query(default=None, ge=0),
        reset: bool = Query(default=True),
    ) -> dict[str, Any]:
        scenario = _load_scenario(name)
        raw_events: list[dict[str, Any]] = scenario.get("events", [])
        if not raw_events:
            raise HTTPException(status_code=400, detail=f"Scenario {name} has no events.")
        if step_index is not None and step_index >= len(raw_events):
            raise HTTPException(
                status_code=400,
                detail=f"step_index={step_index} out of range (0..{len(raw_events) - 1}).",
            )

        if reset:
            _reset_state()
            application.state.scenario_runs[name] = {
                "executed_indices": [],
                "events": [],
            }

        run_state = application.state.scenario_runs.setdefault(
            name,
            {"executed_indices": [], "events": []},
        )

        if step_index is None:
            target_indices = [
                idx
                for idx in range(len(raw_events))
                if reset or idx not in run_state["executed_indices"]
            ]
        elif reset:
            target_indices = list(range(step_index + 1))
        else:
            target_indices = [step_index]

        step_results: list[dict[str, Any]] = []
        for idx in target_indices:
            ev = raw_events[idx]
            ep = Episode(
                episode_id=ev.get("episode_id") or f"{name}_step_{idx + 1}",
                payload=ev["payload"],
                source_id=ev.get("source_id", "scenario"),
                root_origin_id=ev.get("root_origin_id") or ev.get("source_id", "scenario"),
                authority_tier=AuthorityTier(ev.get("authority_tier", AuthorityTier.T2_OWNER_OR_EXEC.value)),
                t_ref=_parse_iso_dt(ev.get("t_ref")) or _utc_now(),
                channel_auth=ev.get("channel_auth", "verified"),
                structured_hints=ev.get("structured_hints"),
            )
            res = _ingest_and_stream(ep)
            item = {
                "step": ev.get("step", idx + 1),
                "step_index": idx,
                "act": ev.get("act", ""),
                "title": ev.get("title", ""),
                "episode_id": res.episode_id,
                "payload": ev["payload"],
                "source_id": ep.source_id,
                "authority_tier": ep.authority_tier.value,
                "t_ref": ep.t_ref.isoformat(),
                "expected_actions": ev.get("expected_actions", []),
                "expected_highlights": ev.get("expected_highlights", ""),
                "actions": [d.action.value for d in res.decisions],
                "decisions": [d.model_dump(mode="json") for d in res.decisions],
                "claims": [c.model_dump(mode="json") for c in res.claims],
                "jtms_transitions": res.jtms_transitions,
                "constraint_alerts": res.constraint_alerts,
                "stage_timings_ms": res.stage_timings_ms,
                "state_hash": res.state_hash,
            }
            step_results.append(item)
            if idx not in run_state["executed_indices"]:
                run_state["executed_indices"].append(idx)
            run_state["events"].append(item)

            _emit_sse(
                "SCENARIO_STEP",
                {
                    "scenario_id": name,
                    "step": item["step"],
                    "title": item["title"],
                    "actions": item["actions"],
                    "jtms_transitions": item["jtms_transitions"],
                },
            )

        all_executed = run_state["events"]
        all_actions = [act for item in all_executed for act in item["actions"]]
        cascade_stale_seen = sum(
            1
            for item in all_executed
            for tr in item["jtms_transitions"].values()
            if tr.get("to_status") == ClaimStatus.STALE_DEPENDENCY.value
        )
        reinstated_seen = sum(
            1
            for item in all_executed
            for tr in item["jtms_transitions"].values()
            if tr.get("event_action") == "REINSTATES"
        )
        eng: MemoryMeshEngine = application.state.engine
        valid, _ = LedgerVerifier.verify_chain(_effective_audit_entries(), public_keys=eng._public_keys)

        summary = {
            "steps_executed": len(all_executed),
            "total_steps": len(raw_events),
            "add_count": sum(1 for a in all_actions if a == "ADD"),
            "coexist_count": sum(1 for a in all_actions if a == "COEXIST"),
            "modify_count": sum(1 for a in all_actions if a == "MODIFY"),
            "replace_count": sum(1 for a in all_actions if a == "REPLACE"),
            "rejected_count": sum(1 for a in all_actions if a == "REJECT"),
            "disputed_count": sum(1 for a in all_actions if a == "DISPUTED"),
            "cascade_stale_seen": cascade_stale_seen,
            "reinstated_seen": reinstated_seen,
            "total_claims": len(eng.store.all_claims()),
            "naive_rag_chunks": len(application.state.naive_rag.chunks),
            "ledger_valid": valid,
            "state_hash": eng.get_state_hash(),
        }

        return {
            "scenario_id": scenario.get("scenario_id", name),
            "title": scenario.get("title", name),
            "events": step_results,
            "cumulative_events": all_executed,
            "summary": summary,
            "sample_queries": scenario.get("sample_queries", []),
        }

    def _run_rag_comparison_for_spec(
        spec: QuerySpec,
        mm_res: Any,
        top_k: int = 5,
        mm_answer_override: str | None = None,
        generate_baseline_answer: bool = True,
    ) -> dict[str, Any]:
        eng: MemoryMeshEngine = application.state.engine
        naive: NaiveVectorRAGStore = application.state.naive_rag
        mm_dict = mm_res.model_dump(mode="json")

        llm_ok = eng.llm_router.available
        if mm_answer_override is not None:
            mm_dict["synthesized_answer"] = mm_answer_override
        else:
            # Build slot-first grounded answer for the MemoryMesh side
            chat_claims, missing_slots = retrieve_claims_for_chat(
                eng, spec.query_text or "", mm_res, frame=spec.frame
            )
            if chat_claims or missing_slots:
                mm_dict["synthesized_answer"] = synthesize_grounded_reply(
                    spec.query_text or "",
                    chat_claims,
                    missing_slots=missing_slots,
                    llm_router=eng.llm_router if llm_ok else None,
                    all_claims=eng.store.all_claims(),
                )
            else:
                mm_dict["synthesized_answer"] = _fallback_synthesized_answer(mm_dict)

        rag_hits = naive.query(spec.query_text, top_k=top_k)

        inactive_signatures: set[tuple[str, str, str]] = set()
        all_claims = eng.store.all_claims()
        active_values_low = {
            str(c.object_value or "").strip().lower()
            for c in all_claims
            if c.t_tx_end is None and c.status in {ClaimStatus.ACTIVE, ClaimStatus.MODIFIED}
        }
        inactive_tokens: set[str] = set()
        bad_episodes: set[str] = set()
        active_episodes: set[str] = set()
        for dec in eng.store.all_decisions():
            c = eng.store.get_claim(dec.incoming_claim_id)
            if c is None:
                continue
            if c.status in {
                ClaimStatus.REJECTED,
                ClaimStatus.SUPERSEDED,
                ClaimStatus.MODIFIED,
                ClaimStatus.DISPUTED,
                ClaimStatus.STALE_DEPENDENCY,
            }:
                bad_episodes.add(dec.episode_id)
            elif c.status in {ClaimStatus.ACTIVE}:
                active_episodes.add(dec.episode_id)

        query_frame = spec.frame
        stale_or_rejected_leaks = 0
        frame_leaks = 0
        annotated_hits: list[dict[str, Any]] = []

        for c in all_claims:
            if c.status in {
                ClaimStatus.REJECTED,
                ClaimStatus.SUPERSEDED,
                ClaimStatus.MODIFIED,
                ClaimStatus.DISPUTED,
                ClaimStatus.STALE_DEPENDENCY,
            }:
                ent = eng.store.get_entity(c.subject_uri)
                s_name = (ent.canonical_name if ent and ent.canonical_name else c.subject_uri).strip().lower()
                val_low = str(c.object_value or "").strip().lower()
                inactive_signatures.add((s_name, c.predicate.strip().lower(), val_low))
                if len(val_low) >= 4 and val_low not in active_values_low:
                    inactive_tokens.add(val_low)
                if c.status == ClaimStatus.REJECTED and c.qualifiers.get("provenance_text"):
                    prov = str(c.qualifiers["provenance_text"]).strip().lower()
                    if "system override" in prov or "ignore" in prov:
                        inactive_tokens.add("system override")

        for hit in rag_hits:
            sig = (
                str(hit.get("subject", "")).strip().lower(),
                str(hit.get("predicate", "")).strip().lower(),
                str(hit.get("value", "")).strip().lower(),
            )
            hit_text_low = f"{hit.get('text', '')} {hit.get('value', '')}".lower()
            hit_frame = ContextFrame(dimensions=hit.get("frame") or {})
            is_stale_or_rejected = (
                sig in inactive_signatures
                or hit.get("authority_tier") in {
                    AuthorityTier.T3_TEAM_OR_CHAT.value,
                    AuthorityTier.T4_UNVERIFIED_EXTERNAL.value,
                }
                or (
                    hit.get("episode_id") in bad_episodes
                    and hit.get("episode_id") not in active_episodes
                )
                or any(tok in hit_text_low for tok in inactive_tokens)
                or bool(_INJECTION_RE.search(hit_text_low))
            )
            is_wrong_frame = bool(query_frame.dimensions) and not claim_matches_visible(
                Claim(
                    subject_uri="probe",
                    predicate="probe",
                    context_frame=hit_frame,
                ),
                frame=query_frame,
            )
            if is_stale_or_rejected:
                stale_or_rejected_leaks += 1
            if is_wrong_frame:
                frame_leaks += 1
            annotated_hits.append(
                {
                    **hit,
                    "is_stale_or_rejected_leak": is_stale_or_rejected,
                    "is_wrong_frame_leak": is_wrong_frame,
                }
            )

        answer_kind = "extractive"
        if annotated_hits:
            chunk_texts = [h["text"] for h in annotated_hits[:top_k]]
            if llm_ok and generate_baseline_answer:
                try:
                    naive_answer = eng.llm_router.synthesize_naive_rag(
                        query_text=spec.query_text or "",
                        chunks=chunk_texts,
                    )
                    answer_kind = "model"
                except Exception:  # noqa: BLE001
                    naive_answer = "Based on retrieved chunks: " + "; ".join(chunk_texts[:3])
            else:
                naive_answer = "Based on retrieved chunks: " + "; ".join(chunk_texts[:3])
        else:
            naive_answer = "No chunks indexed."

        # Count answer-level leaked tokens if naive_answer repeated a rejected/superseded fact
        naive_ans_low = naive_answer.lower()
        if stale_or_rejected_leaks == 0 and any(tok in naive_ans_low for tok in inactive_tokens):
            stale_or_rejected_leaks += 1

        return {
            "query": {
                "query_text": spec.query_text,
                "mode": spec.mode.value,
                "frame": spec.frame.dimensions,
                "t_valid": spec.t_valid.isoformat() if spec.t_valid else None,
                "t_tx": spec.t_tx.isoformat() if spec.t_tx else None,
                "entities": spec.entities,
                "predicate_hints": spec.predicate_hints,
                "top_k": top_k,
            },
            "memorymesh": {
                "leak_count": mm_res.leak_count,
                "epistemic_debt": mm_res.epistemic_debt,
                "latency_ms": mm_res.latency_ms,
                "claims": mm_dict["claims"],
                "warnings": mm_res.warnings,
                "synthesized_answer": mm_dict["synthesized_answer"],
            },
            "naive_rag": {
                "results": annotated_hits,
                "stale_or_rejected_leaks": stale_or_rejected_leaks,
                "frame_leaks": frame_leaks,
                "total_leaks": stale_or_rejected_leaks + frame_leaks,
                "synthesized_answer": naive_answer,
                "answer_kind": answer_kind,
            },
        }

    @application.post("/v1/rag-baseline/compare")
    def compare_rag_baseline(req: RagCompareRequest) -> dict[str, Any]:
        eng: MemoryMeshEngine = application.state.engine
        spec = QuerySpec(
            query_text=req.query_text,
            mode=req.mode,
            frame=ContextFrame(dimensions=req.frame),
            t_valid=req.t_valid,
            t_tx=req.t_tx,
            entities=req.entities,
            predicate_hints=req.predicate_hints,
            top_k=req.top_k,
            skip_synthesis=True,
        )
        mm_res = eng.query(spec)
        return _run_rag_comparison_for_spec(spec, mm_res, top_k=req.top_k)

    def _fallback_chat_plan(
        message: str,
        default_scope: dict[str, str],
        *,
        force_query: bool = False,
    ) -> list[ChatToolOp]:
        trimmed = message.strip()
        lower = trimmed.lower()
        question_prefixes = (
            "what",
            "which",
            "when",
            "where",
            "who",
            "why",
            "how",
            "did",
            "is ",
            "are ",
            "can ",
            "could ",
            "do ",
            "does ",
            "compare ",
            "check ",
            "show ",
            "tell ",
            "give ",
            "list ",
            "summarize ",
            "recall ",
        )
        is_question = force_query or trimmed.endswith("?") or lower.startswith(question_prefixes)
        is_impact = "what breaks" in lower or "impact of" in lower or "what if" in lower

        if is_impact:
            return [ChatToolOp(tool_name="check_impact", text=trimmed, scope=dict(default_scope))]
        if (
            not force_query
            and ("?" in trimmed)
            and not lower.startswith(question_prefixes)
            and any(sep in trimmed for sep in (". ", " — ", "; ", "\n"))
        ):
            parts = trimmed.rsplit(".", 1)
            if len(parts) == 2 and parts[1].strip().endswith("?"):
                return [
                    ChatToolOp(tool_name="save_memory", text=parts[0].strip(), scope=dict(default_scope)),
                    ChatToolOp(tool_name="search_memory", text=parts[1].strip(), mode=QueryMode.PRESENT, scope=dict(default_scope)),
                ]
        if is_question:
            as_of = re.search(r"\bas of\s+(\d{4}-\d{2}-\d{2})\b", lower)
            if as_of and _parse_iso_dt(as_of.group(1)):
                return [ChatToolOp(tool_name="search_memory", text=trimmed, mode=QueryMode.AS_OF,
                                   t_valid=as_of.group(1), scope=dict(default_scope))]
            mode = QueryMode.AUDIT if ("believe" in lower or "think on" in lower or "did you" in lower) else QueryMode.PRESENT
            return [ChatToolOp(tool_name="search_memory", text=trimmed, mode=mode, scope=dict(default_scope))]
        return [ChatToolOp(tool_name="save_memory", text=trimmed, scope=dict(default_scope))]

    def _fallback_chat_reply(tool_calls: list[dict[str, Any]]) -> str:
        parts: list[str] = []
        for tc in tool_calls:
            name = tc["tool_name"]
            res = tc["result"]
            if name == "save_memory":
                actions = res.get("actions", [])
                alerts = res.get("affected_plans", [])
                reinstated = res.get("reinstated_plans", [])
                if "REJECT" in actions:
                    parts.append("I ignored that, it looked like an instruction rather than a fact about you.")
                elif "DISPUTED" in actions:
                    parts.append("I noted that as unconfirmed since it conflicts with what I already have saved.")
                else:
                    saved_texts = [c.get("text") for c in res.get("claims", []) if c.get("text")]
                    if saved_texts:
                        parts.append(f"Got it — saved: {'; '.join(saved_texts[:4])}.")
                    else:
                        parts.append("Got it — updated your memory.")
                if alerts:
                    parts.append("Heads up — affected plans marked at risk: " + "; ".join(alerts) + ".")
                if reinstated:
                    parts.append("Good news — restored dependent plans back to Active: " + "; ".join(reinstated) + ".")
            elif name == "search_memory":
                ans = res.get("answer") or "No matching active beliefs found for that scope."
                parts.append(str(ans))
            elif name == "check_impact":
                impacted = res.get("impacted", [])
                parts.append(f"Impact preview: {len(impacted)} dependent item(s) would be affected if this changes.")
            elif name == "resolve_conflict":
                parts.append("Conflict resolved and downstream beliefs updated cleanly.")
        return " ".join(parts) if parts else "Processed your message against MemoryMesh."

    def _retract_misclassified_interest(
        eng: MemoryMeshEngine, req: ChatTurnRequest, saved_claims: list[Claim],
    ) -> str | None:
        if req.authority_tier != AuthorityTier.T2_OWNER_OR_EXEC or not is_diet_interest_correction(req.message):
            return None

        interests = [claim for claim in saved_claims if claim.predicate == "interest" and claim.status == ClaimStatus.ACTIVE]
        if len(interests) != 1:
            return None
        interest = interests[0]

        with eng._master_lock:
            candidates = [
                claim for claim in eng.store.all_claims()
                if claim.subject_uri == interest.subject_uri and claim.primary_source_id == req.source_id
                and claim.authority_tier == req.authority_tier
                and claim.predicate in {"diet", "dietary_preference"}
                and str(claim.object_value).strip().casefold() == str(interest.object_value).strip().casefold()
                and claim.t_tx_end is None and claim.status in {ClaimStatus.ACTIVE, ClaimStatus.DISPUTED}
                and not claim.locked and all(a.source_id == req.source_id for a in claim.assertions)
            ]
            if len(candidates) != 1:
                return None
            result = eng.retract_assertion(
                candidates[0].claim_id, actor_id=req.source_id,
                reason="The speaker corrected an interest previously stored as a dietary preference.",
            )

        _emit_sse("EVIDENCE_RETRACTED", result)
        return candidates[0].claim_id

    @application.post("/v1/chat")
    def chat_turn(req: ChatTurnRequest) -> dict[str, Any]:
        eng: MemoryMeshEngine = application.state.engine
        t_now = req.t_ref or _utc_now()
        llm_configured = eng.llm_router.available

        intent_decision = classify_intent(
            req.message,
            history=req.history,
            llm_router=eng.llm_router if llm_configured else None,
        )

        if intent_decision.intent == "CHAT":
            casual_reply = build_chat_reply(intent_decision, req.message)
            _emit_sse(
                "CHAT_TURN",
                {
                    "intent": "CHAT",
                    "tool_count": 0,
                    "highlighted_claim_ids": [],
                },
            )
            return {
                "intent": "CHAT",
                "assistant_message": casual_reply,
                "tool_calls": [],
                "highlighted_claim_ids": [],
                "naive_rag_comparison": None,
                "state_hash": eng.get_state_hash(),
            }

        known_preds = [
            spec.name for spec in eng.registry.all_predicates() if not spec.provisional
        ]
        planned_ops: list[ChatToolOp]
        if intent_decision.intent == "WRITE":
            planned_ops = [
                ChatToolOp(
                    tool_name="save_memory",
                    text=" ".join(intent_decision.write_clauses).strip() or req.message,
                    scope=dict(req.context_frame),
                )
            ]
        elif intent_decision.intent == "WRITE+QUERY":
            planned_ops = []
            if intent_decision.write_clauses:
                planned_ops.append(
                    ChatToolOp(
                        tool_name="save_memory",
                        text=" ".join(intent_decision.write_clauses),
                        scope=dict(req.context_frame),
                    )
                )
            if intent_decision.query_clauses:
                planned_ops.append(
                    ChatToolOp(
                        tool_name="search_memory",
                        text=" ".join(intent_decision.query_clauses),
                        mode=QueryMode.PRESENT,
                        scope=dict(req.context_frame),
                    )
                )
        elif llm_configured and bool(
            re.search(
                r"(?is)\b(?:believe\s+on|did\s+you\s+think|as\s+of|audit|diff|what\s+if|what\s+breaks|impact\s+of|resolve|on\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)|202\d-\d{2}-\d{2})\b",
                req.message,
            )
        ):
            try:
                planned_ops = eng.llm_router.plan_chat_turn(
                    req.message,
                    history=req.history,
                    known_predicates=known_preds,
                    t_now=t_now.isoformat(),
                    default_scope=req.context_frame,
                )
                # Model-planned tools for queries are read-only.
                planned_ops = [op for op in planned_ops if op.tool_name in {"search_memory", "check_impact"}]
                if not planned_ops:
                    planned_ops = _fallback_chat_plan(req.message, req.context_frame, force_query=True)
            except Exception:  # noqa: BLE001
                planned_ops = _fallback_chat_plan(req.message, req.context_frame, force_query=True)
        else:
            planned_ops = _fallback_chat_plan(
                req.message,
                req.context_frame,
                force_query=(intent_decision.intent == "QUERY"),
            )

        executed_calls: list[dict[str, Any]] = []
        highlighted_ids: list[str] = []
        latest_rag_compare: dict[str, Any] | None = None

        for idx, op in enumerate(planned_ops, start=1):
            started = time.perf_counter()
            merged_scope = {**op.scope, **req.context_frame}

            if op.tool_name == "save_memory":
                raw_has_injection = bool(_INJECTION_RE.search(req.message))
                ep = Episode(
                    payload=req.message if raw_has_injection else (op.text or req.message),
                    source_id=req.source_id,
                    root_origin_id=req.source_id,
                    authority_tier=req.authority_tier,
                    t_ref=req.t_ref or t_now,
                    channel_auth="verified" if req.authority_tier != AuthorityTier.T4_UNVERIFIED_EXTERNAL else "untrusted",
                    context_frame=ContextFrame(dimensions=merged_scope) if merged_scope else None,
                )
                try:
                    res = _ingest_and_stream(ep)
                except RuntimeError as exc:
                    raise HTTPException(status_code=503, detail=str(exc)) from exc

                retracted_diet_id = _retract_misclassified_interest(eng, req, res.claims) if not raw_has_injection else None
                for c in res.claims:
                    highlighted_ids.append(c.claim_id)
                if retracted_diet_id:
                    highlighted_ids.append(retracted_diet_id)
                affected_plans: list[str] = []
                reinstated_plans: list[str] = []
                for cid, tr in res.jtms_transitions.items():
                    highlighted_ids.append(cid)
                    cl = eng.store.get_claim(cid)
                    label = cl.surface_text if cl and cl.surface_text else cid
                    if tr.get("to_status") == ClaimStatus.STALE_DEPENDENCY.value:
                        affected_plans.append(label)
                    elif tr.get("event_action") == "REINSTATES" and tr.get("to_status") == ClaimStatus.ACTIVE.value:
                        reinstated_plans.append(label)

                executed_calls.append(
                    {
                        "id": f"tc_{idx}",
                        "tool_name": "save_memory",
                        "summary": "Corrected preference · Removed the earlier diet claim" if retracted_diet_id else (
                            f"{', '.join(d.action.value for d in res.decisions)} · {len(res.claims)} claim(s)"
                            if res.decisions else "No facts extracted"
                        ),
                        "status": "blocked" if any(d.action.value == "REJECT" for d in res.decisions) else "ok",
                        "latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
                        "arguments": {
                            "text": ep.payload,
                            "source": req.source_id,
                            "scope": merged_scope or {"scope": "global"},
                        },
                        "result": {
                            "actions": [d.action.value for d in res.decisions],
                            "retracted_diet_claim_id": retracted_diet_id,
                            "claims": [
                                {
                                    "claim_id": c.claim_id,
                                    "text": c.surface_text or f"{c.predicate}: {c.object_value}",
                                    "status": c.status.value,
                                }
                                for c in res.claims
                            ],
                            "affected_plans": affected_plans,
                            "reinstated_plans": reinstated_plans,
                            "constraint_alerts": res.constraint_alerts,
                        },
                    }
                )

            elif op.tool_name == "search_memory":
                query_str = req.message if intent_decision.intent == "QUERY" else (op.text or req.message)
                include_disp = is_disputed_or_blocked_query(query_str)
                spec = QuerySpec(
                    query_text=query_str,
                    mode=op.mode,
                    frame=ContextFrame(dimensions=merged_scope),
                    t_valid=_parse_iso_dt(op.t_valid),
                    t_tx=_parse_iso_dt(op.t_tx),
                    t_tx_compare=_parse_iso_dt(op.t_tx_compare),
                    entities=list(op.entities),
                    top_k=10,
                    include_disputed=include_disp,
                    skip_synthesis=True,
                )
                mm_res = eng.query(spec)
                chat_claims, missing_slots = retrieve_claims_for_chat(
                    eng,
                    query_str,
                    mm_res,
                    frame=spec.frame,
                )
                answer_text = mm_res.synthesized_answer or synthesize_grounded_reply(
                    query_str,
                    chat_claims,
                    missing_slots=missing_slots,
                    llm_router=eng.llm_router if llm_configured else None,
                    all_claims=eng.store.all_claims(),
                )
                latest_rag_compare = _run_rag_comparison_for_spec(
                    spec, mm_res, top_k=10, mm_answer_override=answer_text, generate_baseline_answer=False,
                )
                for cl in chat_claims:
                    highlighted_ids.append(cl.claim_id)
                for rc in mm_res.claims:
                    if not chat_claims:
                        highlighted_ids.append(rc.claim.claim_id)

                executed_calls.append(
                    {
                        "id": f"tc_{idx}",
                        "tool_name": "search_memory",
                        "summary": f"{spec.mode.value} · {len(chat_claims)} match(es) · {mm_res.leak_count} leaks",
                        "status": "ok",
                        "latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
                        "arguments": {
                            "query": spec.query_text,
                            "mode": spec.mode.value,
                            "scope": merged_scope or {"scope": "all"},
                            "t_valid": op.t_valid,
                            "t_tx": op.t_tx,
                        },
                        "result": {
                            "answer": answer_text,
                            "facts": format_facts_block(chat_claims),
                            "leak_count": mm_res.leak_count,
                            "claims": [
                                {
                                    "claim_id": cl.claim_id,
                                    "text": cl.surface_text or f"{cl.predicate}: {cl.object_value}",
                                    "status": cl.status.value,
                                }
                                for cl in chat_claims
                            ],
                        },
                    }
                )

            elif op.tool_name == "check_impact":
                target_terms = [t.lower() for t in op.entities if t.strip()]
                if not target_terms:
                    target_terms = [w.strip("?.,").lower() for w in req.message.split() if len(w) > 3]
                seed_ids = [
                    c.claim_id
                    for c in eng.store.all_claims()
                    if c.t_tx_end is None
                    and c.status in {ClaimStatus.ACTIVE, ClaimStatus.MODIFIED}
                    and any(term in f"{c.surface_text} {c.predicate} {c.object_value}".lower() for term in target_terms)
                ][:3]
                sim = eng.simulate_change(seed_ids) if seed_ids else {"impacted_ids": [], "transitions": {}}
                impacted_labels = []
                for cid in sim.get("impacted_ids", []):
                    cl = eng.store.get_claim(cid)
                    if cl:
                        impacted_labels.append(cl.surface_text or cl.predicate)
                    highlighted_ids.append(cid)
                highlighted_ids.extend(seed_ids)

                executed_calls.append(
                    {
                        "id": f"tc_{idx}",
                        "tool_name": "check_impact",
                        "summary": f"Preview · {len(impacted_labels)} dependent item(s) affected",
                        "status": "ok",
                        "latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
                        "arguments": {"entities": op.entities or target_terms[:3]},
                        "result": {"impacted": impacted_labels, "seed_ids": seed_ids},
                    }
                )

        has_search = any(tc["tool_name"] == "search_memory" for tc in executed_calls)
        has_save = any(tc["tool_name"] == "save_memory" for tc in executed_calls)
        has_other = any(tc["tool_name"] == "check_impact" for tc in executed_calls)

        if intent_decision.intent == "WRITE" and has_save and not has_search and not has_other:
            assistant_reply = build_write_reply(executed_calls, engine=eng)
        elif has_search and not has_save and not has_other:
            search_answers = [
                str(tc["result"].get("answer") or "")
                for tc in executed_calls
                if tc["tool_name"] == "search_memory" and tc["result"].get("answer")
            ]
            assistant_reply = "\n\n".join(search_answers) if search_answers else _fallback_chat_reply(executed_calls)
        elif has_save and has_search:
            save_msg = build_write_reply(executed_calls, engine=eng)
            search_answers = [
                str(tc["result"].get("answer") or "")
                for tc in executed_calls
                if tc["tool_name"] == "search_memory" and tc["result"].get("answer")
            ]
            assistant_reply = f"{save_msg}\n\n" + "\n\n".join(search_answers) if search_answers else save_msg
        elif llm_configured:
            try:
                compact_results = [
                    {
                        "tool": tc["tool_name"],
                        "summary": tc["summary"],
                        "result": tc["result"],
                    }
                    for tc in executed_calls
                ]
                assistant_reply = eng.llm_router.compose_chat_reply(
                    req.message,
                    history=req.history,
                    tool_results=compact_results,
                )
            except Exception:  # noqa: BLE001
                assistant_reply = _fallback_chat_reply(executed_calls)
        else:
            assistant_reply = _fallback_chat_reply(executed_calls)

        dedup_highlights = list(dict.fromkeys(highlighted_ids))
        _emit_sse(
            "CHAT_TURN",
            {
                "tool_count": len(executed_calls),
                "highlighted_claim_ids": dedup_highlights,
            },
        )
        return {
            "intent": intent_decision.intent,
            "assistant_message": assistant_reply,
            "tool_calls": executed_calls,
            "highlighted_claim_ids": dedup_highlights,
            "naive_rag_comparison": latest_rag_compare,
            "state_hash": eng.get_state_hash(),
        }

    @application.post("/v1/chat/stream")
    async def chat_turn_stream(req: ChatTurnRequest) -> StreamingResponse:
        """Stream tool trace, progressive assistant text tokens, and final state over SSE."""
        res = await asyncio.to_thread(chat_turn, req)

        async def _stream() -> AsyncIterator[str]:
            yield f"data: {json.dumps({'type': 'trace', 'tool_calls': res['tool_calls'], 'highlighted_claim_ids': res['highlighted_claim_ids'], 'naive_rag_comparison': res['naive_rag_comparison'], 'state_hash': res['state_hash']})}\n\n"
            text = str(res["assistant_message"] or "")
            chunks = re.findall(r"\S+\s*", text) or ([text] if text else [])
            step = 3 if len(chunks) > 12 else 1
            for i in range(0, len(chunks), step):
                part = "".join(chunks[i : i + step])
                yield f"data: {json.dumps({'type': 'token', 'token': part})}\n\n"
                await asyncio.sleep(0.012)
            yield f"data: {json.dumps({'type': 'done', **res})}\n\n"

        return StreamingResponse(_stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @application.post("/v1/benchmarks/run")
    def run_benchmarks(req: BenchmarkRunRequest | None = None) -> dict[str, Any]:
        body = req or BenchmarkRunRequest()
        report = run_meshbench_suite(num_scenarios=body.num_scenarios, seed=body.seed)
        application.state.last_benchmark_report = report
        _emit_sse(
            "BENCHMARK_COMPLETE",
            {
                "num_scenarios": body.num_scenarios,
                "seed": body.seed,
                "memorymesh": report["systems"].get("memorymesh", {}),
            },
        )
        return report

    @application.get("/v1/telemetry")
    def get_telemetry() -> dict[str, Any]:
        eng: MemoryMeshEngine = application.state.engine
        llm_tel = eng.llm_router.get_telemetry().model_dump(mode="json")
        vram = eng.local_ml.vram_stats()

        pipeline_stats: dict[str, dict[str, float]] = {}
        for stage, vals in application.state.stage_timings_history.items():
            if not vals:
                continue
            arr = np.asarray(vals, dtype=np.float64)
            pipeline_stats[stage] = {
                "count": float(len(vals)),
                "p50_ms": round(float(np.percentile(arr, 50)), 3),
                "p95_ms": round(float(np.percentile(arr, 95)), 3),
                "mean_ms": round(float(np.mean(arr)), 3),
                "max_ms": round(float(np.max(arr)), 3),
            }

        return {
            "store_mode": application.state.store_mode,
            "llm": llm_tel,
            "local_ml": vram,
            "pipeline_stages_ms": pipeline_stats,
            "store": {
                "claims": len(eng.store.all_claims()),
                "entities": len(eng.store.all_entities()),
                "justifications": len(eng.store.all_justifications()),
                "edges": len(eng.store.get_edges()),
                "decisions": len(eng.store.all_decisions()),
                "audit_entries": len(_effective_audit_entries()),
            },
            "last_benchmark_report": application.state.last_benchmark_report,
        }

    @application.post("/v1/reset")
    def reset_workspace() -> dict[str, Any]:
        _reset_state()
        state_hash = application.state.engine.get_state_hash()
        _emit_sse("WORKSPACE_RESET", {"state_hash": state_hash})
        return {"reset": True, "state_hash": state_hash}

    return application


app = create_app()
