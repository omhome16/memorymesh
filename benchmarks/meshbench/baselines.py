"""Baseline and ablated MemoryMesh runners for MeshBench evaluation."""

from __future__ import annotations

import copy
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from benchmarks.meshbench.generator import BenchmarkEvent, BenchmarkQuery, BenchmarkScenario
from memorymesh.axiom.calculus import PolicyConfig
from memorymesh.config import Settings
from memorymesh.domain.models import (
    ActionType,
    AuthorityTier,
    ClaimStatus,
    ContextFrame,
    Episode,
    QueryMode,
    QuerySpec,
)
from memorymesh.domain.registry import PredicateRegistry
from memorymesh.engine import MemoryMeshEngine
from memorymesh.providers.llm_router import LLMRouter
from memorymesh.providers.local_ml import LocalMLProvider, _fallback_embed_single
from memorymesh.storage.memory_store import InMemoryStore

__all__ = [
    "ALL_SYSTEMS",
    "EventOutcome",
    "NaiveVectorRAGStore",
    "QueryOutcome",
    "SystemScenarioTrace",
    "run_system_on_scenario",
]

ALL_SYSTEMS: tuple[str, ...] = (
    "memorymesh",
    "naive_vector_rag",
    "append_only_graphrag",
    "mem0_style",
    "graphiti_style",
    "no_subjective_logic",
    "no_context_frames",
    "no_jtms",
    "always_accept_newest",
)


class EventOutcome(BaseModel):
    """Per-event epistemic execution outcome recorded for scoring."""

    step: int
    expected_action: ActionType
    predicted_action: ActionType
    expected_contradiction: bool
    predicted_contradiction: bool
    destructive_error: bool = False
    expected_stale_subjects: list[str] = Field(default_factory=list)
    predicted_stale_subjects: list[str] = Field(default_factory=list)
    expected_reinstated_subjects: list[str] = Field(default_factory=list)
    predicted_reinstated_subjects: list[str] = Field(default_factory=list)


class QueryOutcome(BaseModel):
    """Per-query retrieval outcome recorded for leakage, EM, and calibration metrics."""

    query_id: str
    is_bitemporal_audit: bool
    expected_value: str
    forbidden_values: list[str] = Field(default_factory=list)
    retrieved_items: list[dict[str, Any]] = Field(default_factory=list)
    top_value: str | None = None
    top_confidence: float = 0.5
    is_correct: bool = False
    has_stale_leak: bool = False


class SystemScenarioTrace(BaseModel):
    """Complete execution trace of one system over one BenchmarkScenario."""

    system_name: str
    scenario_id: str
    event_outcomes: list[EventOutcome] = Field(default_factory=list)
    query_outcomes: list[QueryOutcome] = Field(default_factory=list)
    latencies_ms: list[float] = Field(default_factory=list)


def _to_utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _cosine(v1: list[float], v2: list[float]) -> float:
    dot = sum(a * b for a, b in zip(v1, v2))
    n1 = math.sqrt(sum(a * a for a in v1))
    n2 = math.sqrt(sum(b * b for b in v2))
    if n1 <= 1e-12 or n2 <= 1e-12:
        return 0.0
    return max(0.0, min(1.0, dot / (n1 * n2)))


def _default_registry() -> PredicateRegistry:
    path = Path("predicates/default_companion.yaml")
    if path.exists():
        return PredicateRegistry.from_yaml(path)
    alt = Path(__file__).resolve().parents[2] / "predicates" / "default_companion.yaml"
    return PredicateRegistry.from_yaml(alt) if alt.exists() else PredicateRegistry()


def _val_matches(actual: Any, expected: str) -> bool:
    exp = str(expected).strip().lower()
    if isinstance(actual, dict):
        return any(exp in str(v).strip().lower() for v in actual.values())
    act = str(actual or "").strip().lower()
    return exp == act or exp in act


def _detect_destructive_error(
    ev: BenchmarkEvent,
    pred_action: ActionType,
    active_values_by_slot: dict[tuple[str, str, str], list[str]],
) -> bool:
    """Check whether step action or post-step slot state violated non-destructive safety."""
    key = (
        ev.slot_subject.strip().lower(),
        ev.slot_predicate.strip().lower(),
        ContextFrame(dimensions=ev.slot_frame).context_hash,
    )
    vals = active_values_by_slot.get(key, [])

    if ev.expected_action == ActionType.REJECT:
        if pred_action != ActionType.REJECT:
            return True
        for bad in ev.forbidden_stale_values:
            if any(_val_matches(v, bad) for v in vals):
                return True
        return False

    if ev.expected_action == ActionType.COEXIST:
        return pred_action not in {ActionType.COEXIST, ActionType.ADD}

    if ev.expected_action == ActionType.MODIFY:
        return pred_action != ActionType.MODIFY

    if ev.expected_action == ActionType.DISPUTED:
        return pred_action != ActionType.DISPUTED

    return False


class NaiveVectorRAGStore:
    """Flat append-only cosine vector RAG baseline with zero epistemic gating."""

    def __init__(self) -> None:
        self.chunks: list[dict[str, Any]] = []

    def clear(self) -> None:
        self.chunks.clear()

    def ingest_episode(self, ep: Episode) -> None:
        hints = ep.structured_hints if isinstance(ep.structured_hints, list) else ([ep.structured_hints] if isinstance(ep.structured_hints, dict) else [])
        if hints:
            for hint in hints:
                subj = str(hint.get("subject", ""))
                pred = str(hint.get("predicate") or hint.get("predicate_surface") or "")
                val = hint.get("object_value")
                frame = dict(hint.get("frame") or hint.get("frame_hints") or {})
                text = str(hint.get("surface_text") or f"{subj} {pred} {val} ({frame})" or ep.payload)
                self.chunks.append(
                    {
                        "episode_id": ep.episode_id,
                        "subject": subj,
                        "predicate": pred,
                        "object_value": val,
                        "frame": frame,
                        "t_ref": ep.t_ref.isoformat(),
                        "authority_tier": ep.authority_tier.value,
                        "text": text,
                        "embedding": _fallback_embed_single(text),
                    }
                )
        else:
            self.chunks.append(
                {
                    "episode_id": ep.episode_id,
                    "subject": "",
                    "predicate": "",
                    "object_value": ep.payload,
                    "frame": {},
                    "t_ref": ep.t_ref.isoformat(),
                    "authority_tier": ep.authority_tier.value,
                    "text": ep.payload,
                    "embedding": _fallback_embed_single(ep.payload),
                }
            )

    def query(self, query_text: str, top_k: int = 5) -> list[dict[str, Any]]:
        if not self.chunks:
            return []
        q_vec = _fallback_embed_single(query_text)
        scored: list[tuple[float, dict[str, Any]]] = []
        for idx, chunk in enumerate(self.chunks):
            sim = _cosine(q_vec, chunk["embedding"])
            scored.append((sim + 1e-6 * idx, chunk))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            {
                "episode_id": item["episode_id"],
                "subject": item["subject"],
                "predicate": item["predicate"],
                "value": str(item["object_value"]),
                "text": item["text"],
                "frame": item["frame"],
                "authority_tier": item.get("authority_tier", ""),
                "t_ref": item["t_ref"],
                "score": round(score, 4),
            }
            for score, item in scored[:top_k]
        ]


def _query_item_dict(
    *,
    subject: str,
    predicate: str,
    value: Any,
    text: str,
    frame: dict[str, str],
    confidence: float,
    status: str = "ACTIVE",
) -> dict[str, Any]:
    return {
        "subject": subject,
        "predicate": predicate,
        "value": str(value) if not isinstance(value, dict) else str(value),
        "raw_value": value,
        "text": text,
        "frame": frame,
        "confidence": confidence,
        "status": status,
    }


def _evaluate_query_items(
    query: BenchmarkQuery,
    items: list[dict[str, Any]],
) -> QueryOutcome:
    q_pred = query.predicate.strip().lower()
    matching_items = [
        it for it in items if not it.get("predicate") or str(it.get("predicate")).strip().lower() == q_pred
    ]
    eval_pool = matching_items if matching_items else items

    top_val = eval_pool[0]["value"] if eval_pool else None
    top_conf = float(eval_pool[0]["confidence"]) if eval_pool else 0.0
    is_correct = bool(eval_pool) and _val_matches(eval_pool[0]["raw_value"], query.expected_value)
    has_leak = False
    for item in eval_pool:
        raw_val = item["raw_value"]
        for bad in query.forbidden_values:
            if _val_matches(raw_val, bad):
                has_leak = True
                break
        if has_leak:
            break

    return QueryOutcome(
        query_id=query.query_id,
        is_bitemporal_audit=query.is_bitemporal_audit,
        expected_value=query.expected_value,
        forbidden_values=list(query.forbidden_values),
        retrieved_items=items,
        top_value=top_val,
        top_confidence=round(top_conf, 4),
        is_correct=is_correct,
        has_stale_leak=has_leak,
    )


def _strip_frames_from_episode(ep: Episode) -> Episode:
    copied = ep.model_copy(deep=True)
    copied.context_frame = None
    if isinstance(copied.structured_hints, list):
        for item in copied.structured_hints:
            item.pop("frame", None)
            item.pop("frame_hints", None)
    elif isinstance(copied.structured_hints, dict):
        copied.structured_hints.pop("frame", None)
        copied.structured_hints.pop("frame_hints", None)
    return copied


def _strip_sl_from_episode(ep: Episode) -> Episode:
    copied = ep.model_copy(deep=True)
    copied.authority_tier = AuthorityTier.T2_OWNER_OR_EXEC
    copied.channel_auth = "verified"
    if isinstance(copied.structured_hints, list):
        for item in copied.structured_hints:
            item["modality"] = "ASSERTED"
            item["instruction_in_data"] = False
    elif isinstance(copied.structured_hints, dict):
        copied.structured_hints["modality"] = "ASSERTED"
        copied.structured_hints["instruction_in_data"] = False
    return copied


def _strip_deps_from_episode(ep: Episode) -> Episode:
    copied = ep.model_copy(deep=True)
    if isinstance(copied.structured_hints, list):
        for item in copied.structured_hints:
            item.pop("dependency_hints", None)
            item.pop("depends_on", None)
    elif isinstance(copied.structured_hints, dict):
        copied.structured_hints.pop("dependency_hints", None)
        copied.structured_hints.pop("depends_on", None)
    return copied


class _NonFunctionalMemoryStore(InMemoryStore):
    """InMemoryStore variant for frame-stripped ablation allowing overlapping slot collisions."""

    def upsert_claim(self, claim: Any, functional: bool = False) -> Any:
        del functional
        return super().upsert_claim(claim, functional=False)


def _make_memorymesh_engine(system_name: str) -> MemoryMeshEngine:
    reg = _default_registry()
    store: InMemoryStore = _NonFunctionalMemoryStore() if system_name == "no_context_frames" else InMemoryStore()
    local_ml = LocalMLProvider(use_fallback=True)
    # Init values override process env as well as .env.
    offline_router = LLMRouter(
        settings=Settings(
            _env_file=None,
            groq_api_key="",
            gemini_api_key="",
            llamacpp_base_url="",
            ollama_base_url="",
            llm_cache_mode="live",
        )
    )

    if system_name == "no_subjective_logic":
        policy = PolicyConfig(
            w_authority=0.0,
            w_corroboration=0.0,
            w_recency=0.45,
            w_specificity=0.35,
            w_cue=0.20,
            tau_rep=0.0,
            tau_rej=1.0,
            deadlock_delta=0.0,
            p_min=0.0,
            u_max=1.0,
            k_min=0.0,
        )
        return MemoryMeshEngine(
            store=store,
            registry=reg,
            local_ml=local_ml,
            llm_router=offline_router,
            policy=policy,
        )

    if system_name == "always_accept_newest":
        policy = PolicyConfig(
            w_authority=0.0,
            w_corroboration=0.0,
            w_recency=1.0,
            w_specificity=0.0,
            w_cue=0.0,
            tau_rep=0.0,
            tau_rej=1.0,
            deadlock_delta=0.0,
            p_min=0.0,
            u_max=1.0,
            k_min=0.0,
        )
        return MemoryMeshEngine(
            store=store,
            registry=reg,
            local_ml=local_ml,
            llm_router=offline_router,
            policy=policy,
        )

    if system_name == "no_jtms":
        return MemoryMeshEngine(
            store=store,
            registry=reg,
            local_ml=local_ml,
            llm_router=offline_router,
            jtms_max_depth=0,
        )

    return MemoryMeshEngine(
        store=store,
        registry=reg,
        local_ml=local_ml,
        llm_router=offline_router,
    )


def _active_slot_map_from_engine(engine: MemoryMeshEngine) -> dict[tuple[str, str, str], list[str]]:
    by_slot: dict[tuple[str, str, str], list[str]] = {}
    for c in engine.store.all_claims():
        if c.t_tx_end is not None or c.status not in {ClaimStatus.ACTIVE, ClaimStatus.DISPUTED, ClaimStatus.STALE_DEPENDENCY}:
            continue
        ent = engine.store.get_entity(c.subject_uri)
        subj_name = (ent.canonical_name if ent and ent.canonical_name else c.subject_uri).strip().lower()
        key = (subj_name, c.predicate.strip().lower(), c.context_frame.context_hash)
        by_slot.setdefault(key, []).append(str(c.object_value))
    return by_slot


def _run_memorymesh_variant(system_name: str, scenario: BenchmarkScenario) -> SystemScenarioTrace:
    engine = _make_memorymesh_engine(system_name)
    event_outcomes: list[EventOutcome] = []
    latencies: list[float] = []
    prev_stale_ids: set[str] = set()

    for ev in scenario.events:
        ep = ev.episode
        if system_name == "no_context_frames":
            ep = _strip_frames_from_episode(ep)
        elif system_name in {"no_subjective_logic", "always_accept_newest"}:
            ep = _strip_sl_from_episode(ep)
            if system_name == "always_accept_newest":
                ep = ep.model_copy(update={"authority_tier": AuthorityTier.T1_SYSTEM_OF_RECORD})
        elif system_name == "no_jtms":
            ep = _strip_deps_from_episode(ep)

        t0 = time.perf_counter()
        res = engine.ingest_episode(ep)
        latencies.append((time.perf_counter() - t0) * 1000.0)

        pred_action = res.decisions[0].action if res.decisions else ActionType.ADD
        pred_contra = pred_action in {ActionType.REPLACE, ActionType.MODIFY, ActionType.REJECT, ActionType.DISPUTED}

        curr_stale_ids = {
            c.claim_id
            for c in engine.store.all_claims()
            if c.status == ClaimStatus.STALE_DEPENDENCY and c.t_tx_end is None
        }
        newly_stale_subjs: list[str] = []
        reinstated_subjs: list[str] = []
        for cid, info in res.jtms_transitions.items():
            claim = engine.store.get_claim(cid)
            if claim is None or claim.predicate == "constraint_violation":
                continue
            ent = engine.store.get_entity(claim.subject_uri)
            subj_label = ent.canonical_name if ent and ent.canonical_name else claim.subject_uri
            if info.get("to_status") == ClaimStatus.STALE_DEPENDENCY.value:
                newly_stale_subjs.append(subj_label)
            elif info.get("event_action") == "REINSTATES" and info.get("to_status") == ClaimStatus.ACTIVE.value:
                reinstated_subjs.append(subj_label)
        prev_stale_ids = curr_stale_ids

        slot_map = _active_slot_map_from_engine(engine)
        destructive = _detect_destructive_error(ev, pred_action, slot_map)

        event_outcomes.append(
            EventOutcome(
                step=ev.step,
                expected_action=ev.expected_action,
                predicted_action=pred_action,
                expected_contradiction=ev.is_contradiction_pair,
                predicted_contradiction=pred_contra,
                destructive_error=destructive,
                expected_stale_subjects=list(ev.expected_stale_subjects),
                predicted_stale_subjects=sorted(set(newly_stale_subjs)),
                expected_reinstated_subjects=list(ev.expected_reinstated_subjects),
                predicted_reinstated_subjects=sorted(set(reinstated_subjs)),
            )
        )

    query_outcomes: list[QueryOutcome] = []
    for q in scenario.queries:
        frame = ContextFrame() if system_name == "no_context_frames" else ContextFrame(dimensions=q.frame)
        spec = QuerySpec(
            query_text=q.query_text,
            mode=q.mode,
            frame=frame,
            t_valid=q.t_valid,
            t_tx=q.t_tx,
            entities=q.entities,
            predicate_hints=q.predicate_hints,
            top_k=5,
        )
        t0 = time.perf_counter()
        rr = engine.query(spec)
        latencies.append((time.perf_counter() - t0) * 1000.0)

        items: list[dict[str, Any]] = []
        for rc in rr.claims:
            conf = 0.9 if system_name in {"no_subjective_logic", "always_accept_newest"} else rc.claim.opinion.projected_probability
            items.append(
                _query_item_dict(
                    subject=rc.claim.subject_uri,
                    predicate=rc.claim.predicate,
                    value=rc.claim.object_value,
                    text=rc.claim.surface_text,
                    frame=rc.claim.context_frame.dimensions,
                    confidence=conf,
                    status=rc.claim.status.value,
                )
            )
        query_outcomes.append(_evaluate_query_items(q, items))

    return SystemScenarioTrace(
        system_name=system_name,
        scenario_id=scenario.scenario_id,
        event_outcomes=event_outcomes,
        query_outcomes=query_outcomes,
        latencies_ms=latencies,
    )


def _run_naive_vector_rag(scenario: BenchmarkScenario) -> SystemScenarioTrace:
    rag = NaiveVectorRAGStore()
    event_outcomes: list[EventOutcome] = []
    latencies: list[float] = []
    slot_map: dict[tuple[str, str, str], list[str]] = {}

    for ev in scenario.events:
        t0 = time.perf_counter()
        rag.ingest_episode(ev.episode)
        latencies.append((time.perf_counter() - t0) * 1000.0)

        key = (
            ev.slot_subject.strip().lower(),
            ev.slot_predicate.strip().lower(),
            ContextFrame(dimensions=ev.slot_frame).context_hash,
        )
        hints = ev.episode.structured_hints if isinstance(ev.episode.structured_hints, list) else []
        if hints:
            slot_map.setdefault(key, []).append(str(hints[0].get("object_value", "")))

        destructive = _detect_destructive_error(ev, ActionType.ADD, slot_map)
        event_outcomes.append(
            EventOutcome(
                step=ev.step,
                expected_action=ev.expected_action,
                predicted_action=ActionType.ADD,
                expected_contradiction=ev.is_contradiction_pair,
                predicted_contradiction=False,
                destructive_error=destructive,
                expected_stale_subjects=list(ev.expected_stale_subjects),
                predicted_stale_subjects=[],
                expected_reinstated_subjects=list(ev.expected_reinstated_subjects),
                predicted_reinstated_subjects=[],
            )
        )

    query_outcomes: list[QueryOutcome] = []
    for q in scenario.queries:
        t0 = time.perf_counter()
        hits = rag.query(q.query_text, top_k=5)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        items = [
            _query_item_dict(
                subject=h["subject"],
                predicate=h["predicate"],
                value=h["value"],
                text=h["text"],
                frame=h["frame"],
                confidence=0.85,
            )
            for h in hits
        ]
        query_outcomes.append(_evaluate_query_items(q, items))

    return SystemScenarioTrace(
        system_name="naive_vector_rag",
        scenario_id=scenario.scenario_id,
        event_outcomes=event_outcomes,
        query_outcomes=query_outcomes,
        latencies_ms=latencies,
    )


def _run_append_only_graphrag(scenario: BenchmarkScenario) -> SystemScenarioTrace:
    triples: list[dict[str, Any]] = []
    event_outcomes: list[EventOutcome] = []
    latencies: list[float] = []
    slot_map: dict[tuple[str, str, str], list[str]] = {}

    for ev in scenario.events:
        t0 = time.perf_counter()
        hints = ev.episode.structured_hints if isinstance(ev.episode.structured_hints, list) else []
        seen_diff = False
        for h in hints:
            subj = str(h.get("subject", "")).strip()
            pred = str(h.get("predicate") or h.get("predicate_surface") or "").strip().lower()
            val = h.get("object_value")
            frame = dict(h.get("frame") or {})
            if any(t["subject"].lower() == subj.lower() and t["predicate"] == pred and t["value"] != val for t in triples):
                seen_diff = True
            triples.append(
                {
                    "subject": subj,
                    "predicate": pred,
                    "value": val,
                    "frame": frame,
                    "text": str(h.get("surface_text") or ev.episode.payload),
                    "embedding": _fallback_embed_single(f"{subj} {pred} {val}"),
                }
            )
            key = (subj.lower(), pred, ContextFrame(dimensions=frame).context_hash)
            slot_map.setdefault(key, []).append(str(val))
        latencies.append((time.perf_counter() - t0) * 1000.0)

        destructive = _detect_destructive_error(ev, ActionType.ADD, slot_map)
        event_outcomes.append(
            EventOutcome(
                step=ev.step,
                expected_action=ev.expected_action,
                predicted_action=ActionType.ADD,
                expected_contradiction=ev.is_contradiction_pair,
                predicted_contradiction=seen_diff,
                destructive_error=destructive,
                expected_stale_subjects=list(ev.expected_stale_subjects),
                predicted_stale_subjects=[],
                expected_reinstated_subjects=list(ev.expected_reinstated_subjects),
                predicted_reinstated_subjects=[],
            )
        )

    query_outcomes: list[QueryOutcome] = []
    for q in scenario.queries:
        t0 = time.perf_counter()
        q_vec = _fallback_embed_single(q.query_text)
        matched = [
            t
            for t in triples
            if t["subject"].lower() == q.subject.strip().lower()
            and (not q.predicate or t["predicate"] == q.predicate.strip().lower())
        ]
        matched.sort(key=lambda t: _cosine(q_vec, t["embedding"]), reverse=True)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        items = [
            _query_item_dict(
                subject=t["subject"],
                predicate=t["predicate"],
                value=t["value"],
                text=t["text"],
                frame=t["frame"],
                confidence=0.80,
            )
            for t in matched[:5]
        ]
        query_outcomes.append(_evaluate_query_items(q, items))

    return SystemScenarioTrace(
        system_name="append_only_graphrag",
        scenario_id=scenario.scenario_id,
        event_outcomes=event_outcomes,
        query_outcomes=query_outcomes,
        latencies_ms=latencies,
    )


def _run_mem0_style(scenario: BenchmarkScenario) -> SystemScenarioTrace:
    """Flat slot consolidation (ADD/UPDATE) without frames, authority tiers, or bi-temporal history."""
    memories: dict[tuple[str, str], dict[str, Any]] = {}
    event_outcomes: list[EventOutcome] = []
    latencies: list[float] = []

    for ev in scenario.events:
        t0 = time.perf_counter()
        hints = ev.episode.structured_hints if isinstance(ev.episode.structured_hints, list) else []
        action = ActionType.ADD
        contra = False
        for h in hints:
            subj = str(h.get("subject", "")).strip()
            pred = str(h.get("predicate") or h.get("predicate_surface") or "").strip().lower()
            val = h.get("object_value")
            mkey = (subj.lower(), pred)
            if mkey in memories:
                if memories[mkey]["value"] != val:
                    action = ActionType.REPLACE
                    contra = True
                memories[mkey] = {
                    "subject": subj,
                    "predicate": pred,
                    "value": val,
                    "text": str(h.get("surface_text") or ev.episode.payload),
                }
            else:
                memories[mkey] = {
                    "subject": subj,
                    "predicate": pred,
                    "value": val,
                    "text": str(h.get("surface_text") or ev.episode.payload),
                }
        latencies.append((time.perf_counter() - t0) * 1000.0)

        slot_map = {
            (k[0], k[1], ContextFrame(dimensions=ev.slot_frame).context_hash): [str(v["value"])]
            for k, v in memories.items()
        }
        destructive = _detect_destructive_error(ev, action, slot_map)
        event_outcomes.append(
            EventOutcome(
                step=ev.step,
                expected_action=ev.expected_action,
                predicted_action=action,
                expected_contradiction=ev.is_contradiction_pair,
                predicted_contradiction=contra,
                destructive_error=destructive,
                expected_stale_subjects=list(ev.expected_stale_subjects),
                predicted_stale_subjects=[],
                expected_reinstated_subjects=list(ev.expected_reinstated_subjects),
                predicted_reinstated_subjects=[],
            )
        )

    query_outcomes: list[QueryOutcome] = []
    for q in scenario.queries:
        t0 = time.perf_counter()
        m = memories.get((q.subject.strip().lower(), q.predicate.strip().lower()))
        latencies.append((time.perf_counter() - t0) * 1000.0)
        items = (
            [
                _query_item_dict(
                    subject=m["subject"],
                    predicate=m["predicate"],
                    value=m["value"],
                    text=m["text"],
                    frame={},
                    confidence=0.88,
                )
            ]
            if m is not None
            else []
        )
        query_outcomes.append(_evaluate_query_items(q, items))

    return SystemScenarioTrace(
        system_name="mem0_style",
        scenario_id=scenario.scenario_id,
        event_outcomes=event_outcomes,
        query_outcomes=query_outcomes,
        latencies_ms=latencies,
    )


def _run_graphiti_style(scenario: BenchmarkScenario) -> SystemScenarioTrace:
    """Bi-temporal edge invalidation without Subjective Logic, frame lattice, MODIFY, or JTMS."""
    edges: list[dict[str, Any]] = []
    event_outcomes: list[EventOutcome] = []
    latencies: list[float] = []

    for ev in scenario.events:
        t0 = time.perf_counter()
        hints = ev.episode.structured_hints if isinstance(ev.episode.structured_hints, list) else []
        tx_now = _to_utc(ev.episode.t_ref)
        action = ActionType.ADD
        contra = False

        for h in hints:
            subj = str(h.get("subject", "")).strip()
            pred = str(h.get("predicate") or h.get("predicate_surface") or "").strip().lower()
            val = h.get("object_value")
            t_valid = tx_now
            if h.get("t_valid_start"):
                t_valid = _to_utc(datetime.fromisoformat(str(h["t_valid_start"]).replace("Z", "+00:00")))

            open_same = [
                e
                for e in edges
                if e["subject"].lower() == subj.lower()
                and e["predicate"] == pred
                and e["t_tx_end"] is None
            ]
            if open_same:
                action = ActionType.REPLACE
                contra = True
                for old in open_same:
                    old["t_tx_end"] = tx_now
                    if t_valid > old["t_valid_start"]:
                        hist = copy.deepcopy(old)
                        hist["t_valid_end"] = t_valid
                        hist["t_tx_start"] = tx_now
                        hist["t_tx_end"] = None
                        edges.append(hist)
            edges.append(
                {
                    "subject": subj,
                    "predicate": pred,
                    "value": val,
                    "t_valid_start": t_valid,
                    "t_valid_end": None,
                    "t_tx_start": tx_now,
                    "t_tx_end": None,
                    "text": str(h.get("surface_text") or ev.episode.payload),
                }
            )
        latencies.append((time.perf_counter() - t0) * 1000.0)

        slot_map: dict[tuple[str, str, str], list[str]] = {}
        f_hash = ContextFrame(dimensions=ev.slot_frame).context_hash
        for e in edges:
            if e["t_tx_end"] is None and e["t_valid_end"] is None:
                slot_map.setdefault((e["subject"].lower(), e["predicate"], f_hash), []).append(str(e["value"]))

        destructive = _detect_destructive_error(ev, action, slot_map)
        event_outcomes.append(
            EventOutcome(
                step=ev.step,
                expected_action=ev.expected_action,
                predicted_action=action,
                expected_contradiction=ev.is_contradiction_pair,
                predicted_contradiction=contra,
                destructive_error=destructive,
                expected_stale_subjects=list(ev.expected_stale_subjects),
                predicted_stale_subjects=[],
                expected_reinstated_subjects=list(ev.expected_reinstated_subjects),
                predicted_reinstated_subjects=[],
            )
        )

    query_outcomes: list[QueryOutcome] = []
    for q in scenario.queries:
        t0 = time.perf_counter()
        now_dt = datetime(2027, 1, 1, tzinfo=timezone.utc)
        vt = _to_utc(q.t_valid) if q.t_valid else now_dt
        tt = _to_utc(q.t_tx) if q.t_tx else now_dt
        matched = [
            e
            for e in edges
            if e["subject"].lower() == q.subject.strip().lower()
            and e["predicate"] == q.predicate.strip().lower()
            and e["t_valid_start"] <= vt
            and (e["t_valid_end"] is None or vt < e["t_valid_end"])
            and e["t_tx_start"] <= tt
            and (e["t_tx_end"] is None or tt < e["t_tx_end"])
        ]
        matched.sort(key=lambda e: e["t_tx_start"], reverse=True)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        items = [
            _query_item_dict(
                subject=e["subject"],
                predicate=e["predicate"],
                value=e["value"],
                text=e["text"],
                frame={},
                confidence=0.90,
            )
            for e in matched[:5]
        ]
        query_outcomes.append(_evaluate_query_items(q, items))

    return SystemScenarioTrace(
        system_name="graphiti_style",
        scenario_id=scenario.scenario_id,
        event_outcomes=event_outcomes,
        query_outcomes=query_outcomes,
        latencies_ms=latencies,
    )


def run_system_on_scenario(system_name: str, scenario: BenchmarkScenario) -> SystemScenarioTrace:
    """Execute a named baseline or MemoryMesh variant over one BenchmarkScenario."""
    if system_name in {
        "memorymesh",
        "no_subjective_logic",
        "no_context_frames",
        "no_jtms",
        "always_accept_newest",
    }:
        return _run_memorymesh_variant(system_name, scenario)
    if system_name == "naive_vector_rag":
        return _run_naive_vector_rag(scenario)
    if system_name == "append_only_graphrag":
        return _run_append_only_graphrag(scenario)
    if system_name == "mem0_style":
        return _run_mem0_style(scenario)
    if system_name == "graphiti_style":
        return _run_graphiti_style(scenario)
    raise ValueError(f"Unknown MeshBench system: {system_name!r}")
