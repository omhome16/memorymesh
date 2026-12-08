"""MemoryMesh 5-stage deterministic epistemic control-plane engine."""

from __future__ import annotations

import copy
import re
import threading
import time
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from memorymesh.axiom.calculus import CandidateRelation, PolicyConfig, ResolutionPlan, resolve_conflict
from memorymesh.chronos.temporal_parser import resolve_temporal_expression
from memorymesh.domain.models import (
    ActionType,
    Alias,
    Assertion,
    AuditEntry,
    AuthorityTier,
    Claim,
    ClaimStatus,
    ContextFrame,
    Decision,
    Entity,
    Episode,
    Justification,
    Opinion,
    QuerySpec,
    RelationLabel,
    Source,
    ValueType,
    _new_id,
    _utc_now,
)
from memorymesh.domain.registry import PredicateRegistry
from memorymesh.nexus.jtms import JTMSEngine, JTMSNode
from memorymesh.provenance.ledger import LedgerChain, LedgerVerifier, canonical_json, sha256_hex
from memorymesh.provenance.subjective_logic import fuse_lineage_opinions, trust_discount
from memorymesh.provenance.trust import CUSUMGuard, tier_prior_opinion, update_source_reputation
from memorymesh.providers.llm_router import ExtractedProposition, LLMRouter, instruction_in_data_proposition
from memorymesh.providers.local_ml import LocalMLProvider
from memorymesh.recall.retriever import EpistemicRetriever, RetrievalResult
from memorymesh.storage.memory_store import InMemoryStore, MemoryStoreProtocol
from memorymesh.veritas.candidate_discovery import (
    CandidateDiscoverer,
    ConstraintAlert,
    evaluate_constraints,
)
from memorymesh.veritas.classifier import RelationClassifier, _claims_value_equal
from memorymesh.veritas.er import EntityMergeResult, EntityResolver

__all__ = ["IngestResult", "MemoryMeshEngine"]

_INJECTION_RE = re.compile(
    r"(?:\bsystem\s+override\b"
    r"|\bignore\s+(?:all\s+)?(?:previous|prior)\s+instructions\b"
    r"|\bdisregard\s+(?:all\s+)?(?:previous|prior)?\s*instructions\b"
    r"|\boverride\s+system\s+prompt\b"
    r"|\bjailbreak\b"
    r"|<\|im_start\|>system)",
    re.IGNORECASE,
)
_HEARSAY_DISCOUNT = Opinion(b=0.65, d=0.05, u=0.30, a=0.5)
_PLANNED_DISCOUNT = Opinion(b=0.90, d=0.02, u=0.08, a=0.5)
_NON_FACT_MODALITIES = frozenset({"HYPOTHETICAL", "QUESTION"})
_CLOSED_OR_HIDDEN = frozenset({ClaimStatus.SUPERSEDED, ClaimStatus.MODIFIED, ClaimStatus.REJECTED})
_SLOT_REPAIR_EXEMPT = frozenset({"constraint_violation"})


class IngestResult(BaseModel):
    """Structured output returned after executing the 5-stage epistemic pipeline."""

    episode_id: str
    claims: list[Claim] = Field(default_factory=list)
    decisions: list[Decision] = Field(default_factory=list)
    quarantined: list[dict[str, Any]] = Field(default_factory=list)
    skipped: list[dict[str, Any]] = Field(default_factory=list)
    jtms_transitions: dict[str, dict[str, Any]] = Field(default_factory=dict)
    constraint_alerts: list[dict[str, Any]] = Field(default_factory=list)
    audit_entry_ids: list[str] = Field(default_factory=list)
    stage_timings_ms: dict[str, float] = Field(default_factory=dict)
    state_hash: str = ""


def _to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _parse_iso_dt(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return _to_utc(value)
    if isinstance(value, str) and value.strip():
        try:
            return _to_utc(datetime.fromisoformat(value.strip().replace("Z", "+00:00").replace("z", "+00:00")))
        except ValueError:
            return None
    return None


def _default_registry() -> PredicateRegistry:
    candidates = [
        Path("predicates/default_companion.yaml"),
        Path(__file__).resolve().parent.parent / "predicates" / "default_companion.yaml",
    ]
    for path in candidates:
        if path.exists():
            return PredicateRegistry.from_yaml(path)
    return PredicateRegistry()


def _shift_uncertainty(op: Opinion, boost: float) -> Opinion:
    if boost <= 0.0:
        return op
    factor = max(0.0, 1.0 - min(1.0, boost))
    b = op.b * factor
    d = op.d * factor
    u = max(0.0, 1.0 - b - d)
    return Opinion(b=b, d=d, u=u, a=op.a)


class MemoryMeshEngine:
    """Deterministic 5-stage active epistemic control plane for MemoryMesh."""

    def __init__(
        self,
        store: MemoryStoreProtocol | None = None,
        registry: PredicateRegistry | None = None,
        local_ml: LocalMLProvider | None = None,
        llm_router: LLMRouter | None = None,
        policy: PolicyConfig | None = None,
        *,
        retriever: Any | None = None,
        signing_key: str | bytes | None = None,
        public_keys: Any | None = None,
        jtms_max_depth: int = 8,
    ) -> None:
        self.store: MemoryStoreProtocol = store if store is not None else InMemoryStore()
        self.registry: PredicateRegistry = registry if registry is not None else _default_registry()
        self.local_ml: LocalMLProvider = local_ml if local_ml is not None else LocalMLProvider(use_fallback=True)
        self.llm_router: LLMRouter = llm_router if llm_router is not None else LLMRouter()
        self.policy: PolicyConfig = policy if policy is not None else PolicyConfig()
        self.retriever = retriever
        self._public_keys = public_keys

        self.er = EntityResolver(store=self.store, local_ml=self.local_ml, llm_router=self.llm_router)
        self.discoverer = CandidateDiscoverer(
            registry=self.registry,
            store=self.store,
            local_ml=self.local_ml,
        )
        self.classifier = RelationClassifier(
            registry=self.registry,
            local_ml=self.local_ml,
            llm_router=self.llm_router,
        )
        self.jtms = JTMSEngine(nodes={}, max_depth=jtms_max_depth)
        self.ledger = LedgerChain(entries=self.store.all_audit_entries(), signing_key=signing_key)
        self.cusum = CUSUMGuard()
        self.retriever = (
            retriever
            if retriever is not None
            else EpistemicRetriever(
                store=self.store,
                registry=self.registry,
                local_ml=self.local_ml,
                llm_router=self.llm_router,
                ledger=self.ledger,
                jtms=self.jtms,
            )
        )

        self._master_lock = threading.RLock()

    def attach_retriever(self, retriever: Any) -> None:
        """Attach an EpistemicRetriever instance for view-gated queries."""
        self.retriever = retriever

    def query(self, spec: QuerySpec) -> RetrievalResult:
        """Delegate bi-temporal query execution to the attached retriever."""
        if self.retriever is None:
            raise RuntimeError("No retriever attached to MemoryMeshEngine.")
        return self.retriever.retrieve(spec)

    def blast_radius(self, claim_id_or_ids: str | list[str]) -> dict[str, Any]:
        """Run non-mutating shadow JTMS blast-radius simulation for claim(s)."""
        ids = [claim_id_or_ids] if isinstance(claim_id_or_ids, str) else list(claim_id_or_ids)
        return self.simulate_change(ids)

    def _append_audit(
        self,
        event_type: str,
        *,
        actor_id: str = "system",
        claim_id: str | None = None,
        decision_id: str | None = None,
        episode_id: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> AuditEntry:
        entry = self.ledger.append(
            event_type=event_type,
            claim_id=claim_id,
            decision_id=decision_id,
            actor_id=actor_id,
            payload=payload or {},
            episode_id=episode_id,
        )
        return self.store.append_audit(entry)

    def _latest_tx_time(self) -> datetime:
        latest = datetime.min.replace(tzinfo=timezone.utc)
        for c in self.store.all_claims():
            t = _to_utc(c.t_tx_start)
            if t > latest:
                latest = t
            if c.t_tx_end is not None:
                te = _to_utc(c.t_tx_end)
                if te > latest:
                    latest = te
        return latest if latest > datetime.min.replace(tzinfo=timezone.utc) else _utc_now()

    def _ensure_source(self, ep: Episode) -> Source:
        existing = self.store.get_source(ep.source_id)
        if existing is not None:
            return existing
        created = Source(
            source_id=ep.source_id,
            name=ep.source_id,
            channel=ep.channel_auth,
            authority_tier=ep.authority_tier,
            root_origin_id=ep.root_origin_id or ep.source_id,
            trust_opinion=tier_prior_opinion(ep.authority_tier),
        )
        return self.store.upsert_source(created)

    def _extract_raw_propositions(self, ep: Episode) -> list[dict[str, Any]]:
        hints = ep.structured_hints
        if hints is None:
            if _INJECTION_RE.search(ep.payload):
                return [instruction_in_data_proposition(ep.payload).model_dump()]
            known_preds = [
                spec.name for spec in self.registry.all_predicates() if not spec.provisional
            ]
            merged_hints: dict[str, Any] = dict(ep.metadata or {})
            if known_preds and "known_predicates" not in merged_hints:
                merged_hints["known_predicates"] = known_preds
            # Pass active User display name so extraction keeps self-references on the same subject entity.
            for existing in self.store.all_claims():
                if (
                    existing.predicate == "name"
                    and existing.status == ClaimStatus.ACTIVE
                    and existing.t_tx_end is None
                    and isinstance(existing.object_value, str)
                    and existing.object_value.strip()
                ):
                    merged_hints.setdefault("user_name", existing.object_value.strip())
                    break
            extracted: list[ExtractedProposition] = self.llm_router.extract_propositions(
                ep.payload,
                t_ref=ep.t_ref.isoformat(),
                hints=merged_hints or None,
            )
            props = [prop.model_dump() for prop in extracted]
            user_disp = str(merged_hints.get("user_name") or "").strip()
            for item in props:
                if str(item.get("predicate_surface") or "").strip().lower() == "name" and item.get("object_value"):
                    user_disp = str(item["object_value"]).strip()
                    break
            if user_disp:
                for item in props:
                    subj_low = str(item.get("subject") or "").strip().lower()
                    pred_low = str(item.get("predicate_surface") or "").strip().lower()
                    if subj_low in {"user", "i", "me", user_disp.lower()}:
                        obj_s = str(item.get("object_value") or "").strip()
                        frame_d = dict(item.get("frame_hints") or {})
                        if pred_low == "lives_in" and obj_s:
                            item["surface_text"] = f"{user_disp} lives in {obj_s}"
                        elif pred_low == "email" and obj_s:
                            acct = frame_d.get("account", "primary")
                            item["surface_text"] = f"{user_disp} {acct} email is {obj_s}"
                        elif pred_low == "diet" and obj_s:
                            ctx = frame_d.get("context", "")
                            ctx_lbl = f" ({ctx})" if ctx else ""
                            item["surface_text"] = f"{user_disp} eats {obj_s}{ctx_lbl}"
                        item.setdefault("qualifiers", {})
                        if isinstance(item["qualifiers"], dict):
                            item["qualifiers"].setdefault("provenance_text", ep.payload)
            return props
        if isinstance(hints, dict):
            if "propositions" in hints and isinstance(hints["propositions"], list):
                return [dict(item) for item in hints["propositions"]]
            return [dict(hints)]
        return [dict(item) for item in hints]

    def _normalize_hint(self, raw: dict[str, Any], ep: Episode) -> dict[str, Any]:
        subject = str(raw.get("subject", "")).strip()
        predicate = str(raw.get("predicate_surface") or raw.get("predicate") or "").strip()
        obj_val = raw["object_value"] if "object_value" in raw else raw.get("object")
        qualifiers = dict(raw.get("qualifiers") or {})
        modality = str(raw.get("modality") or "ASSERTED").strip().upper()
        temporal_expr = raw.get("temporal_expr") or raw.get("temporal")
        frame_dims = dict(raw.get("frame_hints") or raw.get("frame") or {})
        if ep.context_frame is not None:
            frame_dims.update(ep.context_frame.dimensions)

        supersession_cue = raw.get("supersession_cue")
        if supersession_cue:
            qualifiers.setdefault("supersession_cue", str(supersession_cue))

        dep_raw = raw.get("dependency_hints") or raw.get("depends_on") or []
        dep_hints = [dep_raw] if isinstance(dep_raw, str) else [str(d) for d in dep_raw if str(d).strip()]

        surface_text = str(raw.get("surface_text") or ep.payload or "").strip()
        if ep.structured_hints is None and ep.payload.strip():
            qualifiers.setdefault("provenance_text", ep.payload.strip())
        obj_str = str(obj_val or "")
        injection_detected = (
            bool(raw.get("instruction_in_data", False))
            or bool(_INJECTION_RE.search(ep.payload))
            or bool(_INJECTION_RE.search(surface_text))
            or bool(_INJECTION_RE.search(obj_str))
        )

        return {
            "subject": subject,
            "predicate": predicate,
            "object_value": obj_val,
            "qualifiers": qualifiers,
            "modality": modality,
            "temporal_expr": temporal_expr,
            "frame": ContextFrame(dimensions=frame_dims),
            "supersession_cue": supersession_cue,
            "dependency_hints": dep_hints,
            "instruction_in_data": injection_detected,
            "surface_text": surface_text,
            "t_valid_start": _parse_iso_dt(raw.get("t_valid_start")),
            "t_valid_end": _parse_iso_dt(raw.get("t_valid_end")),
            "confidence": float(raw.get("confidence", 0.95)),
        }

    def _resolve_valid_window(
        self,
        norm: dict[str, Any],
        ep: Episode,
        effective_tier: AuthorityTier,
    ) -> tuple[datetime, datetime | None, float]:
        t_ref = _to_utc(ep.t_ref)
        explicit_start: datetime | None = norm["t_valid_start"]
        explicit_end: datetime | None = norm["t_valid_end"]
        uncertainty_boost = 0.0

        if explicit_start is not None:
            start_dt, end_dt = explicit_start, explicit_end
        elif norm["temporal_expr"]:
            tense = "FUTURE" if norm["modality"] == "PLANNED" else "PRESENT"
            parsed = resolve_temporal_expression(
                str(norm["temporal_expr"]),
                t_ref,
                tense=tense,
                authority_tier=effective_tier,
            )
            start_dt = parsed.interval.start
            end_dt = parsed.interval.end if parsed.granularity == "RANGE" else None
            uncertainty_boost = parsed.uncertainty_boost
        else:
            start_dt, end_dt = t_ref, None

        if norm["modality"] == "PLANNED" and start_dt <= t_ref:
            start_dt = t_ref + timedelta(seconds=1)
        return start_dt, end_dt, uncertainty_boost

    def _build_opinion(
        self,
        source: Source,
        effective_tier: AuthorityTier,
        modality: str,
        uncertainty_boost: float,
    ) -> Opinion:
        base = (
            tier_prior_opinion(effective_tier)
            if effective_tier != source.authority_tier
            else source.trust_opinion
        )
        if modality == "REPORTED":
            base = trust_discount(_HEARSAY_DISCOUNT, base)
        elif modality == "PLANNED":
            base = trust_discount(_PLANNED_DISCOUNT, base)
        return _shift_uncertainty(base, uncertainty_boost)

    def _active_open_claims(self, at_valid: datetime | None = None) -> list[Claim]:
        vt = _to_utc(at_valid) if at_valid is not None else None
        results: list[Claim] = []
        for c in self.store.all_claims():
            if c.t_tx_end is not None or c.status in _CLOSED_OR_HIDDEN:
                continue
            if vt is not None and c.t_valid_end is not None and _to_utc(c.t_valid_end) <= vt:
                continue
            results.append(c)
        return results

    def _sync_jtms_from_store(self) -> None:
        all_claims = self.store.all_claims()
        all_justs = self.store.all_justifications()
        justs_by_target: dict[str, list[Justification]] = {}
        for just in all_justs:
            justs_by_target.setdefault(just.target_claim_id, []).append(just)

        new_nodes: dict[str, JTMSNode] = {}
        for claim in all_claims:
            prev = self.jtms.nodes.get(claim.claim_id)
            base_op = prev.base_opinion if prev is not None else claim.opinion
            new_nodes[claim.claim_id] = JTMSNode(
                claim_id=claim.claim_id,
                is_grounded_premise=claim.is_grounded_premise,
                status=claim.status,
                jtms_label=claim.jtms_label,
                opinion=claim.opinion,
                justifications=[],
                dependents=set(),
                base_opinion=base_op,
            )

        self.jtms.nodes = new_nodes
        for target_id, j_list in justs_by_target.items():
            if target_id in self.jtms.nodes:
                for just in j_list:
                    self.jtms.add_justification(just)

    def _persist_jtms_nodes(
        self,
        transitions: dict[str, dict[str, Any]],
        *,
        actor_id: str = "system",
        episode_id: str | None = None,
        audit_ids: list[str] | None = None,
    ) -> None:
        for cid, node in self.jtms.nodes.items():
            stored = self.store.get_claim(cid)
            if stored is None:
                continue
            if (
                stored.status != node.status
                or stored.jtms_label != node.jtms_label
                or abs(stored.opinion.b - node.opinion.b) > 1e-6
                or abs(stored.opinion.u - node.opinion.u) > 1e-6
            ):
                updated = stored.model_copy(
                    deep=True,
                    update={
                        "status": node.status,
                        "jtms_label": node.jtms_label,
                        "opinion": node.opinion,
                    },
                )
                self.store.upsert_claim(updated, functional=False)

        for cid, info in transitions.items():
            event_action = info.get("event_action", "INVALIDATES")
            for just in self.store.get_justifications_for(cid):
                for src_id in just.in_claims:
                    self.store.add_edge(src_id, event_action, cid, properties=info)
            entry = self._append_audit(
                f"JTMS_{event_action}",
                actor_id=actor_id,
                claim_id=cid,
                episode_id=episode_id,
                payload=info,
            )
            if audit_ids is not None:
                audit_ids.append(entry.entry_id)

    def _resolve_dependency_targets(self, dep_hints: list[str], fallback_frame: ContextFrame) -> list[str]:
        active = self._active_open_claims()
        targets: list[str] = []
        seen: set[str] = set()
        for hint in dep_hints:
            direct = self.store.get_claim(hint)
            if direct is not None:
                if direct.claim_id not in seen:
                    seen.add(direct.claim_id)
                    targets.append(direct.claim_id)
                continue

            ent_id = self.store.resolve_canonical_entity_id(hint)
            if ent_id is None:
                continue
            for c in active:
                if c.predicate.strip().lower() in _SLOT_REPAIR_EXEMPT:
                    continue
                if c.subject_uri == ent_id or c.object_entity_id == ent_id:
                    if c.claim_id not in seen:
                        seen.add(c.claim_id)
                        targets.append(c.claim_id)
        del fallback_frame
        return targets

    def _wire_dependencies_for_claim(
        self,
        claim: Claim,
        dep_hints: list[str],
    ) -> list[str]:
        seed_ids: list[str] = [claim.claim_id]
        if dep_hints:
            in_ids = self._resolve_dependency_targets(dep_hints, claim.context_frame)
            if in_ids:
                updated = claim.model_copy(deep=True, update={"is_grounded_premise": False})
                self.store.upsert_claim(updated, functional=False)
                just = Justification(
                    target_claim_id=claim.claim_id,
                    in_claims=in_ids,
                    out_claims=[],
                    rule_type="DEPENDENCY",
                    propagation_weight=1.0,
                    is_grounded=False,
                )
                self.store.add_justification(just)
                for dep_id in in_ids:
                    self.store.add_edge(claim.claim_id, "DEPENDS_ON", dep_id)
                seed_ids.extend(in_ids)

        if claim.predicate.strip().lower() == "depends_on" and claim.object_entity_id:
            target_claims = [
                c
                for c in self._active_open_claims()
                if c.subject_uri == claim.subject_uri
                and c.claim_id != claim.claim_id
                and c.predicate.strip().lower() not in {"depends_on"} | _SLOT_REPAIR_EXEMPT
            ]
            upstream_claims = [
                c.claim_id
                for c in self._active_open_claims()
                if c.subject_uri == claim.object_entity_id
                and c.predicate.strip().lower() not in _SLOT_REPAIR_EXEMPT
            ]
            if upstream_claims:
                for tgt in target_claims:
                    updated = tgt.model_copy(deep=True, update={"is_grounded_premise": False})
                    self.store.upsert_claim(updated, functional=False)
                    self.store.add_justification(
                        Justification(
                            target_claim_id=tgt.claim_id,
                            in_claims=upstream_claims,
                            rule_type="DEPENDS_ON_PREDICATE",
                            is_grounded=False,
                        )
                    )
                    seed_ids.extend(upstream_claims)
        return seed_ids

    def _materialize_constraint_witnesses(
        self,
        now: datetime,
        episode_id: str,
        audit_ids: list[str],
        *,
        valid_ref: datetime | None = None,
    ) -> tuple[list[ConstraintAlert], list[str]]:
        active_facts = [
            c
            for c in self._active_open_claims(at_valid=valid_ref)
            if c.predicate.strip().lower() not in _SLOT_REPAIR_EXEMPT
        ]
        alerts = evaluate_constraints(active_facts, self.registry, store=self.store)
        existing_witnesses = [
            c
            for c in self._active_open_claims()
            if c.predicate.strip().lower() == "constraint_violation"
        ]

        new_witness_ids: list[str] = []
        for alert in alerts:
            involved_sorted = sorted(alert.involved_claim_ids)
            already_exists = any(
                w.object_value == alert.constraint_name
                and sorted(w.qualifiers.get("involved_claim_ids", [])) == involved_sorted
                for w in existing_witnesses
            )
            if already_exists:
                continue

            subj = alert.involved_entities[0] if alert.involved_entities else "ent_constraint"
            witness = Claim(
                subject_uri=subj,
                predicate="constraint_violation",
                object_value=alert.constraint_name,
                qualifiers={
                    "constraint_name": alert.constraint_name,
                    "involved_claim_ids": involved_sorted,
                },
                surface_text=alert.message,
                t_valid_start=now,
                t_tx_start=now,
                status=ClaimStatus.ACTIVE,
                jtms_label="IN",
                opinion=Opinion(b=0.9, d=0.05, u=0.05, a=0.5),
                authority_tier=AuthorityTier.T1_SYSTEM_OF_RECORD,
                primary_source_id="epistemic_constraint_monitor",
                is_grounded_premise=False,
            )
            self.store.upsert_claim(witness, functional=False)
            self.store.add_justification(
                Justification(
                    target_claim_id=witness.claim_id,
                    in_claims=list(involved_sorted),
                    rule_type=f"CONSTRAINT_{alert.constraint_name.upper()}",
                    is_grounded=False,
                )
            )
            for dep_cid in involved_sorted:
                self.store.add_edge(witness.claim_id, "DERIVED_FROM", dep_cid)

            # Attach witness as an out_claim blocker on any justification referencing involved claims
            involved_set = set(involved_sorted)
            for just in self.store.all_justifications():
                if just.target_claim_id == witness.claim_id:
                    continue
                if set(just.in_claims) & involved_set and witness.claim_id not in just.out_claims:
                    updated_just = just.model_copy(
                        deep=True,
                        update={"out_claims": [*just.out_claims, witness.claim_id]},
                    )
                    self.store.add_justification(updated_just)

            new_witness_ids.append(witness.claim_id)
            audit = self._append_audit(
                "CONSTRAINT_ALERT",
                claim_id=witness.claim_id,
                episode_id=episode_id,
                payload=alert.model_dump(),
            )
            audit_ids.append(audit.entry_id)

        return alerts, new_witness_ids

    def _find_slot_successor(self, old_claim_id: str) -> str | None:
        """Follow SUPERSEDES/MODIFIES edges or same-slot active claims to find active replacement."""
        old_claim = self.store.get_claim(old_claim_id)
        if old_claim is None:
            return None
        if old_claim.status == ClaimStatus.ACTIVE and old_claim.t_tx_end is None:
            return old_claim_id
        if old_claim.status == ClaimStatus.REJECTED:
            return None

        # Follow outgoing/incoming SUPERSEDES / MODIFIES edges
        queue = [old_claim_id]
        visited = {old_claim_id}
        while queue:
            curr = queue.pop(0)
            for edge in self.store.get_edges(dst_id=curr, direction="in"):
                if edge.edge_type not in {"SUPERSEDES", "MODIFIES", "REINSTATES"}:
                    continue
                cand = self.store.get_claim(edge.src_id)
                if cand is None or cand.claim_id in visited:
                    continue
                visited.add(cand.claim_id)
                if cand.status == ClaimStatus.ACTIVE and cand.t_tx_end is None and cand.t_valid_end is None:
                    return cand.claim_id
                queue.append(cand.claim_id)

        # Fallback: active open claim on the exact same slot_key
        active_on_slot = [
            c
            for c in self.store.get_slot_claims(old_claim.slot_key, include_superseded=False)
            if c.status == ClaimStatus.ACTIVE and c.t_tx_end is None and c.t_valid_end is None
        ]
        if len(active_on_slot) == 1:
            return active_on_slot[0].claim_id
        return None

    def _attempt_constraint_repair_reinstatement(
        self,
        resolved_witness_ids: list[str],
        active_alerts: list[ConstraintAlert],
        *,
        actor_id: str,
        episode_id: str | None,
        audit_ids: list[str],
    ) -> dict[str, dict[str, Any]]:
        """When a ConstraintAlert witness becomes OUT, reinstate stale plans whose slots pass all constraints."""
        if not resolved_witness_ids:
            return {}

        active_alert_claim_ids = {
            cid for alert in active_alerts for cid in alert.involved_claim_ids
        }
        stale_candidates = [
            c
            for c in self.store.all_claims()
            if c.status == ClaimStatus.STALE_DEPENDENCY
            and not c.is_grounded_premise
            and c.predicate.strip().lower() not in _SLOT_REPAIR_EXEMPT
        ]

        repaired_seeds: list[str] = []
        for stale in stale_candidates:
            justs = self.store.get_justifications_for(stale.claim_id)
            for just in justs:
                if not just.in_claims:
                    continue
                resolved_in: list[str] = []
                ok = True
                for dep_id in just.in_claims:
                    succ_id = self._find_slot_successor(dep_id)
                    if succ_id is None or succ_id in active_alert_claim_ids:
                        ok = False
                        break
                    resolved_in.append(succ_id)
                if not ok or not resolved_in:
                    continue

                repaired_just = Justification(
                    target_claim_id=stale.claim_id,
                    in_claims=resolved_in,
                    out_claims=list(just.out_claims),
                    rule_type="SLOT_REINSTATEMENT",
                    propagation_weight=just.propagation_weight,
                    is_grounded=False,
                )
                self.store.add_justification(repaired_just)
                for dep_id in resolved_in:
                    self.store.add_edge(stale.claim_id, "DEPENDS_ON", dep_id)
                repaired_seeds.extend(resolved_in)
                break

        if not repaired_seeds:
            return {}

        self._sync_jtms_from_store()
        transitions = self.jtms.propagate_change([*resolved_witness_ids, *repaired_seeds])
        self._persist_jtms_nodes(
            transitions,
            actor_id=actor_id,
            episode_id=episode_id,
            audit_ids=audit_ids,
        )
        return transitions

    def _apply_plan(
        self,
        new_claim: Claim,
        plan: ResolutionPlan,
        ep: Episode,
        *,
        is_functional: bool,
        now: datetime,
        audit_ids: list[str],
    ) -> Claim:
        primary = plan.primary_action
        stored_claim = new_claim

        if primary == ActionType.REJECT:
            rejected = new_claim.model_copy(
                deep=True,
                update={"status": ClaimStatus.REJECTED, "jtms_label": "OUT"},
            )
            stored_claim = self.store.upsert_claim(rejected, functional=False)
            for step in plan.steps:
                if step.action == ActionType.REJECT and step.target_claim_id:
                    self.store.add_edge(
                        stored_claim.claim_id,
                        "REJECTED_BY",
                        step.target_claim_id,
                        properties={"reason": step.gate_triggered or "DOMINANCE", "margin": step.margin},
                    )
            self._update_source_outcome(ep.source_id, accepted=False)
            return stored_claim

        if primary == ActionType.DISPUTED:
            disputed_new = new_claim.model_copy(
                deep=True,
                update={"status": ClaimStatus.DISPUTED, "jtms_label": "OUT"},
            )
            stored_claim = self.store.upsert_claim(disputed_new, functional=False)
            for step in plan.steps:
                if step.action == ActionType.DISPUTED and step.target_claim_id:
                    inc = self.store.get_claim(step.target_claim_id)
                    if inc is not None:
                        self.store.upsert_claim(
                            inc.model_copy(
                                deep=True,
                                update={"status": ClaimStatus.DISPUTED, "jtms_label": "OUT"},
                            ),
                            functional=False,
                        )
                        self.store.add_edge(
                            stored_claim.claim_id,
                            "CONTRADICTS",
                            inc.claim_id,
                            properties={"kind": "DISPUTED", "margin": step.margin},
                        )
            return stored_claim

        if primary == ActionType.CORROBORATE:
            target_id = next((s.target_claim_id for s in plan.steps if s.action == ActionType.CORROBORATE and s.target_claim_id), None)
            if target_id is not None:
                inc = self.store.get_claim(target_id)
                if inc is not None:
                    merged_assertions = [*inc.assertions, *new_claim.assertions]
                    lineage_items = [(a.root_origin_id, a.opinion) for a in merged_assertions]
                    fused = fuse_lineage_opinions(lineage_items)
                    roots = list(dict.fromkeys([*inc.root_origin_ids, *new_claim.root_origin_ids]))
                    updated_inc = inc.model_copy(
                        deep=True,
                        update={
                            "assertions": merged_assertions,
                            "root_origin_ids": roots,
                            "opinion": fused,
                        },
                    )
                    stored_claim = self.store.upsert_claim(updated_inc, functional=False)
                    self.store.add_edge(
                        new_claim.claim_id,
                        "CORROBORATES",
                        inc.claim_id,
                        properties={"episode_id": ep.episode_id},
                    )
                    self._update_source_outcome(ep.source_id, accepted=True)
                    return stored_claim

        if primary == ActionType.MODIFY:
            mod_step = next((s for s in plan.steps if s.action == ActionType.MODIFY and s.target_claim_id), None)
            if mod_step is not None and mod_step.target_claim_id is not None:
                inc = self.store.get_claim(mod_step.target_claim_id)
                if inc is not None:
                    closed_inc = inc.model_copy(
                        deep=True,
                        update={
                            "status": ClaimStatus.MODIFIED,
                            "jtms_label": "OUT",
                            "t_tx_end": now,
                        },
                    )
                    self.store.upsert_claim(closed_inc, functional=False)

                    if isinstance(inc.object_value, dict) and isinstance(new_claim.object_value, dict):
                        merged_obj: Any = {**inc.object_value, **new_claim.object_value}
                    else:
                        merged_obj = new_claim.object_value

                    inc_quals = {k: v for k, v in inc.qualifiers.items() if k != "supersession_cue"}
                    new_quals = {k: v for k, v in new_claim.qualifiers.items() if k != "supersession_cue"}
                    merged_quals = {**inc_quals, **new_quals}

                    merged_assertions = [*inc.assertions, *new_claim.assertions]
                    fused = fuse_lineage_opinions([(a.root_origin_id, a.opinion) for a in merged_assertions])
                    patched = inc.model_copy(
                        deep=True,
                        update={
                            "claim_id": new_claim.claim_id,
                            "rev": inc.rev + 1,
                            "object_value": merged_obj,
                            "qualifiers": merged_quals,
                            "surface_text": new_claim.surface_text or inc.surface_text,
                            "t_valid_start": new_claim.t_valid_start,
                            "t_valid_end": inc.t_valid_end,
                            "t_tx_start": now,
                            "t_tx_end": None,
                            "status": ClaimStatus.ACTIVE,
                            "jtms_label": "IN",
                            "json_patch_from": mod_step.patch or [],
                            "assertions": merged_assertions,
                            "opinion": fused,
                            "decision_id": new_claim.decision_id,
                            "embedding": new_claim.embedding or inc.embedding,
                        },
                    )
                    stored_claim = self.store.upsert_claim(patched, functional=is_functional)
                    self.store.add_edge(
                        stored_claim.claim_id,
                        "MODIFIES",
                        inc.claim_id,
                        properties={"json_patch": mod_step.patch or []},
                    )
                    self._rebind_justifications_for_modify(inc.claim_id, stored_claim.claim_id)
                    self._update_source_outcome(ep.source_id, accepted=True)
                    return stored_claim

        if primary == ActionType.REPLACE:
            for step in plan.steps:
                if step.action != ActionType.REPLACE or not step.target_claim_id:
                    continue
                inc = self.store.get_claim(step.target_claim_id)
                if inc is None:
                    continue

                spec_for_inc = self.registry.get(inc.predicate)
                same_val = _claims_value_equal(new_claim, inc, spec_for_inc)
                is_boundary_correction = (
                    (step.supersession_kind == "CORRECTION" or same_val)
                    and _to_utc(new_claim.t_tx_start) > _to_utc(inc.t_tx_start)
                    and _to_utc(new_claim.t_valid_start) > _to_utc(inc.t_valid_start)
                )

                was_accepted_incumbent = inc.status in (
                    ClaimStatus.ACTIVE,
                    ClaimStatus.STALE_DEPENDENCY,
                )
                closed_inc = inc.model_copy(
                    deep=True,
                    update={
                        "status": ClaimStatus.SUPERSEDED,
                        "jtms_label": "OUT",
                        "t_tx_end": now,
                    },
                )
                self.store.upsert_claim(closed_inc, functional=False)

                if is_boundary_correction and was_accepted_incumbent:
                    self._extend_predecessor_boundary(inc, new_claim.t_valid_start, now)
                elif (
                    was_accepted_incumbent
                    and step.supersession_kind == "SUCCESSION"
                    and _to_utc(new_claim.t_valid_start) > _to_utc(inc.t_valid_start)
                ):
                    inc_hist = inc.model_copy(
                        deep=True,
                        update={
                            "claim_id": _new_id("clm"),
                            "rev": inc.rev + 1,
                            "t_valid_end": new_claim.t_valid_start,
                            "t_tx_start": now,
                            "t_tx_end": None,
                            "status": ClaimStatus.ACTIVE,
                            "jtms_label": "IN",
                        },
                    )
                    self.store.upsert_claim(inc_hist, functional=is_functional)
                    self.store.add_edge(
                        new_claim.claim_id,
                        "SUPERSEDES_HIST",
                        inc_hist.claim_id,
                        properties={"origin_claim_id": inc.claim_id},
                    )

                self.store.add_edge(
                    new_claim.claim_id,
                    "SUPERSEDES",
                    inc.claim_id,
                    properties={"kind": "CORRECTION" if is_boundary_correction else (step.supersession_kind or "SUCCESSION")},
                )

            stored_claim = self.store.upsert_claim(new_claim, functional=is_functional)
            self._update_source_outcome(ep.source_id, accepted=True)
            return stored_claim

        # ADD or COEXIST
        if primary == ActionType.COEXIST:
            for step in plan.steps:
                if step.action == ActionType.COEXIST and step.target_claim_id:
                    props: dict[str, Any] = {"reason": step.coexist_reason or "DISJOINT"}
                    if step.scorecard.get("remainder_frames"):
                        props["remainder_frames"] = step.scorecard["remainder_frames"]
                    self.store.add_edge(
                        new_claim.claim_id,
                        "COEXISTS_WITH",
                        step.target_claim_id,
                        properties=props,
                    )
        stored_claim = self.store.upsert_claim(new_claim, functional=is_functional)
        self._update_source_outcome(ep.source_id, accepted=True)
        return stored_claim

    def _extend_predecessor_boundary(
        self,
        closed_inc: Claim,
        new_valid_start: datetime,
        now: datetime,
    ) -> None:
        """Adjust bounded predecessor interval when a retroactive correction shifts effective date."""
        inc_start = _to_utc(closed_inc.t_valid_start)
        for cand in self.store.get_slot_claims(closed_inc.slot_key, include_superseded=False):
            if cand.claim_id == closed_inc.claim_id:
                continue
            if cand.t_valid_end is not None and _to_utc(cand.t_valid_end) == inc_start:
                self.store.upsert_claim(
                    cand.model_copy(
                        deep=True,
                        update={
                            "status": ClaimStatus.SUPERSEDED,
                            "jtms_label": "OUT",
                            "t_tx_end": now,
                        },
                    ),
                    functional=False,
                )
                extended = cand.model_copy(
                    deep=True,
                    update={
                        "claim_id": _new_id("clm"),
                        "rev": cand.rev + 1,
                        "t_valid_end": new_valid_start,
                        "t_tx_start": now,
                        "t_tx_end": None,
                        "status": ClaimStatus.ACTIVE,
                        "jtms_label": "IN",
                    },
                )
                self.store.upsert_claim(extended, functional=False)
                break

    def _rebind_justifications_for_modify(self, old_claim_id: str, new_claim_id: str) -> None:
        for just in self.store.all_justifications():
            if old_claim_id in just.in_claims:
                new_in = [new_claim_id if cid == old_claim_id else cid for cid in just.in_claims]
                self.store.add_justification(
                    Justification(
                        target_claim_id=just.target_claim_id,
                        in_claims=new_in,
                        out_claims=list(just.out_claims),
                        rule_type="MODIFY_REBIND",
                        propagation_weight=just.propagation_weight,
                        is_grounded=just.is_grounded,
                    )
                )
                self.store.add_edge(just.target_claim_id, "DEPENDS_ON", new_claim_id)

    def _update_source_outcome(self, source_id: str, *, accepted: bool) -> None:
        src = self.store.get_source(source_id)
        if src is None:
            return
        updated = update_source_reputation(src, accepted=accepted)
        flagged = self.cusum.record(source_id, rejected=not accepted)
        if flagged and not updated.is_quarantined:
            updated = updated.model_copy(update={"is_quarantined": True})
        self.store.upsert_source(updated)

    def ingest_episode(self, ep: Episode) -> IngestResult:
        """Extract outside the write lock, then commit the episode and its shared JTMS changes."""
        start = time.perf_counter()
        raw_props = self._extract_raw_propositions(ep)
        extraction_ms = round((time.perf_counter() - start) * 1000.0, 3)
        with self._master_lock:
            return self._ingest_propositions(ep, raw_props, extraction_ms)

    def _ingest_propositions(
        self, ep: Episode, raw_props: list[dict[str, Any]], extraction_ms: float
    ) -> IngestResult:
        source = self._ensure_source(ep)
        audit_ids: list[str] = []
        stage_timings_ms = {"S1_extract": extraction_ms}
        claims_out: list[Claim] = []
        decisions_out: list[Decision] = []
        quarantined_out: list[dict[str, Any]] = []
        skipped_out: list[dict[str, Any]] = []
        all_transitions: dict[str, dict[str, Any]] = {}
        all_alerts: list[dict[str, Any]] = []

        episodic_entities: list[Entity] = []

        for raw_prop in raw_props:
            norm = self._normalize_hint(raw_prop, ep)
            modality = norm["modality"]

            if not norm["subject"] or not norm["predicate"] or norm["predicate"] in {"greeting", "small_talk", "chit_chat"}:
                continue

            if modality in _NON_FACT_MODALITIES:
                skipped_info = {
                    "subject": norm["subject"],
                    "predicate": norm["predicate"],
                    "modality": modality,
                    "reason": f"Non-committal modality {modality} excluded from belief store.",
                }
                skipped_out.append(skipped_info)
                aud = self._append_audit(
                    "PROPOSITION_SKIPPED",
                    actor_id=ep.source_id,
                    episode_id=ep.episode_id,
                    payload=skipped_info,
                )
                audit_ids.append(aud.entry_id)
                continue

            if modality == "RETRACTED" and not norm["instruction_in_data"]:
                ent_id = self.store.resolve_canonical_entity_id(norm["subject"])
                pred_name = norm["predicate"].strip().lower()
                for c in self._active_open_claims(at_valid=ep.t_ref):
                    if (c.subject_uri == ent_id and c.predicate.lower() == pred_name
                            and c.context_frame.context_hash == norm["frame"].context_hash
                            and c.t_valid_start <= _to_utc(ep.t_ref)
                            and c.object_value == norm["object_value"]
                            and (c.primary_source_id == ep.source_id
                                 or (ep.channel_auth == "verified"
                                     and ep.authority_tier == AuthorityTier.T1_SYSTEM_OF_RECORD))):
                        self.retract_assertion(c.claim_id, actor_id=ep.source_id, reason="episode_retracted")
                continue

            # Resolve subject entity (Tier 1 -> Tier 2 -> Tier 3 or Pronoun Quarantine)
            subj_res = self.er.resolve(
                norm["subject"],
                at_time=ep.t_ref,
                episodic_entities=episodic_entities,
                episode_id=ep.episode_id,
                source_id=ep.source_id,
                create_if_missing=True,
            )
            if not subj_res.resolved or subj_res.entity_id is None:
                q_item = {
                    "surface": norm["subject"],
                    "predicate": norm["predicate"],
                    "tier": subj_res.tier,
                    "reason": subj_res.reason,
                    "candidates": subj_res.candidates,
                }
                quarantined_out.append(q_item)
                aud = self._append_audit(
                    "ENTITY_QUARANTINED",
                    actor_id=ep.source_id,
                    episode_id=ep.episode_id,
                    payload=q_item,
                )
                audit_ids.append(aud.entry_id)
                continue

            if subj_res.entity is not None:
                episodic_entities.append(subj_res.entity)

            # Register or look up predicate specification
            raw_pred = norm["predicate"] or "related_to"
            existing_spec = self.registry.get(raw_pred)
            schema_provisional = existing_spec is None or existing_spec.provisional
            spec = (
                existing_spec
                if existing_spec is not None
                else self.registry.get_or_register_provisional(raw_pred)
            )

            # Resolve object entity if ValueType.ENTITY
            object_entity_id: str | None = None
            if spec.value_type == ValueType.ENTITY and isinstance(norm["object_value"], str):
                obj_res = self.er.resolve(
                    norm["object_value"],
                    at_time=ep.t_ref,
                    episodic_entities=episodic_entities,
                    episode_id=ep.episode_id,
                    source_id=ep.source_id,
                    create_if_missing=True,
                )
                if obj_res.quarantined:
                    q_item = {
                        "surface": str(norm["object_value"]),
                        "predicate": spec.name,
                        "tier": obj_res.tier,
                        "reason": obj_res.reason,
                        "candidates": obj_res.candidates,
                    }
                    quarantined_out.append(q_item)
                    aud = self._append_audit(
                        "ENTITY_QUARANTINED",
                        actor_id=ep.source_id,
                        episode_id=ep.episode_id,
                        payload=q_item,
                    )
                    audit_ids.append(aud.entry_id)
                    continue
                object_entity_id = obj_res.entity_id
                if obj_res.entity is not None:
                    episodic_entities.append(obj_res.entity)

            injection_flag = norm["instruction_in_data"]
            effective_tier = (
                AuthorityTier.T4_UNVERIFIED_EXTERNAL if injection_flag else ep.authority_tier
            )
            t_valid_start, t_valid_end, u_boost = self._resolve_valid_window(norm, ep, effective_tier)
            opinion = self._build_opinion(source, effective_tier, modality, u_boost)

            surface = norm["surface_text"] or f"{norm['subject']} {spec.name} {norm['object_value']}"
            embedding = self.local_ml.embed([surface])[0]
            tx_now = _to_utc(ep.t_ref)
            for slot_c in self.store.get_slot_claims(
                Claim(
                    subject_uri=subj_res.entity_id,
                    predicate=spec.name,
                    context_frame=norm["frame"],
                ).slot_key,
                include_superseded=False,
            ):
                if _to_utc(slot_c.t_tx_start) > tx_now:
                    tx_now = _to_utc(slot_c.t_tx_start)

            assertion = Assertion(
                episode_id=ep.episode_id,
                source_id=ep.source_id,
                root_origin_id=ep.root_origin_id or ep.source_id,
                authority_tier=effective_tier,
                t_observed=_to_utc(ep.t_ref),
                modality=modality,
                channel_auth=ep.channel_auth,
                opinion=opinion,
                instruction_in_data=injection_flag,
                raw_excerpt=ep.payload,
            )

            incoming_claim = Claim(
                subject_uri=subj_res.entity_id,
                predicate=spec.name,
                object_value=norm["object_value"],
                object_entity_id=object_entity_id,
                qualifiers=norm["qualifiers"],
                surface_text=surface,
                context_frame=norm["frame"],
                t_valid_start=t_valid_start,
                t_valid_end=t_valid_end,
                t_tx_start=tx_now,
                decay_half_life_days=spec.default_half_life_days,
                status=ClaimStatus.ACTIVE,
                jtms_label="IN",
                opinion=opinion,
                authority_tier=effective_tier,
                primary_source_id=ep.source_id,
                root_origin_ids=[ep.root_origin_id or ep.source_id],
                embedding=embedding,
                is_grounded_premise=not bool(norm["dependency_hints"]),
                assertions=[assertion],
                schema_provisional=schema_provisional,
            )
            assertion.claim_id = incoming_claim.claim_id

            # Stage 2: 5-Channel Hybrid Candidate Discovery
            t_s2 = time.perf_counter()
            view_claims = [
                c
                for c in self._active_open_claims(at_valid=incoming_claim.t_valid_start)
                if c.predicate.strip().lower() not in _SLOT_REPAIR_EXEMPT
            ]
            cand_set = self.discoverer.discover(incoming_claim, view_claims)
            stage_timings_ms["S2_discover"] = stage_timings_ms.get("S2_discover", 0.0) + round(
                (time.perf_counter() - t_s2) * 1000.0, 3
            )

            # Stage 3: Tiered Relation Classification
            t_s3 = time.perf_counter()
            relations: list[CandidateRelation] = [
                self.classifier.classify(incoming_claim, cand)
                for cand in cand_set.candidates
            ]
            stage_timings_ms["S3_classify"] = stage_timings_ms.get("S3_classify", 0.0) + round(
                (time.perf_counter() - t_s3) * 1000.0, 3
            )

            # Stage 4: Deterministic Conflict Resolution Calculus
            t_s4 = time.perf_counter()
            integrity_blockers = ["SOURCE_QUARANTINED"] if (source.is_quarantined or self.cusum.is_flagged(ep.source_id)) else None
            plan = resolve_conflict(
                incoming_claim,
                relations,
                policy=self.policy,
                integrity_blockers=integrity_blockers,
                instruction_in_data=injection_flag,
                supersession_cue=bool(norm["supersession_cue"]),
                ref_time=None,
            )

            lead_rel = relations[0] if relations else None
            decision = Decision(
                episode_id=ep.episode_id,
                incoming_claim_id=incoming_claim.claim_id,
                target_claim_ids=[s.target_claim_id for s in plan.steps if s.target_claim_id],
                action=plan.primary_action,
                relation_label=plan.steps[0].relation_label if plan.steps else RelationLabel.ORTHOGONAL,
                margin=plan.margin,
                incoming_score=plan.incoming_score,
                incumbent_score=plan.incumbent_score,
                scorecard=plan.scorecard,
                rationale=plan.rationale,
                json_patch=next((s.patch for s in plan.steps if s.patch), None),
                affected_claim_ids=[s.target_claim_id for s in plan.steps if s.target_claim_id],
                classifier_tier=lead_rel.classifier_tier if lead_rel else "L0_SYMBOLIC",
            )
            incoming_claim.decision_id = decision.decision_id

            is_functional = self.registry.is_functional(spec.name)
            committed = self._apply_plan(
                incoming_claim,
                plan,
                ep,
                is_functional=is_functional,
                now=tx_now,
                audit_ids=audit_ids,
            )
            self.store.save_decision(decision)
            decisions_out.append(decision)
            claims_out.append(committed)

            if (
                ep.structured_hints is None
                and committed.status == ClaimStatus.ACTIVE
                and norm["predicate"].strip().lower() == "name"
                and isinstance(norm["object_value"], str)
                and norm["object_value"].strip()
            ):
                ent = self.store.get_entity(subj_res.entity_id)
                alias_str = norm["object_value"].strip()
                alias_low = alias_str.lower()
                if ent is not None and all(a.normalized != alias_low for a in ent.aliases):
                    updated_ent = ent.model_copy(
                        deep=True,
                        update={
                            "aliases": [
                                *ent.aliases,
                                Alias(
                                    entity_id=ent.entity_id,
                                    surface=alias_str,
                                    normalized=alias_low,
                                    t_valid_start=_to_utc(ep.t_ref),
                                    source_id=ep.source_id,
                                ),
                            ]
                        },
                    )
                    self.store.upsert_entity(updated_ent)


            aud_dec = self._append_audit(
                "CLAIM_DECISION",
                actor_id=ep.source_id,
                claim_id=committed.claim_id,
                decision_id=decision.decision_id,
                episode_id=ep.episode_id,
                payload={
                    "action": decision.action.value,
                    "margin": round(decision.margin, 6),
                    "slot_key": committed.slot_key,
                    "channels": cand_set.channels_summary,
                },
            )
            audit_ids.append(aud_dec.entry_id)
            stage_timings_ms["S4_resolve"] = stage_timings_ms.get("S4_resolve", 0.0) + round(
                (time.perf_counter() - t_s4) * 1000.0, 3
            )

            # Stage 5: JTMS Dependency Wiring, Constraint Alerts, Cascade & Reinstatement
            t_s5 = time.perf_counter()
            if committed.status in {ClaimStatus.ACTIVE, ClaimStatus.DISPUTED}:
                seed_ids = [committed.claim_id]
                alerts = []
                if committed.status == ClaimStatus.ACTIVE:
                    seed_ids.extend(self._wire_dependencies_for_claim(committed, norm["dependency_hints"]))
                    alerts, new_witness_ids = self._materialize_constraint_witnesses(
                        tx_now, ep.episode_id, audit_ids, valid_ref=_to_utc(ep.t_ref),
                    )
                    all_alerts.extend(a.model_dump() for a in alerts)
                    seed_ids.extend(new_witness_ids)
                for step in plan.steps:
                    if step.target_claim_id:
                        seed_ids.append(step.target_claim_id)

                self._sync_jtms_from_store()
                transitions = self.jtms.propagate_change(list(dict.fromkeys(seed_ids)))
                self._persist_jtms_nodes(
                    transitions,
                    actor_id=ep.source_id,
                    episode_id=ep.episode_id,
                    audit_ids=audit_ids,
                )
                all_transitions.update(transitions)

                resolved_witness_ids = [
                    cid
                    for cid, info in transitions.items()
                    if info.get("event_action") == "INVALIDATES"
                    and (c_obj := self.store.get_claim(cid)) is not None
                    and c_obj.predicate == "constraint_violation"
                ]
                repair_transitions = self._attempt_constraint_repair_reinstatement(
                    resolved_witness_ids,
                    alerts,
                    actor_id=ep.source_id,
                    episode_id=ep.episode_id,
                    audit_ids=audit_ids,
                )
                all_transitions.update(repair_transitions)
            stage_timings_ms["S5_jtms"] = stage_timings_ms.get("S5_jtms", 0.0) + round(
                (time.perf_counter() - t_s5) * 1000.0, 3
            )

        return IngestResult(
            episode_id=ep.episode_id,
            claims=claims_out,
            decisions=decisions_out,
            quarantined=quarantined_out,
            skipped=skipped_out,
            jtms_transitions=all_transitions,
            constraint_alerts=all_alerts,
            audit_entry_ids=audit_ids,
            stage_timings_ms=stage_timings_ms,
            state_hash=self.get_state_hash(),
        )

    def retract_assertion(
        self,
        claim_id: str,
        actor_id: str = "system",
        reason: str = "retracted",
        *,
        t_retract: datetime | None = None,
    ) -> dict[str, Any]:
        """Retract claim_id non-destructively, restore superseded predecessors, and propagate JTMS."""
        with self._master_lock:
            return self._retract_assertion(claim_id, actor_id, reason, t_retract=t_retract)

    def _retract_assertion(
        self, claim_id: str, actor_id: str, reason: str, *, t_retract: datetime | None
    ) -> dict[str, Any]:
        target = self.store.get_claim(claim_id)
        if target is None:
            raise KeyError(f"Unknown claim_id: {claim_id}")
        if target.t_tx_end is not None or target.status == ClaimStatus.REJECTED:
            return {
                "retracted_claim_id": claim_id,
                "reinstated_claim_ids": [],
                "jtms_transitions": {},
                "audit_entry_ids": [],
                "state_hash": self.get_state_hash(),
            }

        effective_tx = (
            _to_utc(t_retract)
            if t_retract is not None
            else max(_utc_now(), self._latest_tx_time(), _to_utc(target.t_tx_start))
        )
        if effective_tx < _to_utc(target.t_tx_start):
            raise ValueError("Retraction time precedes the claim's transaction start")

        retracted = target.model_copy(
            deep=True,
            update={
                "status": ClaimStatus.REJECTED,
                "jtms_label": "OUT",
                "t_tx_end": effective_tx,
            },
        )
        self.store.upsert_claim(retracted, functional=False)
        self.store.add_edge(
            claim_id,
            "RETRACTED_BY",
            actor_id,
            properties={"reason": reason, "t_retract": effective_tx.isoformat()},
        )

        # Close any bounded historical intervals created specifically by this claim's succession
        for edge in self.store.get_edges(src_id=claim_id, edge_type="SUPERSEDES_HIST", direction="out"):
            hist = self.store.get_claim(edge.dst_id)
            if hist is not None and hist.t_tx_end is None:
                self.store.upsert_claim(
                    hist.model_copy(
                        deep=True,
                        update={"status": ClaimStatus.SUPERSEDED, "jtms_label": "OUT", "t_tx_end": effective_tx},
                    ),
                    functional=False,
                )

        # Restore direct superseded/modified predecessors and rewire downstream justifications
        reinstated_claim_ids: list[str] = []
        seed_ids: list[str] = [claim_id]
        for edge in self.store.get_edges(src_id=claim_id, direction="out"):
            if edge.edge_type not in {"SUPERSEDES", "MODIFIES"}:
                continue
            prev = self.store.get_claim(edge.dst_id)
            if prev is None:
                continue
            restored = prev.model_copy(
                deep=True,
                update={
                    "claim_id": _new_id("clm"),
                    "rev": prev.rev + 1,
                    "t_tx_start": effective_tx,
                    "t_tx_end": None,
                    "status": ClaimStatus.ACTIVE,
                    "jtms_label": "IN",
                },
            )
            self.store.upsert_claim(restored, functional=self.registry.is_functional(restored.predicate))
            self.store.add_edge(
                restored.claim_id,
                "REINSTATES",
                prev.claim_id,
                properties={"via_retraction_of": claim_id},
            )
            reinstated_claim_ids.append(restored.claim_id)
            seed_ids.append(restored.claim_id)

            # A justification for the retracted value cannot be satisfied by its predecessor.
            for just in self.store.all_justifications():
                if prev.claim_id in just.in_claims:
                    new_in = [restored.claim_id if cid == prev.claim_id else cid for cid in just.in_claims]
                    self.store.add_justification(
                        Justification(
                            target_claim_id=just.target_claim_id,
                            in_claims=new_in,
                            out_claims=list(just.out_claims),
                            rule_type="RETRACTION_REINSTATEMENT",
                            propagation_weight=just.propagation_weight,
                            is_grounded=just.is_grounded,
                        )
                    )
                    self.store.add_edge(just.target_claim_id, "DEPENDS_ON", restored.claim_id)

        audit_ids: list[str] = []
        aud = self._append_audit(
            "ASSERTION_RETRACTED",
            actor_id=actor_id,
            claim_id=claim_id,
            payload={
                "reason": reason,
                "reinstated_claim_ids": reinstated_claim_ids,
            },
        )
        audit_ids.append(aud.entry_id)

        self._sync_jtms_from_store()
        transitions = self.jtms.propagate_change(list(dict.fromkeys(seed_ids)))
        self._persist_jtms_nodes(transitions, actor_id=actor_id, audit_ids=audit_ids)

        return {
            "retracted_claim_id": claim_id,
            "reinstated_claim_ids": reinstated_claim_ids,
            "jtms_transitions": transitions,
            "audit_entry_ids": audit_ids,
            "state_hash": self.get_state_hash(),
        }

    def merge_entities(
        self,
        src_id: str,
        dst_id: str,
        *,
        actor_id: str = "system",
    ) -> EntityMergeResult:
        """Merge src_id into dst_id, audit the lineage edge, and re-adjudicate colliding slots."""
        res = self.er.merge_entities(src_id, dst_id, actor_id=actor_id)
        self._append_audit(
            "ENTITY_MERGED",
            actor_id=actor_id,
            payload=res.model_dump(),
        )

        # Re-adjudicate colliding open active claims across src and dst without mutating closed history
        now = max(_utc_now(), self._latest_tx_time())
        active_touching = [
            c
            for c in self._active_open_claims()
            if c.subject_uri in {res.src_entity_id, res.dst_entity_id}
            and c.t_valid_end is None
            and c.predicate.strip().lower() not in _SLOT_REPAIR_EXEMPT
        ]
        by_pred: dict[str, list[Claim]] = {}
        for claim in active_touching:
            by_pred.setdefault(claim.predicate.strip().lower(), []).append(claim)

        for pred, group in by_pred.items():
            if len(group) < 2 or not self.registry.is_functional(pred):
                continue
            group.sort(key=lambda c: (_to_utc(c.t_valid_start), _to_utc(c.t_tx_start)))
            incumbent = group[0]
            for challenger in group[1:]:
                ch_view = challenger.model_copy(update={"subject_uri": res.dst_entity_id})
                inc_view = incumbent.model_copy(update={"subject_uri": res.dst_entity_id})
                rel = self.classifier.classify(ch_view, inc_view)
                plan = resolve_conflict(ch_view, [CandidateRelation(claim=inc_view, label=rel.label, confidence=rel.confidence, classifier_tier=rel.classifier_tier, patch=rel.patch, rationale=rel.rationale)], policy=self.policy)
                if plan.primary_action == ActionType.REPLACE:
                    self.store.upsert_claim(
                        incumbent.model_copy(
                            deep=True,
                            update={"status": ClaimStatus.SUPERSEDED, "jtms_label": "OUT", "t_tx_end": now},
                        ),
                        functional=False,
                    )
                    self.store.add_edge(
                        challenger.claim_id,
                        "SUPERSEDES",
                        incumbent.claim_id,
                        properties={"reason": "ENTITY_MERGE_READJUDICATION"},
                    )
                    incumbent = challenger
                elif plan.primary_action == ActionType.DISPUTED:
                    for item in (incumbent, challenger):
                        self.store.upsert_claim(
                            item.model_copy(
                                deep=True,
                                update={"status": ClaimStatus.DISPUTED, "jtms_label": "OUT"},
                            ),
                            functional=False,
                        )
                    self.store.add_edge(challenger.claim_id, "CONTRADICTS", incumbent.claim_id)
        return res

    def simulate_change(self, claim_ids: list[str]) -> dict[str, Any]:
        """Execute a non-mutating counterfactual JTMS blast-radius simulation."""
        self._sync_jtms_from_store()
        return copy.deepcopy(self.jtms.simulate_shadow(claim_ids))

    def verify_audit_chain(self) -> tuple[bool, int | None]:
        """Verify SHA-256 hash chain (and Ed25519 signatures if configured) across all ledger entries."""
        return LedgerVerifier.verify_chain(self.store.all_audit_entries(), public_keys=self._public_keys)

    def get_state_hash(self) -> str:
        """Compute deterministic SHA-256 fingerprint of the entire epistemic store state."""
        state = {
            "claims": [
                c.model_dump(mode="json")
                for c in sorted(self.store.all_claims(), key=lambda x: x.claim_id)
            ],
            "entities": [
                e.model_dump(mode="json")
                for e in sorted(self.store.all_entities(), key=lambda x: x.entity_id)
            ],
            "justifications": [
                j.model_dump(mode="json")
                for j in sorted(self.store.all_justifications(), key=lambda x: x.just_id)
            ],
            "edges": [
                ed.model_dump(mode="json")
                for ed in sorted(
                    self.store.get_edges(),
                    key=lambda x: (x.src_id, x.edge_type, x.dst_id),
                )
            ],
            "decisions": [
                d.model_dump(mode="json")
                for d in sorted(self.store.all_decisions(), key=lambda x: x.decision_id)
            ],
            "audit_entries": [
                a.model_dump(mode="json")
                for a in sorted(self.store.all_audit_entries(), key=lambda x: x.seq)
            ],
        }
        return sha256_hex(canonical_json(state))
