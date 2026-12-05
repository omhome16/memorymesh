"""5-channel hybrid candidate discovery including 2-3 hop Horn/denial constraints."""

from __future__ import annotations

import math
import re
from collections import defaultdict, deque
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any

from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import InvalidVersion, Version
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi

from memorymesh.chronos.intervals import TimeInterval, intervals_overlap
from memorymesh.chronos.temporal_parser import resolve_temporal_expression
from memorymesh.domain.models import Claim, ClaimStatus
from memorymesh.domain.registry import ConstraintRule, PredicateRegistry
from memorymesh.frames.lattice import frames_overlap
from memorymesh.providers.local_ml import LocalMLProvider, _fallback_embed_single
from memorymesh.storage.memory_store import MemoryStoreProtocol
from memorymesh.veritas.normalizer import _extract_version

__all__ = [
    "CandidateDiscoverer",
    "CandidateSet",
    "ConstraintAlert",
    "evaluate_constraints",
    "parse_version_specifier",
    "semver_satisfies",
]

_TOKEN_RE = re.compile(r"[a-z0-9_.-]+")
_SPECIFIER_CLAUSE_RE = re.compile(r"(==|!=|<=|>=|~=|<|>)\s*v?(\d+(?:\.\d+)*(?:\.\*)?)")
_ISO_PREFIX_RE = re.compile(r"^\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?)?")


class ConstraintAlert(BaseModel):
    """Multi-hop implicit constraint violation discovered across active claims."""

    constraint_name: str
    kind: str
    severity: str = "ERROR"
    involved_claim_ids: list[str] = Field(default_factory=list)
    involved_entities: list[str] = Field(default_factory=list)
    message: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class CandidateSet(BaseModel):
    """Deduplicated conflict-candidate set bounded at max_candidates (default 64)."""

    candidates: list[Claim] = Field(default_factory=list)
    channel_hits: dict[str, list[str]] = Field(default_factory=dict)
    channels_summary: dict[str, int] = Field(default_factory=dict)
    constraint_alerts: list[ConstraintAlert] = Field(default_factory=list)
    rollback_candidates: list[Claim] = Field(default_factory=list)


def _claim_text(claim: Claim) -> str:
    if claim.surface_text.strip():
        return claim.surface_text.strip()
    return f"{claim.subject_uri} {claim.predicate} {claim.object_value}"


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall((text or "").lower())


def _cosine(v1: Sequence[float], v2: Sequence[float]) -> float:
    if len(v1) != len(v2) or not v1:
        return 0.0
    dot = sum(a * b for a, b in zip(v1, v2))
    n1 = math.sqrt(sum(a * a for a in v1))
    n2 = math.sqrt(sum(b * b for b in v2))
    if n1 <= 1e-12 or n2 <= 1e-12:
        return 0.0
    return dot / (n1 * n2)


def _norm_entity_key(value: Any) -> str:
    return " ".join(str(value or "").strip().lower().split())


def parse_version_specifier(raw_value: Any) -> SpecifierSet | None:
    """Parse a SemVer requirement string (e.g., '<3.11', '>=3.10', '3.10') into SpecifierSet."""
    if raw_value is None:
        return None
    text = str(raw_value).strip()
    if not text:
        return None

    clauses = _SPECIFIER_CLAUSE_RE.findall(text)
    if clauses:
        expr = ",".join(f"{op}{ver}" for op, ver in clauses)
        try:
            return SpecifierSet(expr)
        except InvalidSpecifier:
            return None

    try:
        ver = _extract_version(text)
    except ValueError:
        return None

    parts = ver.release
    if len(parts) >= 2:
        return SpecifierSet(f"=={parts[0]}.{parts[1]}.*")
    return SpecifierSet(f"=={parts[0]}.*")


def semver_satisfies(runtime_raw: Any, constraint_raw: Any) -> bool:
    """Return True iff runtime_raw satisfies the version specifier in constraint_raw."""
    try:
        runtime_ver = _extract_version(runtime_raw)
    except ValueError:
        return True
    spec = parse_version_specifier(constraint_raw)
    if spec is None:
        return True
    return runtime_ver in spec


def _parse_claim_datetime(claim: Claim) -> datetime | None:
    """Extract an exact UTC datetime from a claim's object_value, qualifiers, or t_valid_start."""
    val = claim.object_value
    anchor = claim.t_valid_start
    if anchor.tzinfo is None:
        anchor = anchor.replace(tzinfo=timezone.utc)

    if isinstance(val, dict):
        dt_val = val.get("datetime") or val.get("start_time") or val.get("arrival_time")
        if dt_val:
            parsed = _parse_text_datetime(str(dt_val), anchor)
            if parsed is not None:
                return parsed
        date_part = val.get("date")
        time_part = val.get("time")
        if date_part and time_part:
            parsed = _parse_text_datetime(f"{date_part} {time_part}", anchor)
            if parsed is not None:
                return parsed
        if time_part:
            parsed = _parse_text_datetime(str(time_part), anchor)
            if parsed is not None:
                return parsed
    elif isinstance(val, datetime):
        return val.replace(tzinfo=timezone.utc) if val.tzinfo is None else val.astimezone(timezone.utc)
    elif isinstance(val, str) and val.strip():
        parsed = _parse_text_datetime(val.strip(), anchor)
        if parsed is not None:
            return parsed

    return anchor


def _parse_text_datetime(text: str, anchor: datetime) -> datetime | None:
    cleaned = text.strip()
    if _ISO_PREFIX_RE.match(cleaned):
        try:
            dt = datetime.fromisoformat(cleaned.replace("Z", "+00:00").replace("z", "+00:00"))
            return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
        except ValueError:
            pass
    parsed = resolve_temporal_expression(cleaned, anchor)
    if not parsed.ambiguous:
        return parsed.interval.start
    return None


def _resolve_entity_key(
    surface_or_id: Any,
    store: MemoryStoreProtocol | None,
) -> str:
    raw = str(surface_or_id or "").strip()
    if not raw:
        return ""
    if store is not None:
        resolved = store.resolve_canonical_entity_id(raw)
        if resolved is not None:
            return resolved
    return _norm_entity_key(raw)


def _expand_depends_on_closure(
    claims: Sequence[Claim],
    max_hops: int = 3,
    store: MemoryStoreProtocol | None = None,
) -> dict[str, set[str]]:
    """Build bounded multi-hop dependency map entity_id -> reachable entity_ids."""
    direct: dict[str, set[str]] = defaultdict(set)
    for claim in claims:
        if claim.predicate.strip().lower() == "depends_on":
            target = claim.object_entity_id or _resolve_entity_key(claim.object_value, store)
            if target:
                direct[claim.subject_uri].add(target)

    closure: dict[str, set[str]] = {}
    for src in list(direct.keys()):
        visited: set[str] = set()
        queue: deque[tuple[str, int]] = deque([(src, 0)])
        while queue:
            curr, depth = queue.popleft()
            if depth >= max_hops:
                continue
            for nxt in direct.get(curr, ()):
                if nxt not in visited and nxt != src:
                    visited.add(nxt)
                    queue.append((nxt, depth + 1))
        closure[src] = visited
    return closure


def _matches_target(
    dep_claim: Claim,
    target_claim: Claim,
    store: MemoryStoreProtocol | None,
) -> bool:
    if dep_claim.object_entity_id and dep_claim.object_entity_id == target_claim.subject_uri:
        return True
    dep_key = _resolve_entity_key(dep_claim.object_entity_id or dep_claim.object_value, store)
    tgt_key = _resolve_entity_key(target_claim.subject_uri, store)
    return bool(dep_key and tgt_key and dep_key == tgt_key)


def _eval_version_compat(
    rule: ConstraintRule,
    claims: Sequence[Claim],
    dep_closure: dict[str, set[str]],
    store: MemoryStoreProtocol | None,
    anchor_id: str | None,
) -> list[ConstraintAlert]:
    host_pred = str(rule.condition.get("host_runtime_predicate", "runs_runtime")).lower()
    dep_pred = str(rule.condition.get("dependency_predicate", "uses_library")).lower()
    req_pred = str(rule.condition.get("requirement_predicate", "requires_runtime")).lower()

    hosts = [c for c in claims if c.predicate.strip().lower() == host_pred]
    deps = [c for c in claims if c.predicate.strip().lower() == dep_pred]
    reqs = [c for c in claims if c.predicate.strip().lower() == req_pred]

    alerts: list[ConstraintAlert] = []
    seen_triples: set[tuple[str, str, str]] = set()

    for h in hosts:
        reachable_for_host = {h.subject_uri} | dep_closure.get(h.subject_uri, set())
        for d in deps:
            if d.subject_uri not in reachable_for_host:
                continue
            if not frames_overlap(h.context_frame, d.context_frame):
                continue
            for r in reqs:
                if not _matches_target(d, r, store):
                    continue
                if not frames_overlap(h.context_frame, r.context_frame):
                    continue
                if not frames_overlap(d.context_frame, r.context_frame):
                    continue
                if not (
                    intervals_overlap(
                        TimeInterval(h.t_valid_start, h.t_valid_end),
                        TimeInterval(r.t_valid_start, r.t_valid_end),
                    )
                    and intervals_overlap(
                        TimeInterval(h.t_valid_start, h.t_valid_end),
                        TimeInterval(d.t_valid_start, d.t_valid_end),
                    )
                ):
                    continue

                triple = (h.claim_id, d.claim_id, r.claim_id)
                if triple in seen_triples:
                    continue
                if anchor_id is not None and anchor_id not in triple:
                    continue

                incompat_expr = r.qualifiers.get("incompatible_with") or d.qualifiers.get("incompatible_with")
                violated = not semver_satisfies(h.object_value, r.object_value)
                if not violated and incompat_expr is not None:
                    violated = semver_satisfies(h.object_value, incompat_expr)

                if violated:
                    seen_triples.add(triple)
                    msg = (
                        rule.message_template.format(
                            runtime_version=h.object_value,
                            library=d.object_value,
                            constraint=r.object_value,
                        ).strip()
                        if rule.message_template
                        else f"Runtime {h.object_value} violates {d.object_value} constraint ({r.object_value})."
                    )
                    alerts.append(
                        ConstraintAlert(
                            constraint_name=rule.name,
                            kind=rule.kind,
                            severity=rule.severity,
                            involved_claim_ids=list(triple),
                            involved_entities=[h.subject_uri, r.subject_uri],
                            message=msg,
                            metadata={
                                "runtime": str(h.object_value),
                                "constraint": str(r.object_value),
                            },
                        )
                    )
    return alerts


def _eval_temporal_window(
    rule: ConstraintRule,
    claims: Sequence[Claim],
    anchor_id: str | None,
) -> list[ConstraintAlert]:
    arr_pred = str(rule.condition.get("arrival_predicate", "flight_arrival_time")).lower()
    evt_pred = str(rule.condition.get("event_predicate", "meeting_schedule")).lower()
    min_buf = float(rule.condition.get("min_buffer_minutes", 45))
    same_day = bool(rule.condition.get("same_day_context", True))

    arrivals = [c for c in claims if c.predicate.strip().lower() == arr_pred]
    events = [c for c in claims if c.predicate.strip().lower() == evt_pred]

    alerts: list[ConstraintAlert] = []
    seen_pairs: set[tuple[str, str]] = set()

    for arr in arrivals:
        arr_dt = _parse_claim_datetime(arr)
        if arr_dt is None:
            continue
        for evt in events:
            if not frames_overlap(arr.context_frame, evt.context_frame):
                continue
            pair = (arr.claim_id, evt.claim_id)
            if pair in seen_pairs:
                continue
            if anchor_id is not None and anchor_id not in pair:
                continue

            evt_dt = _parse_claim_datetime(evt)
            if evt_dt is None:
                continue
            if same_day and arr_dt.date() != evt_dt.date() and abs((evt_dt - arr_dt).total_seconds()) > 86400:
                continue

            buffer_minutes = (evt_dt - arr_dt).total_seconds() / 60.0
            if buffer_minutes < min_buf:
                seen_pairs.add(pair)
                msg = (
                    rule.message_template.format(
                        arrival_time=arr_dt.isoformat(),
                        min_buffer_minutes=int(min_buf),
                        event=evt.surface_text or evt.subject_uri,
                    ).strip()
                    if rule.message_template
                    else f"Arrival {arr_dt.isoformat()} leaves {buffer_minutes:.1f}m (< {min_buf}m) before event."
                )
                alerts.append(
                    ConstraintAlert(
                        constraint_name=rule.name,
                        kind=rule.kind,
                        severity=rule.severity,
                        involved_claim_ids=list(pair),
                        involved_entities=[arr.subject_uri, evt.subject_uri],
                        message=msg,
                        metadata={"buffer_minutes": round(buffer_minutes, 2)},
                    )
                )
    return alerts


def evaluate_constraints(
    claims: Sequence[Claim],
    registry: PredicateRegistry,
    store: MemoryStoreProtocol | None = None,
    *,
    anchor_claim: Claim | None = None,
) -> list[ConstraintAlert]:
    """Evaluate all declarative ConstraintRules in registry over the given claim set."""
    all_claims = list(claims)
    if anchor_claim is not None and all(c.claim_id != anchor_claim.claim_id for c in all_claims):
        all_claims.append(anchor_claim)

    dep_closure = _expand_depends_on_closure(all_claims, max_hops=3, store=store)
    anchor_id = anchor_claim.claim_id if anchor_claim is not None else None

    alerts: list[ConstraintAlert] = []
    for rule in registry.constraints:
        if rule.kind == "version_compat":
            alerts.extend(_eval_version_compat(rule, all_claims, dep_closure, store, anchor_id))
        elif rule.kind == "temporal_window":
            alerts.extend(_eval_temporal_window(rule, all_claims, anchor_id))
    return alerts


class CandidateDiscoverer:
    """5-channel hybrid conflict candidate discovery capped deterministically at max_candidates."""

    def __init__(
        self,
        registry: PredicateRegistry,
        store: MemoryStoreProtocol | None = None,
        local_ml: LocalMLProvider | None = None,
        *,
        max_candidates: int = 64,
        dense_top_k: int = 20,
        dense_threshold: float = 0.40,
        lexical_top_k: int = 20,
    ) -> None:
        self.registry = registry
        self.store = store
        self.local_ml = local_ml
        self.max_candidates = int(max_candidates)
        self.dense_top_k = int(dense_top_k)
        self.dense_threshold = float(dense_threshold)
        self.lexical_top_k = int(lexical_top_k)

    def _ensure_embeddings(self, claims: Sequence[Claim]) -> list[list[float]]:
        missing_indices: list[int] = []
        missing_texts: list[str] = []
        vectors: list[list[float] | None] = []

        for idx, claim in enumerate(claims):
            if claim.embedding:
                vectors.append(claim.embedding)
            else:
                vectors.append(None)
                missing_indices.append(idx)
                missing_texts.append(_claim_text(claim))

        if missing_texts:
            computed = (
                self.local_ml.embed(missing_texts)
                if self.local_ml is not None
                else [_fallback_embed_single(t) for t in missing_texts]
            )
            for idx, vec in zip(missing_indices, computed):
                vectors[idx] = vec

        return [v if v is not None else _fallback_embed_single("") for v in vectors]

    def _channel_a_exact_slot(self, new_claim: Claim, view_claims: Sequence[Claim]) -> list[Claim]:
        pred_norm = new_claim.predicate.strip().lower()
        exclusive = self.registry.exclusive_predicates(pred_norm)
        target_preds = {pred_norm} | exclusive
        return [
            c
            for c in view_claims
            if c.slot_key == new_claim.slot_key
            or (
                c.subject_uri == new_claim.subject_uri
                and c.predicate.strip().lower() in target_preds
            )
        ]

    def _channel_b_neighborhood(self, new_claim: Claim, view_claims: Sequence[Claim]) -> list[Claim]:
        anchor_entities = {new_claim.subject_uri}
        if new_claim.object_entity_id:
            anchor_entities.add(new_claim.object_entity_id)

        if self.store is not None:
            for ent_id in list(anchor_entities):
                for edge in self.store.get_edges(node_id=ent_id, direction="both"):
                    if edge.src_id.startswith(("ent_", "entity_")):
                        anchor_entities.add(edge.src_id)
                    if edge.dst_id.startswith(("ent_", "entity_")):
                        anchor_entities.add(edge.dst_id)

        return [
            c
            for c in view_claims
            if c.subject_uri in anchor_entities
            or (c.object_entity_id is not None and c.object_entity_id in anchor_entities)
        ]

    def _channel_c_dense(self, new_claim: Claim, view_claims: Sequence[Claim]) -> list[Claim]:
        if not view_claims:
            return []
        query_vec = (
            new_claim.embedding
            if new_claim.embedding
            else self._ensure_embeddings([new_claim])[0]
        )
        cand_vecs = self._ensure_embeddings(view_claims)
        scored = [
            (_cosine(query_vec, vec), claim)
            for claim, vec in zip(view_claims, cand_vecs)
        ]
        scored = [item for item in scored if item[0] >= self.dense_threshold]
        scored.sort(key=lambda item: (item[0], item[1].claim_id), reverse=True)
        return [claim for _, claim in scored[: self.dense_top_k]]

    def _channel_d_lexical(self, new_claim: Claim, view_claims: Sequence[Claim]) -> list[Claim]:
        if not view_claims:
            return []
        query_tokens = _tokenize(_claim_text(new_claim))
        if not query_tokens:
            return []

        corpus_tokens = [_tokenize(_claim_text(c)) for c in view_claims]
        bm25 = BM25Okapi(corpus_tokens)
        bm25_scores = bm25.get_scores(query_tokens)

        q_set = set(query_tokens)
        scored: list[tuple[float, Claim]] = []
        for idx, claim in enumerate(view_claims):
            doc_set = set(corpus_tokens[idx])
            overlap = len(q_set & doc_set)
            if overlap == 0:
                continue
            jaccard = overlap / max(1, len(q_set | doc_set))
            combined = max(0.0, float(bm25_scores[idx])) + jaccard
            scored.append((combined, claim))

        scored.sort(key=lambda item: (item[0], item[1].claim_id), reverse=True)
        return [claim for _, claim in scored[: self.lexical_top_k]]

    def _channel_e_multihop(
        self, new_claim: Claim, view_claims: Sequence[Claim]
    ) -> tuple[list[Claim], list[ConstraintAlert]]:
        alerts = evaluate_constraints(
            view_claims,
            self.registry,
            store=self.store,
            anchor_claim=new_claim,
        )
        by_id = {c.claim_id: c for c in view_claims}
        hit_ids: list[str] = []
        for alert in alerts:
            for cid in alert.involved_claim_ids:
                if cid != new_claim.claim_id and cid in by_id:
                    hit_ids.append(cid)

        # Also check HornRule multi-hop closure (e.g. depends_on -> uses_library)
        for rule in self.registry.rules:
            if new_claim.predicate.strip().lower() not in rule.body_predicates and (
                new_claim.predicate.strip().lower() != rule.head_predicate
            ):
                continue
            dep_closure = _expand_depends_on_closure(
                [*view_claims, new_claim],
                max_hops=min(3, rule.max_hops),
                store=self.store,
            )
            reachable = dep_closure.get(new_claim.subject_uri, set())
            if reachable:
                for c in view_claims:
                    if c.subject_uri in reachable:
                        hit_ids.append(c.claim_id)

        unique_hits: list[Claim] = []
        seen: set[str] = set()
        for cid in hit_ids:
            if cid not in seen and cid in by_id:
                seen.add(cid)
                unique_hits.append(by_id[cid])
        return unique_hits, alerts

    def discover(
        self,
        new_claim: Claim,
        view_claims: Sequence[Claim],
    ) -> CandidateSet:
        """Run 5-channel discovery over view_claims and return deduplicated CandidateSet."""
        pool = [c for c in view_claims if c.claim_id != new_claim.claim_id]

        ch_a = self._channel_a_exact_slot(new_claim, pool)
        ch_b = self._channel_b_neighborhood(new_claim, pool)
        ch_e, alerts = self._channel_e_multihop(new_claim, pool)
        ch_d = self._channel_d_lexical(new_claim, pool)
        ch_c = self._channel_c_dense(new_claim, pool)

        channel_hits: dict[str, list[str]] = {}
        ordered_claims: list[Claim] = []
        seen_ids: set[str] = set()

        def _collect(channel_name: str, items: Sequence[Claim]) -> None:
            for item in items:
                channel_hits.setdefault(item.claim_id, [])
                if channel_name not in channel_hits[item.claim_id]:
                    channel_hits[item.claim_id].append(channel_name)
                if item.claim_id not in seen_ids and len(ordered_claims) < self.max_candidates:
                    seen_ids.add(item.claim_id)
                    ordered_claims.append(item)

        _collect("A_EXACT_SLOT", ch_a)
        _collect("B_NEIGHBORHOOD", ch_b)
        _collect("E_MULTIHOP", ch_e)
        _collect("D_LEXICAL", ch_d)
        _collect("C_DENSE", ch_c)

        rollback_candidates: list[Claim] = []
        if self.store is not None:
            slot_history = self.store.get_slot_claims(new_claim.slot_key, include_superseded=True)
            rollback_candidates = [
                c
                for c in slot_history
                if c.claim_id != new_claim.claim_id and c.status == ClaimStatus.SUPERSEDED
            ]

        return CandidateSet(
            candidates=ordered_claims,
            channel_hits={cid: channel_hits[cid] for cid in seen_ids},
            channels_summary={
                "A_EXACT_SLOT": len(ch_a),
                "B_NEIGHBORHOOD": len(ch_b),
                "C_DENSE": len(ch_c),
                "D_LEXICAL": len(ch_d),
                "E_MULTIHOP": len(ch_e),
            },
            constraint_alerts=alerts,
            rollback_candidates=rollback_candidates,
        )
