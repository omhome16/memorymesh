"""View-gated hybrid retrieval, Trust-Weighted SciPy PPR, ProofCertificates, and Epistemic Debt."""

from __future__ import annotations

import math
import re
import time
from collections import deque
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any

import numpy as np
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi
from scipy.sparse import csr_matrix

from memorymesh.domain.models import (
    AuditEntry,
    Claim,
    ClaimStatus,
    ContextFrame,
    Decision,
    Justification,
    ProofCertificate,
    QueryMode,
    QuerySpec,
)
from memorymesh.domain.registry import PredicateRegistry
from memorymesh.frames.lattice import context_fit, frame_specificity, frame_subsumes, frames_overlap
from memorymesh.nexus.jtms import JTMSEngine, JTMSNode
from memorymesh.provenance.ledger import GENESIS_HASH, LedgerChain
from memorymesh.provenance.subjective_logic import age_opinion
from memorymesh.providers.llm_router import LLMRouter
from memorymesh.providers.local_ml import LocalMLProvider, _fallback_embed_single
from memorymesh.storage.memory_store import MemoryStoreProtocol, claim_matches_visible

__all__ = [
    "EpistemicRetriever",
    "RetrievalResult",
    "RetrievedClaim",
]

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._\-][a-z0-9]+)*")
_INVALID_CHANNEL_AUTH = frozenset({"invalid", "forged", "revoked", "quarantined", "banned"})
_STALE_TRUST_PENALTY = 0.40
_DISPUTED_TRUST_PENALTY = 0.75
_QUARANTINE_TRUST_PENALTY = 0.25
_PPR_DAMPING = 0.85


def _utc_now() -> datetime:
    """Return current timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


def _to_utc(value: datetime | None) -> datetime | None:
    """Normalize optional datetime values to timezone-aware UTC."""
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _tokenize(text: str) -> list[str]:
    """Tokenize text while preserving exact dotted versions (3.11 vs 3.1.1) and IDs."""
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text.lower()):
        tokens.append(raw)
        if ("_" in raw or "-" in raw) and any(ch.isalpha() for ch in raw):
            for part in re.split(r"[_\-]+", raw):
                if part and part != raw:
                    tokens.append(part)
    return tokens


class RetrievedClaim(BaseModel):
    """Ranked retrieved belief accompanied by score breakdown, proof certificate, and warnings."""

    claim: Claim
    score: float
    score_breakdown: dict[str, float] = Field(default_factory=dict)
    certificate: ProofCertificate
    warnings: list[str] = Field(default_factory=list)


class RetrievalResult(BaseModel):
    """Complete view-gated retrieval response across all 6 epistemic query modes."""

    query: QuerySpec
    mode: QueryMode
    claims: list[RetrievedClaim] = Field(default_factory=list)
    leak_count: int = 0
    epistemic_debt: float = 0.0
    synthesized_answer: str | None = None
    warnings: list[str] = Field(default_factory=list)
    ledger_root_hash: str = ""
    latency_ms: float = 0.0
    diff_summary: dict[str, Any] = Field(default_factory=dict)
    blast_radius: dict[str, Any] = Field(default_factory=dict)
    explanations: dict[str, Any] = Field(default_factory=dict)


class EpistemicRetriever:
    """Zero-leakage bi-temporal retriever with Trust-Weighted PPR, ProofCertificates, and Debt."""

    def __init__(
        self,
        store: MemoryStoreProtocol,
        registry: PredicateRegistry,
        local_ml: LocalMLProvider | None = None,
        llm_router: LLMRouter | None = None,
        ledger: LedgerChain | None = None,
        jtms: JTMSEngine | None = None,
    ) -> None:
        self.store = store
        self.registry = registry
        self.local_ml = local_ml
        self.llm_router = llm_router
        self.ledger = ledger
        self._jtms = jtms

    def _base_statuses(self, spec: QuerySpec) -> set[ClaimStatus]:
        statuses = {
            ClaimStatus.ACTIVE,
            ClaimStatus.MODIFIED,
            ClaimStatus.STALE_DEPENDENCY,
        }
        if spec.include_disputed:
            statuses.add(ClaimStatus.DISPUTED)
        return statuses

    def _resolve_view_params(
        self,
        spec: QuerySpec,
        *,
        now: datetime | None = None,
    ) -> tuple[datetime | None, datetime, set[ClaimStatus]]:
        """Resolve (t_valid, t_tx, allowed_statuses) for spec.mode without ever allowing REJECTED."""
        ref_now = _to_utc(now) or _utc_now()
        statuses = self._base_statuses(spec)

        if spec.mode in (QueryMode.PRESENT, QueryMode.BLAST_RADIUS):
            t_valid = _to_utc(spec.t_valid) or ref_now
            t_tx = _to_utc(spec.t_tx) or ref_now
            return t_valid, t_tx, statuses

        if spec.mode == QueryMode.AS_OF:
            t_valid = _to_utc(spec.t_valid) or ref_now
            t_tx = _to_utc(spec.t_tx) or ref_now
            if spec.t_valid is not None:
                statuses.add(ClaimStatus.SUPERSEDED)
            return t_valid, t_tx, statuses

        if spec.mode == QueryMode.AUDIT:
            t_tx = _to_utc(spec.t_tx) or ref_now
            if spec.t_valid is not None:
                t_valid: datetime | None = _to_utc(spec.t_valid)
            elif spec.t_tx is not None:
                t_valid = None
            else:
                t_valid = ref_now
            if spec.t_valid is not None or spec.t_tx is not None:
                statuses.add(ClaimStatus.SUPERSEDED)
            return t_valid, t_tx, statuses

        if spec.mode == QueryMode.EXPLAIN:
            t_valid = _to_utc(spec.t_valid) or ref_now
            t_tx = _to_utc(spec.t_tx) or ref_now
            if spec.t_valid is not None or spec.t_tx is not None:
                statuses.add(ClaimStatus.SUPERSEDED)
            return t_valid, t_tx, statuses

        # QueryMode.DIFF target snapshot (at spec.t_tx or ref_now)
        t_tx = _to_utc(spec.t_tx) or ref_now
        t_valid = _to_utc(spec.t_valid) or t_tx
        if spec.t_valid is not None:
            statuses.add(ClaimStatus.SUPERSEDED)
        return t_valid, t_tx, statuses

    def assert_visible(
        self,
        claims: Sequence[Claim],
        spec: QuerySpec,
        *,
        now: datetime | None = None,
    ) -> tuple[list[Claim], int]:
        """Enforce I2 Zero-Leakage Gate over claims and return (passed_claims, leak_count)."""
        t_valid, t_tx, allowed_statuses = self._resolve_view_params(spec, now=now)
        passed: list[Claim] = []
        leak_count = 0
        for claim in claims:
            if claim.status == ClaimStatus.REJECTED:
                leak_count += 1
                continue
            if claim.status not in allowed_statuses:
                leak_count += 1
                continue
            if not claim_matches_visible(
                claim,
                t_valid=t_valid,
                t_tx=t_tx,
                frame=spec.frame,
                statuses=allowed_statuses,
            ):
                leak_count += 1
                continue
            passed.append(claim)
        return passed, leak_count

    def visible_claims(self, spec: QuerySpec, *, now: datetime | None = None) -> tuple[list[Claim], int]:
        """Fetch and validate the complete temporal and contextual view before ranking."""
        now = now or _utc_now()
        t_valid, t_tx, statuses = self._resolve_view_params(spec, now=now)
        pool = self.store.query_visible(t_valid=t_valid, t_tx=t_tx, frame=spec.frame, statuses=statuses)
        return self.assert_visible(pool, spec, now=now)

    def _current_ledger_root_hash(self) -> str:
        """Return latest SHA-256 audit ledger hash or GENESIS when empty."""
        if self.ledger is not None:
            return self.ledger.root_hash
        entries = self.store.all_audit_entries()
        return entries[-1].entry_hash if entries else GENESIS_HASH

    def _resolve_entity_key(self, raw_id: str, cache: dict[str, str]) -> str:
        """Resolve entity ID/alias to canonical lowercase key with per-query memoization."""
        cleaned = raw_id.strip()
        if not cleaned:
            return ""
        if cleaned in cache:
            return cache[cleaned]
        resolved = self.store.resolve_canonical_entity_id(cleaned)
        canon = (resolved or cleaned).strip().lower()
        cache[cleaned] = canon
        return canon

    def _claim_document_text(self, claim: Claim, entity_cache: dict[str, str]) -> str:
        """Build rich canonical searchable text for a claim using resolved entities & frame."""
        parts: list[str] = []
        if claim.surface_text:
            parts.append(claim.surface_text)
        subj_entity = self.store.get_entity(claim.subject_uri)
        if subj_entity is not None:
            if subj_entity.canonical_name:
                parts.append(subj_entity.canonical_name)
            parts.extend(alias.surface for alias in subj_entity.aliases if alias.surface)
        else:
            parts.append(claim.subject_uri)

        if claim.object_entity_id:
            obj_entity = self.store.get_entity(claim.object_entity_id)
            if obj_entity is not None and obj_entity.canonical_name:
                parts.append(obj_entity.canonical_name)
            else:
                parts.append(claim.object_entity_id)

        parts.append(claim.predicate)
        parts.append(claim.predicate.replace("_", " "))
        if claim.object_value is not None:
            parts.append(str(claim.object_value))
        for q_key, q_val in sorted(claim.qualifiers.items()):
            parts.append(f"{q_key} {q_val}")
        for f_key, f_val in sorted(claim.context_frame.dimensions.items()):
            parts.append(f"{f_key}={f_val} {f_val}")

        canon = self._resolve_entity_key(claim.subject_uri, entity_cache)
        if canon:
            parts.append(canon)
        return " ".join(part for part in parts if part)

    def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed texts using LocalMLProvider when available, else deterministic hash fallback."""
        if not texts:
            return []
        if self.local_ml is not None:
            try:
                vectors = self.local_ml.embed(texts)
                if len(vectors) == len(texts):
                    return vectors
            except Exception:  # noqa: BLE001
                pass
        return [_fallback_embed_single(text) for text in texts]

    def _compute_dense_scores(
        self,
        spec: QuerySpec,
        claims: Sequence[Claim],
        doc_texts: Sequence[str],
    ) -> list[float]:
        """Compute normalized cosine similarity over visible claims in [0.0, 1.0]."""
        if not claims:
            return []
        q_text = " ".join(
            part
            for part in (
                spec.query_text,
                " ".join(spec.entities),
                " ".join(spec.predicate_hints),
            )
            if part
        )
        q_vec_list = self._embed_texts([q_text])[0]
        q_arr = np.asarray(q_vec_list, dtype=np.float64)
        q_norm = float(np.linalg.norm(q_arr))
        dim = len(q_vec_list)

        missing_indices: list[int] = []
        missing_texts: list[str] = []
        claim_vecs: list[list[float] | None] = []
        for idx, claim in enumerate(claims):
            if claim.embedding is not None and len(claim.embedding) == dim:
                claim_vecs.append(claim.embedding)
            else:
                claim_vecs.append(None)
                missing_indices.append(idx)
                missing_texts.append(doc_texts[idx])

        if missing_texts:
            embedded = self._embed_texts(missing_texts)
            for pos, vec in zip(missing_indices, embedded):
                claim_vecs[pos] = vec

        raw_scores: list[float] = []
        for vec in claim_vecs:
            if vec is None or q_norm <= 1e-12:
                raw_scores.append(0.0)
                continue
            c_arr = np.asarray(vec, dtype=np.float64)
            c_norm = float(np.linalg.norm(c_arr))
            if c_norm <= 1e-12:
                raw_scores.append(0.0)
                continue
            cos = float(np.dot(q_arr, c_arr) / (q_norm * c_norm))
            raw_scores.append(max(0.0, min(1.0, cos)))

        max_s = max(raw_scores)
        if max_s <= 1e-12:
            return [0.0] * len(raw_scores)
        return [r / max_s for r in raw_scores]

    def _compute_bm25_scores(
        self,
        spec: QuerySpec,
        doc_texts: Sequence[str],
    ) -> list[float]:
        """Compute normalized BM25Okapi lexical scores preserving exact version/ID tokens."""
        if not doc_texts:
            return []
        tokenized_docs = [_tokenize(doc) or ["empty"] for doc in doc_texts]
        query_str = " ".join(
            part
            for part in (
                spec.query_text,
                " ".join(spec.entities),
                " ".join(spec.predicate_hints),
            )
            if part
        )
        query_tokens = _tokenize(query_str)
        if not query_tokens:
            return [0.0] * len(doc_texts)

        bm25 = BM25Okapi(tokenized_docs)
        # Ensure small visible pools (N <= 3) never yield negative/zero IDF on rare tokens.
        term_df: dict[str, int] = {}
        for doc_tokens in tokenized_docs:
            for term in set(doc_tokens):
                term_df[term] = term_df.get(term, 0) + 1
        for term, freq in term_df.items():
            if bm25.idf.get(term, 0.0) <= 0.0:
                bm25.idf[term] = math.log(1.0 + (bm25.corpus_size - freq + 0.5) / (freq + 0.5))

        raw = [max(0.0, float(val)) for val in bm25.get_scores(query_tokens)]
        max_raw = max(raw) if raw else 0.0
        if max_raw <= 1e-12:
            return [0.0] * len(doc_texts)
        return [val / max_raw for val in raw]

    def _compute_trust_and_warnings(
        self,
        claim: Claim,
        ref_time: datetime,
    ) -> tuple[float, list[str], bool]:
        """Compute aged Subjective Logic trust factor, explicit warnings, and source auth."""
        elapsed_days = max(0.0, (ref_time - claim.t_valid_start).total_seconds() / 86400.0)
        half_life = claim.decay_half_life_days
        if half_life is None:
            pred_spec = self.registry.get(claim.predicate)
            if pred_spec is not None:
                half_life = pred_spec.default_half_life_days

        aged = age_opinion(claim.opinion, elapsed_days=elapsed_days, half_life_days=half_life)
        trust = float(aged.projected_probability)
        warnings: list[str] = []
        source_authorized = True

        src = self.store.get_source(claim.primary_source_id)
        if src is not None and src.is_quarantined:
            source_authorized = False
            trust *= _QUARANTINE_TRUST_PENALTY
            warnings.append(f"QUARANTINED_SOURCE: source '{claim.primary_source_id}' is quarantined")

        for assertion in claim.assertions:
            auth = assertion.channel_auth.strip().lower()
            if auth in _INVALID_CHANNEL_AUTH or assertion.instruction_in_data:
                source_authorized = False
                warnings.append(
                    f"UNTRUSTED_ASSERTION: assertion '{assertion.assertion_id}' failed channel auth"
                )
                break

        if claim.status == ClaimStatus.STALE_DEPENDENCY:
            trust *= _STALE_TRUST_PENALTY
            warnings.append(
                f"STALE_DEPENDENCY: upstream dependency invalidated; trust penalized (x{_STALE_TRUST_PENALTY:.2f})"
            )
        elif claim.status == ClaimStatus.DISPUTED:
            trust *= _DISPUTED_TRUST_PENALTY
            warnings.append(
                f"DISPUTED: unresolved epistemic conflict on slot '{claim.slot_key}'; "
                f"trust penalized (x{_DISPUTED_TRUST_PENALTY:.2f})"
            )

        return trust, warnings, source_authorized

    def _compute_ppr_scores(
        self,
        spec: QuerySpec,
        claims: Sequence[Claim],
        doc_texts: Sequence[str],
        trust_scores: Sequence[float],
        entity_cache: dict[str, str],
    ) -> list[float]:
        """Run Trust-Weighted SciPy Personalized PageRank (d=0.85) over visible claims only."""
        if not claims:
            return []

        node_to_idx: dict[str, int] = {}

        def _node_idx(key: str) -> int:
            idx = node_to_idx.get(key)
            if idx is None:
                idx = len(node_to_idx)
                node_to_idx[key] = idx
            return idx

        visible_ids = {c.claim_id for c in claims}
        trust_by_id = {c.claim_id: max(1e-3, float(t)) for c, t in zip(claims, trust_scores)}
        claim_node_indices: list[int] = []
        edge_weights: dict[tuple[int, int], float] = {}

        def _add_bidir(u_idx: int, v_idx: int, weight: float) -> None:
            if u_idx == v_idx or weight <= 0.0:
                return
            edge_weights[(u_idx, v_idx)] = edge_weights.get((u_idx, v_idx), 0.0) + weight
            edge_weights[(v_idx, u_idx)] = edge_weights.get((v_idx, u_idx), 0.0) + weight

        for claim, w_c in zip(claims, trust_scores):
            c_idx = _node_idx(f"claim:{claim.claim_id}")
            claim_node_indices.append(c_idx)
            weight = max(1e-3, float(w_c))
            subj_key = self._resolve_entity_key(claim.subject_uri, entity_cache)
            if subj_key:
                _add_bidir(_node_idx(f"entity:{subj_key}"), c_idx, weight)
            if claim.object_entity_id:
                obj_key = self._resolve_entity_key(claim.object_entity_id, entity_cache)
                if obj_key:
                    _add_bidir(c_idx, _node_idx(f"entity:{obj_key}"), weight)

        # Restrict claim-claim epistemic diffusion strictly to visible claims.
        for just in self.store.all_justifications():
            if just.target_claim_id not in visible_ids:
                continue
            dst_idx = node_to_idx[f"claim:{just.target_claim_id}"]
            for dep_id in just.in_claims:
                if dep_id in visible_ids:
                    src_idx = node_to_idx[f"claim:{dep_id}"]
                    w = max(1e-3, float(just.propagation_weight) * trust_by_id[dep_id])
                    _add_bidir(src_idx, dst_idx, w)

        for edge in self.store.get_edges():
            if edge.edge_type not in {"DEPENDS_ON", "DERIVED_FROM", "CORROBORATES"}:
                continue
            if edge.src_id in visible_ids and edge.dst_id in visible_ids:
                u_idx = node_to_idx[f"claim:{edge.src_id}"]
                v_idx = node_to_idx[f"claim:{edge.dst_id}"]
                w = max(1e-3, 0.5 * (trust_by_id[edge.src_id] + trust_by_id[edge.dst_id]))
                _add_bidir(u_idx, v_idx, w)

        n_nodes = len(node_to_idx)
        if n_nodes == 0:
            return []

        rows: list[int] = []
        cols: list[int] = []
        data: list[float] = []
        out_sums = np.zeros(n_nodes, dtype=np.float64)
        for (src_idx, _), w in edge_weights.items():
            out_sums[src_idx] += w

        for (src_idx, dst_idx), w in edge_weights.items():
            denom = out_sums[src_idx]
            if denom > 0.0:
                rows.append(dst_idx)
                cols.append(src_idx)
                data.append(w / denom)

        transition = csr_matrix((data, (rows, cols)), shape=(n_nodes, n_nodes), dtype=np.float64)
        dangling_mask = out_sums <= 0.0

        personalization = np.zeros(n_nodes, dtype=np.float64)
        for raw_ent in spec.entities:
            ent_key = self._resolve_entity_key(raw_ent, entity_cache)
            ent_node = node_to_idx.get(f"entity:{ent_key}")
            if ent_node is not None:
                personalization[ent_node] += 2.0

        query_toks = set(_tokenize(spec.query_text))
        hint_preds = {h.strip().lower() for h in spec.predicate_hints if h.strip()}
        for claim, doc, w_c, c_idx in zip(claims, doc_texts, trust_scores, claim_node_indices):
            doc_toks = set(_tokenize(doc))
            overlap = (len(query_toks & doc_toks) / len(query_toks)) if query_toks else 0.0
            pred_bonus = 0.5 if claim.predicate.lower() in hint_preds else 0.0
            seed_weight = (overlap + pred_bonus) * max(0.05, float(w_c))
            personalization[c_idx] += seed_weight

        if float(personalization.sum()) <= 1e-12:
            for claim, w_c, c_idx in zip(claims, trust_scores, claim_node_indices):
                personalization[c_idx] = max(0.05, float(w_c))

        personalization /= float(personalization.sum())

        rank = personalization.copy()
        for _ in range(100):
            dangling_mass = float(rank[dangling_mask].sum()) if np.any(dangling_mask) else 0.0
            next_rank = (
                _PPR_DAMPING * (transition @ rank + dangling_mass * personalization)
                + (1.0 - _PPR_DAMPING) * personalization
            )
            if float(np.linalg.norm(next_rank - rank, ord=1)) < 1e-8:
                rank = next_rank
                break
            rank = next_rank

        raw_claim_ppr = [max(0.0, float(rank[c_idx])) for c_idx in claim_node_indices]
        max_ppr = max(raw_claim_ppr) if raw_claim_ppr else 0.0
        if max_ppr <= 1e-12:
            return [0.0] * len(claims)
        return [val / max_ppr for val in raw_claim_ppr]

    def _compute_context_score(self, claim_frame: ContextFrame, query_frame: ContextFrame) -> float:
        """Compute context fit + specificity bonus favoring specific covering frames (shadowing)."""
        fit = context_fit(claim_frame, query_frame)
        if fit <= 0.0:
            return 0.0
        spec_score = frame_specificity(claim_frame)
        subsumes = frame_subsumes(claim_frame, query_frame)
        exact_bonus = 0.15 if claim_frame.context_hash == query_frame.context_hash else 0.0
        spec_term = spec_score if subsumes else fit * spec_score
        return min(1.0, 0.50 * fit + 0.35 * spec_term + exact_bonus)

    def _score_visible_claims(
        self,
        spec: QuerySpec,
        visible_claims: Sequence[Claim],
        ref_time: datetime,
        *,
        view_now: datetime | None = None,
    ) -> list[RetrievedClaim]:
        """Score, build ProofCertificates, and rank view-filtered claims."""
        if not visible_claims:
            return []

        entity_cache: dict[str, str] = {}
        doc_texts = [self._claim_document_text(c, entity_cache) for c in visible_claims]
        dense_scores = self._compute_dense_scores(spec, visible_claims, doc_texts)
        bm25_scores = self._compute_bm25_scores(spec, doc_texts)

        trust_tuples = [self._compute_trust_and_warnings(c, ref_time) for c in visible_claims]
        trust_scores = [item[0] for item in trust_tuples]
        ppr_scores = self._compute_ppr_scores(spec, visible_claims, doc_texts, trust_scores, entity_cache)
        dep_graph = self._build_dependency_adjacency()

        results: list[RetrievedClaim] = []
        for idx, claim in enumerate(visible_claims):
            ctx_score = self._compute_context_score(claim.context_frame, spec.frame)
            trust_val, claim_warnings, source_ok = trust_tuples[idx]
            combined = (
                0.22 * dense_scores[idx]
                + 0.23 * bm25_scores[idx]
                + 0.15 * ppr_scores[idx]
                + 0.25 * ctx_score
                + 0.15 * trust_val
            )
            breakdown = {
                "dense": round(dense_scores[idx], 6),
                "bm25": round(bm25_scores[idx], 6),
                "ppr": round(ppr_scores[idx], 6),
                "context": round(ctx_score, 6),
                "trust": round(trust_val, 6),
            }
            debt = self._single_claim_debt(claim, dep_graph=dep_graph)
            cert = self.build_proof_certificate(
                claim,
                spec,
                debt,
                source_authorized_override=source_ok,
                ref_time=view_now,
            )
            results.append(
                RetrievedClaim(
                    claim=claim,
                    score=round(combined, 6),
                    score_breakdown=breakdown,
                    certificate=cert,
                    warnings=list(claim_warnings),
                )
            )

        results.sort(key=lambda item: (-item.score, item.claim.claim_id))
        self._apply_frame_shadowing(results, spec.frame)
        results.sort(key=lambda item: (-item.score, item.claim.claim_id))
        return results

    def _apply_frame_shadowing(
        self,
        results: list[RetrievedClaim],
        query_frame: ContextFrame,
    ) -> None:
        """Discount general claims shadowed by a more specific covering claim on the same slot."""
        by_slot_prefix: dict[tuple[str, str], list[RetrievedClaim]] = {}
        for rc in results:
            key = (rc.claim.subject_uri.strip().lower(), rc.claim.predicate.strip().lower())
            by_slot_prefix.setdefault(key, []).append(rc)

        for group in by_slot_prefix.values():
            if len(group) < 2:
                continue
            covering = [
                rc for rc in group if frame_subsumes(rc.claim.context_frame, query_frame)
            ]
            for rc in group:
                rc_frame = rc.claim.context_frame
                if any(
                    other.claim.claim_id != rc.claim.claim_id
                    and rc_frame.context_hash != other.claim.context_frame.context_hash
                    and frame_subsumes(rc_frame, other.claim.context_frame)
                    for other in covering
                ):
                    rc.score_breakdown["shadow_penalty"] = 0.75
                    rc.score = round(rc.score * 0.75, 6)

    def _build_dependency_adjacency(self) -> tuple[dict[str, Claim], dict[str, set[str]]]:
        """Collect current non-rejected claims and downstream dependency adjacency."""
        claims_by_id = {c.claim_id: c for c in self.store.all_claims()}
        adj: dict[str, set[str]] = {cid: set() for cid in claims_by_id}

        for just in self.store.all_justifications():
            target_id = just.target_claim_id
            if target_id not in claims_by_id:
                continue
            for dep_id in (*just.in_claims, *just.out_claims):
                if dep_id in adj:
                    adj[dep_id].add(target_id)

        for edge in self.store.get_edges():
            if edge.edge_type in {"DEPENDS_ON", "DERIVED_FROM"}:
                if edge.dst_id in adj and edge.src_id in claims_by_id:
                    adj[edge.dst_id].add(edge.src_id)
        return claims_by_id, adj

    def _downstream_dependent_count(
        self,
        claim_id: str,
        max_depth: int = 8,
        *,
        dep_graph: tuple[dict[str, Claim], dict[str, set[str]]] | None = None,
    ) -> int:
        """Count reachable non-rejected, non-superseded downstream dependent claims."""
        claims_by_id, adj = dep_graph or self._build_dependency_adjacency()
        if claim_id not in adj:
            return 0
        visited: set[str] = {claim_id}
        dependents: set[str] = set()
        queue: deque[tuple[str, int]] = deque([(claim_id, 0)])
        while queue:
            curr, depth = queue.popleft()
            if depth >= max_depth:
                continue
            for nxt in sorted(adj.get(curr, ())):
                if nxt in visited:
                    continue
                visited.add(nxt)
                nxt_claim = claims_by_id.get(nxt)
                if nxt_claim is not None and nxt_claim.status not in {
                    ClaimStatus.REJECTED,
                    ClaimStatus.SUPERSEDED,
                }:
                    dependents.add(nxt)
                queue.append((nxt, depth + 1))
        return len(dependents)

    def _single_claim_debt(
        self,
        claim: Claim,
        *,
        dep_graph: tuple[dict[str, Claim], dict[str, set[str]]] | None = None,
    ) -> float:
        """Quantify unresolved uncertainty/dispute risk weighted by downstream dependent count."""
        if claim.status in {ClaimStatus.REJECTED, ClaimStatus.SUPERSEDED}:
            return 0.0
        risk = float(claim.opinion.u)
        if claim.status == ClaimStatus.DISPUTED:
            balance = 1.0 - abs(float(claim.opinion.b) - float(claim.opinion.d))
            risk = max(risk, 0.5) + 0.5 * balance
        elif claim.status == ClaimStatus.STALE_DEPENDENCY:
            risk = min(1.0, max(risk, 0.6) + 0.25)

        dep_count = self._downstream_dependent_count(claim.claim_id, dep_graph=dep_graph)
        return round(risk * (1.0 + math.log1p(dep_count)), 6)

    def compute_epistemic_debt(self, claim: Claim | None = None) -> float:
        """Compute epistemic debt for one claim, or aggregate open debt across the store."""
        dep_graph = self._build_dependency_adjacency()
        if claim is not None:
            return self._single_claim_debt(claim, dep_graph=dep_graph)

        total = 0.0
        for item in dep_graph[0].values():
            if item.t_tx_end is not None:
                continue
            if item.status in {ClaimStatus.REJECTED, ClaimStatus.SUPERSEDED}:
                continue
            total += self._single_claim_debt(item, dep_graph=dep_graph)
        return round(total, 6)

    def build_proof_certificate(
        self,
        claim: Claim,
        spec: QuerySpec,
        debt: float = 0.0,
        *,
        source_authorized_override: bool | None = None,
        ref_time: datetime | None = None,
    ) -> ProofCertificate:
        """Build a Proof-Carrying Certificate validating temporal, context, auth, and ledger state."""
        _ = debt
        t_valid, t_tx, allowed_statuses = self._resolve_view_params(spec, now=ref_time)

        vt = _to_utc(t_valid)
        tt = _to_utc(t_tx)
        v_start = _to_utc(claim.t_valid_start)
        v_end = _to_utc(claim.t_valid_end)
        tx_start = _to_utc(claim.t_tx_start)
        tx_end = _to_utc(claim.t_tx_end)

        temporal_ok = True
        if vt is not None and v_start is not None:
            if vt < v_start or (v_end is not None and vt >= v_end):
                temporal_ok = False
        if tt is not None and tx_start is not None:
            if tt < tx_start or (tx_end is not None and tt >= tx_end):
                temporal_ok = False
        if claim.status not in allowed_statuses:
            temporal_ok = False

        context_ok = frames_overlap(claim.context_frame, spec.frame)

        if source_authorized_override is not None:
            source_ok = source_authorized_override
        else:
            source_ok = claim.status != ClaimStatus.REJECTED
            src = self.store.get_source(claim.primary_source_id)
            if src is not None and src.is_quarantined:
                source_ok = False
            for assertion in claim.assertions:
                if (
                    assertion.channel_auth.strip().lower() in _INVALID_CHANNEL_AUTH
                    or assertion.instruction_in_data
                ):
                    source_ok = False
                    break

        conflicts: set[str] = set()
        for edge in self.store.get_edges(node_id=claim.claim_id, edge_type="CONTRADICTS"):
            other_id = edge.dst_id if edge.src_id == claim.claim_id else edge.src_id
            other = self.store.get_claim(other_id)
            if other is not None and other.status not in {
                ClaimStatus.SUPERSEDED,
                ClaimStatus.REJECTED,
            }:
                conflicts.add(other_id)
        if claim.status == ClaimStatus.DISPUTED:
            for peer in self.store.get_slot_claims(claim.slot_key, include_superseded=False):
                if peer.claim_id != claim.claim_id and peer.status == ClaimStatus.DISPUTED:
                    conflicts.add(peer.claim_id)
            if not conflicts:
                conflicts.add(f"disputed:{claim.slot_key}")

        justs = self.store.get_justifications_for(claim.claim_id)
        grounded_ids: list[str] = []
        if claim.jtms_label == "IN" and claim.status not in {
            ClaimStatus.STALE_DEPENDENCY,
            ClaimStatus.REJECTED,
        }:
            for just in justs:
                deps_ok = all(
                    (dep := self.store.get_claim(dep_id)) is not None
                    and dep.jtms_label == "IN"
                    and dep.status in {ClaimStatus.ACTIVE, ClaimStatus.MODIFIED}
                    for dep_id in just.in_claims
                )
                if just.is_grounded or (just.in_claims and deps_ok):
                    grounded_ids.append(just.just_id)

            if not grounded_ids and not justs and claim.is_grounded_premise:
                if claim.assertions:
                    grounded_ids = [a.assertion_id for a in claim.assertions]
                else:
                    grounded_ids = [f"premise:{claim.primary_source_id}"]

        return ProofCertificate(
            claim_id=claim.claim_id,
            temporal_constraints_ok=temporal_ok,
            context_constraints_ok=context_ok,
            source_authorized=source_ok,
            unresolved_conflicts=sorted(conflicts),
            grounded_justifications=grounded_ids,
            ledger_root_hash=self._current_ledger_root_hash(),
        )

    def _build_jtms_snapshot(self) -> JTMSEngine:
        """Build an isolated, non-mutating JTMSEngine copy from current store state."""
        nodes: dict[str, JTMSNode] = {}
        for claim in self.store.all_claims():
            if claim.status in {ClaimStatus.REJECTED, ClaimStatus.SUPERSEDED}:
                continue
            nodes[claim.claim_id] = JTMSNode(
                claim_id=claim.claim_id,
                is_grounded_premise=claim.is_grounded_premise,
                status=claim.status,
                jtms_label=claim.jtms_label,
                opinion=claim.opinion.model_copy(deep=True),
            )
        engine = JTMSEngine(nodes)
        seen_pairs: set[tuple[str, str]] = set()
        for just in self.store.all_justifications():
            if just.target_claim_id in nodes:
                engine.add_justification(just.model_copy(deep=True))
                for dep in just.in_claims:
                    seen_pairs.add((just.target_claim_id, dep))

        for edge in self.store.get_edges():
            if edge.edge_type in {"DEPENDS_ON", "DERIVED_FROM"}:
                if edge.src_id in nodes and edge.dst_id in nodes and (edge.src_id, edge.dst_id) not in seen_pairs:
                    engine.add_justification(
                        Justification(
                            just_id=f"edge_{edge.src_id}_{edge.dst_id}",
                            target_claim_id=edge.src_id,
                            in_claims=[edge.dst_id],
                            rule_type=edge.edge_type,
                        )
                    )
                    seen_pairs.add((edge.src_id, edge.dst_id))
        return engine

    def _run_blast_radius(
        self,
        spec: QuerySpec,
        ranked: list[RetrievedClaim],
        visible_claims: Sequence[Claim],
        ref_time: datetime,
    ) -> tuple[list[RetrievedClaim], dict[str, Any], str]:
        """Run non-mutating JTMS shadow simulation and enrich impacted visible claims."""
        jtms_engine = self._build_jtms_snapshot()
        seed_ids: list[str] = []
        entity_cache: dict[str, str] = {}
        resolved_entities: set[str] = set()
        for ent in spec.entities:
            if ent in jtms_engine.nodes and ent not in seed_ids:
                seed_ids.append(ent)
            else:
                resolved_entities.add(self._resolve_entity_key(ent, entity_cache))
        for cid in jtms_engine.nodes:
            if cid in spec.query_text and cid not in seed_ids:
                seed_ids.append(cid)
        if not seed_ids and resolved_entities:
            for rc in ranked:
                if self._resolve_entity_key(rc.claim.subject_uri, entity_cache) in resolved_entities:
                    seed_ids.append(rc.claim.claim_id)
                    break
        if not seed_ids and ranked:
            seed_ids.append(ranked[0].claim.claim_id)

        shadow = jtms_engine.simulate_shadow(seed_ids)
        impacted_set = set(shadow.get("impacted_ids", []))
        transitions = shadow.get("transitions", {})
        delta_prob = shadow.get("delta_prob", {})

        by_id = {rc.claim.claim_id: rc for rc in ranked}
        for rc in ranked:
            cid = rc.claim.claim_id
            if cid in impacted_set:
                tr = transitions.get(cid, {})
                dp = delta_prob.get(cid, 0.0)
                rc.score_breakdown["blast_radius"] = 1.0
                rc.score = round(rc.score + 0.35, 6)
                rc.warnings.append(
                    f"BLAST_RADIUS_IMPACTED: transition={tr.get('from_status', '?')}->"
                    f"{tr.get('to_status', '?')}, delta_prob={dp:+.4f}"
                )

        # Ensure any visible impacted dependent outside initial ranked list is also surfaced.
        for claim in visible_claims:
            if claim.claim_id in impacted_set and claim.claim_id not in by_id:
                extra_ranked = self._score_visible_claims(spec, [claim], ref_time)[0]
                extra_ranked.score_breakdown["blast_radius"] = 1.0
                extra_ranked.score = round(extra_ranked.score + 0.35, 6)
                extra_ranked.warnings.append("BLAST_RADIUS_IMPACTED")
                ranked.append(extra_ranked)

        ranked.sort(key=lambda item: (-item.score, item.claim.claim_id))
        summary = (
            f"Blast radius for seeds={seed_ids}: {len(impacted_set)} impacted claims "
            f"({', '.join(sorted(impacted_set)) or 'none'})"
        )
        return ranked, shadow, summary

    def _build_explanations(self, ranked: Sequence[RetrievedClaim]) -> dict[str, Any]:
        """Collect decision scorecards, SHA-256 audit hashes, and justifications per claim."""
        all_decisions = self.store.all_decisions()
        audit_entries = (
            list(self.ledger.entries)
            if self.ledger is not None and self.ledger.entries
            else self.store.all_audit_entries()
        )
        explanations: dict[str, Any] = {}
        for rc in ranked:
            cid = rc.claim.claim_id
            matched_decisions: list[Decision] = [
                dec
                for dec in all_decisions
                if dec.decision_id == rc.claim.decision_id
                or dec.incoming_claim_id == cid
                or cid in dec.target_claim_ids
                or cid in dec.affected_claim_ids
            ]
            dec_ids = {dec.decision_id for dec in matched_decisions}
            matched_audits: list[AuditEntry] = [
                aud
                for aud in audit_entries
                if aud.claim_id == cid or (aud.decision_id is not None and aud.decision_id in dec_ids)
            ]
            justs = self.store.get_justifications_for(cid)
            explanations[cid] = {
                "decisions": [
                    {
                        "decision_id": dec.decision_id,
                        "action": dec.action.value,
                        "relation_label": dec.relation_label.value,
                        "margin": dec.margin,
                        "incoming_score": dec.incoming_score,
                        "incumbent_score": dec.incumbent_score,
                        "scorecard": dec.scorecard,
                        "rationale": dec.rationale,
                        "classifier_tier": dec.classifier_tier,
                    }
                    for dec in matched_decisions
                ],
                "audit_hashes": [aud.entry_hash for aud in matched_audits],
                "audit_events": [aud.event_type for aud in matched_audits],
                "justifications": [j.model_dump(mode="json") for j in justs],
            }
        return explanations

    def _run_diff_mode(
        self,
        spec: QuerySpec,
        now: datetime,
    ) -> tuple[list[Claim], int, dict[str, Any], list[str], str]:
        """Compare t_tx_compare vs t_tx snapshots and produce structured delta summary."""
        t_target = _to_utc(spec.t_tx) or now
        warnings: list[str] = []
        if spec.t_tx_compare is not None:
            t_compare = _to_utc(spec.t_tx_compare)
            assert t_compare is not None
        else:
            tx_points = sorted(
                {
                    _to_utc(c.t_tx_start)
                    for c in self.store.all_claims()
                    if _to_utc(c.t_tx_start) is not None and _to_utc(c.t_tx_start) < t_target  # type: ignore[operator]
                }
            )
            t_compare = tx_points[0] if tx_points else t_target
            warnings.append(
                f"DIFF_DEFAULT_COMPARE: t_tx_compare omitted; using {t_compare.isoformat()}"
            )

        v1 = _to_utc(spec.t_valid) or t_compare
        v2 = _to_utc(spec.t_valid) or t_target

        base_statuses = self._base_statuses(spec)
        statuses_1 = base_statuses | {ClaimStatus.SUPERSEDED}
        statuses_2 = base_statuses | ({ClaimStatus.SUPERSEDED} if spec.t_valid is not None else set())

        raw_1 = self.store.query_visible(t_valid=v1, t_tx=t_compare, frame=spec.frame, statuses=statuses_1)
        spec_1 = spec.model_copy(update={"mode": QueryMode.AUDIT, "t_valid": v1, "t_tx": t_compare})
        snap_1, leaks_1 = self.assert_visible(raw_1, spec_1, now=now)

        raw_2 = self.store.query_visible(t_valid=v2, t_tx=t_target, frame=spec.frame, statuses=statuses_2)
        spec_2 = spec.model_copy(update={"t_valid": v2, "t_tx": t_target})
        snap_2, leaks_2 = self.assert_visible(raw_2, spec_2, now=now)

        map_1 = {c.claim_id: c for c in snap_1}
        map_2 = {c.claim_id: c for c in snap_2}
        removed_ids = sorted(set(map_1) - set(map_2))
        added_ids = sorted(set(map_2) - set(map_1))
        shared_ids = sorted(set(map_1) & set(map_2))

        removed_by_slot: dict[str, list[Claim]] = {}
        for cid in removed_ids:
            removed_by_slot.setdefault(map_1[cid].slot_key, []).append(map_1[cid])

        changed: list[dict[str, Any]] = []
        added: list[dict[str, Any]] = []
        matched_removed: set[str] = set()

        for cid in added_ids:
            new_c = map_2[cid]
            slot_removed = [r for r in removed_by_slot.get(new_c.slot_key, []) if r.claim_id not in matched_removed]
            if slot_removed:
                old_c = slot_removed[0]
                matched_removed.add(old_c.claim_id)
                changed.append(
                    {
                        "slot_key": new_c.slot_key,
                        "old_claim_id": old_c.claim_id,
                        "new_claim_id": new_c.claim_id,
                        "subject_uri": new_c.subject_uri,
                        "predicate": new_c.predicate,
                        "old_value": old_c.object_value,
                        "new_value": new_c.object_value,
                    }
                )
            else:
                added.append(
                    {
                        "claim_id": new_c.claim_id,
                        "subject_uri": new_c.subject_uri,
                        "predicate": new_c.predicate,
                        "value": new_c.object_value,
                    }
                )

        for cid in shared_ids:
            old_c = map_1[cid]
            new_c = map_2[cid]
            if old_c.object_value != new_c.object_value or old_c.status != new_c.status:
                changed.append(
                    {
                        "slot_key": new_c.slot_key,
                        "old_claim_id": old_c.claim_id,
                        "new_claim_id": new_c.claim_id,
                        "subject_uri": new_c.subject_uri,
                        "predicate": new_c.predicate,
                        "old_value": old_c.object_value,
                        "new_value": new_c.object_value,
                    }
                )

        removed: list[dict[str, Any]] = []
        for cid in removed_ids:
            if cid not in matched_removed:
                old_c = map_1[cid]
                removed.append(
                    {
                        "claim_id": old_c.claim_id,
                        "subject_uri": old_c.subject_uri,
                        "predicate": old_c.predicate,
                        "value": old_c.object_value,
                    }
                )
                warnings.append(
                    f"DIFF_REMOVED: {old_c.claim_id} ({old_c.predicate}={old_c.object_value}) closed before {t_target.isoformat()}"
                )

        summary_parts: list[str] = [
            f"Diff {t_compare.isoformat()} -> {t_target.isoformat()}: "
            f"+{len(added)} added, -{len(removed)} removed, ~{len(changed)} changed"
        ]
        for ch in changed:
            summary_parts.append(
                f"CHANGED [{ch['predicate']}]: {ch['old_value']} -> {ch['new_value']} ({ch['old_claim_id']} -> {ch['new_claim_id']})"
            )
        for ad in added:
            summary_parts.append(f"ADDED [{ad['predicate']}]: {ad['value']} ({ad['claim_id']})")
        for rm in removed:
            summary_parts.append(f"REMOVED [{rm['predicate']}]: {rm['value']} ({rm['claim_id']})")

        diff_summary = {
            "t_tx_compare": t_compare.isoformat(),
            "t_tx": t_target.isoformat(),
            "added": added,
            "removed": removed,
            "changed": changed,
            "unchanged_count": max(0, len(shared_ids) - sum(1 for ch in changed if ch["old_claim_id"] == ch["new_claim_id"])),
        }
        return snap_2, leaks_1 + leaks_2, diff_summary, warnings, "; ".join(summary_parts)

    def _synthesize(
        self,
        spec: QuerySpec,
        ranked: Sequence[RetrievedClaim],
        warnings: list[str],
    ) -> str | None:
        """Optionally invoke LLMRouter strictly on assert_visible-verified claims."""
        if getattr(spec, "skip_synthesis", False) or self.llm_router is None or not ranked:
            return None
        top_ranked = ranked[:5]
        beliefs = [
            {
                "claim_id": rc.claim.claim_id,
                "predicate": rc.claim.predicate,
                "value": rc.claim.object_value,
                "text": rc.claim.surface_text,
                "status": rc.claim.status.value,
                "frame": rc.claim.context_frame.dimensions,
                "valid_from": rc.claim.t_valid_start.isoformat(),
                "valid_to": rc.claim.t_valid_end.isoformat() if rc.claim.t_valid_end else None,
                "prob": round(rc.claim.opinion.projected_probability, 3),
                "source": rc.claim.primary_source_id,
            }
            for rc in top_ranked
        ]
        certs = [
            {
                "claim_id": rc.certificate.claim_id,
                "time_ok": rc.certificate.temporal_constraints_ok,
                "frame_ok": rc.certificate.context_constraints_ok,
                "auth_ok": rc.certificate.source_authorized,
                "conflicts": rc.certificate.unresolved_conflicts,
            }
            for rc in top_ranked
        ]
        try:
            return self.llm_router.synthesize_answer(
                spec.query_text,
                beliefs,
                mode=spec.mode,
                certificates=certs,
            )
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"SYNTHESIS_FALLBACK: LLM synthesis unavailable ({exc})")
            return None

    def retrieve(self, spec: QuerySpec) -> RetrievalResult:
        """Execute view-gated bi-temporal retrieval, hybrid scoring, proof building, and debt calculation."""
        started = time.perf_counter()
        now = _utc_now()
        result_warnings: list[str] = []
        diff_summary: dict[str, Any] = {}
        blast_radius: dict[str, Any] = {}
        explanations: dict[str, Any] = {}
        synthesized_answer: str | None = None

        if spec.mode == QueryMode.DIFF:
            visible_claims, leak_count, diff_summary, diff_warnings, diff_text = self._run_diff_mode(spec, now)
            result_warnings.extend(diff_warnings)
            ref_time = _to_utc(spec.t_tx) or now
            ranked = self._score_visible_claims(spec, visible_claims, ref_time, view_now=now)
            changed_by_id = {item["new_claim_id"]: item for item in diff_summary.get("changed", [])}
            added_ids = {item["claim_id"] for item in diff_summary.get("added", [])}
            for rc in ranked:
                cid = rc.claim.claim_id
                if cid in changed_by_id:
                    ch = changed_by_id[cid]
                    rc.warnings.append(f"DIFF_CHANGED: {ch['old_value']} -> {ch['new_value']}")
                    rc.score_breakdown["diff_delta"] = 1.0
                    rc.score = round(rc.score + 0.25, 6)
                elif cid in added_ids:
                    rc.warnings.append("DIFF_ADDED")
                    rc.score_breakdown["diff_delta"] = 0.75
                    rc.score = round(rc.score + 0.20, 6)
            ranked.sort(key=lambda item: (-item.score, item.claim.claim_id))
            synthesized_answer = diff_text
        else:
            t_valid, t_tx, _ = self._resolve_view_params(spec, now=now)
            visible_claims, leak_count = self.visible_claims(spec, now=now)
            ref_time = t_valid or t_tx
            ranked = self._score_visible_claims(spec, visible_claims, ref_time, view_now=now)

            if spec.mode == QueryMode.BLAST_RADIUS:
                ranked, blast_radius, blast_text = self._run_blast_radius(
                    spec, ranked, visible_claims, ref_time
                )
                synthesized_answer = self._synthesize(spec, ranked[: spec.top_k], result_warnings) or blast_text
            elif spec.mode == QueryMode.EXPLAIN:
                top_ranked = ranked[: spec.top_k]
                explanations = self._build_explanations(top_ranked)
                synthesized_answer = self._synthesize(spec, top_ranked, result_warnings)
            else:
                synthesized_answer = self._synthesize(spec, ranked[: spec.top_k], result_warnings)

        top_claims = ranked[: spec.top_k]
        # Re-run I2 gate on final returned slice to guarantee 0 non-visible claims reach callers.
        if spec.mode != QueryMode.DIFF:
            final_passed, post_leaks = self.assert_visible([rc.claim for rc in top_claims], spec, now=now)
            if post_leaks > 0:
                allowed_final = {c.claim_id for c in final_passed}
                top_claims = [rc for rc in top_claims if rc.claim.claim_id in allowed_final]
                leak_count += post_leaks

        if leak_count > 0:
            result_warnings.append(
                f"I2_LEAK_BLOCKED: blocked {leak_count} non-visible claim(s) before scoring/synthesis"
            )

        debt = round(sum(self.compute_epistemic_debt(rc.claim) for rc in top_claims), 6)
        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)

        return RetrievalResult(
            query=spec,
            mode=spec.mode,
            claims=top_claims,
            leak_count=leak_count,
            epistemic_debt=debt,
            synthesized_answer=synthesized_answer,
            warnings=result_warnings,
            ledger_root_hash=self._current_ledger_root_hash(),
            latency_ms=latency_ms,
            diff_summary=diff_summary,
            blast_radius=blast_radius,
            explanations=explanations,
        )
