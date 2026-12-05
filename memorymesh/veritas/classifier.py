"""Tiered L0 (Symbolic) -> L1 (Symmetric NLI) -> L2 (LLM + Symbolic Veto) relation classifier."""

from __future__ import annotations

import re
from datetime import timedelta, timezone
from typing import Any

from pydantic import BaseModel

from memorymesh.axiom.calculus import CandidateRelation
from memorymesh.chronos.intervals import (
    DISJOINT_RELATIONS,
    TimeInterval,
    allen_relation,
    intervals_overlap,
)
from memorymesh.domain.models import Cardinality, Claim, RelationLabel, ValueType
from memorymesh.domain.registry import PredicateRegistry, PredicateSpec
from memorymesh.frames.lattice import frame_specificity, frame_subsumes, frames_overlap
from memorymesh.providers.llm_router import LLMRouter
from memorymesh.providers.local_ml import LocalMLProvider
from memorymesh.veritas.candidate_discovery import parse_version_specifier, semver_satisfies
from memorymesh.veritas.normalizer import compute_json_patch, normalize_value, values_equal

__all__ = ["RelationClassifier"]

_SUPERSESSION_HINTS = frozenset(
    {
        "migrated",
        "upgraded",
        "switched",
        "replaced",
        "updated",
        "moved",
        "rebooked",
        "delayed",
        "rolled back",
        "rollback",
        "deprecated",
        "changed",
        "now",
    }
)
_CORRECTION_HINTS = frozenset({"correction", "corrected", "actually", "errata", "audit", "mistake"})
_CANCEL_WORDS = frozenset({"cancelled", "canceled", "aborted", "void"})
_SPEC_OP_RE = re.compile(r"(==|!=|<=|>=|~=|<|>)")


def _claim_surface(claim: Claim) -> str:
    if claim.surface_text.strip():
        return claim.surface_text.strip()
    return f"{claim.subject_uri} {claim.predicate} {claim.object_value}"


def _utc(dt: Any) -> Any:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _has_cue(claim: Claim, keywords: frozenset[str]) -> bool:
    text = " ".join(
        [
            str(claim.qualifiers.get("supersession_cue", "")),
            str(claim.qualifiers.get("modality", "")),
            claim.surface_text,
        ]
    ).lower()
    return any(kw in text for kw in keywords)


def _is_backdated(claim: Claim) -> bool:
    v_start = _utc(claim.t_valid_start)
    tx_start = _utc(claim.t_tx_start)
    return (tx_start - v_start) > timedelta(hours=1)


def _is_temporal_succession(new_claim: Claim, candidate: Claim) -> bool:
    ch_valid = _utc(new_claim.t_valid_start)
    inc_valid = _utc(candidate.t_valid_start)
    if ch_valid <= inc_valid:
        return False
    if _has_cue(new_claim, _SUPERSESSION_HINTS):
        return True
    return (ch_valid - inc_valid) >= timedelta(hours=24)


def _claims_value_equal(new_claim: Claim, candidate: Claim, spec: PredicateSpec | None) -> bool:
    if spec is None:
        return str(new_claim.object_value).strip().lower() == str(candidate.object_value).strip().lower()

    if spec.value_type == ValueType.VERSION and (
        _SPEC_OP_RE.search(str(new_claim.object_value))
        or _SPEC_OP_RE.search(str(candidate.object_value))
    ):
        s_new = parse_version_specifier(new_claim.object_value)
        s_cand = parse_version_specifier(candidate.object_value)
        if s_new is not None and s_cand is not None:
            return str(s_new) == str(s_cand)

    try:
        n1 = normalize_value(new_claim.object_value, spec.value_type, spec.canonical_unit)
        n2 = normalize_value(candidate.object_value, spec.value_type, spec.canonical_unit)
        return values_equal(n1, n2, spec.value_type)
    except Exception:  # noqa: BLE001
        return new_claim.object_value == candidate.object_value


def _version_constraints_conflict(old_raw: Any, new_raw: Any) -> bool:
    """Return True if two version constraints have no overlapping versions or shift upper caps."""
    s_old = parse_version_specifier(old_raw)
    s_new = parse_version_specifier(new_raw)
    if s_old is None or s_new is None:
        return False
    probes = ["2.7", "3.8", "3.9", "3.10", "3.11", "3.12", "3.13", "3.14"]
    both_ok = any(semver_satisfies(p, old_raw) and semver_satisfies(p, new_raw) for p in probes)
    if not both_ok:
        return True
    old_has_upper = "<" in str(s_old)
    new_has_upper = "<" in str(s_new)
    return old_has_upper != new_has_upper


def _build_refinement_patch(new_claim: Claim, candidate: Claim) -> list[dict[str, Any]]:
    patch: list[dict[str, Any]] = []
    if isinstance(candidate.object_value, dict) and isinstance(new_claim.object_value, dict):
        merged_obj = {**candidate.object_value, **new_claim.object_value}
        for op in compute_json_patch(candidate.object_value, merged_obj):
            patch.append({**op, "path": f"/object_value{op['path']}"})
    elif new_claim.object_value != candidate.object_value:
        patch.append({"op": "replace", "path": "/object_value", "value": new_claim.object_value})

    new_quals = {k: v for k, v in new_claim.qualifiers.items() if k != "supersession_cue"}
    old_quals = {k: v for k, v in candidate.qualifiers.items() if k != "supersession_cue"}
    merged_quals = {**old_quals, **new_quals}
    for op in compute_json_patch(old_quals, merged_quals):
        patch.append({**op, "path": f"/qualifiers{op['path']}"})
    return patch


class RelationClassifier:
    """Tiered L0 Symbolic -> L1 Symmetric NLI -> L2 LLM Adjudicator (with symbolic veto)."""

    def __init__(
        self,
        registry: PredicateRegistry,
        local_ml: LocalMLProvider | None = None,
        llm_router: LLMRouter | None = None,
        *,
        nli_confidence_threshold: float = 0.70,
    ) -> None:
        self.registry = registry
        self.local_ml = local_ml
        self.llm_router = llm_router
        self.nli_confidence_threshold = float(nli_confidence_threshold)

    def _get_ml(self) -> LocalMLProvider:
        if self.local_ml is not None:
            return self.local_ml
        self.local_ml = LocalMLProvider(use_fallback=True)
        return self.local_ml

    def _classify_l0(
        self,
        new_claim: Claim,
        candidate: Claim,
    ) -> CandidateRelation | None:
        p_new = new_claim.predicate.strip().lower()
        p_cand = candidate.predicate.strip().lower()
        same_subj = new_claim.subject_uri == candidate.subject_uri
        same_pred = p_new == p_cand
        exclusive = p_cand in self.registry.exclusive_predicates(p_new)

        if not same_subj:
            return CandidateRelation(
                claim=candidate,
                label=RelationLabel.ORTHOGONAL,
                confidence=1.0,
                classifier_tier="L0_SYMBOLIC",
                rationale="Distinct canonical subject entities.",
            )

        if not same_pred and not exclusive:
            if not new_claim.schema_provisional and not candidate.schema_provisional:
                return CandidateRelation(
                    claim=candidate,
                    label=RelationLabel.ORTHOGONAL,
                    confidence=1.0,
                    classifier_tier="L0_SYMBOLIC",
                    rationale="Distinct non-exclusive registered predicates.",
                )
            t_new = set(re.findall(r"[a-z0-9]+", p_new))
            t_cand = set(re.findall(r"[a-z0-9]+", p_cand))
            if not (t_new & t_cand):
                return CandidateRelation(
                    claim=candidate,
                    label=RelationLabel.ORTHOGONAL,
                    confidence=0.95,
                    classifier_tier="L0_SYMBOLIC",
                    rationale="Provisional predicates share no root tokens.",
                )
            return None  # Escalate potentially synonymous provisional predicates to L1

        # ATMS Context Frame check
        if not frames_overlap(new_claim.context_frame, candidate.context_frame):
            return CandidateRelation(
                claim=candidate,
                label=RelationLabel.CONTEXTUAL_SPLIT,
                confidence=1.0,
                classifier_tier="L0_SYMBOLIC",
                rationale="ATMS context frames are disjoint.",
            )

        spec = self.registry.get(p_new)
        same_value = _claims_value_equal(new_claim, candidate, spec)

        if (
            not same_value
            and frame_subsumes(candidate.context_frame, new_claim.context_frame)
            and frame_specificity(new_claim.context_frame) > frame_specificity(candidate.context_frame)
        ):
            return CandidateRelation(
                claim=candidate,
                label=RelationLabel.CONTEXTUAL_SPLIT,
                confidence=1.0,
                classifier_tier="L0_SYMBOLIC",
                rationale="More specific ATMS frame carves out scoped exception.",
            )

        # Allen Interval Algebra check
        t_cand = TimeInterval(candidate.t_valid_start, candidate.t_valid_end)
        t_new = TimeInterval(new_claim.t_valid_start, new_claim.t_valid_end)
        allen_rel = allen_relation(t_cand, t_new)
        if allen_rel in DISJOINT_RELATIONS:
            return CandidateRelation(
                claim=candidate,
                label=RelationLabel.TEMPORAL_SUCCESSION,
                confidence=1.0,
                classifier_tier="L0_SYMBOLIC",
                rationale=f"Allen interval relation {allen_rel.value} is temporally disjoint.",
            )

        if exclusive:
            label = (
                RelationLabel.TEMPORAL_SUCCESSION
                if _is_temporal_succession(new_claim, candidate)
                else RelationLabel.CONTRADICTION
            )
            return CandidateRelation(
                claim=candidate,
                label=label,
                confidence=1.0,
                classifier_tier="L0_SYMBOLIC",
                rationale="Mutually exclusive predicates on overlapping frame and interval.",
            )

        # Partial refinement (RFC-6902 patch) for allow_partial_modify predicates
        is_cancel = isinstance(new_claim.object_value, str) and new_claim.object_value.strip().lower() in _CANCEL_WORDS
        if spec is not None and spec.allow_partial_modify and not is_cancel:
            patch = _build_refinement_patch(new_claim, candidate)
            if not patch and same_value:
                return CandidateRelation(
                    claim=candidate,
                    label=RelationLabel.CORROBORATION,
                    confidence=1.0,
                    classifier_tier="L0_SYMBOLIC",
                    rationale="Normalized value and qualifiers match incumbent.",
                )
            if patch:
                return CandidateRelation(
                    claim=candidate,
                    label=RelationLabel.REFINEMENT,
                    confidence=1.0,
                    classifier_tier="L0_SYMBOLIC",
                    patch=patch,
                    rationale="Partial attribute refinement emits RFC-6902 JSON Patch.",
                )

        if same_value:
            # Retroactive temporal boundary correction (e.g. moving effective start date while value matches)
            if (
                _utc(new_claim.t_tx_start) > _utc(candidate.t_tx_start)
                and _utc(new_claim.t_valid_start) != _utc(candidate.t_valid_start)
                and (_is_backdated(new_claim) or _has_cue(new_claim, _CORRECTION_HINTS))
            ):
                return CandidateRelation(
                    claim=candidate,
                    label=RelationLabel.CONTRADICTION,
                    confidence=1.0,
                    classifier_tier="L0_SYMBOLIC",
                    rationale="Retroactive temporal-boundary correction shifts valid start interval.",
                )
            return CandidateRelation(
                claim=candidate,
                label=RelationLabel.CORROBORATION,
                confidence=1.0,
                classifier_tier="L0_SYMBOLIC",
                rationale="Normalized value and scope corroborate incumbent.",
            )

        # Values differ on overlapping frame & interval
        is_provisional = spec is None or spec.provisional or new_claim.schema_provisional or spec.cardinality == Cardinality.UNKNOWN
        if not is_provisional:
            if spec.cardinality == Cardinality.ONE:
                label = (
                    RelationLabel.TEMPORAL_SUCCESSION
                    if _is_temporal_succession(new_claim, candidate)
                    else RelationLabel.CONTRADICTION
                )
                return CandidateRelation(
                    claim=candidate,
                    label=label,
                    confidence=1.0,
                    classifier_tier="L0_SYMBOLIC",
                    rationale="Functional ONE-cardinality slot value conflict.",
                )
            if spec.cardinality == Cardinality.MANY:
                if spec.value_type == ValueType.VERSION and (
                    _version_constraints_conflict(candidate.object_value, new_claim.object_value)
                    or _has_cue(new_claim, _SUPERSESSION_HINTS)
                ):
                    label = (
                        RelationLabel.TEMPORAL_SUCCESSION
                        if _is_temporal_succession(new_claim, candidate)
                        else RelationLabel.CONTRADICTION
                    )
                    return CandidateRelation(
                        claim=candidate,
                        label=label,
                        confidence=0.95,
                        classifier_tier="L0_SYMBOLIC",
                        rationale="Incompatible or superseded SemVer requirement constraint.",
                    )
                return CandidateRelation(
                    claim=candidate,
                    label=RelationLabel.ORTHOGONAL,
                    confidence=1.0,
                    classifier_tier="L0_SYMBOLIC",
                    rationale="MANY-cardinality predicate permits coexisting values.",
                )

        # Provisional or non-deterministic predicate -> escalate to L1 NLI
        return None

    def _classify_l1_and_l2(
        self,
        new_claim: Claim,
        candidate: Claim,
    ) -> CandidateRelation:
        ml = self._get_ml()
        fwd, rev = ml.nli_symmetric(_claim_surface(candidate), _claim_surface(new_claim))
        avg_contra = 0.5 * (fwd.contradiction + rev.contradiction)
        avg_entail = 0.5 * (fwd.entailment + rev.entailment)
        avg_neutral = 0.5 * (fwd.neutral + rev.neutral)
        max_prob = max(avg_contra, avg_entail, avg_neutral)

        if max_prob >= self.nli_confidence_threshold:
            if avg_contra == max_prob:
                label = (
                    RelationLabel.TEMPORAL_SUCCESSION
                    if _is_temporal_succession(new_claim, candidate)
                    else RelationLabel.CONTRADICTION
                )
                return CandidateRelation(
                    claim=candidate,
                    label=label,
                    confidence=round(avg_contra, 4),
                    classifier_tier="L1_NLI",
                    rationale=f"Symmetric NLI detected contradiction (p={avg_contra:.3f}).",
                )
            if avg_entail == max_prob:
                return CandidateRelation(
                    claim=candidate,
                    label=RelationLabel.CORROBORATION,
                    confidence=round(avg_entail, 4),
                    classifier_tier="L1_NLI",
                    rationale=f"Symmetric NLI detected entailment/corroboration (p={avg_entail:.3f}).",
                )
            return CandidateRelation(
                claim=candidate,
                label=RelationLabel.ORTHOGONAL,
                confidence=round(avg_neutral, 4),
                classifier_tier="L1_NLI",
                rationale=f"Symmetric NLI neutral (p={avg_neutral:.3f}); provisional claim coexists.",
            )

        # L2 LLM Adjudicator with strict symbolic vetoes
        overlap_f = frames_overlap(new_claim.context_frame, candidate.context_frame)
        t_cand = TimeInterval(candidate.t_valid_start, candidate.t_valid_end)
        t_new = TimeInterval(new_claim.t_valid_start, new_claim.t_valid_end)
        overlap_t = intervals_overlap(t_cand, t_new)

        if self.llm_router is not None:
            try:
                adj = self.llm_router.adjudicate_conflict(
                    candidate,
                    new_claim,
                    context={
                        "new_frame": new_claim.context_frame.dimensions,
                        "candidate_frame": candidate.context_frame.dimensions,
                    },
                    nli_scores={"forward": fwd.model_dump(), "reverse": rev.model_dump()},
                    symbolic_hints={
                        "frames_overlap": overlap_f,
                        "intervals_overlap": overlap_t,
                        "allen_relation": allen_relation(t_cand, t_new).value,
                    },
                )
                final_label = adj.relation_label
                rationale = adj.rationale
                if (final_label == RelationLabel.CONTEXTUAL_SPLIT or adj.frame_disjoint) and overlap_f and overlap_t:
                    final_label = (
                        RelationLabel.CONTRADICTION
                        if adj.contradiction_score >= 0.5
                        else RelationLabel.ORTHOGONAL
                    )
                    rationale = (
                        f"Symbolic veto blocked CONTEXTUAL_SPLIT on overlapping ATMS frames: {adj.rationale}"
                    )
                elif not overlap_f and final_label == RelationLabel.CONTRADICTION:
                    final_label = RelationLabel.CONTEXTUAL_SPLIT
                    rationale = f"Symbolic veto enforced CONTEXTUAL_SPLIT on disjoint frames: {adj.rationale}"

                return CandidateRelation(
                    claim=candidate,
                    label=final_label,
                    confidence=adj.confidence,
                    classifier_tier="L2_LLM",
                    rationale=rationale,
                )
            except Exception:  # noqa: BLE001
                pass

        return CandidateRelation(
            claim=candidate,
            label=RelationLabel.ORTHOGONAL,
            confidence=round(max_prob, 4),
            classifier_tier="L1_NLI",
            rationale="Uncertain NLI without live L2 adjudicator; defaulted safely to ORTHOGONAL.",
        )

    def classify(self, new_claim: Claim, candidate: Claim) -> CandidateRelation:
        """Classify the relation between incoming new_claim and incumbent candidate."""
        l0 = self._classify_l0(new_claim, candidate)
        if l0 is not None:
            return l0
        return self._classify_l1_and_l2(new_claim, candidate)
