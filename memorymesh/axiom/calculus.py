"""Deterministic epistemic dominance scoring and conflict resolution calculus."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

from memorymesh.chronos.intervals import TimeInterval, intervals_overlap
from memorymesh.domain.models import (
    ActionType,
    AuthorityTier,
    Claim,
    Opinion,
    RelationLabel,
)
from memorymesh.frames.lattice import (
    carve_out_remainder,
    frame_specificity,
    frame_subsumes,
    frames_overlap,
)
from memorymesh.provenance.subjective_logic import age_opinion
from memorymesh.provenance.trust import tier_prior_opinion
from memorymesh.veritas.normalizer import compute_json_patch

__all__ = [
    "CandidateRelation",
    "PolicyConfig",
    "ResolutionPlan",
    "ResolutionStep",
    "dominance_score",
    "resolve_conflict",
]

_TIER_RANK: dict[AuthorityTier, int] = {
    AuthorityTier.T4_UNVERIFIED_EXTERNAL: 1,
    AuthorityTier.T3_TEAM_OR_CHAT: 2,
    AuthorityTier.T2_OWNER_OR_EXEC: 3,
    AuthorityTier.T1_SYSTEM_OF_RECORD: 4,
}

_INVALID_CHANNEL_AUTH = frozenset({"invalid", "forged", "revoked", "quarantined", "banned"})

_ACTION_PRECEDENCE: dict[ActionType, int] = {
    ActionType.REJECT: 7,
    ActionType.DISPUTED: 6,
    ActionType.REPLACE: 5,
    ActionType.MODIFY: 4,
    ActionType.CORROBORATE: 3,
    ActionType.COEXIST: 2,
    ActionType.ADD: 1,
}


@dataclass(frozen=True)
class CandidateRelation:
    """Classified relationship linking an incoming challenger claim to an active incumbent."""

    claim: Claim
    label: RelationLabel
    confidence: float = 1.0
    classifier_tier: str = "L0_SYMBOLIC"
    patch: list[dict[str, Any]] | None = None
    rationale: str = ""


@dataclass(frozen=True)
class PolicyConfig:
    """Calibrated weights, margins, and epistemic safety thresholds for conflict resolution."""

    w_authority: float = 0.35
    w_corroboration: float = 0.20
    w_recency: float = 0.20
    w_specificity: float = 0.15
    w_cue: float = 0.10
    tau_rep: float = 0.15
    tau_rej: float = 0.15
    deadlock_delta: float = 0.08
    p_min: float = 0.35
    u_max: float = 0.60
    k_min: float = 0.20
    tau_days: float = 14.0


@dataclass
class ResolutionStep:
    """Single deterministic action emitted against a candidate claim or gate."""

    action: ActionType
    target_claim_id: str | None = None
    relation_label: RelationLabel = RelationLabel.ORTHOGONAL
    margin: float = 0.0
    incoming_score: float = 0.0
    incumbent_score: float = 0.0
    supersession_kind: str | None = None
    coexist_reason: str | None = None
    patch: list[dict[str, Any]] | None = None
    gate_triggered: str | None = None
    rationale: str = ""
    scorecard: dict[str, Any] = field(default_factory=dict)


@dataclass
class ResolutionPlan:
    """Deterministic conflict resolution output with full numeric scorecard and steps."""

    primary_action: ActionType
    steps: list[ResolutionStep]
    margin: float
    incoming_score: float
    incumbent_score: float
    scorecard: dict[str, Any]
    rationale: str


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _independent_root_count(claim: Claim) -> int:
    roots = {root for root in claim.root_origin_ids if root}
    roots.update(assertion.root_origin_id for assertion in claim.assertions if assertion.root_origin_id)
    if not roots and claim.primary_source_id.strip():
        roots.add(claim.primary_source_id.strip())
    return len(roots)


def _score_breakdown(
    claim: Claim,
    ref_time: datetime | None,
    policy: PolicyConfig,
    *,
    supersession_cue: bool = False,
    indep_roots: int | None = None,
    source_tier: AuthorityTier | None = None,
    timestamp_override: datetime | None = None,
) -> dict[str, Any]:
    effective_ref = _ensure_utc(ref_time) if ref_time is not None else datetime.now(timezone.utc)
    claim_ts = _ensure_utc(timestamp_override if timestamp_override is not None else claim.t_valid_start)
    elapsed_days = max(0.0, (effective_ref - claim_ts).total_seconds() / 86400.0)

    tier = source_tier if source_tier is not None else claim.authority_tier
    tier_prior = tier_prior_opinion(tier)
    tier_strength = max(0.0, tier_prior.b - tier_prior.d)

    aged: Opinion = age_opinion(claim.opinion, elapsed_days, claim.decay_half_life_days)
    opinion_strength = aged.b - aged.d
    authority_raw = 0.5 * tier_strength + 0.5 * opinion_strength

    roots_count = indep_roots if indep_roots is not None else _independent_root_count(claim)
    corroboration_raw = min(1.0, math.log2(1.0 + max(0, roots_count)) / 3.0)

    tau_days = max(float(policy.tau_days), 1e-6)
    recency_raw = math.exp(-elapsed_days / tau_days)
    specificity_raw = frame_specificity(claim.context_frame)
    cue_raw = 1.0 if supersession_cue else 0.0

    w_auth = policy.w_authority * authority_raw
    w_corr = policy.w_corroboration * corroboration_raw
    w_rec = policy.w_recency * recency_raw
    w_spec = policy.w_specificity * specificity_raw
    w_cue = policy.w_cue * cue_raw
    total = w_auth + w_corr + w_rec + w_spec + w_cue

    return {
        "total": total,
        "authority": w_auth,
        "corroboration": w_corr,
        "recency": w_rec,
        "specificity": w_spec,
        "cue": w_cue,
        "raw": {
            "authority": authority_raw,
            "corroboration": corroboration_raw,
            "recency": recency_raw,
            "specificity": specificity_raw,
            "cue": cue_raw,
        },
        "elapsed_days": elapsed_days,
        "independent_roots": roots_count,
        "authority_tier": tier.value,
        "aged_opinion": {
            "b": aged.b,
            "d": aged.d,
            "u": aged.u,
            "a": aged.a,
            "p": aged.projected_probability,
        },
    }


def dominance_score(
    claim: Claim,
    ref_time: datetime | None = None,
    policy: PolicyConfig | None = None,
    *,
    supersession_cue: bool = False,
    indep_roots: int | None = None,
    source_tier: AuthorityTier | None = None,
) -> float:
    """Compute the 5-term antisymmetric epistemic dominance score E(claim)."""
    cfg = policy if policy is not None else PolicyConfig()
    breakdown = _score_breakdown(
        claim,
        ref_time,
        cfg,
        supersession_cue=supersession_cue,
        indep_roots=indep_roots,
        source_tier=source_tier,
    )
    return float(breakdown["total"])


def _pair_timestamps(challenger: Claim, incumbent: Claim) -> tuple[datetime, datetime, datetime]:
    """Select comparison timestamps, promoting tx_time when valid times match on corrections."""
    ch_valid = _ensure_utc(challenger.t_valid_start)
    inc_valid = _ensure_utc(incumbent.t_valid_start)
    ch_tx = _ensure_utc(challenger.t_tx_start)
    inc_tx = _ensure_utc(incumbent.t_tx_start)

    tx_diff_sec = abs((ch_tx - inc_tx).total_seconds())
    use_tx_for_correction = tx_diff_sec > 60.0 and ch_valid <= inc_valid and ch_tx > inc_tx
    if use_tx_for_correction:
        return ch_tx, inc_tx, max(ch_tx, inc_tx)

    return ch_valid, inc_valid, max(ch_valid, inc_valid)


def _check_global_gates(
    challenger: Claim,
    policy: PolicyConfig,
    integrity_blockers: list[str] | None,
    instruction_in_data: bool,
) -> tuple[str | None, str]:
    if instruction_in_data or any(a.instruction_in_data for a in challenger.assertions):
        return (
            "INSTRUCTION_IN_DATA",
            "Rejected: instruction-shaped payload quarantined under INSTRUCTION_IN_DATA gate.",
        )

    if integrity_blockers:
        blockers = ", ".join(integrity_blockers)
        return ("INTEGRITY", f"Rejected due to integrity blockers: {blockers}.")

    if not challenger.primary_source_id.strip():
        return ("PROVENANCE_INVALID", "Rejected: missing primary_source_id provenance.")

    if any(a.channel_auth.strip().lower() in _INVALID_CHANNEL_AUTH for a in challenger.assertions):
        return ("PROVENANCE_INVALID", "Rejected: invalid or quarantined channel authentication.")

    op = challenger.opinion
    if op.projected_probability < policy.p_min:
        return (
            "PROVENANCE_INVALID",
            f"Rejected: projected probability {op.projected_probability:.3f} < p_min {policy.p_min:.3f}.",
        )
    if (1.0 - op.u) < policy.k_min:
        return (
            "PROVENANCE_INVALID",
            f"Rejected: epistemic knowledge {1.0 - op.u:.3f} < k_min {policy.k_min:.3f}.",
        )

    return None, ""


def _build_rejected_plan(
    challenger: Claim,
    candidates: list[CandidateRelation],
    policy: PolicyConfig,
    gate: str,
    rationale: str,
    ref_time: datetime | None,
    supersession_cue: bool,
) -> ResolutionPlan:
    effective_ref = _ensure_utc(ref_time) if ref_time is not None else _ensure_utc(challenger.t_valid_start)
    ch_bd = _score_breakdown(challenger, effective_ref, policy, supersession_cue=supersession_cue)
    ch_score = float(ch_bd["total"])

    if candidates:
        inc_bd = _score_breakdown(candidates[0].claim, effective_ref, policy)
        inc_score = float(inc_bd["total"])
        steps: list[ResolutionStep] = []
        for idx, cand in enumerate(candidates):
            cand_score = inc_score if idx == 0 else float(_score_breakdown(cand.claim, effective_ref, policy)["total"])
            steps.append(
                ResolutionStep(
                    action=ActionType.REJECT,
                    target_claim_id=cand.claim.claim_id,
                    relation_label=cand.label,
                    margin=ch_score - cand_score,
                    incoming_score=ch_score,
                    incumbent_score=cand_score,
                    gate_triggered=gate,
                    rationale=rationale,
                )
            )
    else:
        inc_bd = {}
        inc_score = 0.0
        steps = [
            ResolutionStep(
                action=ActionType.REJECT,
                target_claim_id=None,
                relation_label=RelationLabel.ORTHOGONAL,
                margin=-ch_score,
                incoming_score=ch_score,
                incumbent_score=0.0,
                gate_triggered=gate,
                rationale=rationale,
            )
        ]

    return ResolutionPlan(
        primary_action=ActionType.REJECT,
        steps=steps,
        margin=steps[0].margin,
        incoming_score=ch_score,
        incumbent_score=inc_score,
        scorecard={
            "policy": asdict(policy),
            "challenger_breakdown": ch_bd,
            "incumbent_breakdown": inc_bd,
            "gates": {"triggered": gate},
            "step_summary": [step.action.value for step in steps],
        },
        rationale=rationale,
    )


def _check_symbolic_coexistence(
    challenger: Claim,
    incumbent: Claim,
    label: RelationLabel,
) -> tuple[bool, str | None, list[dict[str, str]]]:
    if not frames_overlap(challenger.context_frame, incumbent.context_frame):
        return True, "FRAME_DISJOINT", []

    t_ch = TimeInterval(challenger.t_valid_start, challenger.t_valid_end)
    t_inc = TimeInterval(incumbent.t_valid_start, incumbent.t_valid_end)
    if not intervals_overlap(t_ch, t_inc):
        return True, "TIME_DISJOINT", []

    if label == RelationLabel.CONTEXTUAL_SPLIT:
        if frame_subsumes(incumbent.context_frame, challenger.context_frame) and (
            frame_specificity(challenger.context_frame) > frame_specificity(incumbent.context_frame)
        ):
            remainders = [
                frame.dimensions
                for frame in carve_out_remainder(incumbent.context_frame, challenger.context_frame)
            ]
            return True, "SPECIFICITY", remainders
        return True, "CONTEXTUAL_SPLIT", []

    return False, None, []


def _resolve_refinement(
    challenger: Claim,
    cand: CandidateRelation,
    policy: PolicyConfig,
    ch_score: float,
    inc_score: float,
    margin: float,
    ch_aged_u: float,
) -> ResolutionStep:
    inc = cand.claim
    if inc.locked:
        return ResolutionStep(
            action=ActionType.REJECT,
            target_claim_id=inc.claim_id,
            relation_label=cand.label,
            margin=margin,
            incoming_score=ch_score,
            incumbent_score=inc_score,
            gate_triggered="LOCKED_INCUMBENT",
            rationale="Cannot modify locked incumbent claim.",
        )

    low_authority = (
        ch_aged_u > policy.u_max
        or margin < -policy.deadlock_delta
        or (
            inc.authority_tier == AuthorityTier.T1_SYSTEM_OF_RECORD
            and challenger.authority_tier
            in (AuthorityTier.T3_TEAM_OR_CHAT, AuthorityTier.T4_UNVERIFIED_EXTERNAL)
        )
        or (
            _TIER_RANK[challenger.authority_tier] < _TIER_RANK[inc.authority_tier]
            and challenger.authority_tier == AuthorityTier.T4_UNVERIFIED_EXTERNAL
        )
    )
    if low_authority:
        return ResolutionStep(
            action=ActionType.REJECT,
            target_claim_id=inc.claim_id,
            relation_label=cand.label,
            margin=margin,
            incoming_score=ch_score,
            incumbent_score=inc_score,
            gate_triggered="INSUFFICIENT_AUTHORITY",
            rationale="Insufficient authority or excessive uncertainty to modify incumbent claim.",
        )

    patch = cand.patch if cand.patch is not None else compute_json_patch(inc.qualifiers, challenger.qualifiers)
    if not patch and challenger.object_value != inc.object_value:
        patch = [{"op": "replace", "path": "/object_value", "value": challenger.object_value}]

    return ResolutionStep(
        action=ActionType.MODIFY,
        target_claim_id=inc.claim_id,
        relation_label=cand.label,
        margin=margin,
        incoming_score=ch_score,
        incumbent_score=inc_score,
        patch=patch,
        rationale=cand.rationale or "Refinement on compatible scope/authority emits RFC-6902 patch.",
    )


def _resolve_conflict_pair(
    challenger: Claim,
    cand: CandidateRelation,
    policy: PolicyConfig,
    ch_score: float,
    inc_score: float,
    margin: float,
    ch_aged_u: float,
    effective_cue: bool,
) -> ResolutionStep:
    inc = cand.claim
    if inc.locked:
        return ResolutionStep(
            action=ActionType.REJECT,
            target_claim_id=inc.claim_id,
            relation_label=cand.label,
            margin=margin,
            incoming_score=ch_score,
            incumbent_score=inc_score,
            gate_triggered="LOCKED_INCUMBENT",
            rationale="Cannot replace locked incumbent claim.",
        )

    if ch_aged_u > policy.u_max:
        return ResolutionStep(
            action=ActionType.REJECT,
            target_claim_id=inc.claim_id,
            relation_label=cand.label,
            margin=margin,
            incoming_score=ch_score,
            incumbent_score=inc_score,
            gate_triggered="HIGH_UNCERTAINTY",
            rationale=f"Rejected: challenger uncertainty {ch_aged_u:.3f} > u_max {policy.u_max:.3f}.",
        )

    ch_rank = _TIER_RANK[challenger.authority_tier]
    inc_rank = _TIER_RANK[inc.authority_tier]
    if ch_rank < inc_rank and (
        challenger.authority_tier == AuthorityTier.T4_UNVERIFIED_EXTERNAL
        or (
            inc.authority_tier == AuthorityTier.T1_SYSTEM_OF_RECORD
            and challenger.authority_tier == AuthorityTier.T3_TEAM_OR_CHAT
        )
    ):
        return ResolutionStep(
            action=ActionType.REJECT,
            target_claim_id=inc.claim_id,
            relation_label=cand.label,
            margin=margin,
            incoming_score=ch_score,
            incumbent_score=inc_score,
            gate_triggered="INSUFFICIENT_AUTHORITY",
            rationale=(
                f"Rejected: {challenger.authority_tier.value} cannot override "
                f"{inc.authority_tier.value}."
            ),
        )

    ch_valid = _ensure_utc(challenger.t_valid_start)
    inc_valid = _ensure_utc(inc.t_valid_start)
    is_temporal_progression = ch_valid > inc_valid or cand.label == RelationLabel.TEMPORAL_SUCCESSION
    supersession_kind = "SUCCESSION" if is_temporal_progression else "CORRECTION"

    can_replace = (
        margin >= policy.tau_rep
        or (margin > policy.deadlock_delta and (is_temporal_progression or effective_cue or ch_rank > inc_rank))
    )
    if can_replace:
        return ResolutionStep(
            action=ActionType.REPLACE,
            target_claim_id=inc.claim_id,
            relation_label=cand.label,
            margin=margin,
            incoming_score=ch_score,
            incumbent_score=inc_score,
            supersession_kind=supersession_kind,
            rationale=f"Replaced incumbent via {supersession_kind} (margin={margin:+.4f}).",
        )

    must_reject = margin <= -policy.tau_rej or (margin < -policy.deadlock_delta and ch_rank < inc_rank)
    if must_reject:
        return ResolutionStep(
            action=ActionType.REJECT,
            target_claim_id=inc.claim_id,
            relation_label=cand.label,
            margin=margin,
            incoming_score=ch_score,
            incumbent_score=inc_score,
            rationale=f"Rejected challenger against stronger incumbent (margin={margin:+.4f}).",
        )

    return ResolutionStep(
        action=ActionType.DISPUTED,
        target_claim_id=inc.claim_id,
        relation_label=cand.label,
        margin=margin,
        incoming_score=ch_score,
        incumbent_score=inc_score,
        rationale=f"Deadlock within margin band ({margin:+.4f}); both claims flagged DISPUTED.",
    )


def _resolve_candidate_pair(
    challenger: Claim,
    cand: CandidateRelation,
    policy: PolicyConfig,
    ref_time: datetime | None,
    supersession_cue: bool,
) -> tuple[ResolutionStep, dict[str, Any], dict[str, Any]]:
    inc = cand.claim
    ch_ts, inc_ts, pair_ref = _pair_timestamps(challenger, inc)
    effective_ref = _ensure_utc(ref_time) if ref_time is not None else pair_ref
    effective_cue = supersession_cue or cand.label == RelationLabel.TEMPORAL_SUCCESSION

    ch_bd = _score_breakdown(
        challenger,
        effective_ref,
        policy,
        supersession_cue=effective_cue,
        timestamp_override=ch_ts if ref_time is None else None,
    )
    inc_bd = _score_breakdown(
        inc,
        effective_ref,
        policy,
        supersession_cue=False,
        timestamp_override=inc_ts if ref_time is None else None,
    )
    ch_score = float(ch_bd["total"])
    inc_score = float(inc_bd["total"])
    margin = ch_score - inc_score

    if cand.label == RelationLabel.ORTHOGONAL:
        step = ResolutionStep(
            action=ActionType.COEXIST,
            target_claim_id=inc.claim_id,
            relation_label=cand.label,
            margin=margin,
            incoming_score=ch_score,
            incumbent_score=inc_score,
            coexist_reason="ORTHOGONAL",
            rationale="Orthogonal claim coexists without conflict.",
        )
        return step, ch_bd, inc_bd

    if cand.label == RelationLabel.CORROBORATION:
        ch_roots = {r for r in challenger.root_origin_ids if r} or {challenger.primary_source_id}
        inc_roots = {r for r in inc.root_origin_ids if r} or {inc.primary_source_id}
        independent = bool(ch_roots - inc_roots)
        step = ResolutionStep(
            action=ActionType.CORROBORATE,
            target_claim_id=inc.claim_id,
            relation_label=cand.label,
            margin=margin,
            incoming_score=ch_score,
            incumbent_score=inc_score,
            rationale="Corroborates incumbent claim." if independent else "Shared-root echo corroboration (ABF).",
            scorecard={"independent": independent, "same_root_echo": not independent},
        )
        return step, ch_bd, inc_bd

    coexist, reason, remainders = _check_symbolic_coexistence(challenger, inc, cand.label)
    if coexist:
        step = ResolutionStep(
            action=ActionType.COEXIST,
            target_claim_id=inc.claim_id,
            relation_label=cand.label,
            margin=margin,
            incoming_score=ch_score,
            incumbent_score=inc_score,
            coexist_reason=reason,
            rationale=f"Coexists cleanly under {reason}.",
            scorecard={"remainder_frames": remainders} if remainders else {},
        )
        return step, ch_bd, inc_bd

    ch_aged_u = float(ch_bd["aged_opinion"]["u"])
    if cand.label == RelationLabel.REFINEMENT:
        step = _resolve_refinement(challenger, cand, policy, ch_score, inc_score, margin, ch_aged_u)
        return step, ch_bd, inc_bd

    step = _resolve_conflict_pair(
        challenger, cand, policy, ch_score, inc_score, margin, ch_aged_u, effective_cue
    )
    return step, ch_bd, inc_bd


def resolve_conflict(
    challenger: Claim,
    candidates: list[CandidateRelation],
    policy: PolicyConfig | None = None,
    integrity_blockers: list[str] | None = None,
    instruction_in_data: bool = False,
    supersession_cue: bool = False,
    ref_time: datetime | None = None,
) -> ResolutionPlan:
    """Resolve conflicts deterministically across lexicographic gates and dominance margins."""
    cfg = policy if policy is not None else PolicyConfig()
    gate, gate_msg = _check_global_gates(challenger, cfg, integrity_blockers, instruction_in_data)
    if gate is not None:
        return _build_rejected_plan(
            challenger, candidates, cfg, gate, gate_msg, ref_time, supersession_cue
        )

    if not candidates:
        effective_ref = _ensure_utc(ref_time) if ref_time is not None else _ensure_utc(challenger.t_valid_start)
        ch_bd = _score_breakdown(challenger, effective_ref, cfg, supersession_cue=supersession_cue)
        ch_score = float(ch_bd["total"])
        step = ResolutionStep(
            action=ActionType.ADD,
            target_claim_id=None,
            relation_label=RelationLabel.ORTHOGONAL,
            margin=ch_score,
            incoming_score=ch_score,
            incumbent_score=0.0,
            rationale="No conflicting candidates; claim added as ACTIVE.",
        )
        return ResolutionPlan(
            primary_action=ActionType.ADD,
            steps=[step],
            margin=ch_score,
            incoming_score=ch_score,
            incumbent_score=0.0,
            scorecard={
                "policy": asdict(cfg),
                "challenger_breakdown": ch_bd,
                "incumbent_breakdown": {},
                "gates": {"triggered": None},
                "step_summary": [ActionType.ADD.value],
            },
            rationale=step.rationale,
        )

    resolved = [
        _resolve_candidate_pair(challenger, cand, cfg, ref_time, supersession_cue)
        for cand in candidates
    ]
    steps = [item[0] for item in resolved]

    if all(step.action == ActionType.COEXIST and step.coexist_reason == "ORTHOGONAL" for step in steps):
        lead_step, lead_ch_bd, lead_inc_bd = resolved[0]
        add_step = ResolutionStep(
            action=ActionType.ADD,
            target_claim_id=None,
            relation_label=RelationLabel.ORTHOGONAL,
            margin=lead_step.incoming_score,
            incoming_score=lead_step.incoming_score,
            incumbent_score=0.0,
            rationale="All candidate claims are orthogonal; claim added cleanly.",
        )
        return ResolutionPlan(
            primary_action=ActionType.ADD,
            steps=[add_step],
            margin=lead_step.incoming_score,
            incoming_score=lead_step.incoming_score,
            incumbent_score=0.0,
            scorecard={
                "policy": asdict(cfg),
                "challenger_breakdown": lead_ch_bd,
                "incumbent_breakdown": lead_inc_bd,
                "gates": {"triggered": None},
                "step_summary": [ActionType.ADD.value],
            },
            rationale=add_step.rationale,
        )

    lead_idx = max(range(len(steps)), key=lambda idx: _ACTION_PRECEDENCE[steps[idx].action])
    lead_step, lead_ch_bd, lead_inc_bd = resolved[lead_idx]

    return ResolutionPlan(
        primary_action=lead_step.action,
        steps=steps,
        margin=lead_step.margin,
        incoming_score=lead_step.incoming_score,
        incumbent_score=lead_step.incumbent_score,
        scorecard={
            "policy": asdict(cfg),
            "challenger_breakdown": lead_ch_bd,
            "incumbent_breakdown": lead_inc_bd,
            "gates": {"triggered": lead_step.gate_triggered},
            "step_summary": [step.action.value for step in steps],
        },
        rationale=lead_step.rationale,
    )
