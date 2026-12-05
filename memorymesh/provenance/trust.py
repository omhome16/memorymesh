"""Authority tier priors, Beta-reputation source updates, and CUSUM poisoning guard."""

from __future__ import annotations

import math
from dataclasses import dataclass

from memorymesh.domain.models import AuthorityTier, Opinion, Source
from memorymesh.provenance.subjective_logic import (
    cumulative_fusion,
    evidence_to_opinion,
    fuse_lineage_opinions,
    group_by_root,
)

__all__ = [
    "CUSUMGuard",
    "CUSUMState",
    "fuse_lineage_opinions",
    "group_by_root",
    "tier_prior_opinion",
    "update_source_reputation",
]

_TIER_PRIOR_MAP: dict[AuthorityTier, tuple[float, float, float, float]] = {
    AuthorityTier.T1_SYSTEM_OF_RECORD: (0.92, 0.02, 0.06, 0.5),
    AuthorityTier.T2_OWNER_OR_EXEC: (0.80, 0.05, 0.15, 0.5),
    AuthorityTier.T3_TEAM_OR_CHAT: (0.60, 0.05, 0.35, 0.5),
    AuthorityTier.T4_UNVERIFIED_EXTERNAL: (0.25, 0.10, 0.65, 0.5),
}


def tier_prior_opinion(tier: AuthorityTier) -> Opinion:
    """Return the baseline Subjective Logic trust opinion for an AuthorityTier."""
    b, d, u, a = _TIER_PRIOR_MAP[tier]
    return Opinion(b=b, d=d, u=u, a=a)


def update_source_reputation(
    source: Source,
    accepted: bool,
    weight: float = 1.0,
    decay: float = 1.0,
    reputation_weight: float = 2.0,
) -> Source:
    """Return an updated Source copy incorporating Beta reputation evidence."""
    if weight <= 0.0:
        raise ValueError(f"Reputation update weight must be positive, got {weight}")
    if not (0.0 < decay <= 1.0):
        raise ValueError(f"Reputation decay factor must lie in (0, 1], got {decay}")
    if reputation_weight <= 0.0:
        raise ValueError(f"reputation_weight must be positive, got {reputation_weight}")

    current = source.trust_opinion
    if decay < 1.0:
        decayed_b = current.b * decay
        decayed_d = current.d * decay
        decayed_u = max(0.0, 1.0 - decayed_b - decayed_d)
        prior_opinion = Opinion(b=decayed_b, d=decayed_d, u=decayed_u, a=current.a)
    else:
        prior_opinion = current

    pos_delta = weight if accepted else 0.0
    neg_delta = 0.0 if accepted else weight

    evidence_op = evidence_to_opinion(
        r=pos_delta,
        s=neg_delta,
        base_rate=prior_opinion.a,
        weight=reputation_weight,
    )
    updated_opinion = cumulative_fusion(prior_opinion, evidence_op)

    alpha_new = max(1e-6, decay * source.alpha_reputation + pos_delta)
    beta_new = max(1e-6, decay * source.beta_reputation + neg_delta)

    return source.model_copy(
        update={
            "alpha_reputation": alpha_new,
            "beta_reputation": beta_new,
            "accepted_count": source.accepted_count + (1 if accepted else 0),
            "rejected_count": source.rejected_count + (0 if accepted else 1),
            "trust_opinion": updated_opinion,
        }
    )


@dataclass
class CUSUMState:
    """Mutable per-source accumulator for one-sided tabular CUSUM anomaly tracking."""

    statistic: float = 0.0
    flagged: bool = False
    observations: int = 0
    alarms: int = 0


class CUSUMGuard:
    """One-sided tabular CUSUM detector flagging sudden source poisoning bursts."""

    def __init__(self, drift: float = 0.25, threshold: float = 2.0) -> None:
        if drift < 0.0:
            raise ValueError(f"CUSUM drift must be non-negative, got {drift}")
        if threshold <= 0.0:
            raise ValueError(f"CUSUM threshold must be positive, got {threshold}")
        self.drift = float(drift)
        self.threshold = float(threshold)
        self._states: dict[str, CUSUMState] = {}

    def record(self, source_id: str, rejected: bool | float) -> bool:
        """Record an acceptance/rejection signal for source_id and return quarantine flag."""
        value = float(1.0 if rejected else 0.0) if isinstance(rejected, bool) else float(rejected)
        if not math.isfinite(value):
            raise ValueError(f"CUSUM observation must be finite, got {rejected}")
        state = self._states.setdefault(source_id, CUSUMState())
        state.observations += 1
        state.statistic = max(0.0, state.statistic + (value - self.drift))
        if state.statistic >= self.threshold:
            if not state.flagged:
                state.alarms += 1
            state.flagged = True
        return state.flagged

    def update(self, source_id: str, rejected: bool | float) -> bool:
        """Alias for `record`."""
        return self.record(source_id, rejected)

    def statistic(self, source_id: str) -> float:
        """Return the current CUSUM statistic for source_id."""
        state = self._states.get(source_id)
        return state.statistic if state is not None else 0.0

    def is_flagged(self, source_id: str) -> bool:
        """Return whether source_id has tripped the quarantine threshold."""
        state = self._states.get(source_id)
        return state.flagged if state is not None else False

    def reset(self, source_id: str) -> None:
        """Reset accumulated CUSUM state for source_id after operator review."""
        self._states.pop(source_id, None)
