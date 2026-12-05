"""Exact Josang Subjective Logic operators and Sybil-safe lineage fusion."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from functools import reduce
from typing import TypeVar

from memorymesh.domain.models import Opinion

__all__ = [
    "age_opinion",
    "averaging_fusion",
    "averaging_fusion_many",
    "conjunction",
    "coproduct",
    "cumulative_fusion",
    "evidence_to_opinion",
    "fuse_lineage_opinions",
    "group_by_root",
    "negate",
    "trust_discount",
]

_EPS = 1e-12
_T = TypeVar("_T")


def _clamp01(value: float) -> float:
    """Clamp a scalar smoothly into [0.0, 1.0]."""
    return min(1.0, max(0.0, float(value)))


def _normalize_opinion(b: float, d: float, u: float, a: float) -> Opinion:
    """Clamp components and enforce b + d + u == 1.0 within floating-point precision."""
    cb = _clamp01(b)
    cd = _clamp01(d)
    cu = _clamp01(u)
    ca = _clamp01(a)

    total = cb + cd + cu
    if total <= _EPS:
        return Opinion(b=0.0, d=0.0, u=1.0, a=ca)

    if abs(total - 1.0) > _EPS:
        cb /= total
        cd /= total
        cu /= total

    residual = 1.0 - (cb + cd + cu)
    if abs(residual) > 0.0:
        if cu >= cb and cu >= cd:
            cu = _clamp01(cu + residual)
        elif cb >= cd:
            cb = _clamp01(cb + residual)
        else:
            cd = _clamp01(cd + residual)

    return Opinion(b=cb, d=cd, u=cu, a=ca)


def _average_dogmatic(opinions: Sequence[Opinion]) -> Opinion:
    """Average dogmatic (u == 0) opinions symmetrically."""
    count = float(len(opinions))
    b = sum(op.b for op in opinions) / count
    d = sum(op.d for op in opinions) / count
    a = sum(op.a for op in opinions) / count
    return _normalize_opinion(b, d, 0.0, a)


def evidence_to_opinion(
    r: float,
    s: float,
    base_rate: float = 0.5,
    weight: float = 2.0,
) -> Opinion:
    """Map Beta positive/negative evidence counts (r, s) to a Subjective Logic Opinion."""
    if weight <= 0.0:
        raise ValueError(f"Prior evidence weight must be positive, got {weight}")
    if r < -_EPS or s < -_EPS:
        raise ValueError(f"Evidence counts must be non-negative, got r={r}, s={s}")
    pos = max(0.0, float(r))
    neg = max(0.0, float(s))
    denom = pos + neg + float(weight)
    return _normalize_opinion(pos / denom, neg / denom, float(weight) / denom, base_rate)


def trust_discount(trust: Opinion, assertion: Opinion) -> Opinion:
    """Apply Josang uncertainty-favoring trust discounting (trust (x) assertion)."""
    b = trust.b * assertion.b
    d = trust.b * assertion.d
    u = trust.d + trust.u + trust.b * assertion.u
    return _normalize_opinion(b, d, u, assertion.a)


def cumulative_fusion(o1: Opinion, o2: Opinion) -> Opinion:
    """Combine independent opinions via Aleatory Cumulative Belief Fusion (A-CBF)."""
    kappa = o1.u + o2.u - o1.u * o2.u
    if kappa <= _EPS:
        return _average_dogmatic((o1, o2))

    b = (o1.b * o2.u + o2.b * o1.u) / kappa
    d = (o1.d * o2.u + o2.d * o1.u) / kappa
    u = (o1.u * o2.u) / kappa

    base_denom = o1.u + o2.u - 2.0 * o1.u * o2.u
    if abs(base_denom) <= _EPS:
        a = 0.5 * (o1.a + o2.a)
    else:
        a = (o1.a * o2.u + o2.a * o1.u - (o1.a + o2.a) * o1.u * o2.u) / base_denom

    return _normalize_opinion(b, d, u, a)


def averaging_fusion_many(opinions: Sequence[Opinion]) -> Opinion:
    """Combine dependent/correlated opinions symmetrically via multi-source ABF."""
    if not opinions:
        return Opinion(b=0.0, d=0.0, u=1.0, a=0.5)
    if len(opinions) == 1:
        op = opinions[0]
        return _normalize_opinion(op.b, op.d, op.u, op.a)

    dogmatic = [op for op in opinions if op.u <= _EPS]
    if dogmatic:
        return _average_dogmatic(dogmatic)

    # Harmonic inverse-uncertainty weighting matches Josang multi-source ABF without underflow.
    inv_u = [1.0 / op.u for op in opinions]
    weight_sum = sum(inv_u)
    n = float(len(opinions))
    b = sum(op.b * w for op, w in zip(opinions, inv_u)) / weight_sum
    d = sum(op.d * w for op, w in zip(opinions, inv_u)) / weight_sum
    u = n / weight_sum
    a = sum(op.a for op in opinions) / n
    return _normalize_opinion(b, d, u, a)


def averaging_fusion(o1: Opinion, o2: Opinion) -> Opinion:
    """Combine dependent opinions via idempotent Averaging Belief Fusion (ABF)."""
    return averaging_fusion_many((o1, o2))


def negate(o: Opinion) -> Opinion:
    """Return the Subjective Logic logical complement of an opinion."""
    return _normalize_opinion(o.d, o.b, o.u, 1.0 - o.a)


def _conjunction_pair(o1: Opinion, o2: Opinion) -> Opinion:
    """Compute binary Subjective Logic conjunction (multiplication) of independent opinions."""
    b_prod = o1.b * o2.b
    d_sum = o1.d + o2.d - o1.d * o2.d
    u_prod = o1.u * o2.u
    a_prod = o1.a * o2.a

    denom = 1.0 - a_prod
    if denom <= _EPS:
        # Continuous limit when a1 = a2 = 1.0 preserves b+d+u=1 and P(o1 AND o2)=P(o1)*P(o2).
        shared = 0.5 * (o1.b * o2.u + o1.u * o2.b)
        return _normalize_opinion(b_prod + shared, d_sum, u_prod + shared, a_prod)

    b_extra = ((1.0 - o1.a) * o2.a * o1.b * o2.u + o1.a * (1.0 - o2.a) * o1.u * o2.b) / denom
    u_extra = ((1.0 - o2.a) * o1.b * o2.u + (1.0 - o1.a) * o1.u * o2.b) / denom
    return _normalize_opinion(b_prod + b_extra, d_sum, u_prod + u_extra, a_prod)


def conjunction(opinions: Sequence[Opinion]) -> Opinion:
    """Compute logical conjunction (AND) over a sequence of independent opinions."""
    if not opinions:
        return Opinion(b=0.0, d=0.0, u=1.0, a=0.5)
    first = opinions[0]
    if len(opinions) == 1:
        return _normalize_opinion(first.b, first.d, first.u, first.a)
    return reduce(_conjunction_pair, opinions)


def coproduct(opinions: Sequence[Opinion]) -> Opinion:
    """Compute logical disjunction (OR / coproduct) over independent opinions via De Morgan duality."""
    if not opinions:
        return Opinion(b=0.0, d=0.0, u=1.0, a=0.5)
    return negate(conjunction([negate(op) for op in opinions]))


def age_opinion(
    o: Opinion,
    elapsed_days: float,
    half_life_days: float | None,
) -> Opinion:
    """Decay belief and disbelief exponentially into uncertainty over elapsed_days."""
    if half_life_days is None:
        return _normalize_opinion(o.b, o.d, o.u, o.a)
    if half_life_days <= 0.0:
        raise ValueError(f"half_life_days must be positive, got {half_life_days}")
    if elapsed_days <= 0.0:
        return _normalize_opinion(o.b, o.d, o.u, o.a)

    factor = 0.5 ** (float(elapsed_days) / float(half_life_days))
    b = o.b * factor
    d = o.d * factor
    u = 1.0 - b - d
    return _normalize_opinion(b, d, u, o.a)


def group_by_root(items: Sequence[tuple[str, _T]]) -> dict[str, list[_T]]:
    """Group (root_origin_id, item) pairs by canonical root origin identifier."""
    grouped: dict[str, list[_T]] = defaultdict(list)
    for root_origin_id, item in items:
        grouped[str(root_origin_id)].append(item)
    return dict(grouped)


def fuse_lineage_opinions(items: Sequence[tuple[str, Opinion]]) -> Opinion:
    """Fuse opinions using ABF within shared root_origin_id and A-CBF across distinct roots."""
    if not items:
        return Opinion(b=0.0, d=0.0, u=1.0, a=0.5)

    grouped = group_by_root(items)
    # Sort root keys so fusion is bit-identical regardless of input order.
    per_root_opinions = [
        averaging_fusion_many(grouped[root_id]) for root_id in sorted(grouped.keys())
    ]
    return reduce(cumulative_fusion, per_root_opinions)
