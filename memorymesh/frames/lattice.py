"""ATMS context scope lattice over normalized ContextFrame environments."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

from memorymesh.domain.models import ContextFrame

DEFAULT_DIMENSION_UNIVERSES: dict[str, tuple[str, ...]] = {
    "env": ("dev", "staging", "prod"),
    "environment": ("dev", "staging", "prod"),
    "tenant_tier": ("free", "pro", "enterprise"),
    "region": ("eu", "us", "apac"),
}

_HIERARCHY_SEPARATORS = ("-", "/", ".", ":")
_SEGMENT_SPLIT_RE = re.compile(r"[-/.:]")


def _is_negated(value: str) -> bool:
    return value.startswith("!") and len(value) > 1


def _strip_negation(value: str) -> str:
    return value[1:] if _is_negated(value) else value


def _negate(value: str) -> str:
    return value[1:] if _is_negated(value) else f"!{value}"


def _literal_subsumes(general: str, specific: str) -> bool:
    if general == specific:
        return True
    return any(specific.startswith(general + sep) for sep in _HIERARCHY_SEPARATORS)


def _value_subsumes(general: str, specific: str) -> bool:
    g_neg = _is_negated(general)
    s_neg = _is_negated(specific)
    if not g_neg and not s_neg:
        return _literal_subsumes(general, specific)
    if g_neg and not s_neg:
        return not _values_overlap(_strip_negation(general), specific)
    if not g_neg and s_neg:
        return False
    return _literal_subsumes(_strip_negation(specific), _strip_negation(general))


def _values_overlap(v1: str, v2: str) -> bool:
    n1 = _is_negated(v1)
    n2 = _is_negated(v2)
    if not n1 and not n2:
        return _literal_subsumes(v1, v2) or _literal_subsumes(v2, v1)
    if n1 and not n2:
        return not _literal_subsumes(_strip_negation(v1), v2)
    if not n1 and n2:
        return not _literal_subsumes(_strip_negation(v2), v1)
    return True


def frames_overlap(f1: ContextFrame, f2: ContextFrame) -> bool:
    """Return True iff f1 and f2 agree on all shared dimensions (missing = wildcard *)."""
    shared_keys = f1.dimensions.keys() & f2.dimensions.keys()
    return all(_values_overlap(f1.dimensions[k], f2.dimensions[k]) for k in shared_keys)


def frame_subsumes(general: ContextFrame, specific: ContextFrame) -> bool:
    """Return True iff every situation matched by specific is also matched by general."""
    for key, gen_val in general.dimensions.items():
        spec_val = specific.dimensions.get(key)
        if spec_val is None or not _value_subsumes(gen_val, spec_val):
            return False
    return True


def _value_specificity_weight(value: str) -> float:
    if _is_negated(value):
        return 0.5
    segments = [seg for seg in _SEGMENT_SPLIT_RE.split(value) if seg]
    depth = max(len(segments), 1)
    return 1.0 + 0.25 * (depth - 1)


def frame_specificity(f: ContextFrame) -> float:
    """Return bounded monotonic specificity score in [0.0, 1.0) for frame constraints."""
    if not f.dimensions:
        return 0.0
    total_weight = sum(_value_specificity_weight(val) for val in f.dimensions.values())
    return 1.0 - 1.0 / (1.0 + total_weight)


def context_fit(claim_frame: ContextFrame, query_frame: ContextFrame) -> float:
    """Score applicability of claim_frame to query_frame in [0.0, 1.0]."""
    if not frames_overlap(claim_frame, query_frame):
        return 0.0
    if claim_frame.context_hash == query_frame.context_hash:
        return 1.0

    matched_score = 0.0
    query_weight = float(len(query_frame.dimensions))
    for key, q_val in query_frame.dimensions.items():
        c_val = claim_frame.dimensions.get(key)
        if c_val is None:
            continue
        if c_val == q_val:
            matched_score += 1.0
        elif _value_subsumes(c_val, q_val):
            matched_score += 0.75
        elif _value_subsumes(q_val, c_val):
            matched_score += 0.50

    extra_claim_weight = float(
        sum(1 for key in claim_frame.dimensions if key not in query_frame.dimensions)
    )
    return (1.0 + matched_score) / (1.0 + query_weight + 0.5 * extra_claim_weight)


def _complement_values(
    dim: str,
    inc_val: str | None,
    challenger_val: str,
    universes: Mapping[str, Sequence[str]],
) -> list[str]:
    if dim in universes:
        universe = universes[dim]
        if challenger_val in universe:
            return [
                item
                for item in universe
                if item != challenger_val and (inc_val is None or _value_subsumes(inc_val, item))
            ]
        if _is_negated(challenger_val):
            pos = _strip_negation(challenger_val)
            if pos in universe and (inc_val is None or _value_subsumes(inc_val, pos)):
                return [pos]

    if inc_val is None:
        return [_negate(challenger_val)]
    return []


def carve_out_remainder(
    incumbent: ContextFrame,
    challenger: ContextFrame,
    *,
    universes: Mapping[str, Sequence[str]] | None = None,
) -> list[ContextFrame]:
    """Partition incumbent minus challenger into pairwise disjoint remainder ContextFrames."""
    if not frames_overlap(incumbent, challenger):
        return [incumbent]
    if frame_subsumes(challenger, incumbent):
        return []

    universe_map = universes if universes is not None else DEFAULT_DIMENSION_UNIVERSES
    prefix_dims = dict(incumbent.dimensions)
    remainders: list[ContextFrame] = []

    for key in sorted(challenger.dimensions):
        ch_val = challenger.dimensions[key]
        inc_val = incumbent.dimensions.get(key)
        if inc_val is not None and not (_value_subsumes(inc_val, ch_val) and inc_val != ch_val):
            continue

        for comp_val in _complement_values(key, inc_val, ch_val, universe_map):
            slice_dims = dict(prefix_dims)
            slice_dims[key] = comp_val
            remainders.append(ContextFrame(dimensions=slice_dims))

        prefix_dims[key] = ch_val

    return remainders
