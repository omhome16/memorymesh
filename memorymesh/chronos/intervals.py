"""Bi-temporal Allen interval algebra over half-open intervals [start, end)."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, field_validator, model_validator


def _ensure_utc(value: datetime) -> datetime:
    """Normalize naive or offset datetimes into timezone-aware UTC timestamps."""
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


class AllenRelation(StrEnum):
    """Allen's 13 mutually exclusive interval relations over [start, end)."""

    BEFORE = "BEFORE"
    MEETS = "MEETS"
    OVERLAPS = "OVERLAPS"
    FINISHED_BY = "FINISHED_BY"
    CONTAINS = "CONTAINS"
    STARTS = "STARTS"
    EQUALS = "EQUALS"
    STARTED_BY = "STARTED_BY"
    DURING = "DURING"
    FINISHES = "FINISHES"
    OVERLAPPED_BY = "OVERLAPPED_BY"
    MET_BY = "MET_BY"
    AFTER = "AFTER"


DISJOINT_RELATIONS: frozenset[AllenRelation] = frozenset(
    {
        AllenRelation.BEFORE,
        AllenRelation.MEETS,
        AllenRelation.MET_BY,
        AllenRelation.AFTER,
    }
)

OVERLAPPING_RELATIONS: frozenset[AllenRelation] = frozenset(
    rel for rel in AllenRelation if rel not in DISJOINT_RELATIONS
)

_ALLEN_INVERSES: dict[AllenRelation, AllenRelation] = {
    AllenRelation.BEFORE: AllenRelation.AFTER,
    AllenRelation.AFTER: AllenRelation.BEFORE,
    AllenRelation.MEETS: AllenRelation.MET_BY,
    AllenRelation.MET_BY: AllenRelation.MEETS,
    AllenRelation.OVERLAPS: AllenRelation.OVERLAPPED_BY,
    AllenRelation.OVERLAPPED_BY: AllenRelation.OVERLAPS,
    AllenRelation.FINISHED_BY: AllenRelation.FINISHES,
    AllenRelation.FINISHES: AllenRelation.FINISHED_BY,
    AllenRelation.CONTAINS: AllenRelation.DURING,
    AllenRelation.DURING: AllenRelation.CONTAINS,
    AllenRelation.STARTS: AllenRelation.STARTED_BY,
    AllenRelation.STARTED_BY: AllenRelation.STARTS,
    AllenRelation.EQUALS: AllenRelation.EQUALS,
}


class TimeInterval(BaseModel):
    """Immutable half-open temporal interval [start, end) where end=None denotes +inf."""

    model_config = ConfigDict(frozen=True)

    start: datetime
    end: datetime | None = None

    def __init__(self, start: datetime, end: datetime | None = None, **data: Any) -> None:
        super().__init__(start=start, end=end, **data)

    @field_validator("start")
    @classmethod
    def _normalize_start(cls, value: datetime) -> datetime:
        return _ensure_utc(value)

    @field_validator("end")
    @classmethod
    def _normalize_end(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        return _ensure_utc(value)

    @model_validator(mode="after")
    def _validate_bounds(self) -> TimeInterval:
        if self.end is not None and self.end < self.start:
            raise ValueError("TimeInterval end cannot precede start")
        return self

    @property
    def is_unbounded(self) -> bool:
        """Return True when the upper bound is open (+inf)."""
        return self.end is None

    def contains_point(self, instant: datetime) -> bool:
        """Return True iff instant lies inside the half-open interval [start, end)."""
        ts = _ensure_utc(instant)
        if ts < self.start:
            return False
        return self.end is None or ts < self.end

    def intersection(self, other: TimeInterval) -> TimeInterval | None:
        """Return the overlapping half-open sub-interval, or None when disjoint."""
        if not intervals_overlap(self, other):
            return None
        start = max(self.start, other.start)
        if self.end is None:
            end = other.end
        elif other.end is None:
            end = self.end
        else:
            end = min(self.end, other.end)
        return TimeInterval(start=start, end=end)


def _cmp_end(a_end: datetime | None, b_end: datetime | None) -> int:
    """Compare two upper bounds where None represents +infinity."""
    if a_end is None and b_end is None:
        return 0
    if a_end is None:
        return 1
    if b_end is None:
        return -1
    if a_end < b_end:
        return -1
    if a_end > b_end:
        return 1
    return 0


def _cmp_end_vs_start(end: datetime | None, start: datetime) -> int:
    """Compare an interval upper bound (possibly +inf) against a finite start bound."""
    if end is None or end > start:
        return 1
    if end < start:
        return -1
    return 0


def _is_empty(interval: TimeInterval) -> bool:
    return interval.end is not None and interval.end == interval.start


def allen_inverse(relation: AllenRelation) -> AllenRelation:
    """Return the exact symmetric inverse for any of the 13 Allen relations."""
    return _ALLEN_INVERSES[relation]


def intervals_overlap(a: TimeInterval, b: TimeInterval) -> bool:
    """Return True iff half-open intervals [a.start, a.end) and [b.start, b.end) intersect."""
    if _is_empty(a) or _is_empty(b):
        return False
    return _cmp_end_vs_start(b.end, a.start) > 0 and _cmp_end_vs_start(a.end, b.start) > 0


def allen_relation(a: TimeInterval, b: TimeInterval) -> AllenRelation:
    """Classify the exact Allen interval relation between half-open intervals a and b."""
    # Degenerate zero-width intervals [t, t) never overlap any interval.
    if _is_empty(a) and _is_empty(b):
        if a.start < b.start:
            return AllenRelation.BEFORE
        if a.start > b.start:
            return AllenRelation.AFTER
        return AllenRelation.EQUALS
    if _is_empty(a):
        if a.start < b.start:
            return AllenRelation.BEFORE
        if a.start == b.start:
            return AllenRelation.MEETS
        if _cmp_end_vs_start(b.end, a.start) > 0:
            return AllenRelation.DURING
        if b.end == a.start:
            return AllenRelation.MET_BY
        return AllenRelation.AFTER
    if _is_empty(b):
        return allen_inverse(allen_relation(b, a))

    if a.start < b.start:
        end_vs_b_start = _cmp_end_vs_start(a.end, b.start)
        if end_vs_b_start < 0:
            return AllenRelation.BEFORE
        if end_vs_b_start == 0:
            return AllenRelation.MEETS
        end_cmp = _cmp_end(a.end, b.end)
        if end_cmp < 0:
            return AllenRelation.OVERLAPS
        if end_cmp == 0:
            return AllenRelation.FINISHED_BY
        return AllenRelation.CONTAINS

    if a.start == b.start:
        end_cmp = _cmp_end(a.end, b.end)
        if end_cmp < 0:
            return AllenRelation.STARTS
        if end_cmp == 0:
            return AllenRelation.EQUALS
        return AllenRelation.STARTED_BY

    end_vs_a_start = _cmp_end_vs_start(b.end, a.start)
    if end_vs_a_start < 0:
        return AllenRelation.AFTER
    if end_vs_a_start == 0:
        return AllenRelation.MET_BY
    end_cmp = _cmp_end(a.end, b.end)
    if end_cmp < 0:
        return AllenRelation.DURING
    if end_cmp == 0:
        return AllenRelation.FINISHES
    return AllenRelation.OVERLAPPED_BY
