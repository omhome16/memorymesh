"""Unit tests for the bi-temporal Allen interval engine, temporal parser, and ATMS context lattice."""

from datetime import datetime, timedelta, timezone

import pytest

from memorymesh.chronos.intervals import (
    DISJOINT_RELATIONS,
    OVERLAPPING_RELATIONS,
    AllenRelation,
    TimeInterval,
    allen_inverse,
    allen_relation,
    intervals_overlap,
)
from memorymesh.chronos.temporal_parser import TemporalParseResult, resolve_temporal_expression
from memorymesh.domain.models import AuthorityTier, ContextFrame
from memorymesh.frames.lattice import (
    carve_out_remainder,
    context_fit,
    frame_specificity,
    frame_subsumes,
    frames_overlap,
)


def dt(y: int, m: int, d: int, hour: int = 0, minute: int = 0) -> datetime:
    """Return a UTC-aware datetime helper for concise test cases."""
    return datetime(y, m, d, hour, minute, tzinfo=timezone.utc)


def test_allen_distinguishes_succession_from_overlap() -> None:
    """Adjacent half-open intervals [start, end) meet without overlapping."""
    a = TimeInterval(dt(2026, 8, 1), dt(2026, 8, 18))
    b = TimeInterval(dt(2026, 8, 18), None)
    assert allen_relation(a, b) == AllenRelation.MEETS
    assert intervals_overlap(a, b) is False

    c = TimeInterval(dt(2026, 8, 10), None)
    assert allen_relation(a, c) == AllenRelation.OVERLAPS
    assert intervals_overlap(a, c) is True


def test_all_13_allen_relations_and_inverse_symmetry() -> None:
    """Every one of the 13 Allen relations must be classified accurately with exact inverses."""
    base = TimeInterval(dt(2026, 8, 10), dt(2026, 8, 20))
    cases = [
        (TimeInterval(dt(2026, 8, 1), dt(2026, 8, 5)), base, AllenRelation.BEFORE),
        (TimeInterval(dt(2026, 8, 1), dt(2026, 8, 10)), base, AllenRelation.MEETS),
        (TimeInterval(dt(2026, 8, 5), dt(2026, 8, 15)), base, AllenRelation.OVERLAPS),
        (TimeInterval(dt(2026, 8, 5), dt(2026, 8, 20)), base, AllenRelation.FINISHED_BY),
        (TimeInterval(dt(2026, 8, 5), dt(2026, 8, 25)), base, AllenRelation.CONTAINS),
        (TimeInterval(dt(2026, 8, 10), dt(2026, 8, 15)), base, AllenRelation.STARTS),
        (TimeInterval(dt(2026, 8, 10), dt(2026, 8, 20)), base, AllenRelation.EQUALS),
        (TimeInterval(dt(2026, 8, 10), dt(2026, 8, 25)), base, AllenRelation.STARTED_BY),
        (TimeInterval(dt(2026, 8, 12), dt(2026, 8, 18)), base, AllenRelation.DURING),
        (TimeInterval(dt(2026, 8, 15), dt(2026, 8, 20)), base, AllenRelation.FINISHES),
        (TimeInterval(dt(2026, 8, 15), dt(2026, 8, 25)), base, AllenRelation.OVERLAPPED_BY),
        (TimeInterval(dt(2026, 8, 20), dt(2026, 8, 25)), base, AllenRelation.MET_BY),
        (TimeInterval(dt(2026, 8, 22), dt(2026, 8, 25)), base, AllenRelation.AFTER),
    ]

    seen_relations: set[AllenRelation] = set()
    for left, right, expected in cases:
        rel = allen_relation(left, right)
        assert rel == expected
        seen_relations.add(rel)
        assert allen_relation(right, left) == allen_inverse(rel)
        assert intervals_overlap(left, right) is (rel not in DISJOINT_RELATIONS)
        assert intervals_overlap(left, right) is (rel in OVERLAPPING_RELATIONS)

    assert len(seen_relations) == 13


def test_allen_unbounded_intervals_and_validation() -> None:
    """Open-ended intervals (+inf) and half-open point membership must behave consistently."""
    open_early = TimeInterval(dt(2026, 8, 1), None)
    open_late = TimeInterval(dt(2026, 8, 10), None)
    bounded = TimeInterval(dt(2026, 8, 10), dt(2026, 8, 20))

    assert allen_relation(open_early, open_late) == AllenRelation.FINISHED_BY
    assert allen_relation(open_late, open_early) == AllenRelation.FINISHES
    assert allen_relation(open_early, open_early) == AllenRelation.EQUALS
    assert allen_relation(open_early, bounded) == AllenRelation.CONTAINS
    assert allen_relation(bounded, open_early) == AllenRelation.DURING
    assert intervals_overlap(open_early, open_late) is True

    # Half-open [start, end) contains start and excludes end.
    assert bounded.contains_point(dt(2026, 8, 10)) is True
    assert bounded.contains_point(dt(2026, 8, 19, 23, 59)) is True
    assert bounded.contains_point(dt(2026, 8, 20)) is False

    # Naive timestamps normalize to UTC; end < start raises ValueError.
    naive = TimeInterval(datetime(2026, 8, 1), datetime(2026, 8, 5))
    assert naive.start.tzinfo == timezone.utc
    with pytest.raises(ValueError):
        TimeInterval(dt(2026, 8, 10), dt(2026, 8, 1))


def test_temporal_parser_anchors_relative_and_month_expressions() -> None:
    """Parser must deterministically anchor month names, relative days, and ranges."""
    ref = dt(2026, 9, 5)
    aug = resolve_temporal_expression("in August", ref, tense="PAST")
    assert isinstance(aug, TemporalParseResult)
    assert aug.interval.start == dt(2026, 8, 1)
    assert aug.interval.end == dt(2026, 9, 1)
    assert aug.ambiguous is False
    assert aug.plausibility_anomaly is False

    yest = resolve_temporal_expression("yesterday", ref, tense="PAST")
    assert yest.interval.start == dt(2026, 9, 4)
    assert yest.interval.end == dt(2026, 9, 5)

    # Cross-year anchoring for months without explicit year.
    dec_past = resolve_temporal_expression("in December", ref, tense="PAST")
    assert dec_past.interval.start == dt(2025, 12, 1)
    assert dec_past.interval.end == dt(2026, 1, 1)

    mar_future = resolve_temporal_expression("in March", ref, tense="FUTURE")
    assert mar_future.interval.start == dt(2027, 3, 1)
    assert mar_future.interval.end == dt(2027, 4, 1)


def test_temporal_parser_handles_ranges_weekdays_quarters_and_ambiguity() -> None:
    """Parser must resolve date ranges, open bounds, quarters, times, and vague markers."""
    ref_tue = dt(2026, 9, 8)  # Tuesday

    rng = resolve_temporal_expression("from Aug 24 to Aug 27", ref_tue, tense="PAST")
    assert rng.interval.start == dt(2026, 8, 24)
    assert rng.interval.end == dt(2026, 8, 28)

    since = resolve_temporal_expression("since Aug 18", ref_tue, tense="PAST")
    assert since.interval.start == dt(2026, 8, 18)
    assert since.interval.end is None

    until_fri = resolve_temporal_expression("until Friday", ref_tue, tense="FUTURE")
    assert until_fri.interval.start == ref_tue
    assert until_fri.interval.end == dt(2026, 9, 12)

    q3 = resolve_temporal_expression("Q3 2026", ref_tue)
    assert q3.interval.start == dt(2026, 7, 1)
    assert q3.interval.end == dt(2026, 10, 1)

    fri_8pm = resolve_temporal_expression("Friday 8:00 PM", ref_tue, tense="FUTURE")
    assert fri_8pm.interval.start == dt(2026, 9, 11, 20, 0)

    # Default PRESENT tense on "until Friday" from Saturday resolves forward to next Friday.
    ref_sat = dt(2026, 9, 5)
    until_next_fri = resolve_temporal_expression("until Friday", ref_sat)
    assert until_next_fri.interval.start == ref_sat
    assert until_next_fri.interval.end == dt(2026, 9, 12)

    # Shared year propagates from right bound to yearless left bound; time range uses exact endpoints.
    shared_yr = resolve_temporal_expression("from Aug 24 to Aug 27, 2025", ref_sat, tense="PAST")
    assert shared_yr.interval.start == dt(2025, 8, 24)
    assert shared_yr.interval.end == dt(2025, 8, 28)

    time_rng = resolve_temporal_expression("from 8:00 PM to 8:30 PM", ref_sat)
    assert time_rng.interval.start == dt(2026, 9, 5, 20, 0)
    assert time_rng.interval.end == dt(2026, 9, 5, 20, 30)

    vague = resolve_temporal_expression("recently", ref_tue, tense="PAST")
    assert vague.ambiguous is True
    assert vague.uncertainty_boost > 0.0


def test_temporal_parser_plausibility_clamp_flags_anomalies() -> None:
    """Low-tier backdated claims, tense mismatches, and extreme dates must be flagged."""
    ref = dt(2026, 9, 5)

    # Low-tier source backdating > 90 days raises anomaly flag and uncertainty boost.
    low_tier_backdate = resolve_temporal_expression(
        "2024-01-15",
        ref,
        tense="PAST",
        authority_tier=AuthorityTier.T4_UNVERIFIED_EXTERNAL,
    )
    assert low_tier_backdate.plausibility_anomaly is True
    assert low_tier_backdate.uncertainty_boost > 0.0
    assert low_tier_backdate.interval.start == dt(2024, 1, 15)

    # Authoritative T1 source recording an older date within general bounds is valid.
    t1_history = resolve_temporal_expression(
        "2024-01-15",
        ref,
        tense="PAST",
        authority_tier=AuthorityTier.T1_SYSTEM_OF_RECORD,
    )
    assert t1_history.plausibility_anomaly is False

    # Extreme out-of-range outlier is clamped and flagged regardless of tier.
    extreme_past = resolve_temporal_expression("1850-01-01", ref, tense="PAST")
    assert extreme_past.plausibility_anomaly is True
    assert extreme_past.clamped is True
    assert extreme_past.interval.start >= ref - timedelta(days=3650)

    # Explicit future date under PAST tense is flagged.
    tense_mismatch = resolve_temporal_expression("2028-01-01", ref, tense="PAST")
    assert tense_mismatch.plausibility_anomaly is True


def test_frame_lattice_handles_prod_staging_disjoint_and_specificity() -> None:
    """Lattice must respect disjoint environments, wildcard subsumption, fit, and remainders."""
    prod = ContextFrame(dimensions={"env": "prod"})
    staging = ContextFrame(dimensions={"env": "staging"})
    global_f = ContextFrame(dimensions={})
    ent_prod = ContextFrame(dimensions={"env": "prod", "tenant_tier": "enterprise"})

    assert frames_overlap(prod, staging) is False
    assert frames_overlap(global_f, prod) is True
    assert frame_subsumes(global_f, prod) is True
    assert frame_subsumes(prod, global_f) is False
    assert frame_specificity(ent_prod) > frame_specificity(prod) > frame_specificity(global_f)
    assert 0.0 <= frame_specificity(ent_prod) < 1.0
    assert context_fit(prod, prod) == 1.0
    assert context_fit(prod, staging) == 0.0
    assert 0.0 < context_fit(global_f, prod) < 1.0
    assert context_fit(prod, ent_prod) > context_fit(global_f, ent_prod)

    rem = carve_out_remainder(global_f, prod)
    assert rem  # returns staging/dev remainders
    assert {r.dimensions.get("env") for r in rem} == {"dev", "staging"}
    for r in rem:
        assert frames_overlap(r, prod) is False


def test_frame_lattice_handles_hierarchies_unseen_dimensions_and_multi_dim_remainder() -> None:
    """Lattice must support hierarchical prefixes, unseen dimensions, and disjoint multi-dim carving."""
    eu = ContextFrame(dimensions={"region": "eu"})
    eu_west = ContextFrame(dimensions={"region": "eu-west-1"})
    us_east = ContextFrame(dimensions={"region": "us-east-1"})
    assert frame_subsumes(eu, eu_west) is True
    assert frame_subsumes(eu_west, eu) is False
    assert frames_overlap(eu, us_east) is False

    # Prefix trap check: "pro" must not subsume "prod".
    pro = ContextFrame(dimensions={"tenant_tier": "pro"})
    prod = ContextFrame(dimensions={"env": "prod"})
    assert frames_overlap(pro, prod) is True  # different dimensions

    tier_pro = ContextFrame(dimensions={"env": "pro"})
    assert frames_overlap(tier_pro, prod) is False
    assert frame_subsumes(tier_pro, prod) is False

    # Unseen user-defined dimensions (non-hardcoded).
    travel = ContextFrame(dimensions={"context": "intl_travel"})
    home = ContextFrame(dimensions={"context": "home"})
    global_f = ContextFrame(dimensions={})
    assert frames_overlap(travel, home) is False
    assert frames_overlap(travel, prod) is True

    unseen_rem = carve_out_remainder(global_f, travel)
    assert len(unseen_rem) == 1
    assert frames_overlap(unseen_rem[0], travel) is False
    assert frames_overlap(unseen_rem[0], home) is True
    assert frame_subsumes(unseen_rem[0], home) is True

    # Multi-dimensional remainder must produce pairwise disjoint slices disjoint from challenger.
    ent_prod = ContextFrame(dimensions={"env": "prod", "tenant_tier": "enterprise"})
    multi_rem = carve_out_remainder(global_f, ent_prod)
    assert len(multi_rem) == 4
    for i, r in enumerate(multi_rem):
        assert frames_overlap(r, ent_prod) is False
        for j in range(i + 1, len(multi_rem)):
            assert frames_overlap(r, multi_rem[j]) is False

    # Subsuming challenger produces empty remainder; disjoint challenger keeps incumbent.
    assert carve_out_remainder(prod, global_f) == []
    assert carve_out_remainder(prod, ContextFrame(dimensions={"env": "staging"})) == [prod]
