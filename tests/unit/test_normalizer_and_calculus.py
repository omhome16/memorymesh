"""Unit tests for Veritas value normalization and Axiom conflict resolution calculus."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from memorymesh.axiom.calculus import (
    CandidateRelation,
    PolicyConfig,
    ResolutionPlan,
    ResolutionStep,
    dominance_score,
    resolve_conflict,
)
from memorymesh.domain.models import (
    ActionType,
    Assertion,
    AuthorityTier,
    Claim,
    ContextFrame,
    Opinion,
    RelationLabel,
)
from memorymesh.domain.registry import ValueType
from memorymesh.veritas.normalizer import (
    NormalizedValue,
    compare_semver,
    compute_json_patch,
    normalize_value,
    values_equal,
)


def _mk_claim(
    cid: str,
    val: object,
    env: str,
    tier_b: float,
    tier: AuthorityTier,
    day: int,
    *,
    tx_day: int | None = None,
    valid_end_day: int | None = None,
    qualifiers: dict | None = None,
    root_origin_ids: list[str] | None = None,
    locked: bool = False,
    assertions: list[Assertion] | None = None,
    channel_auth: str = "verified",
) -> Claim:
    t_valid_start = datetime(2026, 8, day, 12, 0, tzinfo=timezone.utc)
    t_valid_end = (
        datetime(2026, 8, valid_end_day, 12, 0, tzinfo=timezone.utc)
        if valid_end_day is not None
        else None
    )
    t_tx_start = datetime(2026, 8, tx_day if tx_day is not None else day, 12, 0, tzinfo=timezone.utc)
    if assertions is None and channel_auth != "verified":
        assertions = [
            Assertion(
                claim_id=cid,
                source_id=f"src_{cid}",
                root_origin_id=(root_origin_ids[0] if root_origin_ids else f"src_{cid}"),
                authority_tier=tier,
                channel_auth=channel_auth,
                opinion=Opinion(b=tier_b, d=0.0, u=round(1.0 - tier_b, 6), a=0.5),
            )
        ]
    return Claim(
        claim_id=cid,
        subject_uri="ent_srv_a",
        predicate="runs_runtime",
        object_value=val,
        qualifiers=qualifiers or {},
        surface_text=f"Server A runs {val} in {env}",
        context_frame=ContextFrame(dimensions={"env": env}),
        t_valid_start=t_valid_start,
        t_valid_end=t_valid_end,
        t_tx_start=t_tx_start,
        opinion=Opinion(b=tier_b, d=0.0, u=round(1.0 - tier_b, 6), a=0.5),
        authority_tier=tier,
        primary_source_id=f"src_{cid}",
        root_origin_ids=root_origin_ids if root_origin_ids is not None else [f"src_{cid}"],
        locked=locked,
        assertions=assertions or [],
    )


def test_unit_and_semver_normalization() -> None:
    a = normalize_value("100 ms", ValueType.DURATION)
    b = normalize_value("0.1 s", ValueType.DURATION)
    assert isinstance(a, NormalizedValue)
    assert values_equal(a, b, ValueType.DURATION) is True

    d1 = normalize_value("90 days", ValueType.DURATION, canonical_unit="day")
    d2 = normalize_value("180 days", ValueType.DURATION, canonical_unit="day")
    assert d1.canonical == pytest.approx(90.0)
    assert d1.unit == "day"
    assert values_equal(d1, d2, ValueType.DURATION) is False

    v1 = normalize_value("Python 3.10", ValueType.VERSION)
    v2 = normalize_value("3.12", ValueType.VERSION)
    assert v1.canonical == "3.10" and v2.canonical == "3.12"
    assert values_equal(v1, v2, ValueType.VERSION) is False

    v3 = normalize_value("v3.10.0", ValueType.VERSION)
    assert values_equal(v1, v3, ValueType.VERSION) is True
    assert compare_semver("Python 3.9", "Python 3.10") == -1
    assert compare_semver("Python 3.12", "v3.10") == 1
    assert compare_semver(v1, v3) == 0
    assert compare_semver("3.10", "3.1") == 1
    assert compare_semver("3.11", "3.1.1") == 1

    # Cross-unit equality even when normalized into different target canonical_units
    a_ms = normalize_value("100 ms", ValueType.DURATION, canonical_unit="ms")
    b_sec = normalize_value("0.1 s", ValueType.DURATION, canonical_unit="s")
    assert values_equal(a_ms, b_sec, ValueType.DURATION) is True

    with pytest.raises(ValueError):
        normalize_value(None, ValueType.STRING)


def test_number_bool_enum_string_and_json_patch() -> None:
    r1 = normalize_value("100 req/s", ValueType.NUMBER)
    r2 = normalize_value("6000 req/min", ValueType.NUMBER)
    r3 = normalize_value("150 req/s", ValueType.NUMBER)
    assert values_equal(r1, r2, ValueType.NUMBER) is True
    assert values_equal(r1, r3, ValueType.NUMBER) is False

    dist1 = normalize_value("1.5 km", ValueType.NUMBER)
    dist2 = normalize_value("1500 m", ValueType.NUMBER)
    assert values_equal(dist1, dist2, ValueType.NUMBER) is True

    assert values_equal(
        normalize_value("yes", ValueType.BOOL),
        normalize_value(True, ValueType.BOOL),
        ValueType.BOOL,
    )
    assert not values_equal(
        normalize_value("off", ValueType.BOOL),
        normalize_value("1", ValueType.BOOL),
        ValueType.BOOL,
    )
    assert values_equal(
        normalize_value("PROD ", ValueType.ENUM),
        normalize_value("prod", ValueType.ENUM),
        ValueType.ENUM,
    )
    assert values_equal(
        normalize_value("  Pour   Over ", ValueType.STRING),
        normalize_value("pour over", ValueType.STRING),
        ValueType.STRING,
    )

    old_q = {
        "time": "8:00 PM",
        "venue": "Indiranagar",
        "attendees": ["CEO", "Partner"],
        "limits": {"rate": 100, "burst": 200},
        "a/b~c": "old",
        "obsolete": True,
    }
    new_q = {
        "time": "8:30 PM",
        "venue": "Indiranagar",
        "attendees": ["CEO", "Partner"],
        "limits": {"rate": 150, "burst": 200},
        "a/b~c": "new",
        "dress_code": "smart_casual",
    }
    patch = compute_json_patch(old_q, new_q)
    assert {"op": "replace", "path": "/time", "value": "8:30 PM"} in patch
    assert {"op": "replace", "path": "/limits/rate", "value": 150} in patch
    assert {"op": "replace", "path": "/a~1b~0c", "value": "new"} in patch
    assert {"op": "add", "path": "/dress_code", "value": "smart_casual"} in patch
    assert {"op": "remove", "path": "/obsolete"} in patch
    assert all(op["path"] != "/venue" for op in patch)
    assert all(op["path"] != "/limits/burst" for op in patch)


def test_calculus_decides_replace_coexist_reject_and_disputed() -> None:
    policy = PolicyConfig()
    inc = _mk_claim("c1", "3.10", "prod", 0.88, AuthorityTier.T1_SYSTEM_OF_RECORD, 1)

    # Tier 4 rumor -> REJECT
    rumor = _mk_claim("c2", "2.7", "prod", 0.22, AuthorityTier.T4_UNVERIFIED_EXTERNAL, 14)
    res_rej = resolve_conflict(
        rumor, [CandidateRelation(claim=inc, label=RelationLabel.CONTRADICTION)], policy
    )
    assert isinstance(res_rej, ResolutionPlan)
    assert res_rej.primary_action == ActionType.REJECT

    # Staging vs Prod -> COEXIST
    stg = _mk_claim("c3", "3.12", "staging", 0.80, AuthorityTier.T2_OWNER_OR_EXEC, 10)
    res_co = resolve_conflict(
        stg, [CandidateRelation(claim=inc, label=RelationLabel.CONTEXTUAL_SPLIT)], policy
    )
    assert res_co.primary_action == ActionType.COEXIST

    # Tier 1 upgrade -> REPLACE (SUCCESSION)
    upg = _mk_claim("c4", "3.12", "prod", 0.90, AuthorityTier.T1_SYSTEM_OF_RECORD, 20)
    res_rep = resolve_conflict(
        upg, [CandidateRelation(claim=inc, label=RelationLabel.CONTRADICTION)], policy
    )
    assert res_rep.primary_action == ActionType.REPLACE
    assert res_rep.steps[0].supersession_kind == "SUCCESSION"

    # Equal-tier tie -> DISPUTED
    tie = _mk_claim("c5", "3.11", "prod", 0.88, AuthorityTier.T1_SYSTEM_OF_RECORD, 1)
    res_disp = resolve_conflict(
        tie, [CandidateRelation(claim=inc, label=RelationLabel.CONTRADICTION)], policy
    )
    assert res_disp.primary_action == ActionType.DISPUTED


def test_calculus_modify_correction_corroborate_and_safety_gates() -> None:
    policy = PolicyConfig()

    # Empty candidates -> ADD
    fresh = _mk_claim("c_add", "3.10", "prod", 0.88, AuthorityTier.T1_SYSTEM_OF_RECORD, 1)
    res_add = resolve_conflict(fresh, [], policy)
    assert res_add.primary_action == ActionType.ADD
    assert all(isinstance(step, ResolutionStep) for step in res_add.steps)

    # MODIFY with RFC-6902 patch preserving untouched qualifiers
    inc_rate = _mk_claim(
        "c_rate_1",
        "100 req/s",
        "prod",
        0.85,
        AuthorityTier.T2_OWNER_OR_EXEC,
        2,
        qualifiers={"rate_limit": 100, "burst": 200, "unit": "req/s"},
    )
    upd_rate = _mk_claim(
        "c_rate_2",
        "150 req/s",
        "prod",
        0.86,
        AuthorityTier.T2_OWNER_OR_EXEC,
        5,
        qualifiers={"rate_limit": 150, "burst": 200, "unit": "req/s"},
    )
    res_mod = resolve_conflict(
        upd_rate,
        [CandidateRelation(claim=inc_rate, label=RelationLabel.REFINEMENT)],
        policy,
    )
    assert res_mod.primary_action == ActionType.MODIFY
    assert res_mod.steps[0].patch == [{"op": "replace", "path": "/rate_limit", "value": 150}]

    # REPLACE (CORRECTION): later audit corrects earlier erroneous record at same/earlier valid time
    wrong_belief = _mk_claim(
        "c_err", "3.10", "prod", 0.76, AuthorityTier.T2_OWNER_OR_EXEC, 18, tx_day=18
    )
    audit_fix = _mk_claim(
        "c_fix", "3.12", "prod", 0.94, AuthorityTier.T1_SYSTEM_OF_RECORD, 18, tx_day=26
    )
    res_corr = resolve_conflict(
        audit_fix,
        [CandidateRelation(claim=wrong_belief, label=RelationLabel.CONTRADICTION)],
        policy,
        supersession_cue=True,
    )
    assert res_corr.primary_action == ActionType.REPLACE
    assert res_corr.steps[0].supersession_kind == "CORRECTION"

    # Tier 3 team chat rumor cannot override Tier 1 even if newer
    inc_t1 = _mk_claim("c_t1", "3.10", "prod", 0.90, AuthorityTier.T1_SYSTEM_OF_RECORD, 1)
    chat_t3 = _mk_claim("c_t3", "2.7", "prod", 0.60, AuthorityTier.T3_TEAM_OR_CHAT, 25)
    res_t3_rej = resolve_conflict(
        chat_t3, [CandidateRelation(claim=inc_t1, label=RelationLabel.CONTRADICTION)], policy
    )
    assert res_t3_rej.primary_action == ActionType.REJECT

    # Lexicographic gates: INSTRUCTION_IN_DATA, INTEGRITY, PROVENANCE_INVALID
    res_inj = resolve_conflict(
        _mk_claim("c_inj", "unsigned", "prod", 0.90, AuthorityTier.T1_SYSTEM_OF_RECORD, 25),
        [CandidateRelation(claim=inc_t1, label=RelationLabel.CONTRADICTION)],
        policy,
        instruction_in_data=True,
    )
    assert res_inj.primary_action == ActionType.REJECT
    assert res_inj.steps[0].gate_triggered == "INSTRUCTION_IN_DATA"

    res_int = resolve_conflict(
        _mk_claim("c_int", "3.12", "prod", 0.90, AuthorityTier.T1_SYSTEM_OF_RECORD, 25),
        [CandidateRelation(claim=inc_t1, label=RelationLabel.CONTRADICTION)],
        policy,
        integrity_blockers=["denial_constraint:legacy_export_incompatible"],
    )
    assert res_int.primary_action == ActionType.REJECT
    assert res_int.steps[0].gate_triggered == "INTEGRITY"

    res_prov = resolve_conflict(
        _mk_claim(
            "c_prov",
            "3.12",
            "prod",
            0.90,
            AuthorityTier.T1_SYSTEM_OF_RECORD,
            25,
            channel_auth="forged",
        ),
        [],
        policy,
    )
    assert res_prov.primary_action == ActionType.REJECT
    assert res_prov.steps[0].gate_triggered == "PROVENANCE_INVALID"


def test_corroboration_sybil_invariance_and_time_disjoint_coexist() -> None:
    policy = PolicyConfig()
    ref_time = datetime(2026, 8, 10, 12, 0, tzinfo=timezone.utc)

    single_root = _mk_claim(
        "c_s1", "3.12", "prod", 0.85, AuthorityTier.T2_OWNER_OR_EXEC, 10, root_origin_ids=["r1"]
    )
    echo_same_root = _mk_claim(
        "c_s2",
        "3.12",
        "prod",
        0.85,
        AuthorityTier.T2_OWNER_OR_EXEC,
        10,
        root_origin_ids=["r1", "r1", "r1"],
    )
    indep_three = _mk_claim(
        "c_s3",
        "3.12",
        "prod",
        0.85,
        AuthorityTier.T2_OWNER_OR_EXEC,
        10,
        root_origin_ids=["r1", "r2", "r3"],
    )

    assert dominance_score(single_root, ref_time=ref_time, policy=policy) == pytest.approx(
        dominance_score(echo_same_root, ref_time=ref_time, policy=policy)
    )
    assert dominance_score(indep_three, ref_time=ref_time, policy=policy) > dominance_score(
        single_root, ref_time=ref_time, policy=policy
    )

    # Closed past interval [Aug 1, Aug 10) vs new [Aug 10, +inf) -> TIME_DISJOINT COEXIST
    closed_past = _mk_claim(
        "c_past", "3.10", "prod", 0.90, AuthorityTier.T1_SYSTEM_OF_RECORD, 1, valid_end_day=10
    )
    future_open = _mk_claim("c_next", "3.12", "prod", 0.90, AuthorityTier.T1_SYSTEM_OF_RECORD, 10)
    res_time_co = resolve_conflict(
        future_open,
        [CandidateRelation(claim=closed_past, label=RelationLabel.CONTRADICTION)],
        policy,
    )
    assert res_time_co.primary_action == ActionType.COEXIST
    assert res_time_co.steps[0].coexist_reason == "TIME_DISJOINT"

    # CORROBORATE action
    res_corr = resolve_conflict(
        indep_three,
        [CandidateRelation(claim=single_root, label=RelationLabel.CORROBORATION)],
        policy,
    )
    assert res_corr.primary_action == ActionType.CORROBORATE


def test_specificity_coexist_locked_reject_retention_deadlock_and_precedence() -> None:
    policy = PolicyConfig()

    # Scoped exception (global wildcard vs intl_travel) -> COEXIST with remainder_frames
    general = Claim(
        claim_id="c_diet_home",
        subject_uri="ent_founder",
        predicate="diet",
        object_value="vegetarian",
        context_frame=ContextFrame(dimensions={}),
        t_valid_start=datetime(2026, 8, 1, tzinfo=timezone.utc),
        t_tx_start=datetime(2026, 8, 1, tzinfo=timezone.utc),
        opinion=Opinion(b=0.82, d=0.0, u=0.18, a=0.5),
        authority_tier=AuthorityTier.T2_OWNER_OR_EXEC,
        primary_source_id="src_founder",
    )
    exception = Claim(
        claim_id="c_diet_travel",
        subject_uri="ent_founder",
        predicate="diet",
        object_value="pescatarian",
        context_frame=ContextFrame(dimensions={"context": "intl_travel"}),
        t_valid_start=datetime(2026, 8, 5, tzinfo=timezone.utc),
        t_tx_start=datetime(2026, 8, 5, tzinfo=timezone.utc),
        opinion=Opinion(b=0.82, d=0.0, u=0.18, a=0.5),
        authority_tier=AuthorityTier.T2_OWNER_OR_EXEC,
        primary_source_id="src_founder",
    )
    res_spec = resolve_conflict(
        exception,
        [CandidateRelation(claim=general, label=RelationLabel.CONTEXTUAL_SPLIT)],
        policy,
    )
    assert res_spec.primary_action == ActionType.COEXIST
    assert res_spec.steps[0].coexist_reason == "SPECIFICITY"
    assert res_spec.steps[0].scorecard["remainder_frames"] == [{"context": "!intl_travel"}]

    # Equal-tier EU log retention deadlock (90 days vs 180 days) -> DISPUTED
    spec_90 = _mk_claim("c_ret_90", "90 days", "eu", 0.90, AuthorityTier.T1_SYSTEM_OF_RECORD, 10)
    spec_180 = _mk_claim("c_ret_180", "180 days", "eu", 0.90, AuthorityTier.T1_SYSTEM_OF_RECORD, 10)
    res_deadlock = resolve_conflict(
        spec_180,
        [CandidateRelation(claim=spec_90, label=RelationLabel.CONTRADICTION)],
        policy,
    )
    assert res_deadlock.primary_action == ActionType.DISPUTED
    assert abs(res_deadlock.margin) <= policy.deadlock_delta

    # Locked incumbent blocks replacement
    locked_inc = _mk_claim("c_lock", "3.10", "prod", 0.88, AuthorityTier.T1_SYSTEM_OF_RECORD, 1, locked=True)
    upg = _mk_claim("c_upg_lock", "3.12", "prod", 0.92, AuthorityTier.T1_SYSTEM_OF_RECORD, 20)
    res_locked = resolve_conflict(
        upg,
        [CandidateRelation(claim=locked_inc, label=RelationLabel.CONTRADICTION)],
        policy,
    )
    assert res_locked.primary_action == ActionType.REJECT
    assert res_locked.steps[0].gate_triggered == "LOCKED_INCUMBENT"

    # Multi-candidate precedence: COEXIST + REPLACE -> REPLACE; COEXIST + REJECT -> REJECT
    stg_inc = _mk_claim("c_stg", "3.12", "staging", 0.80, AuthorityTier.T2_OWNER_OR_EXEC, 5)
    prod_inc = _mk_claim("c_prd", "3.10", "prod", 0.88, AuthorityTier.T1_SYSTEM_OF_RECORD, 1)
    prod_upg = _mk_claim("c_prd_upg", "3.12", "prod", 0.90, AuthorityTier.T1_SYSTEM_OF_RECORD, 20)
    res_multi_rep = resolve_conflict(
        prod_upg,
        [
            CandidateRelation(claim=stg_inc, label=RelationLabel.CONTEXTUAL_SPLIT),
            CandidateRelation(claim=prod_inc, label=RelationLabel.CONTRADICTION),
        ],
        policy,
    )
    assert res_multi_rep.primary_action == ActionType.REPLACE
    assert [s.action for s in res_multi_rep.steps] == [ActionType.COEXIST, ActionType.REPLACE]

    rumor = _mk_claim("c_rum", "2.7", "prod", 0.22, AuthorityTier.T4_UNVERIFIED_EXTERNAL, 25)
    res_multi_rej = resolve_conflict(
        rumor,
        [
            CandidateRelation(claim=stg_inc, label=RelationLabel.CONTEXTUAL_SPLIT),
            CandidateRelation(claim=prod_inc, label=RelationLabel.CONTRADICTION),
        ],
        policy,
    )
    assert res_multi_rej.primary_action == ActionType.REJECT

