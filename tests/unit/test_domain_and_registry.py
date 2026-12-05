"""Unit tests for canonical MemoryMesh domain models and predicate registry."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from memorymesh.domain.models import (
    ActionType,
    Alias,
    Assertion,
    AuditEntry,
    AuthorityTier,
    Claim,
    ClaimStatus,
    ContextFrame,
    Decision,
    Entity,
    Episode,
    Justification,
    Opinion,
    ProofCertificate,
    QueryMode,
    QuerySpec,
    RelationLabel,
    Source,
    compute_slot_key,
)
from memorymesh.domain.registry import (
    Cardinality,
    ConstraintRule,
    HornRule,
    PredicateRegistry,
    PredicateSpec,
    ValueType,
)


def test_slot_key_is_deterministic_across_frame_key_order() -> None:
    """ContextFrame hash and slot_key must be invariant to key order, case, and wildcards."""
    f1 = ContextFrame(dimensions={"env": "prod", "region": "ap-south-1"})
    f2 = ContextFrame(dimensions={"region": "ap-south-1", "env": "prod"})
    f3 = ContextFrame(dimensions={" ENV ": " PROD ", "region": "AP-SOUTH-1", "role": "*"})

    assert f1.context_hash.startswith("ctx_")
    assert f1.context_hash == f2.context_hash
    assert f1.context_hash == f3.context_hash
    assert compute_slot_key("ent_srv_a", "runs_runtime", f1.context_hash) == compute_slot_key(
        "ent_srv_a", "runs_runtime", f2.context_hash
    )
    assert compute_slot_key("ent_srv_a", "runs_runtime", f1.context_hash).startswith("slot_")

    empty = ContextFrame()
    wildcard_only = ContextFrame(dimensions={"env": "*", "tenant": ""})
    assert empty.context_hash == wildcard_only.context_hash
    assert empty.context_hash != f1.context_hash


def test_opinion_invariant_holds() -> None:
    """Opinion must validate b+d+u=1, bounds [0,1], and projected_probability."""
    op = Opinion(b=0.8, d=0.05, u=0.15, a=0.5)
    assert abs(op.projected_probability - 0.875) < 1e-6

    positional = Opinion(0.8, 0.05, 0.15, 0.5)
    assert positional == op
    assert Opinion.model_validate(op.model_dump()) == op

    vacuous = Opinion()
    assert vacuous.u == 1.0
    assert abs(vacuous.projected_probability - 0.5) < 1e-6

    # Small floating-point tolerance < 1e-4 should succeed.
    tolerant = Opinion(b=0.8, d=0.05, u=0.15005, a=0.5)
    assert tolerant.b == 0.8

    with pytest.raises(ValidationError):
        Opinion(b=0.6, d=0.2, u=0.1, a=0.5)

    with pytest.raises(ValidationError):
        Opinion(b=-0.1, d=0.1, u=1.0, a=0.5)

    with pytest.raises(ValidationError):
        Opinion(b=0.5, d=0.5, u=0.0, a=1.2)


def test_enum_values_cover_canonical_domain_sets() -> None:
    """All canonical epistemic enums must expose expected domain values."""
    assert {s.value for s in ClaimStatus} == {
        "ACTIVE",
        "SUPERSEDED",
        "MODIFIED",
        "DISPUTED",
        "REJECTED",
        "STALE_DEPENDENCY",
    }
    assert {a.value for a in ActionType} == {
        "ADD",
        "REPLACE",
        "MODIFY",
        "COEXIST",
        "REJECT",
        "DISPUTED",
        "CORROBORATE",
        "RETRACT",
        "REINSTATE",
    }
    assert {r.value for r in RelationLabel} == {
        "CONTRADICTION",
        "REFINEMENT",
        "CONTEXTUAL_SPLIT",
        "TEMPORAL_SUCCESSION",
        "CORROBORATION",
        "ORTHOGONAL",
    }
    assert {t.value for t in AuthorityTier} == {
        "T1_SYSTEM_OF_RECORD",
        "T2_OWNER_OR_EXEC",
        "T3_TEAM_OR_CHAT",
        "T4_UNVERIFIED_EXTERNAL",
    }
    assert {m.value for m in QueryMode} == {
        "PRESENT",
        "AS_OF",
        "AUDIT",
        "BLAST_RADIUS",
        "EXPLAIN",
        "DIFF",
    }
    assert {v.value for v in ValueType} == {
        "ENTITY",
        "STRING",
        "NUMBER",
        "VERSION",
        "ENUM",
        "BOOL",
        "DURATION",
        "STRUCT",
    }
    assert {c.value for c in Cardinality} == {"ONE", "MANY", "UNKNOWN"}


def test_claim_auto_computes_slot_key_and_validates_intervals() -> None:
    """Claim auto-computes slot_key, root_origin_ids, and enforces non-inverted intervals."""
    t0 = datetime(2026, 8, 18, 10, 0, tzinfo=timezone.utc)
    frame = ContextFrame(dimensions={"env": "prod"})
    claim = Claim(
        claim_id="clm_1",
        subject_uri="ent_srv_a",
        predicate="runs_runtime",
        object_value="3.10",
        context_frame=frame,
        t_valid_start=t0,
        t_tx_start=t0,
        primary_source_id="src_cmdb",
    )

    assert claim.slot_key == compute_slot_key("ent_srv_a", "runs_runtime", frame.context_hash)
    assert claim.root_origin_ids == ["src_cmdb"]
    assert claim.status == ClaimStatus.ACTIVE
    assert claim.jtms_label == "IN"

    # Naive timestamps should normalize to UTC.
    naive_claim = Claim(
        subject_uri="ent_srv_a",
        predicate="runs_runtime",
        t_valid_start=datetime(2026, 8, 18, 10, 0),
    )
    assert naive_claim.t_valid_start.tzinfo == timezone.utc

    # Inverted valid-time interval must fail validation.
    with pytest.raises(ValidationError):
        Claim(
            subject_uri="ent_srv_a",
            predicate="runs_runtime",
            t_valid_start=t0,
            t_valid_end=t0 - timedelta(hours=1),
        )

    # Inverted tx-time interval must fail validation.
    with pytest.raises(ValidationError):
        Claim(
            subject_uri="ent_srv_a",
            predicate="runs_runtime",
            t_tx_start=t0,
            t_tx_end=t0 - timedelta(seconds=1),
        )


def test_supporting_canonical_models_construct_cleanly() -> None:
    """All auxiliary domain models construct cleanly with expected compatibility fields."""
    t0 = datetime(2026, 8, 18, 12, 0, tzinfo=timezone.utc)
    alias = Alias(surface="Server A", entity_id="ent_srv_a", t_valid_start=t0)
    assert alias.normalized == "server a"

    entity = Entity(entity_id="ent_srv_a", canonical_name="Server A", aliases=[alias])
    assert entity.uri == "ent_srv_a"

    source = Source(
        source_id="src_cmdb",
        name="CMDB",
        authority_tier=AuthorityTier.T1_SYSTEM_OF_RECORD,
    )
    assert source.root_origin_id == "src_cmdb"

    assertion = Assertion(source_id="src_cmdb", claim_id="clm_1")
    assert assertion.root_origin_id == "src_cmdb"

    just = Justification(
        just_id="just_1",
        target_claim_id="clm_plan",
        in_claims=["clm_1"],
        out_claims=[],
    )
    assert just.rule_type == "DERIVED"
    assert just.propagation_weight == 1.0

    decision = Decision(
        incoming_claim_id="clm_2",
        target_claim_ids=["clm_1"],
        action=ActionType.REPLACE,
        relation_label=RelationLabel.TEMPORAL_SUCCESSION,
        margin=0.25,
    )
    assert decision.action == ActionType.REPLACE

    audit = AuditEntry(event_type="CLAIM_REPLACED", claim_id="clm_2", decision_id=decision.decision_id)
    assert audit.seq == 0

    episode = Episode(
        episode_id="ep_1",
        payload="Server A runs Python 3.10 in prod",
        source_id="src_cmdb",
        root_origin_id="src_cmdb",
        authority_tier=AuthorityTier.T1_SYSTEM_OF_RECORD,
        t_ref=t0,
    )
    assert episode.channel_auth == "verified"
    assert episode.structured_hints is None

    query = QuerySpec(query_text="What is Server A running in prod?")
    assert query.mode == QueryMode.PRESENT
    assert query.entities == []

    cert = ProofCertificate(
        claim_id="clm_1",
        grounded_justifications=["just_1"],
        ledger_root_hash="abc123",
    )
    assert cert.temporal_constraints_ok is True
    assert cert.context_constraints_ok is True
    assert cert.source_authorized is True


def test_registry_loads_yaml_and_safely_registers_provisional_predicates() -> None:
    """PredicateRegistry loads YAML packs, constraints, Horn rules, and provisional topics."""
    reg = PredicateRegistry.from_yaml(Path("predicates/default_companion.yaml"))
    assert reg.get("runs_runtime").cardinality == Cardinality.ONE
    assert reg.get("runs_runtime").value_type == ValueType.VERSION

    expected_predicates = {
        "runs_runtime",
        "uses_library",
        "requires_runtime",
        "uses_jwt_alg",
        "token_ttl_seconds",
        "rate_limit_rps",
        "dietary_preference",
        "meeting_schedule",
        "flight_arrival_time",
        "travel_itinerary_status",
        "release_cleared",
        "compliance_status",
        "log_retention_days",
        "lives_in",
        "works_at",
        "depends_on",
    }
    loaded_names = {p.name for p in reg.all_predicates()}
    assert expected_predicates.issubset(loaded_names)

    constraint_names = {c.name for c in reg.constraints}
    assert {"client_runtime_compat", "flight_dinner_window"}.issubset(constraint_names)
    assert all(isinstance(c, ConstraintRule) for c in reg.constraints)

    assert len(reg.rules) >= 1
    assert any(
        isinstance(r, HornRule) and r.head_predicate == "depends_on" and r.transitive is True
        for r in reg.rules
    )

    assert reg.get("prefers_coffee_roast") is None
    prov = reg.get_or_register_provisional("prefers_coffee_roast")
    assert isinstance(prov, PredicateSpec)
    assert prov.provisional is True
    assert prov.cardinality == Cardinality.UNKNOWN

    # Subsequent calls return the same registered provisional spec.
    prov_again = reg.get_or_register_provisional("Prefers_Coffee_Roast")
    assert prov_again == prov
