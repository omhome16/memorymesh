"""Property-based and deterministic invariant tests (I1-I12) for MemoryMesh."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from hypothesis import given, settings
from hypothesis import strategies as st

from memorymesh.chronos.intervals import TimeInterval, intervals_overlap
from memorymesh.config import Settings
from memorymesh.domain.models import (
    AuthorityTier,
    ClaimStatus,
    ContextFrame,
    Episode,
    QueryMode,
    QuerySpec,
)
from memorymesh.domain.registry import PredicateRegistry
from memorymesh.engine import MemoryMeshEngine
from memorymesh.frames.lattice import frames_overlap
from memorymesh.providers.llm_router import LLMRouter
from memorymesh.storage.memory_store import InMemoryStore


def _new_engine() -> MemoryMeshEngine:
    reg = PredicateRegistry.from_yaml(Path("predicates/default_companion.yaml"))
    offline_router = LLMRouter(
        settings=Settings(_env_file=None, groq_api_key="", gemini_api_key="", llm_cache_mode="live")
    )
    return MemoryMeshEngine(store=InMemoryStore(), registry=reg, llm_router=offline_router)


@given(
    vals=st.lists(
        st.tuples(
            st.sampled_from(["3.9", "3.10", "3.11", "3.12"]),
            st.sampled_from(["prod", "staging"]),
            st.sampled_from(
                [AuthorityTier.T1_SYSTEM_OF_RECORD, AuthorityTier.T4_UNVERIFIED_EXTERNAL]
            ),
        ),
        min_size=1,
        max_size=12,
    )
)
@settings(max_examples=35, deadline=None)
def test_property_zero_leak_opinion_conservation_and_slot_partition(vals):
    """Verify I2 zero-leakage, opinion mass conservation, and active slot partition."""
    eng = _new_engine()
    base_time = datetime(2026, 8, 1, 12, 0, tzinfo=timezone.utc)

    for idx, (ver, env, tier) in enumerate(vals, start=1):
        ep = Episode(
            episode_id=f"ep_{idx}",
            payload=f"Server A runs Python {ver} in {env}",
            source_id=f"src_{idx}",
            root_origin_id=f"root_{idx}",
            authority_tier=tier,
            t_ref=base_time + timedelta(days=idx),
            structured_hints=[
                {
                    "subject": "Server A",
                    "predicate": "runs_runtime",
                    "object_value": ver,
                    "frame": {"env": env},
                }
            ],
        )
        eng.ingest_episode(ep)

    claims = eng.store.all_claims()
    for c in claims:
        assert abs((c.opinion.b + c.opinion.d + c.opinion.u) - 1.0) < 1e-4

    # I1/I2 active slot partition: no two open ACTIVE claims overlap in the same slot + valid window.
    active_by_slot: dict[str, list] = {}
    for c in claims:
        if c.status == ClaimStatus.ACTIVE and c.t_tx_end is None:
            active_by_slot.setdefault(c.slot_key, []).append(c)
    for slot_claims in active_by_slot.values():
        for i in range(len(slot_claims)):
            for j in range(i + 1, len(slot_claims)):
                iv1 = TimeInterval(slot_claims[i].t_valid_start, slot_claims[i].t_valid_end)
                iv2 = TimeInterval(slot_claims[j].t_valid_start, slot_claims[j].t_valid_end)
                if frames_overlap(slot_claims[i].context_frame, slot_claims[j].context_frame):
                    assert not intervals_overlap(iv1, iv2)

    q_time = base_time + timedelta(days=20)
    res = eng.query(
        QuerySpec(
            query_text="What Python does Server A run in prod?",
            mode=QueryMode.PRESENT,
            frame=ContextFrame(dimensions={"env": "prod"}),
            t_valid=q_time,
            t_tx=q_time,
        )
    )
    assert res.leak_count == 0
    for item in res.claims:
        assert item.claim.status not in (ClaimStatus.SUPERSEDED, ClaimStatus.REJECTED)
        assert item.certificate.temporal_constraints_ok is True
        assert item.certificate.context_constraints_ok is True

    ok, broken = eng.verify_audit_chain()
    assert ok is True and broken is None


def test_counterfactual_simulation_isolation_and_audit_time_travel():
    """Verify counterfactual shadow queries never mutate committed state and AUDIT replays past beliefs."""
    eng = _new_engine()

    r1 = eng.ingest_episode(
        Episode(
            episode_id="ep_aug1",
            payload="Server A runs Python 3.10 in prod.",
            source_id="cmdb",
            root_origin_id="cmdb",
            authority_tier=AuthorityTier.T1_SYSTEM_OF_RECORD,
            t_ref=datetime(2026, 8, 1, 9, 0, tzinfo=timezone.utc),
            structured_hints=[
                {
                    "subject": "Server A",
                    "predicate": "runs_runtime",
                    "object_value": "3.10",
                    "frame": {"env": "prod"},
                }
            ],
        )
    )
    c_prod = r1.claims[0]

    eng.ingest_episode(
        Episode(
            episode_id="ep_plan",
            payload="Release v4 depends on Server A runtime.",
            source_id="ops",
            root_origin_id="ops",
            authority_tier=AuthorityTier.T2_OWNER_OR_EXEC,
            t_ref=datetime(2026, 8, 2, 9, 0, tzinfo=timezone.utc),
            structured_hints=[
                {
                    "subject": "Release v4",
                    "predicate": "release_cleared",
                    "object_value": True,
                    "frame": {"env": "prod"},
                    "dependency_hints": [c_prod.claim_id],
                }
            ],
        )
    )

    state_before = eng.get_state_hash()
    sim = eng.blast_radius(c_prod.claim_id)
    assert len(sim["impacted_ids"]) >= 1
    assert eng.get_state_hash() == state_before

    # Retroactive correction on Sep 5: Python 3.12 was actually active since Aug 18 -> Aug 19 had 3.12!
    eng.ingest_episode(
        Episode(
            episode_id="ep_sep5_corr",
            payload="Server A ran Python 3.12 in prod effective Aug 18.",
            source_id="cmdb",
            root_origin_id="cmdb",
            authority_tier=AuthorityTier.T1_SYSTEM_OF_RECORD,
            t_ref=datetime(2026, 9, 5, 10, 0, tzinfo=timezone.utc),
            structured_hints=[
                {
                    "subject": "Server A",
                    "predicate": "runs_runtime",
                    "object_value": "3.12",
                    "temporal_expr": "effective 2026-08-18",
                    "frame": {"env": "prod"},
                }
            ],
        )
    )

    # What did AI believe on Sep 1 about Aug 19? (3.10, before Sep 5 update arrived!)
    audit_sep1 = eng.query(
        QuerySpec(
            query_text="Server A Python runtime in prod",
            mode=QueryMode.AUDIT,
            frame=ContextFrame(dimensions={"env": "prod"}),
            t_valid=datetime(2026, 8, 19, 12, 0, tzinfo=timezone.utc),
            t_tx=datetime(2026, 9, 1, 12, 0, tzinfo=timezone.utc),
        )
    )
    assert any(str(rc.claim.object_value) == "3.10" for rc in audit_sep1.claims)

    # What do we know now about Aug 19? (3.12!)
    as_of_now = eng.query(
        QuerySpec(
            query_text="Server A Python runtime in prod",
            mode=QueryMode.AS_OF,
            frame=ContextFrame(dimensions={"env": "prod"}),
            t_valid=datetime(2026, 8, 19, 12, 0, tzinfo=timezone.utc),
            t_tx=datetime(2026, 9, 10, 12, 0, tzinfo=timezone.utc),
        )
    )
    assert any(str(rc.claim.object_value) == "3.12" for rc in as_of_now.claims)
