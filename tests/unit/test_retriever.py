"""Comprehensive unit tests for EpistemicRetriever (view gating, PPR, certificates, debt, modes)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from memorymesh.domain.models import (
    ActionType,
    Assertion,
    AuthorityTier,
    Claim,
    ClaimStatus,
    ContextFrame,
    Decision,
    Entity,
    Justification,
    Opinion,
    ProofCertificate,
    QueryMode,
    QuerySpec,
    RelationLabel,
    Source,
)
from memorymesh.domain.registry import Cardinality, PredicateRegistry, PredicateSpec, ValueType
from memorymesh.provenance.ledger import GENESIS_HASH, LedgerChain
from memorymesh.providers.local_ml import LocalMLProvider
from memorymesh.recall.retriever import EpistemicRetriever, RetrievalResult, RetrievedClaim
from memorymesh.storage.memory_store import InMemoryStore


def _dt(day: int, hour: int = 0) -> datetime:
    """Return a deterministic UTC timestamp in August 2026."""
    return datetime(2026, 8, day, hour, tzinfo=timezone.utc)


def _make_registry() -> PredicateRegistry:
    return PredicateRegistry(
        predicates=[
            PredicateSpec(
                name="runs_runtime",
                value_type=ValueType.VERSION,
                cardinality=Cardinality.ONE,
            ),
            PredicateSpec(
                name="api_timeout",
                value_type=ValueType.DURATION,
                cardinality=Cardinality.ONE,
                default_half_life_days=30.0,
            ),
            PredicateSpec(
                name="launch_status",
                value_type=ValueType.STRING,
                cardinality=Cardinality.ONE,
            ),
            PredicateSpec(
                name="log_retention",
                value_type=ValueType.DURATION,
                cardinality=Cardinality.ONE,
            ),
        ]
    )


def _make_claim(
    claim_id: str,
    *,
    subject_uri: str = "ent_srv_a",
    predicate: str = "runs_runtime",
    object_value: Any = "3.10",
    surface_text: str = "Server A runs Python 3.10",
    frame: dict[str, str] | None = None,
    t_valid_start: datetime | None = None,
    t_valid_end: datetime | None = None,
    t_tx_start: datetime | None = None,
    t_tx_end: datetime | None = None,
    status: ClaimStatus = ClaimStatus.ACTIVE,
    jtms_label: str = "IN",
    opinion: Opinion | None = None,
    primary_source_id: str = "src_cmdb",
    is_grounded_premise: bool = True,
    decay_half_life_days: float | None = None,
    decision_id: str | None = None,
) -> Claim:
    return Claim(
        claim_id=claim_id,
        subject_uri=subject_uri,
        predicate=predicate,
        object_value=object_value,
        surface_text=surface_text,
        context_frame=ContextFrame(dimensions=frame if frame is not None else {"env": "prod"}),
        t_valid_start=t_valid_start or _dt(1),
        t_valid_end=t_valid_end,
        t_tx_start=t_tx_start or _dt(1),
        t_tx_end=t_tx_end,
        status=status,
        jtms_label=jtms_label,  # type: ignore[arg-type]
        opinion=opinion or Opinion(b=0.88, d=0.02, u=0.10, a=0.5),
        authority_tier=AuthorityTier.T1_SYSTEM_OF_RECORD,
        primary_source_id=primary_source_id,
        is_grounded_premise=is_grounded_premise,
        decay_half_life_days=decay_half_life_days,
        decision_id=decision_id,
    )


class _LeakyStoreWrapper:
    """Proxy store whose query_visible deliberately leaks REJECTED and SUPERSEDED rows."""

    def __init__(self, inner: InMemoryStore) -> None:
        self._inner = inner

    def query_visible(self, *args: Any, **kwargs: Any) -> list[Claim]:
        return self._inner.all_claims()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _FakeLLMRouter:
    """Minimal mock LLMRouter recording synthesis inputs."""

    def __init__(self, *, should_fail: bool = False) -> None:
        self.should_fail = should_fail
        self.seen_belief_ids: list[str] = []

    def synthesize_answer(
        self,
        query_text: str,
        beliefs: list[Any],
        *,
        mode: QueryMode | str = QueryMode.PRESENT,
        certificates: list[Any] | None = None,
    ) -> str:
        if self.should_fail:
            raise RuntimeError("API unavailable")
        self.seen_belief_ids = [b["claim_id"] if isinstance(b, dict) else b.claim_id for b in beliefs]
        return f"Synthesized ({mode}): {', '.join(self.seen_belief_ids)}"


def test_present_mode_filters_superseded_rejected_and_disjoint_frames() -> None:
    store = InMemoryStore()
    store.upsert_entity(Entity(entity_id="ent_srv_a", canonical_name="Server A", entity_type="server"))

    c_active = _make_claim("clm_active", object_value="3.12", surface_text="Server A runs Python 3.12 in prod")
    c_mod = _make_claim(
        "clm_mod",
        predicate="api_timeout",
        object_value="150 req/s",
        surface_text="Server A prod API rate limit modified to 150 req/s",
        status=ClaimStatus.MODIFIED,
    )
    c_sup_open = _make_claim(
        "clm_sup_open",
        object_value="3.10",
        surface_text="Server A runs Python 3.10 in prod",
        t_valid_end=None,
        t_tx_end=None,
        status=ClaimStatus.SUPERSEDED,
        jtms_label="OUT",
    )
    c_rej = _make_claim(
        "clm_rej",
        object_value="2.7",
        surface_text="Rumor: Server A rolled back to Python 2.7 in prod",
        status=ClaimStatus.REJECTED,
        jtms_label="OUT",
    )
    c_staging = _make_claim(
        "clm_staging",
        object_value="3.13",
        surface_text="Server A runs Python 3.13 in staging",
        frame={"env": "staging"},
    )
    c_future = _make_claim(
        "clm_future",
        object_value="3.14",
        surface_text="Planned: Server A upgrades to Python 3.14 in prod",
        t_valid_start=datetime.now(timezone.utc) + timedelta(days=30),
    )

    for claim in (c_active, c_mod, c_sup_open, c_rej, c_staging, c_future):
        store.upsert_claim(claim)

    retriever = EpistemicRetriever(store=store, registry=_make_registry())
    res = retriever.retrieve(
        QuerySpec(
            query_text="What Python version does Server A run in prod?",
            mode=QueryMode.PRESENT,
            frame=ContextFrame(dimensions={"env": "prod"}),
        )
    )

    assert isinstance(res, RetrievalResult)
    assert res.leak_count == 0
    returned_ids = {rc.claim.claim_id for rc in res.claims}
    assert returned_ids == {"clm_active", "clm_mod"}
    assert res.claims[0].claim.claim_id == "clm_active"
    assert res.synthesized_answer is None


def test_assert_visible_zero_leakage_gate_blocks_leaks_and_protects_synthesis() -> None:
    inner = InMemoryStore()
    c_ok = _make_claim("clm_ok", object_value="3.12", surface_text="Server A runs Python 3.12 in prod")
    c_sup = _make_claim(
        "clm_sup",
        object_value="3.10",
        surface_text="Server A runs Python 3.10 in prod",
        status=ClaimStatus.SUPERSEDED,
        jtms_label="OUT",
    )
    c_rej = _make_claim(
        "clm_rej",
        object_value="2.7",
        surface_text="Server A runs Python 2.7 in prod",
        status=ClaimStatus.REJECTED,
        jtms_label="OUT",
    )
    c_wrong_frame = _make_claim(
        "clm_stag",
        object_value="3.13",
        surface_text="Server A runs Python 3.13 in staging",
        frame={"env": "staging"},
    )
    for claim in (c_ok, c_sup, c_rej, c_wrong_frame):
        inner.upsert_claim(claim)

    leaky_store = _LeakyStoreWrapper(inner)
    fake_llm = _FakeLLMRouter()
    retriever = EpistemicRetriever(
        store=leaky_store,  # type: ignore[arg-type]
        registry=_make_registry(),
        llm_router=fake_llm,  # type: ignore[arg-type]
    )

    spec = QuerySpec(
        query_text="What Python does Server A run in prod?",
        mode=QueryMode.PRESENT,
        frame=ContextFrame(dimensions={"env": "prod"}),
        t_valid=_dt(25),
        t_tx=_dt(25),
    )

    passed, direct_leaks = retriever.assert_visible([c_ok, c_sup, c_rej, c_wrong_frame], spec)
    assert [c.claim_id for c in passed] == ["clm_ok"]
    assert direct_leaks == 3

    res = retriever.retrieve(spec)
    assert res.leak_count == 3
    assert [rc.claim.claim_id for rc in res.claims] == ["clm_ok"]
    assert fake_llm.seen_belief_ids == ["clm_ok"]
    assert res.synthesized_answer == "Synthesized (PRESENT): clm_ok"


def test_bitemporal_as_of_and_audit_modes_preserve_history_without_tx_leaks() -> None:
    store = InMemoryStore()
    # Succession + retroactive correction timeline:
    # Aug 1..18 (initially believed Aug 1..18): 3.10
    # On Aug 18 succession happened -> c_orig_tx closed at t_tx_end=Aug 18,
    # truncated history slice c_hist_valid has t_valid=[Aug 1, Aug 18), t_tx=[Aug 18, None), status=SUPERSEDED,
    # new active claim c_new has t_valid=[Aug 18, None), t_tx=[Aug 18, None), status=ACTIVE.
    c_orig_tx = _make_claim(
        "clm_orig_tx",
        object_value="3.10",
        surface_text="Server A runs Python 3.10",
        t_valid_start=_dt(1),
        t_valid_end=None,
        t_tx_start=_dt(1),
        t_tx_end=_dt(18),
        status=ClaimStatus.SUPERSEDED,
        jtms_label="OUT",
    )
    c_hist_valid = _make_claim(
        "clm_hist_valid",
        object_value="3.10",
        surface_text="Server A ran Python 3.10 before Aug 18",
        t_valid_start=_dt(1),
        t_valid_end=_dt(18),
        t_tx_start=_dt(18),
        t_tx_end=None,
        status=ClaimStatus.SUPERSEDED,
        jtms_label="OUT",
    )
    c_new = _make_claim(
        "clm_new",
        object_value="3.12",
        surface_text="Server A runs Python 3.12 from Aug 18",
        t_valid_start=_dt(18),
        t_valid_end=None,
        t_tx_start=_dt(18),
        t_tx_end=None,
        status=ClaimStatus.ACTIVE,
    )
    # Retroactively corrected wrong belief on another slot: closed at t_tx_end=Aug 10
    c_wrong_corr = _make_claim(
        "clm_wrong_corr",
        predicate="api_timeout",
        object_value="30s",
        surface_text="Server A timeout is 30s",
        t_valid_start=_dt(1),
        t_valid_end=None,
        t_tx_start=_dt(1),
        t_tx_end=_dt(10),
        status=ClaimStatus.SUPERSEDED,
        jtms_label="OUT",
    )
    c_right_corr = _make_claim(
        "clm_right_corr",
        predicate="api_timeout",
        object_value="60s",
        surface_text="Correction: Server A timeout was actually 60s since Aug 1",
        t_valid_start=_dt(1),
        t_valid_end=None,
        t_tx_start=_dt(10),
        t_tx_end=None,
        status=ClaimStatus.ACTIVE,
    )
    c_rejected = _make_claim(
        "clm_rejected",
        object_value="2.7",
        surface_text="Rumor Server A runs 2.7",
        t_valid_start=_dt(1),
        t_tx_start=_dt(1),
        status=ClaimStatus.REJECTED,
        jtms_label="OUT",
    )

    for claim in (c_orig_tx, c_hist_valid, c_new, c_wrong_corr, c_right_corr, c_rejected):
        store.upsert_claim(claim)

    retriever = EpistemicRetriever(store=store, registry=_make_registry())

    # AS_OF Aug 10 (evaluated at t_tx=Aug 25): returns valid-time truncated c_hist_valid + c_right_corr;
    # MUST NOT leak c_orig_tx or c_wrong_corr closed before Aug 25, nor c_rejected!
    as_of_res = retriever.retrieve(
        QuerySpec(
            query_text="What Python version did Server A run on Aug 10?",
            mode=QueryMode.AS_OF,
            frame=ContextFrame(dimensions={"env": "prod"}),
            t_valid=_dt(10),
            t_tx=_dt(25),
        )
    )
    as_of_ids = {rc.claim.claim_id for rc in as_of_res.claims}
    assert as_of_res.leak_count == 0
    assert "clm_hist_valid" in as_of_ids
    assert "clm_right_corr" in as_of_ids
    assert "clm_orig_tx" not in as_of_ids
    assert "clm_wrong_corr" not in as_of_ids
    assert "clm_new" not in as_of_ids
    assert "clm_rejected" not in as_of_ids

    # AUDIT at t_valid=Aug 5, t_tx=Aug 6: sees pre-correction beliefs (c_orig_tx, c_wrong_corr), never post-Aug-10!
    audit_res = retriever.retrieve(
        QuerySpec(
            query_text="What did the system believe on Aug 6 about Aug 5?",
            mode=QueryMode.AUDIT,
            frame=ContextFrame(dimensions={"env": "prod"}),
            t_valid=_dt(5),
            t_tx=_dt(6),
        )
    )
    audit_ids = {rc.claim.claim_id for rc in audit_res.claims}
    assert audit_res.leak_count == 0
    assert audit_ids == {"clm_orig_tx", "clm_wrong_corr"}


def test_frame_shadowing_ranks_specific_covering_claim_above_general_claim() -> None:
    store = InMemoryStore()
    c_general = _make_claim(
        "clm_gen",
        predicate="api_timeout",
        object_value="30s",
        surface_text="Server A API timeout is 30s",
        frame={"env": "prod"},
    )
    c_specific = _make_claim(
        "clm_spec",
        predicate="api_timeout",
        object_value="120s",
        surface_text="Server A API timeout is 120s",
        frame={"env": "prod", "tenant": "enterprise"},
    )
    store.upsert_claim(c_general)
    store.upsert_claim(c_specific)

    retriever = EpistemicRetriever(
        store=store,
        registry=_make_registry(),
        local_ml=LocalMLProvider(use_fallback=True),
    )

    # Query scoped to env=prod, tenant=enterprise (query text does NOT mention enterprise)
    spec_ent = QuerySpec(
        query_text="What is Server A API timeout?",
        mode=QueryMode.PRESENT,
        frame=ContextFrame(dimensions={"env": "prod", "tenant": "enterprise"}),
    )
    res_ent = retriever.retrieve(spec_ent)
    assert [rc.claim.claim_id for rc in res_ent.claims] == ["clm_spec", "clm_gen"]
    assert res_ent.claims[0].score_breakdown["context"] > res_ent.claims[1].score_breakdown["context"]

    # General query scoped only to env=prod ranks general covering claim above tenant-restricted claim
    spec_gen = QuerySpec(
        query_text="What is Server A API timeout?",
        mode=QueryMode.PRESENT,
        frame=ContextFrame(dimensions={"env": "prod"}),
    )
    res_gen = retriever.retrieve(spec_gen)
    assert res_gen.claims[0].claim.claim_id == "clm_gen"


def test_hybrid_scoring_bm25_ppr_trust_penalties_and_warnings() -> None:
    store = InMemoryStore()
    store.upsert_entity(Entity(entity_id="ent_srv_a", canonical_name="Server A", entity_type="server"))
    store.upsert_entity(Entity(entity_id="ent_srv_b", canonical_name="Server B", entity_type="server"))

    c_exact = _make_claim(
        "clm_exact",
        subject_uri="ent_srv_a",
        predicate="runs_runtime",
        object_value="3.1.1",
        surface_text="Server A runs library version 3.1.1",
        opinion=Opinion(b=0.90, d=0.02, u=0.08, a=0.5),
    )
    c_near = _make_claim(
        "clm_near",
        subject_uri="ent_srv_b",
        predicate="runs_runtime",
        object_value="3.11",
        surface_text="Server B runs library version 3.11",
        opinion=Opinion(b=0.90, d=0.02, u=0.08, a=0.5),
    )
    c_stale = _make_claim(
        "clm_stale",
        subject_uri="ent_srv_a",
        predicate="launch_status",
        object_value="checklist",
        surface_text="Server A library version 3.1.1 deployment checklist",
        status=ClaimStatus.STALE_DEPENDENCY,
        jtms_label="OUT",
        is_grounded_premise=False,
        opinion=Opinion(b=0.80, d=0.05, u=0.15, a=0.5),
    )
    c_disputed = _make_claim(
        "clm_disputed",
        subject_uri="ent_srv_a",
        predicate="log_retention",
        object_value="90 days",
        surface_text="Server A library version 3.1.1 log retention 90 days",
        status=ClaimStatus.DISPUTED,
        opinion=Opinion(b=0.80, d=0.05, u=0.15, a=0.5),
    )
    # Rejected high-degree hub should never influence visible retrieval or leak
    c_rej = _make_claim(
        "clm_rej",
        subject_uri="ent_srv_a",
        predicate="runs_runtime",
        object_value="3.1.1",
        surface_text="Rejected Server A library version 3.1.1",
        status=ClaimStatus.REJECTED,
        jtms_label="OUT",
    )

    for claim in (c_exact, c_near, c_stale, c_disputed, c_rej):
        store.upsert_claim(claim)

    # Connect c_exact and c_stale via grounded/ungrounded justification; c_rej edge must be ignored by PPR
    store.add_justification(
        Justification(
            just_id="just_1",
            target_claim_id="clm_exact",
            in_claims=[],
            is_grounded=True,
        )
    )
    store.add_edge("clm_rej", "CORROBORATES", "clm_near")

    retriever = EpistemicRetriever(
        store=store,
        registry=_make_registry(),
        local_ml=None,  # Exercises token/hash dense fallback cleanly
    )
    res = retriever.retrieve(
        QuerySpec(
            query_text="Server A library version 3.1.1",
            mode=QueryMode.PRESENT,
            frame=ContextFrame(dimensions={"env": "prod"}),
            entities=["Server A"],
        )
    )

    by_id = {rc.claim.claim_id: rc for rc in res.claims}
    assert "clm_rej" not in by_id
    assert res.claims[0].claim.claim_id == "clm_exact"
    assert by_id["clm_exact"].score_breakdown["bm25"] > by_id["clm_near"].score_breakdown["bm25"]
    assert by_id["clm_exact"].score_breakdown["ppr"] > 0.0

    # Verify explicit trust penalties (0.40 for STALE_DEPENDENCY, 0.75 for DISPUTED) and warnings
    assert any("STALE_DEPENDENCY" in w for w in by_id["clm_stale"].warnings)
    assert any("DISPUTED" in w for w in by_id["clm_disputed"].warnings)
    assert by_id["clm_stale"].score_breakdown["trust"] < by_id["clm_disputed"].score_breakdown["trust"]
    assert by_id["clm_disputed"].score_breakdown["trust"] < by_id["clm_exact"].score_breakdown["trust"]
    assert by_id["clm_stale"].score_breakdown["trust"] == pytest.approx(0.875 * 0.40, rel=1e-3)
    assert by_id["clm_disputed"].score_breakdown["trust"] == pytest.approx(0.875 * 0.75, rel=1e-3)


def test_proof_certificate_and_epistemic_debt_computation() -> None:
    store = InMemoryStore()
    ledger = LedgerChain()
    entry = ledger.append("CLAIM_ADDED", claim_id="clm_base", payload={"v": "3.10"})
    store.append_audit(entry)

    src_good = Source(source_id="src_good", is_quarantined=False)
    src_bad = Source(source_id="src_bad", is_quarantined=True)
    store.upsert_source(src_good)
    store.upsert_source(src_bad)

    c_base = _make_claim(
        "clm_base",
        opinion=Opinion(b=0.90, d=0.00, u=0.10, a=0.5),
        primary_source_id="src_good",
    )
    c_disp1 = _make_claim(
        "clm_disp1",
        predicate="log_retention",
        object_value="90 days",
        surface_text="EU log retention is 90 days",
        status=ClaimStatus.DISPUTED,
        opinion=Opinion(b=0.45, d=0.05, u=0.50, a=0.5),
        primary_source_id="src_good",
    )
    c_disp2 = _make_claim(
        "clm_disp2",
        predicate="log_retention",
        object_value="180 days",
        surface_text="EU log retention is 180 days",
        status=ClaimStatus.DISPUTED,
        opinion=Opinion(b=0.45, d=0.05, u=0.50, a=0.5),
        primary_source_id="src_bad",
    )
    c_dep1 = _make_claim(
        "clm_dep1",
        predicate="launch_status",
        object_value="blocked",
        surface_text="Launch checklist depends on log retention",
        status=ClaimStatus.STALE_DEPENDENCY,
        jtms_label="OUT",
        is_grounded_premise=False,
        opinion=Opinion(b=0.0, d=0.05, u=0.95, a=0.5),
        primary_source_id="src_good",
    )
    for c in (c_base, c_disp1, c_disp2, c_dep1):
        store.upsert_claim(c)

    store.add_justification(
        Justification(just_id="just_base", target_claim_id="clm_base", in_claims=[], is_grounded=True)
    )
    store.add_justification(
        Justification(just_id="just_dep1", target_claim_id="clm_dep1", in_claims=["clm_disp1"], is_grounded=False)
    )
    store.add_edge("clm_disp1", "CONTRADICTS", "clm_disp2")

    retriever = EpistemicRetriever(store=store, registry=_make_registry(), ledger=ledger)
    spec = QuerySpec(query_text="EU log retention", mode=QueryMode.PRESENT, frame=ContextFrame(dimensions={"env": "prod"}))

    debt_base = retriever.compute_epistemic_debt(c_base)
    debt_disp1 = retriever.compute_epistemic_debt(c_disp1)
    total_debt = retriever.compute_epistemic_debt()
    assert debt_base >= 0.0
    assert debt_disp1 > debt_base
    assert total_debt >= debt_disp1

    cert_base = retriever.build_proof_certificate(c_base, spec, debt_base)
    assert isinstance(cert_base, ProofCertificate)
    assert cert_base.temporal_constraints_ok is True
    assert cert_base.context_constraints_ok is True
    assert cert_base.source_authorized is True
    assert cert_base.grounded_justifications == ["just_base"]
    assert cert_base.unresolved_conflicts == []
    assert cert_base.ledger_root_hash == ledger.root_hash
    assert cert_base.ledger_root_hash != GENESIS_HASH

    cert_disp1 = retriever.build_proof_certificate(c_disp1, spec, debt_disp1)
    assert "clm_disp2" in cert_disp1.unresolved_conflicts
    assert cert_disp1.source_authorized is True

    cert_disp2 = retriever.build_proof_certificate(c_disp2, spec, 0.5)
    assert cert_disp2.source_authorized is False

    cert_dep1 = retriever.build_proof_certificate(c_dep1, spec, 0.5)
    assert cert_dep1.grounded_justifications == []


def test_blast_radius_mode_is_non_mutating_and_identifies_dependents() -> None:
    store = InMemoryStore()
    c_py = _make_claim(
        "clm_py",
        subject_uri="ent_srv_a",
        predicate="runs_runtime",
        object_value="3.10",
        surface_text="Server A runs Python 3.10",
    )
    c_plan = _make_claim(
        "clm_plan",
        subject_uri="ent_checkout",
        predicate="launch_status",
        object_value="ready",
        surface_text="Checkout v4.2 Launch Checklist ready",
        is_grounded_premise=False,
        opinion=Opinion(b=0.80, d=0.05, u=0.15, a=0.5),
    )
    store.upsert_claim(c_py)
    store.upsert_claim(c_plan)
    store.add_justification(
        Justification(just_id="just_plan", target_claim_id="clm_plan", in_claims=["clm_py"], is_grounded=False)
    )

    snapshot_before = store.snapshot()
    retriever = EpistemicRetriever(store=store, registry=_make_registry())
    res = retriever.retrieve(
        QuerySpec(
            query_text="What breaks if Server A Python 3.10 changes?",
            mode=QueryMode.BLAST_RADIUS,
            frame=ContextFrame(dimensions={"env": "prod"}),
        )
    )

    assert res.leak_count == 0
    assert "clm_plan" in res.blast_radius.get("impacted_ids", [])
    by_id = {rc.claim.claim_id: rc for rc in res.claims}
    assert "clm_plan" in by_id
    assert any("BLAST_RADIUS" in w for w in by_id["clm_plan"].warnings)

    # Invariant I5: shadow simulation MUST NOT mutate store state
    assert store.get_claim("clm_py").status == ClaimStatus.ACTIVE  # type: ignore[union-attr]
    assert store.get_claim("clm_plan").status == ClaimStatus.ACTIVE  # type: ignore[union-attr]
    assert len(store.snapshot()["claims"]) == len(snapshot_before["claims"])


def test_explain_mode_surfaces_decision_scorecards_and_audit_lineage() -> None:
    store = InMemoryStore()
    ledger = LedgerChain()
    c_new = _make_claim(
        "clm_new",
        object_value="3.12",
        surface_text="Server A runs Python 3.12",
        decision_id="dec_1",
    )
    store.upsert_claim(c_new)
    dec = Decision(
        decision_id="dec_1",
        incoming_claim_id="clm_new",
        target_claim_ids=["clm_old"],
        action=ActionType.REPLACE,
        relation_label=RelationLabel.TEMPORAL_SUCCESSION,
        margin=0.42,
        incoming_score=0.91,
        incumbent_score=0.49,
        scorecard={"authority": 0.35, "recency": 0.20},
        rationale="Newer Tier-1 deployment supersedes Python 3.10",
    )
    store.save_decision(dec)
    entry = ledger.append("DECISION_REPLACE", claim_id="clm_new", decision_id="dec_1", payload={"margin": 0.42})
    store.append_audit(entry)

    retriever = EpistemicRetriever(store=store, registry=_make_registry(), ledger=ledger)
    res = retriever.retrieve(
        QuerySpec(
            query_text="Why does Server A run Python 3.12?",
            mode=QueryMode.EXPLAIN,
            frame=ContextFrame(dimensions={"env": "prod"}),
        )
    )

    assert res.leak_count == 0
    assert res.claims[0].claim.claim_id == "clm_new"
    exp = res.explanations.get("clm_new", {})
    assert exp["decisions"][0]["decision_id"] == "dec_1"
    assert exp["decisions"][0]["margin"] == pytest.approx(0.42)
    assert entry.entry_hash in exp["audit_hashes"]


def test_diff_mode_compares_t_tx_snapshots_with_clear_delta_summary() -> None:
    store = InMemoryStore()
    c_old = _make_claim(
        "clm_old",
        object_value="3.10",
        surface_text="Server A runs Python 3.10",
        t_valid_start=_dt(1),
        t_tx_start=_dt(1),
        t_tx_end=_dt(15),
        status=ClaimStatus.SUPERSEDED,
        jtms_label="OUT",
    )
    c_new = _make_claim(
        "clm_new",
        object_value="3.12",
        surface_text="Server A runs Python 3.12",
        t_valid_start=_dt(1),
        t_tx_start=_dt(15),
        t_tx_end=None,
        status=ClaimStatus.ACTIVE,
    )
    c_added = _make_claim(
        "clm_added",
        predicate="api_timeout",
        object_value="150 req/s",
        surface_text="Server A prod rate limit is 150 req/s",
        t_valid_start=_dt(16),
        t_tx_start=_dt(16),
        t_tx_end=None,
        status=ClaimStatus.ACTIVE,
    )
    c_removed = _make_claim(
        "clm_removed",
        predicate="launch_status",
        object_value="pending",
        surface_text="Old temporary flag",
        t_valid_start=_dt(1),
        t_tx_start=_dt(1),
        t_tx_end=_dt(12),
        status=ClaimStatus.SUPERSEDED,
        jtms_label="OUT",
    )
    c_rej = _make_claim(
        "clm_rej",
        object_value="2.7",
        surface_text="Rejected Python 2.7",
        t_valid_start=_dt(1),
        t_tx_start=_dt(16),
        status=ClaimStatus.REJECTED,
        jtms_label="OUT",
    )
    for claim in (c_old, c_new, c_added, c_removed, c_rej):
        store.upsert_claim(claim)

    retriever = EpistemicRetriever(store=store, registry=_make_registry())
    res = retriever.retrieve(
        QuerySpec(
            query_text="What changed for Server A between Aug 5 and Aug 20?",
            mode=QueryMode.DIFF,
            frame=ContextFrame(dimensions={"env": "prod"}),
            t_tx_compare=_dt(5),
            t_tx=_dt(20),
        )
    )

    assert res.leak_count == 0
    returned_ids = {rc.claim.claim_id for rc in res.claims}
    assert returned_ids == {"clm_new", "clm_added"}
    assert "clm_old" not in returned_ids
    assert "clm_rej" not in returned_ids
    assert res.synthesized_answer is not None
    assert "3.10" in res.synthesized_answer and "3.12" in res.synthesized_answer
    assert len(res.diff_summary["changed"]) == 1
    assert len(res.diff_summary["added"]) == 1
    assert len(res.diff_summary["removed"]) == 1


def test_llm_router_failure_falls_back_gracefully() -> None:
    store = InMemoryStore()
    store.upsert_claim(_make_claim("clm_1", surface_text="Server A runs Python 3.12"))

    retriever = EpistemicRetriever(
        store=store,
        registry=_make_registry(),
        llm_router=_FakeLLMRouter(should_fail=True),  # type: ignore[arg-type]
    )
    res = retriever.retrieve(
        QuerySpec(query_text="Server A Python", mode=QueryMode.PRESENT, frame=ContextFrame(dimensions={"env": "prod"}))
    )
    assert res.leak_count == 0
    assert len(res.claims) == 1
    assert any("SYNTHESIS_FALLBACK" in w for w in res.warnings)


def test_empty_store_all_modes_and_top_k_include_disputed_flags() -> None:
    empty_store = InMemoryStore()
    retriever = EpistemicRetriever(store=empty_store, registry=_make_registry())
    for mode in QueryMode:
        res = retriever.retrieve(QuerySpec(query_text="anything", mode=mode))
        assert res.leak_count == 0
        assert res.claims == []
        assert res.epistemic_debt == 0.0
    assert retriever.compute_epistemic_debt() == 0.0

    store = InMemoryStore()
    store.upsert_claim(_make_claim("clm_a", surface_text="Alpha runtime 3.12"))
    store.upsert_claim(_make_claim("clm_b", surface_text="Beta runtime 3.12"))
    store.upsert_claim(
        _make_claim(
            "clm_d",
            predicate="log_retention",
            object_value="90d",
            surface_text="Disputed log retention 90d",
            status=ClaimStatus.DISPUTED,
        )
    )
    pop_retriever = EpistemicRetriever(store=store, registry=_make_registry())
    res_no_disp = pop_retriever.retrieve(
        QuerySpec(
            query_text="log retention 3.12",
            mode=QueryMode.PRESENT,
            frame=ContextFrame(dimensions={"env": "prod"}),
            include_disputed=False,
            top_k=1,
        )
    )
    assert res_no_disp.leak_count == 0
    assert len(res_no_disp.claims) == 1
    assert res_no_disp.claims[0].claim.claim_id != "clm_d"


def test_temporal_age_opinion_decay_and_precomputed_embeddings() -> None:
    store = InMemoryStore()
    # api_timeout has default_half_life_days=30.0 in _make_registry()
    c_fresh = _make_claim(
        "clm_fresh",
        predicate="api_timeout",
        object_value="30s",
        surface_text="API timeout is 30s",
        t_valid_start=_dt(20),
        opinion=Opinion(b=0.90, d=0.00, u=0.10, a=0.5),
    )
    c_aged = _make_claim(
        "clm_aged",
        predicate="api_timeout",
        object_value="30s",
        surface_text="API timeout is 30s",
        t_valid_start=datetime(2026, 6, 1, tzinfo=timezone.utc),
        opinion=Opinion(b=0.90, d=0.00, u=0.10, a=0.5),
    )
    # Give both precomputed 4-dim embeddings; custom mock embedder should only be called for query text.
    c_fresh = c_fresh.model_copy(update={"embedding": [1.0, 0.0, 0.0, 0.0]})
    c_aged = c_aged.model_copy(update={"embedding": [0.5, 0.5, 0.0, 0.0]})
    store.upsert_claim(c_fresh)
    store.upsert_claim(c_aged)

    class _CountingEmbedder:
        def __init__(self) -> None:
            self.calls: list[list[str]] = []

        def encode(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
            self.calls.append(list(texts))
            return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    embedder = _CountingEmbedder()
    local_ml = LocalMLProvider(use_fallback=False, embedder=embedder)
    retriever = EpistemicRetriever(store=store, registry=_make_registry(), local_ml=local_ml)

    res = retriever.retrieve(
        QuerySpec(
            query_text="API timeout",
            mode=QueryMode.PRESENT,
            frame=ContextFrame(dimensions={"env": "prod"}),
            t_valid=_dt(25),
            t_tx=_dt(25),
        )
    )
    assert len(embedder.calls) == 1  # Only query text needed embedding
    assert res.claims[0].claim.claim_id == "clm_fresh"
    assert res.claims[0].score_breakdown["trust"] > res.claims[1].score_breakdown["trust"]


def test_depends_on_edges_amplify_epistemic_debt_and_diff_default_compare() -> None:
    store = InMemoryStore()
    c_base = _make_claim(
        "clm_base",
        object_value="3.10",
        surface_text="Server A runs Python 3.10",
        t_tx_start=_dt(1),
        t_tx_end=_dt(10),
        status=ClaimStatus.SUPERSEDED,
        jtms_label="OUT",
    )
    c_curr = _make_claim(
        "clm_curr",
        object_value="3.12",
        surface_text="Server A runs Python 3.12",
        t_tx_start=_dt(10),
        opinion=Opinion(b=0.50, d=0.10, u=0.40, a=0.5),
    )
    c_child = _make_claim(
        "clm_child",
        predicate="launch_status",
        object_value="ready",
        surface_text="Launch checklist depends on Server A",
        t_tx_start=_dt(10),
    )
    for c in (c_base, c_curr, c_child):
        store.upsert_claim(c)

    retriever = EpistemicRetriever(store=store, registry=_make_registry())
    debt_no_deps = retriever.compute_epistemic_debt(c_curr)
    store.add_edge("clm_child", "DEPENDS_ON", "clm_curr")
    debt_with_dep = retriever.compute_epistemic_debt(c_curr)
    assert debt_with_dep > debt_no_deps

    # DIFF without explicit t_tx_compare compares earliest tx snapshot vs t_tx
    diff_res = retriever.retrieve(
        QuerySpec(
            query_text="What changed for Server A?",
            mode=QueryMode.DIFF,
            frame=ContextFrame(dimensions={"env": "prod"}),
            t_tx=_dt(20),
        )
    )
    assert diff_res.leak_count == 0
    assert diff_res.synthesized_answer is not None
    assert any("DIFF_DEFAULT_COMPARE" in w for w in diff_res.warnings)
    assert len(diff_res.diff_summary["changed"]) == 1

