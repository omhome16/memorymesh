"""Unit tests for MemoryStoreProtocol, InMemoryStore, PostgresStore, FalkorDBStore, and PolyglotStore."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import re
from typing import Any

import pytest

from memorymesh.domain.models import (
    ActionType,
    Alias,
    AuditEntry,
    AuthorityTier,
    Claim,
    ClaimStatus,
    ContextFrame,
    Decision,
    Entity,
    Justification,
    Opinion,
    RelationLabel,
    Source,
)
from memorymesh.provenance.ledger import LedgerVerifier
from memorymesh.storage.falkordb_store import FalkorDBStore
from memorymesh.storage.memory_store import (
    InMemoryStore,
    MemoryStoreProtocol,
    PolyglotStore,
    SlotOverlapError,
)
from memorymesh.storage.postgres import SCHEMA_SQL, PostgresStore


def dt(day: int, hour: int = 0) -> datetime:
    """Return a UTC datetime in August 2026 for concise bi-temporal test fixtures."""
    return datetime(2026, 8, day, hour, tzinfo=timezone.utc)


def _make_claim(
    claim_id: str,
    *,
    subject_uri: str = "ent_srv_a",
    predicate: str = "runs_runtime",
    object_value: Any = "3.10",
    surface_text: str = "Server A runs 3.10",
    frame: dict[str, str] | None = None,
    t_valid_start: datetime | None = None,
    t_valid_end: datetime | None = None,
    t_tx_start: datetime | None = None,
    t_tx_end: datetime | None = None,
    status: ClaimStatus = ClaimStatus.ACTIVE,
    jtms_label: str = "IN",
) -> Claim:
    return Claim(
        claim_id=claim_id,
        subject_uri=subject_uri,
        predicate=predicate,
        object_value=object_value,
        surface_text=surface_text,
        context_frame=ContextFrame(dimensions=frame if frame is not None else {"env": "prod"}),
        t_valid_start=t_valid_start or dt(1),
        t_valid_end=t_valid_end,
        t_tx_start=t_tx_start or dt(1),
        t_tx_end=t_tx_end,
        status=status,
        jtms_label=jtms_label,  # type: ignore[arg-type]
        opinion=Opinion(b=0.9, d=0.0, u=0.1, a=0.5),
        authority_tier=AuthorityTier.T1_SYSTEM_OF_RECORD,
        primary_source_id="src_1",
    )


def test_bitemporal_query_distinguishes_present_historical_and_past_belief() -> None:
    store = InMemoryStore()
    c_old = Claim(
        claim_id="c1",
        subject_uri="ent_srv_a",
        predicate="runs_runtime",
        object_value="3.10",
        surface_text="Server A runs 3.10",
        context_frame=ContextFrame(dimensions={"env": "prod"}),
        t_valid_start=dt(1),
        t_valid_end=None,
        t_tx_start=dt(1),
        t_tx_end=dt(10),  # retroactively corrected on Aug 10
        status=ClaimStatus.SUPERSEDED,
        jtms_label="OUT",
        opinion=Opinion(b=0.9, d=0.0, u=0.1, a=0.5),
        authority_tier=AuthorityTier.T1_SYSTEM_OF_RECORD,
        primary_source_id="src_1",
    )
    c_corr = Claim(
        claim_id="c2",
        subject_uri="ent_srv_a",
        predicate="runs_runtime",
        object_value="3.12",
        surface_text="Correction: Server A actually ran 3.12 since Aug 1",
        context_frame=ContextFrame(dimensions={"env": "prod"}),
        t_valid_start=dt(1),
        t_valid_end=None,
        t_tx_start=dt(10),
        t_tx_end=None,
        status=ClaimStatus.ACTIVE,
        jtms_label="IN",
        opinion=Opinion(b=0.92, d=0.0, u=0.08, a=0.5),
        authority_tier=AuthorityTier.T1_SYSTEM_OF_RECORD,
        primary_source_id="src_1",
    )
    store.upsert_claim(c_old)
    store.upsert_claim(c_corr)

    # What did AI believe on Aug 5 about Aug 3? -> c1 (3.10)
    audit = store.query_visible(t_valid=dt(3), t_tx=dt(5), frame=ContextFrame(dimensions={"env": "prod"}))
    assert [c.object_value for c in audit] == ["3.10"]

    # What is true now about Aug 3? -> c2 (3.12)
    hist = store.query_visible(t_valid=dt(3), t_tx=dt(15), frame=ContextFrame(dimensions={"env": "prod"}))
    assert [c.object_value for c in hist] == ["3.12"]

    # Present belief (t_tx=None) never leaks c_old
    present = store.query_visible(t_valid=dt(20), t_tx=None, frame=ContextFrame(dimensions={"env": "prod"}))
    assert [c.object_value for c in present] == ["3.12"]


def test_bitemporal_half_open_boundaries_rejected_isolation_and_frames() -> None:
    store = InMemoryStore()
    c_prod = _make_claim("c_prod", object_value="3.10", t_valid_start=dt(1), t_valid_end=dt(10), t_tx_start=dt(1))
    c_stag = _make_claim("c_stag", object_value="3.12", frame={"env": "staging"}, t_valid_start=dt(1))
    c_rej = _make_claim(
        "c_rej",
        object_value="2.7",
        t_valid_start=dt(1),
        t_tx_start=dt(2),
        t_tx_end=None,
        status=ClaimStatus.REJECTED,
        jtms_label="OUT",
    )
    c_sup_open_tx = _make_claim(
        "c_sup",
        object_value="3.9",
        t_valid_start=dt(1),
        t_tx_start=dt(1),
        t_tx_end=None,
        status=ClaimStatus.SUPERSEDED,
        jtms_label="OUT",
    )

    store.upsert_claim(c_prod)
    store.upsert_claim(c_stag)
    store.upsert_claim(c_rej)
    store.upsert_claim(c_sup_open_tx)

    # Half-open [Aug 1, Aug 10): Aug 1 included, Aug 10 excluded; naive datetimes accepted
    at_start = store.query_visible(t_valid=datetime(2026, 8, 1), frame=ContextFrame(dimensions={"env": "prod"}))
    assert [c.claim_id for c in at_start] == ["c_prod"]

    at_end = store.query_visible(t_valid=dt(10), frame=ContextFrame(dimensions={"env": "prod"}))
    assert at_end == []

    # Wildcard query matches both prod and staging, never REJECTED or open-tx SUPERSEDED
    all_vis = store.query_visible(t_valid=dt(5), frame=ContextFrame())
    assert {c.claim_id for c in all_vis} == {"c_prod", "c_stag"}

    # Explicit statuses override allows inspecting rejected/superseded
    explicit = store.query_visible(statuses=[ClaimStatus.REJECTED])
    assert [c.claim_id for c in explicit] == ["c_rej"]


def test_slot_claims_and_functional_slot_overlap_rejection() -> None:
    store = InMemoryStore()
    c1 = _make_claim("c1", object_value="3.10", t_valid_start=dt(1), t_valid_end=dt(15))
    store.upsert_claim(c1, functional=True)

    # Overlapping active functional claim in same slot must be rejected
    c_overlap = _make_claim("c2", object_value="3.12", t_valid_start=dt(10), t_valid_end=None)
    with pytest.raises(SlotOverlapError):
        store.upsert_claim(c_overlap, functional=True)

    # Disjoint valid interval [Aug 15, inf) succeeds cleanly
    c_next = _make_claim("c3", object_value="3.12", t_valid_start=dt(15), t_valid_end=None)
    store.upsert_claim(c_next, functional=True)

    # Idempotent update of existing claim_id succeeds
    c1_updated = c1.model_copy(update={"surface_text": "Server A runs 3.10 (verified)"})
    store.upsert_claim(c1_updated, functional=True)
    assert store.get_claim("c1").surface_text == "Server A runs 3.10 (verified)"  # type: ignore[union-attr]

    # Superseding c3 frees its functional window
    c3_closed = c3_sup = c_next.model_copy(update={"status": ClaimStatus.SUPERSEDED, "t_tx_end": dt(18)})
    store.upsert_claim(c3_sup)
    c4 = _make_claim("c4", object_value="3.13", t_valid_start=dt(15), t_valid_end=None, t_tx_start=dt(18))
    store.upsert_claim(c4, functional=True)

    slot = c1.slot_key
    active_slot = store.get_slot_claims(slot, include_superseded=False)
    assert {c.claim_id for c in active_slot} == {"c1", "c4"}

    full_slot = store.get_slot_claims(slot, include_superseded=True)
    assert {c.claim_id for c in full_slot} == {"c1", "c3", "c4"}

    # Non-functional (MANY) claims sharing slot_key coexist cleanly
    m1 = _make_claim("m1", predicate="uses_library", object_value="fastapi")
    m2 = _make_claim("m2", predicate="uses_library", object_value="psycopg")
    store.upsert_claim(m1, functional=False)
    store.upsert_claim(m2, functional=False)
    assert len(store.get_slot_claims(m1.slot_key)) == 2


def test_entity_alias_window_and_merge_forwarding() -> None:
    store = InMemoryStore()
    ent_main = Entity(
        entity_id="ent_srv_a",
        canonical_name="Server A",
        entity_type="server",
        aliases=[
            Alias(
                alias_id="als_1",
                entity_id="ent_srv_a",
                surface="prod-api-01",
                t_valid_start=dt(1),
                t_valid_end=dt(20),
            )
        ],
    )
    ent_mid = Entity(
        entity_id="ent_mid",
        canonical_name="Srv A Mid",
        merged_into="ent_srv_a",
        aliases=[Alias(alias_id="als_2", entity_id="ent_mid", surface="alpha-node")],
    )
    ent_old = Entity(
        entity_id="ent_old",
        canonical_name="Legacy Box",
        merged_into="ent_mid",
        aliases=[Alias(alias_id="als_3", entity_id="ent_old", surface="old-box")],
    )

    store.upsert_entity(ent_main)
    store.upsert_entity(ent_mid)
    store.upsert_entity(ent_old)

    assert len(store.all_entities()) == 3
    assert store.get_entity("ent_old").merged_into == "ent_mid"  # type: ignore[union-attr]
    assert store.resolve_canonical_entity_id("ent_old") == "ent_srv_a"
    assert store.resolve_canonical_entity_id("old-box") == "ent_srv_a"
    assert store.resolve_canonical_entity_id("ALPHA-NODE") == "ent_srv_a"
    assert store.resolve_canonical_entity_id("Server A") == "ent_srv_a"
    assert store.resolve_canonical_entity_id("prod-api-01", at_time=dt(10)) == "ent_srv_a"
    assert store.resolve_canonical_entity_id("prod-api-01", at_time=dt(25)) is None
    assert store.resolve_canonical_entity_id("unknown_entity") is None


def test_sources_justifications_edges_decisions_and_append_only_audit() -> None:
    store = InMemoryStore()
    assert isinstance(store, MemoryStoreProtocol)

    src = Source(source_id="src_cmdb", name="CMDB", authority_tier=AuthorityTier.T1_SYSTEM_OF_RECORD)
    store.upsert_source(src)
    assert store.get_source("src_cmdb").name == "CMDB"  # type: ignore[union-attr]

    just = Justification(
        just_id="j1",
        target_claim_id="c_derived",
        in_claims=["c1"],
        out_claims=["c_blocker"],
        rule_type="RELEASE_READY",
        is_grounded=True,
    )
    store.add_justification(just)
    assert [j.just_id for j in store.get_justifications_for("c_derived")] == ["j1"]
    assert len(store.all_justifications()) == 1

    store.add_edge("c2", "SUPERSEDES", "c1", {"kind": "SUCCESSION"})
    store.add_edge("c_derived", "DEPENDS_ON", "c2", weight=0.9)
    assert len(store.get_edges("c2", direction="out")) == 1
    assert len(store.get_edges("c2", direction="in")) == 1
    assert len(store.get_edges("c2", edge_type="SUPERSEDES")) == 1
    assert len(store.get_edges()) == 2

    dec = Decision(
        decision_id="d1",
        incoming_claim_id="c2",
        target_claim_ids=["c1"],
        action=ActionType.REPLACE,
        relation_label=RelationLabel.TEMPORAL_SUCCESSION,
    )
    store.save_decision(dec)
    assert [d.decision_id for d in store.all_decisions()] == ["d1"]

    e0 = store.append_audit(AuditEntry(entry_id="a0", event_type="INGEST", claim_id="c1", payload={"v": "3.10"}))
    e1 = store.append_audit(AuditEntry(entry_id="a1", event_type="REPLACE", claim_id="c2", payload={"v": "3.12"}))
    entries = store.all_audit_entries()
    assert [e.seq for e in entries] == [0, 1]
    assert e1.prev_entry_hash == e0.entry_hash
    ok, bad_idx = LedgerVerifier.verify_chain(entries)
    assert ok is True and bad_idx is None

    with pytest.raises(ValueError):
        store.append_audit(AuditEntry(entry_id="a0", event_type="TAMPER", payload={}))


def test_clear_or_snapshot_and_thread_safety() -> None:
    store = InMemoryStore()
    store.upsert_claim(_make_claim("c1"))
    snap = store.clear_or_snapshot()
    assert snap is not None

    store.upsert_claim(_make_claim("c2", predicate="other_pred", object_value="x"))
    assert len(store.all_claims()) == 2

    store.clear_or_snapshot("clear")
    assert store.all_claims() == []

    store.clear_or_snapshot("restore", snapshot=snap)
    assert [c.claim_id for c in store.all_claims()] == ["c1"]

    def _worker(idx: int) -> None:
        c = _make_claim(f"cw_{idx}", predicate=f"pred_{idx}", object_value=idx)
        store.upsert_claim(c)
        store.query_visible(t_valid=dt(5))

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_worker, range(32)))

    assert len(store.all_claims()) == 33


def test_postgres_schema_ddl_and_store_contract() -> None:
    required_fragments = [
        "CREATE EXTENSION IF NOT EXISTS vector",
        "CREATE EXTENSION IF NOT EXISTS btree_gist",
        "CREATE TABLE IF NOT EXISTS entities",
        "CREATE TABLE IF NOT EXISTS entity_aliases",
        "CREATE TABLE IF NOT EXISTS sources",
        "CREATE TABLE IF NOT EXISTS claims",
        "VECTOR(768)",
        "TSTZRANGE",
        "TSVECTOR",
        "USING HNSW",
        "USING GIST",
        "USING GIN",
        "CREATE TABLE IF NOT EXISTS active_functional_claims",
        "UNIQUE (\n        subject_uri, predicate, context_hash, valid_period WITHOUT OVERLAPS\n    )",
        "CREATE TABLE IF NOT EXISTS justifications",
        "CREATE TABLE IF NOT EXISTS epistemic_audit_ledger",
        "CREATE OR REPLACE FUNCTION reject_ledger_mutation()",
        "BEFORE UPDATE OR DELETE ON epistemic_audit_ledger",
        "CREATE TABLE IF NOT EXISTS graph_outbox",
    ]
    normalized_sql = re.sub(r"\s+", " ", SCHEMA_SQL)
    for fragment in required_fragments:
        norm_frag = re.sub(r"\s+", " ", fragment)
        assert norm_frag in normalized_sql, f"Missing DDL fragment: {fragment}"

    # Verify PostgresStore instantiation does not require a live DB server
    pg = PostgresStore("postgresql://memorymesh:memorymesh@localhost:5432/memorymesh")
    assert pg.dsn.startswith("postgresql://")


def test_falkordb_store_offline_safe_and_mock_projections() -> None:
    # Must not crash at init when Docker/FalkorDB is offline (use closed port)
    offline = FalkorDBStore(host="127.0.0.1", port=63999, graph_name="memorymesh_test", connect_timeout=0.1)
    assert offline.is_available() is False
    assert offline.find_multihop_paths("c1") == []
    assert offline.get_blast_radius("c1") == []

    # Verify OpenCypher MERGE and multi-hop queries using a lightweight fake Graph
    executed: list[tuple[str, dict[str, Any]]] = []

    class _FakeResult:
        def __init__(self, rows: list[list[Any]]) -> None:
            self.result_set = rows

    class _FakeGraph:
        def query(self, q: str, params: dict[str, Any] | None = None, timeout: int | None = None) -> _FakeResult:
            executed.append((q, dict(params or {})))
            if "RETURN" in q and "min_hops" in q:
                return _FakeResult([["c_dep_1", 1], ["c_dep_2", 2]])
            if "RETURN p" in q:
                return _FakeResult([])
            return _FakeResult([])

    class _FakeClient:
        def select_graph(self, name: str) -> _FakeGraph:
            return _FakeGraph()

    fdb = FalkorDBStore(client=_FakeClient(), graph_name="mm_unit")
    ent = Entity(entity_id="ent_srv_a", canonical_name="Server A")
    clm = _make_claim("c1", frame={"env": "prod"})
    just = Justification(just_id="j1", target_claim_id="c_dep_1", in_claims=["c1"])

    fdb.project_entity(ent)
    fdb.project_claim(clm)
    fdb.project_justification(just)
    fdb.project_edge("c1", "CONTRADICTS", "c0", {"nli_score": 0.94})

    cypher_texts = "\n".join(q for q, _ in executed)
    assert "MERGE (e:Entity" in cypher_texts
    assert "MERGE (c:Claim" in cypher_texts
    assert "MERGE (f:ContextFrame" in cypher_texts
    assert "MERGE (j:Justification" in cypher_texts
    assert "CONTRADICTS" in cypher_texts

    blast = fdb.get_blast_radius("c1", max_depth=4)
    assert blast == [
        {"claim_id": "c_dep_1", "depth": 1},
        {"claim_id": "c_dep_2", "depth": 2},
    ]

    with pytest.raises(ValueError):
        fdb.project_edge("c1", "BAD;DROP", "c2")


def test_polyglot_store_outbox_sync_and_retry_contract() -> None:
    """Verify transactional outbox commit + retry projection on transient FalkorDB failure."""

    class _FakePostgresBackedOutbox:
        def __init__(self) -> None:
            self.mem = InMemoryStore()
            self.outbox: list[dict[str, Any]] = []
            self._seq = 0

        def upsert_claim(self, claim: Claim, functional: bool = False, emit_outbox: bool = True) -> Claim:
            saved = self.mem.upsert_claim(claim, functional=functional)
            if emit_outbox:
                self._seq += 1
                self.outbox.append(
                    {
                        "outbox_id": self._seq,
                        "event_type": "UPSERT_CLAIM",
                        "aggregate_id": saved.claim_id,
                        "payload": saved.model_dump(mode="json"),
                        "status": "PENDING",
                        "attempts": 0,
                        "last_error": None,
                    }
                )
            return saved

        def flush_outbox(self, projector: Any, *, limit: int = 100) -> dict[str, int]:
            applied = 0
            failed = 0
            for row in [r for r in self.outbox if r["status"] == "PENDING"][:limit]:
                try:
                    projector(row["event_type"], row["aggregate_id"], row["payload"])
                    row["status"] = "APPLIED"
                    applied += 1
                except Exception as exc:  # noqa: BLE001
                    row["attempts"] += 1
                    row["last_error"] = str(exc)
                    failed += 1
            return {"applied": applied, "failed": failed}

        def __getattr__(self, name: str) -> Any:
            return getattr(self.mem, name)

    class _FlakyFalkor:
        def __init__(self) -> None:
            self.fail = True
            self.projected: list[tuple[str, str]] = []

        def apply_outbox_event(self, event_type: str, aggregate_id: str, payload: dict[str, Any]) -> None:
            if self.fail:
                raise ConnectionError("FalkorDB transiently unreachable")
            self.projected.append((event_type, aggregate_id))

    fake_pg = _FakePostgresBackedOutbox()
    flaky_falkor = _FlakyFalkor()
    poly = PolyglotStore(postgres=fake_pg, falkordb=flaky_falkor)  # type: ignore[arg-type]
    assert isinstance(poly, MemoryStoreProtocol)

    # First write while FalkorDB is down: PG commits + outbox stays PENDING
    c1 = _make_claim("c1")
    poly.upsert_claim(c1)
    assert poly.get_claim("c1") is not None
    assert fake_pg.outbox[0]["status"] == "PENDING"
    assert fake_pg.outbox[0]["attempts"] == 1
    assert flaky_falkor.projected == []

    # FalkorDB recovers -> reconcile_outbox replays PENDING row and marks APPLIED
    flaky_falkor.fail = False
    stats = poly.reconcile_outbox()
    assert stats["applied"] == 1
    assert fake_pg.outbox[0]["status"] == "APPLIED"
    assert flaky_falkor.projected == [("UPSERT_CLAIM", "c1")]


def test_postgres_store_mocked_connection_operations() -> None:
    """Verify PostgresStore SQL/outbox execution contract without a live PostgreSQL daemon."""
    statements: list[tuple[str, Any]] = []
    outbox_rows: list[dict[str, Any]] = [
        {"outbox_id": 1, "event_type": "UPSERT_CLAIM", "aggregate_id": "c1", "payload": {"claim_id": "c1"}},
        {"outbox_id": 2, "event_type": "UPSERT_CLAIM", "aggregate_id": "c2", "payload": {"claim_id": "c2"}},
    ]

    class _FakeCursor:
        def __init__(self, rows: list[dict[str, Any]] | None = None) -> None:
            self._rows = rows or []

        def fetchone(self) -> dict[str, Any] | None:
            return self._rows[0] if self._rows else None

        def fetchall(self) -> list[dict[str, Any]]:
            return list(self._rows)

    class _FakeTx:
        def __enter__(self) -> _FakeTx:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    class _FakeConn:
        def __enter__(self) -> _FakeConn:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def transaction(self) -> _FakeTx:
            return _FakeTx()

        def execute(self, sql: str, params: Any = None) -> _FakeCursor:
            statements.append((sql, params))
            if "FROM graph_outbox" in sql:
                return _FakeCursor(outbox_rows)
            if "SELECT * FROM claims" in sql:
                return _FakeCursor(
                    [
                        {
                            "claim_id": "c1",
                            "rev": 1,
                            "slot_key": _make_claim("c1").slot_key,
                            "subject_uri": "ent_srv_a",
                            "predicate": "runs_runtime",
                            "object_value": "3.10",
                            "object_entity_id": None,
                            "qualifiers": {},
                            "surface_text": "Server A runs 3.10",
                            "context_frame": {"env": "prod"},
                            "t_valid_start": dt(1),
                            "t_valid_end": None,
                            "t_tx_start": dt(1),
                            "t_tx_end": None,
                            "decay_half_life_days": None,
                            "status": "ACTIVE",
                            "jtms_label": "IN",
                            "opinion_b": 0.9,
                            "opinion_d": 0.0,
                            "opinion_u": 0.1,
                            "opinion_a": 0.5,
                            "authority_tier": "T1_SYSTEM_OF_RECORD",
                            "primary_source_id": "src_1",
                            "root_origin_ids": ["src_1"],
                            "embedding": None,
                            "decision_id": None,
                            "json_patch_from": None,
                            "locked": False,
                            "is_grounded_premise": True,
                            "assertions": [],
                            "schema_provisional": False,
                        }
                    ]
                )
            return _FakeCursor()

    pg = PostgresStore("postgresql://unit-test", connect_fn=lambda _dsn: _FakeConn())
    pg.ensure_schema()
    pg.upsert_claim(_make_claim("c1"), functional=True)
    visible = pg.query_visible(t_valid=dt(3), frame=ContextFrame(dimensions={"env": "prod"}))
    assert [c.claim_id for c in visible] == ["c1"]

    entry = pg.append_audit(AuditEntry(entry_id="a0", event_type="INGEST", payload={"ok": True}))
    assert entry.seq == 0 and len(entry.entry_hash) == 64

    def _projector(ev_type: str, agg_id: str, _payload: dict[str, Any]) -> None:
        if agg_id == "c2":
            raise ConnectionError("falkor down")

    res = pg.flush_outbox(_projector)
    assert res.applied == 1 and res.failed == 1
    executed_sql = "\n".join(sql for sql, _ in statements)
    assert "INSERT INTO active_functional_claims" in executed_sql
    assert "INSERT INTO graph_outbox" in executed_sql
    assert "INSERT INTO epistemic_audit_ledger" in executed_sql


def test_entity_merge_cycle_guard_and_falkor_multihop_parsing() -> None:
    store = InMemoryStore()
    store.upsert_entity(Entity(entity_id="ent_a", merged_into="ent_b"))
    store.upsert_entity(Entity(entity_id="ent_b", merged_into="ent_a"))
    with pytest.raises(ValueError, match="Cycle"):
        store.resolve_canonical_entity_id("ent_a")

    class _FakeNode:
        def __init__(self, labels: list[str], props: dict[str, Any]) -> None:
            self.labels = labels
            self.properties = props

    class _FakeEdge:
        def __init__(self, rel: str) -> None:
            self.relation = rel
            self.properties = {}
            self.src_node = 1
            self.dest_node = 2

    class _FakePath:
        def nodes(self) -> list[_FakeNode]:
            return [_FakeNode(["Claim"], {"claim_id": "c1"}), _FakeNode(["Claim"], {"claim_id": "c3"})]

        def edges(self) -> list[_FakeEdge]:
            return [_FakeEdge("USES"), _FakeEdge("INCOMPATIBLE_WITH")]

    class _FakeRes:
        result_set = [[_FakePath()]]

    class _FakeGraph:
        def query(self, _q: str, _params: dict[str, Any] | None = None) -> _FakeRes:
            return _FakeRes()

    class _FakeClient:
        def select_graph(self, _name: str) -> _FakeGraph:
            return _FakeGraph()

    fdb = FalkorDBStore(client=_FakeClient())
    paths = fdb.find_multihop_paths("c1", max_hops=3)
    assert len(paths) == 1
    assert paths[0]["hops"] == 2
    assert paths[0]["target_id"] == "c3"

