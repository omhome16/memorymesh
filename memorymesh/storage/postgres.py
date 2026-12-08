"""PostgreSQL 18 bi-temporal store, pgvector HNSW, WITHOUT OVERLAPS, and outbox."""

from __future__ import annotations

import copy
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal

import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector
from psycopg import errors as pg_errors
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg.types.range import Range

from memorymesh.config import get_settings
from memorymesh.domain.models import (
    Alias,
    Assertion,
    AuditEntry,
    AuthorityTier,
    Claim,
    ClaimStatus,
    ContextFrame,
    Decision,
    Entity,
    Justification,
    Opinion,
    Source,
)
from memorymesh.provenance.ledger import (
    GENESIS_HASH,
    canonical_json,
    compute_entry_hash,
    sha256_hex,
)
from memorymesh.storage.memory_store import (
    GraphEdge,
    SlotOverlapError,
    claim_matches_visible,
)

__all__ = [
    "OutboxFlushResult",
    "PostgresStore",
    "SCHEMA_SQL",
]

SCHEMA_SQL = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS btree_gist;

CREATE TABLE IF NOT EXISTS entities (
    entity_id TEXT PRIMARY KEY,
    uri TEXT NOT NULL,
    canonical_name TEXT NOT NULL DEFAULT '',
    entity_type TEXT NOT NULL DEFAULT 'generic',
    merged_into TEXT NULL,
    split_from TEXT NULL,
    status TEXT NOT NULL DEFAULT 'ACTIVE',
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_entities_uri ON entities (uri);
CREATE INDEX IF NOT EXISTS idx_entities_canonical_name ON entities (LOWER(canonical_name));

CREATE TABLE IF NOT EXISTS entity_aliases (
    alias_id TEXT PRIMARY KEY,
    entity_id TEXT NOT NULL REFERENCES entities(entity_id) ON DELETE CASCADE,
    surface TEXT NOT NULL,
    normalized TEXT NOT NULL,
    t_valid_start TIMESTAMPTZ NOT NULL,
    t_valid_end TIMESTAMPTZ NULL,
    valid_period TSTZRANGE NOT NULL,
    source_id TEXT NULL,
    confidence DOUBLE PRECISION NOT NULL DEFAULT 1.0
);
CREATE INDEX IF NOT EXISTS idx_entity_aliases_entity ON entity_aliases (entity_id);
CREATE INDEX IF NOT EXISTS idx_entity_aliases_norm ON entity_aliases (normalized);
CREATE INDEX IF NOT EXISTS idx_entity_aliases_valid_gist ON entity_aliases USING GIST (valid_period);

CREATE TABLE IF NOT EXISTS sources (
    source_id TEXT PRIMARY KEY,
    name TEXT NOT NULL DEFAULT '',
    channel TEXT NOT NULL DEFAULT 'api',
    authority_tier TEXT NOT NULL,
    root_origin_id TEXT NOT NULL,
    trust_b DOUBLE PRECISION NOT NULL,
    trust_d DOUBLE PRECISION NOT NULL,
    trust_u DOUBLE PRECISION NOT NULL,
    trust_a DOUBLE PRECISION NOT NULL,
    alpha_reputation DOUBLE PRECISION NOT NULL DEFAULT 2.0,
    beta_reputation DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    accepted_count INTEGER NOT NULL DEFAULT 0,
    rejected_count INTEGER NOT NULL DEFAULT 0,
    is_quarantined BOOLEAN NOT NULL DEFAULT FALSE,
    public_key_pem TEXT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb
);

CREATE TABLE IF NOT EXISTS claims (
    claim_id TEXT PRIMARY KEY,
    rev INTEGER NOT NULL DEFAULT 1,
    slot_key TEXT NOT NULL,
    subject_uri TEXT NOT NULL,
    predicate TEXT NOT NULL,
    object_value JSONB NULL,
    object_entity_id TEXT NULL,
    qualifiers JSONB NOT NULL DEFAULT '{}'::jsonb,
    surface_text TEXT NOT NULL DEFAULT '',
    surface_tsv TSVECTOR GENERATED ALWAYS AS (
        to_tsvector('english', COALESCE(surface_text, ''))
    ) STORED,
    context_hash TEXT NOT NULL,
    context_frame JSONB NOT NULL DEFAULT '{}'::jsonb,
    t_valid_start TIMESTAMPTZ NOT NULL,
    t_valid_end TIMESTAMPTZ NULL,
    valid_period TSTZRANGE NOT NULL,
    t_tx_start TIMESTAMPTZ NOT NULL,
    t_tx_end TIMESTAMPTZ NULL,
    tx_period TSTZRANGE NOT NULL,
    decay_half_life_days DOUBLE PRECISION NULL,
    status TEXT NOT NULL DEFAULT 'ACTIVE',
    jtms_label TEXT NOT NULL DEFAULT 'IN',
    opinion_b DOUBLE PRECISION NOT NULL,
    opinion_d DOUBLE PRECISION NOT NULL,
    opinion_u DOUBLE PRECISION NOT NULL,
    opinion_a DOUBLE PRECISION NOT NULL,
    authority_tier TEXT NOT NULL,
    primary_source_id TEXT NOT NULL,
    root_origin_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
    embedding VECTOR(768) NULL,
    decision_id TEXT NULL,
    json_patch_from JSONB NULL,
    locked BOOLEAN NOT NULL DEFAULT FALSE,
    is_grounded_premise BOOLEAN NOT NULL DEFAULT TRUE,
    assertions JSONB NOT NULL DEFAULT '[]'::jsonb,
    schema_provisional BOOLEAN NOT NULL DEFAULT FALSE,
    CONSTRAINT chk_claims_opinion_mass CHECK (
        ABS((opinion_b + opinion_d + opinion_u) - 1.0) < 1e-4
    )
);
CREATE INDEX IF NOT EXISTS idx_claims_slot_key ON claims (slot_key);
CREATE INDEX IF NOT EXISTS idx_claims_subject_status ON claims (subject_uri, status);
CREATE INDEX IF NOT EXISTS idx_claims_context_hash ON claims (context_hash);
CREATE INDEX IF NOT EXISTS idx_claims_valid_gist ON claims USING GIST (valid_period);
CREATE INDEX IF NOT EXISTS idx_claims_tx_gist ON claims USING GIST (tx_period);
CREATE INDEX IF NOT EXISTS idx_claims_slot_bitemp_gist ON claims USING GIST (slot_key, valid_period, tx_period);
CREATE INDEX IF NOT EXISTS idx_claims_tsv_gin ON claims USING GIN (surface_tsv);
CREATE INDEX IF NOT EXISTS idx_claims_embedding_hnsw ON claims USING HNSW (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS active_functional_claims (
    claim_id TEXT PRIMARY KEY REFERENCES claims(claim_id) ON DELETE CASCADE,
    slot_key TEXT NOT NULL,
    subject_uri TEXT NOT NULL,
    predicate TEXT NOT NULL,
    context_hash TEXT NOT NULL,
    valid_period TSTZRANGE NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_active_functional_slot UNIQUE (
        subject_uri, predicate, context_hash, valid_period WITHOUT OVERLAPS
    )
);

CREATE TABLE IF NOT EXISTS justifications (
    just_id TEXT PRIMARY KEY,
    target_claim_id TEXT NOT NULL,
    in_claims JSONB NOT NULL DEFAULT '[]'::jsonb,
    out_claims JSONB NOT NULL DEFAULT '[]'::jsonb,
    rule_type TEXT NOT NULL DEFAULT 'DERIVED',
    propagation_weight DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    is_grounded BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_justifications_target ON justifications (target_claim_id);

CREATE TABLE IF NOT EXISTS epistemic_edges (
    edge_id BIGSERIAL PRIMARY KEY,
    src_id TEXT NOT NULL,
    edge_type TEXT NOT NULL,
    dst_id TEXT NOT NULL,
    properties JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_epistemic_edge UNIQUE (src_id, edge_type, dst_id)
);
CREATE INDEX IF NOT EXISTS idx_epistemic_edges_src ON epistemic_edges (src_id);
CREATE INDEX IF NOT EXISTS idx_epistemic_edges_dst ON epistemic_edges (dst_id);

CREATE TABLE IF NOT EXISTS decisions (
    decision_id TEXT PRIMARY KEY,
    episode_id TEXT NULL,
    incoming_claim_id TEXT NOT NULL,
    target_claim_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
    action TEXT NOT NULL,
    relation_label TEXT NOT NULL,
    margin DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    incoming_score DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    incumbent_score DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    scorecard JSONB NOT NULL DEFAULT '{}'::jsonb,
    rationale TEXT NOT NULL DEFAULT '',
    json_patch JSONB NULL,
    affected_claim_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
    classifier_tier TEXT NOT NULL DEFAULT 'L0_SYMBOLIC',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS epistemic_audit_ledger (
    entry_id TEXT PRIMARY KEY,
    seq BIGINT NOT NULL UNIQUE,
    event_type TEXT NOT NULL,
    actor_id TEXT NOT NULL DEFAULT 'system',
    claim_id TEXT NULL,
    decision_id TEXT NULL,
    episode_id TEXT NULL,
    payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    payload_sha256 TEXT NOT NULL,
    prev_entry_hash TEXT NOT NULL,
    entry_hash TEXT NOT NULL,
    signature TEXT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE OR REPLACE FUNCTION reject_ledger_mutation()
RETURNS TRIGGER AS $$
BEGIN
    RAISE EXCEPTION 'epistemic_audit_ledger is append-only: % forbidden', TG_OP;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_reject_ledger_mutation ON epistemic_audit_ledger;
CREATE TRIGGER trg_reject_ledger_mutation
    BEFORE UPDATE OR DELETE ON epistemic_audit_ledger
    FOR EACH ROW
    EXECUTE FUNCTION reject_ledger_mutation();

CREATE TABLE IF NOT EXISTS graph_outbox (
    outbox_id BIGSERIAL PRIMARY KEY,
    event_type TEXT NOT NULL,
    aggregate_id TEXT NOT NULL,
    payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    status TEXT NOT NULL DEFAULT 'PENDING',
    attempts INTEGER NOT NULL DEFAULT 0,
    last_error TEXT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    applied_at TIMESTAMPTZ NULL
);
CREATE INDEX IF NOT EXISTS idx_graph_outbox_pending
    ON graph_outbox (status, outbox_id)
    WHERE status = 'PENDING';
"""


def _to_utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _to_range(start: datetime, end: datetime | None) -> Range[datetime]:
    return Range(_to_utc(start), _to_utc(end), bounds="[)")


def _to_embedding_list(value: Any) -> list[float] | None:
    if value is None:
        return None
    if isinstance(value, Vector):
        return value.to_list()
    return [float(x) for x in value]


def _row_to_claim(row: Mapping[str, Any]) -> Claim:
    frame_raw = row.get("context_frame") or {}
    if (
        isinstance(frame_raw, dict)
        and set(frame_raw.keys()) == {"dimensions"}
        and isinstance(frame_raw["dimensions"], dict)
    ):
        context_frame = ContextFrame.model_validate(frame_raw)
    else:
        context_frame = ContextFrame(dimensions=dict(frame_raw))

    assertions = [Assertion.model_validate(item) for item in (row.get("assertions") or ())]
    return Claim(
        claim_id=row["claim_id"],
        rev=int(row["rev"]),
        slot_key=row["slot_key"],
        subject_uri=row["subject_uri"],
        predicate=row["predicate"],
        object_value=row.get("object_value"),
        object_entity_id=row.get("object_entity_id"),
        qualifiers=dict(row.get("qualifiers") or {}),
        surface_text=row.get("surface_text") or "",
        context_frame=context_frame,
        t_valid_start=row["t_valid_start"],
        t_valid_end=row.get("t_valid_end"),
        t_tx_start=row["t_tx_start"],
        t_tx_end=row.get("t_tx_end"),
        decay_half_life_days=row.get("decay_half_life_days"),
        status=ClaimStatus(row["status"]),
        jtms_label=row["jtms_label"],
        opinion=Opinion(
            b=float(row["opinion_b"]),
            d=float(row["opinion_d"]),
            u=float(row["opinion_u"]),
            a=float(row["opinion_a"]),
        ),
        authority_tier=AuthorityTier(row["authority_tier"]),
        primary_source_id=row["primary_source_id"],
        root_origin_ids=list(row.get("root_origin_ids") or []),
        embedding=_to_embedding_list(row.get("embedding")),
        decision_id=row.get("decision_id"),
        json_patch_from=row.get("json_patch_from"),
        locked=bool(row.get("locked", False)),
        is_grounded_premise=bool(row.get("is_grounded_premise", True)),
        assertions=assertions,
        schema_provisional=bool(row.get("schema_provisional", False)),
    )


def _row_to_entity(row: Mapping[str, Any], alias_rows: Sequence[Mapping[str, Any]]) -> Entity:
    aliases = [
        Alias(
            alias_id=a["alias_id"],
            entity_id=a["entity_id"],
            surface=a["surface"],
            normalized=a["normalized"],
            t_valid_start=a["t_valid_start"],
            t_valid_end=a.get("t_valid_end"),
            source_id=a.get("source_id"),
            confidence=float(a.get("confidence", 1.0)),
        )
        for a in alias_rows
    ]
    return Entity(
        entity_id=row["entity_id"],
        uri=row["uri"],
        canonical_name=row.get("canonical_name") or "",
        entity_type=row.get("entity_type") or "generic",
        aliases=aliases,
        merged_into=row.get("merged_into"),
        split_from=row.get("split_from"),
        status=row.get("status") or "ACTIVE",
        metadata=dict(row.get("metadata") or {}),
        created_at=row["created_at"],
    )


def _row_to_source(row: Mapping[str, Any]) -> Source:
    return Source(
        source_id=row["source_id"],
        name=row.get("name") or "",
        channel=row.get("channel") or "api",
        authority_tier=AuthorityTier(row["authority_tier"]),
        root_origin_id=row["root_origin_id"],
        trust_opinion=Opinion(
            b=float(row["trust_b"]),
            d=float(row["trust_d"]),
            u=float(row["trust_u"]),
            a=float(row["trust_a"]),
        ),
        alpha_reputation=float(row["alpha_reputation"]),
        beta_reputation=float(row["beta_reputation"]),
        accepted_count=int(row["accepted_count"]),
        rejected_count=int(row["rejected_count"]),
        is_quarantined=bool(row["is_quarantined"]),
        public_key_pem=row.get("public_key_pem"),
        metadata=dict(row.get("metadata") or {}),
    )


def _row_to_justification(row: Mapping[str, Any]) -> Justification:
    return Justification(
        just_id=row["just_id"],
        target_claim_id=row["target_claim_id"],
        in_claims=list(row.get("in_claims") or []),
        out_claims=list(row.get("out_claims") or []),
        rule_type=row.get("rule_type") or "DERIVED",
        propagation_weight=float(row.get("propagation_weight", 1.0)),
        is_grounded=bool(row.get("is_grounded", False)),
        created_at=row["created_at"],
    )


def _row_to_audit(row: Mapping[str, Any]) -> AuditEntry:
    return AuditEntry(
        entry_id=row["entry_id"],
        seq=int(row["seq"]),
        event_type=row["event_type"],
        actor_id=row.get("actor_id") or "system",
        claim_id=row.get("claim_id"),
        decision_id=row.get("decision_id"),
        episode_id=row.get("episode_id"),
        payload=dict(row.get("payload") or {}),
        payload_sha256=row["payload_sha256"],
        prev_entry_hash=row["prev_entry_hash"],
        entry_hash=row["entry_hash"],
        signature=row.get("signature"),
        created_at=row["created_at"],
    )


def _row_to_decision(row: Mapping[str, Any]) -> Decision:
    return Decision.model_validate(dict(row))


@dataclass
class OutboxFlushResult:
    """Summary counters emitted after draining pending graph_outbox rows."""

    applied: int = 0
    failed: int = 0

    def __getitem__(self, key: str) -> int:
        return int(getattr(self, key))


class PostgresStore:
    """PostgreSQL 18 bi-temporal epistemic repository with pgvector + transactional outbox."""

    def __init__(
        self,
        dsn: str | None = None,
        *,
        connect_timeout: int = 5,
        connect_fn: Callable[..., Any] | None = None,
    ) -> None:
        self.dsn = dsn or get_settings().postgres_dsn
        self.connect_timeout = connect_timeout
        self._connect_fn = connect_fn

    @contextmanager
    def connection(self, *, register_pgvector: bool = True) -> Iterator[Any]:
        """Yield a psycopg 3 connection configured with dict_row and optional pgvector codec."""
        if self._connect_fn is not None:
            conn = self._connect_fn(self.dsn)
        else:
            conn = psycopg.connect(
                self.dsn,
                row_factory=dict_row,
                connect_timeout=self.connect_timeout,
            )

        with conn:
            if register_pgvector and self._connect_fn is None:
                try:
                    register_vector(conn)
                except psycopg.ProgrammingError:
                    # Extension 'vector' may not exist yet before ensure_schema() runs.
                    conn.rollback()
            yield conn

    def ensure_schema(self) -> None:
        """Idempotently initialize extensions, bi-temporal tables, triggers, and indexes."""
        with self.connection(register_pgvector=False) as conn:
            with conn.transaction():
                conn.execute(SCHEMA_SQL)

    def enqueue_outbox(
        self,
        conn: Any,
        event_type: str,
        aggregate_id: str,
        payload: dict[str, Any],
    ) -> None:
        """Append an outbox event inside the caller's active PostgreSQL transaction."""
        conn.execute(
            """
            INSERT INTO graph_outbox (event_type, aggregate_id, payload)
            VALUES (%s, %s, %s)
            """,
            (event_type, aggregate_id, Jsonb(payload)),
        )

    def upsert_claim(
        self,
        claim: Claim,
        functional: bool = False,
        *,
        emit_outbox: bool = True,
    ) -> Claim:
        """Insert or update a claim, maintaining active_functional_claims & graph_outbox atomically."""
        stored = claim.model_copy(deep=True)
        valid_range = _to_range(stored.t_valid_start, stored.t_valid_end)
        tx_range = _to_range(stored.t_tx_start, stored.t_tx_end)
        assertions_json = [a.model_dump(mode="json") for a in stored.assertions]
        patch_json = Jsonb(stored.json_patch_from) if stored.json_patch_from is not None else None

        with self.connection() as conn:
            with conn.transaction():
                conn.execute(
                    """
                    INSERT INTO claims (
                        claim_id, rev, slot_key, subject_uri, predicate,
                        object_value, object_entity_id, qualifiers, surface_text,
                        context_hash, context_frame,
                        t_valid_start, t_valid_end, valid_period,
                        t_tx_start, t_tx_end, tx_period,
                        decay_half_life_days, status, jtms_label,
                        opinion_b, opinion_d, opinion_u, opinion_a,
                        authority_tier, primary_source_id, root_origin_ids,
                        embedding, decision_id, json_patch_from,
                        locked, is_grounded_premise, assertions, schema_provisional
                    ) VALUES (
                        %s, %s, %s, %s, %s,
                        %s, %s, %s, %s,
                        %s, %s,
                        %s, %s, %s,
                        %s, %s, %s,
                        %s, %s, %s,
                        %s, %s, %s, %s,
                        %s, %s, %s,
                        %s, %s, %s,
                        %s, %s, %s, %s
                    )
                    ON CONFLICT (claim_id) DO UPDATE SET
                        rev = EXCLUDED.rev,
                        slot_key = EXCLUDED.slot_key,
                        subject_uri = EXCLUDED.subject_uri,
                        predicate = EXCLUDED.predicate,
                        object_value = EXCLUDED.object_value,
                        object_entity_id = EXCLUDED.object_entity_id,
                        qualifiers = EXCLUDED.qualifiers,
                        surface_text = EXCLUDED.surface_text,
                        context_hash = EXCLUDED.context_hash,
                        context_frame = EXCLUDED.context_frame,
                        t_valid_start = EXCLUDED.t_valid_start,
                        t_valid_end = EXCLUDED.t_valid_end,
                        valid_period = EXCLUDED.valid_period,
                        t_tx_start = EXCLUDED.t_tx_start,
                        t_tx_end = EXCLUDED.t_tx_end,
                        tx_period = EXCLUDED.tx_period,
                        decay_half_life_days = EXCLUDED.decay_half_life_days,
                        status = EXCLUDED.status,
                        jtms_label = EXCLUDED.jtms_label,
                        opinion_b = EXCLUDED.opinion_b,
                        opinion_d = EXCLUDED.opinion_d,
                        opinion_u = EXCLUDED.opinion_u,
                        opinion_a = EXCLUDED.opinion_a,
                        authority_tier = EXCLUDED.authority_tier,
                        primary_source_id = EXCLUDED.primary_source_id,
                        root_origin_ids = EXCLUDED.root_origin_ids,
                        embedding = EXCLUDED.embedding,
                        decision_id = EXCLUDED.decision_id,
                        json_patch_from = EXCLUDED.json_patch_from,
                        locked = EXCLUDED.locked,
                        is_grounded_premise = EXCLUDED.is_grounded_premise,
                        assertions = EXCLUDED.assertions,
                        schema_provisional = EXCLUDED.schema_provisional
                    """,
                    (
                        stored.claim_id,
                        stored.rev,
                        stored.slot_key,
                        stored.subject_uri,
                        stored.predicate,
                        Jsonb(stored.object_value),
                        stored.object_entity_id,
                        Jsonb(stored.qualifiers),
                        stored.surface_text,
                        stored.context_frame.context_hash,
                        Jsonb(stored.context_frame.dimensions),
                        _to_utc(stored.t_valid_start),
                        _to_utc(stored.t_valid_end),
                        valid_range,
                        _to_utc(stored.t_tx_start),
                        _to_utc(stored.t_tx_end),
                        tx_range,
                        stored.decay_half_life_days,
                        stored.status.value,
                        stored.jtms_label,
                        stored.opinion.b,
                        stored.opinion.d,
                        stored.opinion.u,
                        stored.opinion.a,
                        stored.authority_tier.value,
                        stored.primary_source_id,
                        Jsonb(stored.root_origin_ids),
                        stored.embedding,
                        stored.decision_id,
                        patch_json,
                        stored.locked,
                        stored.is_grounded_premise,
                        Jsonb(assertions_json),
                        stored.schema_provisional,
                    ),
                )

                if functional and stored.status == ClaimStatus.ACTIVE and stored.t_tx_end is None:
                    try:
                        conn.execute(
                            """
                            INSERT INTO active_functional_claims (
                                claim_id, slot_key, subject_uri, predicate, context_hash, valid_period
                            ) VALUES (%s, %s, %s, %s, %s, %s)
                            ON CONFLICT (claim_id) DO UPDATE SET
                                slot_key = EXCLUDED.slot_key,
                                subject_uri = EXCLUDED.subject_uri,
                                predicate = EXCLUDED.predicate,
                                context_hash = EXCLUDED.context_hash,
                                valid_period = EXCLUDED.valid_period,
                                updated_at = NOW()
                            """,
                            (
                                stored.claim_id,
                                stored.slot_key,
                                stored.subject_uri,
                                stored.predicate,
                                stored.context_frame.context_hash,
                                valid_range,
                            ),
                        )
                    except (pg_errors.ExclusionViolation, pg_errors.UniqueViolation) as exc:
                        raise SlotOverlapError(
                            f"PostgreSQL WITHOUT OVERLAPS rejected active functional overlap on {stored.slot_key}"
                        ) from exc
                else:
                    conn.execute(
                        "DELETE FROM active_functional_claims WHERE claim_id = %s",
                        (stored.claim_id,),
                    )

                if emit_outbox:
                    self.enqueue_outbox(
                        conn,
                        "UPSERT_CLAIM",
                        stored.claim_id,
                        stored.model_dump(mode="json"),
                    )

        return stored

    def get_claim(self, claim_id: str) -> Claim | None:
        """Fetch a claim by claim_id."""
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM claims WHERE claim_id = %s",
                (claim_id,),
            ).fetchone()
            return _row_to_claim(row) if row is not None else None

    def all_claims(self) -> list[Claim]:
        """Return all stored claims ordered deterministically by transaction time."""
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM claims ORDER BY t_tx_start ASC, claim_id ASC"
            ).fetchall()
            return [_row_to_claim(r) for r in rows]

    def query_visible(
        self,
        t_valid: datetime | None = None,
        t_tx: datetime | None = None,
        frame: ContextFrame | None = None,
        statuses: Collection[ClaimStatus] | None = None,
    ) -> list[Claim]:
        """Execute bi-temporal range query in PostgreSQL and apply exact ATMS frame lattice."""
        clauses: list[str] = []
        params: list[Any] = []

        if t_valid is not None:
            clauses.append("valid_period @> %s::timestamptz")
            params.append(_to_utc(t_valid))

        if t_tx is None:
            clauses.append("upper_inf(tx_period)")
        else:
            clauses.append("tx_period @> %s::timestamptz")
            params.append(_to_utc(t_tx))

        if statuses is not None:
            status_vals = [s.value for s in statuses]
            if not status_vals:
                return []
            clauses.append("status = ANY(%s)")
            params.append(status_vals)
        else:
            clauses.append("status <> %s")
            params.append(ClaimStatus.REJECTED.value)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM claims {where_sql} ORDER BY t_tx_start ASC, claim_id ASC"

        with self.connection() as conn:
            rows = conn.execute(sql, params).fetchall()

        claims = [_row_to_claim(r) for r in rows]
        return [
            c
            for c in claims
            if claim_matches_visible(
                c,
                t_valid=t_valid,
                t_tx=t_tx,
                frame=frame,
                statuses=statuses,
            )
        ]

    def get_slot_claims(
        self,
        slot_key: str,
        include_superseded: bool = False,
    ) -> list[Claim]:
        """Return claims for a given slot_key, optionally including closed/superseded history."""
        if include_superseded:
            sql = "SELECT * FROM claims WHERE slot_key = %s ORDER BY t_tx_start ASC, claim_id ASC"
            params: tuple[Any, ...] = (slot_key,)
        else:
            sql = """
                SELECT * FROM claims
                WHERE slot_key = %s
                  AND upper_inf(tx_period)
                  AND status NOT IN (%s, %s, %s)
                ORDER BY t_tx_start ASC, claim_id ASC
            """
            params = (
                slot_key,
                ClaimStatus.SUPERSEDED.value,
                ClaimStatus.REJECTED.value,
                ClaimStatus.MODIFIED.value,
            )

        with self.connection() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [_row_to_claim(r) for r in rows]

    def upsert_entity(self, entity: Entity, *, emit_outbox: bool = True) -> Entity:
        """Upsert an entity and replace its time-windowed aliases atomically."""
        stored = entity.model_copy(deep=True)
        with self.connection() as conn:
            with conn.transaction():
                conn.execute(
                    """
                    INSERT INTO entities (
                        entity_id, uri, canonical_name, entity_type,
                        merged_into, split_from, status, metadata, created_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (entity_id) DO UPDATE SET
                        uri = EXCLUDED.uri,
                        canonical_name = EXCLUDED.canonical_name,
                        entity_type = EXCLUDED.entity_type,
                        merged_into = EXCLUDED.merged_into,
                        split_from = EXCLUDED.split_from,
                        status = EXCLUDED.status,
                        metadata = EXCLUDED.metadata
                    """,
                    (
                        stored.entity_id,
                        stored.uri,
                        stored.canonical_name,
                        stored.entity_type,
                        stored.merged_into,
                        stored.split_from,
                        stored.status,
                        Jsonb(stored.metadata),
                        _to_utc(stored.created_at),
                    ),
                )
                conn.execute("DELETE FROM entity_aliases WHERE entity_id = %s", (stored.entity_id,))
                for alias in stored.aliases:
                    norm = (alias.normalized or alias.surface).strip().lower()
                    conn.execute(
                        """
                        INSERT INTO entity_aliases (
                            alias_id, entity_id, surface, normalized,
                            t_valid_start, t_valid_end, valid_period, source_id, confidence
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (alias_id) DO UPDATE SET
                            entity_id = EXCLUDED.entity_id,
                            surface = EXCLUDED.surface,
                            normalized = EXCLUDED.normalized,
                            t_valid_start = EXCLUDED.t_valid_start,
                            t_valid_end = EXCLUDED.t_valid_end,
                            valid_period = EXCLUDED.valid_period,
                            source_id = EXCLUDED.source_id,
                            confidence = EXCLUDED.confidence
                        """,
                        (
                            alias.alias_id,
                            alias.entity_id or stored.entity_id,
                            alias.surface,
                            norm,
                            _to_utc(alias.t_valid_start),
                            _to_utc(alias.t_valid_end),
                            _to_range(alias.t_valid_start, alias.t_valid_end),
                            alias.source_id,
                            alias.confidence,
                        ),
                    )
                if emit_outbox:
                    self.enqueue_outbox(
                        conn,
                        "UPSERT_ENTITY",
                        stored.entity_id,
                        stored.model_dump(mode="json"),
                    )
        return stored

    def get_entity(self, entity_id: str) -> Entity | None:
        """Fetch an entity and its time-windowed aliases by entity_id."""
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM entities WHERE entity_id = %s",
                (entity_id,),
            ).fetchone()
            if row is None:
                return None
            alias_rows = conn.execute(
                "SELECT * FROM entity_aliases WHERE entity_id = %s ORDER BY alias_id ASC",
                (entity_id,),
            ).fetchall()
            return _row_to_entity(row, alias_rows)

    def all_entities(self) -> list[Entity]:
        """Return all stored entities with attached aliases."""
        with self.connection() as conn:
            ent_rows = conn.execute(
                "SELECT * FROM entities ORDER BY created_at ASC, entity_id ASC"
            ).fetchall()
            alias_rows = conn.execute(
                "SELECT * FROM entity_aliases ORDER BY alias_id ASC"
            ).fetchall()

        aliases_by_ent: dict[str, list[Mapping[str, Any]]] = {}
        for a in alias_rows:
            aliases_by_ent.setdefault(a["entity_id"], []).append(a)
        return [_row_to_entity(r, aliases_by_ent.get(r["entity_id"], ())) for r in ent_rows]

    def resolve_canonical_entity_id(
        self,
        entity_id_or_alias: str,
        at_time: datetime | None = None,
    ) -> str | None:
        """Resolve an entity ID, URI, alias surface, or canonical name across merge chains."""
        needle = entity_id_or_alias.strip()
        needle_norm = needle.lower()
        vt = _to_utc(at_time)

        with self.connection() as conn:
            row = conn.execute(
                "SELECT entity_id FROM entities WHERE entity_id = %s OR uri = %s LIMIT 1",
                (needle, needle),
            ).fetchone()
            start_id: str | None = row["entity_id"] if row is not None else None

            if start_id is None:
                if vt is not None:
                    alias_row = conn.execute(
                        """
                        SELECT entity_id FROM entity_aliases
                        WHERE normalized = %s AND valid_period @> %s::timestamptz
                        ORDER BY confidence DESC, alias_id ASC
                        LIMIT 1
                        """,
                        (needle_norm, vt),
                    ).fetchone()
                else:
                    alias_row = conn.execute(
                        """
                        SELECT entity_id FROM entity_aliases
                        WHERE normalized = %s
                        ORDER BY confidence DESC, alias_id ASC
                        LIMIT 1
                        """,
                        (needle_norm,),
                    ).fetchone()
                if alias_row is not None:
                    start_id = alias_row["entity_id"]

            if start_id is None:
                name_row = conn.execute(
                    "SELECT entity_id FROM entities WHERE LOWER(canonical_name) = %s LIMIT 1",
                    (needle_norm,),
                ).fetchone()
                if name_row is not None:
                    start_id = name_row["entity_id"]

            if start_id is None:
                return None

            curr = start_id
            visited: set[str] = set()
            while True:
                if curr in visited:
                    raise ValueError(f"Cycle detected in entity merge chain at {curr}")
                visited.add(curr)
                nxt_row = conn.execute(
                    "SELECT merged_into FROM entities WHERE entity_id = %s",
                    (curr,),
                ).fetchone()
                if nxt_row is None or not nxt_row["merged_into"]:
                    return curr
                curr = nxt_row["merged_into"]

    def upsert_source(self, source: Source) -> Source:
        """Insert or update a provenance source record."""
        stored = source.model_copy(deep=True)
        with self.connection() as conn:
            with conn.transaction():
                conn.execute(
                    """
                    INSERT INTO sources (
                        source_id, name, channel, authority_tier, root_origin_id,
                        trust_b, trust_d, trust_u, trust_a,
                        alpha_reputation, beta_reputation, accepted_count, rejected_count,
                        is_quarantined, public_key_pem, metadata
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (source_id) DO UPDATE SET
                        name = EXCLUDED.name,
                        channel = EXCLUDED.channel,
                        authority_tier = EXCLUDED.authority_tier,
                        root_origin_id = EXCLUDED.root_origin_id,
                        trust_b = EXCLUDED.trust_b,
                        trust_d = EXCLUDED.trust_d,
                        trust_u = EXCLUDED.trust_u,
                        trust_a = EXCLUDED.trust_a,
                        alpha_reputation = EXCLUDED.alpha_reputation,
                        beta_reputation = EXCLUDED.beta_reputation,
                        accepted_count = EXCLUDED.accepted_count,
                        rejected_count = EXCLUDED.rejected_count,
                        is_quarantined = EXCLUDED.is_quarantined,
                        public_key_pem = EXCLUDED.public_key_pem,
                        metadata = EXCLUDED.metadata
                    """,
                    (
                        stored.source_id,
                        stored.name,
                        stored.channel,
                        stored.authority_tier.value,
                        stored.root_origin_id,
                        stored.trust_opinion.b,
                        stored.trust_opinion.d,
                        stored.trust_opinion.u,
                        stored.trust_opinion.a,
                        stored.alpha_reputation,
                        stored.beta_reputation,
                        stored.accepted_count,
                        stored.rejected_count,
                        stored.is_quarantined,
                        stored.public_key_pem,
                        Jsonb(stored.metadata),
                    ),
                )
        return stored

    def get_source(self, source_id: str) -> Source | None:
        """Fetch a provenance source record by source_id."""
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM sources WHERE source_id = %s",
                (source_id,),
            ).fetchone()
            return _row_to_source(row) if row is not None else None

    def add_justification(
        self,
        justification: Justification,
        *,
        emit_outbox: bool = True,
    ) -> Justification:
        """Persist a JTMS justification clause and enqueue graph projection."""
        stored = justification.model_copy(deep=True)
        with self.connection() as conn:
            with conn.transaction():
                conn.execute(
                    """
                    INSERT INTO justifications (
                        just_id, target_claim_id, in_claims, out_claims,
                        rule_type, propagation_weight, is_grounded, created_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (just_id) DO UPDATE SET
                        target_claim_id = EXCLUDED.target_claim_id,
                        in_claims = EXCLUDED.in_claims,
                        out_claims = EXCLUDED.out_claims,
                        rule_type = EXCLUDED.rule_type,
                        propagation_weight = EXCLUDED.propagation_weight,
                        is_grounded = EXCLUDED.is_grounded
                    """,
                    (
                        stored.just_id,
                        stored.target_claim_id,
                        Jsonb(stored.in_claims),
                        Jsonb(stored.out_claims),
                        stored.rule_type,
                        stored.propagation_weight,
                        stored.is_grounded,
                        _to_utc(stored.created_at),
                    ),
                )
                if emit_outbox:
                    self.enqueue_outbox(
                        conn,
                        "ADD_JUSTIFICATION",
                        stored.just_id,
                        stored.model_dump(mode="json"),
                    )
        return stored

    def get_justifications_for(self, target_claim_id: str) -> list[Justification]:
        """Return all justifications targeting target_claim_id."""
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM justifications WHERE target_claim_id = %s ORDER BY created_at ASC, just_id ASC",
                (target_claim_id,),
            ).fetchall()
            return [_row_to_justification(r) for r in rows]

    def all_justifications(self) -> list[Justification]:
        """Return all JTMS justifications ordered by creation time."""
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM justifications ORDER BY created_at ASC, just_id ASC"
            ).fetchall()
            return [_row_to_justification(r) for r in rows]

    def add_edge(
        self,
        src_id: str,
        edge_type: str,
        dst_id: str,
        properties: dict[str, Any] | None = None,
        *,
        emit_outbox: bool = True,
        **extra_props: Any,
    ) -> GraphEdge:
        """Upsert a typed epistemic edge and enqueue graph_outbox event atomically."""
        merged_props = copy.deepcopy(dict(properties or {}))
        merged_props.update(copy.deepcopy(extra_props))
        clean_type = edge_type.strip().upper()
        with self.connection() as conn:
            with conn.transaction():
                row = conn.execute(
                    """
                    INSERT INTO epistemic_edges (src_id, edge_type, dst_id, properties)
                    VALUES (%s, %s, %s, %s)
                    ON CONFLICT (src_id, edge_type, dst_id) DO UPDATE SET
                        properties = epistemic_edges.properties || EXCLUDED.properties
                    RETURNING src_id, edge_type, dst_id, properties, created_at
                    """,
                    (src_id, clean_type, dst_id, Jsonb(merged_props)),
                ).fetchone()
                edge = GraphEdge(
                    src_id=row["src_id"],
                    edge_type=row["edge_type"],
                    dst_id=row["dst_id"],
                    properties=dict(row.get("properties") or {}),
                    created_at=row["created_at"],
                )
                if emit_outbox:
                    self.enqueue_outbox(
                        conn,
                        "ADD_EDGE",
                        f"{src_id}:{clean_type}:{dst_id}",
                        {
                            "src_id": edge.src_id,
                            "edge_type": edge.edge_type,
                            "dst_id": edge.dst_id,
                            "properties": edge.properties,
                        },
                    )
        return edge

    def get_edges(
        self,
        node_id: str | None = None,
        edge_type: str | None = None,
        *,
        src_id: str | None = None,
        dst_id: str | None = None,
        direction: Literal["out", "in", "both"] = "both",
    ) -> list[GraphEdge]:
        """Fetch typed edges filtered by node, direction, or edge_type."""
        clauses: list[str] = []
        params: list[Any] = []
        if edge_type:
            clauses.append("edge_type = %s")
            params.append(edge_type.strip().upper())
        if src_id is not None:
            clauses.append("src_id = %s")
            params.append(src_id)
        if dst_id is not None:
            clauses.append("dst_id = %s")
            params.append(dst_id)
        if node_id is not None:
            if direction == "out":
                clauses.append("src_id = %s")
                params.append(node_id)
            elif direction == "in":
                clauses.append("dst_id = %s")
                params.append(node_id)
            else:
                clauses.append("(src_id = %s OR dst_id = %s)")
                params.extend([node_id, node_id])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT src_id, edge_type, dst_id, properties, created_at FROM epistemic_edges {where_sql} ORDER BY edge_id ASC"
        with self.connection() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [
                GraphEdge(
                    src_id=r["src_id"],
                    edge_type=r["edge_type"],
                    dst_id=r["dst_id"],
                    properties=dict(r.get("properties") or {}),
                    created_at=r["created_at"],
                )
                for r in rows
            ]

    def append_audit(self, entry: AuditEntry) -> AuditEntry:
        """Append an immutable entry to epistemic_audit_ledger."""
        with self.connection() as conn:
            with conn.transaction():
                dup = conn.execute(
                    "SELECT 1 FROM epistemic_audit_ledger WHERE entry_id = %s",
                    (entry.entry_id,),
                ).fetchone()
                if dup is not None:
                    raise ValueError(f"Audit ledger is append-only; duplicate entry_id: {entry.entry_id}")

                tail = conn.execute(
                    "SELECT seq, entry_hash FROM epistemic_audit_ledger ORDER BY seq DESC LIMIT 1"
                ).fetchone()

                if entry.entry_hash:
                    prepared = entry.model_copy(deep=True)
                else:
                    seq = (int(tail["seq"]) + 1) if tail is not None else 0
                    prev_hash = str(tail["entry_hash"]) if tail is not None else GENESIS_HASH
                    payload_copy = copy.deepcopy(dict(entry.payload))
                    payload_sha256 = entry.payload_sha256 or sha256_hex(canonical_json(payload_copy))
                    entry_hash = compute_entry_hash(
                        prev_entry_hash=prev_hash,
                        payload_sha256=payload_sha256,
                        seq=seq,
                        event_type=entry.event_type,
                        actor_id=entry.actor_id,
                        claim_id=entry.claim_id,
                        decision_id=entry.decision_id,
                        episode_id=entry.episode_id,
                    )
                    prepared = entry.model_copy(
                        deep=True,
                        update={
                            "seq": seq,
                            "payload": payload_copy,
                            "payload_sha256": payload_sha256,
                            "prev_entry_hash": prev_hash,
                            "entry_hash": entry_hash,
                        },
                    )

                conn.execute(
                    """
                    INSERT INTO epistemic_audit_ledger (
                        entry_id, seq, event_type, actor_id, claim_id, decision_id,
                        episode_id, payload, payload_sha256, prev_entry_hash,
                        entry_hash, signature, created_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        prepared.entry_id,
                        prepared.seq,
                        prepared.event_type,
                        prepared.actor_id,
                        prepared.claim_id,
                        prepared.decision_id,
                        prepared.episode_id,
                        Jsonb(prepared.payload),
                        prepared.payload_sha256,
                        prepared.prev_entry_hash,
                        prepared.entry_hash,
                        prepared.signature,
                        _to_utc(prepared.created_at),
                    ),
                )
        return prepared

    def all_audit_entries(self) -> list[AuditEntry]:
        """Return all audit entries ordered monotonically by seq."""
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM epistemic_audit_ledger ORDER BY seq ASC"
            ).fetchall()
            return [_row_to_audit(r) for r in rows]

    def save_decision(self, decision: Decision) -> Decision:
        """Persist an adjudication Decision record."""
        stored = decision.model_copy(deep=True)
        with self.connection() as conn:
            with conn.transaction():
                conn.execute(
                    """
                    INSERT INTO decisions (
                        decision_id, episode_id, incoming_claim_id, target_claim_ids,
                        action, relation_label, margin, incoming_score, incumbent_score,
                        scorecard, rationale, json_patch, affected_claim_ids,
                        classifier_tier, created_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (decision_id) DO UPDATE SET
                        action = EXCLUDED.action,
                        relation_label = EXCLUDED.relation_label,
                        margin = EXCLUDED.margin,
                        scorecard = EXCLUDED.scorecard,
                        rationale = EXCLUDED.rationale,
                        affected_claim_ids = EXCLUDED.affected_claim_ids
                    """,
                    (
                        stored.decision_id,
                        stored.episode_id,
                        stored.incoming_claim_id,
                        Jsonb(stored.target_claim_ids),
                        stored.action.value,
                        stored.relation_label.value,
                        stored.margin,
                        stored.incoming_score,
                        stored.incumbent_score,
                        Jsonb(stored.scorecard),
                        stored.rationale,
                        Jsonb(stored.json_patch) if stored.json_patch is not None else None,
                        Jsonb(stored.affected_claim_ids),
                        stored.classifier_tier,
                        _to_utc(stored.created_at),
                    ),
                )
        return stored

    def all_decisions(self) -> list[Decision]:
        """Return all persisted Decision records ordered by creation timestamp."""
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM decisions ORDER BY created_at ASC, decision_id ASC"
            ).fetchall()
            return [_row_to_decision(r) for r in rows]

    def pending_outbox(self, *, limit: int = 100) -> list[dict[str, Any]]:
        """List currently pending graph_outbox records."""
        with self.connection() as conn:
            rows = conn.execute(
                """
                SELECT outbox_id, event_type, aggregate_id, payload, status, attempts, last_error, created_at
                FROM graph_outbox
                WHERE status = 'PENDING'
                ORDER BY outbox_id ASC
                LIMIT %s
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def flush_outbox(
        self,
        projector: Callable[[str, str, dict[str, Any]], None],
        *,
        limit: int = 100,
    ) -> OutboxFlushResult:
        """Project pending graph_outbox events using projector and mark APPLIED on success."""
        result = OutboxFlushResult()
        with self.connection() as conn:
            with conn.transaction():
                rows = conn.execute(
                    """
                    SELECT outbox_id, event_type, aggregate_id, payload
                    FROM graph_outbox
                    WHERE status = 'PENDING'
                    ORDER BY outbox_id ASC
                    LIMIT %s
                    FOR UPDATE SKIP LOCKED
                    """,
                    (limit,),
                ).fetchall()
                for row in rows:
                    try:
                        projector(row["event_type"], row["aggregate_id"], dict(row["payload"] or {}))
                    except Exception as exc:  # noqa: BLE001
                        conn.execute(
                            """
                            UPDATE graph_outbox
                            SET attempts = attempts + 1, last_error = %s
                            WHERE outbox_id = %s
                            """,
                            (str(exc)[:1000], row["outbox_id"]),
                        )
                        result.failed += 1
                    else:
                        conn.execute(
                            """
                            UPDATE graph_outbox
                            SET status = 'APPLIED', applied_at = NOW(), last_error = NULL
                            WHERE outbox_id = %s
                            """,
                            (row["outbox_id"],),
                        )
                        result.applied += 1
        return result

    def clear_or_snapshot(
        self,
        action: Literal["snapshot", "clear", "restore"] = "snapshot",
        *,
        clear: bool | None = None,
        snapshot: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Export a consistent snapshot of PostgreSQL state; refuse clearing append-only ledger."""
        if clear is True or action == "clear":
            raise PermissionError(
                "epistemic_audit_ledger is immutable; destructive clear is prohibited in PostgresStore"
            )
        if snapshot is not None or action == "restore":
            raise PermissionError(
                "epistemic_audit_ledger is immutable; destructive restore is prohibited in PostgresStore"
            )
        return {
            "claims": self.all_claims(),
            "entities": self.all_entities(),
            "justifications": self.all_justifications(),
            "edges": self.get_edges(),
            "audit_entries": self.all_audit_entries(),
            "decisions": self.all_decisions(),
        }
