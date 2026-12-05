"""Storage protocol, thread-safe InMemoryStore, and PolyglotStore outbox coordinator."""

from __future__ import annotations

import copy
import threading
from collections.abc import Collection, Sequence
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from memorymesh.chronos.intervals import TimeInterval, intervals_overlap
from memorymesh.domain.models import (
    AuditEntry,
    Claim,
    ClaimStatus,
    ContextFrame,
    Decision,
    Entity,
    Justification,
    Source,
)
from memorymesh.frames.lattice import frames_overlap
from memorymesh.provenance.ledger import (
    GENESIS_HASH,
    canonical_json,
    compute_entry_hash,
    sha256_hex,
)

if TYPE_CHECKING:
    from memorymesh.config import Settings
    from memorymesh.storage.falkordb_store import FalkorDBStore
    from memorymesh.storage.postgres import PostgresStore

__all__ = [
    "GraphEdge",
    "InMemoryStore",
    "MemoryStoreProtocol",
    "PolyglotStore",
    "SlotOverlapError",
    "claim_matches_visible",
    "prepare_audit_entry",
]

_DEFAULT_HIDDEN_STATUSES = frozenset({ClaimStatus.REJECTED})
_CLOSED_HISTORY_STATUSES = frozenset({ClaimStatus.SUPERSEDED, ClaimStatus.MODIFIED})


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _to_utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


class SlotOverlapError(ValueError):
    """Raised when an active functional claim overlaps an existing active slot interval."""


class GraphEdge(BaseModel):
    """Typed directed epistemic edge stored in memory, PostgreSQL, or FalkorDB."""

    src_id: str
    edge_type: str
    dst_id: str
    properties: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=_utc_now)


def claim_matches_visible(
    claim: Claim,
    *,
    t_valid: datetime | None = None,
    t_tx: datetime | None = None,
    frame: ContextFrame | None = None,
    statuses: Collection[ClaimStatus] | None = None,
) -> bool:
    """Evaluate bi-temporal, status-gate, and context-frame visibility for a claim."""
    vt = _to_utc(t_valid)
    tt = _to_utc(t_tx)

    if vt is not None:
        v_start = _to_utc(claim.t_valid_start)
        v_end = _to_utc(claim.t_valid_end)
        assert v_start is not None
        if vt < v_start or (v_end is not None and vt >= v_end):
            return False

    tx_start = _to_utc(claim.t_tx_start)
    tx_end = _to_utc(claim.t_tx_end)
    assert tx_start is not None
    if tt is None:
        if tx_end is not None:
            return False
    else:
        if tt < tx_start or (tx_end is not None and tt >= tx_end):
            return False

    if statuses is not None:
        allowed = statuses if isinstance(statuses, (set, frozenset)) else set(statuses)
        if claim.status not in allowed:
            return False
    else:
        if claim.status in _DEFAULT_HIDDEN_STATUSES:
            return False
        if claim.status in _CLOSED_HISTORY_STATUSES:
            # Closed historical versions are visible only when auditing at t_tx < t_tx_end.
            if tt is None or tx_end is None:
                return False

    if frame is not None and not frames_overlap(claim.context_frame, frame):
        return False

    return True


def prepare_audit_entry(
    entry: AuditEntry,
    existing_entries: Sequence[AuditEntry],
) -> AuditEntry:
    """Validate append-only constraints and populate SHA-256 chain hashes when blank."""
    if any(existing.entry_id == entry.entry_id for existing in existing_entries):
        raise ValueError(f"Audit ledger is append-only; duplicate entry_id: {entry.entry_id}")

    if entry.entry_hash:
        if any(existing.seq == entry.seq for existing in existing_entries):
            raise ValueError(f"Audit ledger sequence collision at seq={entry.seq}")
        return entry.model_copy(deep=True)

    seq = (existing_entries[-1].seq + 1) if existing_entries else 0
    prev_hash = existing_entries[-1].entry_hash if existing_entries else GENESIS_HASH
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
    return entry.model_copy(
        deep=True,
        update={
            "seq": seq,
            "payload": payload_copy,
            "payload_sha256": payload_sha256,
            "prev_entry_hash": prev_hash,
            "entry_hash": entry_hash,
        },
    )


@runtime_checkable
class MemoryStoreProtocol(Protocol):
    """Unified repository contract satisfied by InMemoryStore and PolyglotStore."""

    def upsert_claim(self, claim: Claim, functional: bool = False) -> Claim: ...

    def get_claim(self, claim_id: str) -> Claim | None: ...

    def all_claims(self) -> list[Claim]: ...

    def query_visible(
        self,
        t_valid: datetime | None = None,
        t_tx: datetime | None = None,
        frame: ContextFrame | None = None,
        statuses: Collection[ClaimStatus] | None = None,
    ) -> list[Claim]: ...

    def get_slot_claims(
        self,
        slot_key: str,
        include_superseded: bool = False,
    ) -> list[Claim]: ...

    def upsert_entity(self, entity: Entity) -> Entity: ...

    def get_entity(self, entity_id: str) -> Entity | None: ...

    def all_entities(self) -> list[Entity]: ...

    def resolve_canonical_entity_id(
        self,
        entity_id_or_alias: str,
        at_time: datetime | None = None,
    ) -> str | None: ...

    def upsert_source(self, source: Source) -> Source: ...

    def get_source(self, source_id: str) -> Source | None: ...

    def add_justification(self, justification: Justification) -> Justification: ...

    def get_justifications_for(self, target_claim_id: str) -> list[Justification]: ...

    def all_justifications(self) -> list[Justification]: ...

    def add_edge(
        self,
        src_id: str,
        edge_type: str,
        dst_id: str,
        properties: dict[str, Any] | None = None,
        **extra_props: Any,
    ) -> GraphEdge: ...

    def get_edges(
        self,
        node_id: str | None = None,
        edge_type: str | None = None,
        *,
        src_id: str | None = None,
        dst_id: str | None = None,
        direction: Literal["out", "in", "both"] = "both",
    ) -> list[GraphEdge]: ...

    def append_audit(self, entry: AuditEntry) -> AuditEntry: ...

    def all_audit_entries(self) -> list[AuditEntry]: ...

    def save_decision(self, decision: Decision) -> Decision: ...

    def all_decisions(self) -> list[Decision]: ...

    def clear_or_snapshot(
        self,
        action: Literal["snapshot", "clear", "restore"] = "snapshot",
        *,
        clear: bool | None = None,
        snapshot: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None: ...


class InMemoryStore:
    """Thread-safe in-memory repository implementing MemoryStoreProtocol."""

    def __init__(self, *, enforce_functional_slots: bool = False) -> None:
        self._lock = threading.RLock()
        self._enforce_functional_slots = enforce_functional_slots
        self._claims: dict[str, Claim] = {}
        self._slot_index: dict[str, list[str]] = {}
        self._functional_claim_ids: set[str] = set()
        self._entities: dict[str, Entity] = {}
        self._sources: dict[str, Source] = {}
        self._justifications: dict[str, Justification] = {}
        self._just_by_target: dict[str, list[str]] = {}
        self._edges: dict[tuple[str, str, str], GraphEdge] = {}
        self._audit_entries: list[AuditEntry] = []
        self._decisions: dict[str, Decision] = {}

    def _is_active_open_tx(self, claim: Claim) -> bool:
        return claim.status == ClaimStatus.ACTIVE and claim.t_tx_end is None

    def _check_functional_overlap(self, claim: Claim, is_functional: bool) -> None:
        if not self._is_active_open_tx(claim):
            return
        candidate_interval = TimeInterval(claim.t_valid_start, claim.t_valid_end)
        for existing_id in self._slot_index.get(claim.slot_key, ()):
            if existing_id == claim.claim_id:
                continue
            existing = self._claims.get(existing_id)
            if existing is None or not self._is_active_open_tx(existing):
                continue
            if not (is_functional or existing_id in self._functional_claim_ids):
                continue
            existing_interval = TimeInterval(existing.t_valid_start, existing.t_valid_end)
            if intervals_overlap(candidate_interval, existing_interval):
                raise SlotOverlapError(
                    f"Active functional slot overlap on slot_key={claim.slot_key} "
                    f"between incoming={claim.claim_id} and existing={existing.claim_id}"
                )

    def upsert_claim(self, claim: Claim, functional: bool = False) -> Claim:
        """Insert or update a claim, enforcing functional slot overlap checks when applicable."""
        is_functional = functional or self._enforce_functional_slots
        with self._lock:
            self._check_functional_overlap(claim, is_functional)
            stored = claim.model_copy(deep=True)
            previous = self._claims.get(stored.claim_id)
            if previous is not None and previous.slot_key != stored.slot_key:
                prev_ids = self._slot_index.get(previous.slot_key, [])
                if stored.claim_id in prev_ids:
                    prev_ids.remove(stored.claim_id)

            self._claims[stored.claim_id] = stored
            slot_ids = self._slot_index.setdefault(stored.slot_key, [])
            if stored.claim_id not in slot_ids:
                slot_ids.append(stored.claim_id)

            if self._is_active_open_tx(stored) and is_functional:
                self._functional_claim_ids.add(stored.claim_id)
            elif not self._is_active_open_tx(stored):
                self._functional_claim_ids.discard(stored.claim_id)

            return stored.model_copy(deep=True)

    def get_claim(self, claim_id: str) -> Claim | None:
        """Fetch a claim by ID or return None."""
        with self._lock:
            claim = self._claims.get(claim_id)
            return claim.model_copy(deep=True) if claim is not None else None

    def all_claims(self) -> list[Claim]:
        """Return deep copies of all stored claims in insertion order."""
        with self._lock:
            return [claim.model_copy(deep=True) for claim in self._claims.values()]

    def query_visible(
        self,
        t_valid: datetime | None = None,
        t_tx: datetime | None = None,
        frame: ContextFrame | None = None,
        statuses: Collection[ClaimStatus] | None = None,
    ) -> list[Claim]:
        """Return claims visible at the given bi-temporal coordinate and context frame."""
        with self._lock:
            return [
                claim.model_copy(deep=True)
                for claim in self._claims.values()
                if claim_matches_visible(
                    claim,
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
        """Return claims belonging to a deterministic slot_key."""
        with self._lock:
            results: list[Claim] = []
            for claim_id in self._slot_index.get(slot_key, ()):
                claim = self._claims.get(claim_id)
                if claim is None:
                    continue
                if not include_superseded and (
                    claim.status in _DEFAULT_HIDDEN_STATUSES
                    or claim.status in _CLOSED_HISTORY_STATUSES
                    or claim.t_tx_end is not None
                ):
                    continue
                results.append(claim.model_copy(deep=True))
            return results

    def upsert_entity(self, entity: Entity) -> Entity:
        """Insert or update an entity record with its time-windowed aliases."""
        with self._lock:
            stored = entity.model_copy(deep=True)
            self._entities[stored.entity_id] = stored
            return stored.model_copy(deep=True)

    def get_entity(self, entity_id: str) -> Entity | None:
        """Fetch an entity record directly by entity_id."""
        with self._lock:
            entity = self._entities.get(entity_id)
            return entity.model_copy(deep=True) if entity is not None else None

    def all_entities(self) -> list[Entity]:
        """Return deep copies of all entities."""
        with self._lock:
            return [entity.model_copy(deep=True) for entity in self._entities.values()]

    def _follow_merge_chain(self, start_entity_id: str) -> str:
        curr = start_entity_id
        visited: set[str] = set()
        while curr in self._entities:
            if curr in visited:
                raise ValueError(f"Cycle detected in entity merge chain at {curr}")
            visited.add(curr)
            target = self._entities[curr].merged_into
            if not target:
                return curr
            curr = target
        return curr

    def resolve_canonical_entity_id(
        self,
        entity_id_or_alias: str,
        at_time: datetime | None = None,
    ) -> str | None:
        """Resolve an entity ID, URI, alias surface, or canonical name across merge chains."""
        vt = _to_utc(at_time)
        needle = entity_id_or_alias.strip()
        needle_norm = needle.lower()

        with self._lock:
            if needle in self._entities:
                return self._follow_merge_chain(needle)

            for entity in self._entities.values():
                if entity.uri == needle:
                    return self._follow_merge_chain(entity.entity_id)

            best_alias_match: tuple[float, str] | None = None
            for entity in self._entities.values():
                for alias in entity.aliases:
                    alias_norm = (alias.normalized or alias.surface).strip().lower()
                    if alias_norm != needle_norm:
                        continue
                    if vt is not None:
                        a_start = _to_utc(alias.t_valid_start)
                        a_end = _to_utc(alias.t_valid_end)
                        assert a_start is not None
                        if vt < a_start or (a_end is not None and vt >= a_end):
                            continue
                    target_id = alias.entity_id or entity.entity_id
                    if best_alias_match is None or alias.confidence > best_alias_match[0]:
                        best_alias_match = (alias.confidence, target_id)

            if best_alias_match is not None:
                return self._follow_merge_chain(best_alias_match[1])

            for entity in self._entities.values():
                if entity.canonical_name.strip().lower() == needle_norm:
                    return self._follow_merge_chain(entity.entity_id)

            return None

    def upsert_source(self, source: Source) -> Source:
        """Insert or update a provenance source record."""
        with self._lock:
            stored = source.model_copy(deep=True)
            self._sources[stored.source_id] = stored
            return stored.model_copy(deep=True)

    def get_source(self, source_id: str) -> Source | None:
        """Fetch a provenance source record by ID."""
        with self._lock:
            source = self._sources.get(source_id)
            return source.model_copy(deep=True) if source is not None else None

    def add_justification(self, justification: Justification) -> Justification:
        """Insert or update a JTMS justification clause."""
        with self._lock:
            stored = justification.model_copy(deep=True)
            previous = self._justifications.get(stored.just_id)
            if previous is not None and previous.target_claim_id != stored.target_claim_id:
                prev_list = self._just_by_target.get(previous.target_claim_id, [])
                if stored.just_id in prev_list:
                    prev_list.remove(stored.just_id)

            self._justifications[stored.just_id] = stored
            target_list = self._just_by_target.setdefault(stored.target_claim_id, [])
            if stored.just_id not in target_list:
                target_list.append(stored.just_id)
            return stored.model_copy(deep=True)

    def get_justifications_for(self, target_claim_id: str) -> list[Justification]:
        """Return all JTMS justification clauses targeting target_claim_id."""
        with self._lock:
            return [
                self._justifications[jid].model_copy(deep=True)
                for jid in self._just_by_target.get(target_claim_id, ())
                if jid in self._justifications
            ]

    def all_justifications(self) -> list[Justification]:
        """Return deep copies of all stored JTMS justifications."""
        with self._lock:
            return [j.model_copy(deep=True) for j in self._justifications.values()]

    def add_edge(
        self,
        src_id: str,
        edge_type: str,
        dst_id: str,
        properties: dict[str, Any] | None = None,
        **extra_props: Any,
    ) -> GraphEdge:
        """Insert or merge properties on a typed directed graph edge."""
        merged_props = copy.deepcopy(dict(properties or {}))
        merged_props.update(copy.deepcopy(extra_props))
        clean_type = edge_type.strip().upper()
        key = (src_id, clean_type, dst_id)
        with self._lock:
            existing = self._edges.get(key)
            if existing is not None:
                updated_props = copy.deepcopy(existing.properties)
                updated_props.update(merged_props)
                edge = existing.model_copy(deep=True, update={"properties": updated_props})
            else:
                edge = GraphEdge(
                    src_id=src_id,
                    edge_type=clean_type,
                    dst_id=dst_id,
                    properties=merged_props,
                )
            self._edges[key] = edge
            return edge.model_copy(deep=True)

    def get_edges(
        self,
        node_id: str | None = None,
        edge_type: str | None = None,
        *,
        src_id: str | None = None,
        dst_id: str | None = None,
        direction: Literal["out", "in", "both"] = "both",
    ) -> list[GraphEdge]:
        """Query typed graph edges filtered by endpoint node, direction, or edge_type."""
        norm_type = edge_type.strip().upper() if edge_type else None
        with self._lock:
            matched: list[GraphEdge] = []
            for edge in self._edges.values():
                if norm_type is not None and edge.edge_type != norm_type:
                    continue
                if src_id is not None and edge.src_id != src_id:
                    continue
                if dst_id is not None and edge.dst_id != dst_id:
                    continue
                if node_id is not None:
                    if direction == "out" and edge.src_id != node_id:
                        continue
                    if direction == "in" and edge.dst_id != node_id:
                        continue
                    if direction == "both" and edge.src_id != node_id and edge.dst_id != node_id:
                        continue
                matched.append(edge.model_copy(deep=True))
            return matched

    def append_audit(self, entry: AuditEntry) -> AuditEntry:
        """Append an immutable entry to the SHA-256 hash-chained audit log."""
        with self._lock:
            prepared = prepare_audit_entry(entry, self._audit_entries)
            self._audit_entries.append(prepared)
            return prepared.model_copy(deep=True)

    def all_audit_entries(self) -> list[AuditEntry]:
        """Return all audit entries in append order."""
        with self._lock:
            return [entry.model_copy(deep=True) for entry in self._audit_entries]

    def save_decision(self, decision: Decision) -> Decision:
        """Persist an adjudication Decision record."""
        with self._lock:
            stored = decision.model_copy(deep=True)
            self._decisions[stored.decision_id] = stored
            return stored.model_copy(deep=True)

    def all_decisions(self) -> list[Decision]:
        """Return all saved Decision records in insertion order."""
        with self._lock:
            return [decision.model_copy(deep=True) for decision in self._decisions.values()]

    def snapshot(self) -> dict[str, Any]:
        """Return a deep-copied snapshot dictionary of the entire repository state."""
        with self._lock:
            return {
                "claims": [c.model_copy(deep=True) for c in self._claims.values()],
                "functional_claim_ids": set(self._functional_claim_ids),
                "entities": [e.model_copy(deep=True) for e in self._entities.values()],
                "sources": [s.model_copy(deep=True) for s in self._sources.values()],
                "justifications": [j.model_copy(deep=True) for j in self._justifications.values()],
                "edges": [edge.model_copy(deep=True) for edge in self._edges.values()],
                "audit_entries": [a.model_copy(deep=True) for a in self._audit_entries],
                "decisions": [d.model_copy(deep=True) for d in self._decisions.values()],
            }

    def restore(self, snapshot: dict[str, Any]) -> None:
        """Atomically restore repository state from a snapshot dictionary."""
        with self._lock:
            self.clear()
            for claim in snapshot.get("claims", ()):
                c = claim.model_copy(deep=True)
                self._claims[c.claim_id] = c
                self._slot_index.setdefault(c.slot_key, []).append(c.claim_id)
            self._functional_claim_ids = set(snapshot.get("functional_claim_ids", ()))
            for entity in snapshot.get("entities", ()):
                e = entity.model_copy(deep=True)
                self._entities[e.entity_id] = e
            for source in snapshot.get("sources", ()):
                s = source.model_copy(deep=True)
                self._sources[s.source_id] = s
            for just in snapshot.get("justifications", ()):
                j = just.model_copy(deep=True)
                self._justifications[j.just_id] = j
                self._just_by_target.setdefault(j.target_claim_id, []).append(j.just_id)
            for edge in snapshot.get("edges", ()):
                ed = edge.model_copy(deep=True)
                self._edges[(ed.src_id, ed.edge_type, ed.dst_id)] = ed
            self._audit_entries = [a.model_copy(deep=True) for a in snapshot.get("audit_entries", ())]
            for dec in snapshot.get("decisions", ()):
                d = dec.model_copy(deep=True)
                self._decisions[d.decision_id] = d

    def clear(self) -> None:
        """Reset all in-memory repository collections."""
        with self._lock:
            self._claims.clear()
            self._slot_index.clear()
            self._functional_claim_ids.clear()
            self._entities.clear()
            self._sources.clear()
            self._justifications.clear()
            self._just_by_target.clear()
            self._edges.clear()
            self._audit_entries.clear()
            self._decisions.clear()

    def clone(self) -> InMemoryStore:
        """Create an isolated deep-copied InMemoryStore instance for shadow simulations."""
        cloned = InMemoryStore(enforce_functional_slots=self._enforce_functional_slots)
        cloned.restore(self.snapshot())
        return cloned

    def clear_or_snapshot(
        self,
        action: Literal["snapshot", "clear", "restore"] = "snapshot",
        *,
        clear: bool | None = None,
        snapshot: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Snapshot, clear, or restore the store cleanly under a single thread-safe API."""
        if clear is True or action == "clear":
            self.clear()
            return None
        if snapshot is not None or action == "restore":
            if snapshot is None:
                raise ValueError("snapshot argument is required when action='restore'")
            self.restore(snapshot)
            return None
        return self.snapshot()


class PolyglotStore:
    """PostgreSQL 18 + FalkorDB coordinator using PostgreSQL ACID transactional outbox."""

    def __init__(self, postgres: PostgresStore, falkordb: FalkorDBStore) -> None:
        self.postgres = postgres
        self.falkordb = falkordb
        self.last_outbox_error: str | None = None

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> PolyglotStore:
        """Construct a PolyglotStore wired from Settings configuration."""
        from memorymesh.config import get_settings
        from memorymesh.storage.falkordb_store import FalkorDBStore
        from memorymesh.storage.postgres import PostgresStore

        cfg = settings or get_settings()
        pg = PostgresStore(dsn=cfg.postgres_dsn)
        fdb = FalkorDBStore(
            host=cfg.falkordb_host,
            port=cfg.falkordb_port,
            graph_name=cfg.falkordb_graph,
        )
        return cls(postgres=pg, falkordb=fdb)

    def ensure_ready(self) -> None:
        """Initialize PostgreSQL DDL and reconcile any pending graph outbox backlog."""
        self.postgres.ensure_schema()
        self._try_sync_outbox()

    def reconcile_outbox(self, *, limit: int = 100) -> Any:
        """Project pending PostgreSQL outbox events into FalkorDB."""
        return self.postgres.flush_outbox(self.falkordb.apply_outbox_event, limit=limit)

    def _try_sync_outbox(self, *, limit: int = 100) -> None:
        """Best-effort synchronous projection after PostgreSQL commit; keeps PENDING on outage."""
        try:
            self.reconcile_outbox(limit=limit)
            self.last_outbox_error = None
        except Exception as exc:  # noqa: BLE001
            self.last_outbox_error = str(exc)

    def upsert_claim(self, claim: Claim, functional: bool = False) -> Claim:
        """Commit claim + outbox atomically in PostgreSQL, then sync to FalkorDB."""
        saved = self.postgres.upsert_claim(claim, functional=functional, emit_outbox=True)
        self._try_sync_outbox()
        return saved

    def get_claim(self, claim_id: str) -> Claim | None:
        return self.postgres.get_claim(claim_id)

    def all_claims(self) -> list[Claim]:
        return self.postgres.all_claims()

    def query_visible(
        self,
        t_valid: datetime | None = None,
        t_tx: datetime | None = None,
        frame: ContextFrame | None = None,
        statuses: Collection[ClaimStatus] | None = None,
    ) -> list[Claim]:
        return self.postgres.query_visible(
            t_valid=t_valid,
            t_tx=t_tx,
            frame=frame,
            statuses=statuses,
        )

    def get_slot_claims(
        self,
        slot_key: str,
        include_superseded: bool = False,
    ) -> list[Claim]:
        return self.postgres.get_slot_claims(slot_key, include_superseded=include_superseded)

    def upsert_entity(self, entity: Entity) -> Entity:
        """Commit entity + aliases + outbox atomically in PostgreSQL, then sync to FalkorDB."""
        saved = self.postgres.upsert_entity(entity, emit_outbox=True)
        self._try_sync_outbox()
        return saved

    def get_entity(self, entity_id: str) -> Entity | None:
        return self.postgres.get_entity(entity_id)

    def all_entities(self) -> list[Entity]:
        return self.postgres.all_entities()

    def resolve_canonical_entity_id(
        self,
        entity_id_or_alias: str,
        at_time: datetime | None = None,
    ) -> str | None:
        return self.postgres.resolve_canonical_entity_id(entity_id_or_alias, at_time=at_time)

    def upsert_source(self, source: Source) -> Source:
        return self.postgres.upsert_source(source)

    def get_source(self, source_id: str) -> Source | None:
        return self.postgres.get_source(source_id)

    def add_justification(self, justification: Justification) -> Justification:
        """Commit justification + outbox atomically in PostgreSQL, then sync to FalkorDB."""
        saved = self.postgres.add_justification(justification, emit_outbox=True)
        self._try_sync_outbox()
        return saved

    def get_justifications_for(self, target_claim_id: str) -> list[Justification]:
        return self.postgres.get_justifications_for(target_claim_id)

    def all_justifications(self) -> list[Justification]:
        return self.postgres.all_justifications()

    def add_edge(
        self,
        src_id: str,
        edge_type: str,
        dst_id: str,
        properties: dict[str, Any] | None = None,
        **extra_props: Any,
    ) -> GraphEdge:
        """Commit epistemic edge + outbox atomically in PostgreSQL, then sync to FalkorDB."""
        saved = self.postgres.add_edge(
            src_id,
            edge_type,
            dst_id,
            properties=properties,
            emit_outbox=True,
            **extra_props,
        )
        self._try_sync_outbox()
        return saved

    def get_edges(
        self,
        node_id: str | None = None,
        edge_type: str | None = None,
        *,
        src_id: str | None = None,
        dst_id: str | None = None,
        direction: Literal["out", "in", "both"] = "both",
    ) -> list[GraphEdge]:
        return self.postgres.get_edges(
            node_id=node_id,
            edge_type=edge_type,
            src_id=src_id,
            dst_id=dst_id,
            direction=direction,
        )

    def append_audit(self, entry: AuditEntry) -> AuditEntry:
        return self.postgres.append_audit(entry)

    def all_audit_entries(self) -> list[AuditEntry]:
        return self.postgres.all_audit_entries()

    def save_decision(self, decision: Decision) -> Decision:
        return self.postgres.save_decision(decision)

    def all_decisions(self) -> list[Decision]:
        return self.postgres.all_decisions()

    def find_multihop_paths(
        self,
        seed_id: str,
        *,
        max_hops: int = 3,
        edge_types: Sequence[str] | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Query FalkorDB for 2-3 hop compatibility or dependency constraint paths."""
        return self.falkordb.find_multihop_paths(
            seed_id,
            max_hops=max_hops,
            edge_types=edge_types,
            limit=limit,
        )

    def get_blast_radius(
        self,
        claim_id: str,
        *,
        max_depth: int = 8,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Query FalkorDB for bounded downstream dependency blast radius."""
        return self.falkordb.get_blast_radius(claim_id, max_depth=max_depth, limit=limit)

    def clear_or_snapshot(
        self,
        action: Literal["snapshot", "clear", "restore"] = "snapshot",
        *,
        clear: bool | None = None,
        snapshot: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        return self.postgres.clear_or_snapshot(
            action,
            clear=clear,
            snapshot=snapshot,
        )
