"""Canonical domain models and epistemic enums for MemoryMesh."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from enum import StrEnum
from typing import Annotated, Any, Literal
from uuid import uuid4

from pydantic import (
    AfterValidator,
    BaseModel,
    Field,
    computed_field,
    field_validator,
    model_validator,
)


def _utc_now() -> datetime:
    """Return current timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


def _new_id(prefix: str) -> str:
    """Generate a prefixed unique identifier."""
    return f"{prefix}_{uuid4().hex[:12]}"


def _ensure_utc(value: datetime) -> datetime:
    """Attach UTC timezone to naive datetimes without altering aware timestamps."""
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value


def _ensure_utc_optional(value: datetime | None) -> datetime | None:
    """Attach UTC timezone when a datetime value is present."""
    if value is None:
        return None
    return _ensure_utc(value)


UTCDateTime = Annotated[datetime, AfterValidator(_ensure_utc)]
OptionalUTCDateTime = Annotated[datetime | None, AfterValidator(_ensure_utc_optional)]


class ClaimStatus(StrEnum):
    """Lifecycle states of a reified epistemic claim."""

    ACTIVE = "ACTIVE"
    SUPERSEDED = "SUPERSEDED"
    MODIFIED = "MODIFIED"
    DISPUTED = "DISPUTED"
    REJECTED = "REJECTED"
    STALE_DEPENDENCY = "STALE_DEPENDENCY"


class ActionType(StrEnum):
    """Deterministic conflict resolution actions emitted by the epistemic calculus."""

    ADD = "ADD"
    REPLACE = "REPLACE"
    MODIFY = "MODIFY"
    COEXIST = "COEXIST"
    REJECT = "REJECT"
    DISPUTED = "DISPUTED"
    CORROBORATE = "CORROBORATE"
    RETRACT = "RETRACT"
    REINSTATE = "REINSTATE"


class RelationLabel(StrEnum):
    """Classified semantic/temporal/frame relationship between two claims."""

    CONTRADICTION = "CONTRADICTION"
    REFINEMENT = "REFINEMENT"
    CONTEXTUAL_SPLIT = "CONTEXTUAL_SPLIT"
    TEMPORAL_SUCCESSION = "TEMPORAL_SUCCESSION"
    CORROBORATION = "CORROBORATION"
    ORTHOGONAL = "ORTHOGONAL"


class AuthorityTier(StrEnum):
    """Channel-authenticated source authority tiers."""

    T1_SYSTEM_OF_RECORD = "T1_SYSTEM_OF_RECORD"
    T2_OWNER_OR_EXEC = "T2_OWNER_OR_EXEC"
    T3_TEAM_OR_CHAT = "T3_TEAM_OR_CHAT"
    T4_UNVERIFIED_EXTERNAL = "T4_UNVERIFIED_EXTERNAL"


class QueryMode(StrEnum):
    """Bi-temporal and epistemic retrieval query modes."""

    PRESENT = "PRESENT"
    AS_OF = "AS_OF"
    AUDIT = "AUDIT"
    BLAST_RADIUS = "BLAST_RADIUS"
    EXPLAIN = "EXPLAIN"
    DIFF = "DIFF"


class ValueType(StrEnum):
    """Normalized value type families supported by the predicate registry."""

    ENTITY = "ENTITY"
    STRING = "STRING"
    NUMBER = "NUMBER"
    VERSION = "VERSION"
    ENUM = "ENUM"
    BOOL = "BOOL"
    DURATION = "DURATION"
    STRUCT = "STRUCT"


class Cardinality(StrEnum):
    """Functional cardinality constraint for a predicate slot."""

    ONE = "ONE"
    MANY = "MANY"
    UNKNOWN = "UNKNOWN"


def _normalize_dimensions(dimensions: dict[str, Any] | None) -> dict[str, str]:
    """Normalize frame keys/values, strip wildcards, and sort keys deterministically."""
    if not dimensions:
        return {}
    normalized: dict[str, str] = {}
    for raw_key, raw_value in dimensions.items():
        key = str(raw_key).strip().lower()
        value = str(raw_value).strip().lower()
        if not key or not value or value == "*":
            continue
        normalized[key] = value
    return dict(sorted(normalized.items()))


def compute_slot_key(subject_uri: str, predicate: str, context_hash: str) -> str:
    """Compute deterministic SHA-256 slot key (`slot_...`) from subject, predicate, and context."""
    canonical_parts = [
        subject_uri.strip(),
        predicate.strip().lower(),
        context_hash.strip(),
    ]
    payload = json.dumps(canonical_parts, separators=(",", ":"), ensure_ascii=True)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return f"slot_{digest[:24]}"


class ContextFrame(BaseModel):
    """ATMS scope environment over normalized key-value dimensions."""

    dimensions: dict[str, str] = Field(default_factory=dict)

    @field_validator("dimensions", mode="before")
    @classmethod
    def _clean_dimensions(cls, value: Any) -> dict[str, str]:
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise TypeError("ContextFrame.dimensions must be a dict")
        return _normalize_dimensions(value)

    @computed_field
    @property
    def context_hash(self) -> str:
        """Return deterministic SHA-256 prefix (`ctx_...`) invariant to key insertion order."""
        canonical = _normalize_dimensions(self.dimensions)
        payload = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        return f"ctx_{digest[:16]}"


class Opinion(BaseModel):
    """Subjective Logic binomial opinion omega = (b, d, u, a) with b + d + u = 1."""

    b: float = Field(default=0.0, ge=0.0, le=1.0)
    d: float = Field(default=0.0, ge=0.0, le=1.0)
    u: float = Field(default=1.0, ge=0.0, le=1.0)
    a: float = Field(default=0.5, ge=0.0, le=1.0)

    def __init__(
        self,
        b: float = 0.0,
        d: float = 0.0,
        u: float = 1.0,
        a: float = 0.5,
        **data: Any,
    ) -> None:
        super().__init__(b=b, d=d, u=u, a=a, **data)

    @model_validator(mode="after")
    def _validate_mass_conservation(self) -> Opinion:
        total = self.b + self.d + self.u
        if abs(total - 1.0) >= 1e-4:
            raise ValueError(f"Opinion mass invariant violated: b + d + u = {total:.6f} != 1.0")
        return self

    @computed_field
    @property
    def projected_probability(self) -> float:
        """Return expected probability P(omega) = b + a * u."""
        return float(self.b + self.a * self.u)


class Alias(BaseModel):
    """Time-windowed surface alias mapped to a canonical entity."""

    alias_id: str = Field(default_factory=lambda: _new_id("als"))
    entity_id: str = ""
    surface: str
    normalized: str = ""
    t_valid_start: UTCDateTime = Field(default_factory=_utc_now)
    t_valid_end: OptionalUTCDateTime = None
    source_id: str | None = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _populate_normalized(self) -> Alias:
        if not self.normalized:
            self.normalized = self.surface.strip().lower()
        return self


class Entity(BaseModel):
    """Canonical entity supporting alias windows and reversible merge/split lifecycle."""

    entity_id: str = Field(default_factory=lambda: _new_id("ent"))
    uri: str = ""
    canonical_name: str = ""
    entity_type: str = "generic"
    aliases: list[Alias] = Field(default_factory=list)
    merged_into: str | None = None
    split_from: str | None = None
    status: str = "ACTIVE"
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: UTCDateTime = Field(default_factory=_utc_now)

    @model_validator(mode="after")
    def _populate_uri(self) -> Entity:
        if not self.uri:
            self.uri = self.entity_id
        return self


class Source(BaseModel):
    """Authenticated provenance source with root lineage and Beta-reputation trust."""

    source_id: str = Field(default_factory=lambda: _new_id("src"))
    name: str = ""
    channel: str = "api"
    authority_tier: AuthorityTier = AuthorityTier.T3_TEAM_OR_CHAT
    root_origin_id: str = ""
    trust_opinion: Opinion = Field(
        default_factory=lambda: Opinion(b=0.6, d=0.05, u=0.35, a=0.5)
    )
    alpha_reputation: float = Field(default=2.0, gt=0.0)
    beta_reputation: float = Field(default=1.0, gt=0.0)
    accepted_count: int = Field(default=0, ge=0)
    rejected_count: int = Field(default=0, ge=0)
    is_quarantined: bool = False
    public_key_pem: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _populate_root_origin(self) -> Source:
        if not self.root_origin_id:
            self.root_origin_id = self.source_id
        return self


class Assertion(BaseModel):
    """Provenance record linking an episode and source to a claim."""

    assertion_id: str = Field(default_factory=lambda: _new_id("asrt"))
    claim_id: str = ""
    episode_id: str = ""
    source_id: str = "src_default"
    root_origin_id: str = ""
    authority_tier: AuthorityTier = AuthorityTier.T2_OWNER_OR_EXEC
    t_observed: UTCDateTime = Field(default_factory=_utc_now)
    modality: str = "ASSERTED"
    channel_auth: str = "verified"
    opinion: Opinion = Field(
        default_factory=lambda: Opinion(b=0.75, d=0.05, u=0.20, a=0.5)
    )
    instruction_in_data: bool = False
    signature: str | None = None
    raw_excerpt: str = ""

    @model_validator(mode="after")
    def _populate_root_origin(self) -> Assertion:
        if not self.root_origin_id:
            self.root_origin_id = self.source_id
        return self


class Justification(BaseModel):
    """JTMS support clause: shared just_id encodes AND over in_claims/out_claims."""

    just_id: str = Field(default_factory=lambda: _new_id("just"))
    target_claim_id: str
    in_claims: list[str] = Field(default_factory=list)
    out_claims: list[str] = Field(default_factory=list)
    rule_type: str = "DERIVED"
    propagation_weight: float = Field(default=1.0, ge=0.0, le=1.0)
    is_grounded: bool = False
    created_at: UTCDateTime = Field(default_factory=_utc_now)


class Claim(BaseModel):
    """Reified bi-temporal epistemic claim hyperedge record."""

    claim_id: str = Field(default_factory=lambda: _new_id("clm"))
    rev: int = Field(default=1, ge=1)
    slot_key: str = ""
    subject_uri: str
    predicate: str
    object_value: Any = None
    object_entity_id: str | None = None
    qualifiers: dict[str, Any] = Field(default_factory=dict)
    surface_text: str = ""
    context_frame: ContextFrame = Field(default_factory=ContextFrame)
    t_valid_start: UTCDateTime = Field(default_factory=_utc_now)
    t_valid_end: OptionalUTCDateTime = None
    t_tx_start: UTCDateTime = Field(default_factory=_utc_now)
    t_tx_end: OptionalUTCDateTime = None
    decay_half_life_days: float | None = Field(default=None, gt=0.0)
    status: ClaimStatus = ClaimStatus.ACTIVE
    jtms_label: Literal["IN", "OUT"] = "IN"
    opinion: Opinion = Field(
        default_factory=lambda: Opinion(b=0.8, d=0.05, u=0.15, a=0.5)
    )
    authority_tier: AuthorityTier = AuthorityTier.T2_OWNER_OR_EXEC
    primary_source_id: str = "src_default"
    root_origin_ids: list[str] = Field(default_factory=list)
    embedding: list[float] | None = None
    decision_id: str | None = None
    json_patch_from: list[dict[str, Any]] | dict[str, Any] | None = None
    locked: bool = False
    is_grounded_premise: bool = True
    assertions: list[Assertion] = Field(default_factory=list)
    schema_provisional: bool = False

    @model_validator(mode="after")
    def _validate_and_populate(self) -> Claim:
        self.predicate = self.predicate.strip()
        if self.t_valid_end is not None and self.t_valid_end < self.t_valid_start:
            raise ValueError("Claim t_valid_end cannot precede t_valid_start")
        if self.t_tx_end is not None and self.t_tx_end < self.t_tx_start:
            raise ValueError("Claim t_tx_end cannot precede t_tx_start")
        if not self.slot_key:
            self.slot_key = compute_slot_key(
                self.subject_uri,
                self.predicate,
                self.context_frame.context_hash,
            )
        if not self.root_origin_ids and self.primary_source_id:
            self.root_origin_ids = [self.primary_source_id]
        return self


class Decision(BaseModel):
    """Deterministic epistemic calculus adjudication outcome."""

    decision_id: str = Field(default_factory=lambda: _new_id("dec"))
    episode_id: str | None = None
    incoming_claim_id: str
    target_claim_ids: list[str] = Field(default_factory=list)
    action: ActionType
    relation_label: RelationLabel = RelationLabel.ORTHOGONAL
    margin: float = 0.0
    incoming_score: float = 0.0
    incumbent_score: float = 0.0
    scorecard: dict[str, Any] = Field(default_factory=dict)
    rationale: str = ""
    json_patch: list[dict[str, Any]] | None = None
    affected_claim_ids: list[str] = Field(default_factory=list)
    classifier_tier: str = "L0_SYMBOLIC"
    created_at: UTCDateTime = Field(default_factory=_utc_now)


class AuditEntry(BaseModel):
    """Append-only SHA-256 hash-chained epistemic audit ledger entry."""

    entry_id: str = Field(default_factory=lambda: _new_id("aud"))
    seq: int = Field(default=0, ge=0)
    event_type: str
    actor_id: str = "system"
    claim_id: str | None = None
    decision_id: str | None = None
    episode_id: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
    payload_sha256: str = ""
    prev_entry_hash: str = "GENESIS"
    entry_hash: str = ""
    signature: str | None = None
    created_at: UTCDateTime = Field(default_factory=_utc_now)


class Episode(BaseModel):
    """Incoming observation envelope fed into the five-stage epistemic pipeline."""

    episode_id: str = Field(default_factory=lambda: _new_id("ep"))
    payload: str
    source_id: str = "src_default"
    root_origin_id: str = ""
    authority_tier: AuthorityTier = AuthorityTier.T2_OWNER_OR_EXEC
    t_ref: UTCDateTime = Field(default_factory=_utc_now)
    channel_auth: str = "verified"
    structured_hints: list[dict[str, Any]] | dict[str, Any] | None = None
    context_frame: ContextFrame | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _populate_root_origin(self) -> Episode:
        if not self.root_origin_id:
            self.root_origin_id = self.source_id
        return self


class QuerySpec(BaseModel):
    """Parsed retrieval specification across bi-temporal coordinates and context scope."""

    query_text: str
    mode: QueryMode = QueryMode.PRESENT
    frame: ContextFrame = Field(default_factory=ContextFrame)
    t_valid: OptionalUTCDateTime = None
    t_tx: OptionalUTCDateTime = None
    t_tx_compare: OptionalUTCDateTime = None
    entities: list[str] = Field(default_factory=list)
    predicate_hints: list[str] = Field(default_factory=list)
    top_k: int = Field(default=10, ge=1, le=200)
    include_proof: bool = True
    include_disputed: bool = True
    skip_synthesis: bool = False


class ProofCertificate(BaseModel):
    """Proof-carrying verification certificate attached to retrieved beliefs."""

    claim_id: str
    temporal_constraints_ok: bool = True
    context_constraints_ok: bool = True
    source_authorized: bool = True
    unresolved_conflicts: list[str] = Field(default_factory=list)
    grounded_justifications: list[str] = Field(default_factory=list)
    ledger_root_hash: str = ""
    epistemic_debt: float = Field(default=0.0, ge=0.0)
    verified_at: UTCDateTime = Field(default_factory=_utc_now)
    notes: list[str] = Field(default_factory=list)
