"""3-tier entity resolution, ambiguous pronoun quarantine, and reversible merge/split."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field

from memorymesh.domain.models import Alias, Entity, UTCDateTime, _new_id, _utc_now
from memorymesh.providers.llm_router import LLMRouter
from memorymesh.providers.local_ml import LocalMLProvider, _fallback_embed_single
from memorymesh.storage.memory_store import MemoryStoreProtocol

__all__ = [
    "ClarificationItem",
    "EntityMergeResult",
    "EntityResolutionResult",
    "EntityResolver",
    "EntitySplitResult",
]

_AMBIGUOUS_PRONOUNS = frozenset(
    {
        "he",
        "him",
        "his",
        "she",
        "her",
        "hers",
        "it",
        "its",
        "they",
        "them",
        "their",
        "theirs",
        "that",
        "this",
        "these",
        "those",
    }
)
_PERSON_PRONOUNS = frozenset({"he", "him", "his", "she", "her", "hers"})
_NON_PERSON_TYPES = frozenset({"server", "host", "service", "library", "flight", "system", "device"})
_ALNUM_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _normalize_surface(text: str) -> str:
    """Lowercase and collapse whitespace for canonical alias lookup."""
    return " ".join((text or "").strip().lower().split())


def _normalize_alnum(text: str) -> str:
    """Normalize punctuation/hyphens/underscores to space-delimited alphanumeric tokens."""
    return " ".join(_ALNUM_TOKEN_RE.findall((text or "").lower()))


def _discriminator_tokens(text: str) -> list[str]:
    """Extract identifier discriminator tokens (single letters or numeric tokens)."""
    tokens = _ALNUM_TOKEN_RE.findall((text or "").lower())
    return [tok for tok in tokens if len(tok) == 1 or any(ch.isdigit() for ch in tok)]


def _base_non_discriminator_tokens(text: str) -> list[str]:
    """Extract content tokens excluding single-char/numeric discriminator tokens."""
    tokens = _ALNUM_TOKEN_RE.findall((text or "").lower())
    return [tok for tok in tokens if len(tok) > 1 and not any(ch.isdigit() for ch in tok)]


def _has_discriminator_conflict(surface_a: str, surface_b: str) -> bool:
    """Return True when two names share base words but differ in ID/version tokens."""
    disc_a = _discriminator_tokens(surface_a)
    disc_b = _discriminator_tokens(surface_b)
    if not disc_a or not disc_b or disc_a == disc_b:
        return False
    base_a = set(_base_non_discriminator_tokens(surface_a))
    base_b = set(_base_non_discriminator_tokens(surface_b))
    if not base_a or not base_b:
        return True
    overlap = len(base_a & base_b) / len(base_a | base_b)
    return overlap >= 0.5


def _trigram_similarity(a: str, b: str) -> float:
    """Compute padded character 3-gram Jaccard similarity in [0.0, 1.0]."""
    na = f"  {_normalize_alnum(a)}  "
    nb = f"  {_normalize_alnum(b)}  "
    if not na.strip() or not nb.strip():
        return 0.0
    if na == nb:
        return 1.0
    tri_a = {na[i : i + 3] for i in range(max(1, len(na) - 2))}
    tri_b = {nb[i : i + 3] for i in range(max(1, len(nb) - 2))}
    union = tri_a | tri_b
    return len(tri_a & tri_b) / len(union) if union else 0.0


def _jaro_winkler(s1: str, s2: str) -> float:
    """Compute Jaro-Winkler string similarity in [0.0, 1.0]."""
    a = _normalize_alnum(s1)
    b = _normalize_alnum(s2)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0

    max_dist = max(len(a), len(b)) // 2 - 1
    max_dist = max(max_dist, 0)
    a_matches = [False] * len(a)
    b_matches = [False] * len(b)

    matches = 0
    for i, ch in enumerate(a):
        low = max(0, i - max_dist)
        high = min(i + max_dist + 1, len(b))
        for j in range(low, high):
            if not b_matches[j] and ch == b[j]:
                a_matches[i] = True
                b_matches[j] = True
                matches += 1
                break

    if matches == 0:
        return 0.0

    transpositions = 0
    b_idx = 0
    for i in range(len(a)):
        if not a_matches[i]:
            continue
        while not b_matches[b_idx]:
            b_idx += 1
        if a[i] != b[b_idx]:
            transpositions += 1
        b_idx += 1

    jaro = (
        (matches / len(a))
        + (matches / len(b))
        + ((matches - transpositions / 2.0) / matches)
    ) / 3.0

    prefix = 0
    for ch1, ch2 in zip(a[:4], b[:4]):
        if ch1 == ch2:
            prefix += 1
        else:
            break
    return min(1.0, jaro + prefix * 0.1 * (1.0 - jaro))


def _cosine_similarity(v1: Sequence[float], v2: Sequence[float]) -> float:
    """Compute cosine similarity clamped to [0.0, 1.0]."""
    if len(v1) != len(v2) or not v1:
        return 0.0
    dot = sum(x * y for x, y in zip(v1, v2))
    n1 = math.sqrt(sum(x * x for x in v1))
    n2 = math.sqrt(sum(y * y for y in v2))
    if n1 <= 1e-12 or n2 <= 1e-12:
        return 0.0
    return max(0.0, min(1.0, dot / (n1 * n2)))


def _is_alias_active(alias: Alias, at_time: datetime | None) -> bool:
    """Return True if alias is valid at at_time (or anytime when at_time is None)."""
    if at_time is None:
        return True
    vt = at_time.replace(tzinfo=timezone.utc) if at_time.tzinfo is None else at_time.astimezone(timezone.utc)
    a_start = alias.t_valid_start.replace(tzinfo=timezone.utc) if alias.t_valid_start.tzinfo is None else alias.t_valid_start.astimezone(timezone.utc)
    a_end = (
        None
        if alias.t_valid_end is None
        else (alias.t_valid_end.replace(tzinfo=timezone.utc) if alias.t_valid_end.tzinfo is None else alias.t_valid_end.astimezone(timezone.utc))
    )
    if vt < a_start:
        return False
    return a_end is None or vt < a_end


def _is_pronoun_compatible(pronoun_norm: str, entity: Entity) -> bool:
    """Check coarse type compatibility between a pronoun and an episodic entity referent."""
    etype = entity.entity_type.strip().lower()
    if pronoun_norm in _PERSON_PRONOUNS and etype in _NON_PERSON_TYPES:
        return False
    if pronoun_norm in {"it", "its", "that", "this"} and etype == "person":
        return False
    return True


class ClarificationItem(BaseModel):
    """Quarantined entity/pronoun reference requiring caller or user clarification."""

    quarantine_id: str = Field(default_factory=lambda: _new_id("clr"))
    surface: str
    reason: str
    tier: str
    candidate_entity_ids: list[str] = Field(default_factory=list)
    episode_id: str | None = None
    created_at: UTCDateTime = Field(default_factory=_utc_now)


class EntityResolutionResult(BaseModel):
    """Outcome of 3-tier entity resolution or ambiguity quarantine."""

    resolved: bool
    quarantined: bool = False
    entity_id: str | None = None
    entity: Entity | None = None
    surface: str = ""
    tier: str = "TIER1_EXACT"
    confidence: float = 1.0
    reason: str = ""
    candidates: list[str] = Field(default_factory=list)
    created_new: bool = False


class EntityMergeResult(BaseModel):
    """Summary of reversible MERGED_INTO lifecycle operation."""

    src_entity_id: str
    dst_entity_id: str
    transferred_aliases: list[str] = Field(default_factory=list)
    affected_claim_ids: list[str] = Field(default_factory=list)
    affected_slot_keys: list[str] = Field(default_factory=list)


class EntitySplitResult(BaseModel):
    """Summary of reversible SPLIT_FROM lifecycle operation."""

    parent_entity_id: str
    new_entity_id: str
    moved_aliases: list[str] = Field(default_factory=list)
    affected_claim_ids: list[str] = Field(default_factory=list)
    affected_slot_keys: list[str] = Field(default_factory=list)


class EntityResolver:
    """3-tier Entity Resolution with hybrid blocking, pronoun quarantine, merge & split."""

    def __init__(
        self,
        store: MemoryStoreProtocol,
        local_ml: LocalMLProvider | None = None,
        llm_router: LLMRouter | None = None,
        *,
        link_threshold: float = 0.86,
        ambiguous_threshold: float = 0.72,
        blocking_k: int = 20,
    ) -> None:
        self.store = store
        self.local_ml = local_ml
        self.llm_router = llm_router
        self.link_threshold = float(link_threshold)
        self.ambiguous_threshold = float(ambiguous_threshold)
        self.blocking_k = int(blocking_k)
        self.quarantine_queue: list[ClarificationItem] = []
        self._embed_cache: dict[str, list[float]] = {}

    def _embed_text(self, text: str) -> list[float]:
        key = _normalize_surface(text)
        cached = self._embed_cache.get(key)
        if cached is not None:
            return cached
        if self.local_ml is not None:
            vec = self.local_ml.embed([text])[0]
        else:
            vec = _fallback_embed_single(text)
        self._embed_cache[key] = vec
        return vec

    def _mint_entity_id(self, canonical_name: str) -> str:
        norm = _normalize_alnum(canonical_name) or _normalize_surface(canonical_name) or "entity"
        digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:12]
        candidate = f"ent_{digest}"
        suffix = 2
        while self.store.get_entity(candidate) is not None:
            candidate = f"ent_{digest}_{suffix}"
            suffix += 1
        return candidate

    def _active_entities(self) -> list[Entity]:
        return [
            ent
            for ent in self.store.all_entities()
            if ent.merged_into is None and ent.status.upper() != "MERGED"
        ]

    def _record_alias_if_new(
        self,
        entity: Entity,
        surface: str,
        *,
        at_time: datetime | None,
        source_id: str | None,
        confidence: float,
    ) -> Entity:
        norm = _normalize_surface(surface)
        if any(_normalize_surface(a.normalized or a.surface) == norm for a in entity.aliases):
            return entity
        alias = Alias(
            entity_id=entity.entity_id,
            surface=surface.strip(),
            normalized=norm,
            t_valid_start=at_time or _utc_now(),
            source_id=source_id,
            confidence=confidence,
        )
        updated = entity.model_copy(deep=True, update={"aliases": [*entity.aliases, alias]})
        return self.store.upsert_entity(updated)

    def _resolve_pronoun(
        self,
        surface: str,
        norm: str,
        episodic_entities: Sequence[Entity] | None,
        episode_id: str | None,
    ) -> EntityResolutionResult:
        candidates = [
            ent
            for ent in (episodic_entities or ())
            if _is_pronoun_compatible(norm, ent)
        ]
        # Deduplicate episodic candidates by canonical entity_id
        deduped: list[Entity] = []
        seen: set[str] = set()
        for ent in candidates:
            if ent.entity_id not in seen:
                seen.add(ent.entity_id)
                deduped.append(ent)

        if len(deduped) == 1:
            target = deduped[0]
            return EntityResolutionResult(
                resolved=True,
                quarantined=False,
                entity_id=target.entity_id,
                entity=target,
                surface=surface,
                tier="EPISODIC_REFERENT",
                confidence=0.85,
                reason=f"Resolved pronoun '{surface}' to unique episodic referent '{target.canonical_name}'.",
                candidates=[target.entity_id],
            )

        reason = (
            f"Ambiguous pronoun '{surface}' has {len(deduped)} episodic referents; quarantined for clarification."
            if deduped
            else f"Ambiguous pronoun '{surface}' has no clear episodic entity referent; quarantined."
        )
        cand_ids = [e.entity_id for e in deduped]
        self.quarantine_queue.append(
            ClarificationItem(
                surface=surface,
                reason=reason,
                tier="QUARANTINE_PRONOUN",
                candidate_entity_ids=cand_ids,
                episode_id=episode_id,
            )
        )
        return EntityResolutionResult(
            resolved=False,
            quarantined=True,
            surface=surface,
            tier="QUARANTINE_PRONOUN",
            confidence=0.0,
            reason=reason,
            candidates=cand_ids,
        )

    def _tier1_exact_lookup(
        self,
        surface: str,
        at_time: datetime | None,
        source_id: str | None,
    ) -> EntityResolutionResult | None:
        direct_id = self.store.resolve_canonical_entity_id(surface, at_time=at_time)
        if direct_id is not None:
            ent = self.store.get_entity(direct_id)
            if ent is not None:
                return EntityResolutionResult(
                    resolved=True,
                    entity_id=ent.entity_id,
                    entity=ent,
                    surface=surface,
                    tier="TIER1_EXACT",
                    confidence=1.0,
                    reason="Exact ID, canonical name, or active alias match.",
                    candidates=[ent.entity_id],
                )

        needle_alnum = _normalize_alnum(surface)
        if not needle_alnum:
            return None

        for ent in self._active_entities():
            names = [ent.canonical_name] + [
                a.surface for a in ent.aliases if _is_alias_active(a, at_time)
            ]
            if any(_normalize_alnum(name) == needle_alnum for name in names if name):
                updated = self._record_alias_if_new(
                    ent,
                    surface,
                    at_time=at_time,
                    source_id=source_id,
                    confidence=0.98,
                )
                return EntityResolutionResult(
                    resolved=True,
                    entity_id=updated.entity_id,
                    entity=updated,
                    surface=surface,
                    tier="TIER1_EXACT",
                    confidence=0.98,
                    reason="Exact punctuation-normalized match.",
                    candidates=[updated.entity_id],
                )
        return None

    def _score_candidate(
        self,
        surface: str,
        query_vec: list[float],
        entity: Entity,
        at_time: datetime | None,
    ) -> float:
        surfaces = [entity.canonical_name] + [
            a.surface for a in entity.aliases if _is_alias_active(a, at_time)
        ]
        best = 0.0
        for cand_surface in surfaces:
            if not cand_surface.strip():
                continue
            if _has_discriminator_conflict(surface, cand_surface):
                continue
            tri = _trigram_similarity(surface, cand_surface)
            jw = _jaro_winkler(surface, cand_surface)
            cand_vec = self._embed_text(cand_surface)
            cos = _cosine_similarity(query_vec, cand_vec)
            score = 0.45 * cos + 0.30 * jw + 0.25 * tri
            if score > best:
                best = score
        return best

    def resolve(
        self,
        surface: str,
        *,
        entity_type: str = "generic",
        at_time: datetime | None = None,
        episodic_entities: Sequence[Entity] | None = None,
        episode_id: str | None = None,
        source_id: str | None = None,
        create_if_missing: bool = True,
    ) -> EntityResolutionResult:
        """Resolve surface string via 3-tier ER, quarantining ambiguous pronouns/matches."""
        cleaned = (surface or "").strip()
        norm = _normalize_surface(cleaned)

        if not norm or norm in _AMBIGUOUS_PRONOUNS:
            return self._resolve_pronoun(cleaned, norm, episodic_entities, episode_id)

        tier1 = self._tier1_exact_lookup(cleaned, at_time, source_id)
        if tier1 is not None:
            return tier1

        # Tier 2: Lexical blocking (k <= blocking_k) followed by hybrid cosine + trigram + JW
        active = self._active_entities()
        if active:
            blocked = sorted(
                active,
                key=lambda ent: max(
                    _trigram_similarity(cleaned, ent.canonical_name),
                    _jaro_winkler(cleaned, ent.canonical_name),
                ),
                reverse=True,
            )[: self.blocking_k]

            query_vec = self._embed_text(cleaned)
            ranked: list[tuple[float, Entity]] = [
                (self._score_candidate(cleaned, query_vec, ent, at_time), ent)
                for ent in blocked
            ]
            ranked.sort(key=lambda item: (item[0], item[1].entity_id), reverse=True)

            best_score, best_entity = ranked[0]
            if best_score >= self.link_threshold:
                updated = self._record_alias_if_new(
                    best_entity,
                    cleaned,
                    at_time=at_time,
                    source_id=source_id,
                    confidence=round(best_score, 4),
                )
                return EntityResolutionResult(
                    resolved=True,
                    entity_id=updated.entity_id,
                    entity=updated,
                    surface=cleaned,
                    tier="TIER2_HYBRID",
                    confidence=round(best_score, 4),
                    reason=f"Hybrid cosine/trigram/JW match (score={best_score:.3f}).",
                    candidates=[e.entity_id for _, e in ranked[:5]],
                )

            if self.ambiguous_threshold <= best_score < self.link_threshold:
                cand_ids = [e.entity_id for score, e in ranked[:5] if score >= self.ambiguous_threshold * 0.8]
                reason = f"Ambiguous entity match for '{cleaned}' (top={best_entity.canonical_name}, score={best_score:.3f})."
                self.quarantine_queue.append(
                    ClarificationItem(
                        surface=cleaned,
                        reason=reason,
                        tier="QUARANTINE_AMBIGUOUS",
                        candidate_entity_ids=cand_ids,
                        episode_id=episode_id,
                    )
                )
                return EntityResolutionResult(
                    resolved=False,
                    quarantined=True,
                    surface=cleaned,
                    tier="QUARANTINE_AMBIGUOUS",
                    confidence=round(best_score, 4),
                    reason=reason,
                    candidates=cand_ids,
                )

        if not create_if_missing:
            return EntityResolutionResult(
                resolved=False,
                surface=cleaned,
                tier="UNRESOLVED",
                confidence=0.0,
                reason=f"Entity '{cleaned}' not found and create_if_missing=False.",
            )

        ent_id = self._mint_entity_id(cleaned)
        alias = Alias(
            entity_id=ent_id,
            surface=cleaned,
            normalized=norm,
            t_valid_start=at_time or _utc_now(),
            source_id=source_id,
            confidence=1.0,
        )
        created = self.store.upsert_entity(
            Entity(
                entity_id=ent_id,
                uri=ent_id,
                canonical_name=cleaned,
                entity_type=entity_type,
                aliases=[alias],
                status="ACTIVE",
            )
        )
        return EntityResolutionResult(
            resolved=True,
            entity_id=created.entity_id,
            entity=created,
            surface=cleaned,
            tier="TIER3_NEW",
            confidence=1.0,
            reason="Minted new canonical entity.",
            candidates=[created.entity_id],
            created_new=True,
        )

    def _affected_claims_for(self, entity_ids: set[str]) -> tuple[list[str], list[str]]:
        claim_ids: list[str] = []
        slot_keys: set[str] = set()
        for claim in self.store.all_claims():
            if claim.subject_uri in entity_ids or claim.object_entity_id in entity_ids:
                claim_ids.append(claim.claim_id)
                slot_keys.add(claim.slot_key)
        return claim_ids, sorted(slot_keys)

    def merge_entities(
        self,
        src_id: str,
        dst_id: str,
        *,
        actor_id: str = "system",
        at_time: datetime | None = None,
    ) -> EntityMergeResult:
        """Non-destructively merge src_id into dst_id via MERGED_INTO lineage."""
        src_canon = self.store.resolve_canonical_entity_id(src_id, at_time=at_time) or src_id
        dst_canon = self.store.resolve_canonical_entity_id(dst_id, at_time=at_time) or dst_id
        if src_canon == dst_canon:
            raise ValueError(f"Cannot merge entity into itself: {src_canon}")

        src_ent = self.store.get_entity(src_canon)
        dst_ent = self.store.get_entity(dst_canon)
        if src_ent is None:
            raise KeyError(f"Source entity not found: {src_id}")
        if dst_ent is None:
            raise KeyError(f"Destination entity not found: {dst_id}")

        existing_norms = {_normalize_surface(a.normalized or a.surface) for a in dst_ent.aliases}
        new_aliases = list(dst_ent.aliases)
        transferred: list[str] = []

        src_surfaces = list(src_ent.aliases)
        if src_ent.canonical_name and _normalize_surface(src_ent.canonical_name) not in {
            _normalize_surface(a.surface) for a in src_surfaces
        }:
            src_surfaces.append(
                Alias(
                    entity_id=src_canon,
                    surface=src_ent.canonical_name,
                    normalized=_normalize_surface(src_ent.canonical_name),
                    t_valid_start=at_time or _utc_now(),
                )
            )

        for alias in src_surfaces:
            norm = _normalize_surface(alias.normalized or alias.surface)
            if norm and norm not in existing_norms:
                existing_norms.add(norm)
                transferred.append(alias.surface)
                new_aliases.append(alias.model_copy(deep=True, update={"entity_id": dst_canon}))

        dst_meta = dict(dst_ent.metadata)
        merged_origins = dict(dst_meta.get("merged_alias_origins", {}))
        for surf in transferred:
            merged_origins[_normalize_surface(surf)] = src_canon
        dst_meta["merged_alias_origins"] = merged_origins

        self.store.upsert_entity(
            dst_ent.model_copy(deep=True, update={"aliases": new_aliases, "metadata": dst_meta})
        )
        self.store.upsert_entity(
            src_ent.model_copy(deep=True, update={"merged_into": dst_canon, "status": "MERGED"})
        )
        self.store.add_edge(
            src_canon,
            "MERGED_INTO",
            dst_canon,
            properties={"actor_id": actor_id, "transferred_aliases": transferred},
        )

        affected_claims, affected_slots = self._affected_claims_for({src_canon, dst_canon})
        return EntityMergeResult(
            src_entity_id=src_canon,
            dst_entity_id=dst_canon,
            transferred_aliases=transferred,
            affected_claim_ids=affected_claims,
            affected_slot_keys=affected_slots,
        )

    def split_entity(
        self,
        entity_id: str,
        new_canonical_name: str,
        alias_surfaces: list[str] | None = None,
        *,
        split_reason: str = "manual_split",
        actor_id: str = "system",
    ) -> EntitySplitResult:
        """Reversibly split aliases/identity out of entity_id into a distinct SPLIT_FROM entity."""
        parent_id = self.store.resolve_canonical_entity_id(entity_id) or entity_id
        parent = self.store.get_entity(parent_id)
        if parent is None:
            raise KeyError(f"Parent entity not found: {entity_id}")

        target_surfaces = list(alias_surfaces or [new_canonical_name])
        target_norms = {_normalize_surface(s) for s in target_surfaces if s.strip()}
        target_norms.add(_normalize_surface(new_canonical_name))

        kept_aliases: list[Alias] = []
        moved_aliases: list[str] = []
        for alias in parent.aliases:
            norm = _normalize_surface(alias.normalized or alias.surface)
            if norm in target_norms:
                moved_aliases.append(alias.surface)
            else:
                kept_aliases.append(alias)

        new_ent_id = self._mint_entity_id(new_canonical_name)
        now = _utc_now()
        split_aliases = [
            Alias(
                entity_id=new_ent_id,
                surface=surf,
                normalized=_normalize_surface(surf),
                t_valid_start=now,
                confidence=1.0,
            )
            for surf in (moved_aliases or [new_canonical_name])
        ]
        if _normalize_surface(new_canonical_name) not in {
            _normalize_surface(a.surface) for a in split_aliases
        }:
            split_aliases.insert(
                0,
                Alias(
                    entity_id=new_ent_id,
                    surface=new_canonical_name.strip(),
                    normalized=_normalize_surface(new_canonical_name),
                    t_valid_start=now,
                    confidence=1.0,
                ),
            )

        new_entity = self.store.upsert_entity(
            Entity(
                entity_id=new_ent_id,
                uri=new_ent_id,
                canonical_name=new_canonical_name.strip(),
                entity_type=parent.entity_type,
                aliases=split_aliases,
                split_from=parent_id,
                status="ACTIVE",
            )
        )

        # Redirect any previously merged child matching the split surfaces so resolve_canonical_entity_id
        # resolves directly to the newly split entity rather than back to parent_id.
        for ent in self.store.all_entities():
            if ent.entity_id in (parent_id, new_ent_id):
                continue
            if ent.merged_into != parent_id:
                continue
            ent_norms = {_normalize_surface(ent.canonical_name)} | {
                _normalize_surface(a.normalized or a.surface) for a in ent.aliases
            }
            if ent_norms & target_norms:
                self.store.upsert_entity(
                    ent.model_copy(deep=True, update={"merged_into": new_entity.entity_id})
                )

        self.store.upsert_entity(parent.model_copy(deep=True, update={"aliases": kept_aliases}))
        self.store.add_edge(
            new_entity.entity_id,
            "SPLIT_FROM",
            parent_id,
            properties={"reason": split_reason, "actor_id": actor_id, "moved_aliases": moved_aliases},
        )

        affected_claims, affected_slots = self._affected_claims_for({parent_id, new_entity.entity_id})
        return EntitySplitResult(
            parent_entity_id=parent_id,
            new_entity_id=new_entity.entity_id,
            moved_aliases=moved_aliases or [new_canonical_name],
            affected_claim_ids=affected_claims,
            affected_slot_keys=affected_slots,
        )
