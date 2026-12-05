"""Canonical JSON hashing, Ed25519 signing, and tamper-evident SHA-256 audit ledger."""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from datetime import date, datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any
from uuid import UUID

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from pydantic import BaseModel

from memorymesh.domain.models import AuditEntry

__all__ = [
    "GENESIS_HASH",
    "LedgerChain",
    "LedgerVerifier",
    "canonical_json",
    "compute_entry_hash",
    "generate_ed25519_keypair",
    "sha256_hex",
    "sign_message",
    "verify_signature",
]

GENESIS_HASH = "GENESIS"


def _to_jsonable(value: Any) -> Any:
    """Recursively normalize arbitrary Python/Pydantic values into canonical JSON primitives."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float cannot be canonically serialized: {value}")
        return 0.0 if value == 0.0 else value
    if isinstance(value, datetime):
        utc_dt = value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)
        return utc_dt.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, Enum):
        return _to_jsonable(value.value)
    if isinstance(value, BaseModel):
        return _to_jsonable(value.model_dump(mode="python"))
    if isinstance(value, Mapping):
        return {
            str(k): _to_jsonable(v)
            for k, v in sorted(value.items(), key=lambda item: str(item[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, (set, frozenset)):
        normalized_items = [_to_jsonable(item) for item in value]
        return sorted(
            normalized_items,
            key=lambda item: json.dumps(item, sort_keys=True, separators=(",", ":"), ensure_ascii=True),
        )
    if isinstance(value, (Path, UUID)):
        return str(value)
    return str(value)


def canonical_json(value: Any) -> str:
    """Serialize any value to deterministic compact ASCII JSON."""
    normalized = _to_jsonable(value)
    return json.dumps(normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def sha256_hex(data: str | bytes) -> str:
    """Return lowercase hexadecimal SHA-256 digest for text or bytes."""
    raw = data.encode("utf-8") if isinstance(data, str) else data
    return hashlib.sha256(raw).hexdigest()


def compute_entry_hash(
    prev_entry_hash: str,
    payload_sha256: str,
    seq: int,
    event_type: str,
    actor_id: str,
    claim_id: str | None = None,
    decision_id: str | None = None,
    episode_id: str | None = None,
) -> str:
    """Compute deterministic SHA-256 link hash binding header fields, prev_entry_hash, and payload."""
    envelope = {
        "seq": seq,
        "event_type": event_type,
        "actor_id": actor_id,
        "claim_id": claim_id,
        "decision_id": decision_id,
        "episode_id": episode_id,
        "prev_entry_hash": prev_entry_hash,
        "payload_sha256": payload_sha256,
    }
    return sha256_hex(canonical_json(envelope))


def _load_private_key(key: str | bytes | Ed25519PrivateKey) -> Ed25519PrivateKey:
    """Load an Ed25519PrivateKey from PEM str/bytes or return an existing instance."""
    if isinstance(key, Ed25519PrivateKey):
        return key
    pem_bytes = key.encode("utf-8") if isinstance(key, str) else key
    loaded = serialization.load_pem_private_key(pem_bytes, password=None)
    if not isinstance(loaded, Ed25519PrivateKey):
        raise TypeError(f"Expected Ed25519PrivateKey, got {type(loaded).__name__}")
    return loaded


def _load_public_key(key: str | bytes | Ed25519PublicKey) -> Ed25519PublicKey:
    """Load an Ed25519PublicKey from PEM str/bytes or return an existing instance."""
    if isinstance(key, Ed25519PublicKey):
        return key
    pem_bytes = key.encode("utf-8") if isinstance(key, str) else key
    loaded = serialization.load_pem_public_key(pem_bytes)
    if not isinstance(loaded, Ed25519PublicKey):
        raise TypeError(f"Expected Ed25519PublicKey, got {type(loaded).__name__}")
    return loaded


def _to_signing_bytes(message: Any) -> bytes:
    """Convert text, bytes, or structured objects into canonical UTF-8 bytes for Ed25519."""
    if isinstance(message, bytes):
        return message
    if isinstance(message, str):
        return message.encode("utf-8")
    return canonical_json(message).encode("utf-8")


def generate_ed25519_keypair() -> tuple[str, str]:
    """Generate an Ed25519 keypair encoded as (private_key_pem, public_key_pem)."""
    private_key = Ed25519PrivateKey.generate()
    public_key = private_key.public_key()
    private_pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode("utf-8")
    public_pem = public_key.public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    ).decode("utf-8")
    return private_pem, public_pem


def sign_message(
    message: Any,
    private_key: str | bytes | Ed25519PrivateKey,
) -> str:
    """Sign a message or canonical payload with Ed25519 and return base64 signature."""
    key_obj = _load_private_key(private_key)
    signature_bytes = key_obj.sign(_to_signing_bytes(message))
    return base64.b64encode(signature_bytes).decode("ascii")


def verify_signature(
    message: Any,
    signature: str,
    public_key: str | bytes | Ed25519PublicKey,
) -> bool:
    """Verify a base64 Ed25519 signature over message; return False on any mismatch or error."""
    if not signature:
        return False
    try:
        key_obj = _load_public_key(public_key)
        sig_bytes = base64.b64decode(signature.encode("ascii"), validate=True)
        key_obj.verify(sig_bytes, _to_signing_bytes(message))
    except (InvalidSignature, ValueError, TypeError):
        return False
    return True


PublicKeySpec = (
    Mapping[str, str | bytes | Ed25519PublicKey]
    | str
    | bytes
    | Ed25519PublicKey
    | None
)


class LedgerVerifier:
    """Stateless integrity and signature verifier for AuditEntry hash chains."""

    @staticmethod
    def verify_entry(
        entry: AuditEntry,
        expected_seq: int,
        expected_prev_hash: str,
        public_keys: PublicKeySpec = None,
    ) -> bool:
        """Verify sequence number, prev_entry_hash link, payload digest, entry hash, and signature."""
        if entry.seq != expected_seq or entry.prev_entry_hash != expected_prev_hash:
            return False

        expected_payload_sha256 = sha256_hex(canonical_json(entry.payload))
        if entry.payload_sha256 != expected_payload_sha256:
            return False

        expected_entry_hash = compute_entry_hash(
            prev_entry_hash=entry.prev_entry_hash,
            payload_sha256=entry.payload_sha256,
            seq=entry.seq,
            event_type=entry.event_type,
            actor_id=entry.actor_id,
            claim_id=entry.claim_id,
            decision_id=entry.decision_id,
            episode_id=entry.episode_id,
        )
        if entry.entry_hash != expected_entry_hash:
            return False

        if public_keys is not None:
            if isinstance(public_keys, Mapping):
                key = public_keys.get(entry.actor_id)
                if key is None:
                    return entry.signature is None
            else:
                key = public_keys
            if not entry.signature:
                return False
            if not verify_signature(entry.entry_hash, entry.signature, key):
                return False

        return True

    @classmethod
    def verify_chain(
        cls,
        entries: Sequence[AuditEntry],
        public_keys: PublicKeySpec = None,
    ) -> tuple[bool, int | None]:
        """Verify every entry in order; return (True, None) or (False, first_invalid_index)."""
        expected_prev = GENESIS_HASH
        for idx, entry in enumerate(entries):
            if not cls.verify_entry(entry, idx, expected_prev, public_keys=public_keys):
                return False, idx
            expected_prev = entry.entry_hash
        return True, None


class LedgerChain:
    """In-memory append-only SHA-256 hash-chained ledger producing AuditEntry records."""

    def __init__(
        self,
        entries: Sequence[AuditEntry] | None = None,
        signing_key: str | bytes | Ed25519PrivateKey | None = None,
    ) -> None:
        self.entries: list[AuditEntry] = list(entries or [])
        self._signing_key = signing_key

    @property
    def root_hash(self) -> str:
        """Return the latest entry hash, or GENESIS when the ledger is empty."""
        return self.entries[-1].entry_hash if self.entries else GENESIS_HASH

    def append(
        self,
        event_type: str,
        claim_id: str | None = None,
        decision_id: str | None = None,
        actor_id: str = "system",
        payload: dict[str, Any] | None = None,
        *,
        episode_id: str | None = None,
        private_key: str | bytes | Ed25519PrivateKey | None = None,
    ) -> AuditEntry:
        """Append a cryptographically chained AuditEntry and return it."""
        seq = len(self.entries)
        prev_hash = self.root_hash
        body = copy.deepcopy(dict(payload)) if payload is not None else {}
        payload_hash = sha256_hex(canonical_json(body))
        entry_hash = compute_entry_hash(
            prev_entry_hash=prev_hash,
            payload_sha256=payload_hash,
            seq=seq,
            event_type=event_type,
            actor_id=actor_id,
            claim_id=claim_id,
            decision_id=decision_id,
            episode_id=episode_id,
        )

        active_key = private_key if private_key is not None else self._signing_key
        signature = sign_message(entry_hash, active_key) if active_key is not None else None

        entry = AuditEntry(
            seq=seq,
            event_type=event_type,
            actor_id=actor_id,
            claim_id=claim_id,
            decision_id=decision_id,
            episode_id=episode_id,
            payload=body,
            payload_sha256=payload_hash,
            prev_entry_hash=prev_hash,
            entry_hash=entry_hash,
            signature=signature,
        )
        self.entries.append(entry)
        return entry

    def verify_all(self, public_keys: PublicKeySpec = None) -> tuple[bool, int | None]:
        """Verify the entire ledger chain and return (ok, first_broken_index)."""
        return LedgerVerifier.verify_chain(self.entries, public_keys=public_keys)
