"""Subjective Logic provenance algebra, trust reputation, and tamper-evident ledger."""

from memorymesh.provenance.ledger import (
    GENESIS_HASH,
    LedgerChain,
    LedgerVerifier,
    canonical_json,
    compute_entry_hash,
    generate_ed25519_keypair,
    sha256_hex,
    sign_message,
    verify_signature,
)
from memorymesh.provenance.subjective_logic import (
    age_opinion,
    averaging_fusion,
    averaging_fusion_many,
    conjunction,
    coproduct,
    cumulative_fusion,
    evidence_to_opinion,
    fuse_lineage_opinions,
    negate,
    trust_discount,
)
from memorymesh.provenance.trust import (
    CUSUMGuard,
    CUSUMState,
    group_by_root,
    tier_prior_opinion,
    update_source_reputation,
)

__all__ = [
    "CUSUMGuard",
    "CUSUMState",
    "GENESIS_HASH",
    "LedgerChain",
    "LedgerVerifier",
    "age_opinion",
    "averaging_fusion",
    "averaging_fusion_many",
    "canonical_json",
    "compute_entry_hash",
    "conjunction",
    "coproduct",
    "cumulative_fusion",
    "evidence_to_opinion",
    "fuse_lineage_opinions",
    "generate_ed25519_keypair",
    "group_by_root",
    "negate",
    "sha256_hex",
    "sign_message",
    "tier_prior_opinion",
    "trust_discount",
    "update_source_reputation",
    "verify_signature",
]
