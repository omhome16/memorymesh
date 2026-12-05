"""Unit tests for Subjective Logic algebra, trust reputation, CUSUM guard, and SHA-256 audit ledger."""

from __future__ import annotations

import random

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from memorymesh.domain.models import AuthorityTier, Opinion, Source
from memorymesh.provenance.ledger import (
    GENESIS_HASH,
    LedgerChain,
    LedgerVerifier,
    canonical_json,
    generate_ed25519_keypair,
    sha256_hex,
    sign_message,
    verify_signature,
)
from memorymesh.provenance.subjective_logic import (
    age_opinion,
    averaging_fusion,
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
    group_by_root,
    tier_prior_opinion,
    update_source_reputation,
)


def _assert_mass_invariant(op: Opinion) -> None:
    """Assert b + d + u == 1.0 within strict 1e-9 tolerance and valid bounds."""
    assert 0.0 <= op.b <= 1.0
    assert 0.0 <= op.d <= 1.0
    assert 0.0 <= op.u <= 1.0
    assert 0.0 <= op.a <= 1.0
    assert abs((op.b + op.d + op.u) - 1.0) < 1e-9


def test_low_tier_source_cannot_produce_high_belief() -> None:
    """Unverified external sources map high-confidence assertions mostly into uncertainty."""
    rumor_src = tier_prior_opinion(AuthorityTier.T4_UNVERIFIED_EXTERNAL)
    raw = Opinion(b=0.90, d=0.05, u=0.05, a=0.5)
    disc = trust_discount(rumor_src, raw)
    _assert_mass_invariant(disc)
    assert disc.u >= 0.70
    assert disc.b <= 0.30

    # Authority tiers remain strictly ordered under trust discounting.
    tiers = [
        AuthorityTier.T1_SYSTEM_OF_RECORD,
        AuthorityTier.T2_OWNER_OR_EXEC,
        AuthorityTier.T3_TEAM_OR_CHAT,
        AuthorityTier.T4_UNVERIFIED_EXTERNAL,
    ]
    discounted_beliefs = [trust_discount(tier_prior_opinion(t), raw).b for t in tiers]
    assert discounted_beliefs == sorted(discounted_beliefs, reverse=True)
    assert len(set(discounted_beliefs)) == 4

    # Identity and vacuous boundary cases.
    full_trust = Opinion(b=1.0, d=0.0, u=0.0, a=0.5)
    vacuous_trust = Opinion(b=0.0, d=0.0, u=1.0, a=0.5)
    assert trust_discount(full_trust, raw) == raw
    vacuous_disc = trust_discount(vacuous_trust, raw)
    assert vacuous_disc.b == 0.0 and vacuous_disc.d == 0.0 and vacuous_disc.u == 1.0


def test_sybil_echo_does_not_inflate_belief() -> None:
    """Repeated echoes sharing root_origin_id yield zero belief boost (ABF vs A-CBF)."""
    single = Opinion(b=0.25, d=0.05, u=0.70, a=0.5)
    same_root = fuse_lineage_opinions(
        [("root_1", single), ("root_1", single), ("root_1", single)]
    )
    indep = fuse_lineage_opinions(
        [("root_1", single), ("root_2", single), ("root_3", single)]
    )
    _assert_mass_invariant(same_root)
    _assert_mass_invariant(indep)
    assert abs(same_root.b - single.b) < 1e-6
    assert abs(same_root.u - single.u) < 1e-6
    assert indep.b > same_root.b
    assert indep.u < same_root.u

    # Permutation invariance across mixed Sybil and independent roots.
    mixed = [
        ("root_a", Opinion(b=0.60, d=0.05, u=0.35, a=0.5)),
        ("root_a", Opinion(b=0.40, d=0.10, u=0.50, a=0.5)),
        ("root_b", Opinion(b=0.50, d=0.10, u=0.40, a=0.5)),
        ("root_c", Opinion(b=0.30, d=0.05, u=0.65, a=0.5)),
    ]
    shuffled = list(mixed)
    random.Random(42).shuffle(shuffled)
    assert fuse_lineage_opinions(mixed) == fuse_lineage_opinions(shuffled)


def test_subjective_logic_algebra_and_mass_conservation() -> None:
    """Verify A-CBF, ABF, negation, conjunction, coproduct, and evidence mapping invariants."""
    o1 = Opinion(b=0.70, d=0.10, u=0.20, a=0.5)
    o2 = Opinion(b=0.50, d=0.15, u=0.35, a=0.4)
    o3 = Opinion(b=0.30, d=0.40, u=0.30, a=0.6)
    vac = Opinion(b=0.0, d=0.0, u=1.0, a=0.5)
    dog1 = Opinion(b=0.80, d=0.20, u=0.0, a=0.5)
    dog2 = Opinion(b=0.40, d=0.60, u=0.0, a=0.5)

    # Cumulative fusion: vacuous identity, commutativity, associativity, dogmatic handling.
    assert cumulative_fusion(o1, vac) == o1
    assert cumulative_fusion(vac, o1) == o1
    assert cumulative_fusion(o1, o2) == cumulative_fusion(o2, o1)
    assoc_left = cumulative_fusion(cumulative_fusion(o1, o2), o3)
    assoc_right = cumulative_fusion(o1, cumulative_fusion(o2, o3))
    assert abs(assoc_left.b - assoc_right.b) < 1e-9
    assert abs(assoc_left.d - assoc_right.d) < 1e-9
    assert abs(assoc_left.u - assoc_right.u) < 1e-9
    dog_cbf = cumulative_fusion(dog1, dog2)
    _assert_mass_invariant(dog_cbf)
    assert abs(dog_cbf.b - 0.60) < 1e-9 and dog_cbf.u == 0.0

    # Evidence-to-opinion bijection under A-CBF.
    ev1 = evidence_to_opinion(r=4.0, s=1.0, base_rate=0.5, weight=2.0)
    ev2 = evidence_to_opinion(r=2.0, s=3.0, base_rate=0.5, weight=2.0)
    ev_sum = evidence_to_opinion(r=6.0, s=4.0, base_rate=0.5, weight=2.0)
    fused_ev = cumulative_fusion(ev1, ev2)
    _assert_mass_invariant(fused_ev)
    assert abs(fused_ev.b - ev_sum.b) < 1e-9
    assert abs(fused_ev.d - ev_sum.d) < 1e-9
    assert abs(fused_ev.u - ev_sum.u) < 1e-9

    # Averaging fusion: idempotence and commutativity.
    idem = averaging_fusion(o1, o1)
    assert abs(idem.b - o1.b) < 1e-9 and abs(idem.u - o1.u) < 1e-9
    assert averaging_fusion(o1, o2) == averaging_fusion(o2, o1)
    dog_abf = averaging_fusion(dog1, dog2)
    assert abs(dog_abf.b - 0.60) < 1e-9 and dog_abf.u == 0.0

    # Negation involution and probability complement.
    neg_o1 = negate(o1)
    _assert_mass_invariant(neg_o1)
    assert negate(neg_o1) == o1
    assert abs(neg_o1.projected_probability - (1.0 - o1.projected_probability)) < 1e-9

    # Conjunction and coproduct probability laws and De Morgan duality.
    conj = conjunction([o1, o2])
    cop = coproduct([o1, o2])
    _assert_mass_invariant(conj)
    _assert_mass_invariant(cop)
    assert abs(conj.projected_probability - (o1.projected_probability * o2.projected_probability)) < 1e-9
    expected_or_p = (
        o1.projected_probability
        + o2.projected_probability
        - o1.projected_probability * o2.projected_probability
    )
    assert abs(cop.projected_probability - expected_or_p) < 1e-9

    de_morgan = negate(conjunction([negate(o1), negate(o2)]))
    assert abs(cop.b - de_morgan.b) < 1e-9
    assert abs(cop.d - de_morgan.d) < 1e-9
    assert abs(cop.u - de_morgan.u) < 1e-9
    assert abs(cop.a - de_morgan.a) < 1e-9

    # Extreme base-rate boundaries (a=1.0 for conjunction, a=0.0 for coproduct).
    c_edge = conjunction([Opinion(0.5, 0.1, 0.4, 1.0), Opinion(0.6, 0.2, 0.2, 1.0)])
    _assert_mass_invariant(c_edge)
    assert abs(c_edge.projected_probability - (0.9 * 0.8)) < 1e-9
    d_edge = coproduct([Opinion(0.5, 0.1, 0.4, 0.0), Opinion(0.6, 0.2, 0.2, 0.0)])
    _assert_mass_invariant(d_edge)
    assert abs(d_edge.projected_probability - (1.0 - 0.5 * 0.4)) < 1e-9


def test_ageing_moves_belief_into_uncertainty_never_disbelief() -> None:
    """Temporal decay shifts belief and disbelief mass into uncertainty without inventing disbelief."""
    op = Opinion(b=0.80, d=0.00, u=0.20, a=0.5)
    aged = age_opinion(op, elapsed_days=30.0, half_life_days=30.0)
    _assert_mass_invariant(aged)
    assert abs(aged.b - 0.40) < 1e-5
    assert aged.d == 0.0
    assert abs(aged.u - 0.60) < 1e-5

    # Non-zero disbelief also decays toward uncertainty, never increasing.
    mixed = Opinion(b=0.60, d=0.20, u=0.20, a=0.5)
    aged_mixed = age_opinion(mixed, elapsed_days=30.0, half_life_days=30.0)
    _assert_mass_invariant(aged_mixed)
    assert abs(aged_mixed.b - 0.30) < 1e-5
    assert abs(aged_mixed.d - 0.10) < 1e-5
    assert abs(aged_mixed.u - 0.60) < 1e-5

    # No-op when half_life_days is None or elapsed_days <= 0.
    assert age_opinion(op, elapsed_days=100.0, half_life_days=None) == op
    assert age_opinion(op, elapsed_days=0.0, half_life_days=30.0) == op
    assert age_opinion(op, elapsed_days=-5.0, half_life_days=30.0) == op

    with pytest.raises(ValueError):
        age_opinion(op, elapsed_days=10.0, half_life_days=0.0)


def test_beta_reputation_and_cusum_poisoning_guard() -> None:
    """Beta reputation tracks accepted/rejected evidence and CUSUM detects poisoning bursts."""
    grouped = group_by_root([("r1", "a"), ("r2", "b"), ("r1", "c")])
    assert grouped == {"r1": ["a", "c"], "r2": ["b"]}

    src = Source(
        source_id="src_chat",
        authority_tier=AuthorityTier.T3_TEAM_OR_CHAT,
        trust_opinion=tier_prior_opinion(AuthorityTier.T3_TEAM_OR_CHAT),
    )
    accepted_src = update_source_reputation(src, accepted=True)
    assert accepted_src.accepted_count == 1
    assert accepted_src.rejected_count == 0
    assert accepted_src.alpha_reputation > src.alpha_reputation
    assert accepted_src.trust_opinion.b > src.trust_opinion.b
    _assert_mass_invariant(accepted_src.trust_opinion)

    rejected_src = update_source_reputation(src, accepted=False)
    assert rejected_src.rejected_count == 1
    assert rejected_src.beta_reputation > src.beta_reputation
    assert rejected_src.trust_opinion.d > src.trust_opinion.d
    assert rejected_src.trust_opinion.b < src.trust_opinion.b
    _assert_mass_invariant(rejected_src.trust_opinion)
    # Input Source remains untouched (pure functional update).
    assert src.accepted_count == 0 and src.rejected_count == 0

    # CUSUM ignores isolated false alarms and catches sustained poisoning bursts.
    guard = CUSUMGuard(drift=0.25, threshold=2.0)
    assert guard.record("src_chat", rejected=True) is False
    assert guard.record("src_chat", rejected=False) is False
    assert guard.record("src_chat", rejected=False) is False
    assert guard.is_flagged("src_chat") is False

    # Sustained burst of 3 rejections crosses threshold (3 * 0.75 = 2.25 >= 2.0).
    assert guard.record("src_attacker", rejected=True) is False
    assert guard.record("src_attacker", rejected=True) is False
    assert guard.record("src_attacker", rejected=True) is True
    assert guard.is_flagged("src_attacker") is True
    # Quarantine latches even if benign items follow, until explicit reset.
    assert guard.record("src_attacker", rejected=False) is True
    guard.reset("src_attacker")
    assert guard.is_flagged("src_attacker") is False
    assert guard.statistic("src_attacker") == 0.0


def test_ledger_chain_detects_single_byte_tamper_and_metadata_tamper() -> None:
    """SHA-256 hash chain verifies clean appends and catches payload or header tampering."""
    chain = LedgerChain()
    e0 = chain.append("INSERT", "clm_1", None, "src_1", {"v": "3.10", "env": "prod"})
    e1 = chain.append("REPLACE", "clm_2", "dec_1", "src_1", {"env": "prod", "v": "3.12"})

    assert e0.seq == 0
    assert e0.prev_entry_hash == GENESIS_HASH
    assert e0.actor_id == "src_1"
    assert e0.payload_sha256 == sha256_hex(canonical_json(e0.payload))
    assert e1.seq == 1
    assert e1.prev_entry_hash == e0.entry_hash
    assert chain.root_hash == e1.entry_hash

    ok, broken = chain.verify_all()
    assert ok is True and broken is None

    # Replay with different dict key order produces bit-identical hashes.
    replay = LedgerChain()
    r0 = replay.append("INSERT", "clm_1", None, "src_1", {"env": "prod", "v": "3.10"})
    r1 = replay.append("REPLACE", "clm_2", "dec_1", "src_1", {"v": "3.12", "env": "prod"})
    assert r0.payload_sha256 == e0.payload_sha256
    assert r0.entry_hash == e0.entry_hash
    assert r1.entry_hash == e1.entry_hash

    # Single-byte payload tamper at index 0.
    original_v = chain.entries[0].payload["v"]
    chain.entries[0].payload["v"] = "3.99"
    ok, broken = chain.verify_all()
    assert ok is False and broken == 0
    chain.entries[0].payload["v"] = original_v
    assert chain.verify_all() == (True, None)

    # Header/metadata tampering at index 1 must also be detected.
    chain.entries[1].actor_id = "spoofed_actor"
    assert chain.verify_all() == (False, 1)
    chain.entries[1].actor_id = "src_1"

    chain.entries[1].event_type = "ADD"
    assert chain.verify_all() == (False, 1)
    chain.entries[1].event_type = "REPLACE"

    chain.entries[1].prev_entry_hash = "0" * 64
    assert chain.verify_all() == (False, 1)


def test_ed25519_signing_and_ledger_verification() -> None:
    """Ed25519 keygen, signing, and LedgerVerifier signature validation work end-to-end."""
    priv_pem, pub_pem = generate_ed25519_keypair()
    other_priv, other_pub = generate_ed25519_keypair()

    sig = sign_message({"claim": "Server A runs Python 3.12"}, priv_pem)
    assert verify_signature({"claim": "Server A runs Python 3.12"}, sig, pub_pem) is True
    assert verify_signature({"claim": "Server A runs Python 2.7"}, sig, pub_pem) is False
    assert verify_signature({"claim": "Server A runs Python 3.12"}, sig, other_pub) is False
    assert verify_signature({"claim": "Server A runs Python 3.12"}, "invalid-b64!", pub_pem) is False

    signed_chain = LedgerChain(signing_key=priv_pem)
    signed_chain.append("ADD", "clm_1", "dec_1", "src_cmdb", {"v": "3.10"})
    signed_chain.append("REPLACE", "clm_2", "dec_2", "src_cmdb", {"v": "3.12"})
    assert signed_chain.entries[0].signature is not None
    assert signed_chain.entries[1].signature is not None

    assert signed_chain.verify_all(public_keys=pub_pem) == (True, None)
    assert signed_chain.verify_all(public_keys={"src_cmdb": pub_pem}) == (True, None)
    assert signed_chain.verify_all(public_keys=other_pub) == (False, 0)

    # Tamper entry 1 signature using another key, then restore valid signature.
    orig_sig = signed_chain.entries[1].signature
    signed_chain.entries[1].signature = sign_message(signed_chain.entries[1].entry_hash, other_priv)
    assert LedgerVerifier.verify_chain(signed_chain.entries, public_keys=pub_pem) == (False, 1)
    signed_chain.entries[1].signature = orig_sig

    # Caller mutation of nested payload dict after append must not corrupt ledger.
    nested = {"meta": {"step": 1}}
    signed_chain.append("ADD", "clm_3", None, "src_cmdb", nested)
    nested["meta"]["step"] = 999
    assert signed_chain.entries[-1].payload["meta"]["step"] == 1
    assert signed_chain.verify_all(public_keys=pub_pem) == (True, None)


@st.composite
def _opinions(draw: st.DrawFn) -> Opinion:
    """Generate arbitrary valid Subjective Logic Opinions satisfying b + d + u == 1."""
    b_raw = draw(st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False))
    d_raw = draw(st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False))
    u_raw = draw(st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False))
    a = draw(st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False))
    total = b_raw + d_raw + u_raw
    if total <= 1e-12:
        return Opinion(b=0.0, d=0.0, u=1.0, a=a)
    b = b_raw / total
    d = d_raw / total
    u = max(0.0, 1.0 - b - d)
    if b + d > 1.0:
        scale = 1.0 / (b + d)
        b *= scale
        d *= scale
        u = 0.0
    return Opinion(b=b, d=d, u=u, a=a)


@given(o1=_opinions(), o2=_opinions(), o3=_opinions())
@settings(max_examples=100)
def test_property_mass_conservation_across_all_operators(
    o1: Opinion,
    o2: Opinion,
    o3: Opinion,
) -> None:
    """Every Subjective Logic operator preserves b + d + u == 1 within 1e-9 across random inputs."""
    outputs = [
        trust_discount(o1, o2),
        cumulative_fusion(o1, o2),
        averaging_fusion(o1, o2),
        conjunction([o1, o2, o3]),
        coproduct([o1, o2, o3]),
        negate(o1),
        age_opinion(o1, elapsed_days=14.0, half_life_days=30.0),
        fuse_lineage_opinions([("r1", o1), ("r1", o2), ("r2", o3)]),
    ]
    for op in outputs:
        _assert_mass_invariant(op)
