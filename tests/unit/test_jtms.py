"""Unit tests for Cycle-Safe Well-Founded JTMS propagation & shadow simulation."""

from __future__ import annotations

import copy

from memorymesh.domain.models import ClaimStatus, Justification, Opinion
from memorymesh.nexus.jtms import JTMSEngine, JTMSNode


def make_node(
    cid: str,
    grounded: bool = True,
    b: float = 0.88,
    d: float = 0.0,
    a: float = 0.5,
    status: ClaimStatus = ClaimStatus.ACTIVE,
    jtms_label: str = "IN",
) -> JTMSNode:
    """Create a JTMSNode fixture with conserved Subjective Logic opinion mass."""
    u = round(max(0.0, 1.0 - b - d), 6)
    return JTMSNode(
        claim_id=cid,
        is_grounded_premise=grounded,
        status=status,
        jtms_label=jtms_label,
        opinion=Opinion(b=b, d=d, u=u, a=a),
    )


def test_three_hop_cascade_and_reinstatement() -> None:
    nodes = {
        "e1": make_node("e1", True, 0.90),
        "e2": make_node("e2", True, 0.92),
        "e3": make_node("e3", False, 0.82),
        "e4": make_node("e4", False, 0.80),
    }
    nodes["e3"].justifications = [
        Justification(just_id="j1", target_claim_id="e3", in_claims=["e1", "e2"], out_claims=[])
    ]
    nodes["e4"].justifications = [
        Justification(just_id="j2", target_claim_id="e4", in_claims=["e3"], out_claims=[])
    ]
    nodes["e1"].dependents.add("e3")
    nodes["e2"].dependents.add("e3")
    nodes["e3"].dependents.add("e4")

    eng = JTMSEngine(nodes)
    # Supersede e1 -> e3 and e4 must flip to STALE_DEPENDENCY and shift b -> u.
    nodes["e1"].status = ClaimStatus.SUPERSEDED
    nodes["e1"].jtms_label = "OUT"
    trans = eng.propagate_change(["e1"])
    assert nodes["e3"].status == ClaimStatus.STALE_DEPENDENCY
    assert nodes["e4"].status == ClaimStatus.STALE_DEPENDENCY
    assert nodes["e3"].jtms_label == "OUT"
    assert nodes["e4"].jtms_label == "OUT"
    assert nodes["e3"].opinion.b == 0.0
    assert nodes["e3"].opinion.u == 1.0
    assert "e3" in trans and "e4" in trans

    # Reinstate e1 -> e3 & e4 automatically reinstate and recompute opinions.
    nodes["e1"].status = ClaimStatus.ACTIVE
    nodes["e1"].jtms_label = "IN"
    trans_reinstate = eng.propagate_change(["e1"])
    assert nodes["e3"].status == ClaimStatus.ACTIVE
    assert nodes["e4"].status == ClaimStatus.ACTIVE
    assert nodes["e3"].jtms_label == "IN"
    assert nodes["e4"].jtms_label == "IN"
    assert "e3" in trans_reinstate and "e4" in trans_reinstate
    expected_p3 = nodes["e1"].opinion.projected_probability * nodes["e2"].opinion.projected_probability
    assert abs(nodes["e3"].opinion.projected_probability - expected_p3) < 1e-5
    assert abs(nodes["e4"].opinion.projected_probability - expected_p3) < 1e-5


def test_cycle_collapses_when_external_root_fails_and_shadow_does_not_mutate() -> None:
    nodes = {
        "r": make_node("r", True),
        "a": make_node("a", False),
        "b": make_node("b", False),
    }
    nodes["a"].justifications = [
        Justification(just_id="ja1", target_claim_id="a", in_claims=["r"], out_claims=[]),
        Justification(just_id="ja2", target_claim_id="a", in_claims=["b"], out_claims=[]),
    ]
    nodes["b"].justifications = [
        Justification(just_id="jb1", target_claim_id="b", in_claims=["a"], out_claims=[])
    ]
    nodes["r"].dependents.add("a")
    nodes["a"].dependents.add("b")
    nodes["b"].dependents.add("a")

    eng = JTMSEngine(nodes)
    snapshot = copy.deepcopy(nodes)
    shadow = eng.simulate_shadow(["r"])
    assert "a" in shadow["impacted_ids"] and "b" in shadow["impacted_ids"]
    assert "a" in shadow["transitions"] and "b" in shadow["transitions"]
    assert shadow["delta_prob"]["a"] < 0.0
    assert shadow["delta_prob"]["b"] < 0.0
    assert ["r", "a"] in shadow["justification_paths"]["a"]
    assert ["r", "a", "b"] in shadow["justification_paths"]["b"]
    # Shadow simulation must not mutate real graph.
    assert nodes["a"].status == ClaimStatus.ACTIVE
    assert nodes == snapshot

    nodes["r"].status = ClaimStatus.SUPERSEDED
    nodes["r"].jtms_label = "OUT"
    eng.propagate_change(["r"])
    assert nodes["a"].status == ClaimStatus.STALE_DEPENDENCY
    assert nodes["b"].status == ClaimStatus.STALE_DEPENDENCY
    assert nodes["a"].jtms_label == "OUT"
    assert nodes["b"].jtms_label == "OUT"


def test_disjunctive_alternate_justification_resilience_and_opinion_recompute() -> None:
    nodes = {
        "e1": make_node("e1", True, b=0.90),
        "e2": make_node("e2", True, b=0.80),
        "c": make_node("c", False, b=0.80),
        "d": make_node("d", False, b=0.80),
    }
    nodes["c"].justifications = [
        Justification(just_id="jc1", target_claim_id="c", in_claims=["e1"], out_claims=[]),
        Justification(just_id="jc2", target_claim_id="c", in_claims=["e2"], out_claims=[]),
    ]
    nodes["d"].justifications = [
        Justification(just_id="jd1", target_claim_id="d", in_claims=["c"], out_claims=[])
    ]
    nodes["e1"].dependents.add("c")
    nodes["e2"].dependents.add("c")
    nodes["c"].dependents.add("d")

    eng = JTMSEngine(nodes)
    initial_c_op = eng.recompute_derived_opinion("c")
    p1 = nodes["e1"].opinion.projected_probability
    p2 = nodes["e2"].opinion.projected_probability
    expected_or = p1 + p2 - p1 * p2
    assert abs(initial_c_op.projected_probability - expected_or) < 1e-5

    # Supersede e1 -> c stays ACTIVE via alternate justification e2, opinion drops to e2's level.
    nodes["e1"].status = ClaimStatus.SUPERSEDED
    nodes["e1"].jtms_label = "OUT"
    trans = eng.propagate_change(["e1"])
    assert nodes["c"].status == ClaimStatus.ACTIVE
    assert nodes["d"].status == ClaimStatus.ACTIVE
    assert "c" not in trans
    assert "d" not in trans
    assert abs(nodes["c"].opinion.projected_probability - p2) < 1e-5
    assert abs(nodes["d"].opinion.projected_probability - p2) < 1e-5


def test_recompute_derived_opinion_weighted_and_disbelief_preservation() -> None:
    nodes = {
        "p1": make_node("p1", True, b=0.80, d=0.10),
        "p2": make_node("p2", True, b=0.70, d=0.05),
        "c": make_node("c", False, b=0.50),
    }
    nodes["c"].justifications = [
        Justification(
            just_id="jw",
            target_claim_id="c",
            in_claims=["p1", "p2"],
            out_claims=[],
            propagation_weight=0.5,
        )
    ]
    eng = JTMSEngine(nodes)
    op = eng.recompute_derived_opinion("c")
    assert abs((op.b + op.d + op.u) - 1.0) < 1e-6
    assert op.b < 0.50  # discounted by weight 0.5 and conjunction

    # When c loses support, belief shifts to uncertainty while preserving d.
    nodes["p1"].status = ClaimStatus.REJECTED
    nodes["p1"].jtms_label = "OUT"
    eng.propagate_change(["p1"])
    assert nodes["c"].status == ClaimStatus.STALE_DEPENDENCY
    assert nodes["c"].opinion.b == 0.0
    assert abs(nodes["c"].opinion.d - op.d) < 1e-6
    assert abs((nodes["c"].opinion.b + nodes["c"].opinion.d + nodes["c"].opinion.u) - 1.0) < 1e-6


def test_bounded_bfs_respects_max_depth() -> None:
    nodes = {"n0": make_node("n0", True, b=0.90)}
    for idx in range(1, 11):
        cid = f"n{idx}"
        prev = f"n{idx - 1}"
        nodes[cid] = make_node(cid, False, b=0.85)
        nodes[cid].justifications = [
            Justification(just_id=f"j{idx}", target_claim_id=cid, in_claims=[prev], out_claims=[])
        ]
        nodes[prev].dependents.add(cid)

    eng = JTMSEngine(nodes, max_depth=8)
    nodes["n0"].status = ClaimStatus.SUPERSEDED
    nodes["n0"].jtms_label = "OUT"
    trans = eng.propagate_change(["n0"])

    for idx in range(1, 9):
        assert nodes[f"n{idx}"].status == ClaimStatus.STALE_DEPENDENCY
        assert f"n{idx}" in trans
    # Depth 9 and 10 are outside bounded max_depth=8.
    assert nodes["n9"].status == ClaimStatus.ACTIVE
    assert nodes["n10"].status == ClaimStatus.ACTIVE


def test_non_monotonic_out_claims_and_negative_cycle_termination() -> None:
    nodes = {
        "base": make_node("base", True, b=0.90),
        "blocker": make_node("blocker", True, b=0.85, status=ClaimStatus.SUPERSEDED, jtms_label="OUT"),
        "guarded": make_node("guarded", False, b=0.80),
        "neg_self": make_node("neg_self", False, b=0.80),
    }
    nodes["guarded"].justifications = [
        Justification(
            just_id="jg",
            target_claim_id="guarded",
            in_claims=["base"],
            out_claims=["blocker"],
        )
    ]
    nodes["neg_self"].justifications = [
        Justification(
            just_id="jns",
            target_claim_id="neg_self",
            in_claims=["base"],
            out_claims=["neg_self"],
        )
    ]
    nodes["base"].dependents.update({"guarded", "neg_self"})
    nodes["blocker"].dependents.add("guarded")

    eng = JTMSEngine(nodes)
    # Blocker activates -> guarded flips STALE_DEPENDENCY; self-defeating neg_self collapses safely to OUT.
    nodes["blocker"].status = ClaimStatus.ACTIVE
    nodes["blocker"].jtms_label = "IN"
    eng.propagate_change(["blocker", "base"])
    assert nodes["guarded"].status == ClaimStatus.STALE_DEPENDENCY
    assert nodes["neg_self"].status == ClaimStatus.STALE_DEPENDENCY
    assert nodes["neg_self"].jtms_label == "OUT"

    # Blocker retracted -> guarded reinstates automatically.
    nodes["blocker"].status = ClaimStatus.SUPERSEDED
    nodes["blocker"].jtms_label = "OUT"
    eng.propagate_change(["blocker"])
    assert nodes["guarded"].status == ClaimStatus.ACTIVE
    assert nodes["guarded"].jtms_label == "IN"


def test_shadow_simulation_on_derived_intermediate_node_stays_isolated() -> None:
    nodes = {
        "e1": make_node("e1", True, b=0.90),
        "e2": make_node("e2", False, b=0.90),
        "e3": make_node("e3", False, b=0.90),
    }
    nodes["e2"].justifications = [
        Justification(just_id="j2", target_claim_id="e2", in_claims=["e1"], out_claims=[])
    ]
    nodes["e3"].justifications = [
        Justification(just_id="j3", target_claim_id="e3", in_claims=["e2"], out_claims=[])
    ]
    eng = JTMSEngine(nodes)
    shadow = eng.simulate_shadow(["e2"])
    assert shadow["impacted_ids"] == ["e3"]
    assert shadow["transitions"]["e3"]["to_status"] == ClaimStatus.STALE_DEPENDENCY.value
    assert ["e2", "e3"] in shadow["justification_paths"]["e3"]
    assert nodes["e2"].status == ClaimStatus.ACTIVE
    assert nodes["e3"].status == ClaimStatus.ACTIVE


def test_superseded_and_disputed_semantics() -> None:
    nodes = {
        "r": make_node("r", True, b=0.90),
        "c_rej": make_node("c_rej", False, b=0.80, status=ClaimStatus.REJECTED, jtms_label="OUT"),
        "c_ok": make_node("c_ok", False, b=0.80),
    }
    nodes["c_rej"].justifications = [
        Justification(just_id="jr", target_claim_id="c_rej", in_claims=["r"], out_claims=[])
    ]
    nodes["c_ok"].justifications = [
        Justification(just_id="jo", target_claim_id="c_ok", in_claims=["r"], out_claims=[])
    ]
    eng = JTMSEngine(nodes)

    # Even when r propagates, REJECTED derived claim must never resurrect.
    eng.propagate_change(["r"])
    assert nodes["c_rej"].status == ClaimStatus.REJECTED
    assert nodes["c_rej"].jtms_label == "OUT"
    assert nodes["c_ok"].status == ClaimStatus.ACTIVE

    # DISPUTED upstream premise must invalidate dependents.
    nodes["r"].status = ClaimStatus.DISPUTED
    eng.propagate_change(["r"])
    assert nodes["r"].jtms_label == "OUT"
    assert nodes["c_ok"].status == ClaimStatus.STALE_DEPENDENCY


def test_topological_opinion_recompute_handles_shortcut_triangles_and_mutual_cycles() -> None:
    # Shortcut triangle where derived target "a" sorts alphabetically before intermediate "x".
    nodes = {
        "r": make_node("r", True, b=0.90),
        "x": make_node("x", False, b=0.10, status=ClaimStatus.STALE_DEPENDENCY, jtms_label="OUT"),
        "a": make_node("a", False, b=0.10, status=ClaimStatus.STALE_DEPENDENCY, jtms_label="OUT"),
    }
    nodes["x"].justifications = [
        Justification(just_id="jx", target_claim_id="x", in_claims=["r"], out_claims=[])
    ]
    nodes["a"].justifications = [
        Justification(just_id="ja1", target_claim_id="a", in_claims=["r"], out_claims=[]),
        Justification(just_id="ja2", target_claim_id="a", in_claims=["x"], out_claims=[]),
    ]
    eng = JTMSEngine(nodes)
    eng.propagate_change(["r"])
    assert nodes["x"].status == ClaimStatus.ACTIVE
    assert nodes["a"].status == ClaimStatus.ACTIVE
    pr = nodes["r"].opinion.projected_probability
    expected_a = pr + pr - pr * pr
    assert abs(nodes["x"].opinion.projected_probability - pr) < 1e-5
    assert abs(nodes["a"].opinion.projected_probability - expected_a) < 1e-5

    # Mutual cycle with distinct external roots terminates and preserves mass conservation.
    cyc = {
        "r1": make_node("r1", True, b=0.80),
        "r2": make_node("r2", True, b=0.70),
        "m1": make_node("m1", False, b=0.50),
        "m2": make_node("m2", False, b=0.50),
    }
    cyc["m1"].justifications = [
        Justification(just_id="j1", target_claim_id="m1", in_claims=["r1"], out_claims=[]),
        Justification(just_id="j2", target_claim_id="m1", in_claims=["m2"], out_claims=[]),
    ]
    cyc["m2"].justifications = [
        Justification(just_id="j3", target_claim_id="m2", in_claims=["r2"], out_claims=[]),
        Justification(just_id="j4", target_claim_id="m2", in_claims=["m1"], out_claims=[]),
    ]
    cyc_eng = JTMSEngine(cyc)
    cyc_eng.propagate_change(["r1", "r2"])
    for nid in ("m1", "m2"):
        op = cyc[nid].opinion
        assert cyc[nid].status == ClaimStatus.ACTIVE
        assert abs((op.b + op.d + op.u) - 1.0) < 1e-6

