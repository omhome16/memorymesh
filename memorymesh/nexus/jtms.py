"""Cycle-safe Well-Founded JTMS propagation, reinstatement, and shadow simulation."""

from __future__ import annotations

import copy
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

from memorymesh.domain.models import ClaimStatus, Justification, Opinion

_ELIGIBLE_JTMS_STATUSES = frozenset({ClaimStatus.ACTIVE, ClaimStatus.STALE_DEPENDENCY})
_MAX_PATHS_PER_TARGET = 16


def _build_opinion(b: float, d: float, u: float, a: float) -> Opinion:
    """Construct a valid Opinion with clamped components and conserved mass."""
    cb = min(1.0, max(0.0, float(b)))
    cd = min(1.0, max(0.0, float(d)))
    ca = min(1.0, max(0.0, float(a)))
    bd_total = cb + cd
    if bd_total > 1.0:
        cb /= bd_total
        cd /= bd_total
        cu = 0.0
    else:
        cu = max(0.0, 1.0 - bd_total)
    return Opinion(b=cb, d=cd, u=cu, a=ca)


def _conjunction_pair(o1: Opinion, o2: Opinion) -> Opinion:
    """Binomial Subjective Logic conjunction (AND) of two opinions."""
    a = o1.a * o2.a
    denom = 1.0 - a
    d = o1.d + o2.d - o1.d * o2.d
    if denom <= 1e-12:
        b = o1.b * o2.b
        u = o1.u * o2.u + o1.b * o2.u + o1.u * o2.b
    else:
        b = (
            o1.b * o2.b
            + ((1.0 - o1.a) * o2.a * o1.b * o2.u + o1.a * (1.0 - o2.a) * o1.u * o2.b)
            / denom
        )
        u = (
            o1.u * o2.u
            + ((1.0 - o2.a) * o1.b * o2.u + (1.0 - o1.a) * o1.u * o2.b) / denom
        )
    return _build_opinion(b, d, u, a)


def _coproduct_pair(o1: Opinion, o2: Opinion) -> Opinion:
    """Binomial Subjective Logic coproduct (OR) of two independent opinions."""
    a = o1.a + o2.a - o1.a * o2.a
    b = o1.b + o2.b - o1.b * o2.b
    if a <= 1e-12:
        d = o1.d * o2.d
        u = o1.u * o2.u + o1.d * o2.u + o1.u * o2.d
    else:
        d = (
            o1.d * o2.d
            + (o1.a * (1.0 - o2.a) * o1.d * o2.u + (1.0 - o1.a) * o2.a * o1.u * o2.d)
            / a
        )
        u = o1.u * o2.u + (o2.a * o1.d * o2.u + o1.a * o1.u * o2.d) / a
    return _build_opinion(b, d, u, a)


def _fold_opinions(
    opinions: list[Opinion], pair_fn: Callable[[Opinion, Opinion], Opinion]
) -> Opinion:
    """Fold a non-empty list of opinions left-to-right with a binary Subjective Logic operator."""
    acc = opinions[0]
    for nxt in opinions[1:]:
        acc = pair_fn(acc, nxt)
    return acc


def _discount_by_weight(op: Opinion, weight: float) -> Opinion:
    """Scale belief and disbelief by a justification propagation weight, shifting remainder to u."""
    w = min(1.0, max(0.0, float(weight)))
    b = w * op.b
    d = w * op.d
    return _build_opinion(b, d, 1.0 - b - d, op.a)


def _shift_belief_to_uncertainty(op: Opinion) -> Opinion:
    """Shift belief mass into uncertainty (b -> u) when a derived node loses support."""
    d = min(1.0, max(0.0, float(op.d)))
    return _build_opinion(0.0, d, 1.0 - d, op.a)


@dataclass
class JTMSNode:
    """In-memory JTMS dependency graph node linked to a reified epistemic claim."""

    claim_id: str
    is_grounded_premise: bool = True
    status: ClaimStatus = ClaimStatus.ACTIVE
    jtms_label: Literal["IN", "OUT"] = "IN"
    opinion: Opinion = field(
        default_factory=lambda: Opinion(b=0.8, d=0.05, u=0.15, a=0.5)
    )
    justifications: list[Justification] = field(default_factory=list)
    dependents: set[str] = field(default_factory=set)
    base_opinion: Opinion | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.base_opinion is None:
            self.base_opinion = self.opinion


class JTMSEngine:
    """Cycle-safe Well-Founded JTMS propagation, reinstatement, and shadow simulator."""

    def __init__(self, nodes: dict[str, JTMSNode], max_depth: int = 8) -> None:
        """Initialize the JTMS engine over a claim-ID-indexed node map."""
        self.nodes = nodes
        self.max_depth = max_depth

    def add_node(self, node: JTMSNode) -> None:
        """Register or replace a node in the dependency graph."""
        self.nodes[node.claim_id] = node

    def add_justification(self, justification: Justification) -> None:
        """Attach a justification clause to its target node and index reverse dependents."""
        target = self.nodes.get(justification.target_claim_id)
        if target is None:
            return
        target.justifications.append(justification)
        for dep_id in (*justification.in_claims, *justification.out_claims):
            if dep_id in self.nodes:
                self.nodes[dep_id].dependents.add(target.claim_id)

    def _build_adjacency(self) -> dict[str, set[str]]:
        """Build downstream dependency adjacency combining explicit sets and justification clauses."""
        adj: dict[str, set[str]] = {cid: set() for cid in self.nodes}
        for cid, node in self.nodes.items():
            for dep in node.dependents:
                if dep in self.nodes:
                    adj[cid].add(dep)
            for just in node.justifications:
                for src_id in (*just.in_claims, *just.out_claims):
                    if src_id in adj:
                        adj[src_id].add(cid)
        return adj

    def _collect_downstream_closure(
        self, seed_ids: list[str], adj: dict[str, set[str]]
    ) -> set[str]:
        """Collect bounded downstream blast radius via BFS up to self.max_depth hops."""
        closure: set[str] = set()
        queue: deque[tuple[str, int]] = deque()
        for sid in seed_ids:
            if sid in self.nodes and sid not in closure:
                closure.add(sid)
                queue.append((sid, 0))
        while queue:
            cid, depth = queue.popleft()
            if depth >= self.max_depth:
                continue
            for nxt in sorted(adj.get(cid, ())):
                if nxt in self.nodes and nxt not in closure:
                    closure.add(nxt)
                    queue.append((nxt, depth + 1))
        return closure

    def _is_justification_satisfied(
        self, just: Justification, active_in: set[str], blocked_out: set[str]
    ) -> bool:
        """Return True when all in_claims are active_in and no out_claims are in blocked_out."""
        for dep_id in just.in_claims:
            if dep_id not in self.nodes or dep_id not in active_in:
                return False
        for neg_id in just.out_claims:
            if neg_id in self.nodes and neg_id in blocked_out:
                return False
        return True

    def _positive_lfp(
        self,
        external_in: set[str],
        grounded_roots: set[str],
        eligible: set[str],
        blocked_out: set[str],
    ) -> tuple[set[str], dict[str, int]]:
        """Compute Monotonic Least Fixed Point over eligible nodes given blocked out_claims."""
        current_in = set(grounded_roots)
        levels: dict[str, int] = {cid: 0 for cid in grounded_roots}
        step = 1
        while True:
            known_in = current_in | external_in
            newly_in = [
                cid
                for cid in sorted(eligible - current_in)
                if any(
                    self._is_justification_satisfied(just, known_in, blocked_out)
                    for just in self.nodes[cid].justifications
                )
            ]
            if not newly_in:
                break
            for cid in newly_in:
                current_in.add(cid)
                levels[cid] = step
            step += 1
        return current_in, levels

    def _well_founded_induction(
        self,
        affected: set[str],
        forced_out: set[str],
    ) -> tuple[set[str], set[str], dict[str, int]]:
        """Run cycle-safe Well-Founded alternating fixed-point induction on affected nodes."""
        external_in = {
            cid
            for cid, node in self.nodes.items()
            if cid not in affected
            and cid not in forced_out
            and node.status == ClaimStatus.ACTIVE
            and node.jtms_label == "IN"
        }
        eligible = {
            cid
            for cid in affected
            if cid not in forced_out
            and self.nodes[cid].status in _ELIGIBLE_JTMS_STATUSES
        }
        grounded_roots = {
            cid
            for cid in eligible
            if self.nodes[cid].is_grounded_premise
            and self.nodes[cid].jtms_label == "IN"
        }
        has_internal_neg = any(
            neg_id in affected
            for cid in eligible
            for just in self.nodes[cid].justifications
            for neg_id in just.out_claims
        )
        if not has_internal_neg:
            final_in, levels = self._positive_lfp(
                external_in, grounded_roots, eligible, external_in
            )
            return final_in, external_in, levels

        upper = set(eligible)
        lower: set[str] = set()
        levels: dict[str, int] = {}
        while True:
            lower, levels = self._positive_lfp(
                external_in, grounded_roots, eligible, external_in | upper
            )
            new_upper, _ = self._positive_lfp(
                external_in, grounded_roots, eligible, external_in | lower
            )
            if new_upper == upper:
                break
            upper = new_upper
        return lower, external_in, levels

    def _supported_without(self, excluded_id: str, active_in: set[str]) -> set[str]:
        """Return active_in ancestors of excluded_id derivable without passing through it."""
        candidates: set[str] = set()
        queue: deque[str] = deque([excluded_id])
        while queue:
            cid = queue.popleft()
            node = self.nodes[cid]
            if cid != excluded_id and (node.is_grounded_premise or not node.justifications):
                continue
            for just in node.justifications:
                for dep_id in just.in_claims:
                    if dep_id != excluded_id and dep_id in active_in and dep_id not in candidates:
                        candidates.add(dep_id)
                        queue.append(dep_id)

        supported = {
            cid
            for cid in candidates
            if self.nodes[cid].is_grounded_premise or not self.nodes[cid].justifications
        }
        while True:
            newly_added = [
                cid
                for cid in sorted(candidates - supported)
                if any(
                    self._is_justification_satisfied(just, supported, active_in)
                    for just in self.nodes[cid].justifications
                )
            ]
            if not newly_added:
                return supported
            supported.update(newly_added)

    def _valid_acyclic_justifications(
        self, claim_id: str, active_in: set[str]
    ) -> list[Justification]:
        """Return satisfied justifications for claim_id whose in_claims do not cycle through it."""
        supported_without = self._supported_without(claim_id, active_in)
        return [
            just
            for just in self.nodes[claim_id].justifications
            if self._is_justification_satisfied(just, active_in, active_in)
            and all(dep_id in supported_without for dep_id in just.in_claims)
        ]

    def _topological_derived_order(
        self,
        derived_in: set[str],
        active_in: set[str],
        levels: dict[str, int],
    ) -> list[str]:
        """Order derived active nodes topologically, breaking mutual cycles deterministically."""
        if len(derived_in) <= 1:
            return sorted(derived_in)

        edges: dict[str, set[str]] = {cid: set() for cid in derived_in}
        in_degree: dict[str, int] = {cid: 0 for cid in derived_in}
        supported_cache: dict[str, set[str]] = {}
        for cid in sorted(derived_in):
            for just in self._valid_acyclic_justifications(cid, active_in):
                for dep_id in just.in_claims:
                    if dep_id not in derived_in or dep_id == cid:
                        continue
                    # Break mutual cycles where dep and cid both support each other.
                    dep_support = supported_cache.setdefault(
                        dep_id, self._supported_without(dep_id, active_in)
                    )
                    if cid in dep_support and (levels.get(dep_id, 0), dep_id) >= (
                        levels.get(cid, 0),
                        cid,
                    ):
                        continue
                    if cid not in edges[dep_id]:
                        edges[dep_id].add(cid)
                        in_degree[cid] += 1

        ready = sorted(cid for cid, deg in in_degree.items() if deg == 0)
        ordered: list[str] = []
        while ready:
            cid = ready.pop(0)
            ordered.append(cid)
            for nxt in sorted(edges[cid]):
                in_degree[nxt] -= 1
                if in_degree[nxt] == 0:
                    ready.append(nxt)
            ready.sort(key=lambda x: (levels.get(x, 0), x))
        if len(ordered) < len(derived_in):
            ordered.extend(
                sorted(derived_in - set(ordered), key=lambda x: (levels.get(x, 0), x))
            )
        return ordered

    def _recompute_with_active(self, claim_id: str, active_in: set[str]) -> Opinion:
        """Recompute conjunctive/disjunctive Subjective Logic opinion for claim_id."""
        node = self.nodes[claim_id]
        if node.jtms_label == "OUT" or node.status != ClaimStatus.ACTIVE:
            return _shift_belief_to_uncertainty(node.opinion)

        clause_opinions: list[Opinion] = []
        for just in self._valid_acyclic_justifications(claim_id, active_in):
            if just.in_claims:
                clause_op = _fold_opinions(
                    [self.nodes[dep_id].opinion for dep_id in just.in_claims],
                    _conjunction_pair,
                )
            else:
                clause_op = node.base_opinion or Opinion(b=0.75, d=0.05, u=0.20, a=0.5)
            clause_opinions.append(_discount_by_weight(clause_op, just.propagation_weight))

        if not clause_opinions:
            if node.is_grounded_premise:
                return node.opinion
            return _shift_belief_to_uncertainty(node.opinion)
        return _fold_opinions(clause_opinions, _coproduct_pair)

    def recompute_derived_opinion(self, claim_id: str) -> Opinion:
        """Recalculate and store the derived Subjective Logic opinion for claim_id."""
        if claim_id not in self.nodes:
            raise KeyError(f"Unknown claim_id: {claim_id}")
        active_in = {
            cid
            for cid, node in self.nodes.items()
            if node.status == ClaimStatus.ACTIVE and node.jtms_label == "IN"
        }
        opinion = self._recompute_with_active(claim_id, active_in)
        self.nodes[claim_id].opinion = opinion
        return opinion

    def propagate_change(self, seed_ids: list[str]) -> dict[str, dict[str, Any]]:
        """Propagate upstream status/label changes across the bounded downstream closure."""
        return self._propagate_change(seed_ids, forced_out=frozenset())

    def _propagate_change(
        self, seed_ids: list[str], forced_out: frozenset[str] | set[str]
    ) -> dict[str, dict[str, Any]]:
        """Execute bounded BFS, tentative OUT reset, well-founded LFP, and opinion update."""
        adj = self._build_adjacency()
        affected = self._collect_downstream_closure(seed_ids, adj)
        if not affected:
            return {}

        pre_states = {
            cid: (
                self.nodes[cid].status,
                self.nodes[cid].jtms_label,
                self.nodes[cid].opinion.projected_probability,
            )
            for cid in affected
        }

        final_in, external_in, levels = self._well_founded_induction(
            affected, set(forced_out)
        )
        active_in = final_in | external_in

        for cid in sorted(affected):
            node = self.nodes[cid]
            if cid in final_in:
                node.jtms_label = "IN"
                node.status = ClaimStatus.ACTIVE
            else:
                node.jtms_label = "OUT"
                if (
                    not node.is_grounded_premise
                    and node.status in _ELIGIBLE_JTMS_STATUSES
                ):
                    node.status = ClaimStatus.STALE_DEPENDENCY
                    node.opinion = _shift_belief_to_uncertainty(node.opinion)

        derived_set = {
            cid
            for cid in final_in
            if not self.nodes[cid].is_grounded_premise and self.nodes[cid].justifications
        }
        for cid in self._topological_derived_order(derived_set, active_in, levels):
            self.nodes[cid].opinion = self._recompute_with_active(cid, active_in)

        transitions: dict[str, dict[str, Any]] = {}
        for cid in sorted(affected):
            old_status, old_label, old_prob = pre_states[cid]
            node = self.nodes[cid]
            if node.status != old_status or node.jtms_label != old_label:
                transitions[cid] = {
                    "from_status": old_status.value,
                    "to_status": node.status.value,
                    "from_label": old_label,
                    "to_label": node.jtms_label,
                    "old_prob": round(old_prob, 6),
                    "new_prob": round(node.opinion.projected_probability, 6),
                    "event_action": (
                        "REINSTATES" if node.jtms_label == "IN" else "INVALIDATES"
                    ),
                }
        return transitions

    def _find_dependency_paths(
        self,
        seeds: list[str],
        targets: set[str],
        adj: dict[str, set[str]],
    ) -> dict[str, list[list[str]]]:
        """Collect cycle-safe simple dependency paths from hypothetical seeds to impacted nodes."""
        paths: dict[str, list[list[str]]] = {tid: [] for tid in sorted(targets)}
        if not targets:
            return paths
        expansions: dict[str, int] = {}
        queue: deque[list[str]] = deque([sid] for sid in seeds if sid in self.nodes)
        while queue:
            path = queue.popleft()
            tail = path[-1]
            if len(path) - 1 >= self.max_depth:
                continue
            for nxt in sorted(adj.get(tail, ())):
                if nxt in path or nxt not in self.nodes:
                    continue
                new_path = [*path, nxt]
                if nxt in paths and len(paths[nxt]) < _MAX_PATHS_PER_TARGET:
                    paths[nxt].append(new_path)
                seen_count = expansions.get(nxt, 0)
                if seen_count < _MAX_PATHS_PER_TARGET:
                    expansions[nxt] = seen_count + 1
                    queue.append(new_path)
        return paths

    def simulate_shadow(self, hypothetical_flip_out: list[str]) -> dict[str, Any]:
        """Run a non-mutating counterfactual blast-radius simulation on a deep copy."""
        shadow_nodes = copy.deepcopy(self.nodes)
        before_probs = {
            cid: node.opinion.projected_probability for cid, node in self.nodes.items()
        }
        valid_seeds = [cid for cid in hypothetical_flip_out if cid in shadow_nodes]
        forced_out = set(valid_seeds)

        for cid in valid_seeds:
            node = shadow_nodes[cid]
            node.jtms_label = "OUT"
            node.status = (
                ClaimStatus.SUPERSEDED
                if node.is_grounded_premise
                else ClaimStatus.STALE_DEPENDENCY
            )

        shadow_engine = JTMSEngine(shadow_nodes, max_depth=self.max_depth)
        transitions = shadow_engine._propagate_change(valid_seeds, forced_out=forced_out)

        delta_prob: dict[str, float] = {}
        for cid in sorted(shadow_nodes):
            if cid in forced_out:
                continue
            diff = round(shadow_nodes[cid].opinion.projected_probability - before_probs[cid], 6)
            if cid in transitions or abs(diff) > 1e-6:
                delta_prob[cid] = diff

        impacted_ids = sorted(set(transitions.keys()) | set(delta_prob.keys()))
        adj = shadow_engine._build_adjacency()
        justification_paths = shadow_engine._find_dependency_paths(
            valid_seeds, set(impacted_ids), adj
        )
        return {
            "hypothetical_flip_out": list(hypothetical_flip_out),
            "impacted_ids": impacted_ids,
            "transitions": transitions,
            "delta_prob": delta_prob,
            "justification_paths": justification_paths,
        }
