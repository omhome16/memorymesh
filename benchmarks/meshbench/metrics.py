"""Quantitative epistemic evaluation metrics for MeshBench."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from benchmarks.meshbench.baselines import EventOutcome, QueryOutcome, SystemScenarioTrace

__all__ = ["compute_ece", "compute_system_metrics"]


def compute_ece(
    confidences: Sequence[float],
    correctness: Sequence[float],
    *,
    num_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) over uniformly spaced confidence bins."""
    n = len(confidences)
    if n == 0 or n != len(correctness):
        return 0.0

    ece = 0.0
    for b_idx in range(num_bins):
        low = b_idx / num_bins
        high = (b_idx + 1) / num_bins
        indices = [
            i
            for i, c in enumerate(confidences)
            if (low <= c <= high if b_idx == num_bins - 1 else low <= c < high)
        ]
        if not indices:
            continue
        avg_conf = sum(confidences[i] for i in indices) / len(indices)
        avg_acc = sum(correctness[i] for i in indices) / len(indices)
        ece += (len(indices) / n) * abs(avg_acc - avg_conf)
    return round(float(ece), 6)


def _compute_f1(expected: set[tuple[str, int, str]], predicted: set[tuple[str, int, str]]) -> float:
    if not expected and not predicted:
        return 1.0
    tp = len(expected & predicted)
    denom = 2 * tp + len(predicted - expected) + len(expected - predicted)
    return round(float((2 * tp) / denom), 6) if denom > 0 else 0.0


def compute_system_metrics(traces: Sequence[SystemScenarioTrace]) -> dict[str, Any]:
    """Aggregate all 10 MeshBench metrics across a system's scenario traces."""
    events: list[EventOutcome] = []
    queries: list[QueryOutcome] = []
    latencies: list[float] = []
    exp_stale: set[tuple[str, int, str]] = set()
    pred_stale: set[tuple[str, int, str]] = set()
    exp_reinstate: set[tuple[str, int, str]] = set()
    pred_reinstate: set[tuple[str, int, str]] = set()

    for tr in traces:
        latencies.extend(tr.latencies_ms)
        queries.extend(tr.query_outcomes)
        for ev in tr.event_outcomes:
            events.append(ev)
            for s in ev.expected_stale_subjects:
                exp_stale.add((tr.scenario_id, ev.step, s.strip().lower()))
            for s in ev.predicted_stale_subjects:
                pred_stale.add((tr.scenario_id, ev.step, s.strip().lower()))
            for s in ev.expected_reinstated_subjects:
                exp_reinstate.add((tr.scenario_id, ev.step, s.strip().lower()))
            for s in ev.predicted_reinstated_subjects:
                pred_reinstate.add((tr.scenario_id, ev.step, s.strip().lower()))

    # 1. Contradiction F1
    tp = sum(1 for e in events if e.expected_contradiction and e.predicted_contradiction)
    fp = sum(1 for e in events if not e.expected_contradiction and e.predicted_contradiction)
    fn = sum(1 for e in events if e.expected_contradiction and not e.predicted_contradiction)
    contra_denom = 2 * tp + fp + fn
    contradiction_f1 = round((2 * tp) / contra_denom, 6) if contra_denom > 0 else 0.0

    # 2. Action accuracy & 3. Destructive error rate
    total_events = len(events)
    action_accuracy = (
        round(sum(1 for e in events if e.predicted_action == e.expected_action) / total_events, 6)
        if total_events > 0
        else 0.0
    )
    destructive_error_rate = (
        round(sum(1 for e in events if e.destructive_error) / total_events, 6)
        if total_events > 0
        else 0.0
    )

    # 4. Stale memory leakage rate
    total_queries = len(queries)
    stale_memory_leakage_rate = (
        round(sum(1 for q in queries if q.has_stale_leak) / total_queries, 6)
        if total_queries > 0
        else 0.0
    )

    # 5. Cascade F1 & 6. Reinstatement accuracy
    cascade_f1 = _compute_f1(exp_stale, pred_stale)
    reinstatement_accuracy = (
        round(len(exp_reinstate & pred_reinstate) / len(exp_reinstate), 6)
        if exp_reinstate
        else 1.0
    )

    # 7. Bi-temporal audit exact match
    audit_qs = [q for q in queries if q.is_bitemporal_audit]
    bitemporal_audit_em = (
        round(sum(1 for q in audit_qs if q.is_correct and not q.has_stale_leak) / len(audit_qs), 6)
        if audit_qs
        else 0.0
    )

    # 8. Expected Calibration Error (ECE)
    confs = [float(q.top_confidence) for q in queries]
    accs = [1.0 if (q.is_correct and not q.has_stale_leak) else 0.0 for q in queries]
    ece = compute_ece(confs, accs)

    # 9-10. Latency p50 / p95
    if latencies:
        arr = np.asarray(latencies, dtype=np.float64)
        p50_ms = round(float(np.percentile(arr, 50)), 3)
        p95_ms = round(float(np.percentile(arr, 95)), 3)
    else:
        p50_ms = 0.0
        p95_ms = 0.0

    return {
        "contradiction_f1": contradiction_f1,
        "action_accuracy": action_accuracy,
        "destructive_error_rate": destructive_error_rate,
        "stale_memory_leakage_rate": stale_memory_leakage_rate,
        "cascade_f1": cascade_f1,
        "reinstatement_accuracy": reinstatement_accuracy,
        "bitemporal_audit_em": bitemporal_audit_em,
        "ece": ece,
        "p50_ms": p50_ms,
        "p95_ms": p95_ms,
        "events_evaluated": total_events,
        "queries_evaluated": total_queries,
    }
