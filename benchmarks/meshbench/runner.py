"""MeshBench ablation and baseline evaluation suite runner."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from benchmarks.meshbench.baselines import ALL_SYSTEMS, run_system_on_scenario
from benchmarks.meshbench.generator import generate_scenarios
from benchmarks.meshbench.metrics import compute_system_metrics

__all__ = ["run_meshbench_suite"]


def run_meshbench_suite(
    num_scenarios: int = 8,
    seed: int = 42,
    save_path: str | Path | None = None,
    systems: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run all MeshBench baselines and MemoryMesh ablations across seeded synthetic worlds."""
    scenarios = generate_scenarios(num_scenarios=num_scenarios, seed=seed)
    target_systems = list(systems) if systems is not None else list(ALL_SYSTEMS)

    systems_report: dict[str, dict[str, Any]] = {}
    for system_name in target_systems:
        traces = [run_system_on_scenario(system_name, sc) for sc in scenarios]
        systems_report[system_name] = compute_system_metrics(traces)

    deltas_vs_naive_rag: dict[str, float] = {}
    if "memorymesh" in systems_report and "naive_vector_rag" in systems_report:
        mm = systems_report["memorymesh"]
        rag = systems_report["naive_vector_rag"]
        for metric in (
            "contradiction_f1",
            "action_accuracy",
            "destructive_error_rate",
            "stale_memory_leakage_rate",
            "cascade_f1",
            "reinstatement_accuracy",
            "bitemporal_audit_em",
            "ece",
        ):
            deltas_vs_naive_rag[metric] = round(float(mm[metric]) - float(rag[metric]), 6)

    report = {
        "benchmark": "MeshBench",
        "version": "1.0",
        "num_scenarios": num_scenarios,
        "seed": seed,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "systems": systems_report,
        "deltas_vs_naive_rag": deltas_vs_naive_rag,
    }

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def _main() -> None:
    parser = argparse.ArgumentParser(description="Run MeshBench evaluation & ablation suite.")
    parser.add_argument("--scenarios", type=int, default=8, help="Number of synthetic scenarios.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    parser.add_argument("--save", type=str, default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    report = run_meshbench_suite(
        num_scenarios=args.scenarios,
        seed=args.seed,
        save_path=args.save,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    _main()
