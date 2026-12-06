"use client";

import React, { useState } from "react";
import { BarChart3, Cpu, Play, RefreshCw, Zap } from "lucide-react";
import { runBenchmarks } from "@/lib/api";
import type { MeshBenchReport, TelemetryResponse } from "@/lib/types";

interface MeshBenchLabProps {
  telemetry: TelemetryResponse | null;
  benchmarkReport: MeshBenchReport | null;
  onBenchmarkComplete: (report: MeshBenchReport) => void;
  onRefreshTelemetry: () => Promise<void>;
}

const SYSTEM_LABELS: Record<string, string> = {
  memorymesh: "MemoryMesh (Full)",
  naive_vector_rag: "Naive Vector RAG",
  append_only_graphrag: "Append-Only GraphRAG",
  mem0_style: "Mem0-Style",
  graphiti_style: "Graphiti-Style",
  no_subjective_logic: "Without Trust Calibration",
  no_context_frames: "Without Context Scoping",
  no_jtms: "Without Cascade Rules",
  always_accept_newest: "Naive Accept-Newest",
};

const SYSTEM_ORDER = [
  "memorymesh",
  "naive_vector_rag",
  "append_only_graphrag",
  "mem0_style",
  "graphiti_style",
  "no_subjective_logic",
  "no_context_frames",
  "no_jtms",
  "always_accept_newest",
];

function pctText(val: number): string {
  return `${(val * 100).toFixed(1)}%`;
}

export function MeshBenchLab({
  telemetry,
  benchmarkReport,
  onBenchmarkComplete,
  onRefreshTelemetry,
}: MeshBenchLabProps) {
  const [numScenarios, setNumScenarios] = useState(8);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const report = benchmarkReport ?? telemetry?.last_benchmark_report ?? null;

  async function handleRunBench() {
    setRunning(true);
    setError(null);
    try {
      const res = await runBenchmarks({ num_scenarios: numScenarios, seed: 42 });
      onBenchmarkComplete(res);
      await onRefreshTelemetry();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Benchmark failed");
    } finally {
      setRunning(false);
    }
  }

  const orderedSystems = report
    ? [
        ...SYSTEM_ORDER.filter((s) => s in report.systems),
        ...Object.keys(report.systems).filter((s) => !SYSTEM_ORDER.includes(s)),
      ]
    : [];

  return (
    <div className="space-y-4">
      <div className="space-y-3 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-semibold text-[var(--ink-primary)]">
              Accuracy &amp; Leak Benchmarks (MeshBench)
            </h3>
            <p className="text-[11px] text-[var(--ink-secondary)]">
              Tests conflict handling, stale-memory leaks, cascading updates, and past audits.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <label className="flex items-center gap-1 text-xs text-[var(--ink-secondary)]">
              Scenarios
              <input
                type="number"
                min={1}
                max={50}
                value={numScenarios}
                onChange={(e) =>
                  setNumScenarios(Math.max(1, Math.min(50, Number(e.target.value) || 8)))
                }
                className="w-12 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1 font-mono text-xs text-[var(--ink-primary)]"
              />
            </label>
            <button
              type="button"
              disabled={running}
              onClick={() => void handleRunBench()}
              className="inline-flex items-center gap-1.5 rounded-lg bg-[var(--ink-primary)] px-3 py-1.5 text-xs font-medium text-[var(--bg-surface)] transition hover:opacity-85 disabled:opacity-40"
            >
              <Play className="h-3 w-3" />
              {running ? "Running..." : "Run MeshBench"}
            </button>
          </div>
        </div>

        {error ? (
          <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-2.5 text-xs text-rose-700 dark:text-rose-300">
            {error}
          </div>
        ) : null}

        {report ? (
          <div className="space-y-3">
            <div className="grid grid-cols-3 gap-2">
              <div className="rounded-xl border border-emerald-500/20 bg-emerald-500/10 p-2.5">
                <div className="text-[10px] font-medium text-emerald-700 dark:text-emerald-300">
                  Action Accuracy
                </div>
                <div className="mt-0.5 font-mono text-lg font-semibold text-[var(--ink-primary)] tabular-nums">
                  {pctText(report.systems.memorymesh?.action_accuracy ?? 0)}
                </div>
              </div>
              <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--accent-soft)] p-2.5">
                <div className="text-[10px] font-medium text-[var(--accent-primary)]">
                  MemoryMesh Leaks
                </div>
                <div className="mt-0.5 font-mono text-lg font-semibold text-[var(--ink-primary)] tabular-nums">
                  {pctText(report.systems.memorymesh?.stale_memory_leakage_rate ?? 0)}
                </div>
              </div>
              <div className="rounded-xl border border-rose-500/20 bg-rose-500/10 p-2.5">
                <div className="text-[10px] font-medium text-rose-700 dark:text-rose-300">
                  Naive RAG Leaks
                </div>
                <div className="mt-0.5 font-mono text-lg font-semibold text-rose-700 dark:text-rose-300 tabular-nums">
                  {pctText(report.systems.naive_vector_rag?.stale_memory_leakage_rate ?? 0)}
                </div>
              </div>
            </div>

            <div className="overflow-x-auto rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 py-1">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-[var(--border-hairline)] text-[10px] font-medium text-[var(--ink-muted)]">
                  <tr>
                    <th className="py-2 pr-2">System</th>
                    <th className="px-2 py-2 text-right">Action Acc</th>
                    <th className="px-2 py-2 text-right">Leaks</th>
                    <th className="px-2 py-2 text-right">Cascade F1</th>
                    <th className="pl-2 py-2 text-right">Time Audit</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--border-hairline)] font-mono tabular-nums">
                  {orderedSystems.map((sysKey) => {
                    const m = report.systems[sysKey];
                    const isMM = sysKey === "memorymesh";
                    return (
                      <tr key={sysKey} className={isMM ? "bg-emerald-500/10 font-semibold" : ""}>
                        <td className="py-2 pr-2 font-sans font-medium text-[var(--ink-primary)]">
                          {SYSTEM_LABELS[sysKey] ?? sysKey}
                        </td>
                        <td className="px-2 py-2 text-right text-emerald-700 dark:text-emerald-300">
                          {pctText(m.action_accuracy)}
                        </td>
                        <td
                          className={`px-2 py-2 text-right ${
                            m.stale_memory_leakage_rate === 0
                              ? "text-emerald-700 dark:text-emerald-300"
                              : "text-rose-700 dark:text-rose-300"
                          }`}
                        >
                          {pctText(m.stale_memory_leakage_rate)}
                        </td>
                        <td className="px-2 py-2 text-right text-[var(--ink-primary)]">
                          {pctText(m.cascade_f1)}
                        </td>
                        <td className="pl-2 py-2 text-right text-[var(--ink-primary)]">
                          {pctText(m.bitemporal_audit_em)}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        ) : (
          <div className="rounded-xl border border-dashed border-[var(--border-hairline)] bg-[var(--bg-surface)] p-5 text-center">
            <BarChart3 className="mx-auto mb-1.5 h-5 w-5 text-[var(--ink-muted)]" />
            <p className="text-xs font-medium text-[var(--ink-primary)]">
              Compare MemoryMesh against standard RAG baselines
            </p>
            <p className="mt-1 text-[11px] text-[var(--ink-secondary)]">
              Click Run MeshBench to score accuracy, stale leaks, and historical audits across {numScenarios} scenarios.
            </p>
          </div>
        )}
      </div>

      {/* Live Groq & Hardware Telemetry */}
      <div className="space-y-3 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-4">
        <div className="flex items-center justify-between">
          <h4 className="text-xs font-semibold text-[var(--ink-primary)]">
            AI Routing &amp; Store Health
          </h4>
          <button
            type="button"
            onClick={() => void onRefreshTelemetry()}
            className="inline-flex items-center gap-1 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1 text-[11px] font-medium text-[var(--ink-secondary)] transition hover:text-[var(--ink-primary)]"
          >
            <RefreshCw className="h-3 w-3" />
            Refresh
          </button>
        </div>

        {telemetry ? (
          <div className="grid gap-3 sm:grid-cols-2">
            <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3">
              <div className="mb-2 flex items-center justify-between">
                <span className="inline-flex items-center gap-1 text-xs font-medium text-[var(--ink-primary)]">
                  <Zap className="h-3.5 w-3.5 text-[var(--accent-primary)]" />
                  Groq / Cloud Calls
                </span>
                <span className="font-mono text-[10px] text-[var(--ink-muted)] tabular-nums">
                  p50 {telemetry.llm.overall_p50_ms.toFixed(0)}ms
                </span>
              </div>
              <div className="grid grid-cols-3 gap-2 font-mono text-xs tabular-nums">
                <div>
                  <div className="text-[10px] text-[var(--ink-muted)]">Live</div>
                  <div className="font-semibold text-[var(--ink-primary)]">
                    {telemetry.llm.live_calls}
                  </div>
                </div>
                <div>
                  <div className="text-[10px] text-[var(--ink-muted)]">Tokens</div>
                  <div className="font-semibold text-[var(--ink-primary)]">
                    {telemetry.llm.total_tokens.toLocaleString()}
                  </div>
                </div>
                <div>
                  <div className="text-[10px] text-[var(--ink-muted)]">Failed</div>
                  <div className="font-semibold text-emerald-700 dark:text-emerald-300">
                    {telemetry.llm.failed_calls}
                  </div>
                </div>
              </div>
            </div>

            <div className="rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3">
              <div className="mb-2 flex items-center justify-between">
                <span className="inline-flex items-center gap-1 text-xs font-medium text-[var(--ink-primary)]">
                  <Cpu className="h-3.5 w-3.5 text-emerald-600 dark:text-emerald-400" />
                  Local Store
                </span>
                <span className="font-mono text-[10px] text-[var(--ink-muted)]">
                  {telemetry.local_ml.device}
                </span>
              </div>
              <div className="grid grid-cols-3 gap-2 font-mono text-xs tabular-nums">
                <div>
                  <div className="text-[10px] text-[var(--ink-muted)]">Beliefs</div>
                  <div className="font-semibold text-[var(--ink-primary)]">
                    {telemetry.store.claims}
                  </div>
                </div>
                <div>
                  <div className="text-[10px] text-[var(--ink-muted)]">Decisions</div>
                  <div className="font-semibold text-[var(--ink-primary)]">
                    {telemetry.store.decisions}
                  </div>
                </div>
                <div>
                  <div className="text-[10px] text-[var(--ink-muted)]">Audit Log</div>
                  <div className="font-semibold text-[var(--ink-primary)]">
                    {telemetry.store.audit_entries}
                  </div>
                </div>
              </div>
            </div>
          </div>
        ) : (
          <div className="text-xs text-[var(--ink-secondary)]">Loading health...</div>
        )}
      </div>
    </div>
  );
}
