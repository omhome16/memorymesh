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
    <div className="grid gap-6 lg:grid-cols-12">
      {/* Left 7 cols: Quantitative Benchmark Comparison */}
      <div className="space-y-4 rounded-2xl border border-[#E5E7EB] bg-white p-6 shadow-[0_1px_2px_rgba(16,24,40,0.04)] lg:col-span-7">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="font-display text-2xl text-[#14171C]">Accuracy &amp; Leak Benchmarks</h2>
            <p className="text-xs text-[#5B616E]">
              Evaluates conflict detection, stale-memory leakage, multi-hop cascades, and time-travel accuracy.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <label className="flex items-center gap-1.5 text-xs text-[#5B616E]">
              Scenarios
              <input
                type="number"
                min={1}
                max={50}
                value={numScenarios}
                onChange={(e) =>
                  setNumScenarios(Math.max(1, Math.min(50, Number(e.target.value) || 8)))
                }
                className="w-14 rounded-lg border border-[#E5E7EB] bg-[#FAFBFD] px-2 py-1 font-mono text-xs text-[#14171C]"
              />
            </label>
            <button
              type="button"
              disabled={running}
              onClick={() => void handleRunBench()}
              className="inline-flex items-center gap-1.5 rounded-xl bg-[#1D4ED8] px-3.5 py-2 text-xs font-medium text-white transition hover:bg-[#1E40AF] disabled:opacity-40"
            >
              <Play className="h-3.5 w-3.5" />
              {running ? "Running MeshBench..." : "Run MeshBench"}
            </button>
          </div>
        </div>

        {error ? (
          <div className="rounded-xl border border-red-200 bg-red-50 p-3 text-xs text-red-700">
            {error}
          </div>
        ) : null}

        {report ? (
          <div className="space-y-4">
            <div className="grid grid-cols-3 gap-3">
              <div className="rounded-xl bg-[#F0FDF4] p-3">
                <div className="text-[11px] font-medium text-[#0F766E]">Action Accuracy</div>
                <div className="mt-0.5 font-mono text-xl font-semibold text-[#14171C] tabular-nums">
                  {pctText(report.systems.memorymesh?.action_accuracy ?? 0)}
                </div>
              </div>
              <div className="rounded-xl bg-[#F0F7FF] p-3">
                <div className="text-[11px] font-medium text-[#1D4ED8]">Stale Memory Leaks</div>
                <div className="mt-0.5 font-mono text-xl font-semibold text-[#14171C] tabular-nums">
                  {pctText(report.systems.memorymesh?.stale_memory_leakage_rate ?? 0)}
                </div>
              </div>
              <div className="rounded-xl bg-[#F7F7F5] p-3">
                <div className="text-[11px] font-medium text-[#5B616E]">Naive RAG Leaks</div>
                <div className="mt-0.5 font-mono text-xl font-semibold text-[#B91C1C] tabular-nums">
                  {pctText(report.systems.naive_vector_rag?.stale_memory_leakage_rate ?? 0)}
                </div>
              </div>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-[#E5E7EB] text-[11px] font-medium text-[#8E95A2]">
                  <tr>
                    <th className="py-2 pr-3">System</th>
                    <th className="px-2 py-2 text-right">Action Acc</th>
                    <th className="px-2 py-2 text-right">Stale Leaks</th>
                    <th className="px-2 py-2 text-right">Cascade F1</th>
                    <th className="pl-2 py-2 text-right">Time Audit</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#F1F2F4] font-mono tabular-nums">
                  {orderedSystems.map((sysKey) => {
                    const m = report.systems[sysKey];
                    const isMM = sysKey === "memorymesh";
                    return (
                      <tr key={sysKey} className={isMM ? "bg-[#F0FDF4]/60 font-semibold" : ""}>
                        <td className="py-2.5 pr-3 font-sans font-medium text-[#14171C]">
                          {SYSTEM_LABELS[sysKey] ?? sysKey}
                        </td>
                        <td className="px-2 py-2.5 text-right text-[#0F766E]">
                          {pctText(m.action_accuracy)}
                        </td>
                        <td
                          className={`px-2 py-2.5 text-right ${
                            m.stale_memory_leakage_rate === 0 ? "text-[#0F766E]" : "text-[#B91C1C]"
                          }`}
                        >
                          {pctText(m.stale_memory_leakage_rate)}
                        </td>
                        <td className="px-2 py-2.5 text-right text-[#14171C]">
                          {pctText(m.cascade_f1)}
                        </td>
                        <td className="pl-2 py-2.5 text-right text-[#14171C]">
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
          <div className="rounded-xl border border-dashed border-[#E5E7EB] p-8 text-center">
            <BarChart3 className="mx-auto mb-2 h-6 w-6 text-[#8E95A2]" />
            <p className="text-sm font-medium text-[#14171C]">Compare MemoryMesh against RAG baselines</p>
            <p className="mt-1 text-xs text-[#5B616E]">
              Click Run MeshBench to measure conflict accuracy, stale leakage, cascades, and bi-temporal audit across {numScenarios} scenarios.
            </p>
          </div>
        )}
      </div>

      {/* Right 5 cols: Clean Model & Hardware Telemetry */}
      <div className="space-y-4 rounded-2xl border border-[#E5E7EB] bg-white p-6 shadow-[0_1px_2px_rgba(16,24,40,0.04)] lg:col-span-5">
        <div className="flex items-center justify-between">
          <h3 className="text-base font-semibold text-[#14171C]">Model &amp; System Health</h3>
          <button
            type="button"
            onClick={() => void onRefreshTelemetry()}
            className="inline-flex items-center gap-1 rounded-lg border border-[#E5E7EB] px-2.5 py-1 text-xs font-medium text-[#5B616E] transition hover:text-[#14171C]"
          >
            <RefreshCw className="h-3 w-3" />
            Refresh
          </button>
        </div>

        {telemetry ? (
          <div className="space-y-4">
            <div className="rounded-xl bg-[#F7F7F5] p-4">
              <div className="mb-2 flex items-center justify-between">
                <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-[#14171C]">
                  <Zap className="h-3.5 w-3.5 text-[#1D4ED8]" />
                  Cloud LLM Routing (Groq / Gemini)
                </span>
                <span className="font-mono text-[11px] text-[#5B616E] tabular-nums">
                  p50 {telemetry.llm.overall_p50_ms.toFixed(0)} ms · p95 {telemetry.llm.overall_p95_ms.toFixed(0)} ms
                </span>
              </div>
              <div className="grid grid-cols-3 gap-2 font-mono text-xs tabular-nums">
                <div className="rounded-lg bg-white p-2.5">
                  <div className="text-[10px] text-[#8E95A2]">Live Calls</div>
                  <div className="mt-0.5 font-semibold text-[#14171C]">
                    {telemetry.llm.live_calls}
                  </div>
                </div>
                <div className="rounded-lg bg-white p-2.5">
                  <div className="text-[10px] text-[#8E95A2]">Tokens Used</div>
                  <div className="mt-0.5 font-semibold text-[#14171C]">
                    {telemetry.llm.total_tokens.toLocaleString()}
                  </div>
                </div>
                <div className="rounded-lg bg-white p-2.5">
                  <div className="text-[10px] text-[#8E95A2]">Failed</div>
                  <div className="mt-0.5 font-semibold text-[#0F766E]">
                    {telemetry.llm.failed_calls}
                  </div>
                </div>
              </div>
            </div>

            <div className="rounded-xl bg-[#F7F7F5] p-4">
              <div className="mb-2 flex items-center justify-between">
                <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-[#14171C]">
                  <Cpu className="h-3.5 w-3.5 text-[#0F766E]" />
                  Local Hardware &amp; Memory Store
                </span>
                <span className="font-mono text-[11px] text-[#5B616E]">
                  {telemetry.local_ml.device}
                </span>
              </div>
              <p className="mb-2.5 text-xs text-[#5B616E]">{telemetry.local_ml.gpu_name}</p>
              <div className="grid grid-cols-3 gap-2 font-mono text-xs tabular-nums">
                <div className="rounded-lg bg-white p-2.5">
                  <div className="text-[10px] text-[#8E95A2]">Beliefs</div>
                  <div className="mt-0.5 font-semibold text-[#14171C]">
                    {telemetry.store.claims}
                  </div>
                </div>
                <div className="rounded-lg bg-white p-2.5">
                  <div className="text-[10px] text-[#8E95A2]">Decisions</div>
                  <div className="mt-0.5 font-semibold text-[#14171C]">
                    {telemetry.store.decisions}
                  </div>
                </div>
                <div className="rounded-lg bg-white p-2.5">
                  <div className="text-[10px] text-[#8E95A2]">Audit Blocks</div>
                  <div className="mt-0.5 font-semibold text-[#14171C]">
                    {telemetry.store.audit_entries}
                  </div>
                </div>
              </div>
            </div>
          </div>
        ) : (
          <div className="text-xs text-[#5B616E]">Loading telemetry...</div>
        )}
      </div>
    </div>
  );
}
