"use client";

import React, { useState } from "react";
import { BarChart3, Cpu, Gauge, Play, RefreshCw, Zap } from "lucide-react";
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
  no_subjective_logic: "Ablation: No SL",
  no_context_frames: "Ablation: No Frames",
  no_jtms: "Ablation: No JTMS",
  always_accept_newest: "Ablation: Accept Newest",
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
  const [seed, setSeed] = useState(42);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const report = benchmarkReport ?? telemetry?.last_benchmark_report ?? null;

  async function handleRunBench() {
    setRunning(true);
    setError(null);
    try {
      const res = await runBenchmarks({ num_scenarios: numScenarios, seed });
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
      {/* Top Row: Benchmark Runner + SNH'26 Checklist Telemetry */}
      <div className="grid gap-4 lg:grid-cols-12">
        {/* Benchmark Controls & Chart */}
        <div className="space-y-3 rounded-xl border border-slate-800/90 bg-[#0b1220] p-3.5 lg:col-span-7">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <BarChart3 className="h-4 w-4 text-cyan-400" />
              <span className="text-xs font-semibold uppercase tracking-wider text-slate-200">
                MeshBench Quantitative Baselines &amp; Ablations
              </span>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <label className="flex items-center gap-1 font-mono text-[10px] text-slate-400">
                Scenarios
                <input
                  type="number"
                  min={1}
                  max={50}
                  value={numScenarios}
                  onChange={(e) => setNumScenarios(Math.max(1, Math.min(50, Number(e.target.value) || 8)))}
                  className="w-14 rounded border border-slate-700 bg-[#070b12] px-1.5 py-0.5 text-slate-100"
                />
              </label>
              <label className="flex items-center gap-1 font-mono text-[10px] text-slate-400">
                Seed
                <input
                  type="number"
                  value={seed}
                  onChange={(e) => setSeed(Number(e.target.value) || 42)}
                  className="w-14 rounded border border-slate-700 bg-[#070b12] px-1.5 py-0.5 text-slate-100"
                />
              </label>
              <button
                type="button"
                disabled={running}
                onClick={() => void handleRunBench()}
                className="inline-flex items-center gap-1.5 rounded-lg border border-cyan-500/45 bg-cyan-500/15 px-3 py-1.5 text-xs font-semibold text-cyan-200 transition hover:bg-cyan-500/25 disabled:opacity-40"
              >
                <Play className="h-3.5 w-3.5" />
                {running ? "Running MeshBench..." : "Run MeshBench"}
              </button>
            </div>
          </div>

          {error ? (
            <div className="rounded-lg border border-red-500/40 bg-red-500/10 p-2 text-xs text-red-300">
              {error}
            </div>
          ) : null}

          {report ? (
            <div className="space-y-3">
              {/* Visual Bar Chart comparing key metrics across main systems */}
              <div className="grid gap-3 sm:grid-cols-2">
                <div className="rounded-lg border border-slate-800 bg-[#070b12] p-2.5">
                  <div className="mb-2 text-[11px] font-semibold text-emerald-300">
                    Contradiction F1 &amp; Action Accuracy (Higher = Better)
                  </div>
                  <div className="space-y-2">
                    {orderedSystems.slice(0, 5).map((sys) => {
                      const m = report.systems[sys];
                      const isMM = sys === "memorymesh";
                      return (
                        <div key={sys} className="space-y-0.5">
                          <div className="flex justify-between text-[10px]">
                            <span className={isMM ? "font-semibold text-cyan-300" : "text-slate-300"}>
                              {SYSTEM_LABELS[sys] ?? sys}
                            </span>
                            <span className="font-mono text-slate-400 tabular-nums">
                              F1 {pctText(m.contradiction_f1)} · Act {pctText(m.action_accuracy)}
                            </span>
                          </div>
                          <div className="flex h-2 gap-1 overflow-hidden rounded-full bg-slate-900">
                            <div
                              className={isMM ? "bg-cyan-400" : "bg-slate-500"}
                              style={{ width: `${Math.max(2, m.contradiction_f1 * 100)}%` }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>

                <div className="rounded-lg border border-slate-800 bg-[#070b12] p-2.5">
                  <div className="mb-2 text-[11px] font-semibold text-rose-300">
                    Stale Memory Leakage Rate (0.0% Target, Lower = Better)
                  </div>
                  <div className="space-y-2">
                    {orderedSystems.slice(0, 5).map((sys) => {
                      const m = report.systems[sys];
                      const isMM = sys === "memorymesh";
                      return (
                        <div key={sys} className="space-y-0.5">
                          <div className="flex justify-between text-[10px]">
                            <span className={isMM ? "font-semibold text-emerald-300" : "text-slate-300"}>
                              {SYSTEM_LABELS[sys] ?? sys}
                            </span>
                            <span className="font-mono text-slate-400 tabular-nums">
                              {pctText(m.stale_memory_leakage_rate)}
                            </span>
                          </div>
                          <div className="h-2 overflow-hidden rounded-full bg-slate-900">
                            <div
                              className={
                                m.stale_memory_leakage_rate === 0
                                  ? "bg-emerald-400"
                                  : "bg-rose-500"
                              }
                              style={{
                                width: `${Math.max(
                                  m.stale_memory_leakage_rate === 0 ? 4 : m.stale_memory_leakage_rate * 100,
                                  2,
                                )}%`,
                              }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              </div>

              {/* Full Metrics Table */}
              <div className="overflow-x-auto rounded-lg border border-slate-800 bg-[#070b12]">
                <table className="w-full text-left font-mono text-[11px] tabular-nums">
                  <thead className="border-b border-slate-800 bg-slate-900/80 text-[10px] uppercase text-slate-400">
                    <tr>
                      <th className="px-2.5 py-2">System</th>
                      <th className="px-2 py-2">Contra F1</th>
                      <th className="px-2 py-2">Action Acc</th>
                      <th className="px-2 py-2">Destr Err</th>
                      <th className="px-2 py-2">Stale Leak</th>
                      <th className="px-2 py-2">Cascade F1</th>
                      <th className="px-2 py-2">Reinst Acc</th>
                      <th className="px-2 py-2">Audit EM</th>
                      <th className="px-2 py-2">ECE</th>
                      <th className="px-2 py-2">p50/p95 ms</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70">
                    {orderedSystems.map((sys) => {
                      const m = report.systems[sys];
                      const isMM = sys === "memorymesh";
                      return (
                        <tr
                          key={sys}
                          className={isMM ? "bg-cyan-500/10 text-cyan-100" : "text-slate-300"}
                        >
                          <td className="px-2.5 py-1.5 font-sans font-semibold">
                            {SYSTEM_LABELS[sys] ?? sys}
                          </td>
                          <td className="px-2 py-1.5">{pctText(m.contradiction_f1)}</td>
                          <td className="px-2 py-1.5">{pctText(m.action_accuracy)}</td>
                          <td className="px-2 py-1.5">{pctText(m.destructive_error_rate)}</td>
                          <td
                            className={`px-2 py-1.5 font-semibold ${
                              m.stale_memory_leakage_rate === 0
                                ? "text-emerald-300"
                                : "text-rose-300"
                            }`}
                          >
                            {pctText(m.stale_memory_leakage_rate)}
                          </td>
                          <td className="px-2 py-1.5">{pctText(m.cascade_f1)}</td>
                          <td className="px-2 py-1.5">{pctText(m.reinstatement_accuracy)}</td>
                          <td className="px-2 py-1.5">{pctText(m.bitemporal_audit_em)}</td>
                          <td className="px-2 py-1.5">{m.ece.toFixed(3)}</td>
                          <td className="px-2 py-1.5">
                            {m.p50_ms.toFixed(1)}/{m.p95_ms.toFixed(1)}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          ) : (
            <div className="rounded-lg border border-dashed border-slate-800 p-6 text-center text-xs text-slate-400">
              Click <span className="font-semibold text-cyan-300">Run MeshBench</span> to evaluate
              MemoryMesh against Naive Vector RAG, Append-Only GraphRAG, Mem0-style, Graphiti-style,
              and 4 epistemic ablations.
            </div>
          )}
        </div>

        {/* SNH'26 AI Checklist Telemetry Card */}
        <div className="space-y-3 rounded-xl border border-slate-800/90 bg-[#0b1220] p-3.5 lg:col-span-5">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Cpu className="h-4 w-4 text-emerald-400" />
              <span className="text-xs font-semibold uppercase tracking-wider text-slate-200">
                SNH&apos;26 AI Checklist Telemetry
              </span>
            </div>
            <button
              type="button"
              onClick={() => void onRefreshTelemetry()}
              className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-slate-900 px-2 py-1 text-[10px] text-slate-300 transition hover:border-cyan-400/50"
            >
              <RefreshCw className="h-3 w-3" />
              Refresh
            </button>
          </div>

          {telemetry ? (
            <div className="space-y-3">
              {/* Hardware / CUDA / Local Models */}
              <div className="rounded-lg border border-slate-800 bg-[#070b12] p-2.5">
                <div className="mb-1.5 flex items-center justify-between text-[11px]">
                  <span className="font-semibold text-cyan-300">
                    Local System-1 ML &amp; VRAM Footprint
                  </span>
                  <span className="font-mono text-[10px] text-slate-400">
                    {telemetry.local_ml.gpu_name} ({telemetry.local_ml.device})
                  </span>
                </div>
                <div className="grid grid-cols-3 gap-1.5 font-mono text-[10px] tabular-nums">
                  <div className="rounded border border-slate-800 bg-[#0b1220] p-1.5">
                    <div className="text-[9px] text-slate-500">Allocated / Max</div>
                    <div className="text-slate-100">
                      {telemetry.local_ml.allocated_mb.toFixed(0)} /{" "}
                      {telemetry.local_ml.max_allocated_mb.toFixed(0)} MB
                    </div>
                  </div>
                  <div className="rounded border border-slate-800 bg-[#0b1220] p-1.5">
                    <div className="text-[9px] text-slate-500">Reserved / Total</div>
                    <div className="text-slate-100">
                      {telemetry.local_ml.reserved_mb.toFixed(0)} /{" "}
                      {telemetry.local_ml.total_mb.toFixed(0)} MB
                    </div>
                  </div>
                  <div className="rounded border border-slate-800 bg-[#0b1220] p-1.5">
                    <div className="text-[9px] text-slate-500">Local Calls</div>
                    <div className="text-slate-100">
                      Emb {telemetry.local_ml.embed_calls} · NLI {telemetry.local_ml.nli_calls}
                    </div>
                  </div>
                </div>
                <div className="mt-1.5 flex flex-wrap gap-1.5 font-mono text-[10px]">
                  <span
                    className={`rounded border px-1.5 py-0.5 ${
                      telemetry.local_ml.embedder_loaded
                        ? "border-emerald-500/35 bg-emerald-500/10 text-emerald-300"
                        : "border-slate-700 bg-slate-900 text-slate-400"
                    }`}
                  >
                    bge-base-en-v1.5: {telemetry.local_ml.embedder_loaded ? "LOADED" : "STANDBY"}
                  </span>
                  <span
                    className={`rounded border px-1.5 py-0.5 ${
                      telemetry.local_ml.nli_loaded
                        ? "border-emerald-500/35 bg-emerald-500/10 text-emerald-300"
                        : "border-slate-700 bg-slate-900 text-slate-400"
                    }`}
                  >
                    nli-deberta-v3-base: {telemetry.local_ml.nli_loaded ? "LOADED" : "STANDBY"}
                  </span>
                  <span className="rounded border border-slate-700 bg-slate-900 px-1.5 py-0.5 text-slate-300">
                    Fallback: {telemetry.local_ml.use_fallback ? "ON" : "OFF"}
                  </span>
                </div>
              </div>

              {/* LLM Providers & Token Usage */}
              <div className="rounded-lg border border-slate-800 bg-[#070b12] p-2.5">
                <div className="mb-1.5 flex items-center justify-between text-[11px]">
                  <span className="inline-flex items-center gap-1 font-semibold text-amber-300">
                    <Zap className="h-3.5 w-3.5" />
                    LLM Providers, Failover &amp; Token Accounting
                  </span>
                  <span className="font-mono text-[10px] text-slate-400 tabular-nums">
                    p50 {telemetry.llm.overall_p50_ms.toFixed(1)} ms · p95{" "}
                    {telemetry.llm.overall_p95_ms.toFixed(1)} ms
                  </span>
                </div>
                <div className="grid grid-cols-4 gap-1.5 font-mono text-[10px] tabular-nums">
                  <div className="rounded border border-slate-800 bg-[#0b1220] p-1.5">
                    <div className="text-[9px] text-slate-500">Total Tokens</div>
                    <div className="font-semibold text-slate-100">
                      {telemetry.llm.total_tokens}
                    </div>
                  </div>
                  <div className="rounded border border-slate-800 bg-[#0b1220] p-1.5">
                    <div className="text-[9px] text-slate-500">Live / Cache</div>
                    <div className="text-slate-100">
                      {telemetry.llm.live_calls} / {telemetry.llm.cache_hits}
                    </div>
                  </div>
                  <div className="rounded border border-slate-800 bg-[#0b1220] p-1.5">
                    <div className="text-[9px] text-slate-500">Failovers</div>
                    <div className="text-amber-300">{telemetry.llm.failovers}</div>
                  </div>
                  <div className="rounded border border-slate-800 bg-[#0b1220] p-1.5">
                    <div className="text-[9px] text-slate-500">Prompt/Comp</div>
                    <div className="text-slate-200">
                      {telemetry.llm.prompt_tokens}/{telemetry.llm.completion_tokens}
                    </div>
                  </div>
                </div>

                {Object.keys(telemetry.llm.tokens_by_provider).length > 0 ? (
                  <div className="mt-2 space-y-1 font-mono text-[10px]">
                    {Object.entries(telemetry.llm.tokens_by_provider).map(([prov, stats]) => {
                      const lat = telemetry.llm.latency_ms_by_provider[prov];
                      return (
                        <div
                          key={prov}
                          className="flex items-center justify-between rounded border border-slate-800/80 bg-[#0b1220] px-2 py-1 text-slate-300"
                        >
                          <span className="font-semibold text-cyan-300">{prov}</span>
                          <span>
                            {stats.total_tokens ?? 0} tok ·{" "}
                            {lat ? `p50 ${lat.p50_ms.toFixed(0)}ms` : "cached"}
                          </span>
                        </div>
                      );
                    })}
                  </div>
                ) : null}
              </div>

              {/* Pipeline Stage Latencies */}
              <div className="rounded-lg border border-slate-800 bg-[#070b12] p-2.5">
                <div className="mb-1.5 flex items-center justify-between text-[11px]">
                  <span className="inline-flex items-center gap-1 font-semibold text-slate-200">
                    <Gauge className="h-3.5 w-3.5 text-cyan-400" />
                    Pipeline Stage Latency (S1–S5) &amp; Store
                  </span>
                  <span className="font-mono text-[10px] text-slate-400">
                    mode: {telemetry.store_mode}
                  </span>
                </div>
                {Object.keys(telemetry.pipeline_stages_ms).length > 0 ? (
                  <div className="grid grid-cols-5 gap-1 font-mono text-[10px] tabular-nums">
                    {Object.entries(telemetry.pipeline_stages_ms).map(([stage, st]) => (
                      <div
                        key={stage}
                        className="rounded border border-slate-800 bg-[#0b1220] p-1.5 text-center"
                      >
                        <div className="truncate text-[9px] text-cyan-300">{stage}</div>
                        <div className="font-semibold text-slate-100">
                          {st.p50_ms.toFixed(1)}
                        </div>
                        <div className="text-[8px] text-slate-500">p95 {st.p95_ms.toFixed(1)}</div>
                      </div>
                    ))}
                  </div>
                ) : (
                  <div className="text-[11px] text-slate-500">
                    Run scenario events to record S1–S5 stage latency percentiles.
                  </div>
                )}
              </div>
            </div>
          ) : (
            <div className="rounded-lg border border-dashed border-slate-800 p-4 text-center text-xs text-slate-400">
              Telemetry loading from FastAPI `/v1/telemetry`...
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
