"use client";

import React, { useState } from "react";
import {
  AlertTriangle,
  BarChart3,
  Clock,
  Eye,
  GitCompare,
  Play,
  ShieldCheck,
} from "lucide-react";
import { compareRagBaseline } from "@/lib/api";
import { formatClaimValue, getStatusMeta } from "@/lib/epistemic";
import type {
  ClaimHistoryResponse,
  ConflictsResponse,
  GraphNode,
  MeshBenchReport,
  RagCompareResponse,
  SampleQuery,
  TelemetryResponse,
} from "@/lib/types";
import { DecisionInspector } from "./DecisionInspector";
import { BiTemporalPlane } from "./BiTemporalPlane";
import { MeshBenchLab } from "./MeshBenchLab";

export type BottomTrayTab = "inspector" | "compare" | "time";

interface StateProofTrayProps {
  activeTab: BottomTrayTab;
  onTabChange: (tab: BottomTrayTab) => void;
  nodes: GraphNode[];
  conflicts: ConflictsResponse | null;
  selectedHistory: ClaimHistoryResponse | null;
  historyLoading: boolean;
  busyAction: string | null;
  onRetractClaim: (claimId: string, reason: string) => Promise<void>;
  onResolveConflict: (
    claimId: string,
    winnerClaimId: string,
    rationale: string,
  ) => Promise<void>;
  onSelectClaim: (claimId: string) => void;
  latestRagCompare: RagCompareResponse | null;
  onUpdateRagCompare: (res: RagCompareResponse) => void;
  sampleQueries: SampleQuery[];
  activeTValid: string | null;
  activeTTx: string | null;
  onApplyTimeTravel: (tValid: string | null, tTx: string | null) => Promise<void>;
  telemetry: TelemetryResponse | null;
  benchmarkReport: MeshBenchReport | null;
  onBenchmarkComplete: (report: MeshBenchReport) => void;
  onRefreshTelemetry: () => Promise<void>;
  isDark: boolean;
}

const COMPARE_PRESETS: {
  label: string;
  query: string;
  frame: Record<string, string>;
  entities: string[];
}[] = [
  {
    label: "Prod Python Runtime",
    query: "What Python runtime does Server A use in prod?",
    frame: { env: "prod" },
    entities: ["Server A"],
  },
  {
    label: "Travel Diet",
    query: "What is the Founder's dietary preference during international travel?",
    frame: { domain: "personal", context: "intl_travel" },
    entities: ["Founder"],
  },
  {
    label: "Checkout Launch",
    query: "Is Checkout v4.2 ready for launch?",
    frame: { env: "prod" },
    entities: ["Checkout v4.2 Launch Checklist"],
  },
];

export function StateProofTray({
  activeTab,
  onTabChange,
  nodes,
  conflicts,
  selectedHistory,
  historyLoading,
  busyAction,
  onRetractClaim,
  onResolveConflict,
  onSelectClaim,
  latestRagCompare,
  onUpdateRagCompare,
  sampleQueries,
  activeTValid,
  activeTTx,
  onApplyTimeTravel,
  telemetry,
  benchmarkReport,
  onBenchmarkComplete,
  onRefreshTelemetry,
  isDark,
}: StateProofTrayProps) {
  const [compareInput, setCompareInput] = useState(
    "What Python runtime does Server A use in prod?",
  );
  const [compareLoading, setCompareLoading] = useState(false);
  const [compareError, setCompareError] = useState<string | null>(null);
  const [timeSubView, setTimeSubView] = useState<"time" | "bench">("time");

  const activeCount = nodes.filter((n) => n.status === "ACTIVE").length;
  const staleCount = nodes.filter((n) => n.status === "STALE_DEPENDENCY").length;
  const disputedCount = nodes.filter((n) => n.status === "DISPUTED").length;
  const blockedCount = nodes.filter((n) => n.status === "REJECTED").length;

  async function handleRunCompare(
    query: string,
    frame: Record<string, string> = {},
    entities: string[] = [],
  ) {
    const clean = query.trim();
    if (!clean) return;
    setCompareLoading(true);
    setCompareError(null);
    try {
      const res = await compareRagBaseline({
        query_text: clean,
        mode: "PRESENT",
        frame,
        entities,
        top_k: 5,
      });
      onUpdateRagCompare(res);
    } catch (err) {
      setCompareError(err instanceof Error ? err.message : "Comparison failed");
    } finally {
      setCompareLoading(false);
    }
  }

  return (
    <section
      aria-label="Live Memory State and Inspector"
      className="flex min-h-[260px] flex-1 flex-col overflow-hidden rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] shadow-sm"
    >
      {/* Top Status Strip & Tray Tabs */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-hairline)] px-4 py-2">
        {/* Live State Counters */}
        <div className="flex flex-wrap items-center gap-1.5 text-xs">
          <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/10 px-2 py-0.5 font-medium text-emerald-700 dark:text-emerald-300 tabular-nums">
            <ShieldCheck className="h-3 w-3" />
            {activeCount} Active
          </span>
          <span
            className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 font-medium tabular-nums ${
              staleCount > 0
                ? "bg-amber-500/15 text-amber-800 dark:text-amber-300"
                : "bg-[var(--bg-subtle)] text-[var(--ink-secondary)]"
            }`}
          >
            {staleCount} At Risk
          </span>
          <button
            type="button"
            onClick={() => {
              const firstConflictId =
                conflicts?.disputed_claims[0]?.claim_id ??
                conflicts?.disputed_clusters[0]?.claims[0]?.claim_id;
              if (firstConflictId) onSelectClaim(firstConflictId);
              onTabChange("inspector");
            }}
            className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 font-medium transition tabular-nums ${
              disputedCount > 0
                ? "bg-rose-500/15 text-rose-700 dark:text-rose-300 hover:bg-rose-500/25"
                : "bg-[var(--bg-subtle)] text-[var(--ink-secondary)]"
            }`}
          >
            {disputedCount > 0 ? <AlertTriangle className="h-3 w-3" /> : null}
            {disputedCount} Conflict
          </button>
          <span className="inline-flex items-center gap-1 rounded-full bg-[var(--bg-subtle)] px-2 py-0.5 font-medium text-[var(--ink-secondary)] tabular-nums">
            {blockedCount} Blocked
          </span>
        </div>

        {/* Bottom Dock Navigation */}
        <div className="flex items-center gap-1 rounded-xl bg-[var(--bg-subtle)] p-0.5">
          <button
            type="button"
            onClick={() => onTabChange("inspector")}
            className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1 text-xs font-medium transition ${
              activeTab === "inspector"
                ? "bg-[var(--bg-surface)] text-[var(--ink-primary)] shadow-sm"
                : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
            }`}
          >
            <Eye className="h-3.5 w-3.5" />
            Inspector
          </button>
          <button
            type="button"
            onClick={() => onTabChange("compare")}
            className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1 text-xs font-medium transition ${
              activeTab === "compare"
                ? "bg-[var(--bg-surface)] text-[var(--ink-primary)] shadow-sm"
                : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
            }`}
          >
            <GitCompare className="h-3.5 w-3.5" />
            vs Naive RAG
          </button>
          <button
            type="button"
            onClick={() => onTabChange("time")}
            className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1 text-xs font-medium transition ${
              activeTab === "time"
                ? "bg-[var(--bg-surface)] text-[var(--ink-primary)] shadow-sm"
                : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
            }`}
          >
            <Clock className="h-3.5 w-3.5" />
            Time &amp; Lab
          </button>
        </div>
      </div>

      {/* Scrollable Bottom Tray Body */}
      <div className="flex-1 overflow-y-auto p-3.5">
        {activeTab === "inspector" ? (
          <DecisionInspector
            history={selectedHistory}
            loading={historyLoading}
            conflicts={conflicts}
            busyAction={busyAction}
            onRetractClaim={onRetractClaim}
            onResolveConflict={onResolveConflict}
            onSelectClaim={onSelectClaim}
          />
        ) : null}

        {activeTab === "compare" ? (
          <div className="space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap gap-1.5">
                {COMPARE_PRESETS.map((p) => (
                  <button
                    key={p.label}
                    type="button"
                    onClick={() => {
                      setCompareInput(p.query);
                      void handleRunCompare(p.query, p.frame, p.entities);
                    }}
                    className="rounded-full border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2.5 py-1 text-[11px] font-medium text-[var(--ink-secondary)] transition hover:border-[var(--accent-primary)]/40 hover:text-[var(--ink-primary)]"
                  >
                    {p.label}
                  </button>
                ))}
              </div>
              <div className="flex gap-1.5">
                <input
                  type="text"
                  value={compareInput}
                  onChange={(e) => setCompareInput(e.target.value)}
                  placeholder="Compare any query..."
                  className="w-52 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2.5 py-1 text-xs text-[var(--ink-primary)] outline-none focus:border-[var(--accent-primary)]"
                />
                <button
                  type="button"
                  disabled={compareLoading || !compareInput.trim()}
                  onClick={() => void handleRunCompare(compareInput)}
                  className="inline-flex items-center gap-1 rounded-lg bg-[var(--accent-primary)] px-2.5 py-1 text-xs font-medium text-white transition hover:opacity-90 disabled:opacity-40"
                >
                  <Play className="h-3 w-3" />
                  {compareLoading ? "Testing..." : "Compare"}
                </button>
              </div>
            </div>

            {compareError ? (
              <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-2.5 text-xs text-rose-700 dark:text-rose-300">
                {compareError}
              </div>
            ) : null}

            {latestRagCompare ? (
              <div className="grid gap-3 md:grid-cols-2">
                {/* MemoryMesh Column */}
                <div className="space-y-2 rounded-xl border border-emerald-500/30 bg-emerald-500/5 p-3">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-semibold text-emerald-700 dark:text-emerald-300">
                      MemoryMesh (Verified Only)
                    </span>
                    <span className="rounded-full bg-emerald-500/15 px-2 py-0.5 font-mono text-[10px] font-semibold text-emerald-700 dark:text-emerald-300">
                      {latestRagCompare.memorymesh.leak_count} leaks
                    </span>
                  </div>
                  <p className="text-xs leading-relaxed text-[var(--ink-primary)]">
                    {latestRagCompare.memorymesh.synthesized_answer ||
                      "Only current verified claims returned."}
                  </p>
                  <div className="space-y-1">
                    {latestRagCompare.memorymesh.claims.slice(0, 3).map((rc) => {
                      const meta = getStatusMeta(rc.claim.status);
                      return (
                        <button
                          key={rc.claim.claim_id}
                          type="button"
                          onClick={() => {
                            onSelectClaim(rc.claim.claim_id);
                            onTabChange("inspector");
                          }}
                          className="flex w-full items-center justify-between gap-2 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-left text-[11px]"
                        >
                          <span className="truncate text-[var(--ink-primary)]">
                            {rc.claim.surface_text ||
                              `${rc.claim.predicate}: ${formatClaimValue(rc.claim.object_value)}`}
                          </span>
                          <span className={`shrink-0 rounded-full border px-1.5 py-0.5 text-[9px] font-medium ${meta.badgeClass}`}>
                            {meta.shortLabel}
                          </span>
                        </button>
                      );
                    })}
                  </div>
                </div>

                {/* Naive RAG Column */}
                <div className="space-y-2 rounded-xl border border-rose-500/30 bg-rose-500/5 p-3">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-semibold text-rose-700 dark:text-rose-300">
                      Naive Vector RAG
                    </span>
                    <span className="rounded-full bg-rose-500/15 px-2 py-0.5 font-mono text-[10px] font-semibold text-rose-700 dark:text-rose-300">
                      {latestRagCompare.naive_rag.total_leaks} stale/wrong leaks
                    </span>
                  </div>
                  <p className="text-xs leading-relaxed text-[var(--ink-secondary)]">
                    {latestRagCompare.naive_rag.synthesized_answer ||
                      "Top-k similarity blends old, scoped, and rejected statements."}
                  </p>
                  <div className="space-y-1">
                    {latestRagCompare.naive_rag.results.slice(0, 3).map((item, idx) => {
                      const leaked = item.is_stale_or_rejected_leak || item.is_wrong_frame_leak;
                      return (
                        <div
                          key={`${item.episode_id}_${idx}`}
                          className="flex items-center justify-between gap-2 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-[11px]"
                        >
                          <span className="truncate text-[var(--ink-secondary)]">
                            {item.text || `${item.subject}: ${item.value}`}
                          </span>
                          <span
                            className={`shrink-0 rounded-full px-1.5 py-0.5 text-[9px] font-medium ${
                              leaked
                                ? "bg-rose-500/15 text-rose-700 dark:text-rose-300"
                                : "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                            }`}
                          >
                            {leaked ? "Leaked" : "Valid"}
                          </span>
                        </div>
                      );
                    })}
                  </div>
                </div>
              </div>
            ) : (
              <div className="rounded-xl border border-dashed border-[var(--border-hairline)] p-6 text-center text-xs text-[var(--ink-secondary)]">
                Run Turn 3 in the chat or click <strong className="text-[var(--ink-primary)]">Compare</strong> above to test MemoryMesh against standard Naive RAG.
              </div>
            )}
          </div>
        ) : null}

        {activeTab === "time" ? (
          <div className="space-y-3">
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => setTimeSubView("time")}
                className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-medium transition ${
                  timeSubView === "time"
                    ? "bg-[var(--ink-primary)] text-[var(--bg-surface)]"
                    : "bg-[var(--bg-subtle)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                }`}
              >
                <Clock className="h-3 w-3" />
                Time-Travel Check
              </button>
              <button
                type="button"
                onClick={() => setTimeSubView("bench")}
                className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-medium transition ${
                  timeSubView === "bench"
                    ? "bg-[var(--ink-primary)] text-[var(--bg-surface)]"
                    : "bg-[var(--bg-subtle)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                }`}
              >
                <BarChart3 className="h-3 w-3" />
                MeshBench &amp; Health
              </button>
            </div>

            {timeSubView === "time" ? (
              <BiTemporalPlane
                nodes={nodes}
                sampleQueries={sampleQueries}
                activeTValid={activeTValid}
                activeTTx={activeTTx}
                isDark={isDark}
                onApplyTimeTravel={onApplyTimeTravel}
                onSelectClaim={(cid) => {
                  onSelectClaim(cid);
                  onTabChange("inspector");
                }}
              />
            ) : (
              <MeshBenchLab
                telemetry={telemetry}
                benchmarkReport={benchmarkReport}
                onBenchmarkComplete={onBenchmarkComplete}
                onRefreshTelemetry={onRefreshTelemetry}
              />
            )}
          </div>
        ) : null}
      </div>
    </section>
  );
}
