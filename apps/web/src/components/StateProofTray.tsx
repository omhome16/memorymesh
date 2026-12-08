"use client";

import React, { useState } from "react";
import { ArrowRight } from "lucide-react";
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
import { MarkdownMessage } from "./MarkdownMessage";
import { MeshBenchLab } from "./MeshBenchLab";
import { ClaimAuditTimeline } from "./Reconciliation";

export type BottomTrayTab = "inspector" | "history" | "compare" | "time";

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
  onApplyTimeTravel: (tValid: string | null, tTx: string | null) => void;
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
    label: "City & Primary Email",
    query: "Where do I live and what is my primary email?",
    frame: {},
    entities: ["Alex", "Work Account"],
  },
  {
    label: "Travel vs Home Diet",
    query: "What food do I eat while traveling?",
    frame: { context: "travel" },
    entities: ["Alex"],
  },
  {
    label: "Dinner Transfer Plan",
    query: "Is my Dinner Transfer Plan ready?",
    frame: { context: "trip" },
    entities: ["Dinner Transfer Plan"],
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
    "Where do I live and what is my primary email?",
  );
  const [compareLoading, setCompareLoading] = useState(false);
  const [compareError, setCompareError] = useState<string | null>(null);
  const [timeSubView, setTimeSubView] = useState<"time" | "bench">("time");

  const conflictCount = conflicts?.disputed_clusters.length ?? 0;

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
      aria-label="Details and Verification"
      className="flex min-h-0 flex-1 flex-col bg-[var(--bg-surface)]"
    >
      {/* Clean Flush Tab Bar */}
      <div className="flex min-h-12 shrink-0 flex-wrap items-center justify-between gap-x-4 border-b border-[var(--border-hairline)] px-4">
        <div className="flex flex-wrap items-center gap-4 sm:gap-5">
          <button
            type="button"
            onClick={() => onTabChange("inspector")}
            aria-pressed={activeTab === "inspector"}
            className={`relative flex h-10 items-center gap-1.5 text-xs font-medium transition ${
              activeTab === "inspector"
                ? "text-[var(--ink-primary)]"
                : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
            }`}
          >
            <span>Details</span>
            {conflictCount > 0 ? (
              <span className="h-1.5 w-1.5 rounded-full bg-rose-500" />
            ) : null}
            {activeTab === "inspector" ? (
              <span className="absolute inset-x-0 bottom-0 h-[2px] bg-[var(--ink-primary)]" />
            ) : null}
          </button>

          <button type="button" aria-pressed={activeTab === "history"} onClick={() => onTabChange("history")}
            className="workbench-switch">
            History
          </button>

          <button
            type="button"
            onClick={() => onTabChange("compare")}
            aria-pressed={activeTab === "compare"}
            className={`relative flex h-10 items-center text-xs font-medium transition ${
              activeTab === "compare"
                ? "text-[var(--ink-primary)]"
                : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
            }`}
          >
            <span>Compare vs RAG</span>
            {activeTab === "compare" ? (
              <span className="absolute inset-x-0 bottom-0 h-[2px] bg-[var(--ink-primary)]" />
            ) : null}
          </button>

          <button
            type="button"
            onClick={() => onTabChange("time")}
            aria-pressed={activeTab === "time"}
            className={`relative flex h-10 items-center text-xs font-medium transition ${
              activeTab === "time"
                ? "text-[var(--ink-primary)]"
                : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
            }`}
          >
            <span>Time &amp; Benchmarks</span>
            {activeTab === "time" ? (
              <span className="absolute inset-x-0 bottom-0 h-[2px] bg-[var(--ink-primary)]" />
            ) : null}
          </button>
        </div>

        {activeTab === "time" ? (
          <div className="flex items-center gap-3 text-[11px]">
            <button
              type="button"
              onClick={() => setTimeSubView("time")}
              className={`font-medium transition ${
                timeSubView === "time"
                  ? "text-[var(--ink-primary)]"
                  : "text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
              }`}
            >
              Past Dates
            </button>
            <button
              type="button"
              onClick={() => setTimeSubView("bench")}
              className={`font-medium transition ${
                timeSubView === "bench"
                  ? "text-[var(--ink-primary)]"
                  : "text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
              }`}
            >
              MeshBench
            </button>
          </div>
        ) : null}
      </div>

      {/* Scrollable Body */}
      <div className="flex-1 overflow-y-auto p-4">
        {activeTab === "inspector" ? (
          <DecisionInspector
            history={selectedHistory}
            visibleInView={nodes.find((node) => node.claim_id === selectedHistory?.claim.claim_id)?.visible_at_view}
            loading={historyLoading}
            conflicts={conflicts}
            busyAction={busyAction}
            onRetractClaim={onRetractClaim}
            onResolveConflict={onResolveConflict}
            onSelectClaim={onSelectClaim}
          />
        ) : null}

        {activeTab === "history" && (
          <div className="space-y-3">
            <h2 className="font-semibold">Claim revisions</h2>
            {selectedHistory?.revisions.length ? (
              <ul className="ledger-records">
                {selectedHistory.revisions.map((revision) => (
                  <li key={revision.claim_id}>
                    <button type="button" onClick={() => onSelectClaim(revision.claim_id)}>
                      <span><strong>{formatClaimValue(revision.object_value)}</strong>
                        <small>{revision.t_tx_start.slice(0, 10)}</small></span>
                      <span className="ledger-record-status">{getStatusMeta(revision.status).shortLabel}</span>
                    </button>
                  </li>
                ))}
              </ul>
            ) : <p className="text-sm text-[var(--ink-secondary)]">Select a claim to see its revisions.</p>}
            <ClaimAuditTimeline history={selectedHistory} />
          </div>
        )}

        {activeTab === "compare" ? (
          <div className="space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-3">
                {COMPARE_PRESETS.map((p) => (
                  <button
                    key={p.label}
                    type="button"
                    onClick={() => {
                      setCompareInput(p.query);
                      void handleRunCompare(p.query, p.frame, p.entities);
                    }}
                    className="text-[11px] font-medium text-[var(--ink-secondary)] underline decoration-[var(--border-hairline)] underline-offset-4 transition hover:text-[var(--ink-primary)]"
                  >
                    {p.label}
                  </button>
                ))}
              </div>
              <div className="flex items-center gap-1.5">
                <input
                  type="text"
                  value={compareInput}
                  onChange={(e) => setCompareInput(e.target.value)}
                  placeholder="Compare any query…"
                  className="w-56 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-2.5 py-1 text-xs text-[var(--ink-primary)] outline-none focus:border-[var(--ink-primary)]"
                />
                <button
                  type="button"
                  disabled={compareLoading || !compareInput.trim()}
                  onClick={() => void handleRunCompare(compareInput)}
                  className="inline-flex items-center gap-1 rounded-lg bg-[var(--ink-primary)] px-2.5 py-1 text-xs font-medium text-[var(--bg-surface)] transition hover:opacity-85 disabled:opacity-40"
                >
                  {compareLoading ? "Testing…" : "Compare"}
                  <ArrowRight className="h-3 w-3" />
                </button>
              </div>
            </div>

            {compareError ? (
              <div className="rounded-lg border border-rose-500/30 bg-rose-500/5 p-2.5 text-xs text-rose-600 dark:text-rose-400">
                {compareError}
              </div>
            ) : null}

            {latestRagCompare ? (
              <div className="grid gap-3">
                <div className="space-y-2 rounded-xl border border-emerald-500/30 p-3">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-medium text-[var(--ink-primary)]">
                      MemoryMesh
                    </span>
                    <span className="font-mono text-[11px] font-medium text-emerald-600 dark:text-emerald-400 tabular-nums">
                      {latestRagCompare.memorymesh.leak_count} leaks
                    </span>
                  </div>
                  <div className="text-xs leading-relaxed text-[var(--ink-secondary)]">
                    <MarkdownMessage
                      content={
                        latestRagCompare.memorymesh.synthesized_answer ||
                        "Only verified current facts returned."
                      }
                    />
                  </div>
                  <div className="space-y-1 pt-1">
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
                          className="flex w-full items-center justify-between gap-2 rounded-md border border-[var(--border-hairline)] px-2.5 py-1.5 text-left text-[11px] transition hover:bg-[var(--bg-hover)]"
                        >
                          <span className="truncate text-[var(--ink-primary)]">
                            {rc.claim.surface_text ||
                              `${rc.claim.predicate}: ${formatClaimValue(rc.claim.object_value)}`}
                          </span>
                          <span className="shrink-0 font-mono text-[10px] text-[var(--ink-muted)]">
                            {meta.shortLabel}
                          </span>
                        </button>
                      );
                    })}
                  </div>
                </div>

                <div className="space-y-2 rounded-xl border border-rose-500/30 p-3">
                  <div className="flex items-center justify-between text-xs">
                    <span className="text-sm font-semibold text-[var(--ink-primary)]">
                      Naive Vector RAG
                    </span>
                    <span className="font-mono text-[11px] font-medium text-rose-600 dark:text-rose-400 tabular-nums">
                      {latestRagCompare.naive_rag.total_leaks} leaks
                    </span>
                  </div>
                  {latestRagCompare.naive_rag.answer_kind === "extractive" && (
                    <p className="text-xs text-[var(--ink-secondary)]">
                      Retrieved text preview. Use Compare to request a generated baseline answer.
                    </p>
                  )}
                  <div className="text-xs leading-relaxed text-[var(--ink-secondary)]">
                    <MarkdownMessage
                      content={
                        latestRagCompare.naive_rag.synthesized_answer ||
                        "Blends unverified rumors and outdated facts."
                      }
                    />
                  </div>
                  <div className="space-y-1 pt-1">
                    {latestRagCompare.naive_rag.results.slice(0, 3).map((item, idx) => {
                      const leaked = item.is_stale_or_rejected_leak || item.is_wrong_frame_leak;
                      return (
                        <div
                          key={`${item.episode_id}_${idx}`}
                          className="flex items-center justify-between gap-2 rounded-md border border-[var(--border-hairline)] px-2.5 py-1.5 text-[11px]"
                        >
                          <span className="truncate text-[var(--ink-secondary)]">
                            {item.text || `${item.subject}: ${item.value}`}
                          </span>
                          <span
                            className={`shrink-0 font-mono text-[10px] ${
                              leaked
                                ? "text-rose-600 dark:text-rose-400"
                                : "text-[var(--ink-muted)]"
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
              <div className="rounded-xl border border-dashed border-[var(--border-hairline)] p-6 text-center text-xs text-[var(--ink-muted)]">
                Run Step 3 of the demo or click Compare above to see MemoryMesh vs. standard Naive RAG.
              </div>
            )}
          </div>
        ) : null}

        {activeTab === "time" ? (
          timeSubView === "time" ? (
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
          )
        ) : null}
      </div>
    </section>
  );
}
