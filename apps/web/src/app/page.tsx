"use client";

import React, { useCallback, useEffect, useMemo, useState } from "react";
import { Moon, Sun } from "lucide-react";
import {
  getClaimHistory,
  getConflicts,
  getEventsStreamUrl,
  getGraph,
  getHealth,
  getTelemetry,
  resetWorkspace,
  resolveConflict,
  restoreTamper,
  retractEvidence,
  sendChatTurn,
  simulateTamper,
  verifyAudit,
} from "@/lib/api";
import type {
  AuditVerifyResponse,
  ChatMessage,
  ChatToolCall,
  ClaimHistoryResponse,
  ConflictsResponse,
  GraphEdge,
  GraphNode,
  HealthResponse,
  MeshBenchReport,
  RagCompareResponse,
  TelemetryResponse,
} from "@/lib/types";
import { ChatPanel } from "@/components/ChatPanel";
import { EpistemicGraphCanvas } from "@/components/EpistemicGraphCanvas";
import { BlastRadiusDag } from "@/components/BlastRadiusDag";
import { StateProofTray, type BottomTrayTab } from "@/components/StateProofTray";

function sourceCaptionForTier(tier: string): string | undefined {
  switch (tier) {
    case "T1_SYSTEM_OF_RECORD":
      return "Verified record";
    case "T3_TEAM_OR_CHAT":
      return "Team chat (unverified)";
    case "T4_UNVERIFIED_EXTERNAL":
      return "External link (untrusted)";
    default:
      return undefined;
  }
}

export default function HomePage() {
  const [isDark, setIsDark] = useState(false);

  const [nodes, setNodes] = useState<GraphNode[]>([]);
  const [edges, setEdges] = useState<GraphEdge[]>([]);
  const [conflicts, setConflicts] = useState<ConflictsResponse | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [audit, setAudit] = useState<AuditVerifyResponse | null>(null);
  const [telemetry, setTelemetry] = useState<TelemetryResponse | null>(null);
  const [benchmarkReport, setBenchmarkReport] = useState<MeshBenchReport | null>(null);

  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [sending, setSending] = useState(false);

  const [selectedClaimId, setSelectedClaimId] = useState<string | null>(null);
  const [selectedHistory, setSelectedHistory] = useState<ClaimHistoryResponse | null>(null);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [busyAction, setBusyAction] = useState<string | null>(null);

  const [highlightedIds, setHighlightedIds] = useState<string[]>([]);
  const [includeHistory, setIncludeHistory] = useState(true);
  const [graphView, setGraphView] = useState<"map" | "blast">("map");
  const [bottomTab, setBottomTab] = useState<BottomTrayTab>("inspector");
  const [latestRagCompare, setLatestRagCompare] = useState<RagCompareResponse | null>(null);

  const [activeTValid, setActiveTValid] = useState<string | null>(null);
  const [activeTTx, setActiveTTx] = useState<string | null>(null);
  const [statusError, setStatusError] = useState<string | null>(null);

  useEffect(() => {
    try {
      const saved = window.localStorage.getItem("mm_theme");
      const prefersDark =
        saved === "dark" ||
        (saved === null && window.matchMedia("(prefers-color-scheme: dark)").matches);
      setIsDark(prefersDark);
      document.documentElement.classList.toggle("dark", prefersDark);
    } catch {
      // Ignore storage access errors in locked browsers.
    }
  }, []);

  function toggleTheme() {
    setIsDark((prev) => {
      const next = !prev;
      document.documentElement.classList.toggle("dark", next);
      try {
        window.localStorage.setItem("mm_theme", next ? "dark" : "light");
      } catch {
        // Ignore storage errors.
      }
      return next;
    });
  }

  const refreshGraphAndState = useCallback(
    async (
      tValidOverride?: string | null,
      tTxOverride?: string | null,
      includeHistoryOverride?: boolean,
    ) => {
      const tv = tValidOverride !== undefined ? tValidOverride : activeTValid;
      const tt = tTxOverride !== undefined ? tTxOverride : activeTTx;
      const ih = includeHistoryOverride !== undefined ? includeHistoryOverride : includeHistory;
      try {
        const [graphRes, conflictsRes, auditRes, healthRes, telemetryRes] =
          await Promise.all([
            getGraph({ include_history: ih, t_valid: tv, t_tx: tt }),
            getConflicts(),
            verifyAudit(),
            getHealth(),
            getTelemetry(),
          ]);

        setNodes(graphRes.nodes);
        setEdges(graphRes.edges);
        setConflicts(conflictsRes);
        setAudit(auditRes);
        setHealth(healthRes);
        setTelemetry(telemetryRes);
        setStatusError(null);

        setSelectedClaimId((prev) => {
          if (prev && graphRes.nodes.some((n) => n.claim_id === prev)) return prev;
          return graphRes.nodes[0]?.claim_id ?? null;
        });
      } catch (err) {
        setStatusError(err instanceof Error ? err.message : "Backend API offline");
      }
    },
    [activeTValid, activeTTx, includeHistory],
  );

  useEffect(() => {
    if (!selectedClaimId) {
      setSelectedHistory(null);
      return;
    }
    let cancelled = false;
    setHistoryLoading(true);
    void getClaimHistory(selectedClaimId)
      .then((res) => {
        if (!cancelled) setSelectedHistory(res);
      })
      .catch(() => {
        if (!cancelled) setSelectedHistory(null);
      })
      .finally(() => {
        if (!cancelled) setHistoryLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedClaimId, nodes.length]);

  useEffect(() => {
    void refreshGraphAndState(null, null, includeHistory);
  }, [refreshGraphAndState, includeHistory]);

  useEffect(() => {
    let es: EventSource | null = null;
    try {
      es = new EventSource(getEventsStreamUrl());
      es.onmessage = (evt) => {
        try {
          const parsed = JSON.parse(evt.data) as { event?: string };
          if (
            parsed.event &&
            [
              "INGEST_RESULT",
              "SCENARIO_COMPLETE",
              "CONFLICT_RESOLVED",
              "EVIDENCE_RETRACTED",
              "TAMPER_SIMULATED",
              "TAMPER_RESTORED",
              "CHAT_TURN",
              "WORKSPACE_RESET",
            ].includes(parsed.event)
          ) {
            void refreshGraphAndState();
          }
        } catch {
          // Ignore keepalive heartbeats.
        }
      };
    } catch {
      // Fallback gracefully if EventSource fails.
    }
    return () => {
      es?.close();
    };
  }, [refreshGraphAndState]);

  async function handleResetAll() {
    setSending(false);
    setMessages([]);
    setHighlightedIds([]);
    setSelectedClaimId(null);
    setSelectedHistory(null);
    setLatestRagCompare(null);
    setActiveTValid(null);
    setActiveTTx(null);
    try {
      await resetWorkspace();
    } catch (err) {
      setStatusError(err instanceof Error ? err.message : "Reset failed");
    }
    await refreshGraphAndState(null, null, includeHistory);
  }

  async function handleSendLiveChat(payload: {
    message: string;
    sourceId: string;
    authorityTier: string;
    contextFrame: Record<string, string>;
  }) {
    setSending(true);
    setStatusError(null);

    const userMsg: ChatMessage = {
      id: `user_${Date.now()}`,
      role: "user",
      content: payload.message,
      authorityLabel: sourceCaptionForTier(payload.authorityTier),
    };

    const historyPayload = messages.slice(-8).map((m) => ({
      role: m.role,
      content: m.content,
    }));

    setMessages((prev) => [...prev, userMsg]);

    try {
      const res = await sendChatTurn({
        message: payload.message,
        history: historyPayload,
        source_id: payload.sourceId,
        authority_tier: payload.authorityTier,
        context_frame: payload.contextFrame,
      });

      const asstMsg: ChatMessage = {
        id: `assistant_${Date.now()}`,
        role: "assistant",
        content: res.assistant_message,
        toolCalls: res.tool_calls as ChatToolCall[],
        highlightedIds: res.highlighted_claim_ids,
        naiveRagComparison: res.naive_rag_comparison,
      };

      setMessages((prev) => [...prev, asstMsg]);
      setHighlightedIds(res.highlighted_claim_ids);
      if (res.highlighted_claim_ids[0]) {
        setSelectedClaimId(res.highlighted_claim_ids[0]);
      }
      if (res.naive_rag_comparison) {
        setLatestRagCompare(res.naive_rag_comparison);
        setBottomTab("compare");
      }
      await refreshGraphAndState();
    } catch (err) {
      const errText = err instanceof Error ? err.message : "Failed sending message";
      setStatusError(errText);
      setMessages((prev) => [
        ...prev,
        {
          id: `err_${Date.now()}`,
          role: "assistant",
          content: `Backend error: ${errText}`,
        },
      ]);
    } finally {
      setSending(false);
    }
  }

  async function handleResolveConflict(
    claimId: string,
    winnerClaimId: string,
    rationale: string,
  ) {
    setBusyAction("resolve");
    try {
      await resolveConflict(claimId, {
        winner_claim_id: winnerClaimId,
        actor_id: "user",
        rationale,
      });
      setSelectedClaimId(winnerClaimId);
      setHighlightedIds([winnerClaimId]);
      await refreshGraphAndState();
    } catch (err) {
      setStatusError(err instanceof Error ? err.message : "Conflict resolution failed");
    } finally {
      setBusyAction(null);
    }
  }

  async function handleRetractClaim(claimId: string, reason: string) {
    setBusyAction("retract");
    try {
      await retractEvidence(claimId, {
        actor_id: "user",
        reason,
      });
      await refreshGraphAndState();
    } catch (err) {
      setStatusError(err instanceof Error ? err.message : "Retraction failed");
    } finally {
      setBusyAction(null);
    }
  }

  async function handleToggleTamper() {
    try {
      if (audit?.valid === false) {
        await restoreTamper();
      } else {
        await simulateTamper();
      }
      await refreshGraphAndState();
    } catch (err) {
      setStatusError(err instanceof Error ? err.message : "Audit check failed");
    }
  }

  async function handleApplyTimeTravel(tValid: string | null, tTx: string | null) {
    setActiveTValid(tValid);
    setActiveTTx(tTx);
    await refreshGraphAndState(tValid, tTx, includeHistory);
  }

  async function handleToggleIncludeHistory(next: boolean) {
    setIncludeHistory(next);
    await refreshGraphAndState(activeTValid, activeTTx, next);
  }

  const highlightedSet = useMemo(() => new Set(highlightedIds), [highlightedIds]);
  const ledgerTampered = audit?.valid === false;
  const conflictClustersCount = conflicts?.disputed_clusters.length ?? 0;

  return (
    <div className="flex min-h-screen flex-col bg-[var(--bg-canvas)] text-[var(--ink-primary)] lg:h-screen lg:overflow-hidden">
      {/* Minimal 48px Structural Header */}
      <header className="flex h-12 shrink-0 items-center justify-between border-b border-[var(--border-hairline)] bg-[var(--bg-surface)] px-5">
        <div className="flex items-center gap-4">
          <div className="flex items-center gap-2">
            <span className="flex h-5 w-5 items-center justify-center rounded-md bg-[var(--ink-primary)] text-[10px] font-semibold text-[var(--bg-surface)]">
              M
            </span>
            <span className="text-[13px] font-semibold tracking-[-0.015em] text-[var(--ink-primary)]">
              MemoryMesh
            </span>
          </div>

          <button
            type="button"
            onClick={() => void handleToggleTamper()}
            title="Click to test tamper detection or restore the audit log"
            className={`inline-flex items-center gap-1.5 text-xs transition ${
              ledgerTampered
                ? "font-medium text-rose-600 dark:text-rose-400"
                : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
            }`}
          >
            <span
              className={`h-1.5 w-1.5 rounded-full ${
                ledgerTampered ? "bg-rose-500" : "bg-emerald-500"
              }`}
            />
            {ledgerTampered ? "Tamper detected — restore" : "Audit verified"}
          </button>

          {health && health.status !== "ok" ? (
            <span className="text-xs text-rose-600 dark:text-rose-400">API offline</span>
          ) : null}
        </div>

        <div className="flex items-center gap-4">
          {conflictClustersCount > 0 ? (
            <button
              type="button"
              onClick={() => {
                const cid =
                  conflicts?.disputed_claims[0]?.claim_id ??
                  conflicts?.disputed_clusters[0]?.claims[0]?.claim_id;
                if (cid) setSelectedClaimId(cid);
                setBottomTab("inspector");
              }}
              className="text-xs font-medium text-rose-600 underline underline-offset-4 dark:text-rose-400"
            >
              {conflictClustersCount} conflict to resolve
            </button>
          ) : null}

          <button
            type="button"
            onClick={toggleTheme}
            aria-label={isDark ? "Switch to light mode" : "Switch to dark mode"}
            title={isDark ? "Light mode" : "Dark mode"}
            className="inline-flex h-7 w-7 items-center justify-center rounded-md text-[var(--ink-secondary)] transition hover:bg-[var(--bg-hover)] hover:text-[var(--ink-primary)]"
          >
            {isDark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
          </button>
        </div>
      </header>

      {statusError ? (
        <div className="border-b border-rose-500/30 bg-rose-500/10 px-5 py-1.5 text-xs text-rose-600 dark:text-rose-400">
          {statusError}
        </div>
      ) : null}

      {/* Flush 50 / 50 Split Workbench */}
      <main className="grid flex-1 min-h-0 lg:grid-cols-12">
        {/* Left Half: Multi-Turn Chat */}
        <div className="min-h-[480px] border-b border-[var(--border-hairline)] lg:col-span-6 lg:min-h-0 lg:border-b-0 lg:border-r">
          <ChatPanel
            messages={messages}
            sending={sending}
            onResetAll={() => void handleResetAll()}
            onSendMessage={handleSendLiveChat}
          />
        </div>

        {/* Right Half: Top Live Graph + Bottom Inspector & Verification */}
        <div className="flex min-h-0 flex-col lg:col-span-6">
          {/* Top Right: Live Memory Graph / Impact Flow */}
          <section
            aria-label="Live Memory Graph"
            className="flex min-h-[280px] flex-[1.2] flex-col border-b border-[var(--border-hairline)] lg:min-h-0"
          >
            <div className="flex h-11 shrink-0 items-center justify-between border-b border-[var(--border-hairline)] bg-[var(--bg-surface)] px-4">
              <div className="flex items-center gap-3">
                <h2 className="text-[13px] font-medium tracking-[-0.01em] text-[var(--ink-primary)]">
                  Memory graph
                </h2>
                <span className="font-mono text-[11px] text-[var(--ink-muted)] tabular-nums">
                  {nodes.length} nodes · {edges.length} links
                </span>
                {activeTValid || activeTTx ? (
                  <button
                    type="button"
                    onClick={() => void handleApplyTimeTravel(null, null)}
                    className="text-[11px] font-medium text-[var(--ink-secondary)] underline underline-offset-4 hover:text-[var(--ink-primary)]"
                  >
                    Viewing past date ×
                  </button>
                ) : null}
              </div>

              <div className="flex items-center gap-4 text-xs">
                <button
                  type="button"
                  onClick={() => setGraphView("map")}
                  className={`font-medium transition ${
                    graphView === "map"
                      ? "text-[var(--ink-primary)] underline decoration-[var(--ink-primary)] decoration-2 underline-offset-4"
                      : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                  }`}
                >
                  Graph
                </button>
                <button
                  type="button"
                  onClick={() => setGraphView("blast")}
                  className={`font-medium transition ${
                    graphView === "blast"
                      ? "text-[var(--ink-primary)] underline decoration-[var(--ink-primary)] decoration-2 underline-offset-4"
                      : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                  }`}
                >
                  Dependencies
                </button>
              </div>
            </div>

            <div className="min-h-0 flex-1">
              {graphView === "map" ? (
                <EpistemicGraphCanvas
                  nodes={nodes}
                  edges={edges}
                  selectedClaimId={selectedClaimId}
                  highlightedIds={highlightedSet}
                  includeHistory={includeHistory}
                  onToggleIncludeHistory={(next) => void handleToggleIncludeHistory(next)}
                  isDark={isDark}
                  onSelectClaim={(cid) => {
                    setSelectedClaimId(cid);
                    setBottomTab("inspector");
                  }}
                />
              ) : (
                <BlastRadiusDag
                  nodes={nodes}
                  edges={edges}
                  selectedClaimId={selectedClaimId}
                  isDark={isDark}
                  onSelectClaim={(cid) => {
                    setSelectedClaimId(cid);
                    setBottomTab("inspector");
                  }}
                />
              )}
            </div>
          </section>

          {/* Bottom Right: Inspector, Compare vs RAG, Time & Benchmarks */}
          <div className="flex min-h-[240px] flex-1 flex-col lg:min-h-0">
            <StateProofTray
              activeTab={bottomTab}
              onTabChange={setBottomTab}
              nodes={nodes}
              conflicts={conflicts}
              selectedHistory={selectedHistory}
              historyLoading={historyLoading}
              busyAction={busyAction}
              onRetractClaim={handleRetractClaim}
              onResolveConflict={handleResolveConflict}
              onSelectClaim={setSelectedClaimId}
              latestRagCompare={latestRagCompare}
              onUpdateRagCompare={setLatestRagCompare}
              sampleQueries={[]}
              activeTValid={activeTValid}
              activeTTx={activeTTx}
              onApplyTimeTravel={handleApplyTimeTravel}
              telemetry={telemetry}
              benchmarkReport={benchmarkReport}
              onBenchmarkComplete={setBenchmarkReport}
              onRefreshTelemetry={() => refreshGraphAndState()}
              isDark={isDark}
            />
          </div>
        </div>
      </main>
    </div>
  );
}
