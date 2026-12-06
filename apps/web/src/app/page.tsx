"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  Database,
  GitBranch,
  Moon,
  Network,
  ShieldAlert,
  ShieldCheck,
  Sun,
} from "lucide-react";
import {
  compareRagBaseline,
  getClaimHistory,
  getConflicts,
  getEventsStreamUrl,
  getGraph,
  getHealth,
  getTelemetry,
  listScenarios,
  queryMemory,
  resolveConflict,
  restoreTamper,
  retractEvidence,
  runScenario,
  sendChatTurn,
  simulateTamper,
  verifyAudit,
} from "@/lib/api";
import { buildToolCallsFromScenarioEvents, STORY_TURNS } from "@/lib/storyTurns";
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
  SampleQuery,
  ScenarioEventItem,
  TelemetryResponse,
} from "@/lib/types";
import { ChatPanel } from "@/components/ChatPanel";
import { EpistemicGraphCanvas } from "@/components/EpistemicGraphCanvas";
import { BlastRadiusDag } from "@/components/BlastRadiusDag";
import { StateProofTray, type BottomTrayTab } from "@/components/StateProofTray";

const DEFAULT_SCENARIO = "founder_companion_14";

function authorityLabelForTier(tier: string): string {
  switch (tier) {
    case "T1_SYSTEM_OF_RECORD":
      return "System Record";
    case "T2_OWNER_OR_EXEC":
      return "Founder";
    case "T3_TEAM_OR_CHAT":
      return "Team Chat";
    default:
      return "External / Untrusted";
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
  const [sampleQueries, setSampleQueries] = useState<SampleQuery[]>([]);

  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [sending, setSending] = useState(false);
  const [storyPlaying, setStoryPlaying] = useState(false);
  const [storyIndex, setStoryIndex] = useState(0);
  const storyRunIdRef = useRef(0);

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

  // Sync light/dark theme after hydration so SSR and client initial pass match cleanly.
  useEffect(() => {
    try {
      const saved = window.localStorage.getItem("mm_theme");
      const prefersDark =
        saved === "dark" ||
        (saved === null && window.matchMedia("(prefers-color-scheme: dark)").matches);
      setIsDark(prefersDark);
      document.documentElement.classList.toggle("dark", prefersDark);
    } catch {
      // Ignore storage access failures in locked sandboxes.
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

  // Load full claim inspection detail whenever selectedClaimId changes.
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
    void listScenarios()
      .then((res) => {
        const found = res.scenarios.find((s) => s.scenario_id === DEFAULT_SCENARIO);
        if (found?.sample_queries) setSampleQueries(found.sample_queries);
      })
      .catch(() => {
        // Ignore transient scenario listing failure.
      });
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
            ].includes(parsed.event)
          ) {
            void refreshGraphAndState();
          }
        } catch {
          // Ignore keepalive heartbeats.
        }
      };
    } catch {
      // Fallback safely without breaking UI if EventSource fails.
    }
    return () => {
      es?.close();
    };
  }, [refreshGraphAndState]);

  const executeSingleStoryTurn = useCallback(
    async (turnIdx: number, runId: number): Promise<boolean> => {
      const spec = STORY_TURNS[turnIdx];
      if (!spec || storyRunIdRef.current !== runId) return false;

      const userMsg: ChatMessage = {
        id: `story_user_${spec.id}_${Date.now()}`,
        role: "user",
        content: spec.userMessage,
        senderLabel: spec.senderName,
        authorityLabel: spec.authorityLabel,
        turnLabel: spec.label,
      };
      setMessages((prev) => [...prev, userMsg]);
      setSending(true);
      setStatusError(null);

      try {
        const executedItems: ScenarioEventItem[] = [];
        for (const stepIdx of spec.stepIndices) {
          if (storyRunIdRef.current !== runId) return false;
          const res = await runScenario(DEFAULT_SCENARIO, {
            stepIndex: stepIdx,
            reset: stepIdx === 0,
          });
          executedItems.push(...res.events);
        }

        const { toolCalls, highlightedIds: touched } =
          buildToolCallsFromScenarioEvents(executedItems);

        if (spec.alsoCompareRagQuery) {
          const cmp = await compareRagBaseline({
            query_text: spec.alsoCompareRagQuery.query_text,
            mode: "PRESENT",
            frame: spec.alsoCompareRagQuery.frame ?? {},
            entities: spec.alsoCompareRagQuery.entities ?? [],
            top_k: 5,
          });
          setLatestRagCompare(cmp);
          toolCalls.push({
            id: `tc_cmp_${spec.id}`,
            tool_name: "compare_rag",
            status: "ok",
            latency_ms: Math.round(cmp.memorymesh.latency_ms),
            arguments: { query: spec.alsoCompareRagQuery.query_text },
            summary: `MemoryMesh: ${cmp.memorymesh.leak_count} leaks vs Naive RAG: ${cmp.naive_rag.total_leaks} leaks`,
            result: {
              memorymesh_answer: cmp.memorymesh.synthesized_answer,
              naive_rag_answer: cmp.naive_rag.synthesized_answer,
            },
          });
        }

        if (spec.alsoTimeTravelCheck) {
          const tt = await queryMemory({
            query_text: spec.alsoTimeTravelCheck.query_text,
            mode: spec.alsoTimeTravelCheck.mode,
            frame: spec.alsoTimeTravelCheck.frame ?? {},
            t_valid: spec.alsoTimeTravelCheck.t_valid,
            t_tx: spec.alsoTimeTravelCheck.t_tx,
            entities: spec.alsoTimeTravelCheck.entities ?? [],
            top_k: 5,
            include_proof: true,
          });
          toolCalls.push({
            id: `tc_tt_${spec.id}`,
            tool_name: "time_travel_check",
            status: "ok",
            latency_ms: Math.round(tt.latency_ms),
            arguments: {
              world_date: spec.alsoTimeTravelCheck.t_valid.slice(0, 10),
              ai_knowledge_date: spec.alsoTimeTravelCheck.t_tx.slice(0, 10),
            },
            summary: `Verified past AI snapshot with ${tt.leak_count} leaks (${tt.claims.length} matched)`,
            result: {
              answer: tt.synthesized_answer,
            },
          });
        }

        if (storyRunIdRef.current !== runId) return false;

        const assistantMsg: ChatMessage = {
          id: `story_asst_${spec.id}_${Date.now()}`,
          role: "assistant",
          content: spec.assistantSummary(executedItems),
          turnLabel: spec.label,
          toolCalls,
          highlightedIds: touched,
        };

        setMessages((prev) => [...prev, assistantMsg]);
        setHighlightedIds(touched);
        if (touched[0]) setSelectedClaimId(touched[0]);
        if (spec.focusTab) setBottomTab(spec.focusTab);
        setStoryIndex(turnIdx + 1);

        await refreshGraphAndState(null, null, includeHistory);
        return true;
      } catch (err) {
        setStatusError(err instanceof Error ? err.message : "Failed executing demo turn");
        return false;
      } finally {
        setSending(false);
      }
    },
    [refreshGraphAndState, includeHistory],
  );

  async function handleStartStory() {
    if (sending || storyPlaying) return;
    const nextRunId = storyRunIdRef.current + 1;
    storyRunIdRef.current = nextRunId;
    setStoryPlaying(true);

    let startAt = storyIndex;
    if (startAt >= STORY_TURNS.length) {
      startAt = 0;
      setMessages([]);
      setStoryIndex(0);
    }

    for (let i = startAt; i < STORY_TURNS.length; i += 1) {
      if (storyRunIdRef.current !== nextRunId) break;
      const ok = await executeSingleStoryTurn(i, nextRunId);
      if (!ok) break;
      if (i < STORY_TURNS.length - 1) {
        await new Promise((r) => setTimeout(r, 950));
      }
    }

    if (storyRunIdRef.current === nextRunId) {
      setStoryPlaying(false);
    }
  }

  async function handleNextStoryTurn() {
    if (sending || storyPlaying || storyIndex >= STORY_TURNS.length) return;
    const nextRunId = storyRunIdRef.current + 1;
    storyRunIdRef.current = nextRunId;
    await executeSingleStoryTurn(storyIndex, nextRunId);
  }

  async function handleResetAll() {
    storyRunIdRef.current += 1;
    setStoryPlaying(false);
    setSending(false);
    setMessages([]);
    setStoryIndex(0);
    setHighlightedIds([]);
    setSelectedClaimId(null);
    setSelectedHistory(null);
    setLatestRagCompare(null);
    setActiveTValid(null);
    setActiveTTx(null);
    await refreshGraphAndState(null, null, includeHistory);
  }

  async function handleSendLiveChat(payload: {
    message: string;
    sourceId: string;
    authorityTier: string;
    contextFrame: Record<string, string>;
  }) {
    storyRunIdRef.current += 1;
    setStoryPlaying(false);
    setSending(true);
    setStatusError(null);

    const userMsg: ChatMessage = {
      id: `user_${Date.now()}`,
      role: "user",
      content: payload.message,
      senderLabel: authorityLabelForTier(payload.authorityTier),
      authorityLabel:
        Object.keys(payload.contextFrame).length > 0
          ? Object.entries(payload.contextFrame)
              .map(([k, v]) => `${k}=${v}`)
              .join(", ")
          : undefined,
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
          content: `Could not reach backend: ${errText}`,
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
        actor_id: "operator_ui",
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
        actor_id: "operator_ui",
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
      setStatusError(err instanceof Error ? err.message : "Tamper check action failed");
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
      {/* Minimal 56px Top Bar */}
      <header className="flex h-14 shrink-0 items-center justify-between gap-3 border-b border-[var(--border-hairline)] bg-[var(--bg-surface)] px-4 lg:px-5">
        <div className="flex items-center gap-3">
          <div className="flex items-center gap-2">
            <div className="flex h-8 w-8 items-center justify-center rounded-xl bg-[var(--ink-primary)] text-[var(--bg-surface)]">
              <Database className="h-4 w-4" />
            </div>
            <div>
              <span className="text-sm font-semibold tracking-tight text-[var(--ink-primary)]">
                MemoryMesh
              </span>
              <span className="ml-2 hidden text-xs text-[var(--ink-muted)] sm:inline">
                Verifiable AI Memory
              </span>
            </div>
          </div>

          <button
            type="button"
            onClick={() => void handleToggleTamper()}
            title="Click to test tamper detection or restore the audit ledger"
            className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-medium transition ${
              ledgerTampered
                ? "border-rose-500/40 bg-rose-500/10 text-rose-700 dark:text-rose-300"
                : "border-emerald-500/30 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300 hover:bg-emerald-500/15"
            }`}
          >
            {ledgerTampered ? (
              <>
                <ShieldAlert className="h-3.5 w-3.5" />
                Tamper Detected · Click to Restore
              </>
            ) : (
              <>
                <ShieldCheck className="h-3.5 w-3.5" />
                Ledger Verified
              </>
            )}
          </button>

          {health && health.status !== "ok" ? (
            <span className="rounded-full border border-rose-500/30 bg-rose-500/10 px-2 py-0.5 text-[11px] text-rose-700 dark:text-rose-300">
              API Issue
            </span>
          ) : null}
        </div>

        <div className="flex items-center gap-2">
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
              className="inline-flex items-center gap-1 rounded-full border border-rose-500/40 bg-rose-500/10 px-2.5 py-1 text-[11px] font-medium text-rose-700 dark:text-rose-300"
            >
              <AlertTriangle className="h-3 w-3" />
              {conflictClustersCount} Conflict Waiting
            </button>
          ) : null}

          {telemetry?.llm?.live_calls ? (
            <span className="hidden rounded-full border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2.5 py-1 font-mono text-[11px] text-[var(--ink-secondary)] md:inline-flex">
              Groq {telemetry.llm.overall_p50_ms.toFixed(0)}ms · {telemetry.llm.live_calls} live
            </span>
          ) : null}

          <button
            type="button"
            onClick={toggleTheme}
            aria-label={isDark ? "Switch to light mode" : "Switch to dark mode"}
            title={isDark ? "Light mode" : "Dark mode"}
            className="inline-flex h-8 w-8 items-center justify-center rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[var(--ink-secondary)] transition hover:bg-[var(--bg-hover)] hover:text-[var(--ink-primary)]"
          >
            {isDark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
          </button>
        </div>
      </header>

      {statusError ? (
        <div className="border-b border-rose-500/30 bg-rose-500/10 px-4 py-1.5 text-xs text-rose-700 dark:text-rose-300">
          {statusError}
        </div>
      ) : null}

      {/* Main 50 / 50 Split Screen */}
      <main className="grid flex-1 gap-3.5 p-3.5 lg:grid-cols-12 lg:overflow-hidden">
        {/* Left Half: Multi-Turn Conversation + Real Tool Calls */}
        <div className="min-h-[480px] lg:col-span-6 lg:h-full lg:min-h-0">
          <ChatPanel
            messages={messages}
            sending={sending}
            storyPlaying={storyPlaying}
            storyIndex={storyIndex}
            totalStoryTurns={STORY_TURNS.length}
            onStartStory={() => void handleStartStory()}
            onNextStoryTurn={() => void handleNextStoryTurn()}
            onResetAll={() => void handleResetAll()}
            onSendMessage={handleSendLiveChat}
            onSelectClaim={(cid) => {
              setSelectedClaimId(cid);
              setBottomTab("inspector");
            }}
          />
        </div>

        {/* Right Half: Top Live Morphing Graph + Bottom Live State & Proof Tray */}
        <div className="flex flex-col gap-3.5 lg:col-span-6 lg:h-full lg:min-h-0">
          {/* Top Right: Live Memory Graph or Impact Flow */}
          <section
            aria-label="Live Memory Graph"
            className="flex min-h-[290px] flex-[1.2] flex-col overflow-hidden rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] shadow-sm lg:min-h-0"
          >
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-hairline)] px-4 py-2">
              <div className="flex items-center gap-2">
                <span className="h-2 w-2 rounded-full bg-emerald-500" />
                <h2 className="text-xs font-semibold text-[var(--ink-primary)]">
                  Live Memory Graph
                </h2>
                <span className="font-mono text-[11px] text-[var(--ink-muted)] tabular-nums">
                  {nodes.length} nodes · {edges.length} links
                </span>
                {activeTValid || activeTTx ? (
                  <button
                    type="button"
                    onClick={() => void handleApplyTimeTravel(null, null)}
                    className="rounded-full bg-[var(--accent-soft)] px-2 py-0.5 text-[10px] font-medium text-[var(--accent-primary)]"
                  >
                    Viewing Past Date ×
                  </button>
                ) : null}
              </div>

              <div className="flex items-center gap-1 rounded-xl bg-[var(--bg-subtle)] p-0.5">
                <button
                  type="button"
                  onClick={() => setGraphView("map")}
                  className={`inline-flex items-center gap-1 rounded-lg px-2.5 py-1 text-xs font-medium transition ${
                    graphView === "map"
                      ? "bg-[var(--bg-surface)] text-[var(--ink-primary)] shadow-sm"
                      : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                  }`}
                >
                  <Network className="h-3 w-3" />
                  Memory Map
                </button>
                <button
                  type="button"
                  onClick={() => setGraphView("blast")}
                  className={`inline-flex items-center gap-1 rounded-lg px-2.5 py-1 text-xs font-medium transition ${
                    graphView === "blast"
                      ? "bg-[var(--bg-surface)] text-[var(--ink-primary)] shadow-sm"
                      : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                  }`}
                >
                  <GitBranch className="h-3 w-3" />
                  Impact Flow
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

          {/* Bottom Right: Live State Counters, Inspector, vs Naive RAG, Time & Lab */}
          <div className="flex min-h-[250px] flex-1 flex-col lg:min-h-0">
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
              sampleQueries={sampleQueries}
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
