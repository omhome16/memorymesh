"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Activity, Database, FileText, House, Layers, Leaf, MessageCircle, Moon, Play, Search, ShieldCheck, Sun } from "lucide-react";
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
  runScenario,
  simulateTamper,
  streamChatTurn,
  verifyAudit,
} from "@/lib/api";
import type {
  AuditVerifyResponse,
  ChatMessage,
  ChatToolCall,
  ClaimHistoryResponse,
  ConflictsResponse,
  EntityRecord,
  GraphEdge,
  GraphNode,
  HealthResponse,
  MeshBenchReport,
  RagCompareResponse,
  SampleQuery,
  TelemetryResponse,
} from "@/lib/types";
import { ChatPanel } from "@/components/ChatPanel";
import { EpistemicGraphCanvas } from "@/components/EpistemicGraphCanvas";
import { BlastRadiusDag } from "@/components/BlastRadiusDag";
import { StateProofTray, type BottomTrayTab } from "@/components/StateProofTray";
import { ClaimAuditTimeline, ClaimReconciliation } from "@/components/Reconciliation";
import { formatClaimValue, getStatusMeta } from "@/lib/epistemic";

const WORKBENCH_VIEWS = [
  { id: "overview", label: "Overview", icon: House },
  { id: "workbench", label: "Workbench", icon: Layers },
  { id: "conversation", label: "Conversation", icon: MessageCircle },
  { id: "index", label: "Memory index", icon: Database },
  { id: "sources", label: "Sources", icon: FileText },
  { id: "activity", label: "Activity", icon: Activity },
] as const;
type WorkbenchView = typeof WORKBENCH_VIEWS[number]["id"];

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
  const [entities, setEntities] = useState<EntityRecord[]>([]);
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
  const [graphError, setGraphError] = useState<string | null>(null);
  const [statusError, setStatusError] = useState<string | null>(null);
  const [loadingExample, setLoadingExample] = useState(false);
  const [resetting, setResetting] = useState(false);
  const [sampleQueries, setSampleQueries] = useState<SampleQuery[]>([]);
  const [view, setView] = useState<WorkbenchView>("workbench");
  const [workspaceSearch, setWorkspaceSearch] = useState("");
  const graphRequest = useRef(0);
  const selectedNode = nodes.find((node) => node.claim_id === selectedClaimId) ?? null;
  const workspaceHasClaims = Boolean(health?.claim_count ?? nodes.length);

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
      const requestId = ++graphRequest.current;
      try {
        const [graphRes, conflictsRes, auditRes, healthRes, telemetryRes] =
          await Promise.all([
            getGraph({ include_history: ih, t_valid: tv, t_tx: tt }),
            getConflicts(),
            verifyAudit(),
            getHealth(),
            getTelemetry(),
          ]);

        if (requestId !== graphRequest.current) return;
        setNodes(graphRes.nodes);
        setEdges(graphRes.edges);
        setEntities(graphRes.entities ?? []);
        setConflicts(conflictsRes);
        setAudit(auditRes);
        setHealth(healthRes);
        setTelemetry(telemetryRes);
        setGraphError(null);

        setSelectedClaimId((prev) => {
          if (prev && graphRes.nodes.some((n) => n.claim_id === prev)) return prev;
          return graphRes.nodes[0]?.claim_id ?? null;
        });
      } catch (err) {
        if (requestId === graphRequest.current) {
          setGraphError(err instanceof Error ? err.message : "Backend API offline");
        }
      }
    },
    [activeTValid, activeTTx, includeHistory],
  );

  useEffect(() => {
    if (!selectedClaimId) {
      setSelectedHistory(null);
      setHistoryLoading(false);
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
  }, [selectedClaimId, selectedNode]);

  useEffect(() => {
    void refreshGraphAndState();
  }, [refreshGraphAndState]);

  useEffect(() => {
    if (typeof EventSource === "undefined") return;
    const stream = new EventSource(getEventsStreamUrl());
    const changes = [
      "INGEST_COMPLETE", "CONFLICT_RESOLVED", "EVIDENCE_RETRACTED", "TAMPER_SIMULATED",
      "TAMPER_RESTORED", "WORKSPACE_RESET", "BENCHMARK_COMPLETE",
    ];
    let pending: ReturnType<typeof setTimeout> | undefined;
    const refresh = () => {
      clearTimeout(pending);
      pending = setTimeout(() => void refreshGraphAndState(), 180);
    };
    for (const event of changes) stream.addEventListener(event, refresh);
    return () => {
      clearTimeout(pending);
      stream.close();
    };
  }, [refreshGraphAndState]);

  async function handleLoadExample() {
    if (loadingExample || sending || resetting || workspaceHasClaims) return;
    setLoadingExample(true);
    setStatusError(null);
    try {
      const example = await runScenario("everyday_companion_6", { reset: false });
      setSampleQueries(example.sample_queries);
      setMessages([{
        id: example.scenario_id,
        role: "assistant",
        content: "Loaded " + example.summary.steps_executed +
          " sample observations. Select a graph claim to inspect its evidence, or try a query under Time & Benchmarks.",
      }]);
      setBottomTab("inspector");
      setGraphView("map");
      setView("workbench");
      setIncludeHistory(true);
      setActiveTValid(null);
      setActiveTTx(null);
      await refreshGraphAndState(null, null, true);
    } catch (err) {
      setStatusError(err instanceof Error ? err.message : "Could not load the sample");
    } finally {
      setLoadingExample(false);
    }
  }

  async function handleResetAll() {
    setResetting(true);
    setStatusError(null);
    try {
      await resetWorkspace();
      setMessages([]);
      setHighlightedIds([]);
      setSelectedClaimId(null);
      setSelectedHistory(null);
      setLatestRagCompare(null);
      setSampleQueries([]);
      setWorkspaceSearch("");
      setActiveTValid(null);
      setActiveTTx(null);
      await refreshGraphAndState(null, null, includeHistory);
    } catch (err) {
      setStatusError(err instanceof Error ? err.message : "Reset failed");
    } finally {
      setResetting(false);
    }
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

    const asstId = `assistant_${Date.now()}`;
    const placeholderMsg: ChatMessage = {
      id: asstId,
      role: "assistant",
      content: "",
      streaming: true,
    };

    setMessages((prev) => [...prev, userMsg, placeholderMsg]);

    try {
      const res = await streamChatTurn(
        {
          message: payload.message,
          history: historyPayload,
          source_id: payload.sourceId,
          authority_tier: payload.authorityTier,
          context_frame: payload.contextFrame,
        },
        {
          onTrace: (trace) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === asstId
                  ? {
                      ...m,
                      toolCalls: (trace.tool_calls as ChatToolCall[]) ?? m.toolCalls,
                      highlightedIds: trace.highlighted_claim_ids ?? m.highlightedIds,
                      naiveRagComparison: trace.naive_rag_comparison ?? m.naiveRagComparison,
                    }
                  : m,
              ),
            );
          },
          onToken: (tok) => {
            setMessages((prev) =>
              prev.map((m) => (m.id === asstId ? { ...m, content: `${m.content}${tok}` } : m)),
            );
          },
        },
      );

      setMessages((prev) =>
        prev.map((m) =>
          m.id === asstId
            ? {
                ...m,
                content: res.assistant_message,
                streaming: false,
                toolCalls: res.tool_calls as ChatToolCall[],
                highlightedIds: res.highlighted_claim_ids,
                naiveRagComparison: res.naive_rag_comparison,
              }
            : m,
        ),
      );
      setHighlightedIds(res.highlighted_claim_ids);
      if (res.highlighted_claim_ids[0]) {
        setSelectedClaimId(res.highlighted_claim_ids[0]);
        setBottomTab("inspector");
      }
      if (res.naive_rag_comparison) {
        setLatestRagCompare(res.naive_rag_comparison);
      }
      await refreshGraphAndState();
    } catch (err) {
      const errText = err instanceof Error ? err.message : "Failed sending message";
      setStatusError(errText);
      setMessages((prev) =>
        prev.map((m) =>
          m.id === asstId
            ? {
                ...m,
                content: `Backend error: ${errText}`,
                streaming: false,
              }
            : m,
        ),
      );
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
    setStatusError(null);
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
    setStatusError(null);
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
    setStatusError(null);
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

  function handleApplyTimeTravel(tValid: string | null, tTx: string | null) {
    setActiveTValid(tValid);
    setActiveTTx(tTx);
  }

  function handleToggleIncludeHistory(next: boolean) {
    setIncludeHistory(next);
  }

  const highlightedSet = useMemo(() => new Set(highlightedIds), [highlightedIds]);
  const sources = useMemo(() => {
    const bySource = new Map<string, GraphNode>();
    for (const node of nodes) {
      const previous = bySource.get(node.primary_source_id);
      if (!previous || node.t_tx_start > previous.t_tx_start) bySource.set(node.primary_source_id, node);
    }
    return Array.from(bySource.values()).sort((a, b) => a.primary_source_id.localeCompare(b.primary_source_id));
  }, [nodes]);
  const activity = useMemo(() => [...nodes].sort((a, b) => b.t_tx_start.localeCompare(a.t_tx_start)), [nodes]);
  const claimHistory = selectedHistory?.claim.claim_id === selectedClaimId ? selectedHistory : null;
  const historical = Boolean(activeTValid || activeTTx);
  const ledgerTampered = audit?.valid === false;
  const conflictClustersCount = conflicts?.disputed_clusters.length ?? 0;
  const displayedError = statusError ?? graphError;

  function showClaim(claimId: string) {
    setSelectedClaimId(claimId);
    setBottomTab("inspector");
    setView("workbench");
  }

  return (
    <div className="ledger-workspace">
      <aside className="ledger-sidebar" aria-label="Workspace navigation">
        <div className="ledger-brand">
          <Leaf className="h-6 w-6 text-[var(--clay)]" aria-hidden="true" /> MemoryMesh
        </div>
        <nav aria-label="Workspace sections">
          {WORKBENCH_VIEWS.map(({ id, label, icon: Icon }) => (
            <button key={id} type="button" aria-current={view === id ? "page" : undefined}
              onClick={() => setView(id)} className="ledger-nav-item">
              <Icon className="h-[18px] w-[18px] shrink-0" aria-hidden="true" /> {label}
            </button>
          ))}
        </nav>
        <div className="ledger-connection">
          <span className={health?.status === "ok" ? "status-light status-light-ready" : "status-light"} />
          <span>{graphError ? "Workspace offline" : health?.status === "ok" ? "Workspace online" : "Connecting"}</span>
        </div>
      </aside>

      <header className="ledger-header">
        <p className="ledger-breadcrumb">
          <span>Personal workspace</span><span aria-hidden="true">/</span>
          <strong>{WORKBENCH_VIEWS.find((item) => item.id === view)?.label}</strong>
        </p>
        <form className="ledger-search" onSubmit={(event) => {
          event.preventDefault();
          setView("index");
        }}>
          <Search className="h-4 w-4 shrink-0" aria-hidden="true" />
          <input aria-label="Search memories" placeholder="Search memories and sources…" type="search"
            value={workspaceSearch} onChange={(event) => setWorkspaceSearch(event.target.value)}
            onFocus={() => { if (workspaceSearch) setView("index"); }} />
          <button type="submit" className="sr-only">Search</button>
        </form>
        <div className="flex shrink-0 items-center gap-1 sm:gap-2">
          <button type="button" disabled={!audit || sending || loadingExample}
            onClick={() => void handleToggleTamper()}
            title="Simulate audit tampering or restore the audit log"
            className={ledgerTampered ? "workbench-status text-rose-700 dark:text-rose-300" : "workbench-status"}>
            <ShieldCheck className="h-4 w-4 shrink-0" aria-hidden="true" />
            {ledgerTampered ? "Tamper detected — restore" : audit?.valid ? "Audit verified" : "Checking audit"}
          </button>
          <button type="button" onClick={toggleTheme}
            aria-label={isDark ? "Switch to light mode" : "Switch to dark mode"}
            className="workbench-icon">
            {isDark ? <Sun className="h-[18px] w-[18px]" /> : <Moon className="h-[18px] w-[18px]" />}
          </button>
        </div>
      </header>

      <main className="ledger-main">
        {displayedError && <div role="alert" className="ledger-error">{displayedError}</div>}

        {view === "workbench" && (
          <>
            <div className="ledger-action-row">
              {!workspaceHasClaims && (
                <button type="button" className="workbench-primary" onClick={() => void handleLoadExample()}
                  disabled={loadingExample || sending || resetting || health?.status !== "ok"}>
                  <Play className="h-4 w-4" aria-hidden="true" />
                  {loadingExample ? "Loading scenario…" : "Load sample scenario"}
                </button>
              )}
              {!historical && conflictClustersCount > 0 && (
                <button type="button" className="workbench-status text-rose-700 dark:text-rose-300"
                  onClick={() => {
                    const claim = conflicts?.disputed_clusters[0]?.claims[0];
                    if (claim) showClaim(claim.claim_id);
                  }}>
                  {conflictClustersCount} {conflictClustersCount === 1 ? "conflict" : "conflicts"} to resolve
                </button>
              )}
            </div>

            <ClaimReconciliation node={selectedNode} history={claimHistory} historical={historical} />

            <section aria-label="Live Memory Graph" className="ledger-graph">
              <div className="ledger-graph-header">
                <span className="font-mono text-xs text-[var(--ink-secondary)]">{nodes.length} nodes · {edges.length} links</span>
                {historical && (
                  <button type="button" onClick={() => handleApplyTimeTravel(null, null)} className="workbench-switch">
                    Viewing past date · Reset
                  </button>
                )}
                <div className="flex items-center gap-1">
                  <button type="button" aria-pressed={graphView === "map"} className="workbench-switch"
                    onClick={() => setGraphView("map")}>Graph</button>
                  <button type="button" aria-pressed={graphView === "blast"} className="workbench-switch"
                    onClick={() => setGraphView("blast")}>Dependencies</button>
                </div>
              </div>
              <div className="min-h-0 flex-1">
                {graphView === "map" ? (
                  <EpistemicGraphCanvas
                    nodes={nodes} edges={edges} entities={entities} selectedClaimId={selectedClaimId}
                    highlightedIds={highlightedSet} includeHistory={includeHistory}
                    onToggleIncludeHistory={handleToggleIncludeHistory} isDark={isDark} onSelectClaim={showClaim}
                  />
                ) : (
                  <BlastRadiusDag nodes={nodes} edges={edges} selectedClaimId={selectedClaimId}
                    isDark={isDark} onSelectClaim={showClaim} />
                )}
              </div>
            </section>
            <ClaimAuditTimeline history={claimHistory} />
          </>
        )}

        {view === "conversation" && (
          <div className="ledger-conversation">
            <ChatPanel messages={messages} sending={sending || loadingExample || resetting} hasClaims={workspaceHasClaims}
              onResetAll={() => void handleResetAll()} onSendMessage={handleSendLiveChat} />
          </div>
        )}

        {view === "overview" && (
          <section className="ledger-section">
            <p className="workbench-kicker">Personal workspace</p>
            <h2>Workspace overview</h2>
            <p>Inspect memory, its supporting sources, and the decisions recorded in the audit trail.</p>
            <dl className="ledger-counts">
              <div><dt>Claims</dt><dd>{health?.claim_count ?? "–"}</dd></div>
              <div><dt>Entities</dt><dd>{health?.entity_count ?? "–"}</dd></div>
              <div><dt>Audit records</dt><dd>{health?.audit_count ?? "–"}</dd></div>
            </dl>
            <button type="button" className="workbench-primary" onClick={() => setView("workbench")}>
              Open workbench
            </button>
          </section>
        )}

        {view === "index" && (
          <section className="ledger-section">
            <p className="workbench-kicker">Saved evidence</p>
            <h2>Memory index</h2>
            {(() => {
              const query = workspaceSearch.trim().toLowerCase();
              const results = nodes.filter((node) => [node.predicate, node.surface_text,
                formatClaimValue(node.object_value), node.primary_source_id].some((part) => part.toLowerCase().includes(query)));
              return results.length ? (
                <ul className="ledger-records">
                  {results.map((node) => (
                    <li key={node.claim_id}>
                      <button type="button" onClick={() => showClaim(node.claim_id)}>
                        <span><strong>{formatClaimValue(node.object_value)}</strong><small>{node.surface_text}</small></span>
                        <span className="ledger-record-status">
                          {node.visible_at_view || node.status === "REJECTED" ? getStatusMeta(node.status).label : "Outside view"}
                        </span>
                      </button>
                    </li>
                  ))}
                </ul>
              ) : <p>No memories match this search.</p>;
            })()}
          </section>
        )}

        {view === "sources" && (
          <section className="ledger-section">
            <p className="workbench-kicker">Provenance</p>
            <h2>Sources</h2>
            {sources.length ? (
              <ul className="ledger-records">
                {sources.map((node) => (
                  <li key={node.primary_source_id}>
                    <button type="button" onClick={() => showClaim(node.claim_id)}>
                      <span><strong>{node.primary_source_id}</strong><small>{node.surface_text}</small></span>
                      <span className="ledger-record-status">Inspect claim</span>
                    </button>
                  </li>
                ))}
              </ul>
            ) : <p>Sources appear after the first memory is recorded.</p>}
          </section>
        )}

        {view === "activity" && (
          <section className="ledger-section">
            <p className="workbench-kicker">Recorded changes</p>
            <h2>Recent claim activity</h2>
            {activity.length ? (
              <ul className="ledger-records">
                {activity.slice(0, 20).map((node) => (
                  <li key={node.claim_id}>
                    <button type="button" onClick={() => showClaim(node.claim_id)}>
                      <span><strong>{node.surface_text || formatClaimValue(node.object_value)}</strong>
                        <small>{node.primary_source_id}</small></span>
                      <time className="ledger-record-status" dateTime={node.t_tx_start}>{node.t_tx_start.slice(0, 10)}</time>
                    </button>
                  </li>
                ))}
              </ul>
            ) : <p>Recorded claims will appear here.</p>}
          </section>
        )}
      </main>

      <aside className="ledger-details" aria-label="Memory details">
        <StateProofTray
          activeTab={bottomTab} onTabChange={setBottomTab} nodes={nodes} conflicts={historical ? null : conflicts}
          selectedHistory={claimHistory} historyLoading={historyLoading} busyAction={busyAction}
          onRetractClaim={handleRetractClaim} onResolveConflict={handleResolveConflict}
          onSelectClaim={showClaim} latestRagCompare={latestRagCompare} onUpdateRagCompare={setLatestRagCompare}
          sampleQueries={sampleQueries} activeTValid={activeTValid} activeTTx={activeTTx}
          onApplyTimeTravel={handleApplyTimeTravel} telemetry={telemetry} benchmarkReport={benchmarkReport}
          onBenchmarkComplete={setBenchmarkReport} onRefreshTelemetry={refreshGraphAndState} isDark={isDark}
        />
      </aside>
    </div>
  );
}
