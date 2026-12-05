"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  BarChart3,
  CalendarClock,
  CheckCircle2,
  Network,
  Play,
  RefreshCw,
  RotateCcw,
  ShieldAlert,
  Sparkles,
} from "lucide-react";
import { AskAndMemoriesWorkspace } from "@/components/AskAndMemoriesWorkspace";
import { BiTemporalPlane } from "@/components/BiTemporalPlane";
import { BlastRadiusDag } from "@/components/BlastRadiusDag";
import { DecisionInspector } from "@/components/DecisionInspector";
import { EpistemicGraphCanvas } from "@/components/EpistemicGraphCanvas";
import { MeshBenchLab } from "@/components/MeshBenchLab";
import {
  API_BASE_URL,
  getClaimHistory,
  getConflicts,
  getEventsStreamUrl,
  getGraph,
  getHealth,
  getTelemetry,
  listScenarios,
  resolveConflict,
  restoreTamper,
  retractEvidence,
  runScenario,
  simulateTamper,
  verifyAudit,
  postObservation,
} from "@/lib/api";
import type {
  AuditVerifyResponse,
  ClaimHistoryResponse,
  ConflictsResponse,
  GraphResponse,
  HealthResponse,
  IngestResult,
  MeshBenchReport,
  ObservationRequest,
  SampleQuery,
  ScenarioEventItem,
  ScenarioMeta,
  ScenarioRunSummary,
  TelemetryResponse,
} from "@/lib/types";

type PrimaryWorkspaceTab = "ask" | "map" | "time" | "bench";
type MapSubMode = "graph" | "dag";

export default function MemoryMeshWorkbenchPage() {
  const [activeTab, setActiveTab] = useState<PrimaryWorkspaceTab>("ask");
  const [mapMode, setMapMode] = useState<MapSubMode>("graph");

  // Scenario & stream state
  const [scenarios, setScenarios] = useState<ScenarioMeta[]>([]);
  const [selectedScenarioId, setSelectedScenarioId] = useState("founder_companion_14");
  const [scenarioEvents, setScenarioEvents] = useState<ScenarioEventItem[]>([]);
  const [scenarioSummary, setScenarioSummary] = useState<ScenarioRunSummary | null>(null);
  const [customIngests, setCustomIngests] = useState<IngestResult[]>([]);
  const [sampleQueries, setSampleQueries] = useState<SampleQuery[]>([]);

  // Graph & selection state
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [graph, setGraph] = useState<GraphResponse | null>(null);
  const [conflicts, setConflicts] = useState<ConflictsResponse | null>(null);
  const [auditStatus, setAuditStatus] = useState<AuditVerifyResponse | null>(null);
  const [telemetry, setTelemetry] = useState<TelemetryResponse | null>(null);
  const [benchmarkReport, setBenchmarkReport] = useState<MeshBenchReport | null>(null);
  const [selectedClaimId, setSelectedClaimId] = useState<string | null>(null);
  const [claimHistory, setClaimHistory] = useState<ClaimHistoryResponse | null>(null);
  const [historyLoading, setHistoryLoading] = useState(false);

  // Temporal view state
  const [activeTValid, setActiveTValid] = useState<string | null>(null);
  const [activeTTx, setActiveTTx] = useState<string | null>(null);
  const [includeHistory, setIncludeHistory] = useState(true);

  // Operational state
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [bannerError, setBannerError] = useState<string | null>(null);
  const [apiOffline, setApiOffline] = useState(false);

  const busyRef = useRef<string | null>(null);
  const refreshTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const refreshAllRef = useRef<
    ((tValid?: string | null, tTx?: string | null, hist?: boolean) => Promise<void>) | null
  >(null);

  const updateBusyAction = useCallback((action: string | null) => {
    busyRef.current = action;
    setBusyAction(action);
    if (action !== null && refreshTimerRef.current !== null) {
      clearTimeout(refreshTimerRef.current);
      refreshTimerRef.current = null;
    }
  }, []);

  const refreshGraph = useCallback(
    async (tValid = activeTValid, tTx = activeTTx, hist = includeHistory) => {
      const g = await getGraph({
        t_valid: tValid,
        t_tx: tTx,
        include_history: hist,
      });
      setGraph(g);
      return g;
    },
    [activeTValid, activeTTx, includeHistory],
  );

  const refreshAllState = useCallback(
    async (tValid = activeTValid, tTx = activeTTx, hist = includeHistory) => {
      try {
        const [h, g, c, a, tel] = await Promise.all([
          getHealth(),
          getGraph({ t_valid: tValid, t_tx: tTx, include_history: hist }),
          getConflicts(),
          verifyAudit(),
          getTelemetry(),
        ]);
        setHealth(h);
        setGraph(g);
        setConflicts(c);
        setAuditStatus(a);
        setTelemetry(tel);
        setApiOffline(false);
        setBannerError(null);

        if (g.nodes.length > 0) {
          setSelectedClaimId((prev) => {
            if (prev && g.nodes.some((n) => n.claim_id === prev)) {
              return prev;
            }
            return g.nodes[g.nodes.length - 1].claim_id;
          });
        } else {
          setSelectedClaimId(null);
          setClaimHistory(null);
        }
      } catch (err) {
        setApiOffline(true);
        setBannerError(err instanceof Error ? err.message : "Failed to reach MemoryMesh API");
      }
    },
    [activeTValid, activeTTx, includeHistory],
  );

  refreshAllRef.current = refreshAllState;

  useEffect(() => {
    let active = true;
    (async () => {
      try {
        const scList = await listScenarios();
        if (!active) return;
        setScenarios(scList.scenarios);
        if (scList.scenarios.length > 0) {
          const first = scList.scenarios[0];
          setSelectedScenarioId(first.scenario_id);
          setSampleQueries(first.sample_queries ?? []);
        }
      } catch {
        // Handled cleanly by refreshAllState offline banner
      }
      if (active) {
        await refreshAllRef.current?.(null, null, true);
      }
    })();
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (!selectedClaimId) {
      setClaimHistory(null);
      return;
    }
    let cancelled = false;
    setHistoryLoading(true);
    getClaimHistory(selectedClaimId)
      .then((res) => {
        if (!cancelled) setClaimHistory(res);
      })
      .catch(() => {
        if (!cancelled) setClaimHistory(null);
      })
      .finally(() => {
        if (!cancelled) setHistoryLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedClaimId]);

  useEffect(() => {
    if (typeof EventSource === "undefined") return;
    const es = new EventSource(getEventsStreamUrl());

    const handleRefreshEvent = () => {
      if (busyRef.current !== null) return;
      if (refreshTimerRef.current !== null) {
        clearTimeout(refreshTimerRef.current);
      }
      refreshTimerRef.current = setTimeout(() => {
        refreshTimerRef.current = null;
        if (busyRef.current === null) {
          void refreshAllRef.current?.();
        }
      }, 250);
    };

    for (const evtName of [
      "INGEST_COMPLETE",
      "SCENARIO_STEP",
      "CONFLICT_RESOLVED",
      "EVIDENCE_RETRACTED",
      "TAMPER_SIMULATED",
      "TAMPER_RESTORED",
      "BENCHMARK_COMPLETE",
    ]) {
      es.addEventListener(evtName, handleRefreshEvent);
    }

    return () => {
      if (refreshTimerRef.current !== null) {
        clearTimeout(refreshTimerRef.current);
        refreshTimerRef.current = null;
      }
      es.close();
    };
  }, []);

  async function handleLoadAllScenario() {
    updateBusyAction("scenario_all");
    setBannerError(null);
    try {
      const res = await runScenario(selectedScenarioId, { reset: true });
      setScenarioEvents(res.cumulative_events);
      setScenarioSummary(res.summary);
      setCustomIngests([]);
      if (res.sample_queries?.length) setSampleQueries(res.sample_queries);
      setActiveTValid(null);
      setActiveTTx(null);
      await refreshAllState(null, null, includeHistory);
      const lastEv = res.events[res.events.length - 1];
      if (lastEv?.claims?.[0]?.claim_id) {
        setSelectedClaimId(lastEv.claims[0].claim_id);
      }
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : "Failed to load demo");
    } finally {
      updateBusyAction(null);
    }
  }

  async function handleIngestObservation(req: ObservationRequest) {
    updateBusyAction("ingest");
    setBannerError(null);
    try {
      const res = await postObservation(req);
      setCustomIngests((prev) => [...prev, res]);
      await refreshAllState(activeTValid, activeTTx, includeHistory);
      if (res.claims?.[0]?.claim_id) {
        setSelectedClaimId(res.claims[0].claim_id);
      }
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : "Observation ingest failed");
    } finally {
      updateBusyAction(null);
    }
  }

  async function handleRetractClaim(claimId: string, reason: string) {
    updateBusyAction("retract");
    setBannerError(null);
    try {
      await retractEvidence(claimId, { actor_id: "operator", reason });
      await refreshAllState(activeTValid, activeTTx, includeHistory);
      const updatedHist = await getClaimHistory(claimId);
      setClaimHistory(updatedHist);
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : "Retract failed");
    } finally {
      updateBusyAction(null);
    }
  }

  async function handleResolveConflict(
    claimId: string,
    winnerClaimId: string,
    rationale: string,
  ) {
    updateBusyAction("resolve");
    setBannerError(null);
    try {
      const res = await resolveConflict(claimId, {
        winner_claim_id: winnerClaimId,
        actor_id: "operator",
        rationale,
      });
      await refreshAllState(activeTValid, activeTTx, includeHistory);
      setSelectedClaimId(res.resolved_claim_id);
      const updatedHist = await getClaimHistory(res.resolved_claim_id);
      setClaimHistory(updatedHist);
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : "Conflict resolution failed");
    } finally {
      updateBusyAction(null);
    }
  }

  async function handleSimulateTamper() {
    updateBusyAction("tamper");
    setBannerError(null);
    try {
      await simulateTamper();
      const res = await verifyAudit();
      setAuditStatus(res);
      await refreshAllState(activeTValid, activeTTx, includeHistory);
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : "Tamper simulation failed");
    } finally {
      updateBusyAction(null);
    }
  }

  async function handleRestoreTamper() {
    updateBusyAction("restore");
    setBannerError(null);
    try {
      await restoreTamper();
      const res = await verifyAudit();
      setAuditStatus(res);
      await refreshAllState(activeTValid, activeTTx, includeHistory);
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : "Tamper restore failed");
    } finally {
      updateBusyAction(null);
    }
  }

  async function handleApplyTimeTravel(tValid: string | null, tTx: string | null) {
    setActiveTValid(tValid);
    setActiveTTx(tTx);
    try {
      await refreshGraph(tValid, tTx, tValid || tTx ? true : includeHistory);
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : "Time-travel snapshot failed");
    }
  }

  const activeScenarioMeta =
    scenarios.find((s) => s.scenario_id === selectedScenarioId) ?? scenarios[0] ?? null;
  const totalEvents = activeScenarioMeta?.event_count ?? scenarioSummary?.total_steps ?? 14;
  const conflictAttentionCount =
    (conflicts?.disputed_claims.length ?? 0) + (conflicts?.stale_claims.length ?? 0);

  return (
    <div className="min-h-screen bg-[#F7F7F5] text-[#14171C]">
      {/* Minimal Architectural Header */}
      <header className="sticky top-0 z-30 border-b border-[#E5E7EB] bg-white/95 backdrop-blur">
        <div className="mx-auto flex max-w-[1380px] flex-wrap items-center justify-between gap-4 px-6 py-3">
          {/* Brand + Single Truth Integrity Status */}
          <div className="flex items-center gap-3">
            <span className="font-display text-2xl tracking-tight text-[#14171C]">
              MemoryMesh
            </span>
            <span className="hidden h-4 w-px bg-[#E5E7EB] sm:inline-block" />
            <span
              className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs font-medium ${
                auditStatus?.valid === false
                  ? "bg-red-50 text-red-700"
                  : health
                    ? "bg-emerald-50 text-[#0F766E]"
                    : "bg-[#F1F2F4] text-[#5B616E]"
              }`}
            >
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  auditStatus?.valid === false
                    ? "bg-red-600"
                    : health
                      ? "bg-[#0F766E]"
                      : "bg-[#8E95A2]"
                }`}
              />
              {auditStatus?.valid === false
                ? "Tamper Detected"
                : health
                  ? "Ledger Verified"
                  : "Connecting..."}
            </span>
          </div>

          {/* 4 Calm Primary Navigation Tabs */}
          <nav aria-label="Primary sections" className="flex items-center gap-1 rounded-full bg-[#F1F2F4] p-1">
            <button
              type="button"
              onClick={() => setActiveTab("ask")}
              className={`inline-flex items-center gap-1.5 rounded-full px-3.5 py-1.5 text-xs font-medium transition ${
                activeTab === "ask"
                  ? "bg-white text-[#14171C] shadow-xs"
                  : "text-[#5B616E] hover:text-[#14171C]"
              }`}
            >
              <Sparkles className="h-3.5 w-3.5" />
              Ask &amp; Memories
              {conflictAttentionCount > 0 ? (
                <span className="rounded-full bg-rose-100 px-1.5 py-0.2 font-mono text-[10px] font-semibold text-rose-800">
                  {conflictAttentionCount}
                </span>
              ) : null}
            </button>
            <button
              type="button"
              onClick={() => setActiveTab("map")}
              className={`inline-flex items-center gap-1.5 rounded-full px-3.5 py-1.5 text-xs font-medium transition ${
                activeTab === "map"
                  ? "bg-white text-[#14171C] shadow-xs"
                  : "text-[#5B616E] hover:text-[#14171C]"
              }`}
            >
              <Network className="h-3.5 w-3.5" />
              Memory Map
            </button>
            <button
              type="button"
              onClick={() => setActiveTab("time")}
              className={`inline-flex items-center gap-1.5 rounded-full px-3.5 py-1.5 text-xs font-medium transition ${
                activeTab === "time"
                  ? "bg-white text-[#14171C] shadow-xs"
                  : "text-[#5B616E] hover:text-[#14171C]"
              }`}
            >
              <CalendarClock className="h-3.5 w-3.5" />
              Time Machine
            </button>
            <button
              type="button"
              onClick={() => setActiveTab("bench")}
              className={`inline-flex items-center gap-1.5 rounded-full px-3.5 py-1.5 text-xs font-medium transition ${
                activeTab === "bench"
                  ? "bg-white text-[#14171C] shadow-xs"
                  : "text-[#5B616E] hover:text-[#14171C]"
              }`}
            >
              <BarChart3 className="h-3.5 w-3.5" />
              Benchmarks
            </button>
          </nav>

          {/* Right Essential Controls */}
          <div className="flex items-center gap-2">
            {auditStatus?.tamper_active ? (
              <button
                type="button"
                disabled={busyAction !== null}
                onClick={() => void handleRestoreTamper()}
                className="inline-flex items-center gap-1.5 rounded-xl border border-amber-300 bg-amber-50 px-3 py-1.5 text-xs font-medium text-amber-900 transition hover:bg-amber-100 disabled:opacity-40"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                Restore DB
              </button>
            ) : (
              <button
                type="button"
                disabled={busyAction !== null || !health}
                onClick={() => void handleSimulateTamper()}
                className="inline-flex items-center gap-1.5 rounded-xl border border-[#E5E7EB] bg-white px-3 py-1.5 text-xs font-medium text-[#5B616E] transition hover:border-rose-300 hover:text-rose-700 disabled:opacity-40"
              >
                <AlertTriangle className="h-3.5 w-3.5" />
                Simulate Tamper
              </button>
            )}

            <button
              type="button"
              disabled={busyAction !== null}
              onClick={() => void handleLoadAllScenario()}
              className="inline-flex items-center gap-1.5 rounded-xl bg-[#14171C] px-3.5 py-1.5 text-xs font-medium text-white transition hover:bg-[#272B33] disabled:opacity-40"
            >
              <Play className="h-3.5 w-3.5" />
              {busyAction === "scenario_all"
                ? "Loading..."
                : `Load Companion Demo (${totalEvents})`}
            </button>
          </div>
        </div>
      </header>

      {/* Focused Alert Banners (only shown when actually triggered) */}
      {auditStatus && !auditStatus.valid ? (
        <div className="border-b border-red-200 bg-red-50 px-6 py-2.5 text-xs text-red-900">
          <div className="mx-auto flex max-w-[1380px] flex-wrap items-center justify-between gap-2">
            <span className="inline-flex items-center gap-2 font-medium">
              <ShieldAlert className="h-4 w-4 text-[#B91C1C]" />
              CRYPTOGRAPHIC TAMPER DETECTED at ledger block #{auditStatus.first_invalid_index} — hash chain verification failed.
            </span>
            <button
              type="button"
              onClick={() => void handleRestoreTamper()}
              className="inline-flex items-center gap-1 rounded-lg border border-red-300 bg-white px-2.5 py-1 text-xs font-medium text-red-800 hover:bg-red-100"
            >
              <CheckCircle2 className="h-3.5 w-3.5" />
              Restore Original Data
            </button>
          </div>
        </div>
      ) : null}

      {bannerError ? (
        <div className="border-b border-amber-200 bg-amber-50 px-6 py-2 text-xs text-amber-900">
          <div className="mx-auto flex max-w-[1380px] flex-wrap items-center justify-between gap-2">
            <span>
              {bannerError}
              {apiOffline ? ` (API expected at ${API_BASE_URL})` : ""}
            </span>
            <button
              type="button"
              onClick={() => void refreshAllState()}
              className="inline-flex items-center gap-1 rounded-lg border border-amber-300 bg-white px-2.5 py-1 text-xs font-medium text-amber-900"
            >
              <RefreshCw className="h-3 w-3" />
              Retry
            </button>
          </div>
        </div>
      ) : null}

      {/* Spacious Single Active Workspace */}
      <main className="mx-auto max-w-[1380px] px-6 py-6">
        {activeTab === "ask" ? (
          <AskAndMemoriesWorkspace
            nodes={graph?.nodes ?? []}
            conflicts={conflicts}
            scenarioEvents={scenarioEvents}
            customIngests={customIngests}
            sampleQueries={sampleQueries}
            selectedClaimId={selectedClaimId}
            claimHistory={claimHistory}
            historyLoading={historyLoading}
            busyAction={busyAction}
            onSelectClaim={setSelectedClaimId}
            onLoadAllScenario={handleLoadAllScenario}
            onIngestObservation={handleIngestObservation}
            onRetractClaim={handleRetractClaim}
            onResolveConflict={handleResolveConflict}
          />
        ) : activeTab === "map" ? (
          <div className="grid gap-6 lg:grid-cols-12">
            <div className="flex h-[660px] flex-col rounded-2xl border border-[#E5E7EB] bg-white p-5 shadow-[0_1px_2px_rgba(16,24,40,0.04)] lg:col-span-8">
              <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="font-display text-2xl text-[#14171C]">
                    {mapMode === "graph" ? "Memory Relationship Map" : "Impact & Dependency Graph"}
                  </h2>
                </div>
                <div className="flex items-center gap-1 rounded-full bg-[#F1F2F4] p-1">
                  <button
                    type="button"
                    onClick={() => setMapMode("graph")}
                    className={`rounded-full px-3 py-1 text-xs font-medium transition ${
                      mapMode === "graph"
                        ? "bg-white text-[#14171C] shadow-xs"
                        : "text-[#5B616E] hover:text-[#14171C]"
                    }`}
                  >
                    Relationship Graph
                  </button>
                  <button
                    type="button"
                    onClick={() => setMapMode("dag")}
                    className={`rounded-full px-3 py-1 text-xs font-medium transition ${
                      mapMode === "dag"
                        ? "bg-white text-[#14171C] shadow-xs"
                        : "text-[#5B616E] hover:text-[#14171C]"
                    }`}
                  >
                    Blast-Radius DAG
                  </button>
                </div>
              </div>

              <div className="min-h-0 flex-1">
                {mapMode === "graph" ? (
                  <EpistemicGraphCanvas
                    nodes={graph?.nodes ?? []}
                    edges={graph?.edges ?? []}
                    selectedClaimId={selectedClaimId}
                    onSelectClaim={setSelectedClaimId}
                    includeHistory={includeHistory}
                    onToggleIncludeHistory={(next) => {
                      setIncludeHistory(next);
                      void refreshGraph(activeTValid, activeTTx, next);
                    }}
                  />
                ) : (
                  <BlastRadiusDag
                    nodes={graph?.nodes ?? []}
                    edges={graph?.edges ?? []}
                    selectedClaimId={selectedClaimId}
                    onSelectClaim={setSelectedClaimId}
                  />
                )}
              </div>
            </div>

            <div className="lg:col-span-4">
              <DecisionInspector
                history={claimHistory}
                loading={historyLoading}
                conflicts={conflicts}
                busyAction={busyAction}
                onRetractClaim={handleRetractClaim}
                onResolveConflict={handleResolveConflict}
                onSelectClaim={setSelectedClaimId}
              />
            </div>
          </div>
        ) : activeTab === "time" ? (
          <BiTemporalPlane
            nodes={graph?.nodes ?? []}
            sampleQueries={sampleQueries}
            activeTValid={activeTValid}
            activeTTx={activeTTx}
            onApplyTimeTravel={handleApplyTimeTravel}
            onSelectClaim={(cid) => {
              setSelectedClaimId(cid);
              setActiveTab("ask");
            }}
          />
        ) : (
          <MeshBenchLab
            telemetry={telemetry}
            benchmarkReport={benchmarkReport}
            onBenchmarkComplete={setBenchmarkReport}
            onRefreshTelemetry={async () => {
              const tel = await getTelemetry();
              setTelemetry(tel);
            }}
          />
        )}
      </main>
    </div>
  );
}
