"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  BarChart3,
  CalendarClock,
  CheckCircle2,
  Database,
  FastForward,
  GitBranch,
  Layers,
  Network,
  Play,
  RefreshCw,
  RotateCcw,
  ShieldAlert,
  ShieldCheck,
} from "lucide-react";
import { BiTemporalPlane } from "@/components/BiTemporalPlane";
import { BlastRadiusDag } from "@/components/BlastRadiusDag";
import { DecisionInspector } from "@/components/DecisionInspector";
import { EpisodeStreamPanel } from "@/components/EpisodeStreamPanel";
import { EpistemicGraphCanvas } from "@/components/EpistemicGraphCanvas";
import { MeshBenchLab } from "@/components/MeshBenchLab";
import { NaiveRagSplitScreen } from "@/components/NaiveRagSplitScreen";
import {
  API_BASE_URL,
  getClaimHistory,
  getConflicts,
  getEventsStreamUrl,
  getGraph,
  getHealth,
  getTelemetry,
  listScenarios,
  postObservation,
  resolveConflict,
  restoreTamper,
  retractEvidence,
  runScenario,
  simulateTamper,
  verifyAudit,
} from "@/lib/api";
import { getStatusMeta } from "@/lib/epistemic";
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
  SsePacket,
  TelemetryResponse,
} from "@/lib/types";

type LeftTab = "stream" | "rag" | "conflicts";
type CenterTab = "graph" | "dag";
type BottomTab = "bitemporal" | "bench";

export default function EpistemicWorkbenchPage() {
  // Navigation tabs
  const [leftTab, setLeftTab] = useState<LeftTab>("stream");
  const [centerTab, setCenterTab] = useState<CenterTab>("graph");
  const [bottomTab, setBottomTab] = useState<BottomTab>("bitemporal");

  // Core backend state
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [scenarios, setScenarios] = useState<ScenarioMeta[]>([]);
  const [selectedScenarioId, setSelectedScenarioId] = useState<string>("founder_companion_14");
  const [scenarioEvents, setScenarioEvents] = useState<ScenarioEventItem[]>([]);
  const [scenarioSummary, setScenarioSummary] = useState<ScenarioRunSummary | null>(null);
  const [customIngests, setCustomIngests] = useState<IngestResult[]>([]);
  const [sampleQueries, setSampleQueries] = useState<SampleQuery[]>([]);

  const [graph, setGraph] = useState<GraphResponse | null>(null);
  const [includeHistory, setIncludeHistory] = useState(true);
  const [activeTValid, setActiveTValid] = useState<string | null>(null);
  const [activeTTx, setActiveTTx] = useState<string | null>(null);

  const [selectedClaimId, setSelectedClaimId] = useState<string | null>(null);
  const [claimHistory, setClaimHistory] = useState<ClaimHistoryResponse | null>(null);
  const [historyLoading, setHistoryLoading] = useState(false);

  const [conflicts, setConflicts] = useState<ConflictsResponse | null>(null);
  const [auditStatus, setAuditStatus] = useState<AuditVerifyResponse | null>(null);
  const [telemetry, setTelemetry] = useState<TelemetryResponse | null>(null);
  const [benchmarkReport, setBenchmarkReport] = useState<MeshBenchReport | null>(null);

  // Realtime SSE & UX feedback
  const [sseConnected, setSseConnected] = useState(false);
  const [stageLatencies, setStageLatencies] = useState<Record<string, number>>({});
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

  // Initial bootstrap: scenarios + all state (mount-only so temporal scrubbing is preserved)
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
        // Handled by refreshAllState offline banner
      }
      if (active) {
        await refreshAllRef.current?.(null, null, true);
      }
    })();
    return () => {
      active = false;
    };
  }, []);

  // Fetch claim details whenever selectedClaimId changes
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

  // Live SSE EventSource subscription
  useEffect(() => {
    if (typeof EventSource === "undefined") return;
    const es = new EventSource(getEventsStreamUrl());

    const handleStageEvent = (stageKey: string) => (ev: MessageEvent<string>) => {
      try {
        const parsed = JSON.parse(ev.data) as SsePacket;
        const ms = Number(parsed.data?.latency_ms);
        if (Number.isFinite(ms)) {
          setStageLatencies((prev) => ({ ...prev, [stageKey]: ms }));
        }
      } catch {
        // Ignore malformed SSE payload
      }
    };

    const handleRefreshEvent = () => {
      // Explicit UI handlers call refreshAllState once on completion; coalesce external bursts.
      if (busyRef.current !== null) {
        return;
      }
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

    es.addEventListener("CONNECTED", () => setSseConnected(true));
    es.addEventListener("S1_EXTRACT", handleStageEvent("S1_extract"));
    es.addEventListener("S2_DISCOVER", handleStageEvent("S2_discover"));
    es.addEventListener("S3_CLASSIFY", handleStageEvent("S3_classify"));
    es.addEventListener("S4_RESOLVE", handleStageEvent("S4_resolve"));
    es.addEventListener("S5_JTMS", handleStageEvent("S5_jtms"));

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

    es.onerror = () => {
      setSseConnected(false);
    };

    return () => {
      if (refreshTimerRef.current !== null) {
        clearTimeout(refreshTimerRef.current);
        refreshTimerRef.current = null;
      }
      es.close();
    };
  }, []);

  // Scenario handlers
  async function handleSelectScenario(id: string) {
    setSelectedScenarioId(id);
    const meta = scenarios.find((s) => s.scenario_id === id);
    if (meta) {
      setSampleQueries(meta.sample_queries ?? []);
    }
  }

  async function handleLoadAllScenario() {
    updateBusyAction("scenario_all");
    setBannerError(null);
    try {
      const res = await runScenario(selectedScenarioId, { reset: true });
      setScenarioEvents(res.cumulative_events);
      setScenarioSummary(res.summary);
      setCustomIngests([]);
      if (res.sample_queries?.length) setSampleQueries(res.sample_queries);
      const lastEv = res.events[res.events.length - 1];
      if (lastEv?.stage_timings_ms) setStageLatencies(lastEv.stage_timings_ms);
      setActiveTValid(null);
      setActiveTTx(null);
      await refreshAllState(null, null, includeHistory);
      if (lastEv?.claims?.[0]?.claim_id) {
        setSelectedClaimId(lastEv.claims[0].claim_id);
      }
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : "Failed to run scenario");
    } finally {
      updateBusyAction(null);
    }
  }

  async function handleStepNextScenario() {
    const nextIdx = scenarioEvents.length;
    updateBusyAction("scenario_step");
    setBannerError(null);
    try {
      const res = await runScenario(selectedScenarioId, {
        stepIndex: nextIdx,
        reset: nextIdx === 0,
      });
      setScenarioEvents(res.cumulative_events);
      setScenarioSummary(res.summary);
      if (res.sample_queries?.length) setSampleQueries(res.sample_queries);
      const stepEv = res.events[res.events.length - 1];
      if (stepEv?.stage_timings_ms) setStageLatencies(stepEv.stage_timings_ms);
      await refreshAllState(activeTValid, activeTTx, includeHistory);
      if (stepEv?.claims?.[0]?.claim_id) {
        setSelectedClaimId(stepEv.claims[0].claim_id);
      }
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : "Failed to step scenario");
    } finally {
      updateBusyAction(null);
    }
  }

  async function handleResetScenario() {
    updateBusyAction("scenario_reset");
    setBannerError(null);
    try {
      const res = await runScenario(selectedScenarioId, { stepIndex: 0, reset: true });
      setScenarioEvents(res.cumulative_events);
      setScenarioSummary(res.summary);
      setCustomIngests([]);
      setActiveTValid(null);
      setActiveTTx(null);
      if (res.events[0]?.stage_timings_ms) setStageLatencies(res.events[0].stage_timings_ms);
      await refreshAllState(null, null, includeHistory);
      if (res.events[0]?.claims?.[0]?.claim_id) {
        setSelectedClaimId(res.events[0].claims[0].claim_id);
      }
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : "Reset failed");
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
      if (res.stage_timings_ms) setStageLatencies(res.stage_timings_ms);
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

  async function handleVerifyAudit() {
    updateBusyAction("verify");
    setBannerError(null);
    try {
      const res = await verifyAudit();
      setAuditStatus(res);
      await refreshAllState(activeTValid, activeTTx, includeHistory);
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : "Audit verification failed");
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

  const metrics = graph?.metrics ?? null;
  const conflictCount =
    (conflicts?.disputed_claims.length ?? 0) + (conflicts?.stale_claims.length ?? 0);

  const activeScenarioMeta = useMemo(
    () => scenarios.find((s) => s.scenario_id === selectedScenarioId) ?? scenarios[0] ?? null,
    [scenarios, selectedScenarioId],
  );

  return (
    <div className="mission-grid-bg flex min-h-screen flex-col text-slate-100">
      {/* TOP COMMAND HEADER */}
      <header className="sticky top-0 z-30 border-b border-slate-800/90 bg-[#070b12]/90 px-4 py-2.5 backdrop-blur-md">
        <div className="mx-auto flex max-w-[1760px] flex-wrap items-center justify-between gap-3">
          {/* Brand & Engine Status */}
          <div className="flex flex-wrap items-center gap-3">
            <div className="flex items-center gap-2.5">
              <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-cyan-400/50 bg-cyan-500/15 shadow-[0_0_18px_rgba(34,211,238,0.2)]">
                <Network className="h-4 w-4 text-cyan-300" />
              </div>
              <div>
                <div className="flex items-center gap-2">
                  <h1 className="text-sm font-bold tracking-tight text-white">MemoryMesh</h1>
                  <span className="rounded border border-cyan-500/35 bg-cyan-500/10 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-cyan-300">
                    SNH-AI-03
                  </span>
                </div>
                <p className="text-[11px] text-slate-400">
                  Active Epistemic Control Plane · Bi-Temporal JTMS &amp; Subjective Logic
                </p>
              </div>
            </div>

            {/* Store & Backend Badges */}
            <div className="hidden items-center gap-1.5 xl:flex">
              <span
                className={`inline-flex items-center gap-1 rounded-md border px-2 py-0.5 font-mono text-[10px] ${
                  apiOffline
                    ? "border-red-500/45 bg-red-500/15 text-red-200"
                    : "border-emerald-500/35 bg-emerald-500/10 text-emerald-300"
                }`}
              >
                <Database className="h-3 w-3" />
                {apiOffline ? "API OFFLINE" : `store:${health?.store_mode ?? "ready"}`}
              </span>
              {health ? (
                <>
                  <span
                    className={`rounded-md border px-1.5 py-0.5 font-mono text-[10px] ${
                      health.backends.postgres
                        ? "border-cyan-500/35 bg-cyan-500/10 text-cyan-200"
                        : "border-slate-700 bg-slate-900 text-slate-400"
                    }`}
                  >
                    PG18:{health.backends.postgres ? "UP" : "MEM"}
                  </span>
                  <span
                    className={`rounded-md border px-1.5 py-0.5 font-mono text-[10px] ${
                      health.backends.falkordb
                        ? "border-cyan-500/35 bg-cyan-500/10 text-cyan-200"
                        : "border-slate-700 bg-slate-900 text-slate-400"
                    }`}
                  >
                    Falkor:{health.backends.falkordb ? "UP" : "MEM"}
                  </span>
                </>
              ) : null}
            </div>
          </div>

          {/* Primary Action Bar */}
          <div className="flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              disabled={busyAction !== null}
              onClick={() => void handleLoadAllScenario()}
              className="inline-flex items-center gap-1.5 rounded-lg border border-cyan-500/45 bg-cyan-500/20 px-2.5 py-1.5 text-xs font-semibold text-cyan-100 transition hover:bg-cyan-500/30 disabled:opacity-40"
            >
              <Play className="h-3.5 w-3.5" />
              Load Companion Demo ({activeScenarioMeta?.event_count ?? 14})
            </button>
            <button
              type="button"
              disabled={
                busyAction !== null ||
                scenarioEvents.length >= (activeScenarioMeta?.event_count ?? 14)
              }
              onClick={() => void handleStepNextScenario()}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs font-medium text-slate-200 transition hover:border-cyan-400/50 disabled:opacity-40"
            >
              <FastForward className="h-3.5 w-3.5" />
              Step Next
            </button>
            <button
              type="button"
              disabled={busyAction !== null}
              onClick={() => void handleVerifyAudit()}
              className={`inline-flex items-center gap-1 rounded-lg border px-2.5 py-1.5 text-xs font-semibold transition disabled:opacity-40 ${
                auditStatus?.valid === false
                  ? "border-red-500/60 bg-red-500/20 text-red-200"
                  : "border-emerald-500/40 bg-emerald-500/15 text-emerald-200 hover:bg-emerald-500/25"
              }`}
            >
              {auditStatus?.valid === false ? (
                <ShieldAlert className="h-3.5 w-3.5" />
              ) : (
                <CheckCircle2 className="h-3.5 w-3.5" />
              )}
              Verify SHA-256
            </button>

            {auditStatus?.tamper_active ? (
              <button
                type="button"
                disabled={busyAction !== null}
                onClick={() => void handleRestoreTamper()}
                className="inline-flex items-center gap-1 rounded-lg border border-amber-500/50 bg-amber-500/20 px-2.5 py-1.5 text-xs font-semibold text-amber-200 transition hover:bg-amber-500/30 disabled:opacity-40"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                Restore DB
              </button>
            ) : (
              <button
                type="button"
                disabled={busyAction !== null}
                onClick={() => void handleSimulateTamper()}
                className="inline-flex items-center gap-1 rounded-lg border border-rose-500/45 bg-rose-500/15 px-2.5 py-1.5 text-xs font-semibold text-rose-200 transition hover:bg-rose-500/25 disabled:opacity-40"
              >
                <AlertTriangle className="h-3.5 w-3.5" />
                Simulate Tamper
              </button>
            )}
          </div>

          {/* Epistemic KPI Telemetry Strip */}
          <div className="flex flex-wrap items-center gap-1.5 font-mono text-[11px] tabular-nums">
            <span className="rounded-md border border-emerald-500/40 bg-emerald-500/10 px-2 py-1 text-emerald-300">
              Leaks: 0
            </span>
            <span className="rounded-md border border-amber-500/35 bg-amber-500/10 px-2 py-1 text-amber-200">
              Debt: {(metrics?.total_epistemic_debt ?? 0).toFixed(2)}
            </span>
            <span className="rounded-md border border-cyan-500/35 bg-cyan-500/10 px-2 py-1 text-cyan-200">
              Act:{metrics?.active_count ?? 0} · Stale:{metrics?.stale_count ?? 0} · Disp:
              {metrics?.disputed_count ?? 0} · Rej:{metrics?.rejected_count ?? 0}
            </span>
          </div>
        </div>
      </header>

      {/* Alert / Tamper / Offline Banners */}
      {auditStatus && !auditStatus.valid ? (
        <div className="border-b border-red-500/50 bg-red-950/50 px-4 py-2 text-xs text-red-100">
          <div className="mx-auto flex max-w-[1760px] flex-wrap items-center justify-between gap-2">
            <span className="inline-flex items-center gap-2 font-semibold">
              <ShieldAlert className="h-4 w-4 text-red-400" />
              CRYPTOGRAPHIC TAMPER DETECTED at audit block index{" "}
              <code className="rounded bg-red-900/60 px-1.5 py-0.5 font-mono">
                #{auditStatus.first_invalid_index}
              </code>
              — SHA-256 chain integrity verification failed!
            </span>
            <button
              type="button"
              onClick={() => void handleRestoreTamper()}
              className="rounded border border-amber-400/50 bg-amber-500/20 px-2.5 py-1 font-semibold text-amber-200 hover:bg-amber-500/30"
            >
              Restore Original Payload
            </button>
          </div>
        </div>
      ) : null}

      {bannerError ? (
        <div className="border-b border-amber-500/40 bg-amber-950/40 px-4 py-2 text-xs text-amber-100">
          <div className="mx-auto flex max-w-[1760px] flex-wrap items-center justify-between gap-2">
            <span>
              {bannerError}
              {apiOffline ? (
                <span className="ml-2 font-mono text-[11px] text-amber-300">
                  (Expected FastAPI at {API_BASE_URL} — e.g. uvicorn apps.api.main:app --port 8000)
                </span>
              ) : null}
            </span>
            <button
              type="button"
              onClick={() => void refreshAllState()}
              className="inline-flex items-center gap-1 rounded border border-amber-400/40 bg-amber-500/20 px-2 py-0.5 text-[11px] font-semibold text-amber-200"
            >
              <RefreshCw className="h-3 w-3" />
              Retry Sync
            </button>
          </div>
        </div>
      ) : null}

      {/* MAIN 3-COLUMN WORKBENCH + BOTTOM ANALYTICAL DOCK */}
      <main className="mx-auto flex w-full max-w-[1760px] flex-1 flex-col gap-4 p-4">
        {/* Top 3-Pane Row */}
        <section className="grid gap-4 lg:grid-cols-12">
          {/* PANE 1 (LEFT): Episode Stream + Naive RAG Split-Screen + Conflicts */}
          <div className="flex h-[680px] flex-col rounded-2xl border border-slate-800/90 bg-[#090f1a]/90 p-3 shadow-xl lg:col-span-3">
            <div className="mb-2.5 grid grid-cols-3 gap-1 rounded-xl border border-slate-800 bg-[#070b12] p-1">
              <button
                type="button"
                onClick={() => setLeftTab("stream")}
                className={`rounded-lg px-2 py-1 text-[11px] font-semibold transition ${
                  leftTab === "stream"
                    ? "bg-cyan-500/20 text-cyan-200"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                Stream
              </button>
              <button
                type="button"
                onClick={() => setLeftTab("rag")}
                className={`rounded-lg px-2 py-1 text-[11px] font-semibold transition ${
                  leftTab === "rag"
                    ? "bg-cyan-500/20 text-cyan-200"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                vs Naive RAG
              </button>
              <button
                type="button"
                onClick={() => setLeftTab("conflicts")}
                className={`rounded-lg px-2 py-1 text-[11px] font-semibold transition ${
                  leftTab === "conflicts"
                    ? "bg-rose-500/20 text-rose-200"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                Queue ({conflictCount})
              </button>
            </div>

            <div className="min-h-0 flex-1 overflow-hidden">
              {leftTab === "stream" ? (
                <EpisodeStreamPanel
                  scenarios={scenarios}
                  selectedScenarioId={selectedScenarioId}
                  onSelectScenario={handleSelectScenario}
                  onLoadAllScenario={() => void handleLoadAllScenario()}
                  onStepNextScenario={() => void handleStepNextScenario()}
                  onResetScenario={() => void handleResetScenario()}
                  scenarioSummary={scenarioSummary}
                  scenarioEvents={scenarioEvents}
                  customIngests={customIngests}
                  stageLatencies={stageLatencies}
                  sseConnected={sseConnected}
                  busyAction={busyAction}
                  onIngestObservation={handleIngestObservation}
                  selectedClaimId={selectedClaimId}
                  onSelectClaim={setSelectedClaimId}
                />
              ) : leftTab === "rag" ? (
                <NaiveRagSplitScreen
                  sampleQueries={sampleQueries}
                  onSelectClaim={setSelectedClaimId}
                />
              ) : (
                <div className="flex h-full flex-col gap-2.5 overflow-y-auto pr-1">
                  <div className="rounded-xl border border-slate-800 bg-[#0b1220] p-3">
                    <div className="mb-2 flex items-center justify-between text-xs font-semibold uppercase tracking-wider text-rose-300">
                      <span>Disputed Deadlocks</span>
                      <span className="font-mono text-[10px]">
                        {conflicts?.disputed_claims.length ?? 0}
                      </span>
                    </div>
                    {(conflicts?.disputed_claims.length ?? 0) === 0 ? (
                      <div className="text-xs text-slate-500">No active disputed deadlocks.</div>
                    ) : (
                      <div className="space-y-1.5">
                        {conflicts?.disputed_claims.map((c) => (
                          <button
                            key={c.claim_id}
                            type="button"
                            onClick={() => setSelectedClaimId(c.claim_id)}
                            className="w-full rounded-lg border border-rose-500/35 bg-rose-950/20 p-2 text-left text-xs hover:border-rose-400"
                          >
                            <div className="font-medium text-rose-100">
                              {c.surface_text || `${c.predicate} = ${String(c.object_value)}`}
                            </div>
                            <div className="mt-0.5 font-mono text-[10px] text-rose-300/80">
                              {c.primary_source_id} · {c.authority_tier.split("_")[0]}
                            </div>
                          </button>
                        ))}
                      </div>
                    )}
                  </div>

                  <div className="rounded-xl border border-slate-800 bg-[#0b1220] p-3">
                    <div className="mb-2 flex items-center justify-between text-xs font-semibold uppercase tracking-wider text-amber-300">
                      <span>Stale Dependencies (JTMS OUT)</span>
                      <span className="font-mono text-[10px]">
                        {conflicts?.stale_claims.length ?? 0}
                      </span>
                    </div>
                    {(conflicts?.stale_claims.length ?? 0) === 0 ? (
                      <div className="text-xs text-slate-500">All derived dependencies grounded.</div>
                    ) : (
                      <div className="space-y-1.5">
                        {conflicts?.stale_claims.map((c) => (
                          <button
                            key={c.claim_id}
                            type="button"
                            onClick={() => setSelectedClaimId(c.claim_id)}
                            className="w-full rounded-lg border border-amber-500/35 bg-amber-950/20 p-2 text-left text-xs hover:border-amber-400"
                          >
                            <div className="font-medium text-amber-100">
                              {c.surface_text || `${c.predicate} = ${String(c.object_value)}`}
                            </div>
                          </button>
                        ))}
                      </div>
                    )}
                  </div>

                  <div className="rounded-xl border border-slate-800 bg-[#0b1220] p-3">
                    <div className="mb-2 flex items-center justify-between text-xs font-semibold uppercase tracking-wider text-red-300">
                      <span>Quarantined / Rejected</span>
                      <span className="font-mono text-[10px]">
                        {conflicts?.rejected_claims.length ?? 0}
                      </span>
                    </div>
                    {(conflicts?.rejected_claims.length ?? 0) === 0 ? (
                      <div className="text-xs text-slate-500">No rejected claims yet.</div>
                    ) : (
                      <div className="space-y-1.5">
                        {conflicts?.rejected_claims.map((c) => {
                          const m = getStatusMeta(c.status);
                          return (
                            <button
                              key={c.claim_id}
                              type="button"
                              onClick={() => setSelectedClaimId(c.claim_id)}
                              className="w-full rounded-lg border border-red-500/35 bg-red-950/20 p-2 text-left text-xs hover:border-red-400"
                            >
                              <div className="mb-0.5 flex items-center justify-between">
                                <span className={`rounded border px-1 py-0.5 font-mono text-[9px] ${m.badgeClass}`}>
                                  {m.shortLabel}
                                </span>
                                <span className="font-mono text-[10px] text-slate-400">
                                  {c.primary_source_id}
                                </span>
                              </div>
                              <div className="text-red-100 line-clamp-2">
                                {c.surface_text || `${c.predicate} = ${String(c.object_value)}`}
                              </div>
                            </button>
                          );
                        })}
                      </div>
                    )}
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* PANE 2 (CENTER): WebGL Epistemic Graph + Blast-Radius DAG */}
          <div className="flex h-[680px] flex-col rounded-2xl border border-slate-800/90 bg-[#090f1a]/90 p-3 shadow-xl lg:col-span-5">
            <div className="mb-2.5 flex items-center justify-between gap-2">
              <div className="grid grid-cols-2 gap-1 rounded-xl border border-slate-800 bg-[#070b12] p-1">
                <button
                  type="button"
                  onClick={() => setCenterTab("graph")}
                  className={`inline-flex items-center justify-center gap-1.5 rounded-lg px-3 py-1 text-xs font-semibold transition ${
                    centerTab === "graph"
                      ? "bg-cyan-500/20 text-cyan-200"
                      : "text-slate-400 hover:text-slate-200"
                  }`}
                >
                  <Layers className="h-3.5 w-3.5" />
                  Epistemic Graph (WebGL)
                </button>
                <button
                  type="button"
                  onClick={() => setCenterTab("dag")}
                  className={`inline-flex items-center justify-center gap-1.5 rounded-lg px-3 py-1 text-xs font-semibold transition ${
                    centerTab === "dag"
                      ? "bg-amber-500/20 text-amber-200"
                      : "text-slate-400 hover:text-slate-200"
                  }`}
                >
                  <GitBranch className="h-3.5 w-3.5" />
                  Blast-Radius DAG
                </button>
              </div>

              {(activeTValid || activeTTx) ? (
                <span className="rounded-md border border-amber-500/40 bg-amber-500/15 px-2 py-1 font-mono text-[10px] text-amber-200">
                  Time-Travel Active
                </span>
              ) : null}
            </div>

            <div className="min-h-0 flex-1">
              {centerTab === "graph" ? (
                <EpistemicGraphCanvas
                  nodes={graph?.nodes ?? []}
                  edges={graph?.edges ?? []}
                  metrics={metrics}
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

          {/* PANE 3 (RIGHT): Decision, Ternary Simplex & Provenance Inspector */}
          <div className="flex h-[680px] flex-col rounded-2xl border border-slate-800/90 bg-[#090f1a]/90 p-3 shadow-xl lg:col-span-4">
            <div className="mb-2.5 flex items-center justify-between border-b border-slate-800 pb-2">
              <div className="flex items-center gap-2">
                <ShieldCheck className="h-4 w-4 text-cyan-400" />
                <span className="text-xs font-semibold uppercase tracking-wider text-slate-200">
                  Decision &amp; Provenance Inspector
                </span>
              </div>
              {health?.state_hash ? (
                <span className="font-mono text-[10px] text-slate-500">
                  state:{health.state_hash.slice(0, 10)}
                </span>
              ) : null}
            </div>

            <div className="min-h-0 flex-1 overflow-hidden">
              <DecisionInspector
                history={claimHistory}
                loading={historyLoading}
                conflicts={conflicts}
                auditStatus={auditStatus}
                busyAction={busyAction}
                onRetractClaim={handleRetractClaim}
                onResolveConflict={handleResolveConflict}
                onVerifyAudit={handleVerifyAudit}
                onSimulateTamper={handleSimulateTamper}
                onRestoreTamper={handleRestoreTamper}
                onSelectClaim={setSelectedClaimId}
              />
            </div>
          </div>
        </section>

        {/* PANE 4 (BOTTOM DECK): 2D Bi-Temporal Time-Travel & MeshBench Lab */}
        <section className="rounded-2xl border border-slate-800/90 bg-[#090f1a]/90 p-3.5 shadow-xl">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-2.5">
            <div className="flex gap-1.5 rounded-xl border border-slate-800 bg-[#070b12] p-1">
              <button
                type="button"
                onClick={() => setBottomTab("bitemporal")}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                  bottomTab === "bitemporal"
                    ? "bg-cyan-500/20 text-cyan-200"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                <CalendarClock className="h-3.5 w-3.5" />
                2D Time-Travel &amp; 6-Mode Query
              </button>
              <button
                type="button"
                onClick={() => setBottomTab("bench")}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                  bottomTab === "bench"
                    ? "bg-cyan-500/20 text-cyan-200"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                <BarChart3 className="h-3.5 w-3.5" />
                MeshBench Lab &amp; SNH&apos;26 Telemetry
              </button>
            </div>

            {scenarioSummary ? (
              <div className="flex flex-wrap items-center gap-2 font-mono text-[10px] text-slate-400 tabular-nums">
                <span>
                  ADD:{scenarioSummary.add_count} · COEXIST:{scenarioSummary.coexist_count} · MOD:
                  {scenarioSummary.modify_count} · REP:{scenarioSummary.replace_count} · REJ:
                  {scenarioSummary.rejected_count} · DISP:{scenarioSummary.disputed_count}
                </span>
                <span className="text-amber-300">
                  Cascade:{scenarioSummary.cascade_stale_seen} · Reinstate:
                  {scenarioSummary.reinstated_seen}
                </span>
              </div>
            ) : null}
          </div>

          {bottomTab === "bitemporal" ? (
            <BiTemporalPlane
              nodes={graph?.nodes ?? []}
              sampleQueries={sampleQueries}
              activeTValid={activeTValid}
              activeTTx={activeTTx}
              onApplyTimeTravel={handleApplyTimeTravel}
              onSelectClaim={setSelectedClaimId}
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
        </section>
      </main>
    </div>
  );
}
