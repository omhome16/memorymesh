"use client";

import React, { useState } from "react";
import {
  Activity,
  AlertTriangle,
  FastForward,
  Play,
  PlusCircle,
  RotateCcw,
  Send,
} from "lucide-react";
import { getActionMeta, parseContextFrameInput } from "@/lib/epistemic";
import type {
  AuthorityTier,
  IngestResult,
  ObservationRequest,
  ScenarioEventItem,
  ScenarioMeta,
  ScenarioRunSummary,
} from "@/lib/types";

export interface StreamLogEntry {
  id: string;
  stepLabel: string;
  title: string;
  payload: string;
  sourceId: string;
  authorityTier: AuthorityTier;
  tRef: string;
  actions: string[];
  primaryClaimId: string | null;
  jtmsTransitionCount: number;
  constraintAlertCount: number;
  stageTimingsMs: Record<string, number>;
  highlights?: string;
}

interface EpisodeStreamPanelProps {
  scenarios: ScenarioMeta[];
  selectedScenarioId: string;
  onSelectScenario: (id: string) => void;
  onLoadAllScenario: () => void;
  onStepNextScenario: () => void;
  onResetScenario: () => void;
  scenarioSummary: ScenarioRunSummary | null;
  scenarioEvents: ScenarioEventItem[];
  customIngests: IngestResult[];
  stageLatencies: Record<string, number>;
  sseConnected: boolean;
  busyAction: string | null;
  onIngestObservation: (req: ObservationRequest) => Promise<void>;
  selectedClaimId: string | null;
  onSelectClaim: (claimId: string) => void;
}

const PIPELINE_STAGES: { key: string; short: string; label: string }[] = [
  { key: "S1_extract", short: "S1", label: "Extract" },
  { key: "S2_discover", short: "S2", label: "Discover" },
  { key: "S3_classify", short: "S3", label: "NLI/Classify" },
  { key: "S4_resolve", short: "S4", label: "Resolve" },
  { key: "S5_jtms", short: "S5", label: "JTMS" },
];

export function EpisodeStreamPanel({
  scenarios,
  selectedScenarioId,
  onSelectScenario,
  onLoadAllScenario,
  onStepNextScenario,
  onResetScenario,
  scenarioSummary,
  scenarioEvents,
  customIngests,
  stageLatencies,
  sseConnected,
  busyAction,
  onIngestObservation,
  selectedClaimId,
  onSelectClaim,
}: EpisodeStreamPanelProps) {
  const [payloadText, setPayloadText] = useState("");
  const [sourceId, setSourceId] = useState("judge_live");
  const [authorityTier, setAuthorityTier] = useState<AuthorityTier>("T2_OWNER_OR_EXEC");
  const [frameText, setFrameText] = useState("");
  const [tRefText, setTRefText] = useState("");
  const [showForm, setShowForm] = useState(true);

  const activeScenario =
    scenarios.find((s) => s.scenario_id === selectedScenarioId) ?? scenarios[0] ?? null;
  const totalSteps = activeScenario?.event_count ?? scenarioSummary?.total_steps ?? 14;
  const executedSteps = scenarioSummary?.steps_executed ?? scenarioEvents.length;

  const unifiedLog: StreamLogEntry[] = [
    ...scenarioEvents.map((ev) => ({
      id: `${ev.episode_id}_${ev.step}`,
      stepLabel: `Step ${ev.step}`,
      title: ev.title || ev.act || ev.episode_id,
      payload: ev.payload,
      sourceId: ev.source_id,
      authorityTier: ev.authority_tier,
      tRef: ev.t_ref,
      actions: ev.actions,
      primaryClaimId: ev.claims[0]?.claim_id ?? null,
      jtmsTransitionCount: Object.keys(ev.jtms_transitions ?? {}).length,
      constraintAlertCount: ev.constraint_alerts?.length ?? 0,
      stageTimingsMs: ev.stage_timings_ms ?? {},
      highlights: ev.expected_highlights,
    })),
    ...customIngests.map((res, idx) => ({
      id: `${res.episode_id}_${idx}`,
      stepLabel: `Live #${idx + 1}`,
      title: res.claims[0]?.surface_text || res.episode_id,
      payload:
        res.claims.map((c) => c.surface_text || `${c.predicate}=${String(c.object_value)}`).join(" | ") ||
        `Quarantined/Skipped (${res.quarantined.length + res.skipped.length})`,
      sourceId: res.claims[0]?.primary_source_id ?? "live_input",
      authorityTier: res.claims[0]?.authority_tier ?? "T2_OWNER_OR_EXEC",
      tRef: res.claims[0]?.t_tx_start ?? new Date().toISOString(),
      actions: res.decisions.map((d) => d.action),
      primaryClaimId: res.claims[0]?.claim_id ?? null,
      jtmsTransitionCount: Object.keys(res.jtms_transitions ?? {}).length,
      constraintAlertCount: res.constraint_alerts?.length ?? 0,
      stageTimingsMs: res.stage_timings_ms ?? {},
    })),
  ];

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    const cleaned = payloadText.trim();
    if (!cleaned) return;
    const frame = parseContextFrameInput(frameText);
    await onIngestObservation({
      payload: cleaned,
      source_id: sourceId.trim() || "judge_live",
      authority_tier: authorityTier,
      context_frame: Object.keys(frame).length > 0 ? frame : null,
      t_ref: tRefText.trim() ? tRefText.trim() : null,
    });
    setPayloadText("");
  }

  return (
    <div className="flex h-full flex-col gap-3">
      {/* Scenario Execution Bar */}
      <div className="rounded-xl border border-slate-800/90 bg-[#0b1220] p-3">
        <div className="mb-2 flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Activity className="h-3.5 w-3.5 text-cyan-400" />
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-200">
              Scenario Playback
            </span>
          </div>
          <span
            className={`inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 font-mono text-[10px] ${
              sseConnected
                ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-300"
                : "border-amber-500/40 bg-amber-500/10 text-amber-300"
            }`}
          >
            <span
              className={`h-1.5 w-1.5 rounded-full ${
                sseConnected ? "bg-emerald-400 animate-pulse" : "bg-amber-400"
              }`}
            />
            {sseConnected ? "SSE LIVE" : "POLLING"}
          </span>
        </div>

        <div className="mb-2.5 flex items-center gap-2">
          <select
            aria-label="Select scenario"
            value={selectedScenarioId}
            onChange={(e) => onSelectScenario(e.target.value)}
            className="w-full rounded-lg border border-slate-700 bg-[#070b12] px-2.5 py-1.5 text-xs text-slate-100 outline-none focus:border-cyan-400"
          >
            {scenarios.length === 0 ? (
              <option value="founder_companion_14">founder_companion_14</option>
            ) : (
              scenarios.map((s) => (
                <option key={s.scenario_id} value={s.scenario_id}>
                  {s.title} ({s.event_count} events)
                </option>
              ))
            )}
          </select>
        </div>

        <div className="grid grid-cols-3 gap-1.5">
          <button
            type="button"
            disabled={busyAction !== null}
            onClick={onLoadAllScenario}
            className="inline-flex items-center justify-center gap-1 rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-2 py-1.5 text-xs font-semibold text-cyan-200 transition hover:bg-cyan-500/25 disabled:opacity-50"
          >
            <Play className="h-3.5 w-3.5" />
            Load All ({totalSteps})
          </button>
          <button
            type="button"
            disabled={busyAction !== null || executedSteps >= totalSteps}
            onClick={onStepNextScenario}
            className="inline-flex items-center justify-center gap-1 rounded-lg border border-slate-700 bg-slate-800/80 px-2 py-1.5 text-xs font-semibold text-slate-200 transition hover:border-cyan-500/40 hover:text-cyan-200 disabled:opacity-40"
          >
            <FastForward className="h-3.5 w-3.5" />
            Step ({executedSteps}/{totalSteps})
          </button>
          <button
            type="button"
            disabled={busyAction !== null}
            onClick={onResetScenario}
            className="inline-flex items-center justify-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2 py-1.5 text-xs font-medium text-slate-300 transition hover:border-rose-500/40 hover:text-rose-200 disabled:opacity-40"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            Reset
          </button>
        </div>

        {/* Live S1 -> S5 stage latency bar */}
        <div className="mt-2.5 border-t border-slate-800/80 pt-2">
          <div className="mb-1 flex items-center justify-between text-[10px] uppercase tracking-wider text-slate-400">
            <span>Pipeline Stages (S1 → S5)</span>
            <span className="font-mono text-slate-500">ms</span>
          </div>
          <div className="grid grid-cols-5 gap-1">
            {PIPELINE_STAGES.map((stage) => {
              const val = stageLatencies[stage.key];
              const active = typeof val === "number";
              return (
                <div
                  key={stage.key}
                  title={`${stage.short} ${stage.label}: ${active ? `${val.toFixed(1)} ms` : "idle"}`}
                  className={`rounded-md border px-1.5 py-1 text-center font-mono text-[10px] tabular-nums ${
                    active
                      ? "border-cyan-500/35 bg-cyan-500/10 text-cyan-200"
                      : "border-slate-800 bg-[#070b12] text-slate-500"
                  }`}
                >
                  <div className="font-semibold">{stage.short}</div>
                  <div className="truncate text-[9px] opacity-80">
                    {active ? `${val.toFixed(1)}` : "—"}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {/* Live Unseen Observation Form */}
      <div className="rounded-xl border border-slate-800/90 bg-[#0b1220] p-3">
        <button
          type="button"
          onClick={() => setShowForm((prev) => !prev)}
          className="flex w-full items-center justify-between text-left"
        >
          <span className="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-200">
            <PlusCircle className="h-3.5 w-3.5 text-emerald-400" />
            Ingest Custom Observation
          </span>
          <span className="font-mono text-[10px] text-slate-400">
            {showForm ? "Hide" : "Expand"}
          </span>
        </button>

        {showForm ? (
          <form onSubmit={handleSubmit} className="mt-2.5 space-y-2">
            <textarea
              rows={2}
              value={payloadText}
              onChange={(e) => setPayloadText(e.target.value)}
              placeholder='Type any unseen observation (e.g., "Server A switched to Python 3.13 in prod")'
              className="w-full resize-none rounded-lg border border-slate-700 bg-[#070b12] px-2.5 py-1.5 text-xs text-slate-100 placeholder:text-slate-500 outline-none focus:border-cyan-400"
            />
            <div className="grid grid-cols-2 gap-1.5">
              <input
                type="text"
                value={sourceId}
                onChange={(e) => setSourceId(e.target.value)}
                placeholder="source_id"
                aria-label="Source ID"
                className="rounded-lg border border-slate-700 bg-[#070b12] px-2 py-1 font-mono text-[11px] text-slate-100 outline-none focus:border-cyan-400"
              />
              <select
                value={authorityTier}
                onChange={(e) => setAuthorityTier(e.target.value as AuthorityTier)}
                aria-label="Authority Tier"
                className="rounded-lg border border-slate-700 bg-[#070b12] px-2 py-1 font-mono text-[11px] text-slate-100 outline-none focus:border-cyan-400"
              >
                <option value="T1_SYSTEM_OF_RECORD">T1 System of Record</option>
                <option value="T2_OWNER_OR_EXEC">T2 Owner / Exec</option>
                <option value="T3_TEAM_OR_CHAT">T3 Team / Chat</option>
                <option value="T4_UNVERIFIED_EXTERNAL">T4 External / Rumor</option>
              </select>
            </div>
            <div className="grid grid-cols-2 gap-1.5">
              <input
                type="text"
                value={frameText}
                onChange={(e) => setFrameText(e.target.value)}
                placeholder="Frame (e.g. env=prod)"
                aria-label="Context frame dimensions"
                className="rounded-lg border border-slate-700 bg-[#070b12] px-2 py-1 font-mono text-[11px] text-slate-100 placeholder:text-slate-500 outline-none focus:border-cyan-400"
              />
              <input
                type="text"
                value={tRefText}
                onChange={(e) => setTRefText(e.target.value)}
                placeholder="t_ref ISO (optional)"
                aria-label="Reference timestamp"
                className="rounded-lg border border-slate-700 bg-[#070b12] px-2 py-1 font-mono text-[11px] text-slate-100 placeholder:text-slate-500 outline-none focus:border-cyan-400"
              />
            </div>
            <button
              type="submit"
              disabled={busyAction !== null || !payloadText.trim()}
              className="inline-flex w-full items-center justify-center gap-1.5 rounded-lg border border-emerald-500/40 bg-emerald-500/15 px-3 py-1.5 text-xs font-semibold text-emerald-200 transition hover:bg-emerald-500/25 disabled:opacity-40"
            >
              <Send className="h-3.5 w-3.5" />
              {busyAction === "ingest" ? "Running Pipeline..." : "Ingest Observation"}
            </button>
          </form>
        ) : null}
      </div>

      {/* Chronological Event Feed */}
      <div className="flex min-h-0 flex-1 flex-col rounded-xl border border-slate-800/90 bg-[#0b1220] p-3">
        <div className="mb-2 flex items-center justify-between">
          <span className="text-xs font-semibold uppercase tracking-wider text-slate-300">
            Episode Ledger Stream
          </span>
          <span className="font-mono text-[11px] text-slate-400 tabular-nums">
            {unifiedLog.length} events
          </span>
        </div>

        <div className="min-h-[200px] flex-1 space-y-2 overflow-y-auto pr-1">
          {unifiedLog.length === 0 ? (
            <div className="rounded-lg border border-dashed border-slate-800 p-4 text-center text-xs text-slate-400">
              Click <span className="font-semibold text-cyan-300">Load All ({totalSteps})</span> or{" "}
              <span className="font-semibold text-cyan-300">Step</span>, or submit a live
              observation above.
            </div>
          ) : (
            [...unifiedLog].reverse().map((item) => {
              const totalMs = Object.values(item.stageTimingsMs).reduce(
                (acc, v) => acc + (Number.isFinite(v) ? v : 0),
                0,
              );
              const isSelected = Boolean(item.primaryClaimId && item.primaryClaimId === selectedClaimId);
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => {
                    if (item.primaryClaimId) onSelectClaim(item.primaryClaimId);
                  }}
                  className={`w-full rounded-lg border p-2.5 text-left transition ${
                    isSelected
                      ? "border-cyan-400/60 bg-cyan-500/10"
                      : "border-slate-800 bg-[#070b12]/80 hover:border-slate-700"
                  }`}
                >
                  <div className="mb-1 flex flex-wrap items-center justify-between gap-1">
                    <div className="flex items-center gap-1.5">
                      <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-slate-200">
                        {item.stepLabel}
                      </span>
                      <span className="font-mono text-[10px] text-slate-400">
                        {item.authorityTier.split("_")[0]} · {item.sourceId}
                      </span>
                    </div>
                    <span className="font-mono text-[10px] text-slate-500 tabular-nums">
                      {totalMs > 0 ? `${totalMs.toFixed(1)} ms` : ""}
                    </span>
                  </div>

                  <div className="mb-1 text-xs font-medium text-slate-100 line-clamp-1">
                    {item.title}
                  </div>
                  <div className="mb-1.5 text-[11px] leading-snug text-slate-400 line-clamp-2">
                    {item.payload}
                  </div>

                  <div className="flex flex-wrap items-center gap-1">
                    {item.actions.map((act, idx) => {
                      const meta = getActionMeta(act);
                      return (
                        <span
                          key={`${item.id}_act_${idx}`}
                          className={`rounded border px-1.5 py-0.5 font-mono text-[10px] font-semibold ${meta.badgeClass}`}
                        >
                          {meta.label}
                        </span>
                      );
                    })}
                    {item.jtmsTransitionCount > 0 ? (
                      <span className="rounded border border-amber-500/40 bg-amber-500/15 px-1.5 py-0.5 font-mono text-[10px] text-amber-300">
                        JTMS Δ{item.jtmsTransitionCount}
                      </span>
                    ) : null}
                    {item.constraintAlertCount > 0 ? (
                      <span className="inline-flex items-center gap-0.5 rounded border border-rose-500/40 bg-rose-500/15 px-1.5 py-0.5 font-mono text-[10px] text-rose-300">
                        <AlertTriangle className="h-2.5 w-2.5" />
                        {item.constraintAlertCount}
                      </span>
                    ) : null}
                  </div>
                </button>
              );
            })
          )}
        </div>
      </div>
    </div>
  );
}
