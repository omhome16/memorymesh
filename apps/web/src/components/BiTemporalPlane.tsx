"use client";

import React, { useMemo, useState } from "react";
import { CalendarClock, Clock, Play, RotateCcw, Search, ShieldAlert } from "lucide-react";
import { queryMemory } from "@/lib/api";
import {
  computeTimeWindowBounds,
  getStatusMeta,
  parseContextFrameInput,
} from "@/lib/epistemic";
import type {
  GraphNode,
  QueryMode,
  RetrievalResult,
  SampleQuery,
} from "@/lib/types";

interface BiTemporalPlaneProps {
  nodes: GraphNode[];
  sampleQueries: SampleQuery[];
  activeTValid: string | null;
  activeTTx: string | null;
  onApplyTimeTravel: (tValid: string | null, tTx: string | null) => Promise<void>;
  onSelectClaim: (claimId: string) => void;
}

const ALL_MODES: QueryMode[] = [
  "PRESENT",
  "AS_OF",
  "AUDIT",
  "BLAST_RADIUS",
  "EXPLAIN",
  "DIFF",
];

function pct(ms: number, minMs: number, maxMs: number): number {
  const span = Math.max(1, maxMs - minMs);
  return Math.max(0, Math.min(100, ((ms - minMs) / span) * 100));
}

export function BiTemporalPlane({
  nodes,
  sampleQueries,
  activeTValid,
  activeTTx,
  onApplyTimeTravel,
  onSelectClaim,
}: BiTemporalPlaneProps) {
  const bounds = useMemo(() => computeTimeWindowBounds(nodes), [nodes]);

  const [sliderValidMs, setSliderValidMs] = useState<number | null>(null);
  const [sliderTxMs, setSliderTxMs] = useState<number | null>(null);

  const effectiveValidMs = activeTValid ? Date.parse(activeTValid) : sliderValidMs ?? bounds.maxMs;
  const effectiveTxMs = activeTTx ? Date.parse(activeTTx) : sliderTxMs ?? bounds.maxMs;

  // Query Console state
  const [queryText, setQueryText] = useState(
    sampleQueries[0]?.query_text || "What Python runtime is Server A running in staging?",
  );
  const [queryMode, setQueryMode] = useState<QueryMode>("PRESENT");
  const [frameText, setFrameText] = useState("env=staging");
  const [qTValid, setQTValid] = useState("");
  const [qTTx, setQTTx] = useState("");
  const [qTTxCompare, setQTTxCompare] = useState("");
  const [entitiesText, setEntitiesText] = useState("");
  const [predicatesText, setPredicatesText] = useState("");
  const [queryLoading, setQueryLoading] = useState(false);
  const [queryError, setQueryError] = useState<string | null>(null);
  const [queryResult, setQueryResult] = useState<RetrievalResult | null>(null);

  async function runQuery(overrides?: Partial<{
    queryText: string;
    mode: QueryMode;
    frame: Record<string, string>;
    t_valid: string | null;
    t_tx: string | null;
    t_tx_compare: string | null;
    entities: string[];
    predicate_hints: string[];
  }>) {
    const q = (overrides?.queryText ?? queryText).trim();
    if (!q) return;
    setQueryLoading(true);
    setQueryError(null);
    try {
      const res = await queryMemory({
        query_text: q,
        mode: overrides?.mode ?? queryMode,
        frame: overrides?.frame ?? parseContextFrameInput(frameText),
        t_valid: overrides?.t_valid !== undefined ? overrides.t_valid : qTValid.trim() || null,
        t_tx: overrides?.t_tx !== undefined ? overrides.t_tx : qTTx.trim() || null,
        t_tx_compare:
          overrides?.t_tx_compare !== undefined
            ? overrides.t_tx_compare
            : qTTxCompare.trim() || null,
        entities:
          overrides?.entities ??
          entitiesText
            .split(",")
            .map((s) => s.trim())
            .filter(Boolean),
        predicate_hints:
          overrides?.predicate_hints ??
          predicatesText
            .split(",")
            .map((s) => s.trim())
            .filter(Boolean),
        top_k: 10,
        include_proof: true,
        include_disputed: true,
      });
      setQueryResult(res);
    } catch (err) {
      setQueryError(err instanceof Error ? err.message : "Query execution failed");
    } finally {
      setQueryLoading(false);
    }
  }

  return (
    <div className="grid gap-4 lg:grid-cols-12">
      {/* Left 7 cols: 2D (t_valid x t_tx) Bi-Temporal Scrubber + Interval Matrix */}
      <div className="space-y-3 rounded-xl border border-slate-800/90 bg-[#0b1220] p-3.5 lg:col-span-6">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <CalendarClock className="h-4 w-4 text-cyan-400" />
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-200">
              2D Bi-Temporal Coordinate Plane (t_valid × t_tx)
            </span>
          </div>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => {
                const vIso = new Date(effectiveValidMs).toISOString();
                const tIso = new Date(effectiveTxMs).toISOString();
                setQTValid(vIso);
                setQTTx(tIso);
                void onApplyTimeTravel(vIso, tIso);
              }}
              className="inline-flex items-center gap-1 rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-2.5 py-1 text-[11px] font-semibold text-cyan-200 transition hover:bg-cyan-500/25"
            >
              <Clock className="h-3 w-3" />
              Pin Graph Snapshot
            </button>
            <button
              type="button"
              onClick={() => {
                setSliderValidMs(null);
                setSliderTxMs(null);
                setQTValid("");
                setQTTx("");
                void onApplyTimeTravel(null, null);
              }}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2 py-1 text-[11px] text-slate-300 transition hover:border-slate-500"
            >
              <RotateCcw className="h-3 w-3" />
              Live Present
            </button>
          </div>
        </div>

        {/* Dual Independent Sliders */}
        <div className="grid gap-3 rounded-lg border border-slate-800 bg-[#070b12] p-3 sm:grid-cols-2">
          <div>
            <div className="mb-1 flex items-center justify-between text-[11px]">
              <span className="font-semibold text-cyan-300">t_valid (World Truth)</span>
              <span className="font-mono text-[10px] text-slate-300 tabular-nums">
                {new Date(effectiveValidMs).toISOString().slice(0, 16)}Z
              </span>
            </div>
            <input
              type="range"
              min={bounds.minMs}
              max={bounds.maxMs}
              step={60_000}
              value={Math.min(bounds.maxMs, Math.max(bounds.minMs, effectiveValidMs))}
              onChange={(e) => setSliderValidMs(Number(e.target.value))}
              onMouseUp={(e) => {
                const ms = Number((e.target as HTMLInputElement).value);
                void onApplyTimeTravel(
                  new Date(ms).toISOString(),
                  new Date(effectiveTxMs).toISOString(),
                );
              }}
              onTouchEnd={(e) => {
                const ms = Number((e.target as HTMLInputElement).value);
                void onApplyTimeTravel(
                  new Date(ms).toISOString(),
                  new Date(effectiveTxMs).toISOString(),
                );
              }}
              aria-label="World time t_valid slider"
              className="w-full accent-cyan-400"
            />
          </div>

          <div>
            <div className="mb-1 flex items-center justify-between text-[11px]">
              <span className="font-semibold text-amber-300">t_tx (AI Knowledge)</span>
              <span className="font-mono text-[10px] text-slate-300 tabular-nums">
                {new Date(effectiveTxMs).toISOString().slice(0, 16)}Z
              </span>
            </div>
            <input
              type="range"
              min={bounds.minMs}
              max={bounds.maxMs}
              step={60_000}
              value={Math.min(bounds.maxMs, Math.max(bounds.minMs, effectiveTxMs))}
              onChange={(e) => setSliderTxMs(Number(e.target.value))}
              onMouseUp={(e) => {
                const ms = Number((e.target as HTMLInputElement).value);
                void onApplyTimeTravel(
                  new Date(effectiveValidMs).toISOString(),
                  new Date(ms).toISOString(),
                );
              }}
              onTouchEnd={(e) => {
                const ms = Number((e.target as HTMLInputElement).value);
                void onApplyTimeTravel(
                  new Date(effectiveValidMs).toISOString(),
                  new Date(ms).toISOString(),
                );
              }}
              aria-label="System transaction time t_tx slider"
              className="w-full accent-amber-400"
            />
          </div>
        </div>

        {/* 2D Bi-Temporal Interval Rectangles SVG */}
        <div className="rounded-lg border border-slate-800 bg-[#060a11] p-2">
          <svg
            viewBox="0 0 540 220"
            className="h-52 w-full select-none"
            role="img"
            aria-label="2D Bi-Temporal Claim Interval Matrix"
          >
            {/* Axis labels */}
            <line x1={42} y1={188} x2={520} y2={188} stroke="#334155" strokeWidth={1} />
            <line x1={42} y1={14} x2={42} y2={188} stroke="#334155" strokeWidth={1} />
            <text x={280} y={208} textAnchor="middle" className="fill-cyan-300/80 text-[10px] font-mono">
              t_valid (World Timeline) →
            </text>
            <text
              x={14}
              y={104}
              textAnchor="middle"
              transform="rotate(-90 14 104)"
              className="fill-amber-300/80 text-[10px] font-mono"
            >
              t_tx (Knowledge) →
            </text>

            {/* Claim Bi-Temporal Boxes */}
            {nodes.slice(0, 40).map((node) => {
              const vs = Date.parse(node.t_valid_start);
              const ve = node.t_valid_end ? Date.parse(node.t_valid_end) : bounds.maxMs;
              const ts = Date.parse(node.t_tx_start);
              const te = node.t_tx_end ? Date.parse(node.t_tx_end) : bounds.maxMs;
              if (!Number.isFinite(vs) || !Number.isFinite(ts)) return null;

              const x1 = 42 + (pct(vs, bounds.minMs, bounds.maxMs) / 100) * 478;
              const x2 = 42 + (pct(ve, bounds.minMs, bounds.maxMs) / 100) * 478;
              const yBottom = 188 - (pct(ts, bounds.minMs, bounds.maxMs) / 100) * 170;
              const yTop = 188 - (pct(te, bounds.minMs, bounds.maxMs) / 100) * 170;

              const w = Math.max(6, x2 - x1);
              const h = Math.max(6, yBottom - yTop);
              const meta = getStatusMeta(node.status);
              const activeAtCrosshair =
                vs <= effectiveValidMs &&
                effectiveValidMs < ve &&
                ts <= effectiveTxMs &&
                effectiveTxMs < te;

              return (
                <rect
                  key={node.claim_id}
                  x={x1}
                  y={yTop}
                  width={w}
                  height={h}
                  rx={2}
                  fill={meta.color}
                  fillOpacity={activeAtCrosshair ? 0.34 : 0.1}
                  stroke={meta.color}
                  strokeOpacity={activeAtCrosshair ? 0.95 : 0.35}
                  strokeWidth={activeAtCrosshair ? 1.5 : 0.8}
                  className="cursor-pointer transition-opacity"
                  onClick={() => onSelectClaim(node.claim_id)}
                >
                  <title>
                    {`${node.predicate}=${String(node.object_value)} [${node.status}]`}
                  </title>
                </rect>
              );
            })}

            {/* Crosshair lines */}
            {(() => {
              const cx = 42 + (pct(effectiveValidMs, bounds.minMs, bounds.maxMs) / 100) * 478;
              const cy = 188 - (pct(effectiveTxMs, bounds.minMs, bounds.maxMs) / 100) * 170;
              return (
                <g>
                  <line
                    x1={cx}
                    y1={14}
                    x2={cx}
                    y2={188}
                    stroke="#22d3ee"
                    strokeWidth={1.3}
                    strokeDasharray="4 3"
                  />
                  <line
                    x1={42}
                    y1={cy}
                    x2={520}
                    y2={cy}
                    stroke="#f59e0b"
                    strokeWidth={1.3}
                    strokeDasharray="4 3"
                  />
                  <circle cx={cx} cy={cy} r={4.5} fill="#ffffff" stroke="#070b12" strokeWidth={1.5} />
                </g>
              );
            })()}
          </svg>
        </div>

        {/* Dynamic transition quick-jump pills */}
        {bounds.markers.length > 0 ? (
          <div className="flex flex-wrap items-center gap-1">
            <span className="text-[10px] font-medium text-slate-400">Jump to timestamp:</span>
            {bounds.markers.slice(0, 8).map((m) => (
              <button
                key={m.iso}
                type="button"
                title={m.label}
                onClick={() => {
                  setSliderValidMs(m.ms);
                  setSliderTxMs(m.ms);
                  void onApplyTimeTravel(m.iso, m.iso);
                }}
                className="rounded border border-slate-700 bg-slate-900 px-1.5 py-0.5 font-mono text-[10px] text-slate-300 transition hover:border-cyan-400/50 hover:text-cyan-200"
              >
                {m.iso.slice(5, 16)}
              </button>
            ))}
          </div>
        ) : null}
      </div>

      {/* Right 6 cols: 6-Mode Epistemic Query Runner + Sample Queries */}
      <div className="space-y-3 rounded-xl border border-slate-800/90 bg-[#0b1220] p-3.5 lg:col-span-6">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Search className="h-4 w-4 text-emerald-400" />
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-200">
              6-Mode View-Gated Query Engine
            </span>
          </div>
          {queryResult ? (
            <div className="flex items-center gap-1.5 font-mono text-[10px] tabular-nums">
              <span
                className={`rounded border px-1.5 py-0.5 font-semibold ${
                  queryResult.leak_count === 0
                    ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-300"
                    : "border-red-500/50 bg-red-500/20 text-red-200"
                }`}
              >
                Leaks: {queryResult.leak_count}
              </span>
              <span className="rounded border border-amber-500/35 bg-amber-500/10 px-1.5 py-0.5 text-amber-200">
                Debt: {queryResult.epistemic_debt.toFixed(3)}
              </span>
              <span className="rounded border border-slate-700 bg-slate-900 px-1.5 py-0.5 text-slate-300">
                {queryResult.latency_ms.toFixed(1)} ms
              </span>
            </div>
          ) : null}
        </div>

        {/* Mode selector pills */}
        <div className="flex flex-wrap gap-1">
          {ALL_MODES.map((m) => (
            <button
              key={m}
              type="button"
              onClick={() => setQueryMode(m)}
              className={`rounded-md border px-2 py-0.5 font-mono text-[10px] font-semibold transition ${
                queryMode === m
                  ? "border-cyan-400/60 bg-cyan-500/20 text-cyan-200"
                  : "border-slate-800 bg-[#070b12] text-slate-400 hover:text-slate-200"
              }`}
            >
              {m}
            </button>
          ))}
        </div>

        {/* Sample Queries loaded dynamically from GET /v1/scenarios */}
        {sampleQueries.length > 0 ? (
          <div className="flex flex-wrap gap-1">
            {sampleQueries.map((sq, idx) => (
              <button
                key={`${sq.query_text}_${idx}`}
                type="button"
                onClick={() => {
                  const nextMode = sq.mode ?? "PRESENT";
                  setQueryText(sq.query_text);
                  setQueryMode(nextMode);
                  setFrameText(
                    sq.frame
                      ? Object.entries(sq.frame)
                          .map(([k, v]) => `${k}=${v}`)
                          .join(", ")
                      : "",
                  );
                  setQTValid(sq.t_valid ?? "");
                  setQTTx(sq.t_tx ?? "");
                  setQTTxCompare(sq.t_tx_compare ?? "");
                  setEntitiesText((sq.entities ?? []).join(", "));
                  setPredicatesText((sq.predicate_hints ?? []).join(", "));
                  void runQuery({
                    queryText: sq.query_text,
                    mode: nextMode,
                    frame: sq.frame ?? {},
                    t_valid: sq.t_valid ?? null,
                    t_tx: sq.t_tx ?? null,
                    t_tx_compare: sq.t_tx_compare ?? null,
                    entities: sq.entities ?? [],
                    predicate_hints: sq.predicate_hints ?? [],
                  });
                }}
                className="rounded-md border border-slate-700/80 bg-slate-900 px-2 py-0.5 text-[10px] text-slate-300 transition hover:border-emerald-400/50 hover:text-emerald-200"
              >
                {sq.label || sq.query_text.slice(0, 30)}
              </button>
            ))}
          </div>
        ) : null}

        {/* Query Form Inputs */}
        <div className="space-y-2">
          <div className="flex gap-2">
            <input
              type="text"
              value={queryText}
              onChange={(e) => setQueryText(e.target.value)}
              placeholder="Ask any natural-language or time-travel query..."
              className="flex-1 rounded-lg border border-slate-700 bg-[#070b12] px-2.5 py-1.5 text-xs text-slate-100 outline-none focus:border-cyan-400"
            />
            <button
              type="button"
              disabled={queryLoading || !queryText.trim()}
              onClick={() => void runQuery()}
              className="inline-flex items-center gap-1 rounded-lg border border-emerald-500/45 bg-emerald-500/15 px-3 py-1.5 text-xs font-semibold text-emerald-200 transition hover:bg-emerald-500/25 disabled:opacity-40"
            >
              <Play className="h-3.5 w-3.5" />
              {queryLoading ? "Querying..." : "Run Query"}
            </button>
          </div>

          <div className="grid grid-cols-2 gap-1.5 sm:grid-cols-4">
            <input
              type="text"
              value={frameText}
              onChange={(e) => setFrameText(e.target.value)}
              placeholder="Frame (env=prod)"
              aria-label="Query context frame"
              className="rounded-lg border border-slate-700 bg-[#070b12] px-2 py-1 font-mono text-[10px] text-slate-100 outline-none focus:border-cyan-400"
            />
            <input
              type="text"
              value={qTValid}
              onChange={(e) => setQTValid(e.target.value)}
              placeholder="t_valid ISO"
              aria-label="Query t_valid"
              className="rounded-lg border border-slate-700 bg-[#070b12] px-2 py-1 font-mono text-[10px] text-slate-100 outline-none focus:border-cyan-400"
            />
            <input
              type="text"
              value={qTTx}
              onChange={(e) => setQTTx(e.target.value)}
              placeholder="t_tx ISO"
              aria-label="Query t_tx"
              className="rounded-lg border border-slate-700 bg-[#070b12] px-2 py-1 font-mono text-[10px] text-slate-100 outline-none focus:border-cyan-400"
            />
            <input
              type="text"
              value={queryMode === "DIFF" ? qTTxCompare : entitiesText}
              onChange={(e) =>
                queryMode === "DIFF"
                  ? setQTTxCompare(e.target.value)
                  : setEntitiesText(e.target.value)
              }
              placeholder={queryMode === "DIFF" ? "t_tx_compare ISO" : "Entities (comma-sep)"}
              aria-label={queryMode === "DIFF" ? "Query t_tx_compare" : "Query entities"}
              className="rounded-lg border border-slate-700 bg-[#070b12] px-2 py-1 font-mono text-[10px] text-slate-100 outline-none focus:border-cyan-400"
            />
          </div>
        </div>

        {queryError ? (
          <div className="rounded-lg border border-red-500/40 bg-red-500/10 p-2 text-xs text-red-300">
            {queryError}
          </div>
        ) : null}

        {/* Retrieval Results */}
        {queryResult ? (
          <div className="max-h-56 space-y-2 overflow-y-auto rounded-lg border border-slate-800 bg-[#070b12] p-2.5">
            {queryResult.synthesized_answer ? (
              <div className="rounded-lg border border-cyan-500/30 bg-cyan-950/20 p-2 text-xs leading-relaxed text-cyan-100">
                {queryResult.synthesized_answer}
              </div>
            ) : null}

            {queryResult.warnings.length > 0 ? (
              <div className="space-y-1">
                {queryResult.warnings.map((w, idx) => (
                  <div
                    key={idx}
                    className="flex items-center gap-1.5 rounded border border-amber-500/35 bg-amber-500/10 px-2 py-1 text-[11px] text-amber-200"
                  >
                    <ShieldAlert className="h-3.5 w-3.5 shrink-0 text-amber-400" />
                    <span>{w}</span>
                  </div>
                ))}
              </div>
            ) : null}

            {Object.keys(queryResult.diff_summary ?? {}).length > 0 ? (
              <pre className="overflow-x-auto rounded border border-slate-800 bg-[#0b1220] p-2 font-mono text-[10px] text-slate-300">
                {JSON.stringify(queryResult.diff_summary, null, 2)}
              </pre>
            ) : null}

            {Object.keys(queryResult.blast_radius ?? {}).length > 0 ? (
              <pre className="overflow-x-auto rounded border border-amber-500/30 bg-amber-950/15 p-2 font-mono text-[10px] text-amber-200">
                {JSON.stringify(queryResult.blast_radius, null, 2)}
              </pre>
            ) : null}

            {queryResult.claims.length === 0 ? (
              <div className="text-center text-xs text-slate-500">
                No matching beliefs at this bi-temporal coordinate &amp; context frame.
              </div>
            ) : (
              queryResult.claims.map((rc) => {
                const st = getStatusMeta(rc.claim.status);
                return (
                  <button
                    key={rc.claim.claim_id}
                    type="button"
                    onClick={() => onSelectClaim(rc.claim.claim_id)}
                    className="w-full rounded-lg border border-slate-800 bg-[#0b1220] p-2 text-left transition hover:border-cyan-400/50"
                  >
                    <div className="mb-1 flex flex-wrap items-center justify-between gap-1">
                      <span className={`rounded border px-1.5 py-0.5 font-mono text-[9px] ${st.badgeClass}`}>
                        {st.label}
                      </span>
                      <span className="font-mono text-[10px] text-cyan-300 tabular-nums">
                        score {rc.score.toFixed(3)} · P(ω)=
                        {((rc.claim.opinion.projected_probability ?? rc.claim.opinion.b + rc.claim.opinion.a * rc.claim.opinion.u) * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div className="text-[11px] font-medium text-slate-100">
                      {rc.claim.surface_text ||
                        `${rc.claim.predicate} = ${String(rc.claim.object_value)}`}
                    </div>
                  </button>
                );
              })
            )}
          </div>
        ) : null}
      </div>
    </div>
  );
}
