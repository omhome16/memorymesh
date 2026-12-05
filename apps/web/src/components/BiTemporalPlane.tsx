"use client";

import React, { useMemo, useState } from "react";
import { CalendarClock, Clock, Play, RotateCcw, Search } from "lucide-react";
import { queryMemory } from "@/lib/api";
import {
  computeTimeWindowBounds,
  formatClaimValue,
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

const ALL_MODES: { value: QueryMode; label: string }[] = [
  { value: "PRESENT", label: "Current" },
  { value: "AS_OF", label: "Point in Time" },
  { value: "AUDIT", label: "Audit Past Belief" },
  { value: "DIFF", label: "Compare Dates" },
  { value: "BLAST_RADIUS", label: "Impact" },
  { value: "EXPLAIN", label: "Explain" },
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

  const [queryText, setQueryText] = useState(
    sampleQueries[2]?.query_text || "What Python runtime was Server A running in prod on Aug 19?",
  );
  const [queryMode, setQueryMode] = useState<QueryMode>("AS_OF");
  const [frameText, setFrameText] = useState("env=prod");
  const [qTValid, setQTValid] = useState("2026-08-19T15:00:00Z");
  const [qTTx, setQTTx] = useState("2026-09-06T12:00:00Z");
  const [qTTxCompare, setQTTxCompare] = useState("");
  const [entitiesText, setEntitiesText] = useState("");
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
        predicate_hints: overrides?.predicate_hints ?? [],
        top_k: 6,
        include_proof: true,
        include_disputed: true,
      });
      setQueryResult(res);
    } catch (err) {
      setQueryError(err instanceof Error ? err.message : "Query failed");
    } finally {
      setQueryLoading(false);
    }
  }

  return (
    <div className="grid gap-6 lg:grid-cols-12">
      {/* Left 6 cols: Clean 2D Bi-Temporal Explorer */}
      <div className="space-y-4 rounded-2xl border border-[#E5E7EB] bg-white p-6 shadow-[0_1px_2px_rgba(16,24,40,0.04)] lg:col-span-6">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="font-display text-2xl text-[#14171C]">2D Time Machine</h2>
            <p className="text-xs text-[#5B616E]">
              Separate what was true in the real world from what the AI knew on any past date.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() =>
                void onApplyTimeTravel(
                  new Date(effectiveValidMs).toISOString(),
                  new Date(effectiveTxMs).toISOString(),
                )
              }
              className="inline-flex items-center gap-1 rounded-lg border border-[#E5E7EB] bg-white px-2.5 py-1.5 text-xs font-medium text-[#14171C] transition hover:bg-[#F7F7F5]"
            >
              <Clock className="h-3.5 w-3.5 text-[#1D4ED8]" />
              Pin Date
            </button>
            <button
              type="button"
              onClick={() => {
                setSliderValidMs(null);
                setSliderTxMs(null);
                void onApplyTimeTravel(null, null);
              }}
              className="inline-flex items-center gap-1 rounded-lg border border-[#E5E7EB] bg-white px-2.5 py-1.5 text-xs font-medium text-[#5B616E] transition hover:text-[#14171C]"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              Live
            </button>
          </div>
        </div>

        <div className="grid gap-3 rounded-xl bg-[#F7F7F5] p-3.5 sm:grid-cols-2">
          <div>
            <div className="mb-1 flex items-center justify-between text-xs">
              <span className="font-medium text-[#14171C]">World Date</span>
              <span className="font-mono text-[11px] text-[#0F766E] tabular-nums">
                {new Date(effectiveValidMs).toISOString().slice(0, 10)}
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
              className="w-full accent-[#0F766E]"
            />
          </div>

          <div>
            <div className="mb-1 flex items-center justify-between text-xs">
              <span className="font-medium text-[#14171C]">AI Knowledge Date</span>
              <span className="font-mono text-[11px] text-[#1D4ED8] tabular-nums">
                {new Date(effectiveTxMs).toISOString().slice(0, 10)}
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
              className="w-full accent-[#1D4ED8]"
            />
          </div>
        </div>

        <div className="rounded-xl border border-[#E5E7EB] bg-[#FAFBFD] p-2.5">
          <svg
            viewBox="0 0 540 220"
            className="h-56 w-full select-none"
            role="img"
            aria-label="2D Bi-Temporal Claim Interval Matrix"
          >
            <line x1={42} y1={188} x2={520} y2={188} stroke="#CBD5E1" strokeWidth={1} />
            <line x1={42} y1={14} x2={42} y2={188} stroke="#CBD5E1" strokeWidth={1} />
            <text x={280} y={208} textAnchor="middle" className="fill-[#5B616E] text-[10px] font-medium">
              World Timeline (When fact was true) →
            </text>
            <text
              x={14}
              y={104}
              textAnchor="middle"
              transform="rotate(-90 14 104)"
              className="fill-[#5B616E] text-[10px] font-medium"
            >
              AI Knowledge →
            </text>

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
                  fillOpacity={activeAtCrosshair ? 0.28 : 0.08}
                  stroke={meta.color}
                  strokeOpacity={activeAtCrosshair ? 0.9 : 0.3}
                  strokeWidth={activeAtCrosshair ? 1.5 : 0.8}
                  className="cursor-pointer transition-opacity"
                  onClick={() => onSelectClaim(node.claim_id)}
                >
                  <title>{`${node.predicate}: ${formatClaimValue(node.object_value)}`}</title>
                </rect>
              );
            })}

            {(() => {
              const cx = 42 + (pct(effectiveValidMs, bounds.minMs, bounds.maxMs) / 100) * 478;
              const cy = 188 - (pct(effectiveTxMs, bounds.minMs, bounds.maxMs) / 100) * 170;
              return (
                <g>
                  <line x1={cx} y1={14} x2={cx} y2={188} stroke="#0F766E" strokeWidth={1.25} strokeDasharray="4 3" />
                  <line x1={42} y1={cy} x2={520} y2={cy} stroke="#1D4ED8" strokeWidth={1.25} strokeDasharray="4 3" />
                  <circle cx={cx} cy={cy} r={4.5} fill="#14171C" stroke="#FFFFFF" strokeWidth={1.5} />
                </g>
              );
            })()}
          </svg>
        </div>

        {bounds.markers.length > 0 ? (
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="inline-flex items-center gap-1 text-xs text-[#5B616E]">
              <CalendarClock className="h-3.5 w-3.5" />
              Milestones:
            </span>
            {bounds.markers.slice(0, 7).map((m) => (
              <button
                key={m.iso}
                type="button"
                title={m.label}
                onClick={() => {
                  setSliderValidMs(m.ms);
                  setSliderTxMs(m.ms);
                  void onApplyTimeTravel(m.iso, m.iso);
                }}
                className="rounded-full border border-[#E5E7EB] bg-white px-2.5 py-0.5 font-mono text-[11px] text-[#5B616E] transition hover:border-[#1D4ED8] hover:text-[#1D4ED8]"
              >
                {m.iso.slice(5, 10)}
              </button>
            ))}
          </div>
        ) : null}
      </div>

      {/* Right 6 cols: Time-Travel & Audit Query Runner */}
      <div className="space-y-4 rounded-2xl border border-[#E5E7EB] bg-white p-6 shadow-[0_1px_2px_rgba(16,24,40,0.04)] lg:col-span-6">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Search className="h-4 w-4 text-[#1D4ED8]" />
            <span className="text-sm font-semibold text-[#14171C]">
              Ask at Any Historical Coordinate
            </span>
          </div>
          {queryResult ? (
            <span
              className={`rounded-full border px-2.5 py-0.5 text-xs font-medium ${
                queryResult.leak_count === 0
                  ? "border-emerald-200 bg-emerald-50 text-emerald-800"
                  : "border-red-200 bg-red-50 text-red-700"
              }`}
            >
              {queryResult.leak_count === 0 ? "Zero stale leaks" : `${queryResult.leak_count} leaks`} ·{" "}
              {queryResult.latency_ms.toFixed(0)} ms
            </span>
          ) : null}
        </div>

        <div className="flex flex-wrap gap-1.5">
          {ALL_MODES.map((m) => (
            <button
              key={m.value}
              type="button"
              onClick={() => setQueryMode(m.value)}
              className={`rounded-full px-3 py-1 text-xs font-medium transition ${
                queryMode === m.value
                  ? "bg-[#14171C] text-white"
                  : "bg-[#F1F2F4] text-[#5B616E] hover:text-[#14171C]"
              }`}
            >
              {m.label}
            </button>
          ))}
        </div>

        {sampleQueries.length > 0 ? (
          <div className="flex flex-wrap gap-1.5">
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
                  if (sq.t_valid || sq.t_tx) {
                    const vMs = sq.t_valid ? Date.parse(sq.t_valid) : bounds.maxMs;
                    const tMs = sq.t_tx ? Date.parse(sq.t_tx) : bounds.maxMs;
                    if (Number.isFinite(vMs)) setSliderValidMs(vMs);
                    if (Number.isFinite(tMs)) setSliderTxMs(tMs);
                    void onApplyTimeTravel(sq.t_valid ?? null, sq.t_tx ?? null);
                  }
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
                className="rounded-full border border-[#E5E7EB] bg-[#FAFBFD] px-2.5 py-1 text-xs text-[#5B616E] transition hover:border-[#1D4ED8]/40 hover:text-[#1D4ED8]"
              >
                {sq.label || sq.query_text.slice(0, 32)}
              </button>
            ))}
          </div>
        ) : null}

        <div className="space-y-2.5">
          <div className="flex gap-2">
            <input
              type="text"
              value={queryText}
              onChange={(e) => setQueryText(e.target.value)}
              placeholder="Ask about any date, deployment, or belief diff..."
              className="flex-1 rounded-xl border border-[#E5E7EB] bg-white px-3 py-2 text-sm text-[#14171C] outline-none focus:border-[#1D4ED8]"
            />
            <button
              type="button"
              disabled={queryLoading || !queryText.trim()}
              onClick={() => void runQuery()}
              className="inline-flex items-center gap-1.5 rounded-xl bg-[#1D4ED8] px-4 py-2 text-sm font-medium text-white transition hover:bg-[#1E40AF] disabled:opacity-40"
            >
              <Play className="h-3.5 w-3.5" />
              {queryLoading ? "Checking..." : "Run Query"}
            </button>
          </div>

          <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
            <input
              type="text"
              value={frameText}
              onChange={(e) => setFrameText(e.target.value)}
              placeholder="Context (env=prod)"
              aria-label="Query context frame"
              className="rounded-lg border border-[#E5E7EB] bg-[#FAFBFD] px-2.5 py-1.5 font-mono text-xs text-[#14171C] outline-none focus:border-[#1D4ED8]"
            />
            <input
              type="text"
              value={qTValid}
              onChange={(e) => setQTValid(e.target.value)}
              placeholder="World Date ISO"
              aria-label="Query t_valid"
              className="rounded-lg border border-[#E5E7EB] bg-[#FAFBFD] px-2.5 py-1.5 font-mono text-xs text-[#14171C] outline-none focus:border-[#1D4ED8]"
            />
            <input
              type="text"
              value={qTTx}
              onChange={(e) => setQTTx(e.target.value)}
              placeholder="AI Knowledge ISO"
              aria-label="Query t_tx"
              className="rounded-lg border border-[#E5E7EB] bg-[#FAFBFD] px-2.5 py-1.5 font-mono text-xs text-[#14171C] outline-none focus:border-[#1D4ED8]"
            />
            <input
              type="text"
              value={queryMode === "DIFF" ? qTTxCompare : entitiesText}
              onChange={(e) =>
                queryMode === "DIFF"
                  ? setQTTxCompare(e.target.value)
                  : setEntitiesText(e.target.value)
              }
              placeholder={queryMode === "DIFF" ? "Compare Date ISO" : "Entities"}
              aria-label={queryMode === "DIFF" ? "Query t_tx_compare" : "Query entities"}
              className="rounded-lg border border-[#E5E7EB] bg-[#FAFBFD] px-2.5 py-1.5 font-mono text-xs text-[#14171C] outline-none focus:border-[#1D4ED8]"
            />
          </div>
        </div>

        {queryError ? (
          <div className="rounded-xl border border-red-200 bg-red-50 p-3 text-xs text-red-700">
            {queryError}
          </div>
        ) : null}

        {queryResult ? (
          <div className="space-y-3 border-t border-[#F1F2F4] pt-4">
            {queryResult.synthesized_answer ? (
              <div className="rounded-xl bg-[#F0F7FF] p-3.5 text-sm leading-relaxed text-[#14171C]">
                {queryResult.synthesized_answer}
              </div>
            ) : null}

            {queryResult.claims.length === 0 ? (
              <div className="text-center text-xs text-[#5B616E]">
                No matching beliefs existed at this historical coordinate.
              </div>
            ) : (
              <div className="max-h-56 space-y-1.5 overflow-y-auto pr-1">
                {queryResult.claims.map((rc) => {
                  const st = getStatusMeta(rc.claim.status);
                  return (
                    <button
                      key={rc.claim.claim_id}
                      type="button"
                      onClick={() => onSelectClaim(rc.claim.claim_id)}
                      className="flex w-full items-center justify-between gap-3 rounded-xl border border-[#E5E7EB] bg-white px-3 py-2 text-left text-xs transition hover:border-[#1D4ED8]/40"
                    >
                      <span className="font-medium text-[#14171C]">
                        {rc.claim.surface_text ||
                          `${rc.claim.predicate}: ${formatClaimValue(rc.claim.object_value)}`}
                      </span>
                      <span className={`shrink-0 rounded-full border px-2 py-0.5 text-[10px] font-medium ${st.badgeClass}`}>
                        {st.shortLabel}
                      </span>
                    </button>
                  );
                })}
              </div>
            )}
          </div>
        ) : null}
      </div>
    </div>
  );
}
