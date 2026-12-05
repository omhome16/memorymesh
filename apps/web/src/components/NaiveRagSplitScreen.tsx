"use client";

import React, { useState } from "react";
import { AlertOctagon, GitCompare, Search, ShieldCheck } from "lucide-react";
import { compareRagBaseline } from "@/lib/api";
import { getStatusMeta, parseContextFrameInput } from "@/lib/epistemic";
import type { QueryMode, RagCompareResponse, SampleQuery } from "@/lib/types";

interface NaiveRagSplitScreenProps {
  sampleQueries: SampleQuery[];
  onSelectClaim: (claimId: string) => void;
}

export function NaiveRagSplitScreen({
  sampleQueries,
  onSelectClaim,
}: NaiveRagSplitScreenProps) {
  const [queryText, setQueryText] = useState(
    sampleQueries[0]?.query_text || "What Python runtime is Server A running in prod?",
  );
  const [frameInput, setFrameInput] = useState(
    sampleQueries[0]?.frame
      ? Object.entries(sampleQueries[0].frame)
          .map(([k, v]) => `${k}=${v}`)
          .join(", ")
      : "env=prod",
  );
  const [mode, setMode] = useState<QueryMode>("PRESENT");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<RagCompareResponse | null>(null);

  async function executeCompare(
    textOverride?: string,
    frameOverride?: Record<string, string>,
    modeOverride?: QueryMode,
    tValid?: string,
    tTx?: string,
    entities?: string[],
    predicateHints?: string[],
  ) {
    const qText = (textOverride ?? queryText).trim();
    if (!qText) return;
    setLoading(true);
    setError(null);
    try {
      const resp = await compareRagBaseline({
        query_text: qText,
        mode: modeOverride ?? mode,
        frame: frameOverride ?? parseContextFrameInput(frameInput),
        t_valid: tValid ?? null,
        t_tx: tTx ?? null,
        entities: entities ?? [],
        predicate_hints: predicateHints ?? [],
        top_k: 5,
      });
      setResult(resp);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Comparison failed");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="flex h-full flex-col gap-3">
      <div className="rounded-xl border border-slate-800/90 bg-[#0b1220] p-3">
        <div className="mb-2 flex items-center gap-2">
          <GitCompare className="h-3.5 w-3.5 text-cyan-400" />
          <span className="text-xs font-semibold uppercase tracking-wider text-slate-200">
            MemoryMesh vs Naive Vector RAG
          </span>
        </div>

        <div className="space-y-2">
          <input
            type="text"
            value={queryText}
            onChange={(e) => setQueryText(e.target.value)}
            placeholder="Ask a frame-scoped or temporal question..."
            className="w-full rounded-lg border border-slate-700 bg-[#070b12] px-2.5 py-1.5 text-xs text-slate-100 outline-none focus:border-cyan-400"
          />
          <div className="grid grid-cols-3 gap-1.5">
            <input
              type="text"
              value={frameInput}
              onChange={(e) => setFrameInput(e.target.value)}
              placeholder="env=prod"
              aria-label="Comparison frame"
              className="col-span-2 rounded-lg border border-slate-700 bg-[#070b12] px-2 py-1 font-mono text-[11px] text-slate-100 outline-none focus:border-cyan-400"
            />
            <select
              value={mode}
              onChange={(e) => setMode(e.target.value as QueryMode)}
              aria-label="Comparison query mode"
              className="rounded-lg border border-slate-700 bg-[#070b12] px-2 py-1 font-mono text-[11px] text-slate-100 outline-none focus:border-cyan-400"
            >
              <option value="PRESENT">PRESENT</option>
              <option value="AS_OF">AS_OF</option>
              <option value="AUDIT">AUDIT</option>
            </select>
          </div>
          <button
            type="button"
            disabled={loading || !queryText.trim()}
            onClick={() => void executeCompare()}
            className="inline-flex w-full items-center justify-center gap-1.5 rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-3 py-1.5 text-xs font-semibold text-cyan-200 transition hover:bg-cyan-500/25 disabled:opacity-40"
          >
            <Search className="h-3.5 w-3.5" />
            {loading ? "Comparing..." : "Run Leak Audit Comparison"}
          </button>
        </div>

        {sampleQueries.length > 0 ? (
          <div className="mt-2 flex flex-wrap gap-1">
            {sampleQueries.slice(0, 4).map((sq, idx) => (
              <button
                key={`${sq.query_text}_${idx}`}
                type="button"
                onClick={() => {
                  setQueryText(sq.query_text);
                  const fStr = sq.frame
                    ? Object.entries(sq.frame)
                        .map(([k, v]) => `${k}=${v}`)
                        .join(", ")
                    : "";
                  setFrameInput(fStr);
                  const nextMode = sq.mode ?? "PRESENT";
                  setMode(nextMode);
                  void executeCompare(
                    sq.query_text,
                    sq.frame ?? {},
                    nextMode,
                    sq.t_valid,
                    sq.t_tx,
                    sq.entities,
                    sq.predicate_hints,
                  );
                }}
                className="rounded-md border border-slate-700/80 bg-slate-900 px-2 py-0.5 text-[10px] text-slate-300 transition hover:border-cyan-500/40 hover:text-cyan-200"
              >
                {sq.label || `Probe ${idx + 1}`}
              </button>
            ))}
          </div>
        ) : null}

        {error ? (
          <div className="mt-2 rounded-lg border border-red-500/40 bg-red-500/10 p-2 text-xs text-red-300">
            {error}
          </div>
        ) : null}
      </div>

      {result ? (
        <div className="min-h-0 flex-1 space-y-2.5 overflow-y-auto pr-1">
          {/* MemoryMesh side */}
          <div className="rounded-xl border border-emerald-500/35 bg-emerald-950/15 p-3">
            <div className="mb-1.5 flex items-center justify-between gap-2">
              <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-emerald-300">
                <ShieldCheck className="h-4 w-4" />
                MemoryMesh (View-Gated)
              </span>
              <div className="flex items-center gap-1.5 font-mono text-[10px] tabular-nums">
                <span className="rounded border border-emerald-500/40 bg-emerald-500/15 px-1.5 py-0.5 text-emerald-200">
                  {result.memorymesh.leak_count} leaks
                </span>
                <span className="rounded border border-slate-700 bg-slate-900 px-1.5 py-0.5 text-slate-300">
                  {result.memorymesh.latency_ms.toFixed(1)} ms
                </span>
              </div>
            </div>

            <p className="mb-2 text-xs leading-relaxed text-slate-200">
              {result.memorymesh.synthesized_answer || "No view-consistent claims matched."}
            </p>

            {result.memorymesh.warnings.length > 0 ? (
              <div className="mb-2 space-y-1">
                {result.memorymesh.warnings.map((w, i) => (
                  <div
                    key={i}
                    className="rounded border border-amber-500/30 bg-amber-500/10 px-2 py-1 text-[10px] text-amber-200"
                  >
                    {w}
                  </div>
                ))}
              </div>
            ) : null}

            <div className="space-y-1.5">
              {result.memorymesh.claims.map((rc) => {
                const st = getStatusMeta(rc.claim.status);
                return (
                  <button
                    key={rc.claim.claim_id}
                    type="button"
                    onClick={() => onSelectClaim(rc.claim.claim_id)}
                    className="w-full rounded-lg border border-slate-800 bg-[#070b12]/90 p-2 text-left transition hover:border-cyan-400/50"
                  >
                    <div className="mb-1 flex items-center justify-between gap-1">
                      <span className={`rounded border px-1.5 py-0.5 font-mono text-[9px] ${st.badgeClass}`}>
                        {st.label}
                      </span>
                      <span className="font-mono text-[10px] text-cyan-300 tabular-nums">
                        score {rc.score.toFixed(3)}
                      </span>
                    </div>
                    <div className="text-[11px] text-slate-200">
                      {rc.claim.surface_text || `${rc.claim.predicate} = ${String(rc.claim.object_value)}`}
                    </div>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Naive RAG side */}
          <div className="rounded-xl border border-rose-500/35 bg-rose-950/15 p-3">
            <div className="mb-1.5 flex items-center justify-between gap-2">
              <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-rose-300">
                <AlertOctagon className="h-4 w-4" />
                Naive Vector RAG
              </span>
              <div className="flex flex-wrap items-center gap-1 font-mono text-[10px] tabular-nums">
                <span className="rounded border border-red-500/50 bg-red-500/20 px-1.5 py-0.5 font-semibold text-red-200">
                  {result.naive_rag.total_leaks} total leaks
                </span>
                <span className="rounded border border-amber-500/40 bg-amber-500/15 px-1.5 py-0.5 text-amber-200">
                  {result.naive_rag.stale_or_rejected_leaks} stale/rej
                </span>
                <span className="rounded border border-rose-500/40 bg-rose-500/15 px-1.5 py-0.5 text-rose-200">
                  {result.naive_rag.frame_leaks} frame
                </span>
              </div>
            </div>

            <p className="mb-2 text-xs leading-relaxed text-slate-300">
              {result.naive_rag.synthesized_answer}
            </p>

            <div className="space-y-1.5">
              {result.naive_rag.results.map((hit, idx) => (
                <div
                  key={`${hit.episode_id}_${idx}`}
                  className={`rounded-lg border p-2 ${
                    hit.is_stale_or_rejected_leak || hit.is_wrong_frame_leak
                      ? "border-red-500/45 bg-red-500/10"
                      : "border-slate-800 bg-[#070b12]/80"
                  }`}
                >
                  <div className="mb-1 flex flex-wrap items-center justify-between gap-1">
                    <span className="font-mono text-[10px] text-slate-400">
                      sim {hit.score.toFixed(3)} · {hit.authority_tier || "chunk"}
                    </span>
                    <div className="flex gap-1">
                      {hit.is_stale_or_rejected_leak ? (
                        <span className="rounded bg-red-500/25 px-1.5 py-0.5 font-mono text-[9px] font-semibold text-red-200">
                          STALE/REJECTED LEAK
                        </span>
                      ) : null}
                      {hit.is_wrong_frame_leak ? (
                        <span className="rounded bg-amber-500/25 px-1.5 py-0.5 font-mono text-[9px] font-semibold text-amber-200">
                          WRONG FRAME LEAK
                        </span>
                      ) : null}
                    </div>
                  </div>
                  <div className="text-[11px] text-slate-200">{hit.text}</div>
                </div>
              ))}
            </div>
          </div>
        </div>
      ) : (
        <div className="rounded-xl border border-dashed border-slate-800 p-4 text-center text-xs text-slate-400">
          Load a scenario first, then run a comparison to audit MemoryMesh&apos;s{" "}
          <span className="font-mono text-emerald-300">0</span>-leak guarantee against Naive
          Vector RAG.
        </div>
      )}
    </div>
  );
}
