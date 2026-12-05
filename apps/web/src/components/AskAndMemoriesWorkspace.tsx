"use client";

import React, { useMemo, useState } from "react";
import {
  AlertTriangle,
  ChevronDown,
  ChevronUp,
  GitCompare,
  Play,
  Search,
  Send,
  ShieldAlert,
  ShieldCheck,
  SlidersHorizontal,
} from "lucide-react";
import { compareRagBaseline, queryMemory } from "@/lib/api";
import {
  formatClaimValue,
  formatContextFrameLabel,
  getActionMeta,
  getStatusMeta,
  parseContextFrameInput,
} from "@/lib/epistemic";
import type {
  AuthorityTier,
  ClaimHistoryResponse,
  ConflictsResponse,
  GraphNode,
  IngestResult,
  ObservationRequest,
  QueryMode,
  RagCompareResponse,
  RetrievalResult,
  SampleQuery,
  ScenarioEventItem,
} from "@/lib/types";
import { DecisionInspector } from "./DecisionInspector";

interface AskAndMemoriesWorkspaceProps {
  nodes: GraphNode[];
  conflicts: ConflictsResponse | null;
  scenarioEvents: ScenarioEventItem[];
  customIngests: IngestResult[];
  sampleQueries: SampleQuery[];
  selectedClaimId: string | null;
  claimHistory: ClaimHistoryResponse | null;
  historyLoading: boolean;
  busyAction: string | null;
  onSelectClaim: (claimId: string) => void;
  onLoadAllScenario: () => Promise<void>;
  onIngestObservation: (req: ObservationRequest) => Promise<void>;
  onRetractClaim: (claimId: string, reason: string) => Promise<void>;
  onResolveConflict: (
    claimId: string,
    winnerClaimId: string,
    rationale: string,
  ) => Promise<void>;
}

type FeedTab = "active" | "attention" | "blocked" | "timeline";

export function AskAndMemoriesWorkspace({
  nodes,
  conflicts,
  scenarioEvents,
  customIngests,
  sampleQueries,
  selectedClaimId,
  claimHistory,
  historyLoading,
  busyAction,
  onSelectClaim,
  onLoadAllScenario,
  onIngestObservation,
  onRetractClaim,
  onResolveConflict,
}: AskAndMemoriesWorkspaceProps) {
  // Ask / Compare state
  const [queryText, setQueryText] = useState(
    sampleQueries[0]?.query_text || "What Python runtime is Server A running in staging?",
  );
  const [compareMode, setCompareMode] = useState(false);
  const [showQueryOptions, setShowQueryOptions] = useState(false);
  const [queryMode, setQueryMode] = useState<QueryMode>("PRESENT");
  const [queryFrameText, setQueryFrameText] = useState("env=staging");
  const [queryTValid, setQueryTValid] = useState("");
  const [queryTTx, setQueryTTx] = useState("");
  const [queryEntities, setQueryEntities] = useState("");
  const [asking, setAsking] = useState(false);
  const [askError, setAskError] = useState<string | null>(null);
  const [queryResult, setQueryResult] = useState<RetrievalResult | null>(null);
  const [compareResult, setCompareResult] = useState<RagCompareResponse | null>(null);

  // Feed filter state
  const [feedTab, setFeedTab] = useState<FeedTab>("active");

  // Teach / Update composer state
  const [obsPayload, setObsPayload] = useState("");
  const [showObsOptions, setShowObsOptions] = useState(false);
  const [obsSource, setObsSource] = useState("founder_note");
  const [obsTier, setObsTier] = useState<AuthorityTier>("T2_OWNER_OR_EXEC");
  const [obsFrame, setObsFrame] = useState("");
  const [obsDate, setObsDate] = useState("");

  const activeBeliefs = useMemo(
    () =>
      nodes.filter(
        (n) => n.visible_at_view && (n.status === "ACTIVE" || n.status === "MODIFIED"),
      ),
    [nodes],
  );

  const attentionItems = useMemo(() => {
    const disputed = conflicts?.disputed_claims ?? [];
    const stale = conflicts?.stale_claims ?? [];
    return [...disputed, ...stale];
  }, [conflicts]);

  const blockedItems = useMemo(() => conflicts?.rejected_claims ?? [], [conflicts]);

  const timelineItems = useMemo(() => {
    const fromSc = scenarioEvents.map((ev) => ({
      id: `${ev.episode_id}_${ev.step}`,
      label: `Step ${ev.step}`,
      text: ev.title || ev.payload,
      source: ev.source_id,
      actions: ev.actions,
      claimId: ev.claims[0]?.claim_id ?? null,
    }));
    const fromLive = customIngests.map((res, idx) => ({
      id: `${res.episode_id}_${idx}`,
      label: `Live #${idx + 1}`,
      text:
        res.claims[0]?.surface_text ||
        `${res.claims[0]?.predicate ?? "update"}: ${formatClaimValue(res.claims[0]?.object_value)}`,
      source: res.claims[0]?.primary_source_id ?? "live",
      actions: res.decisions.map((d) => d.action),
      claimId: res.claims[0]?.claim_id ?? null,
    }));
    return [...fromSc, ...fromLive].reverse();
  }, [scenarioEvents, customIngests]);

  async function executeAsk(overrides?: {
    text?: string;
    mode?: QueryMode;
    frame?: Record<string, string>;
    tValid?: string | null;
    tTx?: string | null;
    tTxCompare?: string | null;
    entities?: string[];
    predicateHints?: string[];
    forceCompare?: boolean;
  }) {
    const text = (overrides?.text ?? queryText).trim();
    if (!text) return;
    const mode = overrides?.mode ?? queryMode;
    const frame = overrides?.frame ?? parseContextFrameInput(queryFrameText);
    const tValid = overrides?.tValid !== undefined ? overrides.tValid : queryTValid.trim() || null;
    const tTx = overrides?.tTx !== undefined ? overrides.tTx : queryTTx.trim() || null;
    const tTxCompare = overrides?.tTxCompare ?? null;
    const entities =
      overrides?.entities ??
      queryEntities
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean);
    const predicateHints = overrides?.predicateHints ?? [];
    const runBoth = overrides?.forceCompare ?? compareMode;

    setAsking(true);
    setAskError(null);
    try {
      if (runBoth && mode !== "DIFF" && mode !== "BLAST_RADIUS") {
        const cmp = await compareRagBaseline({
          query_text: text,
          mode,
          frame,
          t_valid: tValid,
          t_tx: tTx,
          entities,
          predicate_hints: predicateHints,
          top_k: 5,
        });
        setCompareResult(cmp);
        setQueryResult(null);
      } else {
        const res = await queryMemory({
          query_text: text,
          mode,
          frame,
          t_valid: tValid,
          t_tx: tTx,
          t_tx_compare: tTxCompare,
          entities,
          predicate_hints: predicateHints,
          top_k: 6,
          include_proof: true,
          include_disputed: true,
        });
        setQueryResult(res);
        setCompareResult(null);
      }
    } catch (err) {
      setAskError(err instanceof Error ? err.message : "Query failed");
    } finally {
      setAsking(false);
    }
  }

  async function handleSubmitObservation(e: React.FormEvent) {
    e.preventDefault();
    const cleaned = obsPayload.trim();
    if (!cleaned) return;
    const frame = parseContextFrameInput(obsFrame);
    await onIngestObservation({
      payload: cleaned,
      source_id: obsSource.trim() || "founder_note",
      authority_tier: obsTier,
      context_frame: Object.keys(frame).length > 0 ? frame : null,
      t_ref: obsDate.trim() ? obsDate.trim() : null,
    });
    setObsPayload("");
  }

  return (
    <div className="grid gap-6 lg:grid-cols-12">
      {/* LEFT MAIN STAGE (7 cols): Ask & Memory List */}
      <div className="space-y-6 lg:col-span-7">
        {/* Hero Ask Card */}
        <section className="rounded-2xl border border-[#E5E7EB] bg-white p-6 shadow-[0_1px_2px_rgba(16,24,40,0.04)]">
          <div className="mb-4 flex flex-wrap items-baseline justify-between gap-2">
            <div>
              <h1 className="font-display text-3xl text-[#14171C]">
                Ask across context and time
              </h1>
              <p className="mt-1 text-sm text-[#5B616E]">
                Every answer is verified against active beliefs, context scope, and audit history.
              </p>
            </div>
            <button
              type="button"
              onClick={() => {
                const next = !compareMode;
                setCompareMode(next);
                if (nodes.length > 0 && queryText.trim()) {
                  void executeAsk({ forceCompare: next });
                }
              }}
              className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-medium transition ${
                compareMode
                  ? "border-[#1D4ED8] bg-blue-50 text-[#1D4ED8]"
                  : "border-[#E5E7EB] bg-[#FAFBFD] text-[#5B616E] hover:text-[#14171C]"
              }`}
            >
              <GitCompare className="h-3.5 w-3.5" />
              Compare vs Naive RAG
            </button>
          </div>

          <form
            onSubmit={(e) => {
              e.preventDefault();
              void executeAsk();
            }}
            className="flex gap-2"
          >
            <div className="relative flex-1">
              <Search className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-[#8E95A2]" />
              <input
                type="text"
                value={queryText}
                onChange={(e) => setQueryText(e.target.value)}
                placeholder="Ask a question (e.g., What Python version does Server A run in prod?)"
                className="w-full rounded-xl border border-[#E5E7EB] bg-white py-2.5 pl-10 pr-3 text-sm text-[#14171C] placeholder:text-[#8E95A2] outline-none transition focus:border-[#1D4ED8]"
              />
            </div>
            <button
              type="submit"
              disabled={asking || !queryText.trim()}
              className="inline-flex items-center gap-1.5 rounded-xl bg-[#1D4ED8] px-5 py-2.5 text-sm font-medium text-white transition hover:bg-[#1E40AF] disabled:bg-[#E5E7EB] disabled:text-[#8E95A2]"
            >
              {asking ? "Checking..." : "Ask"}
            </button>
          </form>

          {/* Sample Question Pills + Optional Scope Toggle */}
          <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap gap-1.5">
              {sampleQueries.slice(0, 4).map((sq, idx) => (
                <button
                  key={`${sq.query_text}_${idx}`}
                  type="button"
                  onClick={() => {
                    const nextMode = sq.mode ?? "PRESENT";
                    setQueryText(sq.query_text);
                    setQueryMode(nextMode);
                    setQueryFrameText(
                      sq.frame
                        ? Object.entries(sq.frame)
                            .map(([k, v]) => `${k}=${v}`)
                            .join(", ")
                        : "",
                    );
                    setQueryTValid(sq.t_valid ?? "");
                    setQueryTTx(sq.t_tx ?? "");
                    setQueryEntities((sq.entities ?? []).join(", "));
                    void executeAsk({
                      text: sq.query_text,
                      mode: nextMode,
                      frame: sq.frame ?? {},
                      tValid: sq.t_valid ?? null,
                      tTx: sq.t_tx ?? null,
                      tTxCompare: sq.t_tx_compare ?? null,
                      entities: sq.entities ?? [],
                      predicateHints: sq.predicate_hints ?? [],
                    });
                  }}
                  className="rounded-full border border-[#E5E7EB] bg-[#FAFBFD] px-3 py-1 text-xs text-[#5B616E] transition hover:border-[#1D4ED8]/40 hover:text-[#1D4ED8]"
                >
                  {sq.label || sq.query_text.slice(0, 32)}
                </button>
              ))}
            </div>

            <button
              type="button"
              onClick={() => setShowQueryOptions((p) => !p)}
              className="inline-flex items-center gap-1 text-xs text-[#5B616E] hover:text-[#14171C]"
            >
              <SlidersHorizontal className="h-3 w-3" />
              Filters
              {showQueryOptions ? <ChevronUp className="h-3 w-3" /> : <ChevronDown className="h-3 w-3" />}
            </button>
          </div>

          {showQueryOptions ? (
            <div className="mt-3 grid grid-cols-2 gap-2 border-t border-[#F1F2F4] pt-3 sm:grid-cols-4">
              <select
                value={queryMode}
                onChange={(e) => setQueryMode(e.target.value as QueryMode)}
                aria-label="Query mode"
                className="rounded-lg border border-[#E5E7EB] bg-[#FAFBFD] px-2.5 py-1.5 text-xs text-[#14171C] outline-none focus:border-[#1D4ED8]"
              >
                <option value="PRESENT">Current</option>
                <option value="AS_OF">Point in Time</option>
                <option value="AUDIT">Past AI Belief</option>
                <option value="DIFF">Date Diff</option>
              </select>
              <input
                type="text"
                value={queryFrameText}
                onChange={(e) => setQueryFrameText(e.target.value)}
                placeholder="Context (env=prod)"
                aria-label="Query context scope"
                className="rounded-lg border border-[#E5E7EB] bg-[#FAFBFD] px-2.5 py-1.5 font-mono text-xs text-[#14171C] outline-none focus:border-[#1D4ED8]"
              />
              <input
                type="text"
                value={queryTValid}
                onChange={(e) => setQueryTValid(e.target.value)}
                placeholder="World Date ISO"
                aria-label="Query world date"
                className="rounded-lg border border-[#E5E7EB] bg-[#FAFBFD] px-2.5 py-1.5 font-mono text-xs text-[#14171C] outline-none focus:border-[#1D4ED8]"
              />
              <input
                type="text"
                value={queryTTx}
                onChange={(e) => setQueryTTx(e.target.value)}
                placeholder="Knowledge Date ISO"
                aria-label="Query knowledge date"
                className="rounded-lg border border-[#E5E7EB] bg-[#FAFBFD] px-2.5 py-1.5 font-mono text-xs text-[#14171C] outline-none focus:border-[#1D4ED8]"
              />
            </div>
          ) : null}

          {askError ? (
            <div className="mt-4 rounded-xl border border-red-200 bg-red-50 px-3.5 py-2.5 text-xs text-red-700">
              {askError}
            </div>
          ) : null}

          {/* Side-by-Side Comparison View OR Clean Verified Answer */}
          {compareResult ? (
            <div className="mt-5 grid gap-4 border-t border-[#F1F2F4] pt-5 md:grid-cols-2">
              {/* MemoryMesh Side */}
              <div className="rounded-xl border border-emerald-200 bg-emerald-50/40 p-4">
                <div className="mb-2 flex items-center justify-between">
                  <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-emerald-900">
                    <ShieldCheck className="h-4 w-4 text-[#0F766E]" />
                    MemoryMesh
                  </span>
                  <span className="rounded-full bg-white px-2 py-0.5 text-[11px] font-medium text-[#0F766E]">
                    {compareResult.memorymesh.leak_count === 0
                      ? "0 stale leaks"
                      : `${compareResult.memorymesh.leak_count} leaks`}
                  </span>
                </div>
                <p className="text-xs leading-relaxed text-[#14171C]">
                  {compareResult.memorymesh.synthesized_answer || "No verified matching beliefs."}
                </p>
                <div className="mt-3 space-y-1.5">
                  {compareResult.memorymesh.claims.slice(0, 3).map((rc) => (
                    <button
                      key={rc.claim.claim_id}
                      type="button"
                      onClick={() => onSelectClaim(rc.claim.claim_id)}
                      className="block w-full rounded-lg bg-white px-2.5 py-1.5 text-left text-xs text-[#14171C] transition hover:bg-emerald-50"
                    >
                      {rc.claim.surface_text ||
                        `${rc.claim.predicate}: ${formatClaimValue(rc.claim.object_value)}`}
                    </button>
                  ))}
                </div>
              </div>

              {/* Naive RAG Side */}
              <div className="rounded-xl border border-red-200 bg-red-50/40 p-4">
                <div className="mb-2 flex items-center justify-between">
                  <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-red-900">
                    <ShieldAlert className="h-4 w-4 text-[#B91C1C]" />
                    Naive Vector RAG
                  </span>
                  <span className="rounded-full bg-white px-2 py-0.5 text-[11px] font-medium text-[#B91C1C]">
                    {compareResult.naive_rag.total_leaks} leaks found
                  </span>
                </div>
                <div className="space-y-1.5">
                  {compareResult.naive_rag.results.slice(0, 4).map((hit, idx) => {
                    const isLeak = hit.is_stale_or_rejected_leak || hit.is_wrong_frame_leak;
                    return (
                      <div
                        key={`${hit.episode_id}_${idx}`}
                        className={`rounded-lg px-2.5 py-1.5 text-xs ${
                          isLeak
                            ? "border border-red-200 bg-white text-red-900"
                            : "bg-white text-[#5B616E]"
                        }`}
                      >
                        {hit.text}
                        {isLeak ? (
                          <span className="ml-2 text-[10px] font-semibold text-[#B91C1C]">
                            (Leaked)
                          </span>
                        ) : null}
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>
          ) : queryResult ? (
            <div className="mt-5 space-y-3 border-t border-[#F1F2F4] pt-5">
              <div className="flex items-center justify-between">
                <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-[#0F766E]">
                  <ShieldCheck className="h-4 w-4" />
                  Verified Answer · {queryResult.leak_count === 0 ? "Zero stale leaks" : `${queryResult.leak_count} leaks`}
                </span>
                <span className="font-mono text-[11px] text-[#8E95A2] tabular-nums">
                  {queryResult.latency_ms.toFixed(0)} ms
                </span>
              </div>
              {queryResult.synthesized_answer ? (
                <p className="rounded-xl bg-[#F7F7F5] p-4 text-sm leading-relaxed text-[#14171C]">
                  {queryResult.synthesized_answer}
                </p>
              ) : null}
              {queryResult.claims.length > 0 ? (
                <div className="space-y-1.5">
                  {queryResult.claims.slice(0, 4).map((rc) => {
                    const st = getStatusMeta(rc.claim.status);
                    return (
                      <button
                        key={rc.claim.claim_id}
                        type="button"
                        onClick={() => onSelectClaim(rc.claim.claim_id)}
                        className="flex w-full items-center justify-between gap-2 rounded-xl border border-[#E5E7EB] px-3 py-2 text-left text-xs transition hover:border-[#1D4ED8]/40"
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
              ) : null}
            </div>
          ) : null}
        </section>

        {/* Clean Memory Ledger Card */}
        <section className="overflow-hidden rounded-2xl border border-[#E5E7EB] bg-white shadow-[0_1px_2px_rgba(16,24,40,0.04)]">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#E5E7EB] px-5 py-3.5">
            <div className="flex flex-wrap items-center gap-1.5">
              <button
                type="button"
                onClick={() => setFeedTab("active")}
                className={`rounded-full px-3 py-1 text-xs font-medium transition ${
                  feedTab === "active"
                    ? "bg-[#14171C] text-white"
                    : "text-[#5B616E] hover:bg-[#F7F7F5] hover:text-[#14171C]"
                }`}
              >
                Active Memories ({activeBeliefs.length})
              </button>
              <button
                type="button"
                onClick={() => setFeedTab("attention")}
                className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-medium transition ${
                  feedTab === "attention"
                    ? "bg-rose-700 text-white"
                    : attentionItems.length > 0
                      ? "bg-rose-50 text-rose-800 hover:bg-rose-100"
                      : "text-[#5B616E] hover:bg-[#F7F7F5]"
                }`}
              >
                {attentionItems.length > 0 ? <AlertTriangle className="h-3 w-3" /> : null}
                Needs Review ({attentionItems.length})
              </button>
              <button
                type="button"
                onClick={() => setFeedTab("blocked")}
                className={`rounded-full px-3 py-1 text-xs font-medium transition ${
                  feedTab === "blocked"
                    ? "bg-[#14171C] text-white"
                    : "text-[#5B616E] hover:bg-[#F7F7F5] hover:text-[#14171C]"
                }`}
              >
                Blocked ({blockedItems.length})
              </button>
              <button
                type="button"
                onClick={() => setFeedTab("timeline")}
                className={`rounded-full px-3 py-1 text-xs font-medium transition ${
                  feedTab === "timeline"
                    ? "bg-[#14171C] text-white"
                    : "text-[#5B616E] hover:bg-[#F7F7F5] hover:text-[#14171C]"
                }`}
              >
                Activity Log ({timelineItems.length})
              </button>
            </div>
          </div>

          {nodes.length === 0 ? (
            <div className="p-10 text-center">
              <p className="text-sm font-medium text-[#14171C]">Your companion memory is empty</p>
              <p className="mx-auto mt-1 max-w-md text-xs leading-relaxed text-[#5B616E]">
                Load the 14-event Founder &amp; Senior Engineer scenario to watch conflicts, dependency cascades, and bi-temporal history live — or teach it an update on the right.
              </p>
              <button
                type="button"
                disabled={busyAction !== null}
                onClick={() => void onLoadAllScenario()}
                className="mt-4 inline-flex items-center gap-1.5 rounded-xl bg-[#14171C] px-4 py-2 text-xs font-medium text-white transition hover:bg-[#272B33] disabled:opacity-40"
              >
                <Play className="h-3.5 w-3.5" />
                Load Companion Demo (14)
              </button>
            </div>
          ) : feedTab === "timeline" ? (
            <div className="max-h-[460px] divide-y divide-[#F1F2F4] overflow-y-auto">
              {timelineItems.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => {
                    if (item.claimId) onSelectClaim(item.claimId);
                  }}
                  className={`flex w-full items-start justify-between gap-3 px-5 py-3.5 text-left transition ${
                    item.claimId && item.claimId === selectedClaimId
                      ? "bg-[#F0F7FF]"
                      : "hover:bg-[#FAFBFD]"
                  }`}
                >
                  <div className="min-w-0 flex-1">
                    <div className="text-sm font-medium text-[#14171C]">{item.text}</div>
                    <div className="mt-1 text-xs text-[#8E95A2]">
                      {item.label} · {item.source}
                    </div>
                  </div>
                  <div className="flex shrink-0 gap-1">
                    {item.actions.map((act, idx) => {
                      const meta = getActionMeta(act);
                      return (
                        <span
                          key={`${item.id}_${idx}`}
                          className={`rounded-full border px-2 py-0.5 text-[10px] font-medium ${meta.badgeClass}`}
                        >
                          {meta.label}
                        </span>
                      );
                    })}
                  </div>
                </button>
              ))}
            </div>
          ) : feedTab === "attention" ? (
            <div className="max-h-[460px] divide-y divide-[#F1F2F4] overflow-y-auto">
              {attentionItems.length === 0 ? (
                <div className="p-8 text-center text-xs text-[#5B616E]">
                  No conflicts or stale dependencies right now.
                </div>
              ) : (
                attentionItems.map((c) => {
                  const st = getStatusMeta(c.status);
                  return (
                    <button
                      key={c.claim_id}
                      type="button"
                      onClick={() => onSelectClaim(c.claim_id)}
                      className={`flex w-full items-center justify-between gap-3 px-5 py-3.5 text-left transition ${
                        c.claim_id === selectedClaimId ? "bg-rose-50/70" : "hover:bg-[#FAFBFD]"
                      }`}
                    >
                      <div className="min-w-0">
                        <div className="text-sm font-medium text-[#14171C]">
                          {c.surface_text || `${c.predicate}: ${formatClaimValue(c.object_value)}`}
                        </div>
                        <div className="mt-1 text-xs text-[#5B616E]">
                          {c.primary_source_id} · {formatContextFrameLabel(c.context_frame.dimensions)}
                        </div>
                      </div>
                      <span className={`shrink-0 rounded-full border px-2.5 py-0.5 text-[11px] font-medium ${st.badgeClass}`}>
                        {st.label}
                      </span>
                    </button>
                  );
                })
              )}
            </div>
          ) : feedTab === "blocked" ? (
            <div className="max-h-[460px] divide-y divide-[#F1F2F4] overflow-y-auto">
              {blockedItems.length === 0 ? (
                <div className="p-8 text-center text-xs text-[#5B616E]">
                  No blocked rumors or prompt injections yet.
                </div>
              ) : (
                blockedItems.map((c) => (
                  <button
                    key={c.claim_id}
                    type="button"
                    onClick={() => onSelectClaim(c.claim_id)}
                    className={`flex w-full items-center justify-between gap-3 px-5 py-3.5 text-left transition ${
                      c.claim_id === selectedClaimId ? "bg-red-50/60" : "hover:bg-[#FAFBFD]"
                    }`}
                  >
                    <div className="min-w-0">
                      <div className="text-sm font-medium text-[#14171C]">
                        {c.surface_text || `${c.predicate}: ${formatClaimValue(c.object_value)}`}
                      </div>
                      <div className="mt-1 text-xs text-[#5B616E]">
                        Blocked from {c.primary_source_id}
                      </div>
                    </div>
                    <span className="shrink-0 rounded-full border border-red-200 bg-red-50 px-2.5 py-0.5 text-[11px] font-medium text-red-700">
                      Blocked
                    </span>
                  </button>
                ))
              )}
            </div>
          ) : (
            <div className="max-h-[460px] divide-y divide-[#F1F2F4] overflow-y-auto">
              {activeBeliefs.map((node) => {
                const st = getStatusMeta(node.status);
                const conf = Math.round(node.projected_probability * 100);
                return (
                  <button
                    key={node.claim_id}
                    type="button"
                    onClick={() => onSelectClaim(node.claim_id)}
                    className={`flex w-full items-center justify-between gap-3 px-5 py-3.5 text-left transition ${
                      node.claim_id === selectedClaimId ? "bg-[#F0F7FF]" : "hover:bg-[#FAFBFD]"
                    }`}
                  >
                    <div className="min-w-0 flex-1">
                      <div className="flex items-center gap-2">
                        <span className={`h-2 w-2 shrink-0 rounded-full ${st.dotClass}`} />
                        <span className="truncate text-sm font-medium text-[#14171C]">
                          {node.surface_text ||
                            `${node.predicate.replace(/_/g, " ")}: ${formatClaimValue(node.object_value)}`}
                        </span>
                      </div>
                      <div className="mt-1 pl-4 text-xs text-[#8E95A2]">
                        {node.primary_source_id} · {formatContextFrameLabel(node.context_frame)} · Valid since{" "}
                        {node.t_valid_start.slice(0, 10)}
                      </div>
                    </div>
                    <span className="shrink-0 font-mono text-xs text-[#5B616E] tabular-nums">
                      {conf}%
                    </span>
                  </button>
                );
              })}
            </div>
          )}
        </section>
      </div>

      {/* RIGHT COLUMN (5 cols): Teach Companion + Belief Inspector */}
      <div className="space-y-6 lg:col-span-5">
        <section className="rounded-2xl border border-[#E5E7EB] bg-white p-5 shadow-[0_1px_2px_rgba(16,24,40,0.04)]">
          <div className="mb-3 flex items-center justify-between">
            <h2 className="text-sm font-semibold text-[#14171C]">Teach or test your companion</h2>
            <button
              type="button"
              onClick={() => setShowObsOptions((p) => !p)}
              className="text-xs font-medium text-[#5B616E] hover:text-[#14171C]"
            >
              {showObsOptions ? "Hide options" : "Source & scope"}
            </button>
          </div>

          <form onSubmit={handleSubmitObservation} className="space-y-2.5">
            <textarea
              rows={2}
              value={obsPayload}
              onChange={(e) => setObsPayload(e.target.value)}
              placeholder='Tell it a new fact or test a suspicious command (e.g., "API Gateway prod rate limit updated to 180 1/s")'
              className="w-full resize-none rounded-xl border border-[#E5E7EB] bg-white px-3 py-2 text-sm text-[#14171C] placeholder:text-[#8E95A2] outline-none transition focus:border-[#1D4ED8]"
            />

            {showObsOptions ? (
              <div className="grid grid-cols-2 gap-2">
                <input
                  type="text"
                  value={obsSource}
                  onChange={(e) => setObsSource(e.target.value)}
                  placeholder="Source ID"
                  aria-label="Source ID"
                  className="rounded-lg border border-[#E5E7EB] bg-[#FAFBFD] px-2.5 py-1.5 text-xs text-[#14171C] outline-none focus:border-[#1D4ED8]"
                />
                <select
                  value={obsTier}
                  onChange={(e) => setObsTier(e.target.value as AuthorityTier)}
                  aria-label="Authority Tier"
                  className="rounded-lg border border-[#E5E7EB] bg-[#FAFBFD] px-2.5 py-1.5 text-xs text-[#14171C] outline-none focus:border-[#1D4ED8]"
                >
                  <option value="T1_SYSTEM_OF_RECORD">T1 · System of Record</option>
                  <option value="T2_OWNER_OR_EXEC">T2 · Founder / Owner</option>
                  <option value="T3_TEAM_OR_CHAT">T3 · Team Chat</option>
                  <option value="T4_UNVERIFIED_EXTERNAL">T4 · External / Rumor</option>
                </select>
                <input
                  type="text"
                  value={obsFrame}
                  onChange={(e) => setObsFrame(e.target.value)}
                  placeholder="Context (env=prod)"
                  aria-label="Context frame dimensions"
                  className="rounded-lg border border-[#E5E7EB] bg-[#FAFBFD] px-2.5 py-1.5 font-mono text-xs text-[#14171C] outline-none focus:border-[#1D4ED8]"
                />
                <input
                  type="text"
                  value={obsDate}
                  onChange={(e) => setObsDate(e.target.value)}
                  placeholder="Date ISO (optional)"
                  aria-label="Reference timestamp"
                  className="rounded-lg border border-[#E5E7EB] bg-[#FAFBFD] px-2.5 py-1.5 font-mono text-xs text-[#14171C] outline-none focus:border-[#1D4ED8]"
                />
              </div>
            ) : null}

            <button
              type="submit"
              disabled={busyAction !== null || !obsPayload.trim()}
              className="inline-flex w-full items-center justify-center gap-1.5 rounded-xl bg-[#14171C] px-4 py-2 text-xs font-medium text-white transition hover:bg-[#272B33] disabled:bg-[#F1F2F4] disabled:text-[#8E95A2]"
            >
              <Send className="h-3.5 w-3.5" />
              {busyAction === "ingest" ? "Processing..." : "Ingest Observation"}
            </button>
          </form>
        </section>

        <DecisionInspector
          history={claimHistory}
          loading={historyLoading}
          conflicts={conflicts}
          busyAction={busyAction}
          onRetractClaim={onRetractClaim}
          onResolveConflict={onResolveConflict}
          onSelectClaim={onSelectClaim}
        />
      </div>
    </div>
  );
}
