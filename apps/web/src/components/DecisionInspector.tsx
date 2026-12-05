"use client";

import React, { useMemo, useState } from "react";
import {
  ChevronDown,
  ChevronUp,
  FileCode2,
  Gavel,
  History,
  Lock,
  ShieldCheck,
  Trash2,
} from "lucide-react";
import {
  extractDominanceWaterfall,
  formatClaimValue,
  formatContextFrameLabel,
  formatPatchOperations,
  getActionMeta,
  getStatusMeta,
} from "@/lib/epistemic";
import type {
  ClaimHistoryResponse,
  ConflictsResponse,
  Opinion,
} from "@/lib/types";
import { TernarySimplexPlot } from "./TernarySimplexPlot";

interface DecisionInspectorProps {
  history: ClaimHistoryResponse | null;
  loading: boolean;
  conflicts: ConflictsResponse | null;
  busyAction: string | null;
  onRetractClaim: (claimId: string, reason: string) => Promise<void>;
  onResolveConflict: (
    claimId: string,
    winnerClaimId: string,
    rationale: string,
  ) => Promise<void>;
  onSelectClaim: (claimId: string) => void;
}

export function DecisionInspector({
  history,
  loading,
  conflicts,
  busyAction,
  onRetractClaim,
  onResolveConflict,
  onSelectClaim,
}: DecisionInspectorProps) {
  const [retractReason, setRetractReason] = useState("Superseded by operator review");
  const [resolveRationale, setResolveRationale] = useState("Confirmed authoritative specification");
  const [showSimplex, setShowSimplex] = useState(false);
  const [showTechnicalProof, setShowTechnicalProof] = useState(false);

  const claim = history?.claim ?? null;
  const primaryDecision = useMemo(() => {
    if (!history || history.decisions.length === 0) return null;
    if (claim?.decision_id) {
      const exact = history.decisions.find((d) => d.decision_id === claim.decision_id);
      if (exact) return exact;
    }
    return history.decisions[history.decisions.length - 1];
  }, [history, claim?.decision_id]);

  const waterfall = useMemo(
    () => extractDominanceWaterfall(primaryDecision),
    [primaryDecision],
  );

  const incumbentOpinion: Opinion | null = useMemo(() => {
    const aged = primaryDecision?.scorecard?.incumbent_breakdown?.aged_opinion;
    if (!aged) return null;
    return {
      b: aged.b,
      d: aged.d,
      u: aged.u,
      a: aged.a,
      projected_probability: aged.p,
    };
  }, [primaryDecision]);

  const patches = useMemo(() => {
    const fromDecision = formatPatchOperations(primaryDecision?.json_patch);
    if (fromDecision.length > 0) return fromDecision;
    return formatPatchOperations(claim?.json_patch_from);
  }, [primaryDecision?.json_patch, claim?.json_patch_from]);

  const disputedCluster = useMemo(() => {
    if (!claim || !conflicts) return null;
    return (
      conflicts.disputed_clusters.find((cl) =>
        cl.claims.some((c) => c.claim_id === claim.claim_id),
      ) ?? null
    );
  }, [claim, conflicts]);

  const statusMeta = claim ? getStatusMeta(claim.status) : null;
  const actionMeta = primaryDecision ? getActionMeta(primaryDecision.action) : null;
  const cert = history?.proof_certificate ?? null;

  if (loading) {
    return (
      <div className="rounded-2xl border border-[#E5E7EB] bg-white p-6 text-center text-sm text-[#5B616E]">
        Loading belief details...
      </div>
    );
  }

  if (!claim || !statusMeta) {
    return (
      <div className="rounded-2xl border border-[#E5E7EB] bg-white p-6 text-center">
        <p className="text-sm font-medium text-[#14171C]">Inspect any memory</p>
        <p className="mt-1 text-xs leading-relaxed text-[#5B616E]">
          Click any item on the left to see its source authority, confidence breakdown, revision history, and conflict controls.
        </p>
      </div>
    );
  }

  const confidencePct = Math.round(
    (claim.opinion.projected_probability ?? claim.opinion.b + claim.opinion.a * claim.opinion.u) *
      100,
  );

  return (
    <div className="space-y-4">
      {/* Main Selected Belief Card */}
      <div className="rounded-2xl border border-[#E5E7EB] bg-white p-5 shadow-[0_1px_2px_rgba(16,24,40,0.04)]">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <span
            className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium ${statusMeta.badgeClass}`}
          >
            <span className={`h-1.5 w-1.5 rounded-full ${statusMeta.dotClass}`} />
            {statusMeta.label}
          </span>
          <div className="flex items-center gap-2 text-xs text-[#5B616E]">
            {actionMeta ? (
              <span className={`rounded-full border px-2 py-0.5 text-[11px] font-medium ${actionMeta.badgeClass}`}>
                {actionMeta.label}
              </span>
            ) : null}
            <span className="font-mono font-medium text-[#14171C] tabular-nums">
              {confidencePct}% trusted
            </span>
          </div>
        </div>

        <h3 className="text-base font-semibold leading-snug text-[#14171C]">
          {claim.surface_text || `${claim.predicate.replace(/_/g, " ")}: ${formatClaimValue(claim.object_value)}`}
        </h3>

        <dl className="mt-4 grid grid-cols-2 gap-x-4 gap-y-2.5 border-t border-[#F1F2F4] pt-3.5 text-xs">
          <div>
            <dt className="text-[#8E95A2]">Source</dt>
            <dd className="mt-0.5 font-medium text-[#14171C]">
              {claim.primary_source_id} ({claim.authority_tier.split("_")[0]})
            </dd>
          </div>
          <div>
            <dt className="text-[#8E95A2]">Context Scope</dt>
            <dd className="mt-0.5 font-medium text-[#14171C]">
              {formatContextFrameLabel(claim.context_frame.dimensions)}
            </dd>
          </div>
          <div>
            <dt className="text-[#8E95A2]">Valid in World</dt>
            <dd className="mt-0.5 font-mono text-[11px] text-[#5B616E]">
              {claim.t_valid_start.slice(0, 10)} → {claim.t_valid_end ? claim.t_valid_end.slice(0, 10) : "Present"}
            </dd>
          </div>
          <div>
            <dt className="text-[#8E95A2]">Known by AI</dt>
            <dd className="mt-0.5 font-mono text-[11px] text-[#5B616E]">
              {claim.t_tx_start.slice(0, 10)} → {claim.t_tx_end ? claim.t_tx_end.slice(0, 10) : "Active"}
            </dd>
          </div>
        </dl>

        {/* Conflict Resolution Prompt — only shown when DISPUTED */}
        {disputedCluster && disputedCluster.claims.length > 1 ? (
          <div className="mt-4 space-y-2.5 rounded-xl border border-rose-200 bg-rose-50/70 p-3.5">
            <div className="flex items-center gap-1.5 text-xs font-semibold text-rose-900">
              <Gavel className="h-3.5 w-3.5 text-rose-700" />
              Conflict Detected — Choose the Authoritative Fact
            </div>
            <input
              type="text"
              value={resolveRationale}
              onChange={(e) => setResolveRationale(e.target.value)}
              placeholder="Reason for resolution..."
              className="w-full rounded-lg border border-rose-200 bg-white px-2.5 py-1.5 text-xs text-[#14171C] outline-none focus:border-[#BE123C]"
            />
            <div className="space-y-1.5">
              {disputedCluster.claims.map((cand) => (
                <button
                  key={cand.claim_id}
                  type="button"
                  disabled={busyAction !== null}
                  onClick={() =>
                    void onResolveConflict(
                      cand.claim_id,
                      cand.claim_id,
                      resolveRationale || "Operator resolution",
                    )
                  }
                  className="flex w-full items-center justify-between rounded-lg border border-rose-200 bg-white px-3 py-2 text-left text-xs font-medium text-[#14171C] transition hover:border-rose-400 hover:bg-rose-50 disabled:opacity-40"
                >
                  <span className="truncate">
                    Accept <strong>{formatClaimValue(cand.object_value)}</strong> ({cand.primary_source_id})
                  </span>
                  <span className="ml-2 shrink-0 text-[11px] font-semibold text-rose-700">
                    Confirm
                  </span>
                </button>
              ))}
            </div>
          </div>
        ) : null}

        {/* Why This Was Chosen (Decision Reasoning) */}
        {primaryDecision ? (
          <div className="mt-4 border-t border-[#F1F2F4] pt-4">
            <div className="mb-2 flex items-center justify-between">
              <span className="text-xs font-semibold text-[#14171C]">Why MemoryMesh decided this</span>
              <button
                type="button"
                onClick={() => setShowSimplex((prev) => !prev)}
                className="text-xs font-medium text-[#1D4ED8] hover:underline"
              >
                {showSimplex ? "Hide trust triangle" : "View trust triangle"}
              </button>
            </div>

            {primaryDecision.rationale ? (
              <p className="mb-3 text-xs leading-relaxed text-[#5B616E]">
                {primaryDecision.rationale}
              </p>
            ) : null}

            <div className="space-y-2">
              {waterfall.terms.map((term) => {
                const maxVal = Math.max(0.5, term.challenger, term.incumbent);
                const chPct = Math.min(100, (term.challenger / maxVal) * 100);
                return (
                  <div key={term.key} className="grid grid-cols-12 items-center gap-2 text-xs">
                    <span className="col-span-4 truncate text-[#5B616E]">{term.label}</span>
                    <div className="col-span-6 h-1.5 overflow-hidden rounded-full bg-[#F1F2F4]">
                      <div
                        className="h-full rounded-full bg-[#0F766E] transition-all"
                        style={{ width: `${chPct}%` }}
                      />
                    </div>
                    <span className="col-span-2 text-right font-mono text-[11px] text-[#14171C] tabular-nums">
                      {term.challenger.toFixed(2)}
                    </span>
                  </div>
                );
              })}
            </div>

            {showSimplex ? (
              <div className="mt-3.5">
                <TernarySimplexPlot opinion={claim.opinion} incumbentOpinion={incumbentOpinion} />
              </div>
            ) : null}
          </div>
        ) : null}

        {/* Patch Diff if partial update */}
        {patches.length > 0 ? (
          <div className="mt-4 border-t border-[#F1F2F4] pt-3.5">
            <div className="mb-2 flex items-center gap-1.5 text-xs font-semibold text-[#14171C]">
              <FileCode2 className="h-3.5 w-3.5 text-[#1D4ED8]" />
              Updated Fields
            </div>
            <div className="space-y-1.5 font-mono text-xs">
              {patches.map((op, i) => (
                <div
                  key={i}
                  className="flex items-center justify-between rounded-lg bg-[#F7F7F5] px-2.5 py-1.5 text-[11px]"
                >
                  <span className="text-[#5B616E]">{op.path}</span>
                  <span className="font-medium text-[#14171C]">→ {op.valueText}</span>
                </div>
              ))}
            </div>
          </div>
        ) : null}

        {/* Collapsible Technical Proof & Revision History */}
        <div className="mt-4 border-t border-[#F1F2F4] pt-3.5">
          <button
            type="button"
            onClick={() => setShowTechnicalProof((prev) => !prev)}
            className="flex w-full items-center justify-between text-xs font-medium text-[#5B616E] hover:text-[#14171C]"
          >
            <span className="inline-flex items-center gap-1.5">
              <ShieldCheck className="h-3.5 w-3.5 text-[#0F766E]" />
              Proof Certificate &amp; Revision History ({history?.revisions.length ?? 1})
            </span>
            {showTechnicalProof ? (
              <ChevronUp className="h-3.5 w-3.5" />
            ) : (
              <ChevronDown className="h-3.5 w-3.5" />
            )}
          </button>

          {showTechnicalProof ? (
            <div className="mt-3 space-y-3">
              {cert ? (
                <div className="grid grid-cols-3 gap-2 text-center text-[11px]">
                  <div className="rounded-lg bg-[#F7F7F5] px-2 py-1.5">
                    <div className="text-[#8E95A2]">Time Check</div>
                    <div className="font-semibold text-[#0F766E]">
                      {cert.temporal_constraints_ok ? "Passed" : "Failed"}
                    </div>
                  </div>
                  <div className="rounded-lg bg-[#F7F7F5] px-2 py-1.5">
                    <div className="text-[#8E95A2]">Context Check</div>
                    <div className="font-semibold text-[#0F766E]">
                      {cert.context_constraints_ok ? "Passed" : "Failed"}
                    </div>
                  </div>
                  <div className="rounded-lg bg-[#F7F7F5] px-2 py-1.5">
                    <div className="text-[#8E95A2]">Source Auth</div>
                    <div className="font-semibold text-[#0F766E]">
                      {cert.source_authorized ? "Verified" : "Untrusted"}
                    </div>
                  </div>
                </div>
              ) : null}

              {history && history.revisions.length > 1 ? (
                <div className="space-y-1.5">
                  <div className="flex items-center gap-1 text-[11px] font-medium text-[#5B616E]">
                    <History className="h-3 w-3" />
                    Revisions
                  </div>
                  {history.revisions.map((rev) => {
                    const m = getStatusMeta(rev.status);
                    return (
                      <button
                        key={rev.claim_id}
                        type="button"
                        onClick={() => onSelectClaim(rev.claim_id)}
                        className={`flex w-full items-center justify-between rounded-lg border px-2.5 py-1.5 text-left text-xs transition ${
                          rev.claim_id === claim.claim_id
                            ? "border-[#1D4ED8]/40 bg-blue-50/50"
                            : "border-[#E5E7EB] bg-white hover:bg-[#F7F7F5]"
                        }`}
                      >
                        <span className="truncate font-medium text-[#14171C]">
                          v{rev.rev}: {formatClaimValue(rev.object_value)}
                        </span>
                        <span className={`shrink-0 rounded-full border px-2 py-0.5 text-[10px] font-medium ${m.badgeClass}`}>
                          {m.shortLabel}
                        </span>
                      </button>
                    );
                  })}
                </div>
              ) : null}

              {/* Retract Action */}
              <div className="space-y-2 border-t border-[#F1F2F4] pt-2.5">
                <input
                  type="text"
                  value={retractReason}
                  onChange={(e) => setRetractReason(e.target.value)}
                  aria-label="Retraction reason"
                  className="w-full rounded-lg border border-[#E5E7EB] bg-white px-2.5 py-1.5 text-xs text-[#14171C] outline-none focus:border-[#1D4ED8]"
                />
                <button
                  type="button"
                  disabled={busyAction !== null || claim.status === "REJECTED"}
                  onClick={() =>
                    void onRetractClaim(
                      claim.claim_id,
                      retractReason.trim() || "operator_retraction",
                    )
                  }
                  className="inline-flex w-full items-center justify-center gap-1.5 rounded-lg border border-orange-200 bg-orange-50 px-3 py-1.5 text-xs font-medium text-orange-800 transition hover:bg-orange-100 disabled:opacity-40"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                  Retract Claim &amp; Restore Previous
                </button>
              </div>
            </div>
          ) : (
            <div className="mt-2 flex items-center gap-1.5 text-[11px] text-[#8E95A2]">
              <Lock className="h-3 w-3" />
              SHA-256 signed &amp; immutable · click above to inspect certificate or retract
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
