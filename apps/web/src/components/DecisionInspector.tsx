"use client";

import React, { useMemo, useState } from "react";
import {
  ChevronDown,
  ChevronUp,
  Gavel,
  History,
  ShieldCheck,
  Trash2,
} from "lucide-react";
import {
  extractDominanceWaterfall,
  formatClaimValue,
  formatContextFrameLabel,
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

function friendlySourceTier(tier: string): string {
  if (tier.startsWith("T1")) return "System Record";
  if (tier.startsWith("T2")) return "Founder / Owner";
  if (tier.startsWith("T3")) return "Team Chat";
  return "External / Unverified";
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
  const [retractReason, setRetractReason] = useState("Removed after operator review");
  const [resolveRationale, setResolveRationale] = useState("Confirmed authoritative rule");
  const [showMore, setShowMore] = useState(false);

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

  const disputedCluster = useMemo(() => {
    if (!claim || !conflicts) return null;
    return (
      conflicts.disputed_clusters.find((cl) =>
        cl.claims.some((c) => c.claim_id === claim.claim_id),
      ) ?? null
    );
  }, [claim, conflicts]);

  const allDisputedClusters = conflicts?.disputed_clusters ?? [];
  const statusMeta = claim ? getStatusMeta(claim.status) : null;
  const actionMeta = primaryDecision ? getActionMeta(primaryDecision.action) : null;

  if (loading) {
    return (
      <div className="p-4 text-center text-xs text-[var(--ink-secondary)]">
        Loading details...
      </div>
    );
  }

  if (!claim || !statusMeta) {
    return (
      <div className="p-4 text-center text-xs text-[var(--ink-secondary)]">
        Click any node in the graph above or start the conversation on the left to inspect trust, sources, and history.
      </div>
    );
  }

  const confidencePct = Math.round(
    (claim.opinion.projected_probability ?? claim.opinion.b + claim.opinion.a * claim.opinion.u) *
      100,
  );

  const activeCluster = disputedCluster ?? (allDisputedClusters[0] ?? null);

  return (
    <div className="space-y-3">
      {/* Unresolved Conflict Action Box */}
      {activeCluster && activeCluster.claims.length > 1 ? (
        <div className="space-y-2 rounded-xl border border-rose-300/60 bg-rose-500/10 p-3">
          <div className="flex items-center gap-1.5 text-xs font-semibold text-rose-700 dark:text-rose-300">
            <Gavel className="h-3.5 w-3.5" />
            Conflict Waiting for Your Choice
          </div>
          <div className="grid gap-1.5 sm:grid-cols-2">
            {activeCluster.claims.map((cand) => (
              <button
                key={cand.claim_id}
                type="button"
                disabled={busyAction !== null}
                onClick={() =>
                  void onResolveConflict(
                    cand.claim_id,
                    cand.claim_id,
                    resolveRationale || "Operator choice",
                  )
                }
                className="flex items-center justify-between rounded-lg border border-rose-300/60 bg-[var(--bg-surface)] px-2.5 py-1.5 text-left text-xs font-medium text-[var(--ink-primary)] transition hover:border-rose-500 disabled:opacity-40"
              >
                <span className="truncate">
                  Accept <strong>{formatClaimValue(cand.object_value)}</strong> ({cand.primary_source_id})
                </span>
                <span className="ml-2 shrink-0 text-[11px] font-semibold text-rose-600 dark:text-rose-300">
                  Choose
                </span>
              </button>
            ))}
          </div>
          <input
            type="text"
            value={resolveRationale}
            onChange={(e) => setResolveRationale(e.target.value)}
            placeholder="Reason..."
            className="w-full rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1 text-[11px] text-[var(--ink-primary)] outline-none focus:border-rose-500"
          />
        </div>
      ) : null}

      {/* Main Selected Belief Summary */}
      <div className="space-y-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-1.5">
            <span
              className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-medium ${statusMeta.badgeClass}`}
            >
              <span className={`h-1.5 w-1.5 rounded-full ${statusMeta.dotClass}`} />
              {statusMeta.label}
            </span>
            {actionMeta ? (
              <span className={`rounded-full border px-2 py-0.5 text-[11px] font-medium ${actionMeta.badgeClass}`}>
                {actionMeta.label}
              </span>
            ) : null}
          </div>
          <span className="font-mono text-xs font-semibold text-[var(--truth-emerald)] tabular-nums">
            {confidencePct}% trusted
          </span>
        </div>

        <p className="text-sm font-medium leading-snug text-[var(--ink-primary)]">
          {claim.surface_text ||
            `${claim.predicate.replace(/_/g, " ")}: ${formatClaimValue(claim.object_value)}`}
        </p>

        <div className="flex flex-wrap gap-x-4 gap-y-1 text-[11px] text-[var(--ink-secondary)]">
          <span>
            <strong className="font-medium text-[var(--ink-primary)]">From:</strong>{" "}
            {claim.primary_source_id} ({friendlySourceTier(claim.authority_tier)})
          </span>
          <span>
            <strong className="font-medium text-[var(--ink-primary)]">Context:</strong>{" "}
            {formatContextFrameLabel(claim.context_frame.dimensions)}
          </span>
          <span>
            <strong className="font-medium text-[var(--ink-primary)]">Valid:</strong>{" "}
            {claim.t_valid_start.slice(0, 10)} → {claim.t_valid_end ? claim.t_valid_end.slice(0, 10) : "Now"}
          </span>
        </div>

        {primaryDecision?.rationale ? (
          <p className="rounded-lg bg-[var(--bg-subtle)] px-3 py-2 text-xs text-[var(--ink-secondary)]">
            {primaryDecision.rationale}
          </p>
        ) : null}

        {/* Progressive Disclosure for Trust Bars, Triangle, Revisions & Retract */}
        <button
          type="button"
          onClick={() => setShowMore((p) => !p)}
          className="flex w-full items-center justify-between border-t border-[var(--border-hairline)] pt-2 text-xs font-medium text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
        >
          <span className="inline-flex items-center gap-1.5">
            <ShieldCheck className="h-3.5 w-3.5 text-[var(--truth-emerald)]" />
            Trust Breakdown, Revisions ({history?.revisions.length ?? 1}) &amp; Retract
          </span>
          {showMore ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
        </button>

        {showMore ? (
          <div className="space-y-3 pt-1">
            {primaryDecision ? (
              <div className="space-y-1.5">
                {waterfall.terms.map((term) => {
                  const maxVal = Math.max(0.5, term.challenger, term.incumbent);
                  const chPct = Math.min(100, (term.challenger / maxVal) * 100);
                  return (
                    <div key={term.key} className="grid grid-cols-12 items-center gap-2 text-[11px]">
                      <span className="col-span-4 truncate text-[var(--ink-secondary)]">
                        {term.label}
                      </span>
                      <div className="col-span-6 h-1.5 overflow-hidden rounded-full bg-[var(--bg-subtle)]">
                        <div
                          className="h-full rounded-full bg-[var(--truth-emerald)]"
                          style={{ width: `${chPct}%` }}
                        />
                      </div>
                      <span className="col-span-2 text-right font-mono text-[10px] text-[var(--ink-primary)] tabular-nums">
                        {term.challenger.toFixed(2)}
                      </span>
                    </div>
                  );
                })}
              </div>
            ) : null}

            <TernarySimplexPlot opinion={claim.opinion} incumbentOpinion={incumbentOpinion} />

            {history && history.revisions.length > 1 ? (
              <div className="space-y-1">
                <div className="flex items-center gap-1 text-[11px] font-medium text-[var(--ink-secondary)]">
                  <History className="h-3 w-3" />
                  Previous Versions
                </div>
                {history.revisions.map((rev) => {
                  const m = getStatusMeta(rev.status);
                  return (
                    <button
                      key={rev.claim_id}
                      type="button"
                      onClick={() => onSelectClaim(rev.claim_id)}
                      className={`flex w-full items-center justify-between rounded-lg border px-2.5 py-1 text-left text-[11px] transition ${
                        rev.claim_id === claim.claim_id
                          ? "border-[var(--accent-primary)]/50 bg-blue-500/10"
                          : "border-[var(--border-hairline)] bg-[var(--bg-surface)]"
                      }`}
                    >
                      <span className="truncate font-medium text-[var(--ink-primary)]">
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

            <div className="flex gap-2 border-t border-[var(--border-hairline)] pt-2">
              <input
                type="text"
                value={retractReason}
                onChange={(e) => setRetractReason(e.target.value)}
                aria-label="Retraction reason"
                className="flex-1 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1 text-xs text-[var(--ink-primary)] outline-none"
              />
              <button
                type="button"
                disabled={busyAction !== null || claim.status === "REJECTED"}
                onClick={() =>
                  void onRetractClaim(claim.claim_id, retractReason.trim() || "operator_retraction")
                }
                className="inline-flex items-center gap-1 rounded-lg border border-orange-300/60 bg-orange-500/10 px-2.5 py-1 text-xs font-medium text-orange-700 dark:text-orange-300 disabled:opacity-40"
              >
                <Trash2 className="h-3 w-3" />
                Retract
              </button>
            </div>
          </div>
        ) : null}
      </div>
    </div>
  );
}
