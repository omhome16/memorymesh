"use client";

import React, { useMemo, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  FileCode2,
  Gavel,
  Lock,
  RotateCcw,
  ShieldAlert,
  ShieldCheck,
  Trash2,
} from "lucide-react";
import {
  extractDominanceWaterfall,
  formatPatchOperations,
  getActionMeta,
  getStatusMeta,
} from "@/lib/epistemic";
import type {
  AuditVerifyResponse,
  ClaimHistoryResponse,
  ConflictsResponse,
  Opinion,
} from "@/lib/types";
import { TernarySimplexPlot } from "./TernarySimplexPlot";

interface DecisionInspectorProps {
  history: ClaimHistoryResponse | null;
  loading: boolean;
  conflicts: ConflictsResponse | null;
  auditStatus: AuditVerifyResponse | null;
  busyAction: string | null;
  onRetractClaim: (claimId: string, reason: string) => Promise<void>;
  onResolveConflict: (
    claimId: string,
    winnerClaimId: string,
    rationale: string,
  ) => Promise<void>;
  onVerifyAudit: () => Promise<void>;
  onSimulateTamper: () => Promise<void>;
  onRestoreTamper: () => Promise<void>;
  onSelectClaim: (claimId: string) => void;
}

export function DecisionInspector({
  history,
  loading,
  conflicts,
  auditStatus,
  busyAction,
  onRetractClaim,
  onResolveConflict,
  onVerifyAudit,
  onSimulateTamper,
  onRestoreTamper,
  onSelectClaim,
}: DecisionInspectorProps) {
  const [retractReason, setRetractReason] = useState("operator_retracted_evidence");
  const [resolveRationale, setResolveRationale] = useState("Verified authoritative specification");
  const [showCertJson, setShowCertJson] = useState(false);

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

  return (
    <div className="flex h-full flex-col gap-3">
      {/* Cryptographic Provenance Ledger Controls */}
      <div
        className={`rounded-xl border p-3 ${
          auditStatus && !auditStatus.valid
            ? "border-red-500/60 bg-red-950/25"
            : "border-slate-800/90 bg-[#0b1220]"
        }`}
      >
        <div className="mb-2 flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5">
            {auditStatus?.valid === false ? (
              <ShieldAlert className="h-4 w-4 text-red-400" />
            ) : (
              <ShieldCheck className="h-4 w-4 text-emerald-400" />
            )}
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-200">
              SHA-256 Audit Ledger
            </span>
          </div>
          {auditStatus ? (
            <span
              className={`rounded-full border px-2 py-0.5 font-mono text-[10px] font-semibold ${
                auditStatus.valid
                  ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-300"
                  : "border-red-500/50 bg-red-500/20 text-red-200"
              }`}
            >
              {auditStatus.valid
                ? `VALID (${auditStatus.block_count} blocks)`
                : `TAMPER @ #${auditStatus.first_invalid_index ?? "?"}`}
            </span>
          ) : null}
        </div>

        <div className="grid grid-cols-2 gap-1.5">
          <button
            type="button"
            disabled={busyAction !== null}
            onClick={() => void onVerifyAudit()}
            className="inline-flex items-center justify-center gap-1 rounded-lg border border-emerald-500/40 bg-emerald-500/15 px-2 py-1.5 text-[11px] font-semibold text-emerald-200 transition hover:bg-emerald-500/25 disabled:opacity-40"
          >
            <CheckCircle2 className="h-3.5 w-3.5" />
            Verify Chain
          </button>

          {auditStatus?.tamper_active ? (
            <button
              type="button"
              disabled={busyAction !== null}
              onClick={() => void onRestoreTamper()}
              className="inline-flex items-center justify-center gap-1 rounded-lg border border-amber-500/45 bg-amber-500/20 px-2 py-1.5 text-[11px] font-semibold text-amber-200 transition hover:bg-amber-500/30 disabled:opacity-40"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              Restore Tamper
            </button>
          ) : (
            <button
              type="button"
              disabled={busyAction !== null}
              onClick={() => void onSimulateTamper()}
              className="inline-flex items-center justify-center gap-1 rounded-lg border border-rose-500/45 bg-rose-500/15 px-2 py-1.5 text-[11px] font-semibold text-rose-200 transition hover:bg-rose-500/25 disabled:opacity-40"
            >
              <AlertTriangle className="h-3.5 w-3.5" />
              Simulate Tamper
            </button>
          )}
        </div>

        {auditStatus?.root_hash ? (
          <div className="mt-2 truncate font-mono text-[10px] text-slate-400">
            root: {auditStatus.root_hash}
          </div>
        ) : null}
      </div>

      {/* Claim & Decision Detail Scroll Body */}
      <div className="min-h-0 flex-1 space-y-3 overflow-y-auto pr-1">
        {loading ? (
          <div className="rounded-xl border border-slate-800 bg-[#0b1220] p-6 text-center text-xs text-slate-400">
            Loading claim proof &amp; history...
          </div>
        ) : !claim || !statusMeta ? (
          <div className="rounded-xl border border-dashed border-slate-800 bg-[#0b1220]/60 p-6 text-center text-xs text-slate-400">
            Select any claim node in the Epistemic Graph, Blast-Radius DAG, or Episode Stream to
            inspect its Subjective Logic simplex, 5-term Dominance Score waterfall, RFC-6902 patch,
            and Proof Certificate.
          </div>
        ) : (
          <>
            {/* Selected Claim Header */}
            <div className="rounded-xl border border-slate-800/90 bg-[#0b1220] p-3">
              <div className="mb-1.5 flex flex-wrap items-center justify-between gap-1.5">
                <span className={`rounded border px-2 py-0.5 font-mono text-[10px] font-semibold ${statusMeta.badgeClass}`}>
                  {statusMeta.label}
                </span>
                <div className="flex items-center gap-1.5">
                  {actionMeta ? (
                    <span className={`rounded border px-2 py-0.5 font-mono text-[10px] font-semibold ${actionMeta.badgeClass}`}>
                      {actionMeta.label}
                    </span>
                  ) : null}
                  <span className="rounded border border-slate-700 bg-slate-900 px-1.5 py-0.5 font-mono text-[10px] text-slate-300">
                    JTMS:{claim.jtms_label}
                  </span>
                </div>
              </div>

              <div className="mb-1 text-xs font-semibold leading-snug text-slate-100">
                {claim.surface_text || `${claim.predicate} = ${String(claim.object_value)}`}
              </div>

              <div className="mb-2 flex flex-wrap gap-1 font-mono text-[10px] text-slate-400">
                <span>{claim.claim_id}</span>
                <span>· rev {claim.rev}</span>
                <span>· {claim.authority_tier.split("_")[0]}</span>
                <span>· {claim.primary_source_id}</span>
              </div>

              {Object.keys(claim.context_frame.dimensions ?? {}).length > 0 ? (
                <div className="mb-2 flex flex-wrap gap-1">
                  {Object.entries(claim.context_frame.dimensions).map(([k, v]) => (
                    <span
                      key={k}
                      className="rounded border border-violet-500/35 bg-violet-500/10 px-1.5 py-0.5 font-mono text-[10px] text-violet-200"
                    >
                      {k}={v}
                    </span>
                  ))}
                </div>
              ) : null}

              <div className="grid grid-cols-2 gap-1.5 rounded-lg border border-slate-800 bg-[#070b12] p-2 font-mono text-[10px] text-slate-400 tabular-nums">
                <div>
                  <div className="text-[9px] uppercase text-slate-500">Valid Window</div>
                  <div className="truncate text-slate-200">{claim.t_valid_start.slice(0, 16)}</div>
                  <div className="truncate text-slate-400">
                    → {claim.t_valid_end ? claim.t_valid_end.slice(0, 16) : "∞"}
                  </div>
                </div>
                <div>
                  <div className="text-[9px] uppercase text-slate-500">Tx Knowledge Window</div>
                  <div className="truncate text-slate-200">{claim.t_tx_start.slice(0, 16)}</div>
                  <div className="truncate text-slate-400">
                    → {claim.t_tx_end ? claim.t_tx_end.slice(0, 16) : "∞"}
                  </div>
                </div>
              </div>
            </div>

            {/* Subjective Logic Ternary Simplex */}
            <TernarySimplexPlot
              opinion={claim.opinion}
              incumbentOpinion={incumbentOpinion}
            />

            {/* 5-Term Dominance Score Waterfall */}
            <div className="rounded-xl border border-slate-800/90 bg-[#0b1220] p-3">
              <div className="mb-2 flex items-center justify-between gap-2">
                <span className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                  5-Term Dominance Waterfall
                </span>
                <span className="font-mono text-[11px] font-semibold text-cyan-300 tabular-nums">
                  Δ {waterfall.margin >= 0 ? "+" : ""}
                  {waterfall.margin.toFixed(3)}
                </span>
              </div>

              {primaryDecision ? (
                <>
                  <div className="mb-2 flex flex-wrap items-center justify-between gap-1 text-[10px] text-slate-400">
                    <span>
                      Tier: <code className="font-mono text-slate-200">{primaryDecision.classifier_tier}</code>
                    </span>
                    <span>
                      Relation: <code className="font-mono text-slate-200">{primaryDecision.relation_label}</code>
                    </span>
                  </div>

                  <div className="space-y-2">
                    {waterfall.terms.map((term) => {
                      const maxVal = Math.max(0.5, term.challenger, term.incumbent);
                      const chPct = Math.min(100, (term.challenger / maxVal) * 100);
                      const incPct = Math.min(100, (term.incumbent / maxVal) * 100);
                      return (
                        <div key={term.key} className="space-y-0.5">
                          <div className="flex justify-between text-[10px] text-slate-300">
                            <span>{term.label}</span>
                            <span className="font-mono tabular-nums text-slate-400">
                              <span className="text-cyan-300">{term.challenger.toFixed(3)}</span>
                              {waterfall.incumbentScore > 0
                                ? ` vs ${term.incumbent.toFixed(3)}`
                                : ""}
                            </span>
                          </div>
                          <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                            <div
                              className="h-full rounded-full bg-cyan-400 transition-all"
                              style={{ width: `${chPct}%` }}
                            />
                          </div>
                          {waterfall.incumbentScore > 0 ? (
                            <div className="h-1 w-full overflow-hidden rounded-full bg-slate-900">
                              <div
                                className="h-full rounded-full bg-slate-500 transition-all"
                                style={{ width: `${incPct}%` }}
                              />
                            </div>
                          ) : null}
                        </div>
                      );
                    })}
                  </div>

                  <div className="mt-2.5 flex items-center justify-between border-t border-slate-800 pt-2 font-mono text-[10px] text-slate-300 tabular-nums">
                    <span>
                      E(ch)={waterfall.incomingScore.toFixed(3)} · E(inc)=
                      {waterfall.incumbentScore.toFixed(3)}
                    </span>
                    {waterfall.gateTriggered ? (
                      <span className="rounded bg-rose-500/20 px-1.5 py-0.5 text-rose-300">
                        Gate: {waterfall.gateTriggered}
                      </span>
                    ) : null}
                  </div>
                  {primaryDecision.rationale ? (
                    <p className="mt-1.5 text-[11px] leading-snug text-slate-400">
                      {primaryDecision.rationale}
                    </p>
                  ) : null}
                </>
              ) : (
                <div className="text-xs text-slate-500">No adjudication scorecard linked.</div>
              )}
            </div>

            {/* RFC-6902 Patch Diff Viewer */}
            {patches.length > 0 ? (
              <div className="rounded-xl border border-slate-800/90 bg-[#0b1220] p-3">
                <div className="mb-2 flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-blue-300">
                  <FileCode2 className="h-3.5 w-3.5" />
                  RFC-6902 Structural Patch Diff
                </div>
                <div className="space-y-1.5 font-mono text-[11px]">
                  {patches.map((op, i) => (
                    <div
                      key={i}
                      className="rounded-lg border border-blue-500/30 bg-blue-950/20 px-2.5 py-1.5"
                    >
                      <div className="flex items-center justify-between text-[10px] text-blue-300">
                        <span className="font-semibold uppercase">{op.op}</span>
                        <span>{op.path}</span>
                      </div>
                      <div className="mt-0.5 break-all text-slate-100">→ {op.valueText}</div>
                    </div>
                  ))}
                </div>
              </div>
            ) : null}

            {/* Proof-Carrying Certificate */}
            {cert ? (
              <div className="rounded-xl border border-slate-800/90 bg-[#0b1220] p-3">
                <div className="mb-2 flex items-center justify-between">
                  <span className="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-200">
                    <Lock className="h-3.5 w-3.5 text-emerald-400" />
                    Proof Certificate
                  </span>
                  <button
                    type="button"
                    onClick={() => setShowCertJson((prev) => !prev)}
                    className="inline-flex items-center gap-1 font-mono text-[10px] text-cyan-300 hover:underline"
                  >
                    {showCertJson ? "Hide JSON" : "View JSON"}
                    {showCertJson ? (
                      <ChevronUp className="h-3 w-3" />
                    ) : (
                      <ChevronDown className="h-3 w-3" />
                    )}
                  </button>
                </div>

                <div className="grid grid-cols-3 gap-1.5 text-center font-mono text-[10px]">
                  <div
                    className={`rounded border px-1.5 py-1 ${
                      cert.temporal_constraints_ok
                        ? "border-emerald-500/35 bg-emerald-500/10 text-emerald-200"
                        : "border-red-500/40 bg-red-500/15 text-red-200"
                    }`}
                  >
                    Time: {cert.temporal_constraints_ok ? "OK" : "FAIL"}
                  </div>
                  <div
                    className={`rounded border px-1.5 py-1 ${
                      cert.context_constraints_ok
                        ? "border-emerald-500/35 bg-emerald-500/10 text-emerald-200"
                        : "border-red-500/40 bg-red-500/15 text-red-200"
                    }`}
                  >
                    Frame: {cert.context_constraints_ok ? "OK" : "FAIL"}
                  </div>
                  <div
                    className={`rounded border px-1.5 py-1 ${
                      cert.source_authorized
                        ? "border-emerald-500/35 bg-emerald-500/10 text-emerald-200"
                        : "border-red-500/40 bg-red-500/15 text-red-200"
                    }`}
                  >
                    Auth: {cert.source_authorized ? "OK" : "FAIL"}
                  </div>
                </div>

                <div className="mt-2 flex items-center justify-between font-mono text-[10px] text-slate-400 tabular-nums">
                  <span>Epistemic Debt: {cert.epistemic_debt.toFixed(3)}</span>
                  <span>Justifications: {cert.grounded_justifications.length}</span>
                </div>

                {cert.notes.length > 0 ? (
                  <ul className="mt-1.5 space-y-0.5 text-[10px] text-slate-400">
                    {cert.notes.map((n, idx) => (
                      <li key={idx}>• {n}</li>
                    ))}
                  </ul>
                ) : null}

                {showCertJson ? (
                  <pre className="mt-2 max-h-48 overflow-auto rounded-lg border border-slate-800 bg-[#070b12] p-2 font-mono text-[10px] text-slate-300">
                    {JSON.stringify(cert, null, 2)}
                  </pre>
                ) : null}
              </div>
            ) : null}

            {/* Governance Actions: Retract & Resolve Conflict */}
            <div className="space-y-2.5 rounded-xl border border-slate-800/90 bg-[#0b1220] p-3">
              <div className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                Operator Epistemic Controls
              </div>

              {disputedCluster && disputedCluster.claims.length > 1 ? (
                <div className="space-y-2 rounded-lg border border-rose-500/40 bg-rose-950/20 p-2.5">
                  <div className="flex items-center gap-1.5 text-xs font-semibold text-rose-200">
                    <Gavel className="h-3.5 w-3.5 text-rose-400" />
                    Resolve Deadlock ({disputedCluster.claims.length} disputed claims)
                  </div>
                  <input
                    type="text"
                    value={resolveRationale}
                    onChange={(e) => setResolveRationale(e.target.value)}
                    placeholder="Resolution rationale..."
                    className="w-full rounded border border-slate-700 bg-[#070b12] px-2 py-1 text-[11px] text-slate-100 outline-none focus:border-rose-400"
                  />
                  <div className="space-y-1">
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
                        className="flex w-full items-center justify-between rounded border border-rose-500/35 bg-rose-500/10 px-2 py-1.5 text-left text-[11px] text-rose-100 transition hover:bg-rose-500/25 disabled:opacity-40"
                      >
                        <span className="truncate">
                          Crown Winner: <strong>{String(cand.object_value)}</strong> ({cand.primary_source_id})
                        </span>
                        <span className="font-mono text-[10px] text-rose-300">Resolve</span>
                      </button>
                    ))}
                  </div>
                </div>
              ) : null}

              <div className="space-y-1.5">
                <input
                  type="text"
                  value={retractReason}
                  onChange={(e) => setRetractReason(e.target.value)}
                  placeholder="Retraction reason..."
                  aria-label="Retraction reason"
                  className="w-full rounded-lg border border-slate-700 bg-[#070b12] px-2 py-1 text-[11px] text-slate-100 outline-none focus:border-amber-400"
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
                  className="inline-flex w-full items-center justify-center gap-1.5 rounded-lg border border-orange-500/40 bg-orange-500/15 px-3 py-1.5 text-xs font-semibold text-orange-200 transition hover:bg-orange-500/25 disabled:opacity-40"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                  Retract Evidence &amp; Restore Predecessor
                </button>
              </div>
            </div>

            {/* Revision Chain */}
            {history && history.revisions.length > 1 ? (
              <div className="rounded-xl border border-slate-800/90 bg-[#0b1220] p-3">
                <div className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-300">
                  Slot Revision Timeline ({history.revisions.length})
                </div>
                <div className="space-y-1.5">
                  {history.revisions.map((rev) => {
                    const m = getStatusMeta(rev.status);
                    return (
                      <button
                        key={rev.claim_id}
                        type="button"
                        onClick={() => onSelectClaim(rev.claim_id)}
                        className={`flex w-full items-center justify-between gap-2 rounded-lg border px-2.5 py-1.5 text-left text-[11px] transition ${
                          rev.claim_id === claim.claim_id
                            ? "border-cyan-400/50 bg-cyan-500/10"
                            : "border-slate-800 bg-[#070b12] hover:border-slate-700"
                        }`}
                      >
                        <div className="min-w-0">
                          <div className="truncate font-medium text-slate-200">
                            rev {rev.rev}: {String(rev.object_value)}
                          </div>
                          <div className="truncate font-mono text-[9px] text-slate-500">
                            {rev.t_valid_start.slice(0, 16)} · tx {rev.t_tx_start.slice(0, 16)}
                          </div>
                        </div>
                        <span className={`shrink-0 rounded border px-1.5 py-0.5 font-mono text-[9px] ${m.badgeClass}`}>
                          {m.shortLabel}
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>
            ) : null}
          </>
        )}
      </div>
    </div>
  );
}
