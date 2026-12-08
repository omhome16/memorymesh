"use client";

import { ArrowRight, Bookmark, MapPin } from "lucide-react";
import { formatClaimValue, getActionMeta } from "@/lib/epistemic";
import type { ClaimHistoryResponse, Decision, GraphNode } from "@/lib/types";

export function claimDecision(history: ClaimHistoryResponse | null): Decision | null {
  if (!history) return null;
  return history.decisions.find((decision) => decision.decision_id === history.claim.decision_id) ??
    history.decisions.findLast((decision) => decision.incoming_claim_id === history.claim.claim_id) ?? null;
}

function displayDate(value: string) {
  return new Intl.DateTimeFormat("en-GB", {
    dateStyle: "medium", timeStyle: "short", timeZone: "UTC",
  }).format(new Date(value)) + " UTC";
}

export function ClaimReconciliation({
  node, history, historical,
}: {
  node: GraphNode | null;
  history: ClaimHistoryResponse | null;
  historical: boolean;
}) {
  const claim = history?.claim ?? node;
  const decision = claimDecision(history);
  const replacedId = history?.edges.find((edge) =>
    edge.src_id === claim?.claim_id && edge.edge_type === "SUPERSEDES")?.dst_id;
  const predecessor = history?.revisions.find((revision) => revision.claim_id === replacedId);
  const isLocation = claim?.predicate === "lives_in";
  const Icon = isLocation ? MapPin : Bookmark;
  const kind = isLocation ? "Location" : claim?.predicate.replaceAll("_", " ");
  const heading = predecessor ? (isLocation ? "Location updated" : "Memory updated") :
    decision ? getActionMeta(decision.action).label : claim ? "Selected memory" : "Memory workbench";

  return (
    <section className="reconciliation-intro" aria-label="Selected memory change">
      <p className="workbench-kicker">{historical ? "Historical view" : decision ? "Reconciliation" : "Workbench"}</p>
      <h2>{heading}</h2>
      <p className="reconciliation-description">
        {claim ? claim.surface_text || formatClaimValue(claim.object_value) :
          "Open Conversation to record a fact, or load a sample scenario to explore how decisions change the graph."}
      </p>
      {predecessor && !historical && claim && (
        <div className="reconciliation-delta" aria-label="Previous and replacement memory">
          <div className="reconciliation-value reconciliation-previous">
            <Icon size={20} aria-hidden="true" />
            <div><strong>{formatClaimValue(predecessor.object_value)}</strong><small>{kind} · Archived</small></div>
          </div>
          <span className="reconciliation-arrow">
            <span>{decision?.action ?? "REPLACE"}</span><ArrowRight size={22} aria-hidden="true" />
          </span>
          <div className="reconciliation-value reconciliation-current">
            <Icon size={20} aria-hidden="true" />
            <div><strong>{formatClaimValue(claim.object_value)}</strong>
              <small>{kind} · {node?.visible_at_view === false ? "Outside view" : "Current"}</small></div>
          </div>
        </div>
      )}
    </section>
  );
}

export function ClaimAuditTimeline({ history }: { history: ClaimHistoryResponse | null }) {
  const events = (history?.audit_entries ?? []).slice(-5).reverse();
  const decisions = new Map(history?.decisions.map((decision) => [decision.decision_id, decision]));
  const revisions = new Map(history?.revisions.map((claim) => [claim.claim_id, claim]));
  return (
    <section className="claim-audit" aria-label="Audit timeline">
      <h3>Audit timeline</h3>
      {events.length ? (
        <ol>
          {events.map((event) => {
            const decision = event.decision_id ? decisions.get(event.decision_id) : undefined;
            const claim = event.claim_id ? revisions.get(event.claim_id) : undefined;
            return (
              <li key={event.entry_id}>
                <div className="min-w-0">
                  <strong>{decision && claim ? `${decision.action === "REPLACE" ? "Updated to" : getActionMeta(decision.action).label} ${formatClaimValue(claim.object_value)}` :
                    event.event_type.replaceAll("_", " ").toLowerCase()}</strong>
                  <p>{event.actor_id}</p>
                </div>
                <time dateTime={event.created_at}>{displayDate(event.created_at)}</time>
              </li>
            );
          })}
        </ol>
      ) : (
        <p className="text-sm text-[var(--ink-secondary)]">Select a claim to review its recorded decisions.</p>
      )}
    </section>
  );
}
