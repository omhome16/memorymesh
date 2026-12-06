"use client";

import dynamic from "next/dynamic";
import React, { useMemo, useState } from "react";
import { History, Search } from "lucide-react";
import { formatClaimValue, getStatusMeta } from "@/lib/epistemic";
import type { ClaimStatus, GraphEdge, GraphNode } from "@/lib/types";

const EpistemicGraphSigmaInner = dynamic(
  () => import("./EpistemicGraphSigmaInner").then((m) => m.EpistemicGraphSigmaInner),
  {
    ssr: false,
    loading: () => (
      <div className="flex h-full min-h-[280px] items-center justify-center rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-hover)] text-xs text-[var(--ink-secondary)]">
        Loading live memory graph...
      </div>
    ),
  },
);

interface EpistemicGraphCanvasProps {
  nodes: GraphNode[];
  edges: GraphEdge[];
  selectedClaimId: string | null;
  onSelectClaim: (claimId: string) => void;
  highlightedIds?: Set<string>;
  includeHistory: boolean;
  onToggleIncludeHistory: (next: boolean) => void;
  isDark?: boolean;
}

const FILTER_STATUSES: ClaimStatus[] = [
  "ACTIVE",
  "STALE_DEPENDENCY",
  "DISPUTED",
  "REJECTED",
];

export function EpistemicGraphCanvas({
  nodes,
  edges,
  selectedClaimId,
  onSelectClaim,
  highlightedIds,
  includeHistory,
  onToggleIncludeHistory,
  isDark = false,
}: EpistemicGraphCanvasProps) {
  const [statusFilter, setStatusFilter] = useState<ClaimStatus | "ALL">("ALL");
  const [searchText, setSearchText] = useState("");

  const filteredNodes = useMemo(() => {
    const q = searchText.trim().toLowerCase();
    return nodes.filter((node) => {
      if (statusFilter !== "ALL" && node.status !== statusFilter) {
        return false;
      }
      if (!q) return true;
      const haystack = `${node.claim_id} ${node.predicate} ${formatClaimValue(node.object_value)} ${node.surface_text}`.toLowerCase();
      return haystack.includes(q);
    });
  }, [nodes, statusFilter, searchText]);

  const filteredIds = useMemo(
    () => new Set(filteredNodes.map((n) => n.claim_id)),
    [filteredNodes],
  );

  const filteredEdges = useMemo(
    () => edges.filter((e) => filteredIds.has(e.src_id) && filteredIds.has(e.dst_id)),
    [edges, filteredIds],
  );

  return (
    <div className="flex h-full flex-col gap-2">
      {/* Compact Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1">
          <button
            type="button"
            onClick={() => setStatusFilter("ALL")}
            className={`rounded-full px-2.5 py-0.5 text-[11px] font-medium transition ${
              statusFilter === "ALL"
                ? "bg-[var(--ink-primary)] text-[var(--bg-canvas)]"
                : "bg-[var(--bg-subtle)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
            }`}
          >
            All ({nodes.length})
          </button>

          {FILTER_STATUSES.map((st) => {
            const meta = getStatusMeta(st);
            const count = nodes.filter((n) => n.status === st).length;
            const active = statusFilter === st;
            return (
              <button
                key={st}
                type="button"
                onClick={() => setStatusFilter(active ? "ALL" : st)}
                className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[11px] font-medium transition ${
                  active
                    ? meta.badgeClass
                    : "border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                }`}
              >
                <span className={`h-1.5 w-1.5 rounded-full ${meta.dotClass}`} />
                {meta.shortLabel} ({count})
              </button>
            );
          })}
        </div>

        <div className="flex items-center gap-1.5">
          <div className="relative">
            <Search className="pointer-events-none absolute left-2 top-1/2 h-3 w-3 -translate-y-1/2 text-[var(--ink-muted)]" />
            <input
              type="text"
              value={searchText}
              onChange={(e) => setSearchText(e.target.value)}
              placeholder="Search graph..."
              aria-label="Filter graph nodes"
              className="w-32 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] py-1 pl-6 pr-2 text-[11px] text-[var(--ink-primary)] placeholder:text-[var(--ink-muted)] outline-none focus:border-[var(--accent-primary)]"
            />
          </div>

          <button
            type="button"
            onClick={() => onToggleIncludeHistory(!includeHistory)}
            className={`inline-flex items-center gap-1 rounded-lg border px-2 py-1 text-[11px] font-medium transition ${
              includeHistory
                ? "border-[var(--accent-primary)]/40 bg-blue-500/10 text-[var(--accent-primary)]"
                : "border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
            }`}
          >
            <History className="h-3 w-3" />
            {includeHistory ? "History On" : "Current"}
          </button>
        </div>
      </div>

      {/* Live Canvas */}
      <div className="min-h-0 flex-1">
        <EpistemicGraphSigmaInner
          nodes={filteredNodes}
          edges={filteredEdges}
          selectedClaimId={selectedClaimId}
          onSelectClaim={onSelectClaim}
          highlightedIds={highlightedIds}
          isDark={isDark}
        />
      </div>
    </div>
  );
}
