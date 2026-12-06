"use client";

import dynamic from "next/dynamic";
import React, { useMemo, useState } from "react";
import { Search, X } from "lucide-react";
import { formatClaimValue, getStatusMeta } from "@/lib/epistemic";
import type { ClaimStatus, GraphEdge, GraphNode } from "@/lib/types";

const EpistemicGraphSigmaInner = dynamic(
  () => import("./EpistemicGraphSigmaInner").then((m) => m.EpistemicGraphSigmaInner),
  {
    ssr: false,
    loading: () => (
      <div className="flex h-full min-h-[260px] items-center justify-center text-xs text-[var(--ink-muted)]">
        Loading memory graph…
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
  const [searchOpen, setSearchOpen] = useState(false);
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
    <div className="flex h-full flex-col">
      {/* Uncluttered Hairline Subbar */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--border-hairline)] bg-[var(--bg-surface)] px-4 py-1.5">
        <div className="flex flex-wrap items-center gap-4">
          <button
            type="button"
            onClick={() => setStatusFilter("ALL")}
            className={`py-0.5 text-[11px] font-medium transition ${
              statusFilter === "ALL"
                ? "text-[var(--ink-primary)] underline decoration-[var(--ink-primary)] decoration-2 underline-offset-4"
                : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
            }`}
          >
            All <span className="font-mono text-[var(--ink-muted)] tabular-nums">{nodes.length}</span>
          </button>

          {FILTER_STATUSES.map((st) => {
            const meta = getStatusMeta(st);
            const count = nodes.filter((n) => n.status === st).length;
            if (count === 0 && statusFilter !== st) return null;
            const active = statusFilter === st;
            return (
              <button
                key={st}
                type="button"
                onClick={() => setStatusFilter(active ? "ALL" : st)}
                className={`inline-flex items-center gap-1.5 py-0.5 text-[11px] font-medium transition ${
                  active
                    ? "text-[var(--ink-primary)] underline decoration-[var(--ink-primary)] decoration-2 underline-offset-4"
                    : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                }`}
              >
                <span className={`h-1.5 w-1.5 rounded-full ${meta.dotClass}`} />
                <span>{meta.shortLabel}</span>
                <span className="font-mono text-[var(--ink-muted)] tabular-nums">{count}</span>
              </button>
            );
          })}
        </div>

        <div className="flex items-center gap-3">
          {searchOpen ? (
            <div className="flex items-center gap-1 border-b border-[var(--ink-primary)] pb-0.5">
              <Search className="h-3 w-3 text-[var(--ink-muted)]" />
              <input
                type="text"
                autoFocus
                value={searchText}
                onChange={(e) => setSearchText(e.target.value)}
                placeholder="Filter nodes…"
                aria-label="Filter graph nodes"
                className="w-28 bg-transparent text-[11px] text-[var(--ink-primary)] placeholder:text-[var(--ink-muted)] outline-none"
              />
              <button
                type="button"
                aria-label="Clear filter"
                onClick={() => {
                  setSearchText("");
                  setSearchOpen(false);
                }}
                className="text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
              >
                <X className="h-3 w-3" />
              </button>
            </div>
          ) : (
            <button
              type="button"
              onClick={() => setSearchOpen(true)}
              aria-label="Filter graph"
              title="Filter graph nodes"
              className="text-[var(--ink-secondary)] transition hover:text-[var(--ink-primary)]"
            >
              <Search className="h-3.5 w-3.5" />
            </button>
          )}

          <button
            type="button"
            onClick={() => onToggleIncludeHistory(!includeHistory)}
            className={`text-[11px] font-medium transition ${
              includeHistory
                ? "text-[var(--ink-primary)]"
                : "text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
            }`}
          >
            {includeHistory ? "History: On" : "History: Off"}
          </button>
        </div>
      </div>

      {/* Full-bleed Canvas */}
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
