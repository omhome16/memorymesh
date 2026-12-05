"use client";

import dynamic from "next/dynamic";
import React, { useMemo, useState } from "react";
import { Filter, History, Network, Search } from "lucide-react";
import { getStatusMeta } from "@/lib/epistemic";
import type { ClaimStatus, GraphEdge, GraphMetrics, GraphNode } from "@/lib/types";

const EpistemicGraphSigmaInner = dynamic(
  () => import("./EpistemicGraphSigmaInner").then((m) => m.EpistemicGraphSigmaInner),
  {
    ssr: false,
    loading: () => (
      <div className="flex h-full min-h-[380px] items-center justify-center rounded-xl border border-slate-800 bg-[#060a11] text-xs text-slate-400">
        Initializing WebGL Epistemic Graph...
      </div>
    ),
  },
);

interface EpistemicGraphCanvasProps {
  nodes: GraphNode[];
  edges: GraphEdge[];
  metrics: GraphMetrics | null;
  selectedClaimId: string | null;
  onSelectClaim: (claimId: string) => void;
  includeHistory: boolean;
  onToggleIncludeHistory: (next: boolean) => void;
}

const STATUS_FILTERS: ClaimStatus[] = [
  "ACTIVE",
  "STALE_DEPENDENCY",
  "DISPUTED",
  "MODIFIED",
  "SUPERSEDED",
  "REJECTED",
];

export function EpistemicGraphCanvas({
  nodes,
  edges,
  metrics,
  selectedClaimId,
  onSelectClaim,
  includeHistory,
  onToggleIncludeHistory,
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
      const haystack = `${node.claim_id} ${node.predicate} ${String(node.object_value ?? "")} ${node.surface_text}`.toLowerCase();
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
    <div className="flex h-full flex-col gap-2.5">
      {/* Graph Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800/90 bg-[#0b1220] px-3 py-2">
        <div className="flex flex-wrap items-center gap-1.5">
          <Network className="h-3.5 w-3.5 text-cyan-400" />
          <span className="text-xs font-semibold uppercase tracking-wider text-slate-200">
            Epistemic Graph
          </span>
          <span className="rounded border border-slate-700 bg-slate-900 px-1.5 py-0.5 font-mono text-[10px] text-slate-300 tabular-nums">
            {filteredNodes.length}/{nodes.length} nodes · {filteredEdges.length} edges
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="relative">
            <Search className="pointer-events-none absolute left-2 top-1/2 h-3 w-3 -translate-y-1/2 text-slate-500" />
            <input
              type="text"
              value={searchText}
              onChange={(e) => setSearchText(e.target.value)}
              placeholder="Filter predicate / text..."
              aria-label="Filter graph nodes"
              className="w-40 rounded-lg border border-slate-700 bg-[#070b12] py-1 pl-6 pr-2 text-[11px] text-slate-100 placeholder:text-slate-500 outline-none focus:border-cyan-400"
            />
          </div>

          <button
            type="button"
            onClick={() => onToggleIncludeHistory(!includeHistory)}
            className={`inline-flex items-center gap-1 rounded-lg border px-2 py-1 text-[11px] font-medium transition ${
              includeHistory
                ? "border-cyan-500/40 bg-cyan-500/15 text-cyan-200"
                : "border-slate-700 bg-slate-900 text-slate-400 hover:text-slate-200"
            }`}
          >
            <History className="h-3 w-3" />
            History {includeHistory ? "ON" : "OFF"}
          </button>
        </div>
      </div>

      {/* Status Filter Pills + Legend */}
      <div className="flex flex-wrap items-center gap-1.5 px-0.5">
        <Filter className="h-3 w-3 text-slate-500" />
        <button
          type="button"
          onClick={() => setStatusFilter("ALL")}
          className={`rounded-md border px-2 py-0.5 font-mono text-[10px] transition ${
            statusFilter === "ALL"
              ? "border-cyan-400/50 bg-cyan-500/15 text-cyan-200"
              : "border-slate-800 bg-slate-900 text-slate-400 hover:text-slate-200"
          }`}
        >
          ALL ({metrics?.total_claims ?? nodes.length})
        </button>

        {STATUS_FILTERS.map((st) => {
          const meta = getStatusMeta(st);
          const count = nodes.filter((n) => n.status === st).length;
          const active = statusFilter === st;
          return (
            <button
              key={st}
              type="button"
              onClick={() => setStatusFilter(active ? "ALL" : st)}
              className={`inline-flex items-center gap-1 rounded-md border px-2 py-0.5 font-mono text-[10px] transition ${
                active
                  ? meta.badgeClass
                  : "border-slate-800 bg-slate-900 text-slate-400 hover:border-slate-700 hover:text-slate-200"
              }`}
            >
              <span className={`h-1.5 w-1.5 rounded-full ${meta.dotClass}`} />
              {meta.shortLabel} ({count})
            </button>
          );
        })}
      </div>

      {/* Interactive WebGL / SVG Fallback Canvas */}
      <div className="min-h-0 flex-1">
        <EpistemicGraphSigmaInner
          nodes={filteredNodes}
          edges={filteredEdges}
          selectedClaimId={selectedClaimId}
          onSelectClaim={onSelectClaim}
        />
      </div>
    </div>
  );
}
