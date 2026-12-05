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
      <div className="flex h-full min-h-[480px] items-center justify-center rounded-xl border border-[#E5E7EB] bg-[#FAFBFD] text-sm text-[#5B616E]">
        Loading relationship map...
      </div>
    ),
  },
);

interface EpistemicGraphCanvasProps {
  nodes: GraphNode[];
  edges: GraphEdge[];
  selectedClaimId: string | null;
  onSelectClaim: (claimId: string) => void;
  includeHistory: boolean;
  onToggleIncludeHistory: (next: boolean) => void;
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
    <div className="flex h-full flex-col gap-3">
      {/* Quiet Single Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            onClick={() => setStatusFilter("ALL")}
            className={`rounded-full px-3 py-1 text-xs font-medium transition ${
              statusFilter === "ALL"
                ? "bg-[#14171C] text-white"
                : "bg-[#F1F2F4] text-[#5B616E] hover:text-[#14171C]"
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
                className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-medium transition ${
                  active
                    ? meta.badgeClass
                    : "border-[#E5E7EB] bg-white text-[#5B616E] hover:text-[#14171C]"
                }`}
              >
                <span className={`h-1.5 w-1.5 rounded-full ${meta.dotClass}`} />
                {meta.shortLabel} ({count})
              </button>
            );
          })}
        </div>

        <div className="flex items-center gap-2">
          <div className="relative">
            <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[#8E95A2]" />
            <input
              type="text"
              value={searchText}
              onChange={(e) => setSearchText(e.target.value)}
              placeholder="Search beliefs..."
              aria-label="Filter graph nodes"
              className="w-44 rounded-lg border border-[#E5E7EB] bg-white py-1.5 pl-8 pr-2.5 text-xs text-[#14171C] placeholder:text-[#8E95A2] outline-none focus:border-[#1D4ED8]"
            />
          </div>

          <button
            type="button"
            onClick={() => onToggleIncludeHistory(!includeHistory)}
            className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition ${
              includeHistory
                ? "border-[#1D4ED8]/30 bg-blue-50 text-[#1D4ED8]"
                : "border-[#E5E7EB] bg-white text-[#5B616E] hover:text-[#14171C]"
            }`}
          >
            <History className="h-3.5 w-3.5" />
            {includeHistory ? "Showing History" : "Current Only"}
          </button>
        </div>
      </div>

      {/* Canvas */}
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
