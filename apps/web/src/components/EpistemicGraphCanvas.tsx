"use client";

import dynamic from "next/dynamic";
import React, { useEffect, useMemo, useState } from "react";
import { Eye, List, Maximize2, Minimize2, Search, X } from "lucide-react";
import { formatClaimValue, getStatusMeta } from "@/lib/epistemic";
import type { EntityRecord, GraphEdge, GraphNode } from "@/lib/types";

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

type FilterMode = "ALL" | "ACTIVE" | "BLOCKED" | "DISPUTED" | "STALE";

interface EpistemicGraphCanvasProps {
  nodes: GraphNode[];
  edges: GraphEdge[];
  entities?: EntityRecord[];
  selectedClaimId: string | null;
  onSelectClaim: (claimId: string) => void;
  highlightedIds?: Set<string>;
  includeHistory: boolean;
  onToggleIncludeHistory: (next: boolean) => void;
  isDark?: boolean;
}

export function EpistemicGraphCanvas({
  nodes,
  edges,
  entities = [],
  selectedClaimId,
  onSelectClaim,
  highlightedIds,
  includeHistory,
  onToggleIncludeHistory,
  isDark = false,
}: EpistemicGraphCanvasProps) {
  const [filterMode, setFilterMode] = useState<FilterMode>("ALL");
  const [showProvenance, setShowProvenance] = useState(false);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [searchOpen, setSearchOpen] = useState(false);
  const [searchText, setSearchText] = useState("");
  const [showList, setShowList] = useState(false);

  useEffect(() => {
    if (!isFullscreen) return;
    function onKeyDown(e: KeyboardEvent) {
      if (e.key === "Escape") {
        setIsFullscreen(false);
      }
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [isFullscreen]);

  const counts = useMemo(() => {
    let active = 0;
    let blocked = 0;
    let disputed = 0;
    let stale = 0;
    for (const n of nodes) {
      if (n.visible_at_view && ["ACTIVE", "MODIFIED", "SUPERSEDED"].includes(n.status)) active += 1;
      else if (n.status === "REJECTED") blocked += 1;
      else if (n.status === "DISPUTED") disputed += 1;
      else if (n.status === "STALE_DEPENDENCY") stale += 1;
    }
    return { all: nodes.length, active, blocked, disputed, stale };
  }, [nodes]);

  const filteredNodes = useMemo(() => {
    const q = searchText.trim().toLowerCase();
    return nodes.filter((node) => {
      if (filterMode === "ACTIVE" &&
          (!node.visible_at_view || !["ACTIVE", "MODIFIED", "SUPERSEDED"].includes(node.status))) {
        return false;
      }
      if (filterMode === "BLOCKED" && node.status !== "REJECTED") {
        return false;
      }
      if (filterMode === "DISPUTED" && node.status !== "DISPUTED") {
        return false;
      }
      if (filterMode === "STALE" && node.status !== "STALE_DEPENDENCY") {
        return false;
      }
      if (!q) return true;
      const haystack = `${node.claim_id} ${node.predicate} ${formatClaimValue(node.object_value)} ${node.surface_text}`.toLowerCase();
      return haystack.includes(q);
    });
  }, [nodes, filterMode, searchText]);

  const filteredIds = useMemo(
    () => new Set(filteredNodes.map((n) => n.claim_id)),
    [filteredNodes],
  );

  const filteredEdges = useMemo(
    () => edges.filter((e) => filteredIds.has(e.src_id) && filteredIds.has(e.dst_id)),
    [edges, filteredIds],
  );

  const chipClass = (active: boolean) =>
    `inline-flex items-center gap-1.5 rounded-md px-2 py-0.5 text-[11px] font-medium transition ${
      active
        ? "bg-[var(--bg-subtle)] text-[var(--ink-primary)] ring-1 ring-[var(--border-hairline)]"
        : "text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink-primary)]"
    }`;

  return (
    <div
      className={
        isFullscreen
          ? "fixed inset-0 z-50 flex flex-col bg-[var(--bg-surface)]"
          : "flex h-full flex-col"
      }
    >
      {/* Fullscreen Header Banner */}
      {isFullscreen ? (
        <div className="flex h-12 shrink-0 items-center justify-between border-b border-[var(--border-hairline)] px-5">
          <div className="flex items-center gap-3">
            <span className="text-[13px] font-semibold text-[var(--ink-primary)]">
              Memory graph · Full screen
            </span>
            <span className="font-mono text-[11px] text-[var(--ink-muted)] tabular-nums">
              {filteredNodes.length} visible · {nodes.length} total
            </span>
          </div>
          <button
            type="button"
            onClick={() => setIsFullscreen(false)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-3 py-1.5 text-xs font-medium text-[var(--ink-primary)] transition hover:bg-[var(--bg-hover)]"
          >
            <Minimize2 className="h-3.5 w-3.5" />
            Exit full screen
          </button>
        </div>
      ) : null}

      {/* Filter & Toggle Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-hairline)] bg-[var(--bg-surface)] px-4 py-1.5">
        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            onClick={() => setFilterMode("ALL")}
            aria-pressed={filterMode === "ALL"}
            className={chipClass(filterMode === "ALL")}
          >
            All <span className="font-mono text-[var(--ink-muted)] tabular-nums">{counts.all}</span>
          </button>

          <button
            type="button"
            onClick={() => setFilterMode(filterMode === "ACTIVE" ? "ALL" : "ACTIVE")}
            aria-pressed={filterMode === "ACTIVE"}
            className={chipClass(filterMode === "ACTIVE")}
          >
            <span className="h-1.5 w-1.5 rounded-full bg-emerald-600 dark:bg-emerald-400" />
            In view <span className="font-mono text-[var(--ink-muted)] tabular-nums">{counts.active}</span>
          </button>

          <button
            type="button"
            onClick={() => setFilterMode(filterMode === "BLOCKED" ? "ALL" : "BLOCKED")}
            aria-pressed={filterMode === "BLOCKED"}
            className={chipClass(filterMode === "BLOCKED")}
          >
            <span className="h-1.5 w-1.5 rounded-full bg-red-600 dark:bg-red-400" />
            Blocked <span className="font-mono text-[var(--ink-muted)] tabular-nums">{counts.blocked}</span>
          </button>

          {counts.disputed > 0 || filterMode === "DISPUTED" ? (
            <button
              type="button"
              onClick={() => setFilterMode(filterMode === "DISPUTED" ? "ALL" : "DISPUTED")}
              className={chipClass(filterMode === "DISPUTED")}
            >
              <span className="h-1.5 w-1.5 rounded-full bg-amber-500" />
              Disputed <span className="font-mono text-[var(--ink-muted)] tabular-nums">{counts.disputed}</span>
            </button>
          ) : null}

          {counts.stale > 0 || filterMode === "STALE" ? (
            <button
              type="button"
              onClick={() => setFilterMode(filterMode === "STALE" ? "ALL" : "STALE")}
              className={chipClass(filterMode === "STALE")}
            >
              <span className="h-1.5 w-1.5 rounded-full bg-orange-500" />
              Stale <span className="font-mono text-[var(--ink-muted)] tabular-nums">{counts.stale}</span>
            </button>
          ) : null}
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <button type="button" aria-pressed={showList}
            onClick={() => setShowList((current) => !current)} className="workbench-switch">
            <List className="h-4 w-4" aria-hidden="true" /> Claims
          </button>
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
            onClick={() => setShowProvenance((p) => !p)}
            aria-pressed={showProvenance}
            className={`inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 text-[11px] font-medium transition ${
              showProvenance
                ? "bg-[var(--bg-subtle)] text-[var(--ink-primary)]"
                : "text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
            }`}
          >
            <Eye className="h-3 w-3" />
            Show provenance
          </button>

          <button
            type="button"
            onClick={() => onToggleIncludeHistory(!includeHistory)}
            aria-pressed={includeHistory}
            className={`text-[11px] font-medium transition ${
              includeHistory
                ? "text-[var(--ink-primary)]"
                : "text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
            }`}
          >
            {includeHistory ? "History: On" : "History: Off"}
          </button>

          {!isFullscreen ? (
            <button
              type="button"
              onClick={() => setIsFullscreen(true)}
              aria-label="Full screen graph"
              title="Full screen graph"
              className="inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 text-[11px] font-medium text-[var(--ink-secondary)] transition hover:bg-[var(--bg-subtle)] hover:text-[var(--ink-primary)]"
            >
              <Maximize2 className="h-3 w-3" />
              Full screen
            </button>
          ) : null}
        </div>
      </div>

      {/* Interactive Person-Centered Graph Canvas */}
      <div className="min-h-0 flex-1">
        {showList ? (
          <div className="h-full overflow-y-auto bg-[var(--bg-surface)] px-4" aria-label="Graph claims">
            {filteredNodes.length === 0 ? (
              <p className="px-1 py-6 text-sm text-[var(--ink-secondary)]">No claims match these filters.</p>
            ) : (
              <ul className="divide-y divide-[var(--border-hairline)]">
                {filteredNodes.map((node) => {
                  const outside = !node.visible_at_view && node.status !== "REJECTED";
                  const status = getStatusMeta(node.status);
                  return (
                    <li key={node.claim_id}>
                      <button type="button" aria-pressed={node.claim_id === selectedClaimId}
                        onClick={() => onSelectClaim(node.claim_id)}
                        className="flex w-full items-start justify-between gap-3 rounded-lg px-2 py-3 text-left text-sm hover:bg-[var(--bg-hover)] aria-pressed:bg-[var(--accent-soft)]">
                        <span className="min-w-0 break-words">
                          <span className="block font-medium">{formatClaimValue(node.object_value)}</span>
                          <span className="block text-xs text-[var(--ink-secondary)]">{node.surface_text}</span>
                        </span>
                        <span className={"shrink-0 rounded-md border px-2 py-1 text-xs " +
                          (outside ? "border-[var(--border-hairline)] text-[var(--ink-secondary)]" : status.badgeClass)}>
                          {outside ? "Outside view" : status.shortLabel}
                        </span>
                      </button>
                    </li>
                  );
                })}
              </ul>
            )}
          </div>
        ) : <EpistemicGraphSigmaInner
          nodes={filteredNodes}
          allNodes={nodes}
          edges={filteredEdges}
          entities={entities}
          selectedClaimId={selectedClaimId}
          onSelectClaim={onSelectClaim}
          highlightedIds={highlightedIds}
          showProvenance={showProvenance}
          isFullscreen={isFullscreen}
          isDark={isDark}
        />}
      </div>
    </div>
  );
}
