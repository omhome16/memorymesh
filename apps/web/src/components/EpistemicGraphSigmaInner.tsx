"use client";

import React, { useMemo, useState } from "react";
import { MultiDirectedGraph } from "graphology";
import forceAtlas2 from "graphology-layout-forceatlas2";
import { Maximize2, ZoomIn, ZoomOut } from "lucide-react";
import { formatClaimValue, getStatusMeta } from "@/lib/epistemic";
import type { ClaimStatus, GraphEdge, GraphNode } from "@/lib/types";

interface EpistemicGraphSigmaInnerProps {
  nodes: GraphNode[];
  edges: GraphEdge[];
  selectedClaimId: string | null;
  onSelectClaim: (claimId: string) => void;
  highlightedIds?: Set<string>;
  isDark?: boolean;
}

interface PositionedNode {
  id: string;
  cx: number;
  cy: number;
  r: number;
  color: string;
  label: string;
  status: ClaimStatus;
  visibleAtView: boolean;
  probability: number;
}

interface PositionedEdge {
  id: string;
  src: string;
  dst: string;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  color: string;
  width: number;
  edgeType: string;
}

function getEdgeColor(edgeType: string, isDark: boolean): string {
  const map: Record<string, string> = isDark
    ? {
        DEPENDS_ON: "#60A5FA",
        INVALIDATES: "#F59E0B",
        REINSTATES: "#10B981",
        SUPERSEDES: "#3F3F46",
        SUPERSEDES_HIST: "#27272A",
        MODIFIES: "#3B82F6",
        CONTRADICTS: "#FB7185",
        RETRACTED_BY: "#EF4444",
      }
    : {
        DEPENDS_ON: "#93C5FD",
        INVALIDATES: "#F59E0B",
        REINSTATES: "#059669",
        SUPERSEDES: "#D4D4D8",
        SUPERSEDES_HIST: "#E4E4E7",
        MODIFIES: "#60A5FA",
        CONTRADICTS: "#F43F5E",
        RETRACTED_BY: "#EF4444",
      };
  return map[edgeType] ?? (isDark ? "#3F3F46" : "#D4D4D8");
}

export function EpistemicGraphSigmaInner({
  nodes,
  edges,
  selectedClaimId,
  onSelectClaim,
  highlightedIds,
  isDark = false,
}: EpistemicGraphSigmaInnerProps) {
  const [zoom, setZoom] = useState(1);
  const [hoveredId, setHoveredId] = useState<string | null>(null);

  const { positionedNodes, positionedEdges } = useMemo(() => {
    if (nodes.length === 0) {
      return {
        positionedNodes: [] as PositionedNode[],
        positionedEdges: [] as PositionedEdge[],
      };
    }

    const graph = new MultiDirectedGraph();
    const count = Math.max(1, nodes.length);
    const radius = Math.max(8, Math.sqrt(count) * 5);

    nodes.forEach((node, idx) => {
      const angle = (2 * Math.PI * idx) / count;
      graph.addNode(node.claim_id, {
        x: Math.cos(angle) * radius + (idx % 3) * 0.8,
        y: Math.sin(angle) * radius + ((idx + 1) % 3) * 0.8,
      });
    });

    edges.forEach((edge, idx) => {
      if (!graph.hasNode(edge.src_id) || !graph.hasNode(edge.dst_id)) return;
      const key = edge.id || `${edge.src_id}_${edge.edge_type}_${edge.dst_id}_${idx}`;
      if (!graph.hasEdge(key)) {
        graph.addEdgeWithKey(key, edge.src_id, edge.dst_id);
      }
    });

    if (graph.order > 1) {
      try {
        forceAtlas2.assign(graph, {
          iterations: 120,
          settings: {
            gravity: 0.9,
            strongGravityMode: true,
            scalingRatio: 6,
            barnesHutOptimize: graph.order > 40,
            slowDown: 2,
          },
        });
      } catch {
        // Keep circular fallback coordinates.
      }
    }

    // Clamp extreme isolated singletons gently inward before viewport fitting.
    const dists = graph.mapNodes((_k, a) => Math.hypot(a.x, a.y)).sort((a, b) => a - b);
    const medianDist = Math.max(0.05, dists[Math.floor(dists.length * 0.65)] ?? 1);
    const maxRadius = medianDist * 2.0;

    const raw = new Map<string, { x: number; y: number }>();
    graph.forEachNode((key, attrs) => {
      let x = Number(attrs.x ?? 0);
      let y = Number(attrs.y ?? 0);
      const r = Math.hypot(x, y);
      if (r > maxRadius && r > 0) {
        x = (x * maxRadius) / r;
        y = (y * maxRadius) / r;
      }
      raw.set(key, { x, y });
    });

    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    for (const pt of raw.values()) {
      if (pt.x < minX) minX = pt.x;
      if (pt.x > maxX) maxX = pt.x;
      if (pt.y < minY) minY = pt.y;
      if (pt.y > maxY) maxY = pt.y;
    }

    const spanX = Math.max(0.01, maxX - minX);
    const spanY = Math.max(0.01, maxY - minY);
    const padX = 96;
    const padY = 56;
    const width = 800 - padX * 2;
    const height = 420 - padY * 2;

    const coords = new Map<string, { cx: number; cy: number }>();
    for (const [id, pt] of raw.entries()) {
      const cx = raw.size === 1 ? 400 : padX + ((pt.x - minX) / spanX) * width;
      const cy = raw.size === 1 ? 210 : padY + ((pt.y - minY) / spanY) * height;
      coords.set(id, { cx, cy });
    }

    // Gentle pairwise repulsion pass so sibling nodes never overlap each other directly.
    const ids = Array.from(coords.keys());
    const minSep = 28;
    for (let iter = 0; iter < 18; iter += 1) {
      for (let i = 0; i < ids.length; i += 1) {
        for (let j = i + 1; j < ids.length; j += 1) {
          const a = coords.get(ids[i])!;
          const b = coords.get(ids[j])!;
          let dx = b.cx - a.cx;
          let dy = b.cy - a.cy;
          const d = Math.hypot(dx, dy);
          if (d < minSep) {
            if (d < 0.01) {
              dx = 1;
              dy = 0.5;
            }
            const push = (minSep - Math.max(0.01, d)) * 0.45;
            const nx = dx / Math.max(0.01, d);
            const ny = dy / Math.max(0.01, d);
            a.cx = Math.max(52, Math.min(748, a.cx - nx * push));
            a.cy = Math.max(36, Math.min(384, a.cy - ny * push));
            b.cx = Math.max(52, Math.min(748, b.cx + nx * push));
            b.cy = Math.max(36, Math.min(384, b.cy + ny * push));
          }
        }
      }
    }

    const pNodes: PositionedNode[] = nodes.map((node) => {
      const pt = coords.get(node.claim_id) ?? { cx: 400, cy: 210 };
      const prob = Math.max(0.05, Math.min(1, Number(node.projected_probability ?? 0.5)));
      const meta = getStatusMeta(node.status);
      const val =
        node.object_value === null || node.object_value === undefined
          ? ""
          : formatClaimValue(node.object_value);
      const label = `${node.predicate.replace(/_/g, " ")}${val ? `: ${val}` : ""}`.slice(0, 30);

      return {
        id: node.claim_id,
        cx: pt.cx,
        cy: pt.cy,
        r: 5.5 + prob * 2.5,
        color: meta.color,
        label,
        status: node.status,
        visibleAtView: node.visible_at_view,
        probability: prob,
      };
    });

    const nodeMap = new Map(pNodes.map((n) => [n.id, n]));
    const pEdges: PositionedEdge[] = [];
    edges.forEach((edge, idx) => {
      const src = nodeMap.get(edge.src_id);
      const dst = nodeMap.get(edge.dst_id);
      if (!src || !dst) return;
      pEdges.push({
        id: edge.id || `${edge.src_id}_${edge.edge_type}_${edge.dst_id}_${idx}`,
        src: src.id,
        dst: dst.id,
        x1: src.cx,
        y1: src.cy,
        x2: dst.cx,
        y2: dst.cy,
        color: getEdgeColor(edge.edge_type, isDark),
        width: edge.edge_type === "CONTRADICTS" || edge.edge_type === "INVALIDATES" ? 2 : 1.25,
        edgeType: edge.edge_type,
      });
    });

    return { positionedNodes: pNodes, positionedEdges: pEdges };
  }, [nodes, edges, isDark]);

  const hasHighlights = Boolean(highlightedIds && highlightedIds.size > 0);
  const focusId = hoveredId ?? selectedClaimId;
  const connectedIds = useMemo(() => {
    const s = new Set<string>();
    if (!focusId) return s;
    s.add(focusId);
    for (const e of positionedEdges) {
      if (e.src === focusId) s.add(e.dst);
      if (e.dst === focusId) s.add(e.src);
    }
    return s;
  }, [focusId, positionedEdges]);

  return (
    <div className="relative h-full w-full min-h-[260px] overflow-hidden bg-[var(--bg-canvas)]">
      {nodes.length === 0 ? (
        <div className="flex h-full min-h-[260px] items-center justify-center p-8 text-center text-xs text-[var(--ink-muted)]">
          Facts and relationships appear here live as you chat.
        </div>
      ) : (
        <svg
          viewBox="0 0 800 420"
          className="h-full w-full select-none"
          role="img"
          aria-label="Live Memory Graph View"
        >
          <defs>
            <marker
              id="mm-arrow"
              viewBox="0 0 10 10"
              refX="14"
              refY="5"
              markerWidth="5"
              markerHeight="5"
              orient="auto-start-reverse"
            >
              <path d="M 0 1 L 8 5 L 0 9 z" fill={isDark ? "#52525B" : "#A1A1AA"} />
            </marker>
          </defs>

          <g transform={`translate(${400 * (1 - zoom)}, ${210 * (1 - zoom)}) scale(${zoom})`}>
            {/* Edges */}
            {positionedEdges.map((edge) => {
              const isRelated = focusId ? edge.src === focusId || edge.dst === focusId : false;
              const dimmed = focusId !== null && !isRelated;
              return (
                <line
                  key={edge.id}
                  x1={edge.x1}
                  y1={edge.y1}
                  x2={edge.x2}
                  y2={edge.y2}
                  stroke={edge.color}
                  strokeOpacity={dimmed ? 0.18 : isRelated ? 0.95 : 0.65}
                  strokeWidth={isRelated ? edge.width + 0.6 : edge.width}
                  markerEnd="url(#mm-arrow)"
                />
              );
            })}

            {/* Nodes */}
            {positionedNodes.map((node, idx) => {
              const isSelected = selectedClaimId === node.id;
              const isHovered = hoveredId === node.id;
              const isTouched = hasHighlights && highlightedIds!.has(node.id);
              const isConnected = focusId !== null && connectedIds.has(node.id);
              const dimmed =
                !node.visibleAtView ||
                (hoveredId !== null && !isConnected) ||
                (!hoveredId && hasHighlights && !isTouched && !isSelected);

              const showLabel =
                isSelected ||
                isHovered ||
                isTouched ||
                node.status === "DISPUTED" ||
                node.status === "STALE_DEPENDENCY" ||
                (positionedNodes.length <= 22 && idx % 2 === 0);

              const r = isSelected || isHovered ? node.r + 3 : isTouched ? node.r + 1.5 : node.r;

              return (
                <g
                  key={node.id}
                  className="cursor-pointer"
                  onMouseEnter={() => setHoveredId(node.id)}
                  onMouseLeave={() => setHoveredId((prev) => (prev === node.id ? null : prev))}
                  onClick={() => onSelectClaim(node.id)}
                >
                  {isSelected || isTouched ? (
                    <circle
                      cx={node.cx}
                      cy={node.cy}
                      r={r + 4.5}
                      fill="none"
                      stroke={isSelected ? (isDark ? "#FAFAFA" : "#111113") : node.color}
                      strokeOpacity={0.45}
                      strokeWidth={1.5}
                    />
                  ) : null}
                  <circle
                    cx={node.cx}
                    cy={node.cy}
                    r={r}
                    fill={node.color}
                    fillOpacity={dimmed ? 0.28 : 0.95}
                    stroke={isDark ? "#09090B" : "#FFFFFF"}
                    strokeWidth={1.5}
                  >
                    <title>{node.label}</title>
                  </circle>

                  {showLabel ? (
                    <text
                      x={node.cx}
                      y={node.cy - r - 6}
                      textAnchor="middle"
                      fontSize={10.5}
                      fontWeight={isSelected || isHovered || isTouched ? 600 : 400}
                      opacity={dimmed ? 0.35 : 0.92}
                      stroke={isDark ? "#09090B" : "#FAFAFA"}
                      strokeWidth={3.5}
                      paintOrder="stroke"
                      fill={
                        isSelected || isHovered
                          ? isDark
                            ? "#FAFAFA"
                            : "#111113"
                          : isDark
                            ? "#D4D4D8"
                            : "#3F3F46"
                      }
                    >
                      {node.label.slice(0, 26)}
                    </text>
                  ) : null}
                </g>
              );
            })}
          </g>
        </svg>
      )}

      {nodes.length > 0 ? (
        <div className="absolute right-3 top-3 z-10 flex flex-col gap-0.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)]/95 p-0.5">
          <button
            type="button"
            title="Zoom in"
            aria-label="Zoom in graph"
            onClick={() => setZoom((z) => Math.min(2.6, Number((z * 1.2).toFixed(2))))}
            className="rounded p-1 text-[var(--ink-secondary)] transition hover:bg-[var(--bg-subtle)] hover:text-[var(--ink-primary)]"
          >
            <ZoomIn className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            title="Zoom out"
            aria-label="Zoom out graph"
            onClick={() => setZoom((z) => Math.max(0.6, Number((z / 1.2).toFixed(2))))}
            className="rounded p-1 text-[var(--ink-secondary)] transition hover:bg-[var(--bg-subtle)] hover:text-[var(--ink-primary)]"
          >
            <ZoomOut className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            title="Reset zoom"
            aria-label="Reset graph camera"
            onClick={() => setZoom(1)}
            className="rounded p-1 text-[var(--ink-secondary)] transition hover:bg-[var(--bg-subtle)] hover:text-[var(--ink-primary)]"
          >
            <Maximize2 className="h-3.5 w-3.5" />
          </button>
        </div>
      ) : null}
    </div>
  );
}
