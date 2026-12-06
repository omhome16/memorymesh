"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import { MultiDirectedGraph } from "graphology";
import forceAtlas2 from "graphology-layout-forceatlas2";
import Sigma, { DEFAULT_STYLES } from "sigma";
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

interface NodeAttrs {
  x: number;
  y: number;
  size: number;
  color: string;
  label: string;
  status: ClaimStatus;
  visibleAtView: boolean;
  probability: number;
}

interface EdgeAttrs {
  color: string;
  size: number;
  label: string;
  edgeType: string;
}

function getEdgeColor(edgeType: string, isDark: boolean): string {
  const map: Record<string, string> = isDark
    ? {
        DEPENDS_ON: "#60A5FA",
        INVALIDATES: "#F59E0B",
        REINSTATES: "#10B981",
        SUPERSEDES: "#4B5563",
        SUPERSEDES_HIST: "#374151",
        MODIFIES: "#3B82F6",
        CONTRADICTS: "#FB7185",
        RETRACTED_BY: "#EF4444",
      }
    : {
        DEPENDS_ON: "#93C5FD",
        INVALIDATES: "#F59E0B",
        REINSTATES: "#0F766E",
        SUPERSEDES: "#CBD5E1",
        SUPERSEDES_HIST: "#E2E8F0",
        MODIFIES: "#60A5FA",
        CONTRADICTS: "#E11D48",
        RETRACTED_BY: "#DC2626",
      };
  return map[edgeType] ?? (isDark ? "#4B5563" : "#CBD5E1");
}

function canCreateWebGL2(): boolean {
  if (typeof document === "undefined") return false;
  try {
    const canvas = document.createElement("canvas");
    return Boolean(canvas.getContext("webgl2"));
  } catch {
    return false;
  }
}

function buildLayoutGraph(nodes: GraphNode[], edges: GraphEdge[], isDark: boolean) {
  const graph = new MultiDirectedGraph<NodeAttrs, EdgeAttrs>();
  const count = Math.max(1, nodes.length);
  const radius = Math.max(4, Math.sqrt(count) * 2.4);

  nodes.forEach((node, idx) => {
    const angle = (2 * Math.PI * idx) / count;
    const prob = Math.max(0.05, Math.min(1, Number(node.projected_probability ?? 0.5)));
    const meta = getStatusMeta(node.status);
    const shortObj =
      node.object_value === null || node.object_value === undefined
        ? ""
        : formatClaimValue(node.object_value);
    const label = `${node.predicate.replace(/_/g, " ")}${shortObj ? `: ${shortObj}` : ""}`.slice(0, 32);

    graph.addNode(node.claim_id, {
      x: Math.cos(angle) * radius + (idx % 3) * 0.25,
      y: Math.sin(angle) * radius + ((idx + 1) % 3) * 0.25,
      size: 4.5 + prob * 4.5,
      color: meta.color,
      label,
      status: node.status,
      visibleAtView: node.visible_at_view,
      probability: prob,
    });
  });

  edges.forEach((edge, idx) => {
    if (!graph.hasNode(edge.src_id) || !graph.hasNode(edge.dst_id)) {
      return;
    }
    const key = edge.id || `${edge.src_id}_${edge.edge_type}_${edge.dst_id}_${idx}`;
    if (graph.hasEdge(key)) {
      return;
    }
    graph.addEdgeWithKey(key, edge.src_id, edge.dst_id, {
      color: getEdgeColor(edge.edge_type, isDark),
      size: edge.edge_type === "CONTRADICTS" || edge.edge_type === "INVALIDATES" ? 2 : 1.2,
      label: edge.edge_type,
      edgeType: edge.edge_type,
    });
  });

  if (graph.order > 2) {
    try {
      forceAtlas2.assign(graph, {
        iterations: 110,
        settings: {
          gravity: 0.7,
          scalingRatio: 11,
          barnesHutOptimize: graph.order > 40,
          slowDown: 2,
        },
      });
    } catch {
      // Keep deterministic circular layout on degenerate cases
    }
  }

  return graph;
}

export function EpistemicGraphSigmaInner({
  nodes,
  edges,
  selectedClaimId,
  onSelectClaim,
  highlightedIds,
  isDark = false,
}: EpistemicGraphSigmaInnerProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const sigmaRef = useRef<Sigma<NodeAttrs, EdgeAttrs> | null>(null);
  const [useSvgFallback, setUseSvgFallback] = useState(false);
  const [svgZoom, setSvgZoom] = useState(1);

  const selectedRef = useRef<string | null>(selectedClaimId);
  selectedRef.current = selectedClaimId;
  const highlightedRef = useRef<Set<string> | undefined>(highlightedIds);
  highlightedRef.current = highlightedIds;
  const onSelectRef = useRef(onSelectClaim);
  onSelectRef.current = onSelectClaim;

  const layoutData = useMemo(() => {
    const graph = buildLayoutGraph(nodes, edges, isDark);
    const positionedNodes = graph.mapNodes((key, attrs) => ({
      id: key,
      ...attrs,
    }));
    const positionedEdges = graph.mapEdges((key, attrs, src, dst) => ({
      id: key,
      src,
      dst,
      ...attrs,
    }));
    return { graph, positionedNodes, positionedEdges };
  }, [nodes, edges, isDark]);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    if (!canCreateWebGL2()) {
      setUseSvgFallback(true);
      return;
    }

    if (nodes.length === 0) {
      if (sigmaRef.current) {
        sigmaRef.current.kill();
        sigmaRef.current = null;
      }
      return;
    }

    let instance: Sigma<NodeAttrs, EdgeAttrs> | null = null;
    try {
      instance = new Sigma<NodeAttrs, EdgeAttrs>(layoutData.graph, container, {
        settings: {
          allowInvalidContainer: true,
          renderLabels: true,
          renderEdgeLabels: false,
          labelRenderedSizeThreshold: 8,
          labelDensity: 0.45,
          minCameraRatio: 0.25,
          maxCameraRatio: 4,
        },
        styles: {
          nodes: {
            ...DEFAULT_STYLES.nodes,
            labelColor: isDark ? "#F3F4F6" : "#14171C",
            backdropColor: isDark ? "#14171F" : "#FFFFFF",
            backdropBorderColor: isDark ? "#272C39" : "#E5E7EB",
            backdropBorderWidth: 1,
            backdropPadding: 4,
            backdropCornerRadius: 4,
          },
          edges: {
            ...DEFAULT_STYLES.edges,
            labelColor: isDark ? "#9CA3AF" : "#5B616E",
          },
        },
        nodeReducer: (key, data, attrs) => {
          const isSelected = selectedRef.current === key;
          const hl = highlightedRef.current;
          const hasHighlights = Boolean(hl && hl.size > 0);
          const isTouchedInTurn = hasHighlights && hl!.has(key);
          const dimByView = !attrs.visibleAtView;

          return {
            ...data,
            color: isSelected
              ? isDark
                ? "#3B82F6"
                : "#1D4ED8"
              : attrs.color,
            size: isSelected || isTouchedInTurn ? attrs.size + 4 : attrs.size,
            opacity: dimByView ? 0.25 : hasHighlights ? (isTouchedInTurn || isSelected ? 1 : 0.42) : 1,
            labelColor: isSelected || isTouchedInTurn ? (isDark ? "#60A5FA" : "#1D4ED8") : (isDark ? "#E5E7EB" : "#14171C"),
            labelVisibility: isSelected || isTouchedInTurn ? "visible" : "auto",
            zIndex: isSelected ? 10 : isTouchedInTurn ? 6 : attrs.visibleAtView ? 2 : 0,
            cursor: "pointer",
          };
        },
        edgeReducer: (_key, data, attrs) => {
          return {
            ...data,
            color: attrs.color,
            size: attrs.size,
            opacity: 0.78,
          };
        },
      });

      instance.on("clickNode", ({ node }) => {
        onSelectRef.current(node);
      });

      sigmaRef.current = instance;
      setUseSvgFallback(false);
    } catch {
      setUseSvgFallback(true);
      if (instance) {
        instance.kill();
      }
      sigmaRef.current = null;
    }

    return () => {
      if (instance) {
        instance.kill();
      }
      if (sigmaRef.current === instance) {
        sigmaRef.current = null;
      }
    };
  }, [layoutData, nodes.length, isDark]);

  useEffect(() => {
    if (sigmaRef.current) {
      sigmaRef.current.refresh();
    }
  }, [selectedClaimId, highlightedIds]);

  function handleZoom(factor: number) {
    if (useSvgFallback) {
      setSvgZoom((prev) => Math.max(0.5, Math.min(2.8, prev * factor)));
      return;
    }
    const cam = sigmaRef.current?.getCamera();
    if (!cam) return;
    if (factor > 1) {
      void cam.zoomIn({ duration: 180 });
    } else {
      void cam.zoomOut({ duration: 180 });
    }
  }

  function handleResetCamera() {
    if (useSvgFallback) {
      setSvgZoom(1);
      return;
    }
    const cam = sigmaRef.current?.getCamera();
    if (!cam) return;
    void cam.reset({ duration: 220 });
  }

  const svgProjection = useMemo(() => {
    const pts = layoutData.positionedNodes;
    if (pts.length === 0) {
      return { map: new Map<string, { cx: number; cy: number }>() };
    }
    let minX = pts[0].x;
    let maxX = pts[0].x;
    let minY = pts[0].y;
    let maxY = pts[0].y;
    for (const p of pts) {
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.y > maxY) maxY = p.y;
    }
    const spanX = Math.max(1, maxX - minX);
    const spanY = Math.max(1, maxY - minY);
    const map = new Map<string, { cx: number; cy: number }>();
    for (const p of pts) {
      const cx = 65 + ((p.x - minX) / spanX) * 650;
      const cy = 45 + ((p.y - minY) / spanY) * 330;
      map.set(p.id, { cx, cy });
    }
    return { map };
  }, [layoutData.positionedNodes]);

  const hasHighlights = Boolean(highlightedIds && highlightedIds.size > 0);

  return (
    <div className="relative h-full w-full min-h-[280px] overflow-hidden rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-hover)]">
      {nodes.length === 0 ? (
        <div className="flex h-full min-h-[280px] items-center justify-center p-8 text-center text-xs text-[var(--ink-secondary)]">
          Your knowledge graph grows live here as you talk with MemoryMesh on the left.
        </div>
      ) : useSvgFallback ? (
        <div className="relative h-full w-full min-h-[280px]">
          <svg
            viewBox="0 0 800 420"
            className="h-full w-full select-none"
            role="img"
            aria-label="Live Memory Graph View"
          >
            <g transform={`translate(${400 * (1 - svgZoom)}, ${210 * (1 - svgZoom)}) scale(${svgZoom})`}>
              {layoutData.positionedEdges.map((edge) => {
                const s = svgProjection.map.get(edge.src);
                const t = svgProjection.map.get(edge.dst);
                if (!s || !t) return null;
                return (
                  <line
                    key={edge.id}
                    x1={s.cx}
                    y1={s.cy}
                    x2={t.cx}
                    y2={t.cy}
                    stroke={edge.color}
                    strokeOpacity={0.75}
                    strokeWidth={edge.size}
                  />
                );
              })}

              {layoutData.positionedNodes.map((node) => {
                const pt = svgProjection.map.get(node.id);
                if (!pt) return null;
                const isSelected = selectedClaimId === node.id;
                const isTouched = hasHighlights && highlightedIds!.has(node.id);
                const r = Math.max(5.5, node.size * 0.95);
                return (
                  <g
                    key={node.id}
                    className="cursor-pointer"
                    onClick={() => onSelectClaim(node.id)}
                  >
                    {isSelected || isTouched ? (
                      <circle
                        cx={pt.cx}
                        cy={pt.cy}
                        r={r + 5}
                        fill="none"
                        stroke={isSelected ? "#3B82F6" : "#10B981"}
                        strokeWidth={isSelected ? 2 : 1.5}
                      />
                    ) : null}
                    <circle
                      cx={pt.cx}
                      cy={pt.cy}
                      r={r}
                      fill={isSelected ? "#3B82F6" : node.color}
                      fillOpacity={node.visibleAtView ? (hasHighlights && !isTouched && !isSelected ? 0.45 : 0.92) : 0.25}
                      stroke={isDark ? "#14171F" : "#FFFFFF"}
                      strokeWidth={1.5}
                    />
                    {(node.visibleAtView || isSelected || isTouched) ? (
                      <text
                        x={pt.cx + r + 5}
                        y={pt.cy + 3}
                        className="text-[9.5px] font-medium"
                        fill={
                          isSelected || isTouched
                            ? isDark
                              ? "#60A5FA"
                              : "#1D4ED8"
                            : isDark
                              ? "#D1D5DB"
                              : "#374151"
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
        </div>
      ) : (
        <div ref={containerRef} className="h-full w-full min-h-[280px]" />
      )}

      {nodes.length > 0 ? (
        <div className="absolute right-2.5 top-2.5 z-10 flex flex-col gap-1 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)]/95 p-1 shadow-xs">
          <button
            type="button"
            title="Zoom in"
            aria-label="Zoom in graph"
            onClick={() => handleZoom(1.25)}
            className="rounded p-1 text-[var(--ink-secondary)] transition hover:bg-[var(--bg-subtle)] hover:text-[var(--ink-primary)]"
          >
            <ZoomIn className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            title="Zoom out"
            aria-label="Zoom out graph"
            onClick={() => handleZoom(0.8)}
            className="rounded p-1 text-[var(--ink-secondary)] transition hover:bg-[var(--bg-subtle)] hover:text-[var(--ink-primary)]"
          >
            <ZoomOut className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            title="Reset camera"
            aria-label="Reset graph camera"
            onClick={handleResetCamera}
            className="rounded p-1 text-[var(--ink-secondary)] transition hover:bg-[var(--bg-subtle)] hover:text-[var(--ink-primary)]"
          >
            <Maximize2 className="h-3.5 w-3.5" />
          </button>
        </div>
      ) : null}
    </div>
  );
}
