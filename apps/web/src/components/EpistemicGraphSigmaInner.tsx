"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import { MultiDirectedGraph } from "graphology";
import forceAtlas2 from "graphology-layout-forceatlas2";
import Sigma, { DEFAULT_STYLES } from "sigma";
import { Maximize2, ZoomIn, ZoomOut } from "lucide-react";
import { getStatusMeta } from "@/lib/epistemic";
import type { ClaimStatus, GraphEdge, GraphNode } from "@/lib/types";

interface EpistemicGraphSigmaInnerProps {
  nodes: GraphNode[];
  edges: GraphEdge[];
  selectedClaimId: string | null;
  onSelectClaim: (claimId: string) => void;
  highlightedIds?: Set<string>;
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

const EDGE_COLOR_MAP: Record<string, string> = {
  DEPENDS_ON: "#38bdf8",
  INVALIDATES: "#f59e0b",
  REINSTATES: "#2dd4bf",
  SUPERSEDES: "#64748b",
  SUPERSEDES_HIST: "#475569",
  MODIFIES: "#60a5fa",
  CONTRADICTS: "#fb7185",
  RETRACTED_BY: "#ef4444",
};

function canCreateWebGL2(): boolean {
  if (typeof document === "undefined") return false;
  try {
    const canvas = document.createElement("canvas");
    return Boolean(canvas.getContext("webgl2"));
  } catch {
    return false;
  }
}

function buildLayoutGraph(nodes: GraphNode[], edges: GraphEdge[]) {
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
        : String(node.object_value);
    const label = `${node.predicate}${shortObj ? `: ${shortObj}` : ""}`.slice(0, 36);

    graph.addNode(node.claim_id, {
      x: Math.cos(angle) * radius + (idx % 3) * 0.25,
      y: Math.sin(angle) * radius + ((idx + 1) % 3) * 0.25,
      size: 6 + prob * 11,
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
      color: EDGE_COLOR_MAP[edge.edge_type] ?? "#475569",
      size: edge.edge_type === "CONTRADICTS" || edge.edge_type === "INVALIDATES" ? 2.2 : 1.3,
      label: edge.edge_type,
      edgeType: edge.edge_type,
    });
  });

  if (graph.order > 2) {
    try {
      forceAtlas2.assign(graph, {
        iterations: 80,
        settings: {
          gravity: 1.2,
          scalingRatio: 4.5,
          barnesHutOptimize: graph.order > 40,
          slowDown: 2,
        },
      });
    } catch {
      // Keep deterministic circular layout if ForceAtlas2 encounters degenerate inputs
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
    const graph = buildLayoutGraph(nodes, edges);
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
  }, [nodes, edges]);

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
          labelRenderedSizeThreshold: 4,
          labelDensity: 0.85,
          minCameraRatio: 0.2,
          maxCameraRatio: 4,
        },
        styles: {
          nodes: {
            ...DEFAULT_STYLES.nodes,
            labelColor: "#e2e8f0",
            backdropColor: "#0c1320",
            backdropBorderColor: "#334155",
            backdropBorderWidth: 1,
            backdropPadding: 5,
            backdropCornerRadius: 4,
          },
          edges: {
            ...DEFAULT_STYLES.edges,
            labelColor: "#94a3b8",
          },
        },
        nodeReducer: (key, data, attrs) => {
          const isSelected = selectedRef.current === key;
          const hl = highlightedRef.current;
          const isHighlighted = hl && hl.size > 0 ? hl.has(key) : true;
          const dimByView = !attrs.visibleAtView;

          return {
            ...data,
            color: isSelected ? "#ffffff" : attrs.color,
            size: isSelected ? attrs.size + 4 : attrs.size,
            opacity: dimByView ? 0.28 : isHighlighted ? 1 : 0.3,
            labelColor: isSelected ? "#22d3ee" : "#e2e8f0",
            labelVisibility: isSelected ? "visible" : "auto",
            zIndex: isSelected ? 10 : attrs.visibleAtView ? 2 : 0,
            cursor: "pointer",
          };
        },
        edgeReducer: (_key, data, attrs) => {
          return {
            ...data,
            color: attrs.color,
            size: attrs.size,
            opacity: 0.72,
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
  }, [layoutData, nodes.length]);

  // Trigger fast visual refresh when selection or highlight changes without rebuilding Sigma instance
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

  // Compute SVG fallback viewport projection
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
      const cx = 70 + ((p.x - minX) / spanX) * 660;
      const cy = 50 + ((p.y - minY) / spanY) * 340;
      map.set(p.id, { cx, cy });
    }
    return { map };
  }, [layoutData.positionedNodes]);

  return (
    <div className="relative h-full w-full min-h-[380px] overflow-hidden rounded-xl border border-slate-800/90 bg-[#060a11]">
      {nodes.length === 0 ? (
        <div className="flex h-full min-h-[380px] items-center justify-center p-6 text-center text-xs text-slate-400">
          No epistemic claims in the current graph view. Load a scenario or ingest an observation to
          visualize the belief network.
        </div>
      ) : useSvgFallback ? (
        <div className="relative h-full w-full min-h-[380px]">
          <svg
            viewBox="0 0 800 440"
            className="h-full w-full select-none"
            role="img"
            aria-label="Epistemic Graph Fallback View"
          >
            <g transform={`translate(${400 * (1 - svgZoom)}, ${220 * (1 - svgZoom)}) scale(${svgZoom})`}>
              {layoutData.positionedEdges.map((edge) => {
                const s = svgProjection.map.get(edge.src);
                const t = svgProjection.map.get(edge.dst);
                if (!s || !t) return null;
                return (
                  <g key={edge.id}>
                    <line
                      x1={s.cx}
                      y1={s.cy}
                      x2={t.cx}
                      y2={t.cy}
                      stroke={edge.color}
                      strokeOpacity={0.65}
                      strokeWidth={edge.size}
                    />
                  </g>
                );
              })}

              {layoutData.positionedNodes.map((node) => {
                const pt = svgProjection.map.get(node.id);
                if (!pt) return null;
                const isSelected = selectedClaimId === node.id;
                const r = Math.max(7, node.size * 1.15);
                return (
                  <g
                    key={node.id}
                    className="cursor-pointer"
                    onClick={() => onSelectClaim(node.id)}
                  >
                    {isSelected ? (
                      <circle
                        cx={pt.cx}
                        cy={pt.cy}
                        r={r + 5}
                        fill="none"
                        stroke="#22d3ee"
                        strokeWidth={2}
                      />
                    ) : null}
                    <circle
                      cx={pt.cx}
                      cy={pt.cy}
                      r={r}
                      fill={node.color}
                      fillOpacity={node.visibleAtView ? 0.92 : 0.3}
                      stroke="#070b12"
                      strokeWidth={1.5}
                    />
                    <text
                      x={pt.cx + r + 5}
                      y={pt.cy + 3}
                      className="fill-slate-200 text-[10px] font-medium"
                    >
                      {node.label.slice(0, 28)}
                    </text>
                  </g>
                );
              })}
            </g>
          </svg>
          <span className="absolute bottom-2 left-2 rounded border border-slate-700 bg-slate-900/90 px-2 py-0.5 font-mono text-[10px] text-slate-400">
            SVG Fallback Mode
          </span>
        </div>
      ) : (
        <div ref={containerRef} className="h-full w-full min-h-[380px]" />
      )}

      {/* Zoom & Reset Controls */}
      {nodes.length > 0 ? (
        <div className="absolute right-2.5 top-2.5 z-10 flex flex-col gap-1 rounded-lg border border-slate-800 bg-[#0b1220]/90 p-1 backdrop-blur">
          <button
            type="button"
            title="Zoom in"
            aria-label="Zoom in graph"
            onClick={() => handleZoom(1.25)}
            className="rounded p-1.5 text-slate-300 transition hover:bg-slate-800 hover:text-cyan-300"
          >
            <ZoomIn className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            title="Zoom out"
            aria-label="Zoom out graph"
            onClick={() => handleZoom(0.8)}
            className="rounded p-1.5 text-slate-300 transition hover:bg-slate-800 hover:text-cyan-300"
          >
            <ZoomOut className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            title="Reset camera"
            aria-label="Reset graph camera"
            onClick={handleResetCamera}
            className="rounded p-1.5 text-slate-300 transition hover:bg-slate-800 hover:text-cyan-300"
          >
            <Maximize2 className="h-3.5 w-3.5" />
          </button>
        </div>
      ) : null}
    </div>
  );
}
