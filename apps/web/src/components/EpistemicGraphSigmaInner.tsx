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
  DEPENDS_ON: "#93C5FD",
  INVALIDATES: "#F59E0B",
  REINSTATES: "#0F766E",
  SUPERSEDES: "#CBD5E1",
  SUPERSEDES_HIST: "#E2E8F0",
  MODIFIES: "#60A5FA",
  CONTRADICTS: "#E11D48",
  RETRACTED_BY: "#DC2626",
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
        : formatClaimValue(node.object_value);
    const label = `${node.predicate.replace(/_/g, " ")}${shortObj ? `: ${shortObj}` : ""}`.slice(0, 34);

    graph.addNode(node.claim_id, {
      x: Math.cos(angle) * radius + (idx % 3) * 0.25,
      y: Math.sin(angle) * radius + ((idx + 1) % 3) * 0.25,
      size: 4 + prob * 4.5,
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
      color: EDGE_COLOR_MAP[edge.edge_type] ?? "#CBD5E1",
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
          labelRenderedSizeThreshold: 9,
          labelDensity: 0.45,
          minCameraRatio: 0.25,
          maxCameraRatio: 4,
        },
        styles: {
          nodes: {
            ...DEFAULT_STYLES.nodes,
            labelColor: "#14171C",
            backdropColor: "#FFFFFF",
            backdropBorderColor: "#E5E7EB",
            backdropBorderWidth: 1,
            backdropPadding: 4,
            backdropCornerRadius: 4,
          },
          edges: {
            ...DEFAULT_STYLES.edges,
            labelColor: "#5B616E",
          },
        },
        nodeReducer: (key, data, attrs) => {
          const isSelected = selectedRef.current === key;
          const hl = highlightedRef.current;
          const isHighlighted = hl && hl.size > 0 ? hl.has(key) : true;
          const dimByView = !attrs.visibleAtView;

          return {
            ...data,
            color: isSelected ? "#1D4ED8" : attrs.color,
            size: isSelected ? attrs.size + 4 : attrs.size,
            opacity: dimByView ? 0.25 : isHighlighted ? 1 : 0.3,
            labelColor: isSelected ? "#1D4ED8" : "#14171C",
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
  }, [layoutData, nodes.length]);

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
      const cx = 70 + ((p.x - minX) / spanX) * 660;
      const cy = 50 + ((p.y - minY) / spanY) * 340;
      map.set(p.id, { cx, cy });
    }
    return { map };
  }, [layoutData.positionedNodes]);

  return (
    <div className="relative h-full w-full min-h-[480px] overflow-hidden rounded-xl border border-[#E5E7EB] bg-[#FAFBFD]">
      {nodes.length === 0 ? (
        <div className="flex h-full min-h-[480px] items-center justify-center p-8 text-center text-sm text-[#5B616E]">
          No beliefs in this view yet. Load the companion demo or add an observation to explore relationships.
        </div>
      ) : useSvgFallback ? (
        <div className="relative h-full w-full min-h-[480px]">
          <svg
            viewBox="0 0 800 440"
            className="h-full w-full select-none"
            role="img"
            aria-label="Epistemic Graph View"
          >
            <g transform={`translate(${400 * (1 - svgZoom)}, ${220 * (1 - svgZoom)}) scale(${svgZoom})`}>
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
                const r = Math.max(5.5, node.size * 0.95);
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
                        r={r + 4.5}
                        fill="none"
                        stroke="#1D4ED8"
                        strokeWidth={2}
                      />
                    ) : null}
                    <circle
                      cx={pt.cx}
                      cy={pt.cy}
                      r={r}
                      fill={isSelected ? "#1D4ED8" : node.color}
                      fillOpacity={node.visibleAtView ? 0.92 : 0.28}
                      stroke="#FFFFFF"
                      strokeWidth={1.5}
                    />
                    {(node.visibleAtView || isSelected) ? (
                      <text
                        x={pt.cx + r + 5}
                        y={pt.cy + 3}
                        className={`text-[9.5px] ${
                          isSelected ? "fill-[#1D4ED8] font-semibold" : "fill-[#374151] font-medium"
                        }`}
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
        <div ref={containerRef} className="h-full w-full min-h-[480px]" />
      )}

      {nodes.length > 0 ? (
        <div className="absolute right-3 top-3 z-10 flex flex-col gap-1 rounded-lg border border-[#E5E7EB] bg-white/95 p-1 shadow-xs">
          <button
            type="button"
            title="Zoom in"
            aria-label="Zoom in graph"
            onClick={() => handleZoom(1.25)}
            className="rounded p-1.5 text-[#5B616E] transition hover:bg-[#F3F4F6] hover:text-[#14171C]"
          >
            <ZoomIn className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            title="Zoom out"
            aria-label="Zoom out graph"
            onClick={() => handleZoom(0.8)}
            className="rounded p-1.5 text-[#5B616E] transition hover:bg-[#F3F4F6] hover:text-[#14171C]"
          >
            <ZoomOut className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            title="Reset camera"
            aria-label="Reset graph camera"
            onClick={handleResetCamera}
            className="rounded p-1.5 text-[#5B616E] transition hover:bg-[#F3F4F6] hover:text-[#14171C]"
          >
            <Maximize2 className="h-3.5 w-3.5" />
          </button>
        </div>
      ) : null}
    </div>
  );
}
