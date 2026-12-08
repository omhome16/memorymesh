"use client";

import React, { useMemo, useRef, useState } from "react";
import { MultiDirectedGraph } from "graphology";
import forceAtlas2 from "graphology-layout-forceatlas2";
import { Maximize2, RotateCcw, ZoomIn, ZoomOut } from "lucide-react";
import { formatClaimValue, getStatusMeta } from "@/lib/epistemic";
import type { ClaimStatus, EntityRecord, GraphEdge, GraphNode } from "@/lib/types";

interface EpistemicGraphSigmaInnerProps {
  nodes: GraphNode[];
  allNodes?: GraphNode[];
  edges: GraphEdge[];
  entities?: EntityRecord[];
  selectedClaimId: string | null;
  onSelectClaim: (claimId: string) => void;
  highlightedIds?: Set<string>;
  showProvenance?: boolean;
  isFullscreen?: boolean;
  isDark?: boolean;
}

interface RenderNode {
  id: string;
  kind: "hub" | "claim" | "provenance";
  claimId: string | null;
  cx: number;
  cy: number;
  r: number;
  color: string;
  label: string;
  fullText: string;
  subLabel: string;
  status: ClaimStatus | "HUB" | "PROVENANCE";
  visibleAtView: boolean;
  probability: number;
  predicateLabel: string;
  sourceId: string;
  scopeLabel: string;
}

interface RenderEdge {
  id: string;
  src: string;
  dst: string;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  color: string;
  width: number;
  dashed: boolean;
  label: string;
  edgeKind: string;
}

const VIEW_W = 1000;
const VIEW_H = 520;

function statusColor(status: ClaimStatus, isDark: boolean): string {
  switch (status) {
    case "ACTIVE":
      return isDark ? "#a6c37c" : "#5f7042";
    case "MODIFIED":
      return isDark ? "#60A5FA" : "#2563EB";
    case "SUPERSEDED":
      return isDark ? "#94A3B8" : "#64748B";
    case "DISPUTED":
      return isDark ? "#F59E0B" : "#D97706";
    case "STALE_DEPENDENCY":
      return isDark ? "#FB923C" : "#EA580C";
    case "REJECTED":
      return isDark ? "#EF4444" : "#DC2626";
    default:
      return isDark ? "#94A3B8" : "#64748B";
  }
}

function getRelEdgeColor(edgeType: string, isDark: boolean): string {
  const map: Record<string, string> = isDark
    ? {
        DEPENDS_ON: "#60A5FA",
        INVALIDATES: "#FB923C",
        REINSTATES: "#10B981",
        SUPERSEDES: "#94A3B8",
        SUPERSEDES_HIST: "#94A3B8",
        MODIFIES: "#60A5FA",
        CONTRADICTS: "#F59E0B",
        RETRACTED_BY: "#EF4444",
      }
    : {
        DEPENDS_ON: "#2563EB",
        INVALIDATES: "#EA580C",
        REINSTATES: "#059669",
        SUPERSEDES: "#64748B",
        SUPERSEDES_HIST: "#64748B",
        MODIFIES: "#2563EB",
        CONTRADICTS: "#D97706",
        RETRACTED_BY: "#DC2626",
      };
  return map[edgeType] ?? (isDark ? "#94A3B8" : "#52525B");
}

function formatEdgeLabelForClaim(node: GraphNode): string {
  const pred = node.predicate.trim().toLowerCase();
  const dims = node.context_frame || {};
  const ctx = dims.context;
  const acct = dims.account;

  let base = pred.replace(/_/g, " ");
  if (pred === "lives_in") base = "lives in";
  else if (pred === "email") base = acct ? `${acct} email` : "email";
  else if (pred === "diet" || pred === "dietary_preference") base = ctx ? `diet · ${ctx}` : "diet";
  else if (pred === "works_at") base = "works at";
  else if (pred === "runs_runtime") base = "runs runtime";
  else if (Object.keys(dims).length > 0) {
    const scopeStr = Object.entries(dims)
      .map(([, v]) => v)
      .join(", ");
    base = `${base} · ${scopeStr}`;
  }

  if (node.status === "REJECTED") return `blocked: ${base}`;
  if (node.status === "DISPUTED") return `unconfirmed: ${base}`;
  return base;
}

function formatRelLabel(edgeType: string): string {
  switch (edgeType) {
    case "SUPERSEDES":
    case "SUPERSEDES_HIST":
      return "replaces";
    case "CONTRADICTS":
      return "conflicts with";
    case "DEPENDS_ON":
      return "depends on";
    case "INVALIDATES":
      return "puts at risk";
    case "REINSTATES":
      return "restores";
    case "MODIFIES":
      return "updates";
    default:
      return edgeType.toLowerCase().replace(/_/g, " ");
  }
}

export function EpistemicGraphSigmaInner({
  nodes,
  allNodes,
  edges,
  entities = [],
  selectedClaimId,
  onSelectClaim,
  highlightedIds,
  showProvenance = false,
  isFullscreen = false,
  isDark = false,
}: EpistemicGraphSigmaInnerProps) {
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const [hoveredId, setHoveredId] = useState<string | null>(null);
  const dragRef = useRef<{ active: boolean; startX: number; startY: number; baseX: number; baseY: number }>({
    active: false,
    startX: 0,
    startY: 0,
    baseX: 0,
    baseY: 0,
  });

  const { renderNodes, renderEdges, isReconciliation } = useMemo(() => {
    if (nodes.length === 0) {
      return { renderNodes: [] as RenderNode[], renderEdges: [] as RenderEdge[], isReconciliation: false };
    }

    const referenceNodes = allNodes && allNodes.length > 0 ? allNodes : nodes;

    // A succession can retain the recorded predecessor and its closed world interval.
    // With neither row in view, show one archived value on the map and keep both in History.
    const hiddenRevisions = new Set<string>();
    if (!showProvenance) {
      const nodesById = new Map(nodes.map((node) => [node.claim_id, node]));
      for (const edge of edges) {
        const originId = edge.properties.origin_claim_id;
        if (edge.edge_type !== "SUPERSEDES_HIST" || typeof originId !== "string") continue;
        const origin = nodesById.get(originId);
        const revision = nodesById.get(edge.dst_id);
        if (origin && revision && !origin.visible_at_view && !revision.visible_at_view) {
          hiddenRevisions.add(selectedClaimId === originId ? revision.claim_id : originId);
        }
      }
    }

    const visibleClaims = nodes.filter((n) => {
      if (!showProvenance && n.predicate === "constraint_violation") return false;
      return !hiddenRevisions.has(n.claim_id);
    });
    if (visibleClaims.length === 0) {
      return { renderNodes: [] as RenderNode[], renderEdges: [] as RenderEdge[], isReconciliation: false };
    }

    // Resolve human-friendly display name per subject_uri (prioritizing active 'name' claim like "Taylor Reed")
    const entityNameById = new Map<string, string>();
    for (const ent of entities) {
      if (ent.canonical_name) {
        entityNameById.set(ent.entity_id, ent.canonical_name);
      }
    }
    const activeNameClaimsBySubject = new Map<string, GraphNode>();
    for (const n of referenceNodes) {
      const subjId = n.subject_uri || "subject_user";
      if (n.predicate.trim().toLowerCase() === "name" && n.visible_at_view &&
          (n.status === "ACTIVE" || n.status === "MODIFIED" || n.status === "SUPERSEDED")) {
        const val = formatClaimValue(n.object_value).trim();
        if (val) {
          entityNameById.set(subjId, val);
          activeNameClaimsBySubject.set(subjId, n);
        }
      }
    }

    // Group claims by subject entity -> create a central Person / Subject hub for each group
    const claimsBySubject = new Map<string, GraphNode[]>();
    for (const c of visibleClaims) {
      const subjId = c.subject_uri || "subject_user";
      const list = claimsBySubject.get(subjId) ?? [];
      list.push(c);
      claimsBySubject.set(subjId, list);
    }

    // If a subject already has a resolved Person hub ("Taylor Reed"), omit redundant `name -> Taylor Reed` leaf
    // unless it's the ONLY node for that subject or provenance view is ON.
    const graphClaims: GraphNode[] = [];
    const hubIdToAnchorClaimId = new Map<string, string>();
    for (const [subjId, subjClaims] of claimsBySubject.entries()) {
      const hasNameHub = activeNameClaimsBySubject.has(subjId);
      const nonNameClaims = subjClaims.filter(
        (c) => !(hasNameHub && c.predicate.trim().toLowerCase() === "name"),
      );
      if (nonNameClaims.length > 0 && !showProvenance) {
        for (const c of nonNameClaims) graphClaims.push(c);
        hubIdToAnchorClaimId.set(subjId, activeNameClaimsBySubject.get(subjId)?.claim_id ?? nonNameClaims[0].claim_id);
      } else {
        for (const c of subjClaims) graphClaims.push(c);
        hubIdToAnchorClaimId.set(subjId, activeNameClaimsBySubject.get(subjId)?.claim_id ?? subjClaims[0].claim_id);
      }
    }

    // Build Graphology graph for ForceAtlas2 positioning
    const graph = new MultiDirectedGraph();
    const hubIds = Array.from(claimsBySubject.keys());
    // Sort hubs so largest subject cluster sits centered first
    hubIds.sort((a, b) => (claimsBySubject.get(b)?.length ?? 0) - (claimsBySubject.get(a)?.length ?? 0));
    const primaryHubSubjId = hubIds[0];

    hubIds.forEach((subjId, hIdx) => {
      const hubNodeId = `hub:${subjId}`;
      const angle = (2 * Math.PI * hIdx) / Math.max(1, hubIds.length);
      const hx = hubIds.length === 1 ? 0 : Math.cos(angle) * 28;
      const hy = hubIds.length === 1 ? 0 : Math.sin(angle) * 20;
      graph.addNode(hubNodeId, { x: hx, y: hy, mass: 8 });
    });

    graphClaims.forEach((claim, idx) => {
      const subjId = claim.subject_uri || "subject_user";
      const hubNodeId = `hub:${subjId}`;
      const hubAttrs = graph.getNodeAttributes(hubNodeId);
      const peers = claimsBySubject.get(subjId) ?? [];
      const localIdx = Math.max(0, peers.findIndex((p) => p.claim_id === claim.claim_id));
      const angle = (2 * Math.PI * (localIdx + 0.35)) / Math.max(1, peers.length);
      const spreadR = 26 + (idx % 2) * 8;
      graph.addNode(claim.claim_id, {
        x: Number(hubAttrs.x) + Math.cos(angle) * spreadR,
        y: Number(hubAttrs.y) + Math.sin(angle) * spreadR,
        mass: 2,
      });
      graph.addEdgeWithKey(`hub_edge:${subjId}:${claim.claim_id}`, hubNodeId, claim.claim_id);
    });

    const graphClaimSet = new Set(graphClaims.map((c) => c.claim_id));
    edges.forEach((edge, idx) => {
      if (!graphClaimSet.has(edge.src_id) || !graphClaimSet.has(edge.dst_id)) return;
      const key = `rel:${edge.id || idx}`;
      if (!graph.hasEdge(key)) {
        graph.addEdgeWithKey(key, edge.src_id, edge.dst_id);
      }
    });

    // Show the selected claim's evidence, or all evidence when requested.
    const provSourceIds = new Set<string>();
    const evidenceClaims = showProvenance ? graphClaims :
      graphClaims.filter((claim) => claim.claim_id === selectedClaimId);
    for (const claim of evidenceClaims) {
      const provId = `prov:${claim.primary_source_id || "unknown"}`;
      if (!graph.hasNode(provId)) {
        provSourceIds.add(provId);
        graph.addNode(provId, { x: -38 + provSourceIds.size * 18, y: 34, mass: 3 });
      }
      graph.addEdgeWithKey(`prov_edge:${provId}:${claim.claim_id}`, provId, claim.claim_id);
    }

    // Run fixed-iteration ForceAtlas2 layout with generous scaling so nodes spread out
    if (graph.order > 1) {
      try {
        forceAtlas2.assign(graph, {
          iterations: graph.order > 60 ? 60 : 110,
          settings: {
            gravity: 0.22,
            strongGravityMode: false,
            scalingRatio: 32,
            barnesHutOptimize: graph.order > 60,
            slowDown: 3,
          },
        });
      } catch {
        // Keep seeded radial layout cleanly
      }
    }

    // Re-center coordinate space on the primary person/entity hub
    const primaryHubPos = graph.hasNode(`hub:${primaryHubSubjId}`)
      ? graph.getNodeAttributes(`hub:${primaryHubSubjId}`)
      : { x: 0, y: 0 };
    const rawCoords = new Map<string, { x: number; y: number }>();
    graph.forEachNode((key, attrs) => {
      rawCoords.set(key, {
        x: Number(attrs.x ?? 0) - Number(primaryHubPos.x ?? 0),
        y: Number(attrs.y ?? 0) - Number(primaryHubPos.y ?? 0),
      });
    });

    let maxAbsX = 1;
    let maxAbsY = 1;
    for (const pt of rawCoords.values()) {
      maxAbsX = Math.max(maxAbsX, Math.abs(pt.x));
      maxAbsY = Math.max(maxAbsY, Math.abs(pt.y));
    }

    const padX = 140;
    const padY = 100;
    const halfW = VIEW_W / 2 - padX;
    const halfH = VIEW_H / 2 - padY;

    const coords = new Map<string, { cx: number; cy: number }>();
    for (const [id, pt] of rawCoords.entries()) {
      const cx = VIEW_W / 2 + (pt.x / maxAbsX) * halfW;
      const cy = VIEW_H / 2 + (pt.y / maxAbsY) * halfH;
      coords.set(id, { cx, cy });
    }

    // Label-aware repulsion pass so text boxes & edge badges never overlap
    const allIds = Array.from(coords.keys());
    const minSepX = 165;
    const minSepY = 76;
    for (let iter = 0; iter < (allIds.length > 60 ? 5 : 22); iter += 1) {
      for (let i = 0; i < allIds.length; i += 1) {
        for (let j = i + 1; j < allIds.length; j += 1) {
          const idA = allIds[i];
          const idB = allIds[j];
          const a = coords.get(idA)!;
          const b = coords.get(idB)!;
          const dx = b.cx - a.cx;
          const dy = b.cy - a.cy;
          if (Math.abs(dx) < minSepX && Math.abs(dy) < minSepY) {
            const normX = dx === 0 && dy === 0 ? 1 : dx / Math.max(1, Math.hypot(dx, dy));
            const normY = dx === 0 && dy === 0 ? 0.5 : dy / Math.max(1, Math.hypot(dx, dy));
            const push = 16;
            if (idA !== `hub:${primaryHubSubjId}`) {
              a.cx = Math.max(115, Math.min(VIEW_W - 115, a.cx - normX * push));
              a.cy = Math.max(60, Math.min(VIEW_H - 70, a.cy - normY * push));
            }
            if (idB !== `hub:${primaryHubSubjId}`) {
              b.cx = Math.max(115, Math.min(VIEW_W - 115, b.cx + normX * push));
              b.cy = Math.max(60, Math.min(VIEW_H - 70, b.cy + normY * push));
            }
          }
        }
      }
    }

    const replacementEdge = edges.find((edge) =>
      edge.src_id === selectedClaimId && graphClaimSet.has(edge.dst_id) &&
      (edge.edge_type === "SUPERSEDES" || edge.edge_type === "SUPERSEDES_HIST"));
    let isReconciliation = false;
    if (!showProvenance && hubIds.length === 1 && graphClaims.length <= 3 &&
        selectedClaimId && replacementEdge && evidenceClaims.length === 1) {
      isReconciliation = true;
      coords.set(`hub:${primaryHubSubjId}`, { cx: 435, cy: 105 });
      coords.set(replacementEdge.dst_id, { cx: 785, cy: 45 });
      coords.set(selectedClaimId, { cx: 785, cy: 178 });
      coords.set(`prov:${evidenceClaims[0].primary_source_id || "unknown"}`, { cx: 145, cy: 166 });
      const otherClaim = graphClaims.find((claim) =>
        claim.claim_id !== selectedClaimId && claim.claim_id !== replacementEdge.dst_id);
      if (otherClaim) coords.set(otherClaim.claim_id, { cx: 390, cy: 225 });
    }

    const rNodes: RenderNode[] = [];
    // Add Subject Hubs
    for (const subjId of hubIds) {
      const hubKey = `hub:${subjId}`;
      const pt = coords.get(hubKey) ?? { cx: VIEW_W / 2, cy: VIEW_H / 2 };
      const label = entityNameById.get(subjId) || "User";
      rNodes.push({
        id: hubKey,
        kind: "hub",
        claimId: hubIdToAnchorClaimId.get(subjId) ?? null,
        cx: pt.cx,
        cy: pt.cy,
        r: 25,
        color: isDark ? "#F4F4F5" : "#18181B",
        label,
        fullText: `${label} (central profile)`,
        subLabel: "Subject",
        status: "HUB",
        visibleAtView: true,
        probability: 1,
        predicateLabel: "Subject",
        sourceId: "",
        scopeLabel: "",
      });
    }

    // Add Claim Value Nodes (one node per value)
    for (const claim of graphClaims) {
      const pt = coords.get(claim.claim_id) ?? { cx: VIEW_W / 2, cy: VIEW_H / 2 };
      const prob = Math.max(0.08, Math.min(1, Number(claim.projected_probability ?? 0.5)));
      const rawVal =
        claim.object_value === null || claim.object_value === undefined
          ? claim.surface_text || claim.predicate
          : formatClaimValue(claim.object_value);
      const archived = !claim.visible_at_view && claim.status !== "REJECTED";
      const scopeDims = Object.entries(claim.context_frame || {})
        .map(([k, v]) => `${k}=${v}`)
        .join(", ");

      rNodes.push({
        id: claim.claim_id,
        kind: "claim",
        claimId: claim.claim_id,
        cx: pt.cx,
        cy: pt.cy,
        r: 10 + prob * 9,
        color: statusColor(archived ? "SUPERSEDED" : claim.status, isDark),
        label: rawVal,
        fullText: claim.surface_text || `${claim.predicate}: ${rawVal}`,
        subLabel: formatEdgeLabelForClaim(claim),
        status: claim.status,
        visibleAtView: claim.visible_at_view,
        probability: prob,
        predicateLabel: claim.predicate.replace(/_/g, " "),
        sourceId: claim.primary_source_id,
        scopeLabel: scopeDims || "global",
      });
    }

    for (const provId of provSourceIds) {
      const pt = coords.get(provId) ?? { cx: 140, cy: VIEW_H - 80 };
      const srcName = provId.replace(/^prov:/, "");
      rNodes.push({
        id: provId,
        kind: "provenance",
        claimId: null,
        cx: pt.cx,
        cy: pt.cy,
        r: 11,
        color: isDark ? "#e2a77e" : "#955439",
        label: `Source · ${srcName}`,
        fullText: `Source origin: ${srcName}`,
        subLabel: "Evidence",
        status: "PROVENANCE",
        visibleAtView: true,
        probability: 1,
        predicateLabel: "source",
        sourceId: srcName,
        scopeLabel: "provenance",
      });
    }

    const nodeById = new Map(rNodes.map((n) => [n.id, n]));
    const rEdges: RenderEdge[] = [];
    const earlierClaims = new Set(edges.filter((edge) =>
      edge.edge_type === "SUPERSEDES" || edge.edge_type === "SUPERSEDES_HIST").map((edge) => edge.dst_id));

    // 1. Predicate-labeled Hub -> Value edges
    for (const claim of graphClaims) {
      const subjId = claim.subject_uri || "subject_user";
      const hubNode = nodeById.get(`hub:${subjId}`);
      const valNode = nodeById.get(claim.claim_id);
      if (!hubNode || !valNode) continue;
      const archived = !claim.visible_at_view && claim.status !== "REJECTED";
      rEdges.push({
        id: `edge_hub_${claim.claim_id}`,
        src: hubNode.id,
        dst: valNode.id,
        x1: hubNode.cx,
        y1: hubNode.cy,
        x2: valNode.cx,
        y2: valNode.cy,
        color: valNode.color,
        width: claim.status === "ACTIVE" ? 2 : 1.75,
        dashed: archived,
        label: archived && earlierClaims.has(claim.claim_id) && claim.predicate === "lives_in"
          ? "previously lived in" : formatEdgeLabelForClaim(claim),
        edgeKind: claim.status,
      });
    }

    // 2. Inter-claim edges (SUPERSEDES, CONTRADICTS, DEPENDS_ON, INVALIDATES, REINSTATES)
    edges.forEach((edge, idx) => {
      const src = nodeById.get(edge.src_id);
      const dst = nodeById.get(edge.dst_id);
      if (!src || !dst) return;
      const isSupEdge = edge.edge_type === "SUPERSEDES" || edge.edge_type === "SUPERSEDES_HIST";
      rEdges.push({
        id: `rel_${edge.id || idx}`,
        src: src.id,
        dst: dst.id,
        x1: src.cx,
        y1: src.cy,
        x2: dst.cx,
        y2: dst.cy,
        color: getRelEdgeColor(edge.edge_type, isDark),
        width: edge.edge_type === "CONTRADICTS" || edge.edge_type === "INVALIDATES" ? 2.2 : 1.75,
        dashed: isSupEdge,
        label: formatRelLabel(edge.edge_type),
        edgeKind: edge.edge_type,
      });
    });

    for (const claim of evidenceClaims) {
      const src = nodeById.get(`prov:${claim.primary_source_id || "unknown"}`);
      const dst = nodeById.get(claim.claim_id);
      if (!src || !dst) continue;
      rEdges.push({
        id: `prov_${src.id}_${claim.claim_id}`,
        src: src.id,
        dst: dst.id,
        x1: src.cx,
        y1: src.cy,
        x2: dst.cx,
        y2: dst.cy,
        color: src.color,
        width: 1.6,
        dashed: false,
        label: "source of",
        edgeKind: "PROVENANCE",
      });
    }

    return { renderNodes: rNodes, renderEdges: rEdges, isReconciliation };
  }, [nodes, allNodes, edges, entities, selectedClaimId, showProvenance, isDark]);

  const viewHeight = isReconciliation ? 300 : VIEW_H;
  const activeNodeMap = useMemo(() => new Map(renderNodes.map((n) => [n.id, n])), [renderNodes]);
  const focusNodeId = hoveredId;

  const connectedIds = useMemo(() => {
    const s = new Set<string>();
    if (!focusNodeId) return s;
    s.add(focusNodeId);
    for (const e of renderEdges) {
      if (e.src === focusNodeId) s.add(e.dst);
      if (e.dst === focusNodeId) s.add(e.src);
    }
    return s;
  }, [focusNodeId, renderEdges]);

  const hoveredNode = hoveredId ? activeNodeMap.get(hoveredId) ?? null : null;
  const hasHighlights = Boolean(highlightedIds && highlightedIds.size > 0);

  return (
    <div
      className="graph-paper relative flex h-full min-h-0 w-full flex-col overflow-hidden"
    >
      {renderNodes.length === 0 ? (
        <div className="flex h-full items-center justify-center p-8 text-center text-sm text-[var(--ink-secondary)]">
          Claims that match this view appear here.
        </div>
      ) : (
        <svg
          viewBox={`0 0 ${VIEW_W} ${viewHeight}`}
          className="min-h-0 w-full flex-1 cursor-grab select-none active:cursor-grabbing"
          role="group"
          aria-label="Live Memory Graph View"
          onPointerDown={(e) => {
            if ((e.target as HTMLElement).closest("[data-node-interactive='true']")) return;
            dragRef.current = {
              active: true,
              startX: e.clientX,
              startY: e.clientY,
              baseX: pan.x,
              baseY: pan.y,
            };
          }}
          onPointerMove={(e) => {
            if (!dragRef.current.active) return;
            const scale = e.currentTarget.getScreenCTM()?.a || 1;
            setPan({
              x: dragRef.current.baseX + (e.clientX - dragRef.current.startX) / scale,
              y: dragRef.current.baseY + (e.clientY - dragRef.current.startY) / scale,
            });
          }}
          onPointerUp={() => {
            dragRef.current.active = false;
          }}
          onPointerLeave={() => {
            dragRef.current.active = false;
          }}
        >
          <defs>
            <marker
              id="mm-arrow-readable"
              viewBox="0 0 10 10"
              refX="10"
              refY="5"
              markerWidth="6"
              markerHeight="6"
              orient="auto-start-reverse"
            >
              <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill={isDark ? "#A1A1AA" : "#52525B"} />
            </marker>
          </defs>

          <g
            transform={`translate(${VIEW_W / 2 + pan.x - (VIEW_W / 2) * zoom}, ${viewHeight / 2 + pan.y - (viewHeight / 2) * zoom}) scale(${zoom})`}
          >
            {/* Edges with mid-edge predicate label pills */}
            {renderEdges.map((edge) => {
              const activeId = focusNodeId ?? selectedClaimId;
              const isRelated = activeId === edge.src || activeId === edge.dst;
              const dimmed = focusNodeId !== null && !isRelated;

              // Shorten line segment cleanly near target circle circumference
              const dx = edge.x2 - edge.x1;
              const dy = edge.y2 - edge.y1;
              const dist = Math.max(1, Math.hypot(dx, dy));
              const dstNode = activeNodeMap.get(edge.dst);
              const dstPad = (dstNode?.r ?? 14) + 5;
              const x2Adj = edge.x2 - (dx / dist) * dstPad;
              const y2Adj = edge.y2 - (dy / dist) * dstPad;
              const mx = (edge.x1 + x2Adj) * 0.5;
              const my = (edge.y1 + y2Adj) * 0.5;
              const labelWidth = edge.label.length * (isReconciliation ? 8.75 : 7.6) + 16;

              return (
                <g key={edge.id} opacity={dimmed ? 0.35 : isRelated ? 1 : 0.8}>
                  <line
                    x1={edge.x1}
                    y1={edge.y1}
                    x2={x2Adj}
                    y2={y2Adj}
                    stroke={edge.color}
                    strokeWidth={isRelated ? edge.width + 0.9 : edge.width}
                    strokeDasharray={edge.dashed ? "6 4" : undefined}
                    markerEnd="url(#mm-arrow-readable)"
                  />
                  {edge.label && (renderEdges.length <= 14 || isRelated) ? (
                    <g transform={`translate(${mx}, ${my})`}>
                      <rect
                        x={-labelWidth / 2}
                        y={-10}
                        width={labelWidth}
                        height={20}
                        rx={6}
                        fill={isDark ? "#111113" : "#FFFFFF"}
                        fillOpacity={0.94}
                        stroke={edge.color}
                        strokeOpacity={0.45}
                        strokeWidth={0.9}
                      />
                      <text
                        textAnchor="middle"
                        dominantBaseline="central"
                        fontSize={isReconciliation ? 16 : 14}
                        fontWeight={isRelated ? 600 : 500}
                        fill={isDark ? "#E4E4E7" : "#27272A"}
                      >
                        {edge.label}
                      </text>
                    </g>
                  ) : null}
                </g>
              );
            })}

            {/* Nodes */}
            {renderNodes.map((node) => {
              const isSelected = Boolean(node.claimId && selectedClaimId === node.claimId && node.kind !== "hub");
              const isHovered = hoveredId === node.id;
              const isTouched = Boolean(hasHighlights && node.claimId && highlightedIds?.has(node.claimId));
              const isConnected = focusNodeId !== null && connectedIds.has(node.id);
              const archived = !node.visibleAtView && node.status !== "REJECTED";
              const dimmed = focusNodeId !== null && !isConnected && !isSelected;

              const r = isSelected || isHovered ? node.r + 3 : isTouched ? node.r + 1.5 : node.r;
              const isLong = node.label.length > 36;
              const displayLabel = isLong ? `${node.label.slice(0, 35)}…` : node.label;
              const labelWidth = displayLabel.length * (isReconciliation ? 12 : 10) + 20;

              return (
                <g
                  key={node.id}
                  data-node-interactive="true"
                  className={node.claimId ? "cursor-pointer" : undefined}
                  role={node.claimId ? "button" : undefined}
                  tabIndex={node.claimId ? 0 : undefined}
                  aria-label={node.claimId ? node.fullText : undefined}
                  aria-pressed={node.claimId ? isSelected : undefined}
                  onMouseEnter={() => setHoveredId(node.id)}
                  onMouseLeave={() => setHoveredId((prev) => (prev === node.id ? null : prev))}
                  onFocus={() => setHoveredId(node.id)}
                  onBlur={() => setHoveredId((prev) => (prev === node.id ? null : prev))}
                  onKeyDown={(event) => {
                    if (node.claimId && (event.key === "Enter" || event.key === " ")) {
                      event.preventDefault();
                      onSelectClaim(node.claimId);
                    }
                  }}
                  onClick={() => {
                    if (node.claimId) {
                      onSelectClaim(node.claimId);
                    }
                  }}
                >
                  {isSelected || isTouched ? (
                    <circle
                      cx={node.cx}
                      cy={node.cy}
                      r={r + 5}
                      fill="none"
                      stroke={isSelected ? (isDark ? "#FAFAFA" : "#111113") : node.color}
                      strokeOpacity={0.65}
                      strokeWidth={2}
                    />
                  ) : null}

                  <circle
                    cx={node.cx}
                    cy={node.cy}
                    r={r}
                    fill={node.kind === "hub" ? (isDark ? "#18181B" : "#18181B") : node.color}
                    fillOpacity={dimmed ? 0.55 : archived ? 0.45 : 0.94}
                    stroke={
                      node.kind === "hub"
                        ? isDark
                          ? "#F4F4F5"
                          : "#18181B"
                        : isDark
                          ? "#09090B"
                          : "#FFFFFF"
                    }
                    strokeWidth={node.kind === "hub" ? 3 : 2}
                    strokeDasharray={archived ? "4 3" : undefined}
                  >
                    <title>{node.fullText}</title>
                  </circle>

                  {/* Center glyph inside hub */}
                  {node.kind === "hub" ? (
                    <text
                      x={node.cx}
                      y={node.cy}
                      textAnchor="middle"
                      dominantBaseline="central"
                      fontSize={12}
                      fontWeight={700}
                      fill="#FFFFFF"
                    >
                      {node.label.slice(0, 2).toUpperCase()}
                    </text>
                  ) : null}

                  {/* Clear pill label directly underneath/above node */}
                  <g transform={`translate(${node.cx}, ${node.cy + r + 15})`}>
                    <rect
                      x={-labelWidth / 2}
                      y={-13}
                      width={labelWidth}
                      height={26}
                      rx={7}
                      fill={isDark ? "#18181B" : "#FFFFFF"}
                      fillOpacity={dimmed ? 0.5 : 0.96}
                      stroke={
                        isSelected || isHovered
                          ? node.color
                          : isDark
                            ? "#3F3F46"
                            : "#E4E4E7"
                      }
                      strokeWidth={isSelected || isHovered ? 1.5 : 1}
                      strokeDasharray={archived ? "4 3" : undefined}
                    />
                    <text
                      textAnchor="middle"
                      dominantBaseline="central"
                      fontSize={isReconciliation ? 22 : node.kind === "hub" ? 19 : 18}
                      fontWeight={node.kind === "hub" || isSelected || isHovered ? 600 : 500}
                      opacity={dimmed ? 0.75 : 1}
                      fill={
                        archived
                          ? isDark
                            ? "#94A3B8"
                            : "#64748B"
                          : isDark
                            ? "#FAFAFA"
                            : "#111113"
                      }
                    >
                      {displayLabel}
                    </text>
                  </g>
                </g>
              );
            })}
          </g>
        </svg>
      )}

      {/* Rich Untruncated Hover Tooltip */}
      {hoveredNode ? (
        <div className="pointer-events-none absolute left-3 top-3 z-20 max-w-sm rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)]/95 px-3 py-2 text-xs shadow-sm backdrop-blur">
          <div className="flex items-center gap-2">
            <span
              className="h-2 w-2 shrink-0 rounded-full"
              style={{ backgroundColor: hoveredNode.color }}
            />
            <span className="font-semibold text-[var(--ink-primary)]">
              {hoveredNode.subLabel}
            </span>
            {hoveredNode.status !== "HUB" && hoveredNode.status !== "PROVENANCE" ? (
              <span className="font-mono text-[10px] text-[var(--ink-muted)]">
                {getStatusMeta(hoveredNode.status).shortLabel} ·{" "}
                {Math.round(hoveredNode.probability * 100)}%
              </span>
            ) : null}
          </div>
          <div className="mt-1 break-words font-medium text-[var(--ink-primary)]">
            {hoveredNode.label}
          </div>
          <div className="mt-0.5 text-[11px] text-[var(--ink-secondary)]">
            {hoveredNode.fullText}
          </div>
          {hoveredNode.sourceId ? (
            <div className="mt-1 font-mono text-[10px] text-[var(--ink-muted)]">
              scope: {hoveredNode.scopeLabel} · source: {hoveredNode.sourceId}
            </div>
          ) : null}
        </div>
      ) : null}

      {/* Status Legend */}
      {renderNodes.length > 0 ? (
        <div className="flex shrink-0 flex-wrap items-center gap-x-3 gap-y-1 border-t border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 py-1.5 text-[11px] text-[var(--ink-secondary)]">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-[#5f7042] dark:bg-[#a6c37c]" />
            Active
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full border border-dashed border-slate-500 bg-slate-400/50" />
            <span>Outside view</span>
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-amber-600 dark:bg-amber-500" />
            Disputed
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-red-600 dark:bg-red-500" />
            Blocked
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-orange-600 dark:bg-orange-400" />
            Stale
          </span>
        </div>
      ) : null}

      {/* Zoom & Pan Reset Controls */}
      {renderNodes.length > 0 ? (
        <div className="absolute right-3 top-3 z-10 flex flex-col gap-0.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)]/95 p-0.5 shadow-sm">
          <button
            type="button"
            title="Zoom in"
            aria-label="Zoom in graph"
            onClick={() => setZoom((z) => Math.min(2.8, Number((z * 1.2).toFixed(2))))}
            className="rounded p-1.5 text-[var(--ink-secondary)] transition hover:bg-[var(--bg-subtle)] hover:text-[var(--ink-primary)]"
          >
            <ZoomIn className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            title="Zoom out"
            aria-label="Zoom out graph"
            onClick={() => setZoom((z) => Math.max(0.55, Number((z / 1.2).toFixed(2))))}
            className="rounded p-1.5 text-[var(--ink-secondary)] transition hover:bg-[var(--bg-subtle)] hover:text-[var(--ink-primary)]"
          >
            <ZoomOut className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            title="Fit and center"
            aria-label="Fit graph camera"
            onClick={() => {
              setZoom(1);
              setPan({ x: 0, y: 0 });
            }}
            className="rounded p-1.5 text-[var(--ink-secondary)] transition hover:bg-[var(--bg-subtle)] hover:text-[var(--ink-primary)]"
          >
            <RotateCcw className="h-3.5 w-3.5" />
          </button>
          {!isFullscreen ? (
            <span className="sr-only">
              <Maximize2 />
            </span>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}
