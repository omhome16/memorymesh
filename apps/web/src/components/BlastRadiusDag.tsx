"use client";

import React, { useMemo, useState } from "react";
import {
  Background,
  BackgroundVariant,
  Controls,
  Handle,
  MarkerType,
  Position,
  ReactFlow,
  type Edge,
  type Node,
  type NodeProps,
} from "@xyflow/react";
import { Flame, RotateCcw } from "lucide-react";
import { simulateBlastRadius } from "@/lib/api";
import { buildBlastRadiusGraph, getStatusMeta } from "@/lib/epistemic";
import type { ClaimStatus, GraphEdge, GraphNode, SimulationResponse } from "@/lib/types";

interface BlastNodeData extends Record<string, unknown> {
  label: string;
  status: ClaimStatus;
  jtmsLabel: "IN" | "OUT";
  probability: number;
  isSeed: boolean;
  isImpacted: boolean;
  deltaProb: number | null;
  transitionText: string | null;
  selected: boolean;
}

const EpistemicDagNode = React.memo(function EpistemicDagNode({
  data,
}: NodeProps<Node<BlastNodeData>>) {
  const statusMeta = getStatusMeta(data.status);
  let frameClass = "border-[var(--border-hairline)] bg-[var(--bg-surface)]";
  if (data.isSeed) {
    frameClass = "border-rose-400 bg-rose-500/10 ring-2 ring-rose-400/30";
  } else if (data.isImpacted) {
    frameClass = "border-amber-400 bg-amber-500/10 ring-2 ring-amber-400/30";
  } else if (data.selected) {
    frameClass = "border-[var(--accent-primary)] bg-blue-500/10 ring-2 ring-blue-400/30";
  }

  return (
    <div className={`w-56 rounded-xl border px-3 py-2 text-left shadow-xs transition ${frameClass}`}>
      <Handle type="target" position={Position.Left} className="!h-2 !w-2 !bg-[var(--accent-primary)]" />
      <div className="mb-1 flex items-center justify-between gap-2">
        <span className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[10px] font-medium ${statusMeta.badgeClass}`}>
          <span className={`h-1.5 w-1.5 rounded-full ${statusMeta.dotClass}`} />
          {statusMeta.label}
        </span>
        <span className="font-mono text-[10px] text-[var(--ink-secondary)] tabular-nums">
          {(data.probability * 100).toFixed(0)}%
        </span>
      </div>

      <div className="text-xs font-medium leading-snug text-[var(--ink-primary)] line-clamp-2">
        {data.label}
      </div>

      {(data.isSeed || data.isImpacted || data.deltaProb !== null) ? (
        <div className="mt-1.5 flex flex-wrap items-center gap-1 border-t border-[var(--border-hairline)] pt-1 font-mono text-[10px]">
          {data.isSeed ? (
            <span className="rounded bg-rose-500/15 px-1.5 py-0.5 font-medium text-rose-700 dark:text-rose-300">
              Source Change
            </span>
          ) : null}
          {data.transitionText ? (
            <span className="rounded bg-amber-500/15 px-1.5 py-0.5 font-medium text-amber-800 dark:text-amber-300">
              {data.transitionText}
            </span>
          ) : null}
        </div>
      ) : null}
      <Handle type="source" position={Position.Right} className="!h-2 !w-2 !bg-[var(--accent-primary)]" />
    </div>
  );
});

const nodeTypes = {
  epistemicDagNode: EpistemicDagNode,
};

interface BlastRadiusDagProps {
  nodes: GraphNode[];
  edges: GraphEdge[];
  selectedClaimId: string | null;
  onSelectClaim: (claimId: string) => void;
  isDark?: boolean;
}

export function BlastRadiusDag({
  nodes,
  edges,
  selectedClaimId,
  onSelectClaim,
  isDark = false,
}: BlastRadiusDagProps) {
  const [simulation, setSimulation] = useState<SimulationResponse | null>(null);
  const [simLoading, setSimLoading] = useState(false);
  const [simError, setSimError] = useState<string | null>(null);

  const seedClaimId =
    selectedClaimId && nodes.some((n) => n.claim_id === selectedClaimId)
      ? selectedClaimId
      : nodes[0]?.claim_id ?? null;

  const dag = useMemo(
    () => buildBlastRadiusGraph(nodes, edges, seedClaimId, simulation),
    [nodes, edges, seedClaimId, simulation],
  );

  const flowNodes: Node<BlastNodeData>[] = useMemo(() => {
    const byLayer = new Map<number, typeof dag.nodes>();
    for (const item of dag.nodes) {
      const list = byLayer.get(item.layer) ?? [];
      list.push(item);
      byLayer.set(item.layer, list);
    }

    const laidOut: Node<BlastNodeData>[] = [];
    for (const [layer, items] of Array.from(byLayer.entries()).sort((a, b) => a[0] - b[0])) {
      items.forEach((item, idx) => {
        laidOut.push({
          id: item.id,
          type: "epistemicDagNode",
          position: { x: layer * 270 + 20, y: idx * 118 + 20 },
          data: {
            label: item.label,
            status: item.status,
            jtmsLabel: item.jtmsLabel,
            probability: item.probability,
            isSeed: item.isSeed,
            isImpacted: item.isImpacted,
            deltaProb: item.deltaProb,
            transitionText: item.transitionText,
            selected: item.id === selectedClaimId,
          },
        });
      });
    }
    return laidOut;
  }, [dag.nodes, selectedClaimId]);

  const flowEdges: Edge[] = useMemo(
    () =>
      dag.edges.map((e) => ({
        id: e.id,
        source: e.source,
        target: e.target,
        label: e.edgeType.replace(/_/g, " ").toLowerCase(),
        animated: e.highlighted || e.edgeType === "INVALIDATES",
        markerEnd: {
          type: MarkerType.ArrowClosed,
          color: e.highlighted ? "#D97706" : isDark ? "#6B7280" : "#9CA3AF",
        },
        style: {
          stroke: e.highlighted ? "#D97706" : isDark ? "#4B5563" : "#CBD5E1",
          strokeWidth: e.highlighted ? 2 : 1.4,
        },
        labelStyle: {
          fill: isDark ? "#9CA3AF" : "#5B616E",
          fontSize: 10,
          fontWeight: 500,
        },
        labelBgStyle: {
          fill: isDark ? "#14171F" : "#FFFFFF",
          fillOpacity: 0.9,
        },
      })),
    [dag.edges, isDark],
  );

  async function handleRunShadowSim() {
    if (!seedClaimId) return;
    setSimLoading(true);
    setSimError(null);
    try {
      const res = await simulateBlastRadius([seedClaimId]);
      setSimulation(res);
    } catch (err) {
      setSimError(err instanceof Error ? err.message : "Simulation failed");
    } finally {
      setSimLoading(false);
    }
  }

  return (
    <div className="flex h-full flex-col gap-2">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <p className="text-[11px] text-[var(--ink-secondary)]">
          See which plans depend on the selected fact, and test what breaks without changing live memory.
        </p>

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            disabled={!seedClaimId || simLoading}
            onClick={() => void handleRunShadowSim()}
            className="inline-flex items-center gap-1 rounded-lg bg-[var(--ink-primary)] px-2.5 py-1 text-[11px] font-medium text-[var(--bg-canvas)] transition hover:opacity-90 disabled:opacity-40"
          >
            <Flame className="h-3 w-3" />
            {simLoading ? "Simulating..." : "Simulate What Breaks"}
          </button>

          {simulation ? (
            <button
              type="button"
              onClick={() => setSimulation(null)}
              className="inline-flex items-center gap-1 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-1 text-[11px] font-medium text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
            >
              <RotateCcw className="h-3 w-3" />
              Clear
            </button>
          ) : null}
        </div>
      </div>

      {simError ? (
        <div className="rounded-lg border border-red-300 bg-red-500/10 px-2.5 py-1.5 text-xs text-red-600 dark:text-red-300">
          {simError}
        </div>
      ) : null}

      {simulation ? (
        <div className="rounded-lg border border-amber-300/60 bg-amber-500/10 px-2.5 py-1.5 text-[11px] text-amber-800 dark:text-amber-300">
          <strong>Preview only:</strong> {simulation.impacted_ids.length} dependent item
          {simulation.impacted_ids.length === 1 ? "" : "s"} would go <strong>At Risk</strong>. Live memory untouched.
        </div>
      ) : null}

      <div className="min-h-[260px] flex-1 overflow-hidden rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-hover)]">
        {nodes.length === 0 ? (
          <div className="flex h-full min-h-[260px] items-center justify-center p-6 text-center text-xs text-[var(--ink-secondary)]">
            No dependencies yet. Play the multi-turn conversation or send updates on the left.
          </div>
        ) : (
          <ReactFlow
            nodes={flowNodes}
            edges={flowEdges}
            nodeTypes={nodeTypes}
            onNodeClick={(_ev, node) => onSelectClaim(node.id)}
            fitView
            minZoom={0.3}
            maxZoom={1.8}
          >
            <Background
              variant={BackgroundVariant.Dots}
              gap={20}
              size={1}
              color={isDark ? "#272C39" : "#E5E7EB"}
            />
            <Controls showInteractive={false} />
          </ReactFlow>
        )}
      </div>
    </div>
  );
}
