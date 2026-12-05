"use client";

import React, { useMemo, useState } from "react";
import {
  Background,
  BackgroundVariant,
  Controls,
  Handle,
  MarkerType,
  MiniMap,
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
  let frameClass = "border-[#E5E7EB] bg-white";
  if (data.isSeed) {
    frameClass = "border-rose-400 bg-rose-50/70 ring-2 ring-rose-200";
  } else if (data.isImpacted) {
    frameClass = "border-amber-400 bg-amber-50/70 ring-2 ring-amber-200";
  } else if (data.selected) {
    frameClass = "border-[#1D4ED8] bg-blue-50/40 ring-2 ring-blue-100";
  }

  return (
    <div className={`w-60 rounded-xl border px-3.5 py-2.5 text-left shadow-xs transition ${frameClass}`}>
      <Handle type="target" position={Position.Left} className="!h-2 !w-2 !bg-[#1D4ED8]" />
      <div className="mb-1 flex items-center justify-between gap-2">
        <span className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[10px] font-medium ${statusMeta.badgeClass}`}>
          <span className={`h-1.5 w-1.5 rounded-full ${statusMeta.dotClass}`} />
          {statusMeta.label}
        </span>
        <span className="font-mono text-[10px] text-[#5B616E] tabular-nums">
          {(data.probability * 100).toFixed(0)}%
        </span>
      </div>

      <div className="text-xs font-medium leading-snug text-[#14171C] line-clamp-2">
        {data.label}
      </div>

      {(data.isSeed || data.isImpacted || data.deltaProb !== null) ? (
        <div className="mt-2 flex flex-wrap items-center gap-1 border-t border-[#E5E7EB] pt-1.5 font-mono text-[10px]">
          {data.isSeed ? (
            <span className="rounded bg-rose-100 px-1.5 py-0.5 font-medium text-rose-700">
              Changed Source
            </span>
          ) : null}
          {data.transitionText ? (
            <span className="rounded bg-amber-100 px-1.5 py-0.5 font-medium text-amber-800">
              {data.transitionText}
            </span>
          ) : null}
          {data.deltaProb !== null ? (
            <span className="rounded bg-slate-100 px-1.5 py-0.5 text-[#5B616E] tabular-nums">
              {data.deltaProb >= 0 ? "+" : ""}
              {(data.deltaProb * 100).toFixed(1)}%
            </span>
          ) : null}
        </div>
      ) : null}
      <Handle type="source" position={Position.Right} className="!h-2 !w-2 !bg-[#1D4ED8]" />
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
}

export function BlastRadiusDag({
  nodes,
  edges,
  selectedClaimId,
  onSelectClaim,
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
          position: { x: layer * 285 + 24, y: idx * 124 + 24 },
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
          color: e.highlighted ? "#D97706" : "#9CA3AF",
        },
        style: {
          stroke: e.highlighted ? "#D97706" : "#CBD5E1",
          strokeWidth: e.highlighted ? 2 : 1.4,
        },
        labelStyle: {
          fill: "#5B616E",
          fontSize: 10,
          fontWeight: 500,
        },
        labelBgStyle: {
          fill: "#FFFFFF",
          fillOpacity: 0.9,
        },
      })),
    [dag.edges],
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
    <div className="flex h-full flex-col gap-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <p className="text-xs text-[#5B616E]">
          Shows which plans and checklists break if the selected fact changes — without modifying live memory.
        </p>

        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={!seedClaimId || simLoading}
            onClick={() => void handleRunShadowSim()}
            className="inline-flex items-center gap-1.5 rounded-lg bg-[#14171C] px-3 py-1.5 text-xs font-medium text-white transition hover:bg-[#272B33] disabled:opacity-40"
          >
            <Flame className="h-3.5 w-3.5" />
            {simLoading ? "Simulating..." : "Simulate What Breaks"}
          </button>

          {simulation ? (
            <button
              type="button"
              onClick={() => setSimulation(null)}
              className="inline-flex items-center gap-1 rounded-lg border border-[#E5E7EB] bg-white px-2.5 py-1.5 text-xs font-medium text-[#5B616E] transition hover:text-[#14171C]"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              Clear
            </button>
          ) : null}
        </div>
      </div>

      {simError ? (
        <div className="rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700">
          {simError}
        </div>
      ) : null}

      {simulation ? (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-900">
          <span>
            <strong>Preview only:</strong> {simulation.impacted_ids.length} downstream item
            {simulation.impacted_ids.length === 1 ? "" : "s"} would become{" "}
            <span className="font-semibold">Needs Re-Check</span>. Live memory unchanged.
          </span>
        </div>
      ) : null}

      <div className="min-h-[460px] flex-1 overflow-hidden rounded-xl border border-[#E5E7EB] bg-[#FAFBFD]">
        {nodes.length === 0 ? (
          <div className="flex h-full min-h-[460px] items-center justify-center p-6 text-center text-sm text-[#5B616E]">
            No dependency chains yet. Load the companion demo to explore downstream impacts.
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
            <Background variant={BackgroundVariant.Dots} gap={20} size={1} color="#E5E7EB" />
            <Controls showInteractive={false} />
            <MiniMap
              nodeColor={(n) => {
                const st = (n.data as BlastNodeData)?.status;
                return st ? getStatusMeta(st).color : "#94A3B8";
              }}
              maskColor="rgba(247, 247, 245, 0.72)"
            />
          </ReactFlow>
        )}
      </div>
    </div>
  );
}
