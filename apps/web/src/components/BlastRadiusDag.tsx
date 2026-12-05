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
import { Flame, GitBranch, Sparkles, XCircle } from "lucide-react";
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
  let frameClass = "border-slate-700 bg-[#0b1220]";
  if (data.isSeed) {
    frameClass = "border-rose-400 bg-rose-950/35 ring-2 ring-rose-500/35";
  } else if (data.isImpacted) {
    frameClass = "border-amber-400 bg-amber-950/35 ring-2 ring-amber-400/40 animate-pulse";
  } else if (data.selected) {
    frameClass = "border-cyan-400 bg-cyan-950/30 ring-2 ring-cyan-400/35";
  }

  return (
    <div className={`w-56 rounded-xl border px-3 py-2 text-left shadow-lg transition ${frameClass}`}>
      <Handle type="target" position={Position.Left} className="!h-2 !w-2 !bg-cyan-400" />
      <div className="mb-1 flex items-center justify-between gap-1">
        <span className={`rounded border px-1.5 py-0.5 font-mono text-[9px] font-semibold ${statusMeta.badgeClass}`}>
          {data.status}
        </span>
        <span className="font-mono text-[10px] text-slate-300 tabular-nums">
          JTMS:{data.jtmsLabel} · {(data.probability * 100).toFixed(0)}%
        </span>
      </div>

      <div className="text-[11px] font-medium leading-snug text-slate-100 line-clamp-2">
        {data.label}
      </div>

      {(data.isSeed || data.isImpacted || data.deltaProb !== null) ? (
        <div className="mt-1.5 flex flex-wrap items-center gap-1 border-t border-slate-800/80 pt-1 font-mono text-[9px]">
          {data.isSeed ? (
            <span className="rounded bg-rose-500/25 px-1.5 py-0.5 font-semibold text-rose-200">
              HYPOTHETICAL FLIP OUT
            </span>
          ) : null}
          {data.transitionText ? (
            <span className="rounded bg-amber-500/20 px-1.5 py-0.5 font-semibold text-amber-200">
              {data.transitionText}
            </span>
          ) : null}
          {data.deltaProb !== null ? (
            <span className="rounded bg-slate-800 px-1.5 py-0.5 text-amber-300 tabular-nums">
              ΔP {data.deltaProb >= 0 ? "+" : ""}
              {(data.deltaProb * 100).toFixed(1)}%
            </span>
          ) : null}
        </div>
      ) : null}
      <Handle type="source" position={Position.Right} className="!h-2 !w-2 !bg-cyan-400" />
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
          position: { x: layer * 270 + 24, y: idx * 124 + 24 },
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
        label: e.edgeType,
        animated: e.highlighted,
        markerEnd: {
          type: MarkerType.ArrowClosed,
          color: e.highlighted ? "#f59e0b" : "#38bdf8",
        },
        style: {
          stroke: e.highlighted ? "#f59e0b" : "#475569",
          strokeWidth: e.highlighted ? 2.4 : 1.5,
        },
        labelStyle: {
          fill: e.highlighted ? "#fcd34d" : "#94a3b8",
          fontSize: 10,
          fontFamily: "var(--font-mono)",
        },
        labelBgStyle: {
          fill: "#070b12",
          fillOpacity: 0.85,
        },
      })),
    [dag.edges],
  );

  async function runShadowSimulation() {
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
    <div className="flex h-full flex-col gap-2.5">
      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800/90 bg-[#0b1220] px-3 py-2">
        <div className="flex items-center gap-2">
          <GitBranch className="h-3.5 w-3.5 text-amber-400" />
          <span className="text-xs font-semibold uppercase tracking-wider text-slate-200">
            JTMS Dependency &amp; Blast-Radius DAG
          </span>
          <span className="rounded border border-slate-700 bg-slate-900 px-1.5 py-0.5 font-mono text-[10px] text-slate-400">
            Non-Mutating Shadow Sim
          </span>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={!seedClaimId || simLoading}
            onClick={() => void runShadowSimulation()}
            className="inline-flex items-center gap-1.5 rounded-lg border border-amber-500/45 bg-amber-500/15 px-2.5 py-1 text-xs font-semibold text-amber-200 transition hover:bg-amber-500/25 disabled:opacity-40"
          >
            <Flame className="h-3.5 w-3.5" />
            {simLoading ? "Simulating..." : "Simulate Change"}
          </button>

          {simulation ? (
            <button
              type="button"
              onClick={() => setSimulation(null)}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2 py-1 text-xs text-slate-300 transition hover:border-slate-500"
            >
              <XCircle className="h-3.5 w-3.5" />
              Clear
            </button>
          ) : null}
        </div>
      </div>

      {simError ? (
        <div className="rounded-lg border border-red-500/40 bg-red-500/10 px-3 py-1.5 text-xs text-red-300">
          {simError}
        </div>
      ) : null}

      {simulation ? (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-amber-500/35 bg-amber-950/20 px-3 py-2 text-xs">
          <div className="flex items-center gap-2 text-amber-200">
            <Sparkles className="h-3.5 w-3.5 text-amber-400" />
            <span>
              Shadow flip-out on{" "}
              <code className="font-mono text-amber-100">{simulation.hypothetical_flip_out.join(", ")}</code>{" "}
              impacts{" "}
              <strong className="font-mono text-amber-300">{simulation.impacted_ids.length}</strong>{" "}
              downstream node(s) without mutating graph state.
            </span>
          </div>
          <span className="font-mono text-[10px] text-amber-300/80">
            {Object.keys(simulation.justification_paths).length} justification path(s)
          </span>
        </div>
      ) : null}

      {/* Flow Canvas */}
      <div className="min-h-[380px] flex-1 overflow-hidden rounded-xl border border-slate-800/90 bg-[#060a11]">
        {flowNodes.length === 0 ? (
          <div className="flex h-full min-h-[380px] items-center justify-center p-6 text-center text-xs text-slate-400">
            Load a scenario or select a claim to inspect JTMS dependency cascades.
          </div>
        ) : (
          <ReactFlow
            nodes={flowNodes}
            edges={flowEdges}
            nodeTypes={nodeTypes}
            onNodeClick={(_event, node) => onSelectClaim(node.id)}
            fitView
            minZoom={0.3}
            maxZoom={1.8}
            proOptions={{ hideAttribution: true }}
          >
            <Background variant={BackgroundVariant.Dots} gap={20} size={1} color="#1e293b" />
            <Controls />
            <MiniMap
              nodeColor={(n) => getStatusMeta((n.data as BlastNodeData).status).color}
              maskColor="rgba(7, 11, 18, 0.78)"
            />
          </ReactFlow>
        )}
      </div>
    </div>
  );
}
