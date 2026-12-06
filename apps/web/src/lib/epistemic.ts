import type {
  ActionType,
  ClaimStatus,
  Decision,
  GraphEdge,
  GraphNode,
  JsonPatchOp,
  SimulationResponse,
} from "./types";

export interface StatusMeta {
  label: string;
  shortLabel: string;
  color: string;
  badgeClass: string;
  dotClass: string;
}

const STATUS_META_MAP: Record<ClaimStatus, StatusMeta> = {
  ACTIVE: {
    label: "Active",
    shortLabel: "Active",
    color: "#0F766E",
    badgeClass:
      "bg-emerald-50 text-emerald-800 border-emerald-200 dark:bg-emerald-500/15 dark:text-emerald-300 dark:border-emerald-500/30",
    dotClass: "bg-emerald-600 dark:bg-emerald-400",
  },
  SUPERSEDED: {
    label: "Old",
    shortLabel: "Old",
    color: "#64748B",
    badgeClass:
      "bg-slate-100 text-slate-600 border-slate-200 dark:bg-slate-700/30 dark:text-slate-300 dark:border-slate-600/40",
    dotClass: "bg-slate-400",
  },
  MODIFIED: {
    label: "Updated",
    shortLabel: "Updated",
    color: "#1D4ED8",
    badgeClass:
      "bg-blue-50 text-blue-700 border-blue-200 dark:bg-blue-500/15 dark:text-blue-300 dark:border-blue-500/30",
    dotClass: "bg-blue-600 dark:bg-blue-400",
  },
  STALE_DEPENDENCY: {
    label: "At Risk",
    shortLabel: "At Risk",
    color: "#D97706",
    badgeClass:
      "bg-amber-50 text-amber-800 border-amber-200 dark:bg-amber-500/15 dark:text-amber-300 dark:border-amber-500/30",
    dotClass: "bg-amber-600 dark:bg-amber-400",
  },
  DISPUTED: {
    label: "Conflict",
    shortLabel: "Conflict",
    color: "#E11D48",
    badgeClass:
      "bg-rose-50 text-rose-800 border-rose-200 dark:bg-rose-500/15 dark:text-rose-300 dark:border-rose-500/30",
    dotClass: "bg-rose-600 dark:bg-rose-400",
  },
  REJECTED: {
    label: "Blocked",
    shortLabel: "Blocked",
    color: "#DC2626",
    badgeClass:
      "bg-red-50 text-red-700 border-red-200 dark:bg-red-500/15 dark:text-red-300 dark:border-red-500/30",
    dotClass: "bg-red-600 dark:bg-red-400",
  },
};

const ACTION_META_MAP: Record<ActionType, { label: string; color: string; badgeClass: string }> = {
  ADD: {
    label: "Added",
    color: "#0F766E",
    badgeClass:
      "bg-emerald-50 text-emerald-800 border-emerald-200 dark:bg-emerald-500/15 dark:text-emerald-300 dark:border-emerald-500/30",
  },
  REPLACE: {
    label: "Replaced",
    color: "#1D4ED8",
    badgeClass:
      "bg-blue-50 text-blue-800 border-blue-200 dark:bg-blue-500/15 dark:text-blue-300 dark:border-blue-500/30",
  },
  MODIFY: {
    label: "Updated",
    color: "#1D4ED8",
    badgeClass:
      "bg-sky-50 text-sky-800 border-sky-200 dark:bg-sky-500/15 dark:text-sky-300 dark:border-sky-500/30",
  },
  COEXIST: {
    label: "Separate Context",
    color: "#7C3AED",
    badgeClass:
      "bg-violet-50 text-violet-800 border-violet-200 dark:bg-violet-500/15 dark:text-violet-300 dark:border-violet-500/30",
  },
  REJECT: {
    label: "Blocked",
    color: "#DC2626",
    badgeClass:
      "bg-red-50 text-red-700 border-red-200 dark:bg-red-500/15 dark:text-red-300 dark:border-red-500/30",
  },
  DISPUTED: {
    label: "Conflict",
    color: "#E11D48",
    badgeClass:
      "bg-rose-50 text-rose-800 border-rose-200 dark:bg-rose-500/15 dark:text-rose-300 dark:border-rose-500/30",
  },
  CORROBORATE: {
    label: "Confirmed",
    color: "#0F766E",
    badgeClass:
      "bg-emerald-50 text-emerald-800 border-emerald-200 dark:bg-emerald-500/15 dark:text-emerald-300 dark:border-emerald-500/30",
  },
  RETRACT: {
    label: "Retracted",
    color: "#EA580C",
    badgeClass:
      "bg-orange-50 text-orange-800 border-orange-200 dark:bg-orange-500/15 dark:text-orange-300 dark:border-orange-500/30",
  },
  REINSTATE: {
    label: "Restored",
    color: "#0F766E",
    badgeClass:
      "bg-teal-50 text-teal-800 border-teal-200 dark:bg-teal-500/15 dark:text-teal-300 dark:border-teal-500/30",
  },
};

/** Format scalar or structured JSON claim values into readable plain text (never `[object Object]`). */
export function formatClaimValue(value: unknown): string {
  if (value === null || value === undefined) {
    return "—";
  }
  if (typeof value === "string" || typeof value === "number" || typeof value === "boolean") {
    return String(value);
  }
  if (Array.isArray(value)) {
    return value.map((item) => formatClaimValue(item)).join(", ");
  }
  if (typeof value === "object") {
    const entries = Object.entries(value as Record<string, unknown>)
      .filter(([, v]) => v !== null && v !== undefined && String(v).trim() !== "")
      .map(([k, v]) => (Array.isArray(v) ? `${k}: ${v.join(", ")}` : `${k}: ${String(v)}`));
    return entries.length > 0 ? entries.join(" · ") : "—";
  }
  return String(value);
}

export function formatContextFrameLabel(dimensions: Record<string, string> | null | undefined): string {
  if (!dimensions) return "Global";
  const entries = Object.entries(dimensions);
  if (entries.length === 0) return "Global";
  return entries.map(([k, v]) => `${k}=${v}`).join(" · ");
}

export function getStatusMeta(status: ClaimStatus): StatusMeta {
  return STATUS_META_MAP[status] ?? STATUS_META_MAP.ACTIVE;
}

export function getActionMeta(action: ActionType | string): {
  label: string;
  color: string;
  badgeClass: string;
} {
  const upper = action.toUpperCase() as ActionType;
  return (
    ACTION_META_MAP[upper] ?? {
      label: action,
      color: "#94a3b8",
      badgeClass: "bg-slate-500/15 text-slate-300 border-slate-500/40",
    }
  );
}

export interface Point2D {
  x: number;
  y: number;
}

export interface SimplexGeometry {
  belief: Point2D;
  disbelief: Point2D;
  uncertainty: Point2D;
}

/** Compute equilateral triangle coordinates for Subjective Logic (b, d, u) simplex. */
export function getSimplexGeometry(
  width = 260,
  height = 220,
  pad = 24,
): SimplexGeometry {
  const usableW = Math.max(40, width - pad * 2);
  const usableH = Math.max(40, height - pad * 2);
  const side = Math.min(usableW, (usableH * 2) / Math.sqrt(3));
  const triH = (side * Math.sqrt(3)) / 2;
  const cx = width / 2;
  const topY = (height - triH) / 2;
  const baseY = topY + triH;

  return {
    uncertainty: { x: cx, y: topY },
    disbelief: { x: cx - side / 2, y: baseY },
    belief: { x: cx + side / 2, y: baseY },
  };
}

/** Project binomial opinion (b, d, u) inside the equilateral ternary simplex. */
export function projectTernaryPoint(
  opinion: { b: number; d: number; u: number },
  width = 260,
  height = 220,
  pad = 24,
): {
  x: number;
  y: number;
  vertices: SimplexGeometry;
  normalized: { b: number; d: number; u: number };
} {
  const bRaw = Math.max(0, Number.isFinite(opinion.b) ? opinion.b : 0);
  const dRaw = Math.max(0, Number.isFinite(opinion.d) ? opinion.d : 0);
  const uRaw = Math.max(0, Number.isFinite(opinion.u) ? opinion.u : 0);
  const sum = bRaw + dRaw + uRaw;
  const b = sum > 0 ? bRaw / sum : 0;
  const d = sum > 0 ? dRaw / sum : 0;
  const u = sum > 0 ? uRaw / sum : 1;

  const vertices = getSimplexGeometry(width, height, pad);
  const x =
    b * vertices.belief.x +
    d * vertices.disbelief.x +
    u * vertices.uncertainty.x;
  const y =
    b * vertices.belief.y +
    d * vertices.disbelief.y +
    u * vertices.uncertainty.y;

  return { x, y, vertices, normalized: { b, d, u } };
}

export interface DominanceTermRow {
  key: "authority" | "corroboration" | "recency" | "specificity" | "cue";
  label: string;
  challenger: number;
  incumbent: number;
}

export interface DominanceWaterfall {
  terms: DominanceTermRow[];
  incomingScore: number;
  incumbentScore: number;
  margin: number;
  gateTriggered: string | null;
}

/** Extract the 5-term antisymmetric dominance scorecard breakdown from a Decision. */
export function extractDominanceWaterfall(
  decision: Decision | null | undefined,
): DominanceWaterfall {
  const ch = decision?.scorecard?.challenger_breakdown;
  const inc = decision?.scorecard?.incumbent_breakdown;
  const specs: { key: DominanceTermRow["key"]; label: string }[] = [
    { key: "authority", label: "Source Trust" },
    { key: "corroboration", label: "Agreement" },
    { key: "recency", label: "Freshness" },
    { key: "specificity", label: "Context Fit" },
    { key: "cue", label: "Update Signal" },
  ];

  const terms = specs.map((spec) => ({
    key: spec.key,
    label: spec.label,
    challenger: Number(ch?.[spec.key] ?? 0),
    incumbent: Number(inc?.[spec.key] ?? 0),
  }));

  return {
    terms,
    incomingScore: Number(decision?.incoming_score ?? ch?.total ?? 0),
    incumbentScore: Number(decision?.incumbent_score ?? inc?.total ?? 0),
    margin: Number(decision?.margin ?? 0),
    gateTriggered: decision?.scorecard?.gates?.triggered ?? null,
  };
}

export interface NormalizedPatchItem {
  op: string;
  path: string;
  valueText: string;
  fromText?: string;
}

/** Normalize RFC-6902 patch arrays or dict objects into uniform rows. */
export function formatPatchOperations(
  patch: JsonPatchOp[] | Record<string, unknown> | null | undefined,
): NormalizedPatchItem[] {
  if (!patch) {
    return [];
  }
  if (Array.isArray(patch)) {
    return patch.map((op) => ({
      op: String(op.op ?? "replace"),
      path: String(op.path ?? "/"),
      valueText: op.value === undefined ? "—" : JSON.stringify(op.value),
      fromText: op.from ? String(op.from) : undefined,
    }));
  }
  return Object.entries(patch).map(([key, value]) => ({
    op: "replace",
    path: key.startsWith("/") ? key : `/${key}`,
    valueText: JSON.stringify(value),
  }));
}

/** Parse comma-separated `key=val` pairs or JSON object into normalized lowercase context dimensions. */
export function parseContextFrameInput(raw: string): Record<string, string> {
  const trimmed = raw.trim();
  if (!trimmed) {
    return {};
  }
  if (trimmed.startsWith("{")) {
    try {
      const parsed = JSON.parse(trimmed) as Record<string, unknown>;
      const out: Record<string, string> = {};
      for (const [k, v] of Object.entries(parsed)) {
        const ck = k.trim().toLowerCase();
        const cv = String(v ?? "").trim().toLowerCase();
        if (ck && cv && cv !== "*") {
          out[ck] = cv;
        }
      }
      return out;
    } catch {
      return {};
    }
  }
  const out: Record<string, string> = {};
  for (const part of trimmed.split(",")) {
    const idx = part.indexOf("=");
    if (idx <= 0) {
      continue;
    }
    const key = part.slice(0, idx).trim().toLowerCase();
    const val = part.slice(idx + 1).trim().toLowerCase();
    if (key && val && val !== "*") {
      out[key] = val;
    }
  }
  return out;
}

export interface TimeWindowBounds {
  minMs: number;
  maxMs: number;
  markers: { ms: number; iso: string; label: string }[];
}

/** Derive dynamic time bounds and transition markers from live graph claims. */
export function computeTimeWindowBounds(nodes: GraphNode[]): TimeWindowBounds {
  const points: { ms: number; iso: string; label: string }[] = [];
  for (const node of nodes) {
    const candidates: [string | null | undefined, string][] = [
      [node.t_valid_start, `${node.predicate} valid_start`],
      [node.t_valid_end, `${node.predicate} valid_end`],
      [node.t_tx_start, `${node.predicate} tx_start`],
      [node.t_tx_end, `${node.predicate} tx_end`],
    ];
    for (const [iso, label] of candidates) {
      if (!iso) {
        continue;
      }
      const ms = Date.parse(iso);
      if (Number.isFinite(ms)) {
        points.push({ ms, iso, label });
      }
    }
  }

  if (points.length === 0) {
    // Deterministic fallback anchor prevents Next.js static prerender vs client hydration drift.
    const anchorMs = Date.UTC(2026, 11, 6, 0, 0, 0);
    const dayMs = 86_400_000;
    return {
      minMs: anchorMs - 14 * dayMs,
      maxMs: anchorMs + 2 * dayMs,
      markers: [{ ms: anchorMs, iso: new Date(anchorMs).toISOString(), label: "Anchor" }],
    };
  }

  let minMs = points[0].ms;
  let maxMs = points[0].ms;
  const dedup = new Map<string, { ms: number; iso: string; label: string }>();

  for (const pt of points) {
    if (pt.ms < minMs) minMs = pt.ms;
    if (pt.ms > maxMs) maxMs = pt.ms;
    const key = pt.iso.slice(0, 16);
    if (!dedup.has(key)) {
      dedup.set(key, pt);
    }
  }

  if (maxMs - minMs < 3_600_000) {
    minMs -= 3_600_000;
    maxMs += 3_600_000;
  } else {
    const pad = Math.round((maxMs - minMs) * 0.05);
    minMs -= pad;
    maxMs += pad;
  }

  const markers = Array.from(dedup.values()).sort((a, b) => a.ms - b.ms);
  return { minMs, maxMs, markers };
}

export interface BlastNodeView {
  id: string;
  label: string;
  status: ClaimStatus;
  jtmsLabel: "IN" | "OUT";
  probability: number;
  isSeed: boolean;
  isImpacted: boolean;
  deltaProb: number | null;
  transitionText: string | null;
  layer: number;
  raw: GraphNode;
}

export interface BlastEdgeView {
  id: string;
  source: string;
  target: string;
  edgeType: string;
  highlighted: boolean;
}

const DAG_EDGE_TYPES = new Set([
  "DEPENDS_ON",
  "INVALIDATES",
  "REINSTATES",
  "SUPERSEDES",
  "MODIFIES",
  "CONTRADICTS",
]);

/** Build a layered DAG representation for `@xyflow/react` and counterfactual simulations. */
export function buildBlastRadiusGraph(
  nodes: GraphNode[],
  edges: GraphEdge[],
  focusClaimId: string | null,
  simulation: SimulationResponse | null,
): { nodes: BlastNodeView[]; edges: BlastEdgeView[] } {
  const nodeMap = new Map<string, GraphNode>();
  for (const node of nodes) {
    nodeMap.set(node.claim_id, node);
  }

  const relevantEdges = edges.filter(
    (e) =>
      DAG_EDGE_TYPES.has(e.edge_type) &&
      nodeMap.has(e.src_id) &&
      nodeMap.has(e.dst_id),
  );

  const seedSet = new Set<string>(simulation?.hypothetical_flip_out ?? []);
  if (focusClaimId && nodeMap.has(focusClaimId)) {
    seedSet.add(focusClaimId);
  }
  const impactedSet = new Set<string>(simulation?.impacted_ids ?? []);

  // Collect connected component around focus/simulation, or all dependency edges if none selected.
  const includedIds = new Set<string>();
  if (seedSet.size > 0 || impactedSet.size > 0) {
    const queue = [...seedSet, ...impactedSet];
    for (const id of queue) {
      if (nodeMap.has(id)) includedIds.add(id);
    }
    let idx = 0;
    while (idx < queue.length) {
      const curr = queue[idx++];
      for (const edge of relevantEdges) {
        const neighbor =
          edge.src_id === curr ? edge.dst_id : edge.dst_id === curr ? edge.src_id : null;
        if (neighbor && !includedIds.has(neighbor)) {
          includedIds.add(neighbor);
          queue.push(neighbor);
        }
      }
    }
  } else {
    for (const edge of relevantEdges) {
      includedIds.add(edge.src_id);
      includedIds.add(edge.dst_id);
    }
  }

  if (includedIds.size === 0) {
    for (const node of nodes.slice(0, 12)) {
      includedIds.add(node.claim_id);
    }
  }

  const filteredEdges = relevantEdges.filter(
    (e) => includedIds.has(e.src_id) && includedIds.has(e.dst_id),
  );

  // Simple topological layering: grounded premises at layer 0, dependents pushed right.
  const layers = new Map<string, number>();
  for (const id of includedIds) {
    layers.set(id, 0);
  }
  for (let pass = 0; pass < Math.min(8, includedIds.size); pass++) {
    for (const e of filteredEdges) {
      if (e.edge_type === "DEPENDS_ON") {
        // src depends on dst => dst is upstream (lower layer), src is downstream (higher layer)
        const up = layers.get(e.dst_id) ?? 0;
        const down = layers.get(e.src_id) ?? 0;
        if (down <= up) layers.set(e.src_id, up + 1);
      } else {
        const srcL = layers.get(e.src_id) ?? 0;
        const dstL = layers.get(e.dst_id) ?? 0;
        if (dstL <= srcL) layers.set(e.dst_id, srcL + 1);
      }
    }
  }

  const dagNodes: BlastNodeView[] = Array.from(includedIds).map((id) => {
    const raw = nodeMap.get(id)!;
    const tr = simulation?.transitions?.[id];
    const transitionText = tr
      ? `${String(tr.from_status ?? "?")} → ${String(tr.to_status ?? "?")}`
      : null;
    const deltaVal = simulation?.delta_prob?.[id];
    return {
      id,
      label: raw.surface_text || `${raw.predicate} = ${formatClaimValue(raw.object_value)}`,
      status: raw.status,
      jtmsLabel: raw.jtms_label,
      probability: raw.projected_probability,
      isSeed: simulation?.hypothetical_flip_out?.includes(id) ?? id === focusClaimId,
      isImpacted: impactedSet.has(id),
      deltaProb: typeof deltaVal === "number" ? deltaVal : null,
      transitionText,
      layer: layers.get(id) ?? 0,
      raw,
    };
  });

  const dagEdges: BlastEdgeView[] = filteredEdges.map((e) => {
    // Orient DEPENDS_ON from prerequisite -> dependent so blast shockwaves flow left-to-right.
    const source = e.edge_type === "DEPENDS_ON" ? e.dst_id : e.src_id;
    const target = e.edge_type === "DEPENDS_ON" ? e.src_id : e.dst_id;
    const highlighted =
      (seedSet.has(source) || impactedSet.has(source)) &&
      (impactedSet.has(target) || seedSet.has(target));
    return {
      id: e.id,
      source,
      target,
      edgeType: e.edge_type,
      highlighted,
    };
  });

  return { nodes: dagNodes, edges: dagEdges };
}

/** Build `/v1/graph` query path without empty parameters. */
export function buildGraphPath(params?: {
  t_valid?: string | null;
  t_tx?: string | null;
  include_history?: boolean | null;
}): string {
  if (!params) {
    return "/v1/graph";
  }
  const search = new URLSearchParams();
  if (params.t_valid) search.set("t_valid", params.t_valid);
  if (params.t_tx) search.set("t_tx", params.t_tx);
  if (typeof params.include_history === "boolean") {
    search.set("include_history", String(params.include_history));
  }
  const qs = search.toString();
  return qs ? `/v1/graph?${qs}` : "/v1/graph";
}
