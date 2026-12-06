import { buildGraphPath } from "./epistemic";
import type {
  AuditVerifyResponse,
  ChatTurnResponse,
  ClaimHistoryResponse,
  ConflictsResponse,
  GraphResponse,
  HealthResponse,
  IngestResult,
  MemoryQueryRequest,
  MeshBenchReport,
  ObservationRequest,
  QueryMode,
  RagCompareResponse,
  ResolveConflictResponse,
  RetractResponse,
  RetrievalResult,
  ScenarioListResponse,
  ScenarioRunResponse,
  SimulationResponse,
  TamperRestoreResponse,
  TamperSimulateResponse,
  TelemetryResponse,
} from "./types";

export const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_URL?.replace(/\/+$/, "") || "http://localhost:8000";

export class ApiError extends Error {
  status: number;
  detail: string;

  constructor(status: number, detail: string) {
    super(`API ${status}: ${detail}`);
    this.status = status;
    this.detail = detail;
  }
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const url = `${API_BASE_URL}${path.startsWith("/") ? path : `/${path}`}`;
  const res = await fetch(url, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
    cache: "no-store",
  });

  if (!res.ok) {
    let detail = res.statusText || "Request failed";
    try {
      const errBody = (await res.json()) as { detail?: string };
      if (errBody?.detail) {
        detail = errBody.detail;
      }
    } catch {
      // Ignore non-JSON error payloads
    }
    throw new ApiError(res.status, detail);
  }

  return (await res.json()) as T;
}

export function getEventsStreamUrl(): string {
  return `${API_BASE_URL}/v1/events/stream`;
}

export function getHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/v1/health");
}

export function listScenarios(): Promise<ScenarioListResponse> {
  return requestJson<ScenarioListResponse>("/v1/scenarios");
}

export function runScenario(
  name: string,
  options?: { stepIndex?: number | null; reset?: boolean },
): Promise<ScenarioRunResponse> {
  const params = new URLSearchParams();
  if (typeof options?.stepIndex === "number") {
    params.set("step_index", String(options.stepIndex));
  }
  if (typeof options?.reset === "boolean") {
    params.set("reset", String(options.reset));
  }
  const qs = params.toString();
  const suffix = qs ? `?${qs}` : "";
  return requestJson<ScenarioRunResponse>(`/v1/scenarios/${encodeURIComponent(name)}/run${suffix}`, {
    method: "POST",
  });
}

export function postObservation(req: ObservationRequest): Promise<IngestResult> {
  return requestJson<IngestResult>("/v1/observations", {
    method: "POST",
    body: JSON.stringify(req),
  });
}

export function queryMemory(req: MemoryQueryRequest): Promise<RetrievalResult> {
  return requestJson<RetrievalResult>("/v1/memory/query", {
    method: "POST",
    body: JSON.stringify(req),
  });
}

export function getGraph(params?: {
  t_valid?: string | null;
  t_tx?: string | null;
  include_history?: boolean | null;
}): Promise<GraphResponse> {
  return requestJson<GraphResponse>(buildGraphPath(params));
}

export function getClaimHistory(claimId: string): Promise<ClaimHistoryResponse> {
  return requestJson<ClaimHistoryResponse>(`/v1/claims/${encodeURIComponent(claimId)}/history`);
}

export function getConflicts(): Promise<ConflictsResponse> {
  return requestJson<ConflictsResponse>("/v1/conflicts");
}

export function resolveConflict(
  claimId: string,
  payload: { winner_claim_id?: string | null; actor_id?: string; rationale?: string },
): Promise<ResolveConflictResponse> {
  return requestJson<ResolveConflictResponse>(
    `/v1/conflicts/${encodeURIComponent(claimId)}/resolve`,
    {
      method: "POST",
      body: JSON.stringify(payload),
    },
  );
}

export function retractEvidence(
  claimId: string,
  payload: { actor_id?: string; reason?: string },
): Promise<RetractResponse> {
  return requestJson<RetractResponse>(
    `/v1/evidence/${encodeURIComponent(claimId)}/retract`,
    {
      method: "POST",
      body: JSON.stringify(payload),
    },
  );
}

export function simulateBlastRadius(claimIds: string[]): Promise<SimulationResponse> {
  return requestJson<SimulationResponse>("/v1/simulations", {
    method: "POST",
    body: JSON.stringify({ claim_ids: claimIds }),
  });
}

export function verifyAudit(): Promise<AuditVerifyResponse> {
  return requestJson<AuditVerifyResponse>("/v1/audit/verify");
}

export function simulateTamper(seq?: number | null): Promise<TamperSimulateResponse> {
  const qs = typeof seq === "number" ? `?seq=${seq}` : "";
  return requestJson<TamperSimulateResponse>(`/v1/audit/simulate-tamper${qs}`, {
    method: "POST",
  });
}

export function restoreTamper(): Promise<TamperRestoreResponse> {
  return requestJson<TamperRestoreResponse>("/v1/audit/restore-tamper", {
    method: "POST",
  });
}

export function compareRagBaseline(payload: {
  query_text: string;
  mode?: QueryMode;
  frame?: Record<string, string>;
  t_valid?: string | null;
  t_tx?: string | null;
  entities?: string[];
  predicate_hints?: string[];
  top_k?: number;
}): Promise<RagCompareResponse> {
  return requestJson<RagCompareResponse>("/v1/rag-baseline/compare", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function runBenchmarks(payload?: {
  num_scenarios?: number;
  seed?: number;
}): Promise<MeshBenchReport> {
  return requestJson<MeshBenchReport>("/v1/benchmarks/run", {
    method: "POST",
    body: JSON.stringify(payload ?? { num_scenarios: 8, seed: 42 }),
  });
}

export function getTelemetry(): Promise<TelemetryResponse> {
  return requestJson<TelemetryResponse>("/v1/telemetry");
}

export function sendChatTurn(payload: {
  message: string;
  history: { role: "user" | "assistant"; content: string }[];
  source_id?: string;
  authority_tier?: string;
  context_frame?: Record<string, string>;
  t_ref?: string | null;
}): Promise<ChatTurnResponse> {
  return requestJson<ChatTurnResponse>("/v1/chat", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function resetWorkspace(): Promise<{ reset: boolean; state_hash: string }> {
  return requestJson<{ reset: boolean; state_hash: string }>("/v1/reset", {
    method: "POST",
  });
}
