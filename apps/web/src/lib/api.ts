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

async function responseError(response: Response): Promise<ApiError> {
  let detail = response.statusText || "Request failed";
  try {
    const body: { detail?: unknown } = await response.json();
    if (typeof body.detail === "string" && body.detail) {
      detail = body.detail;
    }
  } catch {
    // Keep the HTTP status when the response has no JSON error body.
  }
  return new ApiError(response.status, detail);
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
    throw await responseError(res);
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

export async function streamChatTurn(
  payload: {
    message: string;
    history: { role: "user" | "assistant"; content: string }[];
    source_id?: string;
    authority_tier?: string;
    context_frame?: Record<string, string>;
    t_ref?: string | null;
  },
  handlers?: {
    onTrace?: (trace: Partial<ChatTurnResponse>) => void;
    onToken?: (token: string) => void;
  },
): Promise<ChatTurnResponse> {
  const res = await fetch(`${API_BASE_URL}/v1/chat/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    cache: "no-store",
  });

  if (!res.ok) throw await responseError(res);
  if (!res.body) throw new Error("The chat response had no stream. Check the memory trace before retrying.");

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let finalResponse: ChatTurnResponse | null = null;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split(/\r?\n\r?\n/);
    buffer = parts.pop() ?? "";
    for (const part of parts) {
      const line = part.trim();
      if (!line.startsWith("data:")) continue;
      const jsonStr = line.slice(5).trim();
      if (!jsonStr) continue;
      try {
        const evt = JSON.parse(jsonStr) as {
          type?: string;
          token?: string;
          tool_calls?: ChatTurnResponse["tool_calls"];
          highlighted_claim_ids?: string[];
          naive_rag_comparison?: ChatTurnResponse["naive_rag_comparison"];
          assistant_message?: string;
          state_hash?: string;
        };
        if (evt.type === "trace") {
          handlers?.onTrace?.({
            tool_calls: evt.tool_calls,
            highlighted_claim_ids: evt.highlighted_claim_ids,
            naive_rag_comparison: evt.naive_rag_comparison,
            state_hash: evt.state_hash,
          });
        } else if (evt.type === "token" && typeof evt.token === "string") {
          handlers?.onToken?.(evt.token);
        } else if (evt.type === "done") {
          finalResponse = {
            assistant_message: evt.assistant_message ?? "",
            tool_calls: evt.tool_calls ?? [],
            highlighted_claim_ids: evt.highlighted_claim_ids ?? [],
            naive_rag_comparison: evt.naive_rag_comparison ?? null,
            state_hash: evt.state_hash ?? "",
          };
        }
      } catch {
        // Ignore malformed SSE chunks cleanly
      }
    }
  }

  if (finalResponse) {
    return finalResponse;
  }
  throw new Error("The chat stream ended early. Check the memory trace before retrying.");
}

export function resetWorkspace(): Promise<{ reset: boolean; state_hash: string }> {
  return requestJson<{ reset: boolean; state_hash: string }>("/v1/reset", {
    method: "POST",
  });
}
