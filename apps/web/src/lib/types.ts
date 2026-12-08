export type ClaimStatus =
  | "ACTIVE"
  | "SUPERSEDED"
  | "MODIFIED"
  | "DISPUTED"
  | "REJECTED"
  | "STALE_DEPENDENCY";

export type ActionType =
  | "ADD"
  | "REPLACE"
  | "MODIFY"
  | "COEXIST"
  | "REJECT"
  | "DISPUTED"
  | "CORROBORATE"
  | "RETRACT"
  | "REINSTATE";

export type AuthorityTier =
  | "T1_SYSTEM_OF_RECORD"
  | "T2_OWNER_OR_EXEC"
  | "T3_TEAM_OR_CHAT"
  | "T4_UNVERIFIED_EXTERNAL";

export type QueryMode =
  | "PRESENT"
  | "AS_OF"
  | "AUDIT"
  | "BLAST_RADIUS"
  | "EXPLAIN"
  | "DIFF";

export interface Opinion {
  b: number;
  d: number;
  u: number;
  a: number;
  projected_probability?: number;
}

export interface ContextFrame {
  dimensions: Record<string, string>;
  context_hash?: string;
}

export interface JsonPatchOp {
  op: string;
  path: string;
  value?: unknown;
  from?: string;
}

export interface Assertion {
  assertion_id: string;
  claim_id: string;
  episode_id: string;
  source_id: string;
  root_origin_id: string;
  authority_tier: AuthorityTier;
  t_observed: string;
  modality: string;
  channel_auth: string;
  opinion: Opinion;
  instruction_in_data: boolean;
  signature: string | null;
  raw_excerpt: string;
}

export interface Claim {
  claim_id: string;
  rev: number;
  slot_key: string;
  subject_uri: string;
  predicate: string;
  object_value: unknown;
  object_entity_id: string | null;
  qualifiers: Record<string, unknown>;
  surface_text: string;
  context_frame: ContextFrame;
  t_valid_start: string;
  t_valid_end: string | null;
  t_tx_start: string;
  t_tx_end: string | null;
  decay_half_life_days: number | null;
  status: ClaimStatus;
  jtms_label: "IN" | "OUT";
  opinion: Opinion;
  authority_tier: AuthorityTier;
  primary_source_id: string;
  root_origin_ids: string[];
  decision_id: string | null;
  json_patch_from: JsonPatchOp[] | Record<string, unknown> | null;
  locked: boolean;
  is_grounded_premise: boolean;
  assertions: Assertion[];
  schema_provisional: boolean;
}

export interface ScoreBreakdownNode {
  total: number;
  authority: number;
  corroboration: number;
  recency: number;
  specificity: number;
  cue: number;
  raw?: Record<string, number>;
  elapsed_days?: number;
  independent_roots?: number;
  authority_tier?: string;
  aged_opinion?: {
    b: number;
    d: number;
    u: number;
    a: number;
    p: number;
  };
}

export interface Decision {
  decision_id: string;
  episode_id: string | null;
  incoming_claim_id: string;
  target_claim_ids: string[];
  action: ActionType;
  relation_label: string;
  margin: number;
  incoming_score: number;
  incumbent_score: number;
  scorecard: {
    policy?: Record<string, unknown>;
    challenger_breakdown?: ScoreBreakdownNode;
    incumbent_breakdown?: ScoreBreakdownNode;
    gates?: { triggered?: string | null };
    step_summary?: string[];
    [key: string]: unknown;
  };
  rationale: string;
  json_patch: JsonPatchOp[] | null;
  affected_claim_ids: string[];
  classifier_tier: string;
  created_at: string;
}

export interface Justification {
  just_id: string;
  target_claim_id: string;
  in_claims: string[];
  out_claims: string[];
  rule_type: string;
  propagation_weight: number;
  is_grounded: boolean;
  created_at: string;
}

export interface AuditEntry {
  entry_id: string;
  seq: number;
  event_type: string;
  actor_id: string;
  claim_id: string | null;
  decision_id: string | null;
  episode_id: string | null;
  payload: Record<string, unknown>;
  payload_sha256: string;
  prev_entry_hash: string;
  entry_hash: string;
  signature: string | null;
  created_at: string;
}

export interface ProofCertificate {
  claim_id: string;
  temporal_constraints_ok: boolean;
  context_constraints_ok: boolean;
  source_authorized: boolean;
  unresolved_conflicts: string[];
  grounded_justifications: string[];
  ledger_root_hash: string;
  epistemic_debt: number;
  verified_at: string;
  notes: string[];
}

export interface VramStats {
  cuda_available: boolean;
  device: string;
  gpu_name: string;
  allocated_mb: number;
  reserved_mb: number;
  max_allocated_mb: number;
  total_mb: number;
  embedder_loaded: boolean;
  nli_loaded: boolean;
  use_fallback: boolean;
  embed_calls: number;
  nli_calls: number;
}

export interface HealthResponse {
  status: string;
  store_mode: string;
  backends: {
    postgres: boolean;
    falkordb: boolean;
  };
  claim_count: number;
  entity_count: number;
  audit_count: number;
  ledger_valid: boolean;
  first_invalid_index: number | null;
  state_hash: string;
  vram: VramStats;
}

export interface SampleQuery {
  label?: string;
  query_text: string;
  mode?: QueryMode;
  frame?: Record<string, string>;
  t_valid?: string;
  t_tx?: string;
  t_tx_compare?: string;
  entities?: string[];
  predicate_hints?: string[];
}

export interface ScenarioMeta {
  scenario_id: string;
  title: string;
  description: string;
  event_count: number;
  sample_queries: SampleQuery[];
}

export interface ScenarioListResponse {
  scenarios: ScenarioMeta[];
}

export interface ScenarioEventItem {
  step: number;
  step_index: number;
  act: string;
  title: string;
  episode_id: string;
  payload: string;
  source_id: string;
  authority_tier: AuthorityTier;
  t_ref: string;
  expected_actions: string[];
  expected_highlights: string;
  actions: ActionType[];
  decisions: Decision[];
  claims: Claim[];
  jtms_transitions: Record<string, Record<string, unknown>>;
  constraint_alerts: Record<string, unknown>[];
  stage_timings_ms: Record<string, number>;
  state_hash: string;
}

export interface ScenarioRunSummary {
  steps_executed: number;
  total_steps: number;
  add_count: number;
  coexist_count: number;
  modify_count: number;
  replace_count: number;
  rejected_count: number;
  disputed_count: number;
  cascade_stale_seen: number;
  reinstated_seen: number;
  total_claims: number;
  naive_rag_chunks: number;
  ledger_valid: boolean;
  state_hash: string;
}

export interface ScenarioRunResponse {
  scenario_id: string;
  title: string;
  events: ScenarioEventItem[];
  cumulative_events: ScenarioEventItem[];
  summary: ScenarioRunSummary;
  sample_queries: SampleQuery[];
}

export interface ObservationRequest {
  payload: string;
  source_id?: string;
  root_origin_id?: string | null;
  authority_tier?: AuthorityTier;
  t_ref?: string | null;
  channel_auth?: string;
  structured_hints?: Record<string, unknown>[] | Record<string, unknown> | null;
  context_frame?: Record<string, string> | null;
  metadata?: Record<string, unknown>;
  episode_id?: string | null;
}

export interface IngestResult {
  episode_id: string;
  claims: Claim[];
  decisions: Decision[];
  quarantined: Record<string, unknown>[];
  skipped: Record<string, unknown>[];
  jtms_transitions: Record<string, Record<string, unknown>>;
  constraint_alerts: Record<string, unknown>[];
  audit_entry_ids: string[];
  stage_timings_ms: Record<string, number>;
  state_hash: string;
  naive_rag_chunks?: number;
}

export interface MemoryQueryRequest {
  query_text: string;
  mode?: QueryMode | null;
  frame?: Record<string, string>;
  t_valid?: string | null;
  t_tx?: string | null;
  t_tx_compare?: string | null;
  entities?: string[];
  predicate_hints?: string[];
  top_k?: number;
  include_proof?: boolean;
  include_disputed?: boolean;
}

export interface RetrievedClaim {
  claim: Claim;
  score: number;
  score_breakdown: Record<string, number>;
  certificate: ProofCertificate;
  warnings: string[];
}

export interface QuerySpecResponse {
  query_text: string;
  mode: QueryMode;
  frame: ContextFrame;
  t_valid: string | null;
  t_tx: string | null;
  t_tx_compare: string | null;
  entities: string[];
  predicate_hints: string[];
  top_k: number;
  include_proof: boolean;
  include_disputed: boolean;
}

export interface RetrievalResult {
  query: QuerySpecResponse;
  mode: QueryMode;
  claims: RetrievedClaim[];
  leak_count: number;
  epistemic_debt: number;
  synthesized_answer: string | null;
  warnings: string[];
  ledger_root_hash: string;
  latency_ms: number;
  diff_summary: Record<string, unknown>;
  blast_radius: Record<string, unknown>;
  explanations: Record<string, unknown>;
}

export interface GraphNode {
  id: string;
  kind?: string;
  claim_id: string;
  rev?: number;
  slot_key?: string;
  subject_uri?: string;
  predicate: string;
  object_value: unknown;
  object_entity_id?: string | null;
  surface_text: string;
  status: ClaimStatus;
  jtms_label: "IN" | "OUT";
  opinion: Opinion;
  projected_probability: number;
  context_frame: Record<string, string>;
  context_hash?: string;
  t_valid_start: string;
  t_valid_end: string | null;
  t_tx_start: string;
  t_tx_end: string | null;
  authority_tier: AuthorityTier;
  primary_source_id: string;
  is_grounded_premise: boolean;
  epistemic_debt: number;
  visible_at_view: boolean;
  json_patch_from: JsonPatchOp[] | Record<string, unknown> | null;
  qualifiers: Record<string, unknown>;
}

export interface GraphEdge {
  id: string;
  src_id: string;
  dst_id: string;
  edge_type: string;
  properties: Record<string, unknown>;
}

export interface EntityRecord {
  entity_id: string;
  uri: string;
  canonical_name: string;
  entity_type: string;
  aliases: {
    alias_id: string;
    entity_id: string;
    surface: string;
    normalized: string;
    t_valid_start: string;
    t_valid_end: string | null;
    source_id: string | null;
    confidence: number;
  }[];
  merged_into: string | null;
  split_from: string | null;
  status: string;
  metadata: Record<string, unknown>;
  created_at: string;
}

export interface GraphMetrics {
  total_claims: number;
  visible_claims: number;
  active_count: number;
  superseded_count: number;
  modified_count: number;
  stale_count: number;
  disputed_count: number;
  rejected_count: number;
  entity_count: number;
  edge_count: number;
  total_epistemic_debt: number;
  ledger_valid: boolean;
  state_hash: string;
}

export interface GraphResponse {
  nodes: GraphNode[];
  edges: GraphEdge[];
  entities: EntityRecord[];
  metrics: GraphMetrics;
}

export interface ClaimHistoryResponse {
  claim: Claim;
  slot_key: string;
  revisions: Claim[];
  decisions: Decision[];
  edges: {
    edge_id?: string;
    src_id: string;
    dst_id: string;
    edge_type: string;
    properties: Record<string, unknown>;
    created_at?: string;
  }[];
  justifications: Justification[];
  audit_entries: AuditEntry[];
  proof_certificate: ProofCertificate;
}

export interface ConflictsResponse {
  disputed_claims: Claim[];
  disputed_clusters: { slot_key: string; claims: Claim[] }[];
  stale_claims: Claim[];
  constraint_alerts: Claim[];
  rejected_claims: Claim[];
}

export interface ResolveConflictResponse {
  resolved_claim_id: string;
  superseded_claim_ids: string[];
  jtms_transitions: Record<string, Record<string, unknown>>;
  state_hash: string;
}

export interface RetractResponse {
  retracted_claim_id: string;
  reinstated_claim_ids: string[];
  jtms_transitions: Record<string, Record<string, unknown>>;
  audit_entry_ids: string[];
  state_hash: string;
}

export interface SimulationResponse {
  hypothetical_flip_out: string[];
  impacted_ids: string[];
  transitions: Record<string, Record<string, unknown>>;
  delta_prob: Record<string, number>;
  justification_paths: Record<string, string[]>;
  claim_summaries?: Record<string, GraphNode>;
  state_hash?: string;
}

export interface AuditVerifyResponse {
  valid: boolean;
  first_invalid_index: number | null;
  block_count: number;
  root_hash: string;
  tamper_active: boolean;
  entries: AuditEntry[];
}

export interface TamperSimulateResponse {
  tampered: boolean;
  valid: boolean;
  first_invalid_index: number | null;
  tampered_seq: number;
}

export interface TamperRestoreResponse {
  restored: boolean;
  valid: boolean;
  first_invalid_index: number | null;
  block_count: number;
}

export interface NaiveRagHit {
  episode_id: string;
  subject: string;
  predicate: string;
  value: string;
  text: string;
  frame: Record<string, string>;
  t_ref: string;
  score: number;
  authority_tier?: string;
  is_stale_or_rejected_leak: boolean;
  is_wrong_frame_leak: boolean;
}

export interface RagCompareResponse {
  query: {
    query_text: string;
    mode: QueryMode;
    frame: Record<string, string>;
    t_valid: string | null;
    t_tx: string | null;
    entities: string[];
    predicate_hints: string[];
    top_k: number;
  };
  memorymesh: {
    leak_count: number;
    epistemic_debt: number;
    latency_ms: number;
    claims: RetrievedClaim[];
    warnings: string[];
    synthesized_answer: string | null;
  };
  naive_rag: {
    results: NaiveRagHit[];
    stale_or_rejected_leaks: number;
    frame_leaks: number;
    total_leaks: number;
    synthesized_answer: string;
    answer_kind?: "model" | "extractive";
  };
}

export interface MeshBenchSystemMetrics {
  contradiction_f1: number;
  action_accuracy: number;
  destructive_error_rate: number;
  stale_memory_leakage_rate: number;
  cascade_f1: number;
  reinstatement_accuracy: number;
  bitemporal_audit_em: number;
  ece: number;
  p50_ms: number;
  p95_ms: number;
  events_evaluated: number;
  queries_evaluated: number;
}

export interface MeshBenchReport {
  benchmark: string;
  version: string;
  num_scenarios: number;
  seed: number;
  generated_at: string;
  systems: Record<string, MeshBenchSystemMetrics>;
  deltas_vs_naive_rag: Record<string, number>;
}

export interface LatencyStats {
  count: number;
  p50_ms: number;
  p95_ms: number;
  mean_ms?: number;
  max_ms?: number;
  min_ms?: number;
}

export interface LLMTelemetry {
  total_calls: number;
  live_calls: number;
  cache_hits: number;
  cache_misses: number;
  failovers: number;
  failed_calls: number;
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  tokens_by_provider: Record<string, { prompt_tokens?: number; completion_tokens?: number; total_tokens?: number; calls?: number }>;
  calls_by_stage: Record<string, number>;
  latency_ms_by_stage: Record<string, LatencyStats>;
  latency_ms_by_provider: Record<string, LatencyStats>;
  overall_p50_ms: number;
  overall_p95_ms: number;
  recent_calls: Record<string, unknown>[];
}

export interface TelemetryResponse {
  store_mode: string;
  llm: LLMTelemetry;
  local_ml: VramStats;
  pipeline_stages_ms: Record<string, LatencyStats>;
  store: {
    claims: number;
    entities: number;
    justifications: number;
    edges: number;
    decisions: number;
    audit_entries: number;
  };
  last_benchmark_report: MeshBenchReport | null;
}

export interface SsePacket {
  event: string;
  timestamp: string;
  data: Record<string, unknown>;
}

export interface ChatToolCall {
  id: string;
  tool_name:
    | "save_memory"
    | "search_memory"
    | "check_impact"
    | "resolve_conflict"
    | "compare_rag"
    | "time_travel_check";
  summary: string;
  status: "ok" | "blocked" | "alert";
  latency_ms: number;
  arguments: Record<string, unknown>;
  result: Record<string, unknown>;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  streaming?: boolean;
  senderLabel?: string;
  authorityLabel?: string;
  turnLabel?: string;
  toolCalls?: ChatToolCall[];
  highlightedIds?: string[];
  naiveRagComparison?: RagCompareResponse | null;
}

export interface ChatTurnResponse {
  assistant_message: string;
  tool_calls: ChatToolCall[];
  highlighted_claim_ids: string[];
  naive_rag_comparison: RagCompareResponse | null;
  state_hash: string;
}
