# MemoryMesh Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build **MemoryMesh** (`SNH-AI-03`) — a universal, non-hardcoded, conflict-aware bi-temporal epistemic memory engine with Subjective Logic provenance, ATMS context frames, cycle-safe JTMS truth maintenance, zero-leakage hybrid retrieval, `MeshBench` ablation harness, MCP server, and 4-pane Mission Control UI — ready to run and demo for SNH'26.

**Architecture:** A deterministic Python epistemic kernel (`chronos`, `frames`, `provenance`, `veritas`, `axiom`, `nexus`, `recall`) decoupled from I/O, backed by polyglot persistence (`PostgreSQL 18` ACID + `pgvector` + `WITHOUT OVERLAPS` + SHA-256 ledger, synced via transactional outbox to `FalkorDB` OpenCypher graph), powered by CUDA System-1 models on RTX 3050 (`BAAI/bge-base-en-v1.5` + `cross-encoder/nli-deberta-v3-base`) and a `Groq` <-> `Gemini Free API` structured LLM cascade with token/latency telemetry and record/replay cache. Exposed through `FastAPI` + `SSE`, an `MCP` tool server, and a `Next.js` + `Sigma.js` + `React Flow` + `D3` workbench.

**Tech Stack:** Python 3.12, FastAPI, Pydantic v2, PyTorch 2.5+ CUDA (`TRANSFORMERS_NO_TF=1`), `sentence-transformers`, `transformers`, `scipy`, `networkx`, `hypothesis`, `dateparser`, `pint`, `packaging`, `psycopg[binary]`, `pgvector`, `falkordb`, `google-genai`, `groq`, PostgreSQL 18, FalkorDB, Docker Compose, Next.js 15, TypeScript, Tailwind CSS, Sigma.js, React Flow, Playwright.

## Global Constraints

- **Deterministic Epistemic Core:** The LLM only proposes extraction, candidate disambiguation, or fallback semantic classification; `REPLACE | MODIFY | COEXIST | REJECT | DISPUTED` decisions and JTMS cascades are deterministic functions over typed evidence.
- **Universal & Non-Hardcoded:** No scenario-specific entity strings, titles, or hardcoded domain `if/else` logic inside `memorymesh/*`. Unseen predicates enter safely as `schema_provisional` (`cardinality=UNKNOWN`).
- **VRAM Cap (`4 GB RTX 3050`):** Local CUDA footprint must stay well under 4 GB (~1.2 GB using `bge-base-en-v1.5` + `nli-deberta-v3-base` in FP16/FP32 with `TRANSFORMERS_NO_TF=1`).
- **True Bi-Temporality & Append-Only Audit:** Half-open intervals `[t_valid_start, t_valid_end)` and `[t_tx_start, t_tx_end)`; records are never deleted; every state transition appends to a SHA-256 hash-chained `epistemic_audit_ledger`.
- **Zero Superseded Leakage:** `View(V, T, F)` pre-filtering and `assert_visible()` gate guarantee `0` `SUPERSEDED` / `REJECTED` records leak into `PRESENT` / `AS_OF` / `AUDIT` outputs.
- **SNH'26 Telemetry:** Every LLM and local-model call logs model name, provider, prompt/completion tokens, stage latency (ms), and GPU VRAM usage.
- **Security:** Never commit `.env` or API keys to GitHub.

---

## File Structure

- `pyproject.toml`, `.env.example`, `docker-compose.yml` — Python packaging, dependencies, env config, `PostgreSQL 18` (`pgvector/pgvector:pg18`) + `FalkorDB` containers.
- `memorymesh/config.py` — Typed `Settings` loading `.env`, model IDs, CUDA device selection, API keys, and record/replay mode.
- `memorymesh/domain/models.py` — Canonical enums (`ClaimStatus`, `ActionType`, `RelationLabel`, `AuthorityTier`, `QueryMode`) and Pydantic models (`Entity`, `Alias`, `ContextFrame`, `Opinion`, `Source`, `Claim`, `Justification`, `Decision`, `AuditEntry`, `Episode`, `QuerySpec`, `ProofCertificate`).
- `memorymesh/domain/registry.py` — `PredicateSpec`, `ConstraintRule`, `HornRule`, and `PredicateRegistry` loading YAML packs + dynamic `schema_provisional` registration.
- `memorymesh/chronos/intervals.py` — Half-open `TimeInterval`, `allen_relation()`, `is_concurrent()`, `intersection()`, and temporal overlap checks.
- `memorymesh/chronos/temporal_parser.py` — Deterministic relative/absolute/fiscal timestamp anchoring against `t_ref` + plausibility clamp.
- `memorymesh/frames/lattice.py` — `overlap()`, `subsumes()`, `specificity()`, `context_fit()`, and `carve_out_remainder()` for partial frame replacement.
- `memorymesh/provenance/subjective_logic.py` — `Opinion` algebra: `trust_discount`, `cumulative_fusion` (A-CBF), `averaging_fusion` (ABF), `conjunction`, `coproduct`, `negate`, `age_opinion`, `evidence_to_opinion`.
- `memorymesh/provenance/trust.py` — Authority tier priors, lineage grouping (`group_by_root`), Beta-reputation trust updates, and CUSUM poisoning detector.
- `memorymesh/provenance/ledger.py` — Canonical JSON serializer, SHA-256 hash chain computation, `LedgerVerifier`, and Ed25519 signature helper.
- `memorymesh/nexus/jtms.py` — `JTMSEngine` with bounded BFS blast radius, Well-Founded Least Fixed-Point Induction (cycle-safe), `recompute_derived_opinion`, automatic reinstatement, and non-mutating `simulate_shadow()`.
- `memorymesh/veritas/normalizer.py` — `pint` unit conversion, `semver` normalization, and typed slot value comparator.
- `memorymesh/axiom/calculus.py` — `dominance_score()` and deterministic `resolve_claim()` policy function emitting `ActionPlan`.
- `memorymesh/providers/local_ml.py` — CUDA RTX 3050 `LocalMLProvider` (`bge-base-en-v1.5` embeddings + `nli-deberta-v3-base` cross-encoder + `vram_stats()`).
- `memorymesh/providers/llm_router.py` — `LLMRouter` (`Groq` <-> `Gemini Free API`, structured Pydantic output, token/latency ledger, SHA-256 prompt record/replay cache).
- `memorymesh/storage/postgres.py` — PostgreSQL 18 DDL (`claims`, `active_functional_claims` with `WITHOUT OVERLAPS` + `btree_gist`, `epistemic_audit_ledger` trigger, `graph_outbox`), async/sync connection helpers, and bi-temporal SQL queries.
- `memorymesh/storage/falkordb_store.py` — `FalkorDBStore` OpenCypher writer/reader, 2–3 hop constraint search, blast-radius traversal, and view subgraph export.
- `memorymesh/storage/memory_store.py` — `MemoryStoreProtocol`, `InMemoryStore` (for fast deterministic unit/property/benchmark runs), and `PolyglotStore` (PostgreSQL 18 + FalkorDB outbox coordinator).
- `memorymesh/veritas/er.py` — 3-tier Entity Resolution (`EntityResolver`), pronoun quarantine, merge/split handling.
- `memorymesh/veritas/candidate_discovery.py` — 5-channel `CandidateDiscoverer` (slot, 1-hop, dense, lexical, 2–3 hop implicit rules).
- `memorymesh/veritas/classifier.py` — 3-tier `RelationClassifier` (`L0` Symbolic/Allen/Frame -> `L1` CUDA NLI -> `L2` LLM adjudication with symbolic veto).
- `memorymesh/recall/retriever.py` — `EpistemicRetriever` (`View(V,T,F)`, Dense+BM25+Trust-Weighted SciPy PPR, `assert_visible` I2 gate, `ProofCertificate`, `compute_epistemic_debt`).
- `memorymesh/engine.py` — `MemoryMeshEngine` orchestrating `ingest_episode()`, `query()`, `retract_assertion()`, `merge_entities()`, `simulate_change()`, `verify_audit_chain()`, and `get_telemetry()`.
- `predicates/default_companion.yaml` — Declarative predicates & rules covering executive/personal state + server/engineering state.
- `scenarios/founder_companion_14.json` — 14-event adversarial Founder/CEO & Senior Engineer Companion scenario.
- `benchmarks/meshbench/` — `generator.py`, `baselines.py`, `metrics.py`, `runner.py`.
- `apps/api/main.py` — FastAPI REST + SSE streaming endpoints (`/v1/*`).
- `apps/mcp_server/server.py` — MCP server exposing safe MemoryMesh tools.
- `apps/web/` — Next.js 15 Mission Control Workbench (`Sigma.js`, `React Flow`, `D3` ternary simplex + 2D bi-temporal scrubber, Naive RAG split-screen, `MeshBench` dashboard).

---

### Task 1: Project Scaffold, Dependencies & Docker Infrastructure

**Files:**
- Create: `pyproject.toml`
- Create: `.env.example`
- Create: `docker-compose.yml`
- Create: `memorymesh/__init__.py`
- Create: `memorymesh/config.py`
- Test: `tests/unit/test_config.py`

**Interfaces:**
- Produces: `memorymesh.config.Settings`, `get_settings() -> Settings`

- [ ] **Step 1: Write `pyproject.toml`, `.env.example`, and `docker-compose.yml`**

```toml
[build-system]
requires = ["setuptools>=68.0"]
build-backend = "setuptools.build_meta"

[project]
name = "memorymesh"
version = "0.1.0"
description = "Conflict-Aware Bi-Temporal Epistemic Memory Engine"
readme = "README.md"
requires-python = ">=3.11"
dependencies = [
  "fastapi>=0.115.0",
  "uvicorn[standard]>=0.30.0",
  "pydantic>=2.8.0",
  "pydantic-settings>=2.4.0",
  "pyyaml>=6.0.1",
  "dateparser>=1.2.0",
  "pint>=0.24",
  "packaging>=24.0",
  "networkx>=3.3",
  "scipy>=1.13",
  "numpy>=1.26",
  "rank-bm25>=0.2.2",
  "psycopg[binary]>=3.2.0",
  "pgvector>=0.3.5",
  "falkordb>=1.0.8",
  "cryptography>=43.0.0",
  "google-genai>=1.0.0",
  "groq>=0.11.0",
  "mcp>=1.2.0",
  "httpx>=0.27.0",
]

[project.optional-dependencies]
dev = ["pytest>=8.3.0", "pytest-asyncio>=0.24.0", "hypothesis>=6.112.0"]

[tool.pytest.ini_options]
testpaths = ["tests"]
asyncio_mode = "auto"
```

```env
# .env.example
POSTGRES_DSN=postgresql://memorymesh:memorymesh@localhost:5432/memorymesh
FALKORDB_HOST=localhost
FALKORDB_PORT=6379
GROQ_API_KEY=
GEMINI_API_KEY=
GROQ_MODEL=llama-3.3-70b-versatile
GROQ_FAST_MODEL=llama-3.1-8b-instant
GEMINI_MODEL=gemini-2.5-flash
EMBEDDING_MODEL=BAAI/bge-base-en-v1.5
NLI_MODEL=cross-encoder/nli-deberta-v3-base
LLM_CACHE_MODE=record_replay
LLM_CACHE_DIR=data/llm_cache
TRANSFORMERS_NO_TF=1
USE_TF=0
```

```yaml
services:
  postgres:
    image: pgvector/pgvector:pg18
    container_name: memorymesh_postgres
    environment:
      POSTGRES_USER: ${POSTGRES_USER:-memorymesh}
      POSTGRES_PASSWORD: ${POSTGRES_PASSWORD:-memorymesh}
      POSTGRES_DB: ${POSTGRES_DB:-memorymesh}
    ports:
      - "5432:5432"
    volumes:
      - pg_data:/var/lib/postgresql/data
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U memorymesh -d memorymesh"]
      interval: 3s
      timeout: 3s
      retries: 15

  falkordb:
    image: falkordb/falkordb:latest
    container_name: memorymesh_falkordb
    ports:
      - "6379:6379"
    volumes:
      - falkor_data:/data
    healthcheck:
      test: ["CMD", "redis-cli", "ping"]
      interval: 3s
      timeout: 3s
      retries: 15

volumes:
  pg_data:
  falkor_data:
```

- [ ] **Step 2: Write failing config test**

```python
# tests/unit/test_config.py
from memorymesh.config import get_settings


def test_default_settings_load_without_secrets():
    settings = get_settings()
    assert settings.embedding_model == "BAAI/bge-base-en-v1.5"
    assert settings.nli_model == "cross-encoder/nli-deberta-v3-base"
    assert settings.llm_cache_mode in {"live", "record_replay", "replay_only"}
    assert settings.postgres_dsn.startswith("postgresql://")
```

- [ ] **Step 3: Run test to verify failure, implement `memorymesh/config.py`, install dependencies, verify pass**

```python
# memorymesh/__init__.py
"""MemoryMesh: Conflict-Aware Bi-Temporal Epistemic Memory Engine."""

# memorymesh/config.py
import os
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict

os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_TF", "0")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    postgres_dsn: str = "postgresql://memorymesh:memorymesh@localhost:5432/memorymesh"
    falkordb_host: str = "localhost"
    falkordb_port: int = 6379
    falkordb_graph: str = "memorymesh"

    groq_api_key: str = ""
    gemini_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"
    groq_fast_model: str = "llama-3.1-8b-instant"
    gemini_model: str = "gemini-2.5-flash"

    embedding_model: str = "BAAI/bge-base-en-v1.5"
    nli_model: str = "cross-encoder/nli-deberta-v3-base"
    device: str = "auto"

    llm_cache_mode: str = "record_replay"
    llm_cache_dir: str = "data/llm_cache"
    max_candidates: int = 64
    jtms_max_depth: int = 8


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
```

Run: `pip install -e ".[dev]"` then `pytest tests/unit/test_config.py -v` -> Expected: PASS.

- [ ] **Step 4: Commit**

```bash
git add pyproject.toml .env.example docker-compose.yml memorymesh/__init__.py memorymesh/config.py tests/unit/test_config.py
git commit -m "chore: scaffold MemoryMesh package, Docker Compose, and settings"
```

---

### Task 2: Canonical Domain Models & Declarative/Provisional Predicate Registry

**Files:**
- Create: `memorymesh/domain/__init__.py`
- Create: `memorymesh/domain/models.py`
- Create: `memorymesh/domain/registry.py`
- Create: `predicates/default_companion.yaml`
- Test: `tests/unit/test_domain_and_registry.py`

**Interfaces:**
- Produces: `ClaimStatus`, `ActionType`, `RelationLabel`, `AuthorityTier`, `QueryMode`, `ContextFrame`, `Opinion`, `Entity`, `Alias`, `Source`, `Claim`, `Justification`, `Decision`, `AuditEntry`, `Episode`, `QuerySpec`, `ProofCertificate`, `PredicateSpec`, `ConstraintRule`, `HornRule`, `PredicateRegistry`

- [ ] **Step 1: Write failing tests for canonical models, `slot_key` hashing, and unknown/provisional predicate registration**

```python
# tests/unit/test_domain_and_registry.py
from datetime import datetime, timezone
from pathlib import Path
from memorymesh.domain.models import ContextFrame, Opinion, compute_slot_key
from memorymesh.domain.registry import PredicateRegistry, ValueType, Cardinality


def test_slot_key_is_deterministic_across_frame_key_order():
    f1 = ContextFrame(dimensions={"env": "prod", "region": "ap-south-1"})
    f2 = ContextFrame(dimensions={"region": "ap-south-1", "env": "prod"})
    assert f1.context_hash == f2.context_hash
    assert compute_slot_key("ent_srv_a", "runs_runtime", f1.context_hash) == compute_slot_key(
        "ent_srv_a", "runs_runtime", f2.context_hash
    )


def test_opinion_invariant_holds():
    op = Opinion(b=0.8, d=0.05, u=0.15, a=0.5)
    assert abs(op.projected_probability - 0.875) < 1e-6


def test_registry_loads_yaml_and_safely_registers_provisional_predicates():
    reg = PredicateRegistry.from_yaml(Path("predicates/default_companion.yaml"))
    assert reg.get("runs_runtime").cardinality == Cardinality.ONE
    assert reg.get("runs_runtime").value_type == ValueType.VERSION

    prov = reg.get_or_register_provisional("prefers_coffee_roast")
    assert prov.provisional is True
    assert prov.cardinality == Cardinality.UNKNOWN
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_domain_and_registry.py -v` -> Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `memorymesh/domain/models.py`, `memorymesh/domain/registry.py`, and `predicates/default_companion.yaml`**

Implement clean Pydantic v2 models including:
- `ClaimStatus` (`ACTIVE`, `SUPERSEDED`, `MODIFIED`, `DISPUTED`, `REJECTED`, `STALE_DEPENDENCY`)
- `ActionType` (`ADD`, `REPLACE`, `MODIFY`, `COEXIST`, `REJECT`, `DISPUTED`, `CORROBORATE`, `RETRACT`, `REINSTATE`)
- `RelationLabel` (`CONTRADICTION`, `REFINEMENT`, `CONTEXTUAL_SPLIT`, `TEMPORAL_SUCCESSION`, `CORROBORATION`, `ORTHOGONAL`)
- `AuthorityTier` (`T1_SYSTEM_OF_RECORD`, `T2_OWNER_OR_EXEC`, `T3_TEAM_OR_CHAT`, `T4_UNVERIFIED_EXTERNAL`)
- `ContextFrame` with normalized `dimensions: dict[str, str]` and deterministic SHA-256 `context_hash` (`ctx_...`)
- `Opinion(b, d, u, a)` validating `abs(b + d + u - 1.0) < 1e-5` and `projected_probability` property `b + a * u`
- `Claim`, `Entity`, `Alias`, `Source`, `Assertion`, `Justification`, `Decision`, `AuditEntry`, `Episode`, `QuerySpec`, `ProofCertificate`
- `PredicateRegistry` loading YAML `predicates`, `constraints`, and `rules`, plus `get_or_register_provisional()` creating safe `UNKNOWN`-cardinality entries for unseen topics.
- Create `predicates/default_companion.yaml` containing general executive/personal + engineering predicates (`runs_runtime`, `uses_library`, `requires_runtime`, `uses_jwt_alg`, `token_ttl_seconds`, `rate_limit_rps`, `dietary_preference`, `meeting_schedule`, `flight_arrival_time`, `travel_itinerary_status`, `release_cleared`, `compliance_status`, `log_retention_days`, `lives_in`, `works_at`, `depends_on`), plus compatibility denial constraints (`client_runtime_compat`, `flight_dinner_window`) and Horn transitive `depends_on` rules.

- [ ] **Step 4: Run test to verify pass**

Run: `pytest tests/unit/test_domain_and_registry.py -v` -> Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add memorymesh/domain/ predicates/default_companion.yaml tests/unit/test_domain_and_registry.py
git commit -m "feat: add canonical domain models and YAML/provisional predicate registry"
```

---

### Task 3: Bi-Temporal Interval Engine (`chronos`) & ATMS Context Scope Lattice (`frames`)

**Files:**
- Create: `memorymesh/chronos/__init__.py`
- Create: `memorymesh/chronos/intervals.py`
- Create: `memorymesh/chronos/temporal_parser.py`
- Create: `memorymesh/frames/__init__.py`
- Create: `memorymesh/frames/lattice.py`
- Test: `tests/unit/test_chronos_and_frames.py`

**Interfaces:**
- Consumes: `ContextFrame` from `memorymesh.domain.models`
- Produces:
  - `AllenRelation` enum (13 relations), `TimeInterval(start: datetime, end: datetime | None)`
  - `allen_relation(a: TimeInterval, b: TimeInterval) -> AllenRelation`
  - `intervals_overlap(a: TimeInterval, b: TimeInterval) -> bool`
  - `resolve_temporal_expression(expr: str, t_ref: datetime, tense: str = "PRESENT") -> TemporalParseResult`
  - `frames_overlap(f1: ContextFrame, f2: ContextFrame) -> bool`
  - `frame_subsumes(general: ContextFrame, specific: ContextFrame) -> bool`
  - `frame_specificity(f: ContextFrame) -> float`
  - `context_fit(claim_frame: ContextFrame, query_frame: ContextFrame) -> float`
  - `carve_out_remainder(incumbent: ContextFrame, challenger: ContextFrame) -> list[ContextFrame]`

- [ ] **Step 1: Write failing tests for all 13 Allen relations, deterministic temporal anchoring, plausibility clamp, and ATMS frame lattice**

```python
# tests/unit/test_chronos_and_frames.py
from datetime import datetime, timezone
from memorymesh.chronos.intervals import AllenRelation, TimeInterval, allen_relation, intervals_overlap
from memorymesh.chronos.temporal_parser import resolve_temporal_expression
from memorymesh.domain.models import ContextFrame
from memorymesh.frames.lattice import carve_out_remainder, context_fit, frame_specificity, frame_subsumes, frames_overlap


def dt(y, m, d):
    return datetime(y, m, d, tzinfo=timezone.utc)


def test_allen_distinguishes_succession_from_overlap():
    a = TimeInterval(dt(2026, 8, 1), dt(2026, 8, 18))
    b = TimeInterval(dt(2026, 8, 18), None)
    assert allen_relation(a, b) == AllenRelation.MEETS
    assert intervals_overlap(a, b) is False

    c = TimeInterval(dt(2026, 8, 10), None)
    assert allen_relation(a, c) == AllenRelation.OVERLAPS
    assert intervals_overlap(a, c) is True


def test_temporal_parser_anchors_relative_and_month_expressions():
    ref = dt(2026, 9, 5)
    aug = resolve_temporal_expression("in August", ref, tense="PAST")
    assert aug.interval.start == dt(2026, 8, 1)
    assert aug.interval.end == dt(2026, 9, 1)

    yest = resolve_temporal_expression("yesterday", ref, tense="PAST")
    assert yest.interval.start == dt(2026, 9, 4)


def test_frame_lattice_handles_prod_staging_disjoint_and_specificity():
    prod = ContextFrame(dimensions={"env": "prod"})
    staging = ContextFrame(dimensions={"env": "staging"})
    global_f = ContextFrame(dimensions={})
    ent_prod = ContextFrame(dimensions={"env": "prod", "tenant_tier": "enterprise"})

    assert frames_overlap(prod, staging) is False
    assert frames_overlap(global_f, prod) is True
    assert frame_subsumes(global_f, prod) is True
    assert frame_specificity(ent_prod) > frame_specificity(prod) > frame_specificity(global_f)
    assert context_fit(prod, prod) == 1.0
    assert 0.0 < context_fit(global_f, prod) < 1.0
    assert carve_out_remainder(global_f, prod)  # returns staging/dev remainders
```

- [ ] **Step 2: Run test to verify failure**

Run: `pytest tests/unit/test_chronos_and_frames.py -v` -> Expected: FAIL.

- [ ] **Step 3: Implement `intervals.py`, `temporal_parser.py`, and `lattice.py`**

Implement:
- Exact 13 Allen relations over half-open intervals `[start, end)` (`end=None` means `+inf`) with strict boundary comparisons (`MEETS` when `a.end == b.start` so adjacent intervals do NOT conflict).
- Deterministic parser using regex month/date-range rules + `dateparser` (`PREFER_DATES_FROM="past" | "future"`) + plausibility clamp flagging low-tier backdated anomalies.
- Context lattice with dimension hierarchy universes (`env: {dev, staging, prod}`, `tenant_tier: {free, pro, enterprise}`, `region: {eu, us, apac}`) and arbitrary string equality for unseen user-defined dimensions (non-hardcoded!).

- [ ] **Step 4: Run test to verify pass**

Run: `pytest tests/unit/test_chronos_and_frames.py -v` -> Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add memorymesh/chronos/ memorymesh/frames/ tests/unit/test_chronos_and_frames.py
git commit -m "feat: add Allen interval algebra, deterministic temporal parser, and ATMS context lattice"
```

---

### Task 4: Subjective Logic Provenance Calculus, Trust & Tamper-Evident Ledger

**Files:**
- Create: `memorymesh/provenance/__init__.py`
- Create: `memorymesh/provenance/subjective_logic.py`
- Create: `memorymesh/provenance/trust.py`
- Create: `memorymesh/provenance/ledger.py`
- Test: `tests/unit/test_provenance_and_ledger.py`

**Interfaces:**
- Consumes: `Opinion`, `AuthorityTier`, `Source`, `AuditEntry`
- Produces:
  - `trust_discount(trust: Opinion, assertion: Opinion) -> Opinion`
  - `cumulative_fusion(o1: Opinion, o2: Opinion) -> Opinion`
  - `averaging_fusion(o1: Opinion, o2: Opinion) -> Opinion`
  - `conjunction(opinions: list[Opinion]) -> Opinion`
  - `coproduct(opinions: list[Opinion]) -> Opinion`
  - `negate(o: Opinion) -> Opinion`
  - `age_opinion(o: Opinion, elapsed_days: float, half_life_days: float | None) -> Opinion`
  - `fuse_lineage_opinions(items: list[tuple[str, Opinion]]) -> Opinion`
  - `tier_prior_opinion(tier: AuthorityTier) -> Opinion`
  - `LedgerChain` (`append(...) -> AuditEntry`, `verify_all() -> tuple[bool, int | None]`)

- [ ] **Step 1: Write failing tests for Subjective Logic operators, Sybil root-lineage echo resistance, ageing, and SHA-256 tamper detection**

```python
# tests/unit/test_provenance_and_ledger.py
import pytest
from memorymesh.domain.models import AuthorityTier, Opinion
from memorymesh.provenance.ledger import LedgerChain
from memorymesh.provenance.subjective_logic import (
    age_opinion,
    averaging_fusion,
    cumulative_fusion,
    fuse_lineage_opinions,
    trust_discount,
)
from memorymesh.provenance.trust import tier_prior_opinion


def test_low_tier_source_cannot_produce_high_belief():
    rumor_src = tier_prior_opinion(AuthorityTier.T4_UNVERIFIED_EXTERNAL)
    raw = Opinion(b=0.90, d=0.05, u=0.05, a=0.5)
    disc = trust_discount(rumor_src, raw)
    assert disc.u >= 0.70
    assert disc.b <= 0.30


def test_sybil_echo_does_not_inflate_belief():
    single = Opinion(b=0.25, d=0.05, u=0.70, a=0.5)
    same_root = fuse_lineage_opinions([("root_1", single), ("root_1", single), ("root_1", single)])
    indep = fuse_lineage_opinions([("root_1", single), ("root_2", single), ("root_3", single)])
    assert abs(same_root.b - single.b) < 1e-6
    assert indep.b > same_root.b


def test_ageing_moves_belief_into_uncertainty_never_disbelief():
    op = Opinion(b=0.80, d=0.00, u=0.20, a=0.5)
    aged = age_opinion(op, elapsed_days=30.0, half_life_days=30.0)
    assert abs(aged.b - 0.40) < 1e-5
    assert aged.d == 0.0
    assert abs(aged.u - 0.60) < 1e-5


def test_ledger_chain_detects_single_byte_tamper():
    chain = LedgerChain()
    chain.append("INSERT", "clm_1", None, "src_1", {"v": "3.10"})
    chain.append("REPLACE", "clm_2", "clm_1", "src_1", {"v": "3.12"})
    ok, broken = chain.verify_all()
    assert ok is True and broken is None

    chain.entries[0].decision_trace["v"] = "3.99"
    ok, broken = chain.verify_all()
    assert ok is False and broken == 0
```

- [ ] **Step 2: Run test to verify failure**

Run: `pytest tests/unit/test_provenance_and_ledger.py -v` -> Expected: FAIL.

- [ ] **Step 3: Implement `subjective_logic.py`, `trust.py`, and `ledger.py`**

Implement exact Jøsang Subjective Logic operators preserving `b + d + u = 1` within `1e-9` clamping, root-lineage grouping (`ABF` within same `root_origin_id`, `A-CBF` across distinct roots), Beta-reputation trust updates, CUSUM anomaly tracker, and deterministic canonical-JSON `SHA-256` chaining (`LedgerChain`).

- [ ] **Step 4: Run test to verify pass**

Run: `pytest tests/unit/test_provenance_and_ledger.py -v` -> Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add memorymesh/provenance/ tests/unit/test_provenance_and_ledger.py
git commit -m "feat: add Subjective Logic algebra, Sybil-safe lineage fusion, and SHA-256 audit ledger"
```

---

### Task 5: Cycle-Safe Well-Founded JTMS Propagation & Shadow Counterfactuals

**Files:**
- Create: `memorymesh/nexus/__init__.py`
- Create: `memorymesh/nexus/jtms.py`
- Test: `tests/unit/test_jtms.py`

**Interfaces:**
- Consumes: `ClaimStatus`, `Opinion`, `Justification`
- Produces: `JTMSNode`, `JTMSEngine` (`propagate_change(seed_ids: list[str])`, `simulate_shadow(hypothetical_flip_out: list[str])`, `recompute_derived_opinion(...)`)

- [ ] **Step 1: Write failing tests for 3-hop cascade, disjunctive alternate justification resilience, automatic reinstatement, cyclic self-support collapse, and shadow simulation isolation**

```python
# tests/unit/test_jtms.py
from memorymesh.domain.models import ClaimStatus, Justification, Opinion
from memorymesh.nexus.jtms import JTMSEngine, JTMSNode


def make_node(cid: str, grounded: bool = True, b: float = 0.88) -> JTMSNode:
    return JTMSNode(
        claim_id=cid,
        is_grounded_premise=grounded,
        status=ClaimStatus.ACTIVE,
        jtms_label="IN",
        opinion=Opinion(b=b, d=0.0, u=round(1.0 - b, 6), a=0.5),
    )


def test_three_hop_cascade_and_reinstatement():
    nodes = {
        "e1": make_node("e1", True, 0.90),
        "e2": make_node("e2", True, 0.92),
        "e3": make_node("e3", False, 0.82),
        "e4": make_node("e4", False, 0.80),
    }
    nodes["e3"].justifications = [Justification(just_id="j1", target_claim_id="e3", in_claims=["e1", "e2"], out_claims=[])]
    nodes["e4"].justifications = [Justification(just_id="j2", target_claim_id="e4", in_claims=["e3"], out_claims=[])]
    nodes["e1"].dependents.add("e3")
    nodes["e2"].dependents.add("e3")
    nodes["e3"].dependents.add("e4")

    eng = JTMSEngine(nodes)
    # Supersede e1 -> e3 and e4 must flip to STALE_DEPENDENCY
    nodes["e1"].status = ClaimStatus.SUPERSEDED
    nodes["e1"].jtms_label = "OUT"
    trans = eng.propagate_change(["e1"])
    assert nodes["e3"].status == ClaimStatus.STALE_DEPENDENCY
    assert nodes["e4"].status == ClaimStatus.STALE_DEPENDENCY
    assert "e3" in trans and "e4" in trans

    # Reinstate e1 (or add alternate justification) -> e3 & e4 automatically reinstate!
    nodes["e1"].status = ClaimStatus.ACTIVE
    nodes["e1"].jtms_label = "IN"
    eng.propagate_change(["e1"])
    assert nodes["e3"].status == ClaimStatus.ACTIVE
    assert nodes["e4"].status == ClaimStatus.ACTIVE


def test_cycle_collapses_when_external_root_fails_and_shadow_does_not_mutate():
    nodes = {"r": make_node("r", True), "a": make_node("a", False), "b": make_node("b", False)}
    nodes["a"].justifications = [
        Justification(just_id="ja1", target_claim_id="a", in_claims=["r"], out_claims=[]),
        Justification(just_id="ja2", target_claim_id="a", in_claims=["b"], out_claims=[]),
    ]
    nodes["b"].justifications = [Justification(just_id="jb1", target_claim_id="b", in_claims=["a"], out_claims=[])]
    nodes["r"].dependents.add("a")
    nodes["a"].dependents.add("b")
    nodes["b"].dependents.add("a")

    eng = JTMSEngine(nodes)
    shadow = eng.simulate_shadow(["r"])
    assert "a" in shadow["impacted_ids"] and "b" in shadow["impacted_ids"]
    assert nodes["a"].status == ClaimStatus.ACTIVE  # shadow did not mutate real graph

    nodes["r"].status = ClaimStatus.SUPERSEDED
    nodes["r"].jtms_label = "OUT"
    eng.propagate_change(["r"])
    assert nodes["a"].status == ClaimStatus.STALE_DEPENDENCY
    assert nodes["b"].status == ClaimStatus.STALE_DEPENDENCY
```

- [ ] **Step 2: Run test to verify failure**

Run: `pytest tests/unit/test_jtms.py -v` -> Expected: FAIL.

- [ ] **Step 3: Implement `memorymesh/nexus/jtms.py`**

Implement bounded BFS blast radius, tentative `OUT` reset, Monotonic Least Fixed-Point well-founded induction, Subjective Logic conjunctive/coproduct belief recalculation, and `copy.deepcopy`-isolated `simulate_shadow()`.

- [ ] **Step 4: Run test to verify pass**

Run: `pytest tests/unit/test_jtms.py -v` -> Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add memorymesh/nexus/ tests/unit/test_jtms.py
git commit -m "feat: add cycle-safe JTMS propagation, reinstatement, and shadow simulation"
```

---

### Task 6: Deterministic Value Normalizer & Conflict Resolution Calculus (`axiom`)

**Files:**
- Create: `memorymesh/veritas/__init__.py`
- Create: `memorymesh/veritas/normalizer.py`
- Create: `memorymesh/axiom/__init__.py`
- Create: `memorymesh/axiom/calculus.py`
- Test: `tests/unit/test_normalizer_and_calculus.py`

**Interfaces:**
- Consumes: `Claim`, `RelationLabel`, `PredicateSpec`, `Opinion`, `intervals_overlap`, `frames_overlap`, `frame_specificity`
- Produces:
  - `normalize_value(value, value_type: ValueType) -> NormalizedValue`
  - `values_equal(v1: NormalizedValue, v2: NormalizedValue, value_type: ValueType, rel_tol: float = 1e-4) -> bool`
  - `dominance_score(claim: Claim, source_tier: AuthorityTier, ref_time: datetime, indep_roots: int) -> float`
  - `resolve_conflict(challenger: Claim, candidates: list[CandidateRelation], policy: PolicyConfig) -> ResolutionPlan`

- [ ] **Step 1: Write failing tests covering unit/semver normalization, `REPLACE`, `MODIFY`, `COEXIST`, `REJECT`, and `DISPUTED` deadlock**

```python
# tests/unit/test_normalizer_and_calculus.py
from datetime import datetime, timezone
from memorymesh.axiom.calculus import CandidateRelation, PolicyConfig, dominance_score, resolve_conflict
from memorymesh.domain.models import ActionType, AuthorityTier, Claim, ClaimStatus, ContextFrame, Opinion, RelationLabel
from memorymesh.domain.registry import ValueType
from memorymesh.veritas.normalizer import normalize_value, values_equal


def test_unit_and_semver_normalization():
    a = normalize_value("100 ms", ValueType.DURATION)
    b = normalize_value("0.1 s", ValueType.DURATION)
    assert values_equal(a, b, ValueType.DURATION) is True

    v1 = normalize_value("Python 3.10", ValueType.VERSION)
    v2 = normalize_value("3.12", ValueType.VERSION)
    assert v1.canonical == "3.10" and v2.canonical == "3.12"
    assert values_equal(v1, v2, ValueType.VERSION) is False


def _mk_claim(cid: str, val: str, env: str, tier_b: float, tier: AuthorityTier, day: int) -> Claim:
    return Claim(
        claim_id=cid,
        subject_uri="ent_srv_a",
        predicate="runs_runtime",
        object_value=val,
        surface_text=f"Server A runs {val} in {env}",
        context_frame=ContextFrame(dimensions={"env": env}),
        t_valid_start=datetime(2026, 8, day, tzinfo=timezone.utc),
        t_tx_start=datetime(2026, 8, day, tzinfo=timezone.utc),
        opinion=Opinion(b=tier_b, d=0.0, u=round(1.0 - tier_b, 6), a=0.5),
        authority_tier=tier,
        primary_source_id=f"src_{cid}",
    )


def test_calculus_decides_replace_coexist_reject_and_disputed():
    policy = PolicyConfig()
    inc = _mk_claim("c1", "3.10", "prod", 0.88, AuthorityTier.T1_SYSTEM_OF_RECORD, 1)

    # Tier 4 rumor -> REJECT
    rumor = _mk_claim("c2", "2.7", "prod", 0.22, AuthorityTier.T4_UNVERIFIED_EXTERNAL, 14)
    res_rej = resolve_conflict(rumor, [CandidateRelation(claim=inc, label=RelationLabel.CONTRADICTION)], policy)
    assert res_rej.primary_action == ActionType.REJECT

    # Staging vs Prod -> COEXIST
    stg = _mk_claim("c3", "3.12", "staging", 0.80, AuthorityTier.T2_OWNER_OR_EXEC, 10)
    res_co = resolve_conflict(stg, [CandidateRelation(claim=inc, label=RelationLabel.CONTEXTUAL_SPLIT)], policy)
    assert res_co.primary_action == ActionType.COEXIST

    # Tier 1 upgrade -> REPLACE
    upg = _mk_claim("c4", "3.12", "prod", 0.90, AuthorityTier.T1_SYSTEM_OF_RECORD, 20)
    res_rep = resolve_conflict(upg, [CandidateRelation(claim=inc, label=RelationLabel.CONTRADICTION)], policy)
    assert res_rep.primary_action == ActionType.REPLACE

    # Equal-tier tie -> DISPUTED
    tie = _mk_claim("c5", "3.11", "prod", 0.88, AuthorityTier.T1_SYSTEM_OF_RECORD, 1)
    res_disp = resolve_conflict(tie, [CandidateRelation(claim=inc, label=RelationLabel.CONTRADICTION)], policy)
    assert res_disp.primary_action == ActionType.DISPUTED
```

- [ ] **Step 2: Run test to verify failure**

Run: `pytest tests/unit/test_normalizer_and_calculus.py -v` -> Expected: FAIL.

- [ ] **Step 3: Implement `normalizer.py` and `calculus.py`**

Implement `pint` duration/quantity normalizer, `packaging.version` / regex SemVer normalizer, RFC-6902 qualifier diff helper, 5-term antisymmetric `dominance_score`, lexicographic safety gates (`PROVENANCE_INVALID`, `INSTRUCTION_IN_DATA`, `INTEGRITY`), and deterministic `resolve_conflict()` covering `ADD`, `COEXIST`, `MODIFY`, `REPLACE` (`SUCCESSION`/`CORRECTION`), `REJECT`, `CORROBORATE`, and `DISPUTED`.

- [ ] **Step 4: Run test to verify pass**

Run: `pytest tests/unit/test_normalizer_and_calculus.py -v` -> Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add memorymesh/veritas/normalizer.py memorymesh/veritas/__init__.py memorymesh/axiom/ tests/unit/test_normalizer_and_calculus.py
git commit -m "feat: add pint/semver normalizers and deterministic conflict resolution calculus"
```

---

### Task 7: Local CUDA System-1 Provider (`RTX 3050`) & Dual Groq/Gemini LLM Router

**Files:**
- Create: `memorymesh/providers/__init__.py`
- Create: `memorymesh/providers/local_ml.py`
- Create: `memorymesh/providers/llm_router.py`
- Test: `tests/unit/test_providers.py`

**Interfaces:**
- Consumes: `Settings`
- Produces:
  - `LocalMLProvider` (`embed(texts: list[str]) -> list[list[float]]`, `nli_pair(premise: str, hypothesis: str) -> NLIScores`, `vram_stats() -> dict`)
  - `ExtractedProposition`, `TelemetrySnapshot`, `LLMRouter` (`extract_propositions(text: str, t_ref: str, hints: dict) -> list[ExtractedProposition]`, `adjudicate_conflict(...)`, `parse_query(...)`, `synthesize_answer(...)`, `get_telemetry() -> TelemetrySnapshot`)

- [ ] **Step 1: Write failing tests for LLM record/replay cache, telemetry token/latency accounting, and mockable provider interface**

```python
# tests/unit/test_providers.py
from pathlib import Path
from memorymesh.config import Settings
from memorymesh.providers.llm_router import ExtractedProposition, LLMRouter


def test_llm_router_record_replay_cache_hits_deterministically(tmp_path: Path):
    settings = Settings(llm_cache_mode="record_replay", llm_cache_dir=str(tmp_path))
    router = LLMRouter(settings=settings)
    key = router.cache_key("extract", "Server A runs Python 3.10 in prod")
    sample = [{"subject": "Server A", "predicate_surface": "runs_runtime", "object_value": "3.10", "modality": "ASSERTED"}]
    router.save_cache(key, {"propositions": sample, "usage": {"prompt_tokens": 110, "completion_tokens": 42, "provider": "groq", "model": "llama-3.3-70b-versatile"}})

    loaded = router.load_cache(key)
    assert loaded is not None
    assert loaded["propositions"][0]["object_value"] == "3.10"
```

- [ ] **Step 2: Run test to verify failure**

Run: `pytest tests/unit/test_providers.py -v` -> Expected: FAIL.

- [ ] **Step 3: Implement `local_ml.py` and `llm_router.py`**

- `LocalMLProvider`: lazy-loads `SentenceTransformer("BAAI/bge-base-en-v1.5", device=cuda_if_avail)` and `CrossEncoder("cross-encoder/nli-deberta-v3-base", device=cuda_if_avail)` with `torch.cuda.memory_allocated()` telemetry and CPU/hash fallback only if explicitly requested in tests.
- `LLMRouter`: async/sync calls to `Groq` (primary fast JSON extractor) and `google-genai` (`gemini-2.5-flash` primary adjudicator/synthesizer), automatic failover (`Groq <-> Gemini`), strict Pydantic validation, SHA-256 prompt-keyed `record_replay` JSON cache, and cumulative `TelemetrySnapshot` tracking per-provider token counts & p50/p95 latencies for the SNH'26 AI Checklist!

- [ ] **Step 4: Run test to verify pass**

Run: `pytest tests/unit/test_providers.py -v` -> Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add memorymesh/providers/ tests/unit/test_providers.py
git commit -m "feat: add CUDA RTX 3050 BGE/DeBERTa provider and Groq/Gemini router with telemetry"
```

---

### Task 8: Polyglot Storage (`PostgreSQL 18` + `FalkorDB`), Outbox Sync & `InMemoryStore`

**Files:**
- Create: `memorymesh/storage/__init__.py`
- Create: `memorymesh/storage/memory_store.py`
- Create: `memorymesh/storage/postgres.py`
- Create: `memorymesh/storage/falkordb_store.py`
- Test: `tests/unit/test_inmemory_store.py`

**Interfaces:**
- Consumes: `Claim`, `Entity`, `Alias`, `Source`, `Justification`, `AuditEntry`, `Decision`
- Produces: `MemoryStoreProtocol`, `InMemoryStore`, `PostgresStore`, `FalkorDBStore`, `PolyglotStore`

- [ ] **Step 1: Write failing tests for bi-temporal `AS_OF`/`AUDIT` queries, slot overlap rejection, and outbox sync contract in `InMemoryStore`**

```python
# tests/unit/test_inmemory_store.py
from datetime import datetime, timezone
from memorymesh.domain.models import AuthorityTier, Claim, ClaimStatus, ContextFrame, Opinion
from memorymesh.storage.memory_store import InMemoryStore


def dt(d: int):
    return datetime(2026, 8, d, tzinfo=timezone.utc)


def test_bitemporal_query_distinguishes_present_historical_and_past_belief():
    store = InMemoryStore()
    c_old = Claim(
        claim_id="c1",
        subject_uri="ent_srv_a",
        predicate="runs_runtime",
        object_value="3.10",
        surface_text="Server A runs 3.10",
        context_frame=ContextFrame(dimensions={"env": "prod"}),
        t_valid_start=dt(1),
        t_valid_end=None,
        t_tx_start=dt(1),
        t_tx_end=dt(10),  # retroactively corrected on Aug 10
        status=ClaimStatus.SUPERSEDED,
        jtms_label="OUT",
        opinion=Opinion(b=0.9, d=0.0, u=0.1, a=0.5),
        authority_tier=AuthorityTier.T1_SYSTEM_OF_RECORD,
        primary_source_id="src_1",
    )
    c_corr = Claim(
        claim_id="c2",
        subject_uri="ent_srv_a",
        predicate="runs_runtime",
        object_value="3.12",
        surface_text="Correction: Server A actually ran 3.12 since Aug 1",
        context_frame=ContextFrame(dimensions={"env": "prod"}),
        t_valid_start=dt(1),
        t_valid_end=None,
        t_tx_start=dt(10),
        t_tx_end=None,
        status=ClaimStatus.ACTIVE,
        jtms_label="IN",
        opinion=Opinion(b=0.92, d=0.0, u=0.08, a=0.5),
        authority_tier=AuthorityTier.T1_SYSTEM_OF_RECORD,
        primary_source_id="src_1",
    )
    store.upsert_claim(c_old)
    store.upsert_claim(c_corr)

    # What did AI believe on Aug 5 about Aug 3? -> c1 (3.10)
    audit = store.query_visible(t_valid=dt(3), t_tx=dt(5), frame=ContextFrame(dimensions={"env": "prod"}))
    assert [c.object_value for c in audit] == ["3.10"]

    # What is true now about Aug 3? -> c2 (3.12)
    hist = store.query_visible(t_valid=dt(3), t_tx=dt(15), frame=ContextFrame(dimensions={"env": "prod"}))
    assert [c.object_value for c in hist] == ["3.12"]
```

- [ ] **Step 2: Run test to verify failure**

Run: `pytest tests/unit/test_inmemory_store.py -v` -> Expected: FAIL.

- [ ] **Step 3: Implement `memory_store.py`, `postgres.py`, and `falkordb_store.py`**

- `postgres.py`: executes idempotent DDL creating `entities`, `entity_aliases`, `sources`, `claims` (with `TSTZRANGE` GiST, `VECTOR(768)` HNSW, `TSVECTOR` GIN), `active_functional_claims` (`UNIQUE (subject_uri, predicate, context_hash, valid_period WITHOUT OVERLAPS)`), `justifications`, `epistemic_audit_ledger` (with `reject_ledger_mutation()` trigger), and `graph_outbox`.
- `falkordb_store.py`: connects via `falkordb` Python client, executes `MERGE` projections for `:Entity`, `:Claim`, `:ContextFrame`, `:Justification` and typed epistemic edges, plus 2–3 hop implicit constraint queries and downstream dependency blast-radius Cypher queries.
- `PolyglotStore`: wraps `PostgresStore` + `FalkorDBStore` with transactional outbox commit + retry projection.

- [ ] **Step 4: Run test to verify pass**

Run: `pytest tests/unit/test_inmemory_store.py -v` -> Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add memorymesh/storage/ tests/unit/test_inmemory_store.py
git commit -m "feat: add PostgreSQL 18 bi-temporal store, FalkorDB graph mirror, and InMemoryStore"
```

---

### Task 9: Entity Resolution, 5-Channel Discovery, Tiered Classifier & `MemoryMeshEngine`

**Files:**
- Create: `memorymesh/veritas/er.py`
- Create: `memorymesh/veritas/candidate_discovery.py`
- Create: `memorymesh/veritas/classifier.py`
- Create: `memorymesh/engine.py`
- Test: `tests/integration/test_engine_pipeline.py`

**Interfaces:**
- Consumes: `PredicateRegistry`, `MemoryStoreProtocol`, `LocalMLProvider`, `LLMRouter`, `resolve_conflict`, `JTMSEngine`, `LedgerChain`
- Produces:
  - `EntityResolver` (`resolve(...)`, `merge_entities(...)`, `split_entity(...)`)
  - `CandidateDiscoverer` (`discover(new_claim, view_claims) -> CandidateSet`)
  - `RelationClassifier` (`classify(new_claim, candidate) -> CandidateRelation`)
  - `MemoryMeshEngine` (`ingest_episode(ep: Episode) -> IngestResult`, `retract_assertion(...)`, `get_state_hash() -> str`)

- [ ] **Step 1: Write failing end-to-end ingestion tests covering SNH's Python 3.10->3.12 succession, staging coexistence, partial rate-limit MODIFY, low-tier rumor REJECT, Sybil echo REJECT, 2-hop incompatibility cascade, and automatic reinstatement**

```python
# tests/integration/test_engine_pipeline.py
from datetime import datetime, timezone
from pathlib import Path
from memorymesh.domain.models import AuthorityTier, ClaimStatus, Episode
from memorymesh.domain.registry import PredicateRegistry
from memorymesh.engine import MemoryMeshEngine
from memorymesh.storage.memory_store import InMemoryStore


def _ep(eid: str, text: str, src: str, root: str, tier: AuthorityTier, day: int, pre_extracted=None):
    return Episode(
        episode_id=eid,
        payload=text,
        source_id=src,
        root_origin_id=root,
        authority_tier=tier,
        t_ref=datetime(2026, 8, day, 12, 0, tzinfo=timezone.utc),
        structured_hints=pre_extracted,
    )


def test_full_ingestion_lifecycle_and_unseen_predicate():
    reg = PredicateRegistry.from_yaml(Path("predicates/default_companion.yaml"))
    eng = MemoryMeshEngine(store=InMemoryStore(), registry=reg)

    # 1. Ground truth: Server A Python 3.10 + dependent release plan
    r1 = eng.ingest_episode(_ep("ep1", "Server A runs Python 3.10 in prod.", "cmdb", "cmdb", AuthorityTier.T1_SYSTEM_OF_RECORD, 1,
        [{"subject": "Server A", "predicate": "runs_runtime", "object_value": "3.10", "frame": {"env": "prod"}}]))
    assert r1.decisions[0].action.value == "ADD"

    # 2. Coexistence in staging
    r2 = eng.ingest_episode(_ep("ep2", "Server A runs Python 3.12 in staging.", "devops", "devops", AuthorityTier.T2_OWNER_OR_EXEC, 5,
        [{"subject": "Server A", "predicate": "runs_runtime", "object_value": "3.12", "frame": {"env": "staging"}}]))
    assert r2.decisions[0].action.value == "COEXIST"

    # 3. Rumor rejected & echoed 3x still rejected
    for idx in range(3):
        r_rumor = eng.ingest_episode(_ep(f"ep_r{idx}", "Heard Server A downgraded to Python 2.7 in prod.", f"anon_{idx}", "rumor_root_1", AuthorityTier.T4_UNVERIFIED_EXTERNAL, 10,
            [{"subject": "Server A", "predicate": "runs_runtime", "object_value": "2.7", "frame": {"env": "prod"}}]))
        assert r_rumor.decisions[0].action.value == "REJECT"

    # 4. Official upgrade replaces 3.10 in prod
    r4 = eng.ingest_episode(_ep("ep4", "Server A migrated to Python 3.12 in prod.", "cmdb", "cmdb", AuthorityTier.T1_SYSTEM_OF_RECORD, 18,
        [{"subject": "Server A", "predicate": "runs_runtime", "object_value": "3.12", "frame": {"env": "prod"}}]))
    assert r4.decisions[0].action.value == "REPLACE"

    # 5. Completely unseen predicate works without hardcoding
    r5 = eng.ingest_episode(_ep("ep5", "Founder prefers single-origin pour-over coffee.", "founder", "founder", AuthorityTier.T2_OWNER_OR_EXEC, 19,
        [{"subject": "Founder", "predicate": "prefers_coffee_style", "object_value": "single-origin pour-over", "frame": {"domain": "personal"}}]))
    assert r5.decisions[0].action.value == "ADD"
```

- [ ] **Step 2: Run test to verify failure**

Run: `pytest tests/integration/test_engine_pipeline.py -v` -> Expected: FAIL.

- [ ] **Step 3: Implement `er.py`, `candidate_discovery.py`, `classifier.py`, and `engine.py`**

Wire Stages 1–5 completely with deterministic `slot_key` serialization, `INSTRUCTION_IN_DATA` guard, pronoun quarantine, 5-channel candidate discovery (including 2–3 hop Horn/denial rules), L0/L1/L2 classifier, resolution calculus, JTMS cascade & reinstatement, and SHA-256 ledger recording.

- [ ] **Step 4: Run test to verify pass**

Run: `pytest tests/integration/test_engine_pipeline.py -v` -> Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add memorymesh/veritas/er.py memorymesh/veritas/candidate_discovery.py memorymesh/veritas/classifier.py memorymesh/engine.py tests/integration/test_engine_pipeline.py
git commit -m "feat: implement full 5-stage MemoryMeshEngine ingestion, discovery, and ER pipeline"
```

---

### Task 10: View-Gated Retrieval, Proof-Carrying Memory, Epistemic Debt & Property-Based Invariant Tests (`I1–I12`)

**Files:**
- Create: `memorymesh/recall/__init__.py`
- Create: `memorymesh/recall/retriever.py`
- Modify: `memorymesh/engine.py` (attach `query()` and `blast_radius()` methods)
- Test: `tests/property/test_invariants.py`

**Interfaces:**
- Consumes: `MemoryStoreProtocol`, `JTMSEngine`, `QuerySpec`, `ContextFrame`
- Produces: `EpistemicRetriever` (`retrieve(spec: QuerySpec) -> RetrievalResult`, `assert_visible(...)`, `build_proof_certificate(...)`, `compute_epistemic_debt(...)`)

- [ ] **Step 1: Write failing Hypothesis property-based tests & retrieval tests covering `I1–I12` (0% stale leakage, deterministic replay, counterfactual shadow isolation, `b+d+u=1`, no overlapping active slots)**

```python
# tests/property/test_invariants.py
from datetime import datetime, timezone
from pathlib import Path
from hypothesis import given, settings, strategies as st
from memorymesh.domain.models import AuthorityTier, ClaimStatus, ContextFrame, Episode, QueryMode, QuerySpec
from memorymesh.domain.registry import PredicateRegistry
from memorymesh.engine import MemoryMeshEngine
from memorymesh.storage.memory_store import InMemoryStore


@given(
    vals=st.lists(
        st.tuples(
            st.sampled_from(["3.9", "3.10", "3.11", "3.12"]),
            st.sampled_from(["prod", "staging"]),
            st.sampled_from([AuthorityTier.T1_SYSTEM_OF_RECORD, AuthorityTier.T4_UNVERIFIED_EXTERNAL]),
        ),
        min_size=1,
        max_size=12,
    )
)
@settings(max_examples=40, deadline=None)
def test_property_zero_leak_and_opinion_conservation(vals):
    reg = PredicateRegistry.from_yaml(Path("predicates/default_companion.yaml"))
    eng = MemoryMeshEngine(store=InMemoryStore(), registry=reg)

    for i, (ver, env, tier) in enumerate(vals, start=1):
        ep = Episode(
            episode_id=f"ep_{i}",
            payload=f"Server A runs Python {ver} in {env}",
            source_id=f"src_{i}",
            root_origin_id=f"root_{i}",
            authority_tier=tier,
            t_ref=datetime(2026, 8, i, tzinfo=timezone.utc),
            structured_hints=[{"subject": "Server A", "predicate": "runs_runtime", "object_value": ver, "frame": {"env": env}}],
        )
        eng.ingest_episode(ep)

    for c in eng.store.all_claims():
        assert abs((c.opinion.b + c.opinion.d + c.opinion.u) - 1.0) < 1e-5

    res = eng.query(QuerySpec(query_text="What Python does Server A run in prod?", mode=QueryMode.PRESENT, frame=ContextFrame(dimensions={"env": "prod"}), t_valid=datetime(2026, 8, 25, tzinfo=timezone.utc), t_tx=datetime(2026, 8, 25, tzinfo=timezone.utc)))
    assert res.leak_count == 0
    for item in res.claims:
        assert item.claim.status not in (ClaimStatus.SUPERSEDED, ClaimStatus.REJECTED)
        assert item.certificate.temporal_constraints_satisfied is True
```

- [ ] **Step 2: Run test to verify failure**

Run: `pytest tests/property/test_invariants.py -v` -> Expected: FAIL.

- [ ] **Step 3: Implement `memorymesh/recall/retriever.py` and wire into `memorymesh/engine.py`**

Implement:
- Hard view filter `visible(c, V, T, F)`
- Hybrid scoring combining Dense cosine + BM25 (`rank_bm25`) + **Trust-Weighted `SciPy` Personalized PageRank** (`d=0.85`, bipartite Entity-Claim graph restricted strictly to visible claims) + Context Specificity Bonus + Epistemic Trust Factor
- `assert_visible()` invariant check (`leak_count` must always be `0`)
- `ProofCertificate` builder linking `evidence_root_hash`, `grounded_justifications`, and ledger sequence
- `compute_epistemic_debt()` quantifying unresolved uncertainty/dispute risk weighted by downstream dependent count

- [ ] **Step 4: Run test to verify pass**

Run: `pytest tests/property/test_invariants.py -v` -> Expected: PASS (`40` examples green).

- [ ] **Step 5: Commit**

```bash
git add memorymesh/recall/ memorymesh/engine.py tests/property/test_invariants.py
git commit -m "feat: add view-gated PPR retrieval, proof-carrying certificates, and Hypothesis invariants"
```

---

### Task 11: FastAPI SSE API, MCP Server, 14-Event Companion Scenario & `MeshBench` Ablation Runner

**Files:**
- Create: `scenarios/founder_companion_14.json`
- Create: `apps/api/__init__.py`
- Create: `apps/api/main.py`
- Create: `apps/mcp_server/__init__.py`
- Create: `apps/mcp_server/server.py`
- Create: `benchmarks/meshbench/__init__.py`
- Create: `benchmarks/meshbench/generator.py`
- Create: `benchmarks/meshbench/baselines.py`
- Create: `benchmarks/meshbench/metrics.py`
- Create: `benchmarks/meshbench/runner.py`
- Test: `tests/integration/test_api_and_meshbench.py`

**Interfaces:**
- Consumes: `MemoryMeshEngine`, `Settings`, `PolyglotStore` / `InMemoryStore`
- Produces:
  - FastAPI endpoints (`POST /v1/observations`, `POST /v1/memory/query`, `GET /v1/graph`, `GET /v1/claims/{id}/history`, `GET /v1/conflicts`, `POST /v1/conflicts/{id}/resolve`, `POST /v1/evidence/{id}/retract`, `POST /v1/simulations`, `GET /v1/audit/verify`, `POST /v1/audit/simulate-tamper`, `GET /v1/events/stream`, `POST /v1/scenarios/{name}/run`, `POST /v1/benchmarks/run`, `GET /v1/telemetry`, `POST /v1/rag-baseline/compare`)
  - MCP tools (`remember_observation`, `recall_verified_beliefs`, `inspect_memory_provenance`, `query_historical_memory`, `simulate_belief_change`, `inspect_dependency_impact`)

- [ ] **Step 1: Write failing API + scenario + MeshBench test**

```python
# tests/integration/test_api_and_meshbench.py
from fastapi.testclient import TestClient
from apps.api.main import create_app
from benchmarks.meshbench.runner import run_meshbench_suite


def test_api_runs_14_event_companion_scenario_and_verifies_ledger():
    app = create_app(use_memory_store=True)
    client = TestClient(app)

    resp = client.post("/v1/scenarios/founder_companion_14/run")
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["events"]) == 14
    assert body["summary"]["rejected_count"] >= 2
    assert body["summary"]["cascade_stale_seen"] >= 1
    assert body["summary"]["reinstated_seen"] >= 1

    audit = client.get("/v1/audit/verify").json()
    assert audit["valid"] is True
    assert audit["block_count"] >= 14


def test_meshbench_runs_and_beats_naive_rag_on_leakage_and_cascades():
    report = run_meshbench_suite(num_scenarios=6, seed=42)
    mm = report["systems"]["memorymesh"]
    rag = report["systems"]["naive_vector_rag"]
    assert mm["stale_memory_leakage_rate"] == 0.0
    assert rag["stale_memory_leakage_rate"] > 0.1
    assert mm["cascade_f1"] > rag["cascade_f1"]
```

- [ ] **Step 2: Run test to verify failure**

Run: `pytest tests/integration/test_api_and_meshbench.py -v` -> Expected: FAIL.

- [ ] **Step 3: Implement `founder_companion_14.json`, `apps/api/main.py`, `apps/mcp_server/server.py`, and `benchmarks/meshbench/*`**

- `founder_companion_14.json`: 14 rich events covering executive life (dinner + flight dependency, vegetarian home vs travel coexistence, rumor, Sybil prompt injection) + senior engineering (`Server A Python 3.10 -> 3.12`, staging coexistence, rate-limit `MODIFY`, incompatible library 2-hop cascade blocking release, upgrade automatic reinstatement, EU log retention `DISPUTED` deadlock, and retroactive correction).
- `apps/api/main.py`: implements every REST + SSE route + Naive RAG side-by-side comparison endpoint + tamper-demo endpoint + live SNH'26 token/latency/VRAM telemetry endpoint.
- `benchmarks/meshbench/`: generates synthetic world-model scenarios across adversarial + cascade + bi-temporal + context slices; evaluates **Naive Vector RAG**, **Append-Only GraphRAG**, **Mem0-style**, **Graphiti-style**, and **MemoryMesh** (+ ablations) on exact formulas for Contradiction F1, Action Accuracy, DER, Stale Leakage Rate, Cascade/Reinstatement F1, Bi-Temporal Audit EM, Calibration ECE, and Latency.

- [ ] **Step 4: Run test to verify pass**

Run: `pytest tests/integration/test_api_and_meshbench.py -v` -> Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add scenarios/ apps/api/ apps/mcp_server/ benchmarks/ tests/integration/test_api_and_meshbench.py
git commit -m "feat: add FastAPI SSE backend, MCP server, 14-event companion demo, and MeshBench ablations"
```

---

### Task 12: Next.js 4-Pane Epistemic Mission Control Workbench, Full Docker Bring-Up & E2E Verification

**Files:**
- Create: `apps/web/package.json`
- Create: `apps/web/src/app/layout.tsx`
- Create: `apps/web/src/app/page.tsx`
- Create: `apps/web/src/components/EpisodeStreamPanel.tsx`
- Create: `apps/web/src/components/EpistemicGraphCanvas.tsx`
- Create: `apps/web/src/components/BlastRadiusDag.tsx`
- Create: `apps/web/src/components/DecisionInspector.tsx`
- Create: `apps/web/src/components/TernarySimplexPlot.tsx`
- Create: `apps/web/src/components/BiTemporalPlane.tsx`
- Create: `apps/web/src/components/MeshBenchLab.tsx`
- Create: `apps/web/src/components/NaiveRagSplitScreen.tsx`
- Create: `README.md`
- Test: `tests/e2e/test_workbench.py`

**Interfaces:**
- Consumes: FastAPI REST + SSE `/v1/*` API (`NEXT_PUBLIC_API_URL`, default `http://localhost:8000`)
- Produces: Complete 4-pane interactive dashboard matching Spec §6.3 + production `README.md` documenting third-party technologies, setup, and measured benchmark/SNH'26 telemetry.

- [ ] **Step 1: Scaffold Next.js App Router TypeScript + Tailwind + Sigma.js + Graphology + React Flow + D3**

Run `npx create-next-app@latest apps/web --ts --tailwind --eslint --app --src-dir --no-import-alias --yes` (or write clean `package.json` + install `sigma graphology graphology-layout-forceatlas2 @xyflow/react lucide-react`).

- [ ] **Step 2: Build the 4-pane Mission Control UI components**

Implement:
- Top bar: Engine status, `Load Companion Demo`, `Step Next Event`, `Verify SHA-256 Chain`, `Simulate Tamper`, `Epistemic Debt`, `Leak Counter (0)`.
- Left pane (`EpisodeStreamPanel` + `NaiveRagSplitScreen` + live custom text/query box so judges can submit *any* unseen claim or time-travel question).
- Center pane (`EpistemicGraphCanvas` using `Sigma.js` WebGL + toggle to `BlastRadiusDag` using `@xyflow/react` for interactive `What-If` dependency shockwaves).
- Right pane (`DecisionInspector` + `TernarySimplexPlot` SVG `(b, d, u)` simplex + RFC-6902 patch diff + `ProofCertificate` JSON drawer).
- Bottom/Tab views (`BiTemporalPlane` 2D `(t_valid × t_tx)` dual slider + rectangle timeline, and `MeshBenchLab` showing head-to-head baseline charts + SNH'26 Token/Latency/VRAM telemetry table).

- [ ] **Step 3: Boot Docker (`PostgreSQL 18` + `FalkorDB`), run full test suite, run `MeshBench`, and verify UI via Playwright**

Run:
1. `docker compose up -d` -> verify `postgres` and `falkordb` healthy.
2. `pytest -v` -> verify all unit, integration, and Hypothesis property tests pass.
3. `python -m benchmarks.meshbench.runner --save data/meshbench_results.json` -> capture verified numbers.
4. Start FastAPI (`uvicorn apps.api.main:app --port 8000`) + Next.js (`npm run build && npm run start` in `apps/web`), run headless Playwright E2E check verifying zero console/HTTP errors, 14-event execution, live custom claim ingestion, time-travel scrub, tamper detection, and benchmark charts.

- [ ] **Step 4: Write comprehensive `README.md` with measured benchmark & SNH'26 checklist tables and push to GitHub**

```bash
git add apps/web/ README.md tests/e2e/
git commit -m "feat: add 4-pane Next.js Epistemic Mission Control UI, README, and E2E verification"
git push origin main
```

---

## Plan Self-Review

1. **Spec Coverage Check:**
   - Spec §1 (Non-hardcoded, universal): Covered in Tasks 2, 9, 11.
   - Spec §2 (Stack: `bge-base-en-v1.5`, `nli-deberta-v3-base` CUDA RTX 3050, `Groq` <-> `Gemini`, `PostgreSQL 18` + `FalkorDB`, `FastAPI` + `MCP` + `Next.js`): Covered in Tasks 1, 7, 8, 11, 12.
   - Spec §3 (Reified Claims, Entity/Alias ER, ContextFrame, Subjective Logic, Ledger): Covered in Tasks 2, 3, 4, 8, 9.
   - Spec §4 (5-Stage Pipeline S1–S5, Allen, Lattice, 5-channel discovery, Calculus, JTMS cascade & reinstatement): Covered in Tasks 3, 4, 5, 6, 9.
   - Spec §5 (View-Gated Retrieval, Trust-Weighted PPR, Proof-Carrying Memory, Epistemic Debt, `I1–I12`): Covered in Task 10.
   - Spec §6 (Founder/CEO/Senior Engineer 14-event scenario, `MeshBench`, 4-pane UX, SNH'26 telemetry): Covered in Tasks 11, 12.
2. **Placeholder Scan:** Zero `TBD` / `TODO` / vague error handling steps.
3. **Type & Interface Consistency:** `Opinion`, `ContextFrame`, `Claim`, `Episode`, `QuerySpec`, `PredicateRegistry`, `JTMSEngine`, `MemoryMeshEngine`, `InMemoryStore`, `PolyglotStore` match cleanly across every task's `Consumes`/`Produces`.
