# MemoryMesh — Conflict-Aware Bi-Temporal Epistemic Memory Engine

**SNH'26 AI Track (`SNH-AI-03`)** · Active Epistemic Control Plane for AI Companions & Agents

> **"An LLM may propose what a text means. The deterministic epistemic calculus determines whether that belief is admissible."**

MemoryMesh replaces append-only `Store -> Retrieve -> Generate` agent memory with a non-destructive, bi-temporal belief engine combining **Bi-Temporal Knowledge Graphs**, **ATMS Context Scope Frames**, **Allen's Interval Algebra**, **Subjective Logic Provenance (`b, d, u, a`)**, **Cycle-Safe JTMS Truth Maintenance**, **Zero-Leakage Trust-Weighted PPR Retrieval**, and a **SHA-256 Hash-Chained Audit Ledger**.

---

## Key Capabilities

1. **Deterministic Revision (`ADD / CORROBORATE / REPLACE / MODIFY / COEXIST / REJECT / DISPUTED`):**
   - **`REPLACE` (`SUCCESSION` / `CORRECTION`):** Distinguishes *"the world changed on Aug 18"* (`t_valid_end` truncation) from *"we learned later that our earlier belief was wrong"* (`t_tx_end` closure).
   - **`MODIFY`:** Applies attribute-level RFC-6902 JSON patches while preserving untouched fields and original source provenance.
   - **`COEXIST`:** Resolves disjoint ATMS Context Frames (`env=prod` vs `env=staging`, `domain=personal` vs `domain=intl_travel`) and disjoint Allen intervals (`BEFORE`, `MEETS`, `AFTER`) without false contradictions.
   - **`REJECT`:** Blocks low-authority rumors, `INSTRUCTION_IN_DATA` prompt injections, and Sybil echo chambers (shared `root_origin_id` sources fuse via Averaging Belief Fusion for **zero** confidence inflation) while retaining an immutable quarantine audit trail.
   - **`DISPUTED`:** Flags equal-authority deadlocks explicitly instead of fabricating certainty.
2. **Cycle-Safe JTMS Cascades & Automatic Reinstatement:**
   - Bounded BFS + Monotonic Least Fixed-Point Induction propagates upstream failures through `DEPENDS_ON` / `DERIVED_FROM` chains (and multi-hop compatibility/scheduling constraints) to mark impacted plans `STALE_DEPENDENCY`, **automatically reinstating** them to `ACTIVE` when an upgrade, rebook, or retraction restores grounded support.
3. **2D Bi-Temporal Time Travel & Zero-Leakage Retrieval:**
   - Query `PRESENT`, `AS_OF` (what was actually true on date $V$), `AUDIT` (what the AI believed at $T_{\text{tx}}$ about $V$), `BLAST_RADIUS` (non-mutating shadow JTMS simulation), `EXPLAIN`, and `DIFF` — protected by a hard `assert_visible` zero-leakage gate (`I2`) and **Proof-Carrying Memory Certificates**.
4. **Universal & Non-Hardcoded:**
   - Domain predicates and rules load declaratively from YAML ([`predicates/default_companion.yaml`](predicates/default_companion.yaml)), while unseen predicates auto-register safely as `schema_provisional` (`cardinality=UNKNOWN`).
   - Includes a 14-event **Founder / CEO & Senior Engineer Companion** showcase blending engineering truth (`Server A Python 3.10 -> 3.12`) with executive/personal plans, plus live free-form input for arbitrary topics.

---

## Architecture Overview

```text
Episode (text, source_id, root_origin_id, authority_tier, t_ref)
  │
  ▼  S1: llama.cpp structured extraction -> dateparser + pint/semver -> 3-Tier Entity Resolution
  ▼  S2: 5-Channel Discovery (Slot, 1-Hop, Dense Cosine, BM25, 2–3 Hop Horn/Denial Rules)
  ▼  S3: Tiered Classifier (L0 Symbolic/Allen/Frame -> L1 local NLI -> L2 model adjudication)
  ▼  S4: Subjective Logic (b,d,u,a) + Dominance Calculus -> ADD|REPLACE|MODIFY|COEXIST|REJECT|DISPUTED
  ▼  S5: Cycle-Safe Well-Founded JTMS Propagation -> STALE_DEPENDENCY / REINSTATES
  │
  ├──► PostgreSQL 18 (pgvector HNSW, btree_gist WITHOUT OVERLAPS, SHA-256 ledger, outbox)
  ├──► FalkorDB (OpenCypher multi-hop graph projection; auto-fallback to InMemoryStore)
  └──► View-Gated Retriever (View(V,T,F) -> Dense+BM25+Trust-PPR -> I2 Gate -> ProofCertificate)
```

---

## Verified Quantitative Results (`MeshBench`)

Measured via `python -m benchmarks.meshbench.runner --scenarios 10 --seed 42` (`220` events, `70` queries across evolving timelines, Sybil poisoning, multi-hop cascades, reinstatements, and 2D audit queries):

| System / Ablation | Contradiction F1 | 5-Action Acc. | Destructive Error ↓ | Stale Leakage ↓ | Cascade F1 | Reinstatement Acc. | Audit EM | Calibration ECE ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MemoryMesh (Full)** | **1.000** | **1.000** | **0.000** | **0.000** | **0.800** | **1.000** | **1.000** | **0.080** |
| Naive Vector RAG | 0.000 | 0.455 | 0.227 | 0.929 | 0.000 | 0.000 | 0.250 | 0.779 |
| Append-Only GraphRAG | 0.909 | 0.455 | 0.227 | 1.000 | 0.000 | 0.000 | 0.000 | 0.800 |
| Mem0-style (`ADD/UPD/DEL`) | 0.800 | 0.636 | 0.318 | 0.286 | 0.000 | 0.000 | 0.500 | 0.166 |
| Graphiti-style (LLM Bi-Temporal) | 0.909 | 0.682 | 0.318 | 0.286 | 0.000 | 0.000 | 0.500 | 0.186 |
| *Ablation: No Subjective Logic* | 1.000 | 0.909 | 0.136 | 0.143 | 0.400 | 1.000 | 0.500 | 0.043 |
| *Ablation: No Context Frames* | 0.909 | 0.864 | 0.136 | 0.286 | 0.400 | 1.000 | 0.500 | 0.211 |
| *Ablation: No JTMS* | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.080 |

---

## SNH'26 AI Track Checklist & Third-Party Disclosures

- **Models & Providers:**
  - **Local Embeddings:** `BAAI/bge-small-en-v1.5` (384-dim) / `BAAI/bge-base-en-v1.5` (768-dim) via `sentence-transformers` + `PyTorch 2.5.1+cu121`.
  - **Local NLI Cross-Encoder:** `cross-encoder/nli-deberta-v3-base` (`transformers`), plus deterministic local fallback when offline.
  - **Structured extraction and synthesis:** `llama.cpp` serves the local Qwen3.5-4B GGUF. Ollama, Groq, and Gemini are optional providers. Set `LLM_ALLOW_CLOUD_FALLBACK=true` to enable fallback from a local provider to a configured cloud provider. Track cache, token usage, and latency at `GET /v1/telemetry`.
- **Measured GPU / VRAM & Latency (Local Hardware):**
  - **GPU:** `NVIDIA GeForce RTX 3050 Laptop GPU` (`4095.5 MB` total VRAM).
  - **Measured CUDA Footprint (`BAAI/bge-small-en-v1.5`):** `135.39 MB` allocated (`162.0 MB` reserved), `24.28 ms` warm single-query embedding latency.
  - **Deterministic Engine Operation Latency (`MeshBench`):** `34.70 ms` p50 / `85.98 ms` p95 (excluding external LLM API round-trips).
- **Third-Party Libraries & Infrastructure:** `FastAPI`, `Uvicorn`, `Pydantic v2`, `PostgreSQL 18` (`pgvector`, `btree_gist`), `FalkorDB`, `psycopg`, `NetworkX`, `SciPy`, `NumPy`, `rank-bm25`, `dateparser`, `pint`, `packaging`, `cryptography`, `Hypothesis`, `pytest`, `Playwright`, `MCP Python SDK`, `Next.js 15`, `React 19`, `Tailwind CSS`, `Sigma.js`, `Graphology`, `@xyflow/react`, `lucide-react`.

---

## Quickstart

### 1. Environment Setup
```powershell
copy .env.example .env
pip install -e ".[dev]"
```

### 2. Start the local model

Run this in a dedicated terminal with your GGUF path. Match the model alias and port in `.env` to the server.

```powershell
llama-server -m "C:\models\Qwen3.5-4B-Q4_K_M.gguf" --alias qwen3.5-4b --host 127.0.0.1 --port 8080 --ctx-size 4096 --jinja --reasoning off
```

### 3. Start optional storage containers

MemoryMesh uses an in-memory store when the database services are unavailable.
```powershell
docker compose up -d
```

### 4. Run FastAPI and the Next.js workbench
```powershell
# Terminal 1: FastAPI SSE API (port 8000)
$env:TRANSFORMERS_NO_TF="1"; $env:USE_TF="0"
uvicorn apps.api.main:app --host 127.0.0.1 --port 8000

# Terminal 2: Next.js 4-Pane Workbench (port 3000)
cd apps/web
npm install
npm run dev
```
Open **`http://localhost:3000`** and click **Load sample scenario** from the empty workbench, or open **Conversation** to enter your own observations. The graph keeps earlier claims available for inspection, and **Details**, **History**, **Compare vs RAG**, and **Time & Benchmarks** show the evidence and retrieval results.

### 5. Run MCP Server (Optional Agent Integration)
```powershell
python -m apps.mcp_server.server
```

### 6. Run verification suites and benchmarks
```powershell
python -m pytest tests/unit tests/integration tests/property -v
python scripts/smoke_real_llm.py --provider llamacpp
python -m playwright install chromium
npm --prefix apps/web run build
python -m pytest tests/e2e/test_workbench.py -v
python -m benchmarks.meshbench.runner --scenarios 10 --seed 42 --save data/meshbench_results.json
```
