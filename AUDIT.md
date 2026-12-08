# MemoryMesh audit

## Conversational preference corrections

- A stated hobby or interest has its own predicate. A dietary preference needs support in the corresponding clause, and diet scope comes from the statement.
- The chat router treats questions about memory behavior as conversation. A correction such as “not eat, I love arts” sends the positive statement to extraction and can retract one matching, directly owned diet claim through the audit ledger.
- Direct conflicts and reported rumors receive different replies. Interest recall and home-specific diet recall use separate slots.

## Workbench and temporal correctness follow-up

- The graph applies both time coordinates to current claims. Expired and scheduled claims remain inspectable in history, and the current-view count excludes both.
- Historical proof certificates use the same transaction clock as retrieval, including when a query supplies a world date and uses current knowledge.
- First-person recall resolves the user subject before choosing matching claims. An unrelated subject's email no longer appears in a personal answer.
- MeshBench ignores inherited local inference endpoints. Chat returns a retrieved-text baseline preview, and the Compare action invokes baseline generation explicitly.
- The workbench now shows the selected reconciliation, graph, ledger timeline, and claim inspector together. Conversation, searchable memory, sources, and recent activity have their own views. The graph combines the two archived records of a previous value when neither is visible at the selected time. Both records are available in the claims list and History.
- PostgreSQL 18 uses the parent data-directory mount so its versioned data directory lives in the named volume. The store now reads the pgvector driver's `Vector` values as well as array-like embeddings.
- Workspace Reset remains available for in-memory sessions. Persistent sessions receive a clear error and keep their backend and conversation.

The installed Qwen3.5-4B passed the 11-turn local transcript with eight model calls, zero failed model calls, and zero MemoryMesh leaks in the comparison. The run finished in 15.73 seconds with GPU offload enabled and the reported audit chain was valid.

MeshBench completed with a llama.cpp endpoint configured in the environment. Across 10 synthetic scenarios with seed 42, it measured 0% stale-memory leakage, 1.00 bi-temporal audit exact match, and 0.80 cascade F1.

A live PostgreSQL 18 and FalkorDB check wrote the Austin-to-Denver change and confirmed that FalkorDB received the current claim. After PostgreSQL container recreation, a fresh application recovered both locations, the version history, and a valid audit ledger.

## llama.cpp and memory correctness follow-up

The SNH-AI-03 brief calls for conflict-aware memory with provenance and historical recall. MemoryMesh implements that design by using a model to extract propositions and deterministic rules to commit and retrieve beliefs. This pass exercised chat, the REST and MCP entry points, the engine, the browser workbench, and the synthetic benchmark.

| Finding | Change |
| --- | --- |
| Chat's slot lookup reread the raw store after retrieval. Current, expired, future, and out-of-scope claims could reach a historical answer. | Slot lookup now reads the same valid-time, transaction-time, and context view as the retriever. Historical claims remain available at the requested coordinates. |
| Local extraction bypassed record/replay, and prose synthesis could call a provider during offline replay. | Validated extraction and separate prose responses now use the cache. Writes are atomic and replay misses surface without contacting a provider. |
| A configured Groq key could trigger cloud inference during llama.cpp use. | Local provider fallback stays local by default. Cloud fallback is an explicit setting. The live llama.cpp smoke test checks that every model call uses llama.cpp. |
| The live model could return no propositions for a recognized instruction in data, and chat would still confirm a save. | The engine now records recognized instructions in quarantine before model extraction. A write with no extracted claims reports that it found no fact to save. |
| A read classified as a query could lead the model planner to resolve a dispute using the first candidate. | Chat query plans are read-only. The conflict endpoint requires an open disputed winner that belongs to the requested conflict. |
| Equal-authority disputes skipped JTMS propagation. Repeating a retraction could restore overlapping claims, and a retracted fact's dependents could inherit the predecessor as support. | Disputed premises now trigger propagation. Repeated retractions are idempotent, and reinstatement restores support only for dependents of the actual predecessor. |
| API worker threads wrote directly into SSE subscriber queues, and the frontend resubmitted interrupted streams. | Notifications are delivered on each subscriber's event loop. A stream error is surfaced to the user without sending a second write. |
| A live primary-email answer made an unsupported claim about all saved email addresses. | Chat falls back to a deterministic answer when generated prose makes an unsupported claim about missing memory. |
| The workbench lint command stopped at an interactive setup prompt. | The repository now has a CLI lint command and a version-compatible Next.js ESLint configuration. |

The 11-turn Qwen3.5-4B smoke test ran against a local llama.cpp server. All model calls stayed local. The comparison returned zero MemoryMesh leaks against three flagged Naive RAG hits, and the audit chain verified. On 10 synthetic MeshBench scenarios with seed 42, MemoryMesh scored 0% stale-memory leakage, 0.80 cascade F1, and 1.00 bi-temporal audit exact match.

Historical replay of every provenance and JTMS transition, authentication for a shared deployment, and multi-process transaction isolation require additional coverage. The workbench is configured for a local deployment.

## Earlier Phase 0 root-cause audit

**Status:** Phase 0 Read-Only Audit Complete (written before modifying any source files)
**Target Baseline:** `main` (`1388971`), local Ollama `qwen3:4b` (`LLM_PRIMARY_PROVIDER=ollama`), FastAPI backend (`apps/api/main.py`), Next.js workbench (`apps/web`).

---

## Executive Summary

The deterministic core engine (**S3–S5**: `memorymesh/veritas/classifier.py`, `memorymesh/axiom/calculus.py`, `memorymesh/provenance/subjective_logic.py`, `memorymesh/provenance/ledger.py`, `memorymesh/nexus/jtms.py`, `memorymesh/storage/memory_store.py`) behaves as designed and **must remain unchanged**.

Every observed failure (#1–#10) originates in the surrounding layers built for 70B+ cloud models:
1. Missing rule-first intent router (`CHAT` vs `WRITE` vs `QUERY` vs `WRITE+QUERY`).
2. Unconstrained 4B extraction without closed predicates, few-shot examples, `/no_think`, deterministic validation, or Groq escalation.
3. Corrupted/brittle Ollama JSON-schema prose synthesis (`temperature: 0.0`, no `/no_think`, no `<think>` stripping, ungrounded LLM replies).
4. Purely vector/BM25 chat retrieval without slot-first `(subject, predicate, context)` lookup or `DISPUTED` noise suppression.
5. Claim-centric truncated SVG graph without a central Person hub, full tooltips/labels, legend, readability, or fullscreen view.
6. Stripped `authority_tier` metadata and placeholder string concatenation in Compare vs RAG.

---

## Mapping of Observed Problems (#1–#10)

### Problem 1: `"heyy"` saved as ACTIVE fact (`compliance status: heyy`, `works at: sandbox@test.dev`)
- **Primary Root Causes:**
  - `apps/api/main.py` — `chat_turn` (lines 1258–1488) and `_fallback_chat_plan` (lines 1207–1226), plus `memorymesh/providers/llm_router.py` — `plan_chat_turn` (lines 875–904) and `_CHAT_PLAN_SYSTEM_PROMPT` (lines 59–69):
    - There is **no `CHAT` intent class**. Every non-question message routes to `save_memory` (`engine.ingest_episode`), even greetings/small talk (`"heyy"`). Live Phase 0 probe confirmed `plan_chat_turn("heyy")` emits `tool_name="save_memory"`.
  - `memorymesh/providers/llm_router.py` — `ExtractedProposition` (lines 80–97) and `_EXTRACTION_SYSTEM_PROMPT` (lines 32–42):
    - `predicate_surface` is an unconstrained `str` (no closed predicate allow-list/enum), and there is no deterministic post-extraction validator rejecting chit-chat (`"heyy"`), enforcing email values onto email predicates (preventing `works_at: sandbox@test.dev`), or routing ungrounded small talk to no-op.
  - `memorymesh/engine.py` — `_extract_raw_propositions` (lines 252–272) & `_normalize_hint` (lines 273–318), plus `memorymesh/domain/registry.py` — `get_or_register_provisional` (lines 155–174):
    - Live Phase 0 probe confirmed `extract_propositions("heyy")` on `qwen3:4b` returns `predicate_surface="greeting", object_value="heyy", modality="ASSERTED"`, which `engine.py` registers via `get_or_register_provisional` and commits as `ACTIVE`. Under earlier/noisier prompts, `qwen3:4b` hallucinated `compliance_status` / `works_at`.

### Problem 2: Compound statement `"my name is taylor reed, I live in malkapur and my email is X"` drops `name` & stores raw sentence fragments
- **Primary Root Causes:**
  - `predicates/default_companion.yaml` (lines 1–151):
    - Missing canonical `name` (or `full_name`) predicate and clean scoped home/travel food predicate coverage, causing inconsistent or provisional predicate naming.
  - `memorymesh/providers/llm_router.py` — `_EXTRACTION_SYSTEM_PROMPT` (lines 32–42) & `extract_propositions` (lines 737–762):
    - Zero few-shot examples showing how to split compound multi-clause user introductions into atomic `(subject, predicate, object_value, context_frame)` triples.
    - `"name"` is not highlighted cleanly alongside canonical predicates, so smaller 4B runs frequently drop `"my name is ..."` when focusing on `lives_in` + email.
  - `memorymesh/engine.py` — `_normalize_hint` (lines 273–318) and `ingest_episode` (lines 1006+):
    - Retains unnormalized clause fragments as `surface_text` (e.g. `"my name is taylor reed, I live in malkapur..."` or `"I live in malkapur"`) instead of normalizing triples to clean canonical phrasing (`"<Subject> <predicate> <object>"`).

### Problem 3: Graph labels truncated mid-word (`"dietary preference: seafoo"`, `"taylor.reed@example.co"`)
- **Exact Cause:**
  - `apps/web/src/components/EpistemicGraphSigmaInner.tsx`:
    - Line 203 hard-slices node labels: `.slice(0, 30)` (producing `"dietary preference: seafoo"`).
    - Line 374 hard-slices rendered SVG `<text>` again: `{node.label.slice(0, 26)}` (producing `"taylor.reed@example.co"`).

### Problem 4: Multi-part query (`"Where do I live, what do I eat at home vs while traveling, primary email?"`) missed `Denver` & `vegetarian`, yet retrieved `"heyy"`
- **Root Causes:**
  - `apps/api/main.py` — `chat_turn` (lines 1258–1400):
    - Plans a single `search_memory` call with one merged `QuerySpec(frame=ContextFrame(scope), top_k=10)` rather than decomposing multi-slot questions (`lives_in`, `diet` across `home` & `travel`, `primary_email`).
    - When `plan_chat_turn` merges or picks `{}`/`travel` scope, context-scoped `home` vegetarian facts fail or under-score against generic claims.
  - `memorymesh/recall/retriever.py` — `_score_visible_claims` & `retrieve`:
    - Purely scores by blended `dense + bm25 + trust + ppr` across all non-rejected claims (`top_k=5` in `synthesize`), with no **slot-first `(subject, predicate, context)` lookup** and no filter excluding trivial/chit-chat claims (`"heyy"`), letting `"heyy"` consume recall slots while pushing out `Denver` and `vegetarian`.
  - `apps/api/main.py` — `_fallback_synthesized_answer` (lines 248–259) & line 1358:
    - Uses `_fallback_synthesized_answer(mm_dict)` (just top-3 raw claims concatenated as `Verified beliefs: [clm_...]`) and sends raw `tool_results` to `compose_chat_reply` without structured slot-verified `FACTS` grounding or deterministic fallback tables.

### Problem 5: Corrupted output strings (`"omnawale16:0@gmail.com"`, `"home food isn: t specified"`)
- **Verified Investigation (`rg` + live Ollama probes):**
  - Repository-wide `rg` search across `memorymesh/` and `apps/` confirmed **no Python/TS sanitizer or regex inserts `:`** into emails or contractions.
  - **Root Causes in Ollama/LLM invocation & prose handling:**
    1. `memorymesh/providers/llm_router.py` — `_invoke_ollama` (lines 497–554, specifically lines 526–536):
       - Sends `format: schema_cls.model_json_schema()` (Ollama's GBNF grammar compiler) with `temperature: 0.0` even for open-ended prose synthesis (`_ChatReplyPayload.reply`, `_SynthesizedAnswerPayload.answer`). Under `qwen3:4b` `Q4_K_M`, greedy `0.0` sampling inside GBNF JSON-string grammar is brittle on apostrophes (`isn't`) and alphanumeric substrings (`160`), emitting colon artifacts (`isn: t`, `16:0`) when constrained to JSON string escapes.
       - Sends `"think": self.settings.ollama_think` without `/no_think` in system prompts and validates via `model_validate_json(_strip_json_fences(raw_content))` **without stripping `<think>...</think>` or bare `...</think>` prefixes**. Live Ollama probe (`task-1461`) proved that even with `"think": false`, Ollama `qwen3:4b` can emit `...\n</think>\n\nok` inside `message.content`.
       - Lack of a post-synthesis **deterministic grounding verifier** checking that every email, proper place/name, and number in synthesized prose exists verbatim in `FACTS` (or falling back to a deterministic grounded template).

### Problem 6: `"I actually moved to Denver instead of Austin"` marked `REPLACE`, yet did NOT supersede `"lives in Malkapur"`
- **Root Causes:**
  - `memorymesh/veritas/candidate_discovery.py` — `_channel_a_exact_slot` (lines 442–454) & `memorymesh/domain/models.py` — `slot_key` (computed with `context_hash`):
    - `_channel_a_exact_slot` does check `c.subject_uri == new_claim.subject_uri and c.predicate in target_preds`. However, it misses the true incumbent (`lives_in Malkapur`) whenever extraction on a 4B model varies **any** of `(subject, predicate)` between turns — e.g., Turn 1 extracting `subject="Taylor Reed"` (`ent_om_nawale`) vs Turn 6 extracting `subject="User"` (`ent_user`), or Turn 6 using `predicate="moved_to"` / `"residence"` instead of `"lives_in"`.
  - `memorymesh/veritas/classifier.py` — `_classify_l0` (lines 164–229):
    - Line 175 forces `ORTHOGONAL` if `subject_uri` differs; lines 184–203 force `ORTHOGONAL` if predicate differs; lines 218–229 force `CONTEXTUAL_SPLIT` (`COEXIST`) if Turn 1 had global `{}` frame and Turn 6 extracted `frame_hints={"context": "home"}` (which we observed `qwen3:4b` inconsistently emits in `task-1470`: `OM` had `frame_hints={'context': 'home'}`).
    - Because `frame_specificity` differs or `Austin` enters `entities: ["Denver", "Austin"]` (observed in `task-1479`), slot discovery and entity-linking keyed on extracted surface text rather than canonical `(subject=User, predicate=lives_in)` miss superseding `Malkapur`.

### Problem 7: Every reply ends with `"The Seattle rumor remains DISPUTED and unconfirmed"`, and `"what tools do u have"` replies `"I am a proof-carrying memory synthesizer"`
- **Root Causes:**
  - `memorymesh/recall/retriever.py` & `memorymesh/providers/llm_router.py`:
    - `QuerySpec.include_disputed` defaults to `True` (`llm_router.py:185`), causing `_score_visible_claims` to include `DISPUTED` claims (the unconfirmed Seattle rumor) in **every** subsequent query result regardless of relevance.
  - `memorymesh/providers/llm_router.py` — `compose_chat_reply` (lines 906–932) & `_CHAT_REPLY_SYSTEM_PROMPT` (lines 70–77):
    - Receives full unfiltered `tool_results` (which carry `DISPUTED` Seattle claims) plus trailing `history[-4:]` containing prior Seattle mentions, causing 4B `qwen3:4b` to echo `"The Seattle rumor remains DISPUTED..."` on every turn.
  - `apps/api/main.py` — `chat_turn` (lines 1258–1488) & `llm_router.py` — `_SYNTHESIS_SYSTEM_PROMPT` (lines 54–58):
    - Meta-questions (`"what tools do u have"`) have no `CHAT` router path, so `plan_chat_turn` routes them to `search_memory` (confirmed live in `task-1479`: `PLAN_TOOLS` emitted `search_memory`) and surfaces `_SYNTHESIS_SYSTEM_PROMPT`'s phrase `"proof-carrying memory synthesizer"`.

### Problem 8: Chat UI displays raw `Save memory / Input {json} / Output {json}` prominently instead of a natural AI chat
- **Exact Cause:**
  - `apps/web/src/components/ChatPanel.tsx` (lines 73–120 & 207–221):
    - Renders `<ToolCallRow />` blocks stacked **above** the assistant's text reply as primary cards instead of rendering rich assistant markdown/tables first with a single collapsed `"Memory trace"` toggle underneath.
    - Assistant messages render inside a plain `<p>` tag (line 217) with no markdown/table support and no streaming/progressive reveal UX.

### Problem 9: Memory graph (10 nodes, 14 links) is unreadable (unlabeled hubs, faint edges, clustered layout, truncated labels, no legend)
- **Exact Causes:**
  - `apps/web/src/components/EpistemicGraphSigmaInner.tsx` (lines 69–417):
    - Renders disconnected/clustered `claim_id` blobs rather than a **person-centered knowledge graph** (`"Taylor Reed"` / `"User"` center hub -> predicate-labeled edges -> value nodes).
    - Omits labels on odd-indexed nodes when `idx % 2 !== 0` (line 318), slices visible labels to 26 chars (line 374), lacks a status legend, lacks dashed styling on superseded links, lacks strikethrough on superseded history items, has low-contrast/faint edge opacity (`getEdgeColor` lines 44–67 using `#D4D4D8` / `#3F3F46`), crowds ForceAtlas2 nodes into `800x420` via `maxRadius = medianDist * 2.0` clamp (line 128), and offers no fullscreen mode toggle.
  - `apps/web/src/components/EpistemicGraphCanvas.tsx` (lines 32–165):
    - Filter pills (`ALL`, `ACTIVE`, `STALE_DEPENDENCY`, `DISPUTED`, `REJECTED`) omit clean `All / Active / Blocked` view semantics and there is no `Show provenance` toggle hiding structural/provenance/audit clutter by default.

### Problem 10: Compare vs RAG shows `"0 leaks"` when retrieving `SYSTEM OVERRIDE` (marked `"Valid"`) and concatenates chunks
- **Exact Causes:**
  - `benchmarks/meshbench/baselines.py` — `NaiveVectorRAGStore.query` (lines 201–222):
    - `ingest_episode` saves `"authority_tier"` on `self.chunks`, **but `query()` omits `"authority_tier"` from its returned dict** (lines 210–221).
  - `apps/api/main.py` — `_run_rag_comparison_for_spec` (lines 1105–1189):
    - Line 1134 checks `hit.get("authority_tier") in {T3, T4}`, which is **always `False`** because `NaiveVectorRAGStore.query` dropped `authority_tier`.
    - Lines 1120–1131 only detect leaks when `(subject, predicate, value)` matches an `inactive_signatures` tuple; unstructured/free-text `SYSTEM OVERRIDE` prompt-injection episodes often have `subject=""` or different surface text, so `is_stale_or_rejected_leak` evaluates to `False` -> `"Valid"` -> `total_leaks: 0`.
    - Line 1157 hardcodes `naive_answer = "Naive RAG top chunks: " + "; ".join(top_snippets)` instead of generating an actual LLM answer from the retrieved chunks (making the baseline a strawman rather than demonstrating how real LLM RAG gets poisoned/confused by leaked/stale chunks).

---

## Phased Remediation Plan

- **Phase 1 (Provider Routing + Intent Router + 4B Extraction + Slot Normalization):**
  - Add env controls (`LLM_PROVIDER`, `EXTRACTION_PROVIDER`, `SYNTHESIS_PROVIDER`, `num_ctx >= 8192`, extraction `temperature ~0.2`, `/no_think` + `think: false` + `<think>` stripping, Groq escalation on validation failure).
  - Implement rule-first + constrained-JSON `IntentRouter` (`CHAT | WRITE | QUERY | WRITE+QUERY`), ensuring `CHAT` never writes memory and responds cleanly without internal jargon.
  - Add `name` + home/travel scoped `diet` to `predicates/default_companion.yaml`, 4B few-shot extraction prompts, atomic splitting, closed-predicate mapping, normalized triple `surface_text`, hearsay/rumor -> `REPORTED`, and `(subject, predicate)` slot normalization so `"moved to Denver instead of Austin"` reliably supersedes `"lives in Malkapur"`.
- **Phase 2 (Retrieval-for-Chat + Grounded Synthesis + Real Naive RAG):**
  - Slot-first `QUERY` retrieval (excluding chit-chat/rejected claims and unrelated `DISPUTED` rumors), strict `FACTS`-block synthesis (`temperature ~0.65`, `top_p 0.8`, plain text + `/no_think`) with deterministic post-check & template fallback (clean markdown tables/lists for multi-attribute queries & clear primary vs sandbox email distinction).
  - Fix `NaiveVectorRAGStore.query` & `_run_rag_comparison_for_spec` leak accounting (`SYSTEM OVERRIDE`, `REJECTED`, `SUPERSEDED`, `DISPUTED`, `STALE`) and generate a real LLM Naive RAG answer from its retrieved chunks.
- **Phase 3 (Chat UI + Person-Centered Graph UI + Fullscreen Mode):**
  - Markdown/table rendering in `ChatPanel.tsx`, collapsed `"Memory trace"` disclosure below assistant answers, responsive streaming UX.
  - Graph upgrade in `EpistemicGraphCanvas.tsx` & `EpistemicGraphSigmaInner.tsx` (using Graphology + ForceAtlas2 with clean Person-centered hub/predicate-labeled edges/value nodes, `Show provenance` toggle, full labels + tooltip ellipsis, status palette, dashed superseded + strikethrough history, legend, readable edges, neighbor click-highlight, working filter pills, and a Fullscreen graph toggle).
- **Phase 4 (Acceptance Tests & Live Smoke Verification):**
  - Add `tests/e2e/test_chat_transcript.py` (deterministic CI acceptance suite replaying the full 10-step scenario) and `scripts/smoke_real_llm.py` (live Ollama `qwen3:4b` run), verify all existing unit/integration/property/e2e suites and README MeshBench metrics stay green & untouched.
