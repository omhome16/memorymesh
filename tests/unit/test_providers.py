"""Unit tests for LocalMLProvider (CUDA BGE/DeBERTa) and dual Groq/Gemini LLMRouter."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from memorymesh.config import Settings
from memorymesh.domain.models import ActionType, Claim, ContextFrame, QueryMode, QuerySpec, RelationLabel
from memorymesh.providers.llm_router import (
    AdjudicationResult,
    ExtractedProposition,
    LLMRouter,
    TelemetrySnapshot,
)
from memorymesh.providers.local_ml import LocalMLProvider, NLIScores


class _FakeEmbedder:
    """Minimal SentenceTransformer stand-in for deterministic unit tests."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def encode(
        self,
        texts: list[str],
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True,
        **_: Any,
    ) -> list[list[float]]:
        self.calls.append(list(texts))
        vectors: list[list[float]] = []
        for idx, text in enumerate(texts):
            base = [float((len(text) + idx + 1) % 7) + 1.0, 0.5, 0.25, 0.125]
            if normalize_embeddings:
                norm = math.sqrt(sum(v * v for v in base))
                base = [v / norm for v in base]
            vectors.append(base)
        return vectors


class _FakeNLIModel:
    """Minimal CrossEncoder stand-in matching nli-deberta-v3-base id2label ordering."""

    def __init__(self, scores_by_pair: list[list[float]] | None = None) -> None:
        self.config = SimpleNamespace(
            id2label={0: "contradiction", 1: "entailment", 2: "neutral"}
        )
        self.calls: list[list[tuple[str, str]]] = []
        self._scores = scores_by_pair

    def predict(
        self,
        pairs: list[tuple[str, str]],
        apply_softmax: bool = True,
        **_: Any,
    ) -> list[list[float]]:
        self.calls.append(list(pairs))
        if self._scores is not None:
            return self._scores[: len(pairs)]
        return [[3.2, -1.0, 0.1] for _ in pairs]


class _FakeGroqClient:
    """Minimal Groq SDK client stand-in supporting chat.completions.create."""

    def __init__(
        self,
        responses: list[str | Exception],
        prompt_tokens: int = 110,
        completion_tokens: int = 42,
    ) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self._prompt_tokens = prompt_tokens
        self._completion_tokens = completion_tokens
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=item))],
            usage=SimpleNamespace(
                prompt_tokens=self._prompt_tokens,
                completion_tokens=self._completion_tokens,
                total_tokens=self._prompt_tokens + self._completion_tokens,
            ),
        )


class _FakeGeminiClient:
    """Minimal google-genai Client stand-in supporting models.generate_content."""

    def __init__(
        self,
        responses: list[str | Exception],
        prompt_tokens: int = 140,
        completion_tokens: int = 55,
    ) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self._prompt_tokens = prompt_tokens
        self._completion_tokens = completion_tokens
        self.models = SimpleNamespace(generate_content=self._generate_content)

    def _generate_content(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return SimpleNamespace(
            text=item,
            usage_metadata=SimpleNamespace(
                prompt_token_count=self._prompt_tokens,
                candidates_token_count=self._completion_tokens,
                total_token_count=self._prompt_tokens + self._completion_tokens,
            ),
        )


def test_local_ml_provider_is_lazy_and_reports_vram_stats() -> None:
    """LocalMLProvider must not load heavy models on init and must report VRAM stats."""
    provider = LocalMLProvider(settings=Settings(_env_file=None))
    stats = provider.vram_stats()

    assert stats["embedder_loaded"] is False
    assert stats["nli_loaded"] is False
    assert "cuda_available" in stats
    assert "device" in stats
    assert "gpu_name" in stats
    assert "allocated_mb" in stats
    assert "reserved_mb" in stats
    assert stats["allocated_mb"] >= 0.0
    assert stats["reserved_mb"] >= 0.0

    if torch.cuda.is_available():
        assert stats["cuda_available"] is True
        assert stats["device"].startswith("cuda")
        assert isinstance(stats["gpu_name"], str) and len(stats["gpu_name"]) > 0


def test_local_ml_provider_embed_and_nli_with_injected_models() -> None:
    """Verify embed(), nli_pair(), and nli_symmetric() output shapes and label mapping."""
    fake_embedder = _FakeEmbedder()
    fake_nli = _FakeNLIModel()
    provider = LocalMLProvider(
        settings=Settings(_env_file=None),
        embedder=fake_embedder,
        nli_model=fake_nli,
    )

    vectors = provider.embed(["Server A runs Python 3.10", "Server A runs Python 3.12"])
    assert len(vectors) == 2
    assert len(vectors[0]) == 4
    assert provider.embed([]) == []

    scores = provider.nli_pair("Server A runs Python 3.10", "Server A runs Python 3.12")
    assert isinstance(scores, NLIScores)
    assert scores.label == "contradiction"
    assert abs((scores.entailment + scores.contradiction + scores.neutral) - 1.0) < 1e-4
    assert scores.max_prob == pytest.approx(
        max(scores.entailment, scores.contradiction, scores.neutral), abs=1e-6
    )

    fwd, rev = provider.nli_symmetric("A", "B")
    assert isinstance(fwd, NLIScores)
    assert isinstance(rev, NLIScores)
    assert len(fake_nli.calls[-1]) == 2


def test_local_ml_provider_explicit_fallback_mode() -> None:
    """Explicit fallback mode generates deterministic 768-dim unit embeddings and NLI scores."""
    provider = LocalMLProvider(settings=Settings(_env_file=None), use_fallback=True)
    vecs_1 = provider.embed(["Server A runs Python 3.10 in prod"])
    vecs_2 = provider.embed(["Server A runs Python 3.10 in prod"])

    assert len(vecs_1) == 1
    assert len(vecs_1[0]) == 768
    assert vecs_1 == vecs_2
    norm = math.sqrt(sum(x * x for x in vecs_1[0]))
    assert norm == pytest.approx(1.0, abs=1e-4)

    contradict = provider.nli_pair(
        "Server A runs Python 3.10 in prod",
        "Server A does not run Python 3.10 in prod",
    )
    assert abs((contradict.entailment + contradict.contradiction + contradict.neutral) - 1.0) < 1e-4
    assert contradict.contradiction > contradict.entailment


def test_llm_router_record_replay_cache_hits_deterministically(tmp_path: Path) -> None:
    """Record/replay cache keys deterministically via SHA-256 and round-trips payloads."""
    settings = Settings(_env_file=None, llm_cache_mode="record_replay", llm_cache_dir=str(tmp_path))
    router = LLMRouter(settings=settings)
    key = router.cache_key("extract", "Server A runs Python 3.10 in prod")
    assert len(key) == 64
    assert key == router.cache_key("extract", "Server A runs Python 3.10 in prod")
    assert key != router.cache_key("adjudicate", "Server A runs Python 3.10 in prod")

    sample = [
        {
            "subject": "Server A",
            "predicate_surface": "runs_runtime",
            "object_value": "3.10",
            "modality": "ASSERTED",
        }
    ]
    router.save_cache(
        key,
        {
            "propositions": sample,
            "usage": {
                "prompt_tokens": 110,
                "completion_tokens": 42,
                "provider": "groq",
                "model": "llama-3.3-70b-versatile",
            },
        },
    )

    loaded = router.load_cache(key)
    assert loaded is not None
    assert loaded["propositions"][0]["object_value"] == "3.10"


def test_llm_router_extract_propositions_caches_and_tracks_telemetry(tmp_path: Path) -> None:
    """extract_propositions uses Groq primary, saves cache, replays without API call, and updates telemetry."""
    payload = json.dumps(
        {
            "propositions": [
                {
                    "subject": "Server A",
                    "predicate_surface": "runs_runtime",
                    "object_value": "3.10",
                    "modality": "ASSERTED",
                    "frame_hints": {"environment": "prod"},
                }
            ]
        }
    )
    groq_client = _FakeGroqClient([payload], prompt_tokens=110, completion_tokens=42)
    gemini_client = _FakeGeminiClient([])

    settings = Settings(
        _env_file=None,
        groq_api_key="test-groq",
        gemini_api_key="test-gemini",
        llm_cache_mode="record_replay",
        llm_cache_dir=str(tmp_path),
    )
    router = LLMRouter(
        settings=settings,
        groq_client=groq_client,
        gemini_client=gemini_client,
    )

    first = router.extract_propositions(
        "Server A runs Python 3.10 in prod",
        t_ref="2026-08-18T10:00:00Z",
        hints={"known_predicates": ["runs_runtime"]},
    )
    assert len(first) == 1
    assert isinstance(first[0], ExtractedProposition)
    assert first[0].subject == "Server A"
    assert first[0].object_value == "3.10"
    assert first[0].frame_hints == {"environment": "prod"}
    assert len(groq_client.calls) == 1
    assert len(gemini_client.calls) == 0

    second = router.extract_propositions(
        "Server A runs Python 3.10 in prod",
        t_ref="2026-08-18T10:00:00Z",
        hints={"known_predicates": ["runs_runtime"]},
    )
    assert second == first
    assert len(groq_client.calls) == 1  # Hit cache on second invocation

    telemetry = router.get_telemetry()
    assert isinstance(telemetry, TelemetrySnapshot)
    assert telemetry.total_calls == 2
    assert telemetry.cache_misses == 1
    assert telemetry.cache_hits == 1
    assert telemetry.prompt_tokens == 220
    assert telemetry.completion_tokens == 84
    assert telemetry.total_tokens == 304
    assert telemetry.tokens_by_provider["groq"]["total_tokens"] == 304
    assert telemetry.calls_by_stage["extract"] == 2
    assert telemetry.latency_ms_by_stage["extract"]["p50_ms"] >= 0.0
    assert telemetry.latency_ms_by_stage["extract"]["p95_ms"] >= telemetry.latency_ms_by_stage["extract"]["p50_ms"]


def test_llm_router_automatic_failover_bidirectional(tmp_path: Path) -> None:
    """LLMRouter automatically fails over Groq -> Gemini for extract and Gemini -> Groq for adjudicate."""
    gemini_extract = json.dumps(
        {
            "propositions": [
                {
                    "subject": "Flight AI-502",
                    "predicate_surface": "flight_arrival_time",
                    "object_value": "20:15",
                    "modality": "ASSERTED",
                }
            ]
        }
    )
    groq_adjudicate = json.dumps(
        {
            "relation_label": "CONTRADICTION",
            "confidence": 0.94,
            "recommended_action": "REPLACE",
            "rationale": "Python 3.12 supersedes 3.10 in the same prod frame.",
            "contradiction_score": 0.96,
            "frame_disjoint": False,
            "temporal_succession": True,
            "refinement_fields": [],
        }
    )

    groq_client = _FakeGroqClient([RuntimeError("Groq 429 rate limit"), groq_adjudicate])
    gemini_client = _FakeGeminiClient([gemini_extract, RuntimeError("Gemini 503 unavailable")])

    settings = Settings(
        _env_file=None,
        groq_api_key="test-groq",
        gemini_api_key="test-gemini",
        llm_cache_mode="live",
        llm_cache_dir=str(tmp_path),
    )
    router = LLMRouter(settings=settings, groq_client=groq_client, gemini_client=gemini_client)

    props = router.extract_propositions("Flight AI-502 delayed to 8:15 PM", t_ref="2026-08-24T12:00:00Z")
    assert len(props) == 1
    assert props[0].subject == "Flight AI-502"

    adj = router.adjudicate_conflict(
        "Server A runs Python 3.10 in prod",
        "Server A runs Python 3.12 in prod",
    )
    assert isinstance(adj, AdjudicationResult)
    assert adj.relation_label == RelationLabel.CONTRADICTION
    assert adj.recommended_action == ActionType.REPLACE
    assert adj.provider == "groq"

    telemetry = router.get_telemetry()
    assert telemetry.failovers == 2
    assert telemetry.tokens_by_provider["gemini"]["calls"] == 1
    assert telemetry.tokens_by_provider["groq"]["calls"] == 1


def test_llm_router_strict_schema_rejects_malformed_json(tmp_path: Path) -> None:
    """Malformed JSON or invalid Pydantic enum triggers failover and raises if both fail."""
    bad_modality = json.dumps(
        {
            "propositions": [
                {
                    "subject": "Server A",
                    "predicate_surface": "runs_runtime",
                    "object_value": "3.10",
                    "modality": "MADE_UP_MODALITY",
                }
            ]
        }
    )
    groq_client = _FakeGroqClient(["{not valid json"])
    gemini_client = _FakeGeminiClient([bad_modality])

    settings = Settings(
        _env_file=None,
        groq_api_key="test-groq",
        gemini_api_key="test-gemini",
        llm_cache_mode="live",
        llm_cache_dir=str(tmp_path),
    )
    router = LLMRouter(settings=settings, groq_client=groq_client, gemini_client=gemini_client)

    with pytest.raises(RuntimeError):
        router.extract_propositions("Server A runs Python 3.10", t_ref="2026-08-18T10:00:00Z")

    telemetry = router.get_telemetry()
    assert telemetry.failovers == 1
    assert telemetry.failed_calls == 1


def test_llm_router_parse_query_and_synthesize_answer(tmp_path: Path) -> None:
    """parse_query returns validated QuerySpec and synthesize_answer returns grounded text."""
    query_json = json.dumps(
        {
            "query_text": "What was Server A running in prod on Aug 19?",
            "mode": "AS_OF",
            "frame": {"dimensions": {"environment": "prod"}},
            "t_valid": "2026-08-19T12:00:00Z",
            "entities": ["Server A"],
            "predicate_hints": ["runs_runtime"],
            "top_k": 5,
        }
    )
    synth_json = json.dumps(
        {
            "answer": "On Aug 19, Server A ran Python 3.10 in prod [clm_1].",
            "cited_claim_ids": ["clm_1"],
        }
    )

    gemini_client = _FakeGeminiClient([query_json, synth_json])
    groq_client = _FakeGroqClient([])

    settings = Settings(
        _env_file=None,
        groq_api_key="test-groq",
        gemini_api_key="test-gemini",
        llm_cache_mode="record_replay",
        llm_cache_dir=str(tmp_path),
    )
    router = LLMRouter(settings=settings, groq_client=groq_client, gemini_client=gemini_client)

    spec = router.parse_query("What was Server A running in prod on Aug 19?", t_now="2026-09-05T00:00:00Z")
    assert isinstance(spec, QuerySpec)
    assert spec.mode == QueryMode.AS_OF
    assert spec.frame.dimensions == {"environment": "prod"}
    assert spec.entities == ["Server A"]

    answer = router.synthesize_answer(
        "What was Server A running in prod on Aug 19?",
        [{"claim_id": "clm_1", "surface_text": "Server A runs Python 3.10 in prod"}],
    )
    assert "Python 3.10" in answer
    assert router.get_telemetry().calls_by_stage["parse_query"] == 1
    assert router.get_telemetry().calls_by_stage["synthesize"] == 1


def test_llm_router_replay_only_raises_on_cache_miss(tmp_path: Path) -> None:
    """replay_only mode never calls external providers and raises RuntimeError on cache miss."""
    groq_client = _FakeGroqClient([])
    gemini_client = _FakeGeminiClient([])
    settings = Settings(
        _env_file=None,
        groq_api_key="test-groq",
        gemini_api_key="test-gemini",
        llm_cache_mode="replay_only",
        llm_cache_dir=str(tmp_path),
    )
    router = LLMRouter(settings=settings, groq_client=groq_client, gemini_client=gemini_client)

    with pytest.raises(RuntimeError, match="replay_only"):
        router.extract_propositions("Unseen input", t_ref="2026-08-18T10:00:00Z")
    assert len(groq_client.calls) == 0
    assert len(gemini_client.calls) == 0


def test_local_ml_provider_cpu_device_reports_cpu_vram_stats() -> None:
    """Explicit cpu device setting reports zero GPU allocations without touching CUDA."""
    provider = LocalMLProvider(settings=Settings(_env_file=None, device="cpu"))
    stats = provider.vram_stats()
    assert stats["device"] == "cpu"
    assert stats["gpu_name"] == "CPU"
    assert stats["allocated_mb"] == 0.0
    assert stats["reserved_mb"] == 0.0


async def test_llm_router_fenced_json_object_alias_and_async_methods(tmp_path: Path) -> None:
    """Verify markdown fence stripping, 'object' alias validation, Claim inputs, and async APIs."""
    fenced_extract = (
        "```json\n"
        + json.dumps(
            {
                "propositions": [
                    {
                        "subject": "Server A",
                        "predicate_surface": "runs_runtime",
                        "object": "3.12",
                        "modality": "asserted",
                    }
                ]
            }
        )
        + "\n```"
    )
    adjudicate_json = json.dumps(
        {
            "relation_label": "contextual_split",
            "confidence": 0.91,
            "recommended_action": "coexist",
            "rationale": "Different deployment environments.",
        }
    )
    flat_frame_query = json.dumps(
        {
            "mode": "present",
            "frame": {"environment": "staging"},
            "t_valid": "",
            "entities": None,
        }
    )
    synth_json = json.dumps({"answer": "Staging runs Python 3.12 [clm_2].", "cited_claim_ids": ["clm_2"]})

    groq_client = _FakeGroqClient([fenced_extract])
    gemini_client = _FakeGeminiClient([adjudicate_json, flat_frame_query, synth_json])
    settings = Settings(
        _env_file=None,
        groq_api_key="test-groq",
        gemini_api_key="test-gemini",
        llm_cache_mode="live",
        llm_cache_dir=str(tmp_path),
    )
    router = LLMRouter(settings=settings, groq_client=groq_client, gemini_client=gemini_client)

    props = await router.aextract_propositions("Server A runs Python 3.12")
    assert props[0].object_value == "3.12"
    assert props[0].modality == "ASSERTED"

    claim_a = Claim(
        subject_uri="ent_srv_a",
        predicate="runs_runtime",
        object_value="3.10",
        context_frame=ContextFrame(dimensions={"environment": "prod"}),
    )
    claim_b = Claim(
        subject_uri="ent_srv_a",
        predicate="runs_runtime",
        object_value="3.12",
        context_frame=ContextFrame(dimensions={"environment": "staging"}),
    )
    adj = await router.aadjudicate_conflict(
        claim_a,
        claim_b,
        nli_scores=NLIScores(entailment=0.2, contradiction=0.5, neutral=0.3),
    )
    assert adj.relation_label == RelationLabel.CONTEXTUAL_SPLIT
    assert adj.recommended_action == ActionType.COEXIST

    spec = await router.aparse_query("What is staging running?")
    assert spec.query_text == "What is staging running?"
    assert spec.mode == QueryMode.PRESENT
    assert spec.frame.dimensions == {"environment": "staging"}
    assert spec.t_valid is None

    answer = await router.asynthesize_answer("What is staging running?", [claim_b])
    assert "3.12" in answer


def test_llm_router_chat_plan_and_reply(tmp_path: Path) -> None:
    """plan_chat_turn and compose_chat_reply return typed multi-turn tool ops and replies."""
    plan_json = json.dumps(
        {
            "operations": [
                {
                    "tool_name": "save_memory",
                    "text": "Server A staging switched to Python 3.12",
                    "scope": {"env": "staging"},
                },
                {
                    "tool_name": "search_memory",
                    "text": "What Python runtime is Server A running in staging?",
                    "mode": "PRESENT",
                    "scope": {"env": "staging"},
                    "entities": ["Server A"],
                },
            ]
        }
    )
    reply_json = json.dumps(
        {"reply": "Saved Server A staging runtime as Python 3.12 (prod stays untouched)."}
    )
    groq_client = _FakeGroqClient([plan_json, reply_json])
    settings = Settings(
        _env_file=None,
        groq_api_key="test-groq",
        gemini_api_key="",
        llm_cache_mode="live",
        llm_cache_dir=str(tmp_path),
    )
    router = LLMRouter(settings=settings, groq_client=groq_client)

    ops = router.plan_chat_turn(
        "Server A staging switched to Python 3.12. What does it run now?",
        history=[{"role": "user", "content": "Server A prod runs Python 3.10"}],
        known_predicates=["runs_runtime"],
    )
    assert len(ops) == 2
    assert ops[0].tool_name == "save_memory"
    assert ops[1].tool_name == "search_memory"
    assert ops[1].scope == {"env": "staging"}

    reply = router.compose_chat_reply(
        "Server A staging switched to Python 3.12.",
        tool_results=[{"tool": "save_memory", "summary": "COEXIST · 1 fact(s)"}],
    )
    assert "3.12" in reply


def test_llm_router_ollama_provider_and_think_strip(tmp_path: Path) -> None:
    """LLMRouter routes cleanly to Ollama primary and strips optional Qwen think tags."""
    calls: list[dict[str, str]] = []

    def _fake_ollama(*, model, system_prompt, user_prompt, schema_cls):
        calls.append({"model": model, "schema": schema_cls.__name__})
        if schema_cls.__name__ == "_ChatPlanPayload":
            raw = '<think>reasoning trace</think>```json\n{"operations":[{"tool_name":"save_memory","text":"User lives in Austin"}]}\n```'
            return raw, {"prompt_tokens": 90, "completion_tokens": 25}
        raw = '{"reply": "Saved your residence in Austin."}'
        return raw, {"prompt_tokens": 60, "completion_tokens": 12}

    settings = Settings(
        _env_file=None,
        ollama_base_url="http://127.0.0.1:11434",
        ollama_model="qwen3:4b",
        llm_primary_provider="ollama",
        llm_cache_mode="live",
        llm_cache_dir=str(tmp_path),
    )
    router = LLMRouter(settings=settings, ollama_client=_fake_ollama)

    ops = router.plan_chat_turn("Remember I live in Austin", known_predicates=["lives_in"])
    assert len(ops) == 1
    assert ops[0].tool_name == "save_memory"
    assert calls[0]["model"] == "qwen3:4b"

    reply = router.compose_chat_reply("Remember I live in Austin", tool_results=[{"tool": "save_memory"}])
    assert "Austin" in reply
    tel = router.get_telemetry()
    assert tel.tokens_by_provider["ollama"]["calls"] == 2
    assert tel.tokens_by_provider["ollama"]["total_tokens"] == 187


