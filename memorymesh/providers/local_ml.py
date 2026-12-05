"""Local CUDA System-1 ML provider for BGE embeddings and DeBERTa NLI scoring."""

from __future__ import annotations

import hashlib
import math
import os
import re
import time
from typing import Any, Literal

import numpy as np
import torch
from pydantic import BaseModel, Field, model_validator

# Disable TensorFlow auto-imports in transformers to avoid Keras/TF conflicts with PyTorch CUDA.
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_TF", "0")

from memorymesh.config import Settings, get_settings  # noqa: E402

_EMBED_DIM_FALLBACK = 768
_TOKEN_RE = re.compile(r"[a-z0-9_.\-]+")
_NEGATION_WORDS = frozenset({"no", "not", "never", "none", "cannot", "cant", "without", "incompatible", "false"})


class NLIScores(BaseModel):
    """Normalized directional Natural Language Inference scores."""

    entailment: float = Field(ge=0.0, le=1.0)
    contradiction: float = Field(ge=0.0, le=1.0)
    neutral: float = Field(ge=0.0, le=1.0)
    label: Literal["entailment", "contradiction", "neutral"] = "neutral"
    max_prob: float = Field(default=0.0, ge=0.0, le=1.0)
    latency_ms: float = Field(default=0.0, ge=0.0)

    @model_validator(mode="after")
    def _derive_dominant_label(self) -> NLIScores:
        scores: dict[Literal["entailment", "contradiction", "neutral"], float] = {
            "entailment": self.entailment,
            "contradiction": self.contradiction,
            "neutral": self.neutral,
        }
        dominant = max(scores, key=lambda key: scores[key])
        self.label = dominant
        self.max_prob = float(scores[dominant])
        return self


def _resolve_device(configured: str) -> str:
    """Resolve PyTorch device string from Settings without loading models."""
    normalized = configured.strip().lower()
    if normalized in {"", "auto"}:
        return "cuda" if torch.cuda.is_available() else "cpu"
    if normalized.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return configured.strip()


def _cuda_device_index(device: str) -> int:
    """Extract numeric CUDA device ordinal from a device string."""
    if ":" in device:
        _, suffix = device.split(":", 1)
        if suffix.isdigit():
            return int(suffix)
    return torch.cuda.current_device() if torch.cuda.is_available() else 0


def _softmax(values: np.ndarray) -> np.ndarray:
    """Compute numerically stable softmax over 1D or 2D array."""
    shifted = values - np.max(values, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def _extract_label_map(model: Any) -> dict[int, Literal["entailment", "contradiction", "neutral"]]:
    """Read NLI class index mapping from HuggingFace config, defaulting to DeBERTa-v3 order."""
    default_map: dict[int, Literal["entailment", "contradiction", "neutral"]] = {
        0: "contradiction",
        1: "entailment",
        2: "neutral",
    }
    config = getattr(model, "config", None) or getattr(getattr(model, "model", None), "config", None)
    raw_id2label = getattr(config, "id2label", None)
    if not isinstance(raw_id2label, dict) or len(raw_id2label) < 3:
        return default_map

    resolved: dict[int, Literal["entailment", "contradiction", "neutral"]] = {}
    for raw_idx, raw_name in raw_id2label.items():
        idx = int(raw_idx)
        name = str(raw_name).strip().lower()
        if "contradict" in name:
            resolved[idx] = "contradiction"
        elif "entail" in name:
            resolved[idx] = "entailment"
        elif "neutral" in name:
            resolved[idx] = "neutral"

    return resolved if len(resolved) == 3 else default_map


def _fallback_embed_single(text: str, dim: int = _EMBED_DIM_FALLBACK) -> list[float]:
    """Produce deterministic unit-normalized feature-hashed embedding for test fallback."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = _TOKEN_RE.findall(text.lower()) or [text.lower() or "empty"]
    features = list(tokens)
    for token in tokens:
        if len(token) >= 3:
            features.extend(token[i : i + 3] for i in range(len(token) - 2))

    for feat in features:
        digest = hashlib.sha256(feat.encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:4], "big") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[bucket] += sign

    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec /= norm
    else:
        vec[0] = 1.0
    return [float(x) for x in vec.tolist()]


def _fallback_nli_single(premise: str, hypothesis: str, latency_ms: float) -> NLIScores:
    """Compute deterministic lexical-polarity NLI scores when explicit fallback is enabled."""
    p_tokens = set(_TOKEN_RE.findall(premise.lower()))
    h_tokens = set(_TOKEN_RE.findall(hypothesis.lower()))
    p_neg = bool(p_tokens & _NEGATION_WORDS)
    h_neg = bool(h_tokens & _NEGATION_WORDS)

    p_content = p_tokens - _NEGATION_WORDS
    h_content = h_tokens - _NEGATION_WORDS
    union = p_content | h_content
    jaccard = len(p_content & h_content) / len(union) if union else 0.0

    p_nums = {tok for tok in p_content if any(ch.isdigit() for ch in tok)}
    h_nums = {tok for tok in h_content if any(ch.isdigit() for ch in tok)}
    numeric_conflict = bool(p_nums and h_nums and p_nums != h_nums)

    if (p_neg != h_neg and jaccard >= 0.35) or numeric_conflict:
        logits = np.array([2.2, -1.0, 0.2], dtype=np.float64)
    elif jaccard >= 0.55 and p_neg == h_neg:
        logits = np.array([-1.0, 2.2, 0.2], dtype=np.float64)
    else:
        logits = np.array([-0.4, -0.4, 1.8], dtype=np.float64)

    probs = _softmax(logits)
    return NLIScores(
        contradiction=float(probs[0]),
        entailment=float(probs[1]),
        neutral=float(probs[2]),
        latency_ms=latency_ms,
    )


class LocalMLProvider:
    """Lazy-loading CUDA System-1 embedding and NLI inference provider."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        use_fallback: bool = False,
        embedder: Any | None = None,
        nli_model: Any | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.use_fallback = use_fallback
        self.device = _resolve_device(self.settings.device)
        self._embedder = embedder
        self._nli_model = nli_model
        self._embed_latencies_ms: list[float] = []
        self._nli_latencies_ms: list[float] = []

    def _get_embedder(self) -> Any:
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer

            self._embedder = SentenceTransformer(self.settings.embedding_model, device=self.device)
        return self._embedder

    def _get_nli_model(self) -> Any:
        if self._nli_model is None:
            from sentence_transformers import CrossEncoder

            self._nli_model = CrossEncoder(self.settings.nli_model, device=self.device)
        return self._nli_model

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Encode input texts into normalized dense vectors (768-dim for bge-base)."""
        if not texts:
            return []

        started = time.perf_counter()
        if self.use_fallback:
            vectors = [_fallback_embed_single(text) for text in texts]
        else:
            model = self._get_embedder()
            encoded = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
            vectors = [
                [float(val) for val in (row.tolist() if hasattr(row, "tolist") else row)]
                for row in encoded
            ]

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self._embed_latencies_ms.append(elapsed_ms)
        return vectors

    def nli_pair(self, premise: str, hypothesis: str) -> NLIScores:
        """Score directional entailment/contradiction/neutral for one text pair."""
        return self.nli_pairs([(premise, hypothesis)])[0]

    def nli_pairs(self, pairs: list[tuple[str, str]]) -> list[NLIScores]:
        """Score directional NLI probabilities across a batch of sentence pairs."""
        if not pairs:
            return []

        started = time.perf_counter()
        if self.use_fallback:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            self._nli_latencies_ms.append(elapsed_ms)
            per_pair_ms = elapsed_ms / len(pairs)
            return [_fallback_nli_single(p, h, per_pair_ms) for p, h in pairs]

        model = self._get_nli_model()
        label_map = _extract_label_map(model)
        try:
            raw_scores = model.predict(pairs, apply_softmax=True)
        except TypeError:
            raw_scores = model.predict(pairs)

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self._nli_latencies_ms.append(elapsed_ms)
        per_pair_ms = elapsed_ms / len(pairs)

        arr = np.asarray(raw_scores, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)

        results: list[NLIScores] = []
        for row in arr:
            probs = row
            row_sum = float(np.sum(probs))
            if np.any(probs < 0.0) or np.any(probs > 1.0) or not math.isclose(row_sum, 1.0, abs_tol=1e-3):
                probs = _softmax(probs)
            mapped = {label_map[idx]: float(probs[idx]) for idx in range(3)}
            results.append(
                NLIScores(
                    entailment=min(max(mapped["entailment"], 0.0), 1.0),
                    contradiction=min(max(mapped["contradiction"], 0.0), 1.0),
                    neutral=min(max(mapped["neutral"], 0.0), 1.0),
                    latency_ms=per_pair_ms,
                )
            )
        return results

    def nli_symmetric(self, text_a: str, text_b: str) -> tuple[NLIScores, NLIScores]:
        """Evaluate symmetric NLI directions (A -> B and B -> A) in a single batch."""
        fwd, rev = self.nli_pairs([(text_a, text_b), (text_b, text_a)])
        return fwd, rev

    def vram_stats(self) -> dict[str, Any]:
        """Report CUDA device name, allocated/reserved VRAM (MB), and model load status."""
        cuda_avail = torch.cuda.is_available()
        using_cuda = cuda_avail and self.device.startswith("cuda")
        if using_cuda:
            idx = _cuda_device_index(self.device)
            props = torch.cuda.get_device_properties(idx)
            gpu_name = torch.cuda.get_device_name(idx)
            allocated_mb = round(torch.cuda.memory_allocated(idx) / (1024.0 * 1024.0), 2)
            reserved_mb = round(torch.cuda.memory_reserved(idx) / (1024.0 * 1024.0), 2)
            max_allocated_mb = round(torch.cuda.max_memory_allocated(idx) / (1024.0 * 1024.0), 2)
            total_mb = round(props.total_memory / (1024.0 * 1024.0), 2)
        else:
            gpu_name = "CPU"
            allocated_mb = 0.0
            reserved_mb = 0.0
            max_allocated_mb = 0.0
            total_mb = 0.0

        return {
            "cuda_available": cuda_avail,
            "device": self.device,
            "gpu_name": gpu_name,
            "allocated_mb": allocated_mb,
            "reserved_mb": reserved_mb,
            "max_allocated_mb": max_allocated_mb,
            "total_mb": total_mb,
            "embedder_loaded": self._embedder is not None,
            "nli_loaded": self._nli_model is not None,
            "use_fallback": self.use_fallback,
            "embed_calls": len(self._embed_latencies_ms),
            "nli_calls": len(self._nli_latencies_ms),
        }
