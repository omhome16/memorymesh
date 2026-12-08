"""Application configuration for MemoryMesh."""

import os
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict

# Disable TensorFlow auto-imports in transformers to avoid Keras/TF conflicts with PyTorch CUDA.
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_TF", "0")


class Settings(BaseSettings):
    """Typed environment settings for MemoryMesh stores, models, and caches."""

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

    ollama_base_url: str = ""
    ollama_model: str = "qwen3:4b"
    ollama_think: bool = False
    ollama_num_ctx: int = 8192
    llamacpp_base_url: str = ""
    llamacpp_model: str = "Qwen3.5-4B"
    llamacpp_api_key: str = "sk-no-key-required"
    llamacpp_think: bool = False
    llm_primary_provider: str = "auto"
    llm_provider: str = ""
    llm_allow_cloud_fallback: bool = False
    extraction_provider: str = ""
    synthesis_provider: str = ""

    embedding_model: str = "BAAI/bge-base-en-v1.5"
    nli_model: str = "cross-encoder/nli-deberta-v3-base"
    device: str = "auto"

    llm_cache_mode: str = "record_replay"
    llm_cache_dir: str = "data/llm_cache"
    max_candidates: int = 64
    jtms_max_depth: int = 8


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached singleton Settings instance loaded from env and .env."""
    return Settings()
