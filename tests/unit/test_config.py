"""Unit tests for MemoryMesh configuration settings."""

import os

from memorymesh.config import Settings, get_settings


def test_default_settings_load_without_secrets():
    """Verify default settings load cleanly without API secrets."""
    get_settings.cache_clear()
    settings = get_settings()
    assert settings.embedding_model == "BAAI/bge-base-en-v1.5"
    assert settings.nli_model == "cross-encoder/nli-deberta-v3-base"
    assert settings.llm_cache_mode in {"live", "record_replay", "replay_only"}
    assert settings.postgres_dsn.startswith("postgresql://")
    assert settings.falkordb_host == "localhost"
    assert settings.falkordb_port == 6379
    assert settings.falkordb_graph == "memorymesh"
    assert settings.device == "auto"
    assert settings.max_candidates == 64
    assert settings.jtms_max_depth == 8


def test_settings_env_overrides_and_tf_disabled(monkeypatch):
    """Verify environment variables override defaults and TF flags stay disabled."""
    assert os.environ.get("TRANSFORMERS_NO_TF") == "1"
    assert os.environ.get("USE_TF") == "0"

    monkeypatch.setenv("LLM_CACHE_MODE", "replay_only")
    monkeypatch.setenv("FALKORDB_PORT", "6380")
    monkeypatch.setenv("MAX_CANDIDATES", "32")

    settings = Settings(_env_file=None)
    assert settings.llm_cache_mode == "replay_only"
    assert settings.falkordb_port == 6380
    assert settings.max_candidates == 32


def test_get_settings_returns_cached_instance():
    """Verify get_settings returns a cached Settings singleton."""
    get_settings.cache_clear()
    first = get_settings()
    second = get_settings()
    assert first is second
