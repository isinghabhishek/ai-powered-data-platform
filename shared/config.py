"""Platform configuration loaded from environment variables or a YAML file.

All required values must be present; missing or invalid values raise
``ConfigurationError`` with a descriptive message so the platform can
fail fast at startup (Requirement 8.3).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

load_dotenv()

_VALID_BACKENDS = {"pgvector", "weaviate"}


class ConfigurationError(Exception):
    """Raised when a required config value is missing or invalid."""


def _require(values: dict[str, Any], key: str) -> str:
    val = values.get(key)
    if not val:
        raise ConfigurationError(
            f"Required configuration key '{key}' is missing or empty. "
            f"Set it via the environment variable {key} or the config file."
        )
    return str(val)


def _int_val(values: dict[str, Any], key: str, default: int) -> int:
    raw = values.get(key, default)
    try:
        return int(raw)
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(
            f"Configuration key '{key}' must be an integer; got {raw!r}."
        ) from exc


def _float_val(values: dict[str, Any], key: str, default: float) -> float:
    raw = values.get(key, default)
    try:
        return float(raw)
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(
            f"Configuration key '{key}' must be a float; got {raw!r}."
        ) from exc


@dataclass(frozen=True)
class PlatformConfig:
    # Required
    embedding_model: str
    vector_store_url: str
    kafka_bootstrap_servers: str
    metadata_db_url: str
    llm_api_key: str

    # Optional with defaults
    chunk_size: int = 512
    chunk_overlap: int = 50
    top_k: int = 5
    similarity_threshold: float = 0.75
    vector_store_backend: str = "pgvector"

    @classmethod
    def from_env(cls) -> "PlatformConfig":
        """Load config from environment variables."""
        return cls._build(dict(os.environ))

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PlatformConfig":
        """Load config from a YAML file, falling back to env vars for missing keys."""
        with open(path) as fh:
            file_values: dict[str, Any] = yaml.safe_load(fh) or {}
        # Env vars take precedence over file values
        merged = {k.upper(): v for k, v in file_values.items()}
        merged.update(os.environ)
        return cls._build(merged)

    @classmethod
    def _build(cls, values: dict[str, Any]) -> "PlatformConfig":
        embedding_model = _require(values, "EMBEDDING_MODEL")
        vector_store_url = _require(values, "VECTOR_STORE_URL")
        kafka_bootstrap_servers = _require(values, "KAFKA_BOOTSTRAP_SERVERS")
        metadata_db_url = _require(values, "METADATA_DB_URL")
        llm_api_key = _require(values, "LLM_API_KEY")

        chunk_size = _int_val(values, "CHUNK_SIZE", 512)
        chunk_overlap = _int_val(values, "CHUNK_OVERLAP", 50)
        top_k = _int_val(values, "TOP_K", 5)
        similarity_threshold = _float_val(values, "SIMILARITY_THRESHOLD", 0.75)

        backend = str(values.get("VECTOR_STORE_BACKEND", "pgvector")).lower()
        if backend not in _VALID_BACKENDS:
            raise ConfigurationError(
                f"Configuration key 'VECTOR_STORE_BACKEND' must be one of "
                f"{sorted(_VALID_BACKENDS)}; got {backend!r}."
            )

        return cls(
            embedding_model=embedding_model,
            vector_store_url=vector_store_url,
            kafka_bootstrap_servers=kafka_bootstrap_servers,
            metadata_db_url=metadata_db_url,
            llm_api_key=llm_api_key,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
            vector_store_backend=backend,
        )
