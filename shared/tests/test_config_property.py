# Feature: ai-powered-data-platform, Property 15: Configuration Validation Rejects Invalid Inputs
"""Property-based tests for PlatformConfig validation.

**Validates: Requirements 8.3**

Uses ``hypothesis`` ``st.fixed_dictionaries`` to generate configs with random
missing/invalid required fields and asserts that ``ConfigurationError`` is raised
with a descriptive message.
"""

from __future__ import annotations

import json
import io

import pytest
from hypothesis import given, settings, HealthCheck
from hypothesis import strategies as st

from shared.config import ConfigurationError, PlatformConfig

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_REQUIRED_KEYS = [
    "EMBEDDING_MODEL",
    "VECTOR_STORE_URL",
    "KAFKA_BOOTSTRAP_SERVERS",
    "METADATA_DB_URL",
    "LLM_API_KEY",
]

_VALID_BASE = {
    "EMBEDDING_MODEL": "text-embedding-ada-002",
    "VECTOR_STORE_URL": "postgresql://localhost/vec",
    "KAFKA_BOOTSTRAP_SERVERS": "localhost:9092",
    "METADATA_DB_URL": "postgresql://localhost/meta",
    "LLM_API_KEY": "sk-test",
}


def _build(values: dict) -> PlatformConfig:
    return PlatformConfig._build(values)


# ---------------------------------------------------------------------------
# Property 15 — missing required fields raise ConfigurationError
# ---------------------------------------------------------------------------

@settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow])
@given(
    missing_keys=st.lists(
        st.sampled_from(_REQUIRED_KEYS),
        min_size=1,
        max_size=len(_REQUIRED_KEYS),
        unique=True,
    )
)
def test_missing_required_fields_raise_configuration_error(missing_keys):
    """Any combination of missing required keys must raise ConfigurationError."""
    values = dict(_VALID_BASE)
    for key in missing_keys:
        del values[key]

    with pytest.raises(ConfigurationError) as exc_info:
        _build(values)

    # The error message must mention the missing key
    error_msg = str(exc_info.value)
    assert any(k in error_msg for k in missing_keys), (
        f"ConfigurationError message {error_msg!r} does not mention any of "
        f"the missing keys {missing_keys}"
    )


@settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow])
@given(
    invalid_backend=st.text(min_size=1).filter(
        lambda s: s.lower() not in {"pgvector", "weaviate"}
    )
)
def test_invalid_vector_store_backend_raises_configuration_error(invalid_backend):
    """An unrecognised VECTOR_STORE_BACKEND value must raise ConfigurationError."""
    values = dict(_VALID_BASE)
    values["VECTOR_STORE_BACKEND"] = invalid_backend

    with pytest.raises(ConfigurationError) as exc_info:
        _build(values)

    assert "VECTOR_STORE_BACKEND" in str(exc_info.value)


@settings(max_examples=50, suppress_health_check=[HealthCheck.too_slow])
@given(bad_int=st.text(min_size=1).filter(lambda s: not s.strip().lstrip("-").isdigit()))
def test_non_integer_chunk_size_raises_configuration_error(bad_int):
    """A non-integer CHUNK_SIZE must raise ConfigurationError."""
    values = dict(_VALID_BASE)
    values["CHUNK_SIZE"] = bad_int

    with pytest.raises(ConfigurationError) as exc_info:
        _build(values)

    assert "CHUNK_SIZE" in str(exc_info.value)


def test_valid_config_builds_successfully():
    """A fully valid config dict must produce a PlatformConfig without error."""
    cfg = _build(_VALID_BASE)
    assert cfg.embedding_model == "text-embedding-ada-002"
    assert cfg.chunk_size == 512
    assert cfg.vector_store_backend == "pgvector"
