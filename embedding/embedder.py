"""Core embedding logic — pure Python, no Kafka dependencies.

Provides ``generate_embedding`` which calls the OpenAI embeddings API with
exponential-backoff retry logic.
"""

from __future__ import annotations

import time


class EmbeddingError(Exception):
    """Raised when embedding generation fails after all retries."""


def generate_embedding(
    text: str,
    model: str,
    api_key: str,
    max_retries: int = 3,
    initial_backoff_s: float = 0.5,
) -> list[float]:
    """Call the OpenAI embeddings API and return the embedding vector.

    Retries up to *max_retries* times with exponential backoff
    (*initial_backoff_s*, 2× multiplier).  Raises :class:`EmbeddingError`
    after exhausting retries.
    """
    import openai  # lazy import so the module is importable without openai installed

    client = openai.OpenAI(api_key=api_key)
    last_exc: Exception | None = None
    delay = initial_backoff_s

    for attempt in range(1, max_retries + 1):
        try:
            response = client.embeddings.create(model=model, input=text)
            return response.data[0].embedding
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt < max_retries:
                time.sleep(delay)
                delay *= 2

    raise EmbeddingError(
        f"Embedding generation failed after {max_retries} attempts: {last_exc}"
    ) from last_exc
