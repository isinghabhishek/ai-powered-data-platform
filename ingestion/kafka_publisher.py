"""Kafka publisher with retry logic for the Ingestion Service.

Wraps ``confluent_kafka.Producer`` and retries up to 3 times with
exponential backoff (100 ms initial, 2× multiplier) before raising
``KafkaPublishError``.
"""

from __future__ import annotations

import json
import time
from typing import Any

from confluent_kafka import Producer, KafkaException


class KafkaPublishError(Exception):
    """Raised when all publish retries are exhausted."""


class KafkaPublisher:
    """Thin wrapper around ``confluent_kafka.Producer`` with retry logic."""

    MAX_RETRIES = 3
    INITIAL_BACKOFF_S = 0.1  # 100 ms
    BACKOFF_MULTIPLIER = 2

    def __init__(self, producer: Producer) -> None:
        self._producer = producer

    @classmethod
    def from_bootstrap_servers(cls, bootstrap_servers: str) -> "KafkaPublisher":
        producer = Producer({"bootstrap.servers": bootstrap_servers})
        return cls(producer)

    def publish(self, topic: str, key: str, value_dict: dict[str, Any]) -> None:
        """Serialise *value_dict* to JSON and publish to *topic*.

        Retries up to ``MAX_RETRIES`` times with exponential backoff.
        Raises ``KafkaPublishError`` after exhausting all retries.
        """
        payload = json.dumps(value_dict, default=str).encode()
        key_bytes = key.encode() if isinstance(key, str) else key

        last_exc: Exception | None = None
        delay = self.INITIAL_BACKOFF_S

        for attempt in range(1, self.MAX_RETRIES + 1):
            try:
                self._producer.produce(topic, key=key_bytes, value=payload)
                self._producer.flush(timeout=5)
                return
            except (KafkaException, BufferError) as exc:
                last_exc = exc
                if attempt < self.MAX_RETRIES:
                    time.sleep(delay)
                    delay *= self.BACKOFF_MULTIPLIER

        raise KafkaPublishError(
            f"Failed to publish to topic '{topic}' after {self.MAX_RETRIES} attempts"
        ) from last_exc
