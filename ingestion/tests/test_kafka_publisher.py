"""Unit tests for KafkaPublisher retry logic."""

from __future__ import annotations

from unittest.mock import MagicMock, patch, call

import pytest
from confluent_kafka import KafkaException

from ingestion.kafka_publisher import KafkaPublisher, KafkaPublishError


def _make_producer(side_effect=None):
    producer = MagicMock()
    if side_effect:
        producer.produce.side_effect = side_effect
    else:
        producer.produce.return_value = None
    producer.flush.return_value = 0
    return producer


class TestKafkaPublisher:

    def test_publish_succeeds_on_first_attempt(self):
        producer = _make_producer()
        pub = KafkaPublisher(producer)
        pub.publish("raw-documents", "doc-1", {"key": "value"})
        producer.produce.assert_called_once()
        producer.flush.assert_called_once()

    def test_publish_retries_exactly_3_times_on_failure(self):
        producer = _make_producer(side_effect=KafkaException("broker down"))
        pub = KafkaPublisher(producer)

        with patch("time.sleep"):  # skip actual sleep
            with pytest.raises(KafkaPublishError):
                pub.publish("raw-documents", "doc-1", {"key": "value"})

        assert producer.produce.call_count == 3

    def test_publish_raises_kafka_publish_error_after_exhausting_retries(self):
        producer = _make_producer(side_effect=KafkaException("broker down"))
        pub = KafkaPublisher(producer)

        with patch("time.sleep"):
            with pytest.raises(KafkaPublishError) as exc_info:
                pub.publish("raw-documents", "doc-1", {"key": "value"})

        assert "3 attempts" in str(exc_info.value)

    def test_publish_succeeds_on_second_attempt(self):
        """Succeeds after one transient failure — no exception raised."""
        producer = MagicMock()
        producer.produce.side_effect = [KafkaException("transient"), None]
        producer.flush.return_value = 0
        pub = KafkaPublisher(producer)

        with patch("time.sleep"):
            pub.publish("raw-documents", "doc-1", {"key": "value"})

        assert producer.produce.call_count == 2

    def test_exponential_backoff_delays(self):
        """Sleep is called with exponentially increasing delays."""
        producer = _make_producer(side_effect=KafkaException("broker down"))
        pub = KafkaPublisher(producer)

        with patch("time.sleep") as mock_sleep:
            with pytest.raises(KafkaPublishError):
                pub.publish("raw-documents", "doc-1", {})

        # Two sleeps: after attempt 1 and attempt 2 (not after the last attempt)
        assert mock_sleep.call_count == 2
        delays = [c.args[0] for c in mock_sleep.call_args_list]
        assert delays[1] == delays[0] * 2  # 2× multiplier
