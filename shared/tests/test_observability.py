"""Smoke tests for observability wiring.

Verifies that:
- All required Prometheus counters and histograms are registered
- The alerting rule YAML is valid and contains the correct expression
- The rag_query_duration_seconds histogram has p50/p95/p99 buckets
"""

from __future__ import annotations

import yaml
from pathlib import Path

from prometheus_client import REGISTRY


class TestPrometheusMetricsRegistered:

    def _get_metric_names(self):
        return {m.name for m in REGISTRY.collect()}

    def test_ingestion_documents_total_registered(self):
        from shared.metrics import ingestion_documents_total
        names = self._get_metric_names()
        # prometheus_client strips _total suffix from Counter names in registry
        assert any("ingestion_documents" in n for n in names)

    def test_processing_documents_total_registered(self):
        from shared.metrics import processing_documents_total
        names = self._get_metric_names()
        assert any("processing_documents" in n for n in names)

    def test_embedding_chunks_total_registered(self):
        from shared.metrics import embedding_chunks_total
        names = self._get_metric_names()
        assert any("embedding_chunks" in n for n in names)

    def test_dlq_messages_total_registered(self):
        from shared.metrics import dlq_messages_total
        names = self._get_metric_names()
        assert any("dlq_messages" in n for n in names)

    def test_rag_query_duration_seconds_registered(self):
        from shared.metrics import rag_query_duration_seconds
        names = self._get_metric_names()
        assert any("rag_query_duration" in n for n in names)

    def test_rag_histogram_has_p50_p95_p99_buckets(self):
        from shared.metrics import rag_query_duration_seconds
        # Buckets include 0.5 (p50 proxy), 5.0 (p95 proxy), 10.0 (p99 proxy)
        buckets = rag_query_duration_seconds._upper_bounds
        assert 0.5 in buckets, "p50 bucket (0.5s) missing"
        assert 5.0 in buckets, "p95 bucket (5.0s) missing"
        assert 10.0 in buckets, "p99 bucket (10.0s) missing"


class TestAlertingRules:

    _RULES_PATH = Path("shared/alerting/prometheus_rules.yml")

    def test_rules_file_exists(self):
        assert self._RULES_PATH.exists(), "prometheus_rules.yml not found"

    def test_rules_file_is_valid_yaml(self):
        content = self._RULES_PATH.read_text()
        parsed = yaml.safe_load(content)
        assert parsed is not None
        assert "groups" in parsed

    def test_alert_rule_contains_dlq_expression(self):
        content = self._RULES_PATH.read_text()
        assert "dlq_messages_total" in content
        assert "processing_documents_total" in content

    def test_alert_threshold_is_5_percent(self):
        content = self._RULES_PATH.read_text()
        assert "0.05" in content

    def test_alert_window_is_5_minutes(self):
        content = self._RULES_PATH.read_text()
        assert "5m" in content
