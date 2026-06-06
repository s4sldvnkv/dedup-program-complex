"""Unit tests for Kafka producer/consumer/dispatcher (no real Kafka needed)."""

from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from kafka.producer import KafkaProducerAdapter
from kafka.consumer import KafkaConsumerAdapter
from kafka.dispatcher import KafkaDispatcher
from dedup.pipeline import DeduplicationPipeline


# ── Producer ─────────────────────────────────────────────────────────────────

class TestKafkaProducerAdapter:
    @pytest.mark.asyncio
    async def test_disabled_producer_calls_fallback(self):
        received: list[tuple] = []

        async def fallback(topic: str, value: bytes) -> None:
            received.append((topic, value))

        producer = KafkaProducerAdapter(
            enabled=False, topic="results", fallback=fallback
        )
        await producer.start()
        await producer.send({"key": "value"}, topic="results")

        assert len(received) == 1
        topic, raw = received[0]
        assert topic == "results"
        assert json.loads(raw) == {"key": "value"}

    @pytest.mark.asyncio
    async def test_disabled_producer_noop_without_fallback(self):
        producer = KafkaProducerAdapter(enabled=False)
        await producer.start()
        # Should not raise
        await producer.send({"data": 1})

    @pytest.mark.asyncio
    async def test_send_dedup_result_serialises_model(self):
        published: list[bytes] = []

        async def fallback(topic: str, value: bytes) -> None:
            published.append(value)

        producer = KafkaProducerAdapter(enabled=False, fallback=fallback)
        await producer.start()

        from dedup.models import DeduplicationResult
        result = DeduplicationResult(total_input=3, total_unique=2, total_duplicates=1)
        await producer.send_dedup_result(result)

        assert len(published) == 1
        data = json.loads(published[0])
        assert data["total_input"] == 3

    @pytest.mark.asyncio
    async def test_kafka_failure_falls_back(self):
        """When aiokafka raises, fallback is called."""
        received: list[tuple] = []

        async def fallback(topic: str, value: bytes) -> None:
            received.append((topic, value))

        producer = KafkaProducerAdapter(
            enabled=True,
            fallback=fallback,
        )
        # Mock internal _producer to raise on send
        mock_internal = AsyncMock()
        mock_internal.send = AsyncMock(side_effect=RuntimeError("broker down"))
        producer._producer = mock_internal

        await producer.send({"msg": "hello"}, topic="test-topic")
        assert len(received) == 1


# ── Consumer ─────────────────────────────────────────────────────────────────

class TestKafkaConsumerAdapter:
    @pytest.mark.asyncio
    async def test_disabled_consumer_run_returns_immediately(self):
        consumer = KafkaConsumerAdapter(enabled=False)
        await consumer.start()
        # run() should return without blocking
        await asyncio.wait_for(consumer.run(), timeout=1.0)

    @pytest.mark.asyncio
    async def test_disabled_consumer_start_is_noop(self):
        consumer = KafkaConsumerAdapter(enabled=False)
        await consumer.start()
        assert consumer._consumer is None

    @pytest.mark.asyncio
    async def test_stop_before_start_is_safe(self):
        consumer = KafkaConsumerAdapter(enabled=False)
        await consumer.stop()  # should not raise


# ── Dispatcher ────────────────────────────────────────────────────────────────

@pytest.fixture
def pipeline():
    return DeduplicationPipeline(ir_threshold=0.3, ml_threshold=0.5)


class TestKafkaDispatcher:
    @pytest.mark.asyncio
    async def test_dict_message_processed(self, pipeline):
        dispatcher = KafkaDispatcher(pipeline=pipeline)
        msg = {
            "payload": {
                "name": "SQL Injection",
                "description": "Login form vuln",
                "severity": "high",
            },
            "template_id": "sqli-001",
        }
        # Should not raise
        await dispatcher.handle(msg)

    @pytest.mark.asyncio
    async def test_list_message_processed(self, pipeline):
        dispatcher = KafkaDispatcher(pipeline=pipeline)
        msgs = [
            {"payload": {"name": "XSS", "description": "Reflected XSS"}},
            {"payload": {"name": "XSS duplicate", "description": "Reflected XSS"}},
        ]
        await dispatcher.handle(msgs)

    @pytest.mark.asyncio
    async def test_invalid_message_type_ignored(self, pipeline):
        dispatcher = KafkaDispatcher(pipeline=pipeline)
        await dispatcher.handle("not a dict or list")

    @pytest.mark.asyncio
    async def test_invalid_record_quarantined(self, pipeline):
        dispatcher = KafkaDispatcher(pipeline=pipeline)
        # payload.name is empty — validation error → quarantine
        msg = {"payload": {"name": "", "description": "x"}}
        # Should not raise — invalid record goes to quarantine
        await dispatcher.handle(msg)

    @pytest.mark.asyncio
    async def test_producer_called_on_result(self, pipeline):
        published: list = []

        async def fallback(topic: str, value: bytes) -> None:
            published.append(json.loads(value))

        from kafka.producer import KafkaProducerAdapter
        producer = KafkaProducerAdapter(enabled=False, fallback=fallback)
        await producer.start()

        dispatcher = KafkaDispatcher(pipeline=pipeline, producer=producer)
        await dispatcher.handle({"payload": {"name": "Test vuln", "description": "desc"}})

        assert len(published) == 1
        assert "total_input" in published[0]
