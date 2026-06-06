"""Kafka producer wrapper with sync fallback.

When Kafka is disabled (``kafka.enabled=false`` in config) or unreachable,
``KafkaProducerAdapter.send()`` calls the *fallback* callable synchronously
instead of publishing to Kafka.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Callable, Awaitable

logger = logging.getLogger(__name__)


class KafkaProducerAdapter:
    """Async Kafka producer with transparent sync fallback.

    Parameters
    ----------
    bootstrap_servers:
        Kafka broker address(es).
    topic:
        Default topic to publish to.
    enabled:
        If False, all sends go through *fallback* immediately.
    fallback:
        Async callable invoked when Kafka is disabled or unavailable.
        Signature: ``async (topic: str, value: bytes) -> None``.
    """

    def __init__(
        self,
        bootstrap_servers: str = "localhost:9092",
        topic: str = "dedup-results",
        enabled: bool = False,
        fallback: Callable[[str, bytes], Awaitable[None]] | None = None,
    ) -> None:
        self.bootstrap_servers = bootstrap_servers
        self.topic = topic
        self.enabled = enabled
        self._fallback = fallback
        self._producer = None

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    async def start(self) -> None:
        if not self.enabled:
            logger.info("Kafka producer disabled — using fallback mode")
            return
        try:
            from aiokafka import AIOKafkaProducer  # lazy import

            self._producer = AIOKafkaProducer(
                bootstrap_servers=self.bootstrap_servers,
                value_serializer=lambda v: v if isinstance(v, bytes) else v,
            )
            await self._producer.start()
            logger.info("Kafka producer started: %s", self.bootstrap_servers)
        except Exception as exc:
            logger.warning(
                "Failed to start Kafka producer (%s) — falling back to sync mode", exc
            )
            self._producer = None
            self.enabled = False

    async def stop(self) -> None:
        if self._producer:
            await self._producer.stop()
            self._producer = None

    # ── Send ──────────────────────────────────────────────────────────────────

    async def send(
        self,
        value: Any,
        *,
        topic: str | None = None,
        key: bytes | None = None,
    ) -> None:
        """Serialise *value* to JSON and publish to *topic*.

        Falls back to the registered *fallback* callable when Kafka is
        unavailable.
        """
        topic = topic or self.topic
        raw = json.dumps(value, default=str).encode()

        if self._producer and self.enabled:
            try:
                await self._producer.send(topic, value=raw, key=key)
                logger.debug("Kafka send: topic=%s bytes=%d", topic, len(raw))
                return
            except Exception as exc:
                logger.warning("Kafka send failed (%s) — using fallback", exc)

        # Fallback path
        if self._fallback:
            await self._fallback(topic, raw)
        else:
            logger.debug("Kafka fallback: no-op for topic=%s", topic)

    async def send_dedup_result(self, result: Any) -> None:
        """Convenience wrapper to publish a DeduplicationResult."""
        data = result.model_dump(mode="json") if hasattr(result, "model_dump") else result
        await self.send(data, topic=self.topic)
