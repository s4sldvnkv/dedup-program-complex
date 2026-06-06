"""Kafka consumer wrapper with sync fallback.

When Kafka is disabled or unavailable the consumer simply does nothing —
the pipeline is still reachable via REST API and CLI.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Callable, Awaitable

logger = logging.getLogger(__name__)


class KafkaConsumerAdapter:
    """Async Kafka consumer that feeds messages to a handler coroutine.

    Parameters
    ----------
    bootstrap_servers:
        Kafka broker address(es).
    topic:
        Topic to subscribe to.
    group_id:
        Consumer group identifier.
    enabled:
        If False, ``run()`` returns immediately without connecting.
    handler:
        Async callable invoked for each decoded message.
        Signature: ``async (message: dict) -> None``.
    """

    def __init__(
        self,
        bootstrap_servers: str = "localhost:9092",
        topic: str = "vuln-records",
        group_id: str = "dedup-group",
        enabled: bool = False,
        handler: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    ) -> None:
        self.bootstrap_servers = bootstrap_servers
        self.topic = topic
        self.group_id = group_id
        self.enabled = enabled
        self._handler = handler
        self._consumer = None
        self._running = False

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    async def start(self) -> None:
        if not self.enabled:
            logger.info("Kafka consumer disabled — skipping connection")
            return
        try:
            from aiokafka import AIOKafkaConsumer  # lazy import

            self._consumer = AIOKafkaConsumer(
                self.topic,
                bootstrap_servers=self.bootstrap_servers,
                group_id=self.group_id,
                value_deserializer=lambda v: json.loads(v.decode()),
                auto_offset_reset="earliest",
                enable_auto_commit=True,
            )
            await self._consumer.start()
            self._running = True
            logger.info(
                "Kafka consumer started: topic=%s group=%s", self.topic, self.group_id
            )
        except Exception as exc:
            logger.warning(
                "Failed to start Kafka consumer (%s) — no streaming input", exc
            )
            self._consumer = None
            self.enabled = False

    async def stop(self) -> None:
        self._running = False
        if self._consumer:
            await self._consumer.stop()
            self._consumer = None

    # ── Consume loop ──────────────────────────────────────────────────────────

    async def run(self) -> None:
        """Poll Kafka continuously and pass each message to the handler.

        Returns immediately when consumer is disabled or not started.
        Handles ``asyncio.CancelledError`` for clean shutdown.
        """
        if not self._consumer or not self._running:
            return

        logger.info("Starting Kafka consume loop on topic=%s", self.topic)
        try:
            async for msg in self._consumer:
                if not self._running:
                    break
                try:
                    value: dict[str, Any] = msg.value  # already deserialised
                    logger.debug(
                        "Kafka message: topic=%s partition=%d offset=%d",
                        msg.topic, msg.partition, msg.offset,
                    )
                    if self._handler:
                        await self._handler(value)
                except Exception as exc:
                    logger.exception("Error handling Kafka message: %s", exc)
        except asyncio.CancelledError:
            logger.info("Kafka consume loop cancelled.")
            raise
        finally:
            await self.stop()
