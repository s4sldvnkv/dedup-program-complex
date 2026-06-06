"""Kafka message dispatcher — routes inbound records to the pipeline.

A Kafka message on the input topic is expected to be either:
- A single VulnerabilityRecord JSON object
- A JSON array of VulnerabilityRecord objects

The dispatcher validates each record, runs the pipeline, persists results
to the database, and publishes the output to the results topic.
"""

from __future__ import annotations

import logging
from typing import Any

from pydantic import ValidationError

from dedup.models import VulnerabilityRecord
from dedup.pipeline import DeduplicationPipeline

logger = logging.getLogger(__name__)


class KafkaDispatcher:
    """Binds a pipeline (and optionally storage + producer) to a consumer handler."""

    def __init__(
        self,
        pipeline: DeduplicationPipeline,
        producer=None,   # KafkaProducerAdapter | None
        session_factory=None,  # async_sessionmaker | None
    ) -> None:
        self.pipeline = pipeline
        self.producer = producer
        self.session_factory = session_factory

    async def handle(self, message: Any) -> None:
        """Process a single Kafka message payload."""
        # Normalise to list
        if isinstance(message, dict):
            raw_list = [message]
        elif isinstance(message, list):
            raw_list = message
        else:
            logger.warning("Unexpected Kafka message type: %s", type(message))
            return

        valid: list[VulnerabilityRecord] = []
        quarantine: list[dict[str, Any]] = []
        for item in raw_list:
            try:
                valid.append(VulnerabilityRecord.model_validate(item))
            except (ValidationError, Exception) as exc:
                quarantine.append({"raw": item, "error": str(exc)})
                logger.warning("Kafka dispatcher: quarantined record: %s", exc)

        if not valid:
            logger.debug("Kafka dispatcher: no valid records in message")
            return

        result = self.pipeline.run(valid, quarantine=quarantine)
        logger.info(
            "Kafka dispatch: input=%d duplicates=%d",
            result.total_input,
            result.total_duplicates,
        )

        # Persist to DB if storage is configured
        if self.session_factory:
            try:
                from storage import repository as repo

                async with self.session_factory() as session:
                    run = await repo.create_run(session, source="kafka")
                    await repo.save_records(session, run.id, result.records)
                    await repo.finish_run(session, run, result)
                    await session.commit()
            except Exception as exc:
                logger.exception("Failed to persist Kafka result: %s", exc)

        # Publish output to results topic
        if self.producer:
            try:
                await self.producer.send_dedup_result(result)
            except Exception as exc:
                logger.warning("Failed to publish dedup result: %s", exc)
