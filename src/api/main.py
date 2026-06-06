"""FastAPI application factory."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from api.config import get_api_config
from api.routes import deduplicate, feedback, health, metrics
from connector import webhook


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Startup/shutdown: create DB tables, start Kafka consumer."""
    # ── Startup ──────────────────────────────────────────────────────────────
    try:
        from storage.db import create_tables
        await create_tables()
    except Exception as exc:
        logging.getLogger("api").warning("DB init failed (non-fatal): %s", exc)

    kafka_task: asyncio.Task | None = None
    try:
        kafka_task = await _start_kafka_consumer()
    except Exception as exc:
        logging.getLogger("api").warning("Kafka startup failed (non-fatal): %s", exc)

    yield  # application runs here

    # ── Shutdown ─────────────────────────────────────────────────────────────
    if kafka_task and not kafka_task.done():
        kafka_task.cancel()
        try:
            await kafka_task
        except asyncio.CancelledError:
            pass

    from storage.db import reset_engine
    await reset_engine()


async def _start_kafka_consumer() -> asyncio.Task | None:
    """Start Kafka consumer if enabled in config. Returns the background task."""
    import os
    from pathlib import Path

    import yaml

    cfg_path = os.environ.get("DEDUP_CONFIG")
    kafka_cfg: dict = {}
    if cfg_path and Path(cfg_path).exists():
        with open(cfg_path) as fh:
            data = yaml.safe_load(fh) or {}
        kafka_cfg = data.get("kafka", {})

    if not kafka_cfg.get("enabled", False):
        return None

    from api.deps import get_pipeline
    from kafka import KafkaConsumerAdapter, KafkaDispatcher, KafkaProducerAdapter
    from storage.db import get_session_factory

    pipeline = get_pipeline()
    producer = KafkaProducerAdapter(
        bootstrap_servers=kafka_cfg.get("bootstrap_servers", "localhost:9092"),
        topic=kafka_cfg.get("output_topic", "dedup-results"),
        enabled=True,
    )
    await producer.start()

    dispatcher = KafkaDispatcher(
        pipeline=pipeline,
        producer=producer,
        session_factory=get_session_factory(),
    )
    consumer = KafkaConsumerAdapter(
        bootstrap_servers=kafka_cfg.get("bootstrap_servers", "localhost:9092"),
        topic=kafka_cfg.get("input_topic", "vuln-records"),
        group_id=kafka_cfg.get("consumer_group", "dedup-group"),
        enabled=True,
        handler=dispatcher.handle,
    )
    await consumer.start()
    return asyncio.create_task(consumer.run())


def create_app() -> FastAPI:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    app = FastAPI(
        title="Dedup Complex API",
        description="Vulnerability report deduplication service",
        version="0.1.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=_lifespan,
    )

    # ── Routers ────────────────────────────────────────────────────────────────
    app.include_router(health.router)
    app.include_router(deduplicate.router)
    app.include_router(feedback.router)
    app.include_router(webhook.router)
    app.include_router(metrics.router)

    # ── Global exception handler ───────────────────────────────────────────────
    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
        logging.getLogger("api").exception("Unhandled error: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Internal server error"},
        )

    return app


app = create_app()
