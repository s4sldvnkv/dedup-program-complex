"""FastAPI dependency providers."""

from __future__ import annotations

from functools import lru_cache

from dedup.pipeline import DeduplicationPipeline

from api.config import get_api_config


@lru_cache(maxsize=1)
def get_pipeline() -> DeduplicationPipeline:
    """Return a singleton DeduplicationPipeline built from the active config."""
    cfg = get_api_config()
    return DeduplicationPipeline(
        ir_threshold=cfg.ir_threshold,
        ml_threshold=cfg.ml_threshold,
        model_path=cfg.model_path,
    )
