"""API configuration loaded from config.yaml (or environment overrides)."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings


class ApiConfig(BaseSettings):
    host: str = "0.0.0.0"
    port: int = 8000
    jwt_secret: str = "changeme-in-production"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60

    # Deduplication pipeline thresholds (mirrored for API convenience)
    ir_threshold: float = 0.75
    ml_threshold: float = 0.85
    model_path: str | None = None

    model_config = {"env_prefix": "DEDUP_", "extra": "ignore"}


def _load_from_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open() as fh:
        data = yaml.safe_load(fh) or {}
    result: dict[str, Any] = {}
    result.update(data.get("api", {}))
    dedup = data.get("deduplication", {})
    for key in ("ir_threshold", "ml_threshold", "model_path"):
        if key in dedup:
            result[key] = dedup[key]
    return result


@lru_cache(maxsize=1)
def get_api_config() -> ApiConfig:
    config_path_env = os.environ.get("DEDUP_CONFIG")
    if config_path_env:
        yaml_vals = _load_from_yaml(Path(config_path_env))
    else:
        default = Path(__file__).parent.parent.parent / "config" / "config.yaml"
        yaml_vals = _load_from_yaml(default)
    return ApiConfig(**yaml_vals)
