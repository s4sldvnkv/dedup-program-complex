"""Unified vulnerability record schema (input data contract)."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator


class SeverityLevel(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"
    critical = "critical"

    def to_int(self) -> int:
        return {"low": 1, "medium": 2, "high": 3, "critical": 4}[self.value]


class PayloadInfo(BaseModel):
    name: str = Field(..., min_length=1, description="Human-readable vulnerability name")
    description: str = Field(default="", description="Vulnerability description")
    tags: list[str] = Field(default_factory=list, description="Tags and keywords")
    severity: SeverityLevel = Field(default=SeverityLevel.medium)
    author: str | None = None
    reference: list[str] = Field(default_factory=list)


class OriginEntity(BaseModel):
    ip: str | None = None
    host: str | None = None
    port: int | None = None
    product: str | None = None
    version: str | None = None
    cpe: str | None = None
    cve: str | None = None
    cwe: str | None = None

    @property
    def endpoint(self) -> str | None:
        """Returns ip:port or host:port for deduplication."""
        addr = self.ip or self.host
        if addr and self.port:
            return f"{addr}:{self.port}"
        return addr


class VulnerabilityRecord(BaseModel):
    """Unified JSON schema for a single vulnerability report entry."""

    record_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    payload: PayloadInfo = Field(...)
    payload_ip: str | None = Field(default=None, alias="payload.ip")
    template_id: str = Field(default="", description="Scanner template identifier")
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    issue_type: str | None = Field(default=None, description="Source scanner label")
    origin_entity: OriginEntity = Field(default_factory=OriginEntity)
    metadata: dict[str, Any] = Field(default_factory=dict)

    model_config = {"populate_by_name": True, "extra": "allow"}

    @model_validator(mode="before")
    @classmethod
    def _extract_nested_payload_ip(cls, data: Any) -> Any:
        """Support both flat payload.ip and nested payload.origin_entity.ip."""
        if isinstance(data, dict):
            # Allow payload.ip as top-level alias
            if "payload" in data and isinstance(data["payload"], dict):
                payload = data["payload"]
                if "ip" in payload and "origin_entity" not in data:
                    data.setdefault("origin_entity", {})
                    if isinstance(data["origin_entity"], dict):
                        data["origin_entity"].setdefault("ip", payload["ip"])
                if "template_id" in payload:
                    data.setdefault("template_id", payload["template_id"])
                if "timestamp" in payload:
                    data.setdefault("timestamp", payload["timestamp"])
        return data

    @field_validator("timestamp", mode="before")
    @classmethod
    def _parse_timestamp(cls, v: Any) -> Any:
        if isinstance(v, str):
            return datetime.fromisoformat(v.replace("Z", "+00:00"))
        return v

    @property
    def text_for_ir(self) -> str:
        """Combined text field used by TF-IDF vectorizer."""
        return f"{self.payload.name} {self.payload.description}"

    @property
    def endpoint(self) -> str | None:
        return self.origin_entity.endpoint
