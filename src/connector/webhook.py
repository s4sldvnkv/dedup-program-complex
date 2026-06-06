"""Webhook receiver for DefectDojo push notifications.

DefectDojo can send a webhook when a finding is created or updated.
We validate the HMAC-SHA256 signature, convert the payload to a
VulnerabilityRecord, and feed it through the deduplication pipeline.

Signature header: X-DefectDojo-Signature: sha256=<hex>
Secret is configured via config.yaml → defectdojo.webhook_secret.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException, Request, status
from pydantic import BaseModel

from api.deps import get_pipeline
from connector.mapper import finding_to_record
from dedup.models import DeduplicationResult
from dedup.pipeline import DeduplicationPipeline

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/webhook", tags=["webhook"])


def _get_webhook_secret() -> str:
    from api.config import get_api_config
    cfg = get_api_config()
    # ApiConfig doesn't expose webhook_secret directly; read from raw YAML.
    import os
    from pathlib import Path
    import yaml

    config_path = os.environ.get("DEDUP_CONFIG")
    if config_path:
        with open(config_path) as fh:
            data = yaml.safe_load(fh) or {}
        return data.get("defectdojo", {}).get("webhook_secret", "")
    return ""


def _verify_signature(body: bytes, signature_header: str, secret: str) -> bool:
    """Return True if HMAC-SHA256 of *body* matches *signature_header*.

    Expected format: ``sha256=<hex_digest>``
    Returns True unconditionally when *secret* is empty (dev mode).
    """
    if not secret:
        logger.warning("Webhook secret not configured — skipping signature check")
        return True
    if not signature_header.startswith("sha256="):
        return False
    expected = "sha256=" + hmac.new(
        secret.encode(), body, hashlib.sha256
    ).hexdigest()
    return hmac.compare_digest(expected, signature_header)


class WebhookResponse(BaseModel):
    accepted: bool
    total_input: int
    total_duplicates: int
    message: str = ""


@router.post(
    "/defectdojo",
    response_model=WebhookResponse,
    summary="Receive DefectDojo finding webhook",
)
async def defectdojo_webhook(
    request: Request,
    x_defectdojo_signature: str | None = Header(default=None),
    pipeline: DeduplicationPipeline = Depends(get_pipeline),
) -> WebhookResponse:
    """Process an incoming DefectDojo webhook.

    Accepts both single-finding and bulk payloads:
    - ``{"finding": {...}}`` — single finding
    - ``{"findings": [...]}`` — batch
    """
    body = await request.body()
    secret = _get_webhook_secret()

    sig = x_defectdojo_signature or ""
    if not _verify_signature(body, sig, secret):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid webhook signature",
        )

    try:
        import json
        payload: dict[str, Any] = json.loads(body)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid JSON: {exc}",
        ) from exc

    # Normalise to list of findings
    if "findings" in payload:
        raw_findings: list[dict[str, Any]] = payload["findings"]
    elif "finding" in payload:
        raw_findings = [payload["finding"]]
    else:
        # Treat the whole payload as a single finding
        raw_findings = [payload]

    valid_records = []
    quarantine: list[dict[str, Any]] = []
    for f in raw_findings:
        try:
            valid_records.append(finding_to_record(f))
        except Exception as exc:
            quarantine.append({"raw": f, "error": str(exc)})
            logger.warning("Webhook: quarantined finding id=%s: %s", f.get("id"), exc)

    if not valid_records:
        return WebhookResponse(
            accepted=True,
            total_input=0,
            total_duplicates=0,
            message="No valid findings to process",
        )

    result: DeduplicationResult = pipeline.run(valid_records, quarantine=quarantine)
    logger.info(
        "Webhook processed: input=%d unique=%d duplicates=%d",
        result.total_input,
        result.total_unique,
        result.total_duplicates,
    )

    # Push results back to DefectDojo asynchronously (fire-and-forget)
    _maybe_push_async(result)

    return WebhookResponse(
        accepted=True,
        total_input=result.total_input,
        total_duplicates=result.total_duplicates,
        message="Processed successfully",
    )


def _maybe_push_async(result: DeduplicationResult) -> None:
    """Fire-and-forget push of dedup results back to DefectDojo.

    Only triggered when DefectDojo URL and API key are configured.
    Errors are logged but do not affect the webhook response.
    """
    import asyncio
    import os
    from pathlib import Path

    import yaml

    config_path = os.environ.get("DEDUP_CONFIG")
    cfg_dd: dict[str, Any] = {}
    if config_path and Path(config_path).exists():
        with open(config_path) as fh:
            data = yaml.safe_load(fh) or {}
        cfg_dd = data.get("defectdojo", {})

    url = cfg_dd.get("url", "")
    key = cfg_dd.get("api_key", "")
    if not url or not key:
        return

    async def _push() -> None:
        from connector.defectdojo import DefectDojoClient

        async with DefectDojoClient(url, key) as client:
            await client.push_results(result.records)

    try:
        loop = asyncio.get_event_loop()
        loop.create_task(_push())
    except RuntimeError:
        pass  # No running event loop in test context
