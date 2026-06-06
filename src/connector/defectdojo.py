"""Async DefectDojo REST API client.

Supports:
- Polling GET /api/v2/findings/ with pagination (15-min interval by default)
- PATCH /api/v2/findings/{id}/ to push dedup results back
- Exponential back-off on transient errors
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, AsyncIterator

import aiohttp

logger = logging.getLogger(__name__)

_DEFAULT_PAGE_SIZE = 100
_BACKOFF_BASE = 2.0
_BACKOFF_MAX = 60.0
_MAX_RETRIES = 5


class DefectDojoClient:
    """Thin async wrapper around the DefectDojo v2 REST API."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        page_size: int = _DEFAULT_PAGE_SIZE,
        session: aiohttp.ClientSession | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.page_size = page_size
        self._session = session
        self._owns_session = session is None

    # ── Session lifecycle ──────────────────────────────────────────────────────

    async def __aenter__(self) -> "DefectDojoClient":
        if self._session is None:
            self._session = aiohttp.ClientSession(
                headers=self._auth_headers(),
                connector=aiohttp.TCPConnector(ssl=False),
            )
        return self

    async def __aexit__(self, *_: Any) -> None:
        if self._owns_session and self._session:
            await self._session.close()

    def _auth_headers(self) -> dict[str, str]:
        return {"Authorization": f"Token {self.api_key}"}

    # ── Low-level request helpers ──────────────────────────────────────────────

    async def _request(
        self,
        method: str,
        path: str,
        **kwargs: Any,
    ) -> dict[str, Any] | list[Any]:
        assert self._session is not None, "Client not initialised — use async with"
        url = f"{self.base_url}{path}"
        last_exc: Exception | None = None
        for attempt in range(_MAX_RETRIES):
            try:
                async with self._session.request(
                    method, url, headers=self._auth_headers(), **kwargs
                ) as resp:
                    if resp.status == 429 or resp.status >= 500:
                        delay = min(_BACKOFF_BASE ** attempt, _BACKOFF_MAX)
                        logger.warning(
                            "HTTP %d from %s — retry in %.1fs", resp.status, url, delay
                        )
                        await asyncio.sleep(delay)
                        continue
                    resp.raise_for_status()
                    return await resp.json()
            except aiohttp.ClientError as exc:
                last_exc = exc
                delay = min(_BACKOFF_BASE ** attempt, _BACKOFF_MAX)
                logger.warning("Request error %s — retry in %.1fs", exc, delay)
                await asyncio.sleep(delay)

        raise RuntimeError(
            f"All {_MAX_RETRIES} attempts failed for {method} {url}"
        ) from last_exc

    # ── Findings API ───────────────────────────────────────────────────────────

    async def iter_findings(
        self,
        *,
        active: bool | None = True,
        limit: int | None = None,
        extra_params: dict[str, Any] | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Async-iterate over all findings, following pagination."""
        params: dict[str, Any] = {"limit": self.page_size}
        if active is not None:
            params["active"] = str(active).lower()
        if extra_params:
            params.update(extra_params)

        yielded = 0
        offset = 0
        while True:
            params["offset"] = offset
            data = await self._request("GET", "/api/v2/findings/", params=params)
            assert isinstance(data, dict)
            results: list[dict[str, Any]] = data.get("results", [])
            if not results:
                break
            for finding in results:
                yield finding
                yielded += 1
                if limit and yielded >= limit:
                    return
            if not data.get("next"):
                break
            offset += self.page_size

    async def get_finding(self, finding_id: int) -> dict[str, Any]:
        data = await self._request("GET", f"/api/v2/findings/{finding_id}/")
        assert isinstance(data, dict)
        return data

    async def patch_finding(
        self, finding_id: int, payload: dict[str, Any]
    ) -> dict[str, Any]:
        """PATCH a finding with *payload* (partial update)."""
        data = await self._request(
            "PATCH",
            f"/api/v2/findings/{finding_id}/",
            json=payload,
        )
        assert isinstance(data, dict)
        return data

    # ── Polling loop ───────────────────────────────────────────────────────────

    async def poll(
        self,
        callback,  # async callable(list[dict]) -> None
        interval_seconds: float = 900.0,
        *,
        active: bool | None = True,
        extra_params: dict[str, Any] | None = None,
    ) -> None:
        """Continuously poll for findings and call *callback* with each page.

        Runs until cancelled (e.g. via asyncio.CancelledError).
        """
        logger.info(
            "Starting DefectDojo polling — interval=%.0fs url=%s",
            interval_seconds,
            self.base_url,
        )
        while True:
            try:
                batch: list[dict[str, Any]] = []
                async for finding in self.iter_findings(
                    active=active, extra_params=extra_params
                ):
                    batch.append(finding)
                if batch:
                    logger.info("Poll: fetched %d findings", len(batch))
                    await callback(batch)
                else:
                    logger.debug("Poll: no findings returned")
            except asyncio.CancelledError:
                logger.info("DefectDojo polling cancelled.")
                raise
            except Exception as exc:
                logger.exception("Poll error: %s", exc)
            await asyncio.sleep(interval_seconds)

    # ── Bulk push ──────────────────────────────────────────────────────────────

    async def push_results(
        self, records: list["RecordWithGroup"]  # noqa: F821
    ) -> dict[str, Any]:
        """Push dedup results back to DefectDojo for all records that have a
        ``metadata.defectdojo_id``.

        Returns a summary dict: {patched: int, skipped: int, errors: int}.
        """
        from connector.mapper import record_to_finding_patch

        patched = skipped = errors = 0
        for rec in records:
            dd_id = rec.metadata.get("defectdojo_id")
            if not dd_id:
                skipped += 1
                continue
            patch = record_to_finding_patch(rec)
            try:
                await self.patch_finding(int(dd_id), patch)
                patched += 1
            except Exception as exc:
                logger.warning("Failed to patch finding %s: %s", dd_id, exc)
                errors += 1

        logger.info(
            "push_results: patched=%d skipped=%d errors=%d", patched, skipped, errors
        )
        return {"patched": patched, "skipped": skipped, "errors": errors}
