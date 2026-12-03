"""Resilient HTTP client with timeouts, retries, exponential backoff, rate-limit handling, and secret redaction."""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, Optional

import httpx

from backend.config.settings import settings

logger = logging.getLogger("bigchunk.collectors")


class APIClientError(RuntimeError):
    """Raised when an upstream HTTP call fails after retries."""

    def __init__(self, message: str, status_code: Optional[int] = None) -> None:
        super().__init__(settings.redact_secrets(message))
        self.status_code = status_code


class ResilientHTTPClient:
    """Async HTTP client supporting retries, backoff, 429 Retry-After, and mock transport injection."""

    def __init__(
        self,
        timeout_seconds: Optional[float] = None,
        max_retries: Optional[int] = None,
        backoff_base_seconds: Optional[float] = None,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> None:
        self.timeout = httpx.Timeout(timeout_seconds or settings.API_TIMEOUT_SECONDS, connect=6.0)
        self.max_retries = max_retries if max_retries is not None else settings.API_MAX_RETRIES
        self.backoff_base = (
            backoff_base_seconds if backoff_base_seconds is not None else settings.API_BACKOFF_BASE_SECONDS
        )
        self.transport = transport

    async def get(
        self,
        url: str,
        params: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
        expect_json: bool = True,
    ) -> Any:
        """Perform an HTTP GET with retry/backoff and rate-limit handling."""
        last_error: Optional[Exception] = None
        last_status: Optional[int] = None

        async with httpx.AsyncClient(timeout=self.timeout, transport=self.transport) as client:
            for attempt in range(self.max_retries + 1):
                try:
                    response = await client.get(url, params=params, headers=headers)
                    last_status = response.status_code

                    if response.status_code == 200:
                        return response.json() if expect_json else response.text

                    # Handle rate limit (HTTP 429) or transient 5xx
                    if response.status_code == 429 or response.status_code >= 500:
                        retry_after = response.headers.get("Retry-After")
                        if retry_after is not None:
                            try:
                                delay = min(float(retry_after), 5.0)
                            except ValueError:
                                delay = self.backoff_base * (2**attempt)
                        else:
                            delay = self.backoff_base * (2**attempt)

                        if attempt < self.max_retries:
                            logger.warning(
                                "HTTP %s from %s; retrying in %.2fs (attempt %d/%d)",
                                response.status_code,
                                settings.redact_secrets(url),
                                delay,
                                attempt + 1,
                                self.max_retries,
                            )
                            await asyncio.sleep(delay)
                            continue
                        raise APIClientError(
                            f"Upstream HTTP {response.status_code} from {url} after retries.",
                            status_code=response.status_code,
                        )

                    # Non-retryable 4xx (e.g., 401/403/404)
                    raise APIClientError(
                        f"HTTP {response.status_code} from {url}: {response.text[:250]}",
                        status_code=response.status_code,
                    )

                except (httpx.TimeoutException, httpx.TransportError) as exc:
                    last_error = exc
                    if attempt < self.max_retries:
                        delay = self.backoff_base * (2**attempt)
                        logger.warning(
                            "Network error for %s (%s); retrying in %.2fs",
                            settings.redact_secrets(url),
                            type(exc).__name__,
                            delay,
                        )
                        await asyncio.sleep(delay)
                        continue
                    raise APIClientError(
                        f"Network failure for {url}: {type(exc).__name__}",
                        status_code=last_status,
                    ) from exc

        raise APIClientError(
            f"Request failed for {url}: {last_error}",
            status_code=last_status,
        )
