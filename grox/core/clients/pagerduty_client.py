from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import dataclass
from typing import Any, Literal

import httpx
from monitor.metrics import Metrics

logger = logging.getLogger(__name__)

DEFAULT_WARN_ROUTING_KEY_ENV = "GROX_PAGERDUTY_WARN_ROUTING_KEY"
PagerDutySeverity = Literal["critical", "error", "warning", "info"]

_PD_EVENTS_URL = "https://events.pagerduty.com/v2/enqueue"
_HTTP_TIMEOUT_S = 5.0
_HTTP_LIMITS = httpx.Limits(max_connections=20, max_keepalive_connections=5)
_METRIC_NAME = "pagerduty_client.trigger.count"


@dataclass(frozen=True)
class PagerDutyEvent:
    summary: str
    dedup_key: str
    source: str
    severity: PagerDutySeverity = "warning"
    component: str | None = None
    group: str | None = None
    event_class: str | None = None
    custom_details: dict[str, Any] | None = None
    links: list[dict[str, str]] | None = None


class PagerDutyClient:
    _http_client: httpx.AsyncClient | None = None
    _http_client_loop: asyncio.AbstractEventLoop | None = None

    @classmethod
    def _get_http_client(cls) -> httpx.AsyncClient:
        loop = asyncio.get_running_loop()
        if (
            cls._http_client is None
            or cls._http_client.is_closed
            or cls._http_client_loop is not loop
        ):
            cls._http_client = httpx.AsyncClient(
                timeout=httpx.Timeout(_HTTP_TIMEOUT_S),
                limits=_HTTP_LIMITS,
            )
            cls._http_client_loop = loop
        return cls._http_client

    @classmethod
    async def trigger(
        cls, event: PagerDutyEvent, *, routing_key: str | None = None
    ) -> bool:
        attrs = {"source": event.source, "component": event.component or ""}
        resolved_key = (
            routing_key
            if routing_key is not None
            else os.environ.get(DEFAULT_WARN_ROUTING_KEY_ENV, "")
        ).strip()
        if not resolved_key:
            Metrics.counter(_METRIC_NAME).add(
                1, attributes={**attrs, "outcome": "disabled"}
            )
            return False

        payload: dict[str, Any] = {
            "summary": event.summary[:1024],
            "severity": event.severity,
            "source": event.source,
            "custom_details": event.custom_details or {},
        }
        if event.component:
            payload["component"] = event.component
        if event.group:
            payload["group"] = event.group
        if event.event_class:
            payload["class"] = event.event_class

        body: dict[str, Any] = {
            "routing_key": resolved_key,
            "event_action": "trigger",
            "dedup_key": event.dedup_key[:255],
            "payload": payload,
        }
        if event.links:
            body["links"] = event.links

        logger.info(
            "PAGERDUTY_ALERT dedup_key=%s severity=%s source=%s component=%s summary=%s",
            event.dedup_key,
            event.severity,
            event.source,
            event.component or "-",
            event.summary,
        )
        try:
            resp = await cls._get_http_client().post(_PD_EVENTS_URL, json=body)
            resp.raise_for_status()
        except httpx.HTTPStatusError as e:
            Metrics.counter(_METRIC_NAME).add(
                1, attributes={**attrs, "outcome": f"http_{e.response.status_code}"}
            )
            logger.warning(
                "PagerDuty alert failed (%s): HTTP %s %s",
                event.dedup_key,
                e.response.status_code,
                e.response.text[:200],
            )
            return False
        except httpx.TimeoutException:
            Metrics.counter(_METRIC_NAME).add(
                1, attributes={**attrs, "outcome": "timeout"}
            )
            logger.warning(
                "PagerDuty alert timed out after %ss (%s)",
                _HTTP_TIMEOUT_S,
                event.dedup_key,
            )
            return False
        except Exception as e:
            Metrics.counter(_METRIC_NAME).add(
                1, attributes={**attrs, "outcome": "error"}
            )
            logger.warning(
                "PagerDuty alert failed (%s): %s: %s",
                event.dedup_key,
                type(e).__name__,
                e,
            )
            return False

        Metrics.counter(_METRIC_NAME).add(1, attributes={**attrs, "outcome": "sent"})
        return True
