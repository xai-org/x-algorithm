import asyncio
import logging
import random
import time

import httpx

from grox.config.config import grox_config
from grox.core.lib.utils import detect_image_content_type
from grox.core.data_loaders.data_types import Image, Post, Video
from grox.flows.ptos.state import SafetyPolicyCategory, SafetyPtosState
from grox.core.schedules.types import TaskContext
from grox.core.tasks.task import Task, TaskWithPost, TaskResultCategory
from monitor.metrics import Metrics
from grox.flows.ptos.constants import DELUXE_TIER_TASK_TYPES
from grox.flows.ptos.prior_nsfw import post_is_already_flagged_nsfw

logger = logging.getLogger(__name__)

_SAFEMODEL_URL = "http://safemodel-prod.global.svc.cluster.local/infer"
_SLUG = "sex-and-nudity"
_CHECKPOINT_GCS = "gs://safetool-classifier-assets-prod/classifiers/sex-and-nudity/train_jobs/20b742f8/checkpoint.pt"

_TASK_TIMEOUT_S = 15.0
_HTTP_TIMEOUT_S = 5.0
_HTTP_LIMITS = httpx.Limits(max_connections=100, max_keepalive_connections=20)
_MAX_ATTEMPTS = 2
_RETRYABLE_STATUS_CODES = {503}
_RETRY_BACKOFF_MIN_S = 0.05
_RETRY_BACKOFF_MAX_S = 0.25
_MAX_FRAMES_PER_VIDEO = 8
_MAX_PAYLOADS_PER_POST = 12
_ADULT_POSITIVE_BUCKETS = {"R", "X"}
_FRAME_KINDS = {"video_frame", "broadcast_frame"}
_METRIC_PREFIX = "task.safety_ptos_safemodel_sex_nudity"


class TaskSafetyPtosSafemodelSexNudity(TaskWithPost):
    _http_client: httpx.AsyncClient | None = None

    @classmethod
    def _get_http_client(cls) -> httpx.AsyncClient:
        if cls._http_client is None or cls._http_client.is_closed:
            cls._http_client = httpx.AsyncClient(
                timeout=httpx.Timeout(_HTTP_TIMEOUT_S),
                limits=_HTTP_LIMITS,
            )
        return cls._http_client

    @classmethod
    async def _exec_with_post(cls, ctx: TaskContext, post: Post) -> None:
        verdict = "missing"
        try:
            verdict = await asyncio.wait_for(
                cls._run(ctx, post), timeout=_TASK_TIMEOUT_S
            )
        except asyncio.TimeoutError:
            Metrics.counter(f"{_METRIC_PREFIX}.timeout.count").add(1)
            logger.warning(
                f"Post {post.id}: safemodel timed out after {_TASK_TIMEOUT_S}s"
            )
        except Exception as e:
            Metrics.counter(f"{_METRIC_PREFIX}.error.count").add(
                1, attributes={"reason": "exception"}
            )
            logger.warning(f"Post {post.id}: safemodel failed: {e}")
        if verdict:
            flow = (
                "deluxe"
                if ctx.payload.task_type in DELUXE_TIER_TASK_TYPES
                else "standard"
            )
            Metrics.counter(f"{_METRIC_PREFIX}.verdict.count").add(
                1, attributes={"verdict": verdict, "flow": flow}
            )

    @classmethod
    def _has_adult_content_suspicion(cls, ctx: TaskContext) -> bool:
        annotations = ctx.state(SafetyPtosState).annotations
        if not annotations or not annotations.violatedPolicies:
            return False
        return any(
            v.category == SafetyPolicyCategory.AdultContent
            for v in annotations.violatedPolicies
        )

    @classmethod
    async def _run(cls, ctx: TaskContext, post: Post) -> str | None:
        is_deluxe = ctx.payload.task_type in DELUXE_TIER_TASK_TYPES
        flow = "deluxe" if is_deluxe else "standard"

        if not is_deluxe and not cls._has_adult_content_suspicion(ctx):
            Metrics.counter(f"{_METRIC_PREFIX}.skipped.count").add(
                1, attributes={"reason": "no_adult_content_suspicion", "flow": flow}
            )
            return

        if is_deluxe and await post_is_already_flagged_nsfw(ctx, post):
            Metrics.counter(f"{_METRIC_PREFIX}.skipped.count").add(
                1, attributes={"reason": "prior_nsfw", "flow": flow}
            )
            return

        payloads = cls._collect_payloads(post)
        if not payloads:
            Metrics.counter(f"{_METRIC_PREFIX}.skipped.count").add(
                1, attributes={"reason": "no_media", "flow": flow}
            )
            return

        has_video = any(kind in _FRAME_KINDS for kind, _ in payloads)
        has_video_attr = "true" if has_video else "false"
        n_images = sum(1 for kind, _ in payloads if kind == "image")
        n_video_frames = sum(1 for kind, _ in payloads if kind in _FRAME_KINDS)

        Metrics.counter(f"{_METRIC_PREFIX}.invoked.count").add(
            1, attributes={"has_video": has_video_attr, "flow": flow}
        )

        post_start = time.perf_counter()
        results = await asyncio.gather(
            *[cls._infer_one(kind, payload_bytes) for kind, payload_bytes in payloads],
        )
        post_latency_ms = (time.perf_counter() - post_start) * 1000.0
        Metrics.histogram(f"{_METRIC_PREFIX}.post_latency_ms").record(
            post_latency_ms, attributes={"has_video": has_video_attr, "flow": flow}
        )

        buckets_seen: list[str] = []
        n_errors = 0
        safemodel_positive = False
        max_positive_confidence = 0.0
        for result in results:
            if result is None:
                n_errors += 1
                continue
            prediction, confidence = result
            buckets_seen.append(prediction)
            if prediction in _ADULT_POSITIVE_BUCKETS:
                safemodel_positive = True
                max_positive_confidence = max(max_positive_confidence, confidence)

        if n_errors > 0:
            logger.warning(
                f"Post {post.id}: safemodel had {n_errors} error(s) "
                f"(buckets_seen={buckets_seen}, n_images={n_images}, n_video_frames={n_video_frames}), dropping verdict"
            )
            Metrics.counter(f"{_METRIC_PREFIX}.skipped.count").add(
                1, attributes={"reason": "safemodel_errors", "flow": flow}
            )
            return "missing"

        logger.info(
            f"Post {post.id} ({flow}): safemodel={'positive' if safemodel_positive else 'negative'} "
            f"(buckets={buckets_seen}, n_errors={n_errors}, n_images={n_images}, n_video_frames={n_video_frames})"
        )

        if safemodel_positive:
            ctx.state(SafetyPtosState).safemodel_sex_nudity.positive = True
            ctx.state(
                SafetyPtosState
            ).safemodel_sex_nudity.confidence = max_positive_confidence
        return "positive" if safemodel_positive else "negative"

    @classmethod
    def _collect_payloads(cls, post: Post) -> list[tuple[str, bytes]]:
        payloads: list[tuple[str, bytes]] = []
        for media in cls._iter_media(post):
            if isinstance(media, Image):
                if media.convo_image and media.convo_image.content:
                    payloads.append(("image", media.convo_image.content))
            elif isinstance(media, Video):
                if media.convo_video and media.convo_video.stills():
                    for frame in cls._sample_uniform(
                        media.convo_video.stills(), _MAX_FRAMES_PER_VIDEO
                    ):
                        payloads.append(("video_frame", frame))
            if len(payloads) >= _MAX_PAYLOADS_PER_POST:
                return payloads[:_MAX_PAYLOADS_PER_POST]
        if grox_config.media_hydration.enable_local_broadcast_frame_extraction:
            for video in cls._iter_broadcast_videos(post):
                for frame in cls._sample_uniform(
                    video.convo_video.frames, _MAX_FRAMES_PER_VIDEO
                ):
                    payloads.append(("broadcast_frame", frame))
                if len(payloads) >= _MAX_PAYLOADS_PER_POST:
                    return payloads[:_MAX_PAYLOADS_PER_POST]
        return payloads

    @staticmethod
    def _iter_media(post: Post):
        if post.media:
            for m in post.media:
                yield m
        if post.quoted_post and post.quoted_post.media:
            for m in post.quoted_post.media:
                yield m

    @staticmethod
    def _iter_broadcast_videos(post: Post):
        for owner in (post, post.quoted_post):
            if owner is None or owner.broadcast_metadata is None:
                continue
            video = owner.broadcast_metadata.video
            if video and video.convo_video and video.convo_video.frames:
                yield video

    @staticmethod
    def _sample_uniform(items: list[bytes], k: int) -> list[bytes]:
        n = len(items)
        if n <= k:
            return list(items)
        step = n / k
        return [items[int(i * step)] for i in range(k)]

    @classmethod
    async def _infer_one(
        cls, kind: str, payload_bytes: bytes
    ) -> tuple[str, float] | None:
        Metrics.counter(f"{_METRIC_PREFIX}.payload_call.count").add(
            1, attributes={"kind": kind}
        )
        start = time.perf_counter()

        content_type = detect_image_content_type(payload_bytes)
        last_error_reason = "exception"
        for attempt in range(_MAX_ATTEMPTS):
            retryable = False
            try:
                resp = await cls._get_http_client().post(
                    _SAFEMODEL_URL,
                    data={
                        "classifier_slug": _SLUG,
                        "version": "0",
                        "checkpoint_gcs": _CHECKPOINT_GCS,
                    },
                    files={"image": ("image", payload_bytes, content_type)},
                )
                resp.raise_for_status()
                data = resp.json()
                break
            except httpx.HTTPStatusError as e:
                last_error_reason = f"http_{e.response.status_code}"
                retryable = e.response.status_code in _RETRYABLE_STATUS_CODES
                logger.warning(
                    f"safemodel request failed (attempt {attempt + 1}/{_MAX_ATTEMPTS}, kind={kind}): "
                    f"HTTP {e.response.status_code} {e.response.reason_phrase}"
                )
            except httpx.TimeoutException:
                last_error_reason = "timeout"
                retryable = True
                logger.warning(
                    f"safemodel request timed out after {_HTTP_TIMEOUT_S}s (attempt {attempt + 1}/{_MAX_ATTEMPTS}, kind={kind})"
                )
            except httpx.TransportError as e:
                last_error_reason = "exception"
                retryable = True
                logger.warning(
                    f"safemodel request failed (attempt {attempt + 1}/{_MAX_ATTEMPTS}, kind={kind}): {type(e).__name__}: {e}"
                )
            except Exception as e:
                last_error_reason = "exception"
                logger.warning(
                    f"safemodel request failed (attempt {attempt + 1}/{_MAX_ATTEMPTS}, kind={kind}): {type(e).__name__}: {e}"
                )
            if not retryable or attempt + 1 >= _MAX_ATTEMPTS:
                Metrics.counter(f"{_METRIC_PREFIX}.error.count").add(
                    1, attributes={"reason": last_error_reason}
                )
                return None
            await asyncio.sleep(
                random.uniform(_RETRY_BACKOFF_MIN_S, _RETRY_BACKOFF_MAX_S)
            )

        latency_ms = (time.perf_counter() - start) * 1000.0
        Metrics.histogram(f"{_METRIC_PREFIX}.payload_latency_ms").record(
            latency_ms, attributes={"kind": kind}
        )

        prediction = data.get("prediction") if isinstance(data, dict) else None
        if not prediction:
            Metrics.counter(f"{_METRIC_PREFIX}.error.count").add(
                1, attributes={"reason": "no_probabilities"}
            )
            return None

        try:
            confidence = float(data.get("confidence", 0.0))
        except (ValueError, TypeError):
            confidence = 0.0
        Metrics.counter(f"{_METRIC_PREFIX}.predicted.count").add(
            1, attributes={"bucket": prediction, "kind": kind}
        )
        return prediction, confidence

    @classmethod
    async def exec(cls, ctx: TaskContext) -> TaskResultCategory:
        return await Task.exec.__wrapped__(cls, ctx)
