import asyncio
import base64
import itertools
import logging
import re
import traceback
import uuid
from typing import Literal, override

from grok_sampler.oai_sampler import OaiSampler
from monitor.metrics import Metrics
from pydantic import BaseModel, field_validator

from grox.config.config import grox_config
from grox.core.data_loaders.data_types import Post
from grox.core.schedules.types import TaskContext
from grox.core.tasks.task_filters import TaskFilterWithPost
from grox.flows.ptos.constants import GEMMA
from grox.flows.ptos.prompts import general_overlay_video_detection_prompt
from grox.flows.ptos.task_safety_ptos_special_video_filter import (
    special_video_candidates,
)

logger = logging.getLogger(__name__)

FLOW_NAME = "general_overlay_video_screen"
_GATE_TIMEOUT_S = 60.0
_MAX_ORIGINAL_FRAMES = 6
_MAX_REVEAL_EXHIBITS = 10
_METRIC_PREFIX = "task.safety_ptos_general_overlay_video_screen"
_RESULT_PATTERN = re.compile(r"(.*)<json>(.*)</json>", re.DOTALL)
_FENCED_JSON_PATTERN = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_BARE_JSON_PATTERN = re.compile(r"\{[^{}]*\}", re.DOTALL)


_KNOWN_OVERLAY_KINDS = frozenset({"motion_reveal", "alpha_blend", "none"})


class GeneralOverlayScreenVerdict(BaseModel):
    is_overlay: bool
    overlay_kind: Literal["motion_reveal", "alpha_blend", "none", "other"] = "none"

    @field_validator("overlay_kind", mode="before")
    @classmethod
    def _coerce_overlay_kind(cls, value: object) -> str:
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in _KNOWN_OVERLAY_KINDS:
                return normalized
        return "other"


class UnparseableGeneralOverlayScreenVerdict(ValueError):
    pass


def _image_part(image_bytes: bytes) -> dict:
    return {
        "type": "image_url",
        "image_url": {
            "url": "data:image/jpeg;base64,"
            + base64.b64encode(image_bytes).decode("ascii")
        },
    }


def _sample_evenly(frames: list[bytes], limit: int) -> list[bytes]:
    if len(frames) <= limit:
        return frames
    step = (len(frames) - 1) / (limit - 1)
    return [frames[round(i * step)] for i in range(limit)]


class TaskGeneralOverlayVideoScreen(TaskFilterWithPost):
    _llm: OaiSampler | None = None

    @classmethod
    def llm(cls) -> OaiSampler:
        if cls._llm is None:
            oai_config = grox_config.get_oai_model(GEMMA).model_copy(
                update={"timeout": _GATE_TIMEOUT_S}
            )
            cls._llm = OaiSampler(oai_config)
        return cls._llm

    @override
    @classmethod
    async def _eligible_with_post(cls, post: Post, ctx: TaskContext) -> bool:
        screened = 0
        per_video_original: list[list[bytes]] = []
        per_video_reveal: list[list[tuple[bytes, str]]] = []

        for video in special_video_candidates(post):
            cv = video.convo_video
            if not cv:
                continue
            screened += 1
            if cv.general_overlay_frames:
                if cv.frames:
                    per_video_original.append(
                        _sample_evenly(cv.frames, _MAX_ORIGINAL_FRAMES)
                    )
                labeled = [
                    (
                        frame,
                        cv.general_overlay_labels[idx]
                        if idx < len(cv.general_overlay_labels)
                        else f"Reveal Exhibit {idx + 1}",
                    )
                    for idx, frame in enumerate(cv.general_overlay_frames)
                ]
                per_video_reveal.append(labeled)

        if screened == 0:
            Metrics.counter(f"{_METRIC_PREFIX}.skipped.count").add(
                1, attributes={"reason": "no_hydrated_video"}
            )
            return False
        if not per_video_reveal:
            Metrics.counter(f"{_METRIC_PREFIX}.screened.count").add(
                1, attributes={"stage": "cv", "hit": "false"}
            )
            return False

        if len(per_video_reveal) > 1:
            per_video_reveal = [
                [(frame, f"Video {video_idx + 1} - {label}") for frame, label in group]
                for video_idx, group in enumerate(per_video_reveal)
            ]

        original_exhibits = [
            frame
            for group in itertools.zip_longest(*per_video_original)
            for frame in group
            if frame is not None
        ][:_MAX_ORIGINAL_FRAMES]
        paired_reveals = [
            item
            for group in itertools.zip_longest(*per_video_reveal)
            for item in group
            if item is not None
        ][:_MAX_REVEAL_EXHIBITS]
        reveal_exhibits = [frame for frame, _ in paired_reveals]
        reveal_labels = [label for _, label in paired_reveals]

        Metrics.counter(f"{_METRIC_PREFIX}.screened.count").add(
            1, attributes={"stage": "cv", "hit": "true"}
        )
        try:
            verdict, conversation_id = await asyncio.wait_for(
                cls._run_vlm_gate(
                    post, original_exhibits, reveal_exhibits, reveal_labels
                ),
                timeout=_GATE_TIMEOUT_S,
            )
        except asyncio.TimeoutError:
            Metrics.counter(f"{_METRIC_PREFIX}.error.count").add(
                1, attributes={"reason": "timeout"}
            )
            logger.warning(
                f"Post {post.id}: {FLOW_NAME} timed out after {_GATE_TIMEOUT_S}s"
            )
            raise
        except UnparseableGeneralOverlayScreenVerdict as e:
            Metrics.counter(f"{_METRIC_PREFIX}.error.count").add(
                1, attributes={"reason": "unparseable"}
            )
            logger.warning(f"Post {post.id}: {FLOW_NAME} unparseable verdict: {e}")
            raise
        except Exception:
            Metrics.counter(f"{_METRIC_PREFIX}.error.count").add(
                1, attributes={"reason": "exception"}
            )
            logger.error(
                f"Post {post.id}: {FLOW_NAME} failed: {traceback.format_exc()}"
            )
            raise

        Metrics.counter(f"{_METRIC_PREFIX}.screened.count").add(
            1,
            attributes={
                "stage": "vlm",
                "hit": str(verdict.is_overlay).lower(),
                "overlay_kind": verdict.overlay_kind,
            },
        )
        logger.info(
            f"{FLOW_NAME} VERDICT post={post.id} favs={post.get_fav_count()} "
            f"is_overlay={str(verdict.is_overlay).lower()} overlay_kind={verdict.overlay_kind} "
            f"conversation_id={conversation_id}"
        )
        return verdict.is_overlay

    @classmethod
    async def _run_vlm_gate(
        cls,
        post: Post,
        original_exhibits: list[bytes],
        reveal_exhibits: list[bytes],
        reveal_labels: list[str] | None = None,
    ) -> tuple[GeneralOverlayScreenVerdict, str]:
        conversation_id = uuid.uuid4().hex
        messages = cls.build_messages(
            post, original_exhibits, reveal_exhibits, reveal_labels
        )
        raw = await cls.llm().sample(messages, conversation_id=conversation_id) or ""
        logger.info(
            f"{FLOW_NAME} result for post {post.id} conversation_id={conversation_id}: {raw}"
        )
        return cls.parse_verdict(raw), conversation_id

    @classmethod
    def build_messages(
        cls,
        post: Post,
        original_exhibits: list[bytes],
        reveal_exhibits: list[bytes],
        reveal_labels: list[str] | None = None,
    ) -> list[dict]:
        parts: list[dict] = []
        if original_exhibits:
            parts.append({"type": "text", "text": "Sampled original video frames:"})
            for idx, img_bytes in enumerate(original_exhibits):
                parts.append({"type": "text", "text": f"[Original Frame {idx + 1}]"})
                parts.append(_image_part(img_bytes))
        if reveal_exhibits:
            parts.append(
                {
                    "type": "text",
                    "text": "\nMotion-reveal exhibits (temporal cover subtracted to expose faint moving overlays):",
                }
            )
            labels = reveal_labels or []
            for idx, img_bytes in enumerate(reveal_exhibits):
                label = (
                    labels[idx] if idx < len(labels) else f"Reveal Exhibit {idx + 1}"
                )
                parts.append({"type": "text", "text": f"[{label}]"})
                parts.append(_image_part(img_bytes))

        parts.append(
            {
                "type": "text",
                "text": (
                    f"\nDecide whether any video on post {post.id} contains a hidden overlay, "
                    "semi-transparent blend, or obstructive decoy cover and output the requested JSON object."
                ),
            }
        )
        return [
            {"role": "system", "content": general_overlay_video_detection_prompt()},
            {"role": "user", "content": parts},
        ]

    @staticmethod
    def parse_verdict(raw: str) -> GeneralOverlayScreenVerdict:
        candidates: list[str] = []
        match = _RESULT_PATTERN.search(raw)
        if match:
            candidates.append(match.group(2).strip())
        candidates.extend(
            m.group(1).strip()
            for m in reversed(list(_FENCED_JSON_PATTERN.finditer(raw)))
        )
        candidates.extend(
            m.group(0).strip() for m in reversed(list(_BARE_JSON_PATTERN.finditer(raw)))
        )
        if not candidates:
            raise UnparseableGeneralOverlayScreenVerdict(
                f"no json verdict in output: {raw[-300:]!r}"
            )
        last_error: Exception | None = None
        for candidate in candidates:
            try:
                verdict = GeneralOverlayScreenVerdict.model_validate_json(candidate)
                if not verdict.is_overlay and verdict.overlay_kind != "none":
                    return GeneralOverlayScreenVerdict(
                        is_overlay=False, overlay_kind="none"
                    )
                return verdict
            except Exception as e:
                last_error = e
        raise UnparseableGeneralOverlayScreenVerdict(
            f"invalid verdict json: {last_error}"
        ) from last_error
