from typing import override

from monitor.metrics import Metrics

from grox.config.config import grox_config
from grox.core.data_loaders.data_types import Post, Video
from grox.core.schedules.types import TaskContext
from grox.core.tasks.task_filters import TaskFilterWithPost
from grox.flows.ptos.constants import GENERAL_OVERLAY_VIDEO_ROLLOUT_PCT

_METRIC_PREFIX = "task.safety_ptos_special_video_filter"


def is_general_overlay_rollout_post(post_id: str) -> bool:
    try:
        return int(post_id) % 100 < GENERAL_OVERLAY_VIDEO_ROLLOUT_PCT
    except ValueError:
        return False


def special_video_candidates(post: Post) -> list[Video]:
    media = [
        *(m for p in (post, post.quoted_post) if p is not None for m in p.media or []),
        *(
            uc.media
            for p in (post, post.quoted_post)
            if p is not None
            for cv in p.cardsV2 or []
            for uc in cv.unified_cards or []
            if uc.media is not None
        ),
    ]
    return [m for m in media if isinstance(m, Video)]


class TaskSafetyPtosSpecialVideoFilter(TaskFilterWithPost):
    @override
    @classmethod
    async def _eligible_with_post(cls, post: Post, ctx: TaskContext) -> bool:
        videos = cls._videos(post)
        reason = cls._skip_reason(post, videos)
        if reason is not None:
            Metrics.counter(f"{_METRIC_PREFIX}.skipped.count").add(
                1, attributes={"reason": reason}
            )
            return False
        for video in videos:
            video.motion_reveal = True
        Metrics.counter(f"{_METRIC_PREFIX}.eligible.count").add(1)
        return True

    @classmethod
    def _videos(cls, post: Post) -> list[Video]:
        return special_video_candidates(post)

    @classmethod
    def _skip_reason(cls, post: Post, videos: list[Video]) -> str | None:
        if not post.user:
            return "no_user"
        if not videos:
            return "no_video"
        if (
            post.get_fav_count()
            < grox_config.media_hydration.deluxe_fav_count_threshold
        ):
            return "not_high_fav"
        if is_general_overlay_rollout_post(post.id):
            return "migrated_to_general_overlay"
        return None
