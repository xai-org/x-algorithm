import logging
from typing import override

from monitor.metrics import Metrics

from grox.config.config import grox_config
from grox.core.data_loaders.data_types import Post
from grox.core.schedules.types import TaskContext
from grox.core.tasks.task_filters import TaskFilterWithPost
from grox.flows.ptos.task_safety_ptos_special_video_filter import (
    is_general_overlay_rollout_post,
    special_video_candidates,
)

logger = logging.getLogger(__name__)

_METRIC_PREFIX = "task.safety_ptos_general_overlay_video_filter"


class TaskSafetyPtosGeneralOverlayVideoFilter(TaskFilterWithPost):
    @override
    @classmethod
    async def _eligible_with_post(cls, post: Post, ctx: TaskContext) -> bool:
        if not post.user:
            return cls._skip(post, "no_user")
        videos = special_video_candidates(post)
        if not videos:
            return cls._skip(post, "no_video")
        if (
            post.get_fav_count()
            < grox_config.media_hydration.deluxe_fav_count_threshold
        ):
            return cls._skip(post, "not_high_fav")
        if not is_general_overlay_rollout_post(post.id):
            return cls._skip(post, "sampled_out")

        for video in videos:
            video.general_overlay = True
        Metrics.counter(f"{_METRIC_PREFIX}.eligible.count").add(1)
        return True

    @classmethod
    def _skip(cls, post: Post, reason: str) -> bool:
        Metrics.counter(f"{_METRIC_PREFIX}.skipped.count").add(
            1, attributes={"reason": reason}
        )
        logger.info(f"Post {post.id}: skipped ({reason})")
        return False
