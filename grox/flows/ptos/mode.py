from enum import Enum

from grox.core.data_loaders.data_types import Post
from grox.core.lm.post import PostRenderer
from grox.flows.ptos import constants


class SafetyPtosMode(str, Enum):
    STANDARD = "standard"
    DELUXE = "deluxe"
    RECOVERY = "recovery"
    BACKFILL = "backfill"
    LIVE_CLUSTER_ANCHORS = "live_cluster_anchors"

    @classmethod
    def from_task_type(cls, task_type: str | None) -> "SafetyPtosMode":
        match task_type:
            case t if t in constants.DELUXE_TIER_TASK_TYPES:
                return cls.DELUXE
            case constants.SAFETY_PTOS_RECOVERY:
                return cls.RECOVERY
            case constants.SAFETY_PTOS_BACKFILL:
                return cls.BACKFILL
            case constants.SAFETY_PTOS_LIVE_CLUSTER_ANCHORS:
                return cls.LIVE_CLUSTER_ANCHORS
            case _:
                return cls.STANDARD

    @property
    def is_deluxe(self) -> bool:
        return self is SafetyPtosMode.DELUXE

    @property
    def graceful_classify_errors(self) -> bool:
        return self is not SafetyPtosMode.BACKFILL

    def triggers_high_fav_adult_recheck(
        self, task_type: str | None, post: Post
    ) -> bool:
        return (
            self.is_deluxe
            and (
                post.get_fav_count() >= constants.HIGH_FAV_THRESHOLD
                or task_type == constants.SAFETY_PTOS_GENERAL_OVERLAY_VIDEO
            )
            and PostRenderer.has_media(post)
        )
