import logging

from grox.core.tasks.task import Task, TaskWithPost, TaskResultCategory
from monitor.metrics import Metrics
from grox.core.schedules.types import TaskContext
from grox.flows.ptos.state import SafetyPostAnnotations, SafetyPtosState
from grox.core.data_loaders.data_types import Post
from grox.flows.ptos.classifier import SafetyPtosCategoryClassifier
from grox.flows.ptos.constants import (
    DELUXE_CATEGORY_REASONING_MIN_FAV,
    SAFETY_PTOS_DELUXE,
)
from grox.config.config import ModelName
from grox.flows.ptos.mode import SafetyPtosMode
from grox.flows.ptos.prior_nsfw import post_is_already_flagged_nsfw

logger = logging.getLogger(__name__)


class TaskSafetyPtosCategoryDetection(TaskWithPost):
    classifiers = {
        SafetyPtosMode.STANDARD: SafetyPtosCategoryClassifier(
            ModelName.GROK_4_MINI_CRITICAL_SAFETY,
            mode=SafetyPtosMode.STANDARD,
            use_gemma=True,
            use_reasoning=False,
        ),
        SafetyPtosMode.DELUXE: SafetyPtosCategoryClassifier(
            ModelName.GROK_4_1_FAST_HEDGEHOG_CRITICAL,
            mode=SafetyPtosMode.DELUXE,
            use_gemma=False,
            use_reasoning=True,
        ),
        SafetyPtosMode.RECOVERY: SafetyPtosCategoryClassifier(
            ModelName.GROK_4_1_FAST_HEDGEHOG,
            mode=SafetyPtosMode.RECOVERY,
            use_gemma=True,
            use_reasoning=False,
        ),
        SafetyPtosMode.BACKFILL: SafetyPtosCategoryClassifier(
            ModelName.GROK_X_ALGO_EXTRA,
            mode=SafetyPtosMode.BACKFILL,
            use_gemma=False,
            use_reasoning=False,
        ),
        SafetyPtosMode.LIVE_CLUSTER_ANCHORS: SafetyPtosCategoryClassifier(
            ModelName.GROK_4_MINI_CRITICAL_SAFETY,
            mode=SafetyPtosMode.LIVE_CLUSTER_ANCHORS,
            use_gemma=True,
            use_reasoning=False,
        ),
    }
    deluxe_low_fav_classifier = SafetyPtosCategoryClassifier(
        ModelName.GROK_4_1_FAST_HEDGEHOG_CRITICAL,
        mode=SafetyPtosMode.DELUXE,
        use_gemma=False,
        use_reasoning=False,
    )

    @classmethod
    async def _exec_with_post(cls, ctx: TaskContext, post: Post) -> None:
        mode = SafetyPtosMode.from_task_type(ctx.payload.task_type)
        low_fav = (
            ctx.payload.task_type == SAFETY_PTOS_DELUXE
            and post.get_fav_count() < DELUXE_CATEGORY_REASONING_MIN_FAV
        )
        active_classifier = (
            cls.deluxe_low_fav_classifier if low_fav else cls.classifiers[mode]
        )
        metric_prefix = (
            "task.safety_ptos_deluxe_category"
            if mode.is_deluxe
            else "task.safety_ptos_category"
        )
        mode_suffix = "" if mode == SafetyPtosMode.STANDARD else f" ({mode.value})"

        try:
            safety_annotations = await active_classifier.classify_post(post)
        except Exception as e:
            will_recheck = mode.triggers_high_fav_adult_recheck(
                ctx.payload.task_type, post
            ) and not await post_is_already_flagged_nsfw(ctx, post)
            Metrics.counter(f"{metric_prefix}.classify_error.count").add(
                1, attributes={"fallback": str(will_recheck).lower()}
            )
            if not will_recheck:
                raise
            logger.warning(
                f"Post {post.id}: category classification failed{mode_suffix}, continuing with empty violations for high-fav adult recheck: {e}"
            )
            ctx.state(SafetyPtosState).annotations = SafetyPostAnnotations(
                violatedPolicies=[]
            )
            return
        ctx.state(SafetyPtosState).annotations = safety_annotations

        safety_categories = safety_annotations.violatedPolicies or []
        violation_count = len(safety_categories)
        has_violations = violation_count > 0
        Metrics.counter(f"{metric_prefix}.classified.count").add(1)

        if has_violations:
            Metrics.counter(f"{metric_prefix}.has_violations.count").add(1)
            Metrics.counter(f"{metric_prefix}.violations.count").add(violation_count)

            violation_details = []
            for violation in safety_categories:
                Metrics.counter(f"{metric_prefix}.violations_by_category.count").add(
                    1, attributes={"category": violation.category.value}
                )
                violation_details.append(
                    f"{violation.category.value}({violation.score})"
                )

            logger.info(
                f"Post {post.id}: Found {violation_count} violations{mode_suffix} - Details: {', '.join(violation_details)}"
            )
        else:
            Metrics.counter(f"{metric_prefix}.no_violations.count").add(1)
            logger.info(f"Post {post.id}: No safety violations detected{mode_suffix}")

    @classmethod
    async def exec(cls, ctx: TaskContext) -> TaskResultCategory:
        return await Task.exec.__wrapped__(cls, ctx)
