import logging

from grox.core.tasks.task import Task
from monitor.metrics import Metrics
from grox.core.schedules.types import TaskContext
from grox.flows.upa.state_post_safety import PostSafetyState
from grox.core.tasks.disable_rules import DisableTaskForNonProd
from strato_http.queries.apply_label_from_grox import (
    SafetyLabelType,
    StratoApplyLabelFromGrox,
)

logger = logging.getLogger(__name__)


class TaskApplyNegativeSentimentLabel(Task):
    DISABLE_RULES = [DisableTaskForNonProd]

    _strato_apply_label_from_grox = StratoApplyLabelFromGrox()

    @classmethod
    async def _exec(cls, ctx: TaskContext) -> None:
        post = ctx.payload.post
        result = ctx.state(PostSafetyState).result
        if not post or not result or not result.sentiment_analysis:
            return
        if not result.sentiment_analysis.is_negative_sentiment:
            return

        await cls._strato_apply_label_from_grox.apply(
            int(post.id), SafetyLabelType.NegativeSentiment
        )
        Metrics.counter("task.apply_negative_sentiment_label.applied.count").add(1)
        logger.info(
            f"applyLabelFromGrox applied {SafetyLabelType.NegativeSentiment.value} for post {post.id}"
        )
