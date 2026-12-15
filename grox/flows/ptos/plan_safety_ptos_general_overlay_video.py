from grox.core.plans.plan import Plan
from grox.core.registry import register
from grox.core.tasks.task_media import TaskMediaHydration
from grox.flows.ptos.task_general_overlay_video_screen import (
    TaskGeneralOverlayVideoScreen,
)
from grox.flows.ptos.task_rate_limit import TaskRateLimitSafetyPtosGeneralOverlayVideo
from grox.flows.ptos.task_safety_ptos_adult_content_cross_validation import (
    TaskSafetyPtosAdultContentCrossValidation,
)
from grox.flows.ptos.task_safety_ptos_category import TaskSafetyPtosCategoryDetection
from grox.flows.ptos.task_safety_ptos_general_overlay_video_filter import (
    TaskSafetyPtosGeneralOverlayVideoFilter,
)
from grox.flows.ptos.task_safety_ptos_policy import TaskSafetyPtosPolicyDetection
from grox.flows.ptos.task_safety_ptos_safemodel_sex_nudity import (
    TaskSafetyPtosSafemodelSexNudity,
)
from grox.flows.ptos.task_write_safety_post_annotations_result_sink import (
    TaskWriteSafetyPostAnnotationsResultSink,
)


@register
class PlanSafetyPtosGeneralOverlayVideo(Plan):
    KEY = "safety_ptos_general_overlay_video"

    TASKS = {
        "task_safety_ptos_general_overlay_video_filter": TaskSafetyPtosGeneralOverlayVideoFilter,
        "task_safety_ptos_annotation_rate_limit": TaskRateLimitSafetyPtosGeneralOverlayVideo,
        "task_media_hydration": TaskMediaHydration,
        "task_general_overlay_video_screen": TaskGeneralOverlayVideoScreen,
        "task_safety_ptos_category_detection": TaskSafetyPtosCategoryDetection,
        "task_safety_ptos_policy_detection": TaskSafetyPtosPolicyDetection,
        "task_safety_ptos_safemodel_sex_nudity": TaskSafetyPtosSafemodelSexNudity,
        "task_safety_ptos_adult_content_cross_validation": TaskSafetyPtosAdultContentCrossValidation,
        "task_write_safety_post_annotations_result_sink": TaskWriteSafetyPostAnnotationsResultSink,
    }

    TASK_DEPENDENCIES = {
        "task_safety_ptos_general_overlay_video_filter": {},
        "task_safety_ptos_annotation_rate_limit": {
            "task_safety_ptos_general_overlay_video_filter"
        },
        "task_media_hydration": {"task_safety_ptos_annotation_rate_limit"},
        "task_general_overlay_video_screen": {"task_media_hydration"},
        "task_safety_ptos_category_detection": {"task_general_overlay_video_screen"},
        "task_safety_ptos_policy_detection": {"task_safety_ptos_category_detection"},
        "task_safety_ptos_safemodel_sex_nudity": {"task_safety_ptos_policy_detection"},
        "task_safety_ptos_adult_content_cross_validation": {
            "task_safety_ptos_policy_detection",
            "task_safety_ptos_safemodel_sex_nudity",
        },
        "task_write_safety_post_annotations_result_sink": {
            "task_safety_ptos_adult_content_cross_validation"
        },
    }
