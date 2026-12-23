# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 X.AI Corp.
from __future__ import annotations

import enum
import logging
import math
import threading
import time
import typing
from collections.abc import Callable
from typing import TYPE_CHECKING, Literal, NotRequired, TypedDict, TypeVar

import jax
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from google.protobuf.message import DecodeError
from numpy import typing as npt

from xai_proto import recsys_pb2
from xrex.data.recsys import (
    ad_side_ids as ad_side,
)
from xrex.data.recsys import (
    batch_gather_ops as _bg,
)
from xrex.data.recsys import (
    batch_gather_verify as _bg_verify,
)
from xrex.data.recsys import (
    history_id_lists,
    id_list_features,
    long_term_author_profile,
    reply_features,
)
from xrex.data.recsys import teacher_ad_table as teacher_ad
from xrex.data.recsys.ads_head_masking import build_trained_candidate_mask
from xrex.data.recsys.ads_late_window import (
    ADS_LATE_ENGAGEMENT_COUNTERPART_INDICES,
    EARLY_ACTIONS_COLUMN,
    LATE_WINDOW_STREAM_ID,
    apply_late_engagement_labels,
)
from xrex.data.recsys.ads_pixel_head_masking import build_head_eligible_mask
from xrex.data.recsys.array_allocator import ArrayAllocator
from xrex.data.recsys.constants import (
    APP_EVENT_SLOTS,
    APP_PURCHASE_EVENT_SLOT,
    CONVERSION_DELAY_COLUMNS,
    CONVERSION_DELAY_NONE,
    CONVERSION_KEEP_APP,
    CONVERSION_KEEP_WEB,
    SEARCH_TEACHER_LOGIT_COLUMNS,
    action_type_map,
    action_type_map_raw,
)
from xrex.data.recsys.entry_token import apply_entry_token
from xrex.data.recsys.feature_config import (
    ADS_COUNT_BUCKETS,
    ADS_COUNT_FAMILIES,
    ADS_COUNT_WINDOWS,
    ADS_CTR_BUCKETS,
    AUTHOR_NSFW_BIT,
    BOOL_FEATURES,
    CATEGORICAL_FEATURES,
    DPA_SID_CODEBOOK_SIZE,
    DPA_SID_LEVEL_NAMES,
    DPA_SID_NUM_LEVELS,
    FLOAT_FEATURES,
    INT64_FEATURES,
    NUM_ADS_COUNT_FEATURES,
    NUM_ADS_CTR_FEATURES,
    POST_NSFW_FIRST_BIT,
    POST_NSFW_NUM_BITS,
    SAMPLE_WEIGHT_SEQ_COLUMN,
    STALE_POST_14D_TTL_SEC,
    STALE_POST_30D_TTL_SEC,
    BoolFeature,
    CategoricalFeature,
    FloatFeature,
    Int64Feature,
    UserBoolFeature,
    UserCategoricalFeature,
    UserFloatFeature,
    UserInt64Feature,
)
from xrex.data.recsys.feature_config import (
    ADS_PRODUCT_KEY_HASH_BIAS as ADS_PRODUCT_KEY_HASH_BIAS,
)
from xrex.data.recsys.feature_config import (
    ADS_PRODUCT_KEY_HASH_BIAS_2 as ADS_PRODUCT_KEY_HASH_BIAS_2,
)
from xrex.data.recsys.feature_config import (
    ADS_PRODUCT_KEY_HASH_MODULUS as ADS_PRODUCT_KEY_HASH_MODULUS,
)
from xrex.data.recsys.feature_config import (
    ADS_PRODUCT_KEY_HASH_SCALE as ADS_PRODUCT_KEY_HASH_SCALE,
)
from xrex.data.recsys.feature_config import (
    ADS_PRODUCT_KEY_HASH_SCALE_2 as ADS_PRODUCT_KEY_HASH_SCALE_2,
)
from xrex.data.recsys.feature_config import (
    ADS_PRODUCT_KEY_TABLE_SIZE as ADS_PRODUCT_KEY_TABLE_SIZE,
)
from xrex.data.recsys.negative_word_match import (
    clear_author_match,
    clear_word_match,
    compute_author_match,
    compute_word_match,
)
from xrex.data.recsys.ranker_group_features import KEY as RANKER_GROUP_FEATURES_KEY
from xrex.data.recsys.ranker_group_features import RankerGroupFeatureReader
from xrex.data.recsys.teacher_distill import mask_bad_spans, read_teacher_slots
from xrex.data.user_debias_feed import history_stats_from_batch
from xrex.models.recsys_embedding import HashKeys, HashTable

if TYPE_CHECKING:
    from xrex.data.recsys.sequence_packing import (
        SequencePackedLayout,
    )

rank_logger = logging.getLogger("rank")
rank_logger.setLevel(logging.INFO)

DUMP_ALWAYS_KEEP_ACTION_INDICES: tuple[int, ...] = (
    16,
    17,
    23,
    25,
    39,
    89,
)


def dump_keep_sample_weights(
    actions: npt.NDArray[np.bool_],
    new_event_mask: npt.NDArray[np.bool_],
    rate_per_10000: int,
) -> npt.NDArray[np.float32]:
    if rate_per_10000 <= 0:
        raise ValueError(f"dump keep rate_per_10000 must be > 0, got {rate_per_10000}")
    vocab = actions.shape[-1]
    keep_idx = [i for i in DUMP_ALWAYS_KEEP_ACTION_INDICES if i < vocab]
    cand = new_event_mask.astype(np.bool_, copy=False)
    if keep_idx:
        rare = (actions[:, :, keep_idx] & cand[:, :, None]).any(axis=(1, 2))
    else:
        rare = np.zeros(actions.shape[0], dtype=np.bool_)
    no_cand = ~cand.any(axis=1)
    inv_q = np.float32(10000.0 / rate_per_10000)
    weights = np.where(rare | no_cand, np.float32(1.0), inv_q).astype(np.float32)
    return weights.reshape(-1, 1)


TWITTER_EPOCH_MS = 1288834974657

EXPLORATION_REACH_TARGET_FRACTION = 0.03
EXPLORATION_WINDOW_HOURS = 24.0
EXPLORATION_HALF_LIFE_HOURS = 8.0


def compute_post_unexplored_labels(
    follower_counts: npt.NDArray[np.float64],
    view_counts: npt.NDArray[np.float64],
    post_creation_ts_sec: np.ndarray,
    impression_ts_sec: np.ndarray,
    in_reply_to_post_ids: npt.NDArray[np.int64],
) -> npt.NDArray[np.bool_]:
    is_original = in_reply_to_post_ids == 0
    has_valid_ts = (impression_ts_sec > 0) & (post_creation_ts_sec > 0)
    age_hours = (
        impression_ts_sec.astype(np.float64) - post_creation_ts_sec.astype(np.float64)
    ) / 3600.0
    in_exploration_window = has_valid_ts & (age_hours <= EXPLORATION_WINDOW_HOURS)
    decay = np.log(2.0) / EXPLORATION_HALF_LIFE_HOURS
    saturation = 1.0 - np.exp(-decay * EXPLORATION_WINDOW_HOURS)
    clamped_age = np.clip(age_hours, 0.0, EXPLORATION_WINDOW_HOURS)
    exploration_view_target = (
        EXPLORATION_REACH_TARGET_FRACTION
        * follower_counts
        * (1.0 - np.exp(-decay * clamped_age))
        / saturation
    )
    under_explored = view_counts < exploration_view_target
    return is_original & in_exploration_window & under_explored


EMBEDDING_CONFIG = {
    "v1": ("embeddingV1Seq", 1536),
    "v3": ("embeddingV3Seq", 1024),
    "v5": ("embeddingV5Seq", 1024),
    "v6": ("embeddingV6Seq", 1024),
    "v8": ("embeddingV8Seq", 1024),
}

EmbeddingType = Literal["v1", "v3", "v5", "v6", "v8"]

HISTORY_URL_ID_COLUMN = "webConvUrlIdSeq"
HISTORY_RANKED_URL_ID_COLUMNS = ("webConvUrlIdRankedSeq", "webConvUrlId2Seq", "webConvUrlId3Seq")

EmbeddingLookupFn = Callable[
    [npt.NDArray[np.int64], npt.NDArray[np.bool_], npt.NDArray[np.float16]],
    None,
]


class CandidateNegativeFilter(enum.Enum):
    NONE = "none"


class CandidateNegativeMode(enum.Enum):
    FILTER = "filter"
    PARTITION = "partition"


def _apply_candidate_negative_filter(
    filter_type: CandidateNegativeFilter,
    actions: npt.NDArray[np.bool_],
    continuous_actions: npt.NDArray[np.float32],
) -> npt.NDArray[np.bool_]:
    del filter_type, continuous_actions
    return np.ones(actions.shape[0], dtype=np.bool_)


_LD_NON_QUALIFYING_ACTIONS = (
    "ClientTweetRecapDwelled",
    "ClientTweetRecapNotDwelled",
    "ClientTweetReport",
    "ClientTweetNotInterestedIn",
    "ClientTweetSeeFewer",
    "ClientTweetBlockAuthor",
    "ClientTweetMuteAuthor",
    "ClientTweetMuteConversation",
    "ClientTweetNotRelevant",
    "ServerTweetReport",
    "ServerProfileUnfollow",
    "ServerProfileBlock",
    "ServerTweetUnfav",
    "ServerTweetUnreply",
    "ServerTweetUnquote",
    "ServerTweetUnretweet",
    "ClientTweetUnfollowAuthor",
    "ClientTweetUnbookmark",
)
_LD_CLICK_ACTIONS = (
    "ClientTweetClick",
    "ClientQuotedTweetClick",
    "ClientTweetPhotoExpand",
    "ClientQuotedTweetPhotoExpand",
    "ServerTweetPostUnexplored",
)
_LD_DWELL_THRESHOLD_SECS = 10.0


def _drop_click_only_long_dwell(
    actions: npt.NDArray[np.bool_],
    continuous_actions: npt.NDArray[np.float32],
    candidate_mask: npt.NDArray[np.bool_],
) -> None:
    vocab = actions.shape[-1]
    qualifying = np.ones(vocab, dtype=np.bool_)
    excluded = [action_type_map[a] for a in _LD_NON_QUALIFYING_ACTIONS + _LD_CLICK_ACTIONS]
    qualifying[[i for i in excluded if i < vocab]] = False
    rows, cols = np.nonzero(candidate_mask)
    cand = actions[rows, cols]
    dwell_secs = continuous_actions[rows, cols, 1]
    keep = (
        cand[:, action_type_map["ClientTweetVideoQualityView"]]
        | cand[:, action_type_map["ClientQuotedTweetVideoQualityView"]]
        | ((dwell_secs >= _LD_DWELL_THRESHOLD_SECS) & (cand & qualifying).any(axis=-1))
    )
    ld = action_type_map["ClientTweetRecapDwelled"]
    actions[rows, cols, ld] = cand[:, ld] & keep


POST_CATEGORICAL_FEATURE_SIZE = 0 if len(CategoricalFeature) == 0 else max(CategoricalFeature) + 1
POST_BOOL_FEATURE_SIZE = 0 if len(BoolFeature) == 0 else max(BoolFeature) + 1
POST_FLOAT_FEATURE_SIZE = 0 if len(FloatFeature) == 0 else max(FloatFeature) + 1
POST_INT64_FEATURE_SIZE = 0 if len(Int64Feature) == 0 else max(Int64Feature) + 1

_INT32_MAX = 2**31 - 1
_ENGAGEMENT_COUNT_INT64_INDICES = (
    Int64Feature.favCountSeq.value,
    Int64Feature.replyCountSeq.value,
    Int64Feature.repostCountSeq.value,
    Int64Feature.quoteCountSeq.value,
    Int64Feature.viewCountSeq.value,
)
_NOTIFICATION_COUNT_INT64_INDICES = (
    Int64Feature.notInterestedCountSeq.value,
    Int64Feature.notificationSentCountSeq.value,
    Int64Feature.notificationOpenCountSeq.value,
    Int64Feature.notificationClickCountSeq.value,
    Int64Feature.notificationDismissCountSeq.value,
    Int64Feature.notificationSeeLessOftenCountSeq.value,
)

POST_CATEGORICAL_FEATURE_LIST = CATEGORICAL_FEATURES
POST_BOOL_FEATURE_LIST = BOOL_FEATURES
POST_FLOAT_FEATURE_LIST = FLOAT_FEATURES
POST_INT64_FEATURE_LIST = INT64_FEATURES

USER_CATEGORICAL_FEATURE_SIZE = (
    0 if len(UserCategoricalFeature) == 0 else max(UserCategoricalFeature) + 1
)
USER_BOOL_FEATURE_SIZE = 0 if len(UserBoolFeature) == 0 else max(UserBoolFeature) + 1
USER_FLOAT_FEATURE_SIZE = 0 if len(UserFloatFeature) == 0 else max(UserFloatFeature) + 1
USER_INT64_FEATURE_SIZE = 0 if len(UserInt64Feature) == 0 else max(UserInt64Feature) + 1


NUM_USER_INSTALLED_APPS = 64


class PostEmbeddingTable:
    post_ids: np.ndarray
    embeddings: np.ndarray
    dim: int

    def __init__(self, directory: str):
        self.post_ids = np.load(f"{directory}/post_ids.npy", mmap_mode="r")
        self.embeddings = np.load(f"{directory}/embeddings.npy", mmap_mode="r")
        self.dim = self.embeddings.shape[1]
        rank_logger.info(
            f"PostEmbeddingTable: loaded {len(self.post_ids):,} embeddings "
            f"(dim={self.dim}) from {directory}"
        )

    def lookup(
        self, query_ids: npt.NDArray[np.int64]
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.bool_]]:
        flat = query_ids.ravel()
        idx = np.searchsorted(self.post_ids, flat)
        idx = np.clip(idx, 0, len(self.post_ids) - 1)
        found = self.post_ids[idx] == flat
        result = np.zeros((len(flat), self.dim), dtype=np.float32)
        if found.any():
            result[found] = self.embeddings[idx[found]]
        return result.reshape(*query_ids.shape, self.dim), found.reshape(query_ids.shape)


_T = TypeVar("_T", bound=np.generic)


def _list_values(col: pa.Array) -> pa.Array:
    if pa.types.is_fixed_size_list(col.type):
        list_size = col.type.list_size
        return col.values.slice(col.offset * list_size, len(col) * list_size)
    return col.values


def _nested_list_values(col: pa.Array) -> pa.Array:
    while (
        pa.types.is_fixed_size_list(col.type)
        or pa.types.is_list(col.type)
        or pa.types.is_large_list(col.type)
    ):
        if pa.types.is_fixed_size_list(col.type):
            col = _list_values(col)
        else:
            col = col.flatten()
    return col


def _col_view(
    rb: pa.RecordBatch,
    col: str,
    batch_size: int,
    t: type[_T],
    fill: float = 0,
) -> npt.NDArray[_T]:
    values = _list_values(rb.column(col))
    if values.null_count:
        values = values.fill_null(False if pa.types.is_boolean(values.type) else fill)
    arr = values.to_numpy(zero_copy_only=False).reshape(batch_size, -1)
    if arr.dtype != t:
        arr = arr.astype(t)
    return typing.cast(npt.NDArray[_T], arr)


def _col(
    rb: pa.RecordBatch,
    col: str,
    batch_size: int,
    t: type[_T],
    fill: float = 0,
    *,
    alloc: ArrayAllocator,
) -> npt.NDArray[_T]:
    values = _list_values(rb.column(col))
    if values.null_count:
        values = values.fill_null(False if pa.types.is_boolean(values.type) else fill)
    arr = alloc.copy(values.to_numpy(zero_copy_only=False).reshape(batch_size, -1), t)
    return typing.cast(npt.NDArray[_T], arr)


def _col_null_filled(
    rb: pa.RecordBatch,
    col: str,
    batch_size: int,
    t: type[_T],
) -> npt.NDArray[_T]:
    values = _list_values(rb.column(col))
    if values.null_count:
        values = values.fill_null(0)
    arr = values.to_numpy(zero_copy_only=False).reshape(batch_size, -1).astype(t)
    return typing.cast(npt.NDArray[_T], arr)


def _bool_col_as_categorical(
    rb: pa.RecordBatch, col: str, batch_size: int
) -> npt.NDArray[np.int16]:
    values = _list_values(rb.column(col))
    valid = values.is_valid().to_numpy(zero_copy_only=False)
    filled = values.fill_null(False).to_numpy(zero_copy_only=False).astype(np.int16)
    arr = np.where(valid, filled + 1, 0).astype(np.int16).reshape(batch_size, -1)
    return typing.cast(npt.NDArray[np.int16], arr)


def _read_embedding_seq(
    col: pa.Array, batch_size: int, num_slots: int, dim: int, alloc: ArrayAllocator
) -> npt.NDArray[np.float32]:
    values = _nested_list_values(col).fill_null(0.0).to_numpy(zero_copy_only=False)
    out = alloc.copy(values.reshape(batch_size, num_slots, dim), np.float32)
    if pa.types.is_fixed_size_list(col.type):
        out[~col.is_valid().to_numpy(zero_copy_only=False)] = 0.0
        slots = _list_values(col)
        if pa.types.is_fixed_size_list(slots.type):
            out.reshape(batch_size * num_slots, dim)[
                ~slots.is_valid().to_numpy(zero_copy_only=False)
            ] = 0.0
    return out


def _nullable_i64_col(
    rb: pa.RecordBatch, col: str, batch_size: int, alloc: ArrayAllocator
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.bool_]]:
    column = rb.column(col)
    if not pa.types.is_fixed_size_list(column.type):
        raise ValueError(f"{col} must be a FixedSizeList<int64>, got {column.type}")
    values = _list_values(column)
    valid = alloc.copy(
        values.is_valid().to_numpy(zero_copy_only=False).reshape(batch_size, -1), np.bool_
    )
    valid &= column.is_valid().to_numpy(zero_copy_only=False)[:, None]
    ids = alloc.copy(
        values.fill_null(0).to_numpy(zero_copy_only=False).reshape(batch_size, -1), np.int64
    )
    return ids, valid


class PostSeq(TypedDict):
    impr_ts: npt.NDArray[np.int32] | None
    actions: npt.NDArray[np.bool_] | None
    post_hashes: npt.NDArray[np.int32]
    auth_hashes: npt.NDArray[np.int32]
    ip_hashes: npt.NDArray[np.int32]
    post_ids: npt.NDArray[np.int64] | None
    product_surface: npt.NDArray[np.int32]
    client_app_id: npt.NDArray[np.int32]
    is_broadcast: NotRequired[npt.NDArray[np.bool_]]
    continuous_actions: npt.NDArray[np.float32]
    promoted_ids: npt.NDArray[np.int64] | None
    line_item_objective: npt.NDArray[np.int16] | None
    trained_candidate_mask: NotRequired[npt.NDArray[np.bool_] | None]
    sample_weight: NotRequired[npt.NDArray[np.float32] | None]
    head_eligible_mask: NotRequired[npt.NDArray[np.bool_] | None]
    value_label_valid: NotRequired[npt.NDArray[np.bool_]]
    value_baseline_mean_usd: NotRequired[npt.NDArray[np.float32]]
    conversion_delay_ms: NotRequired[npt.NDArray[np.int32]]
    teacher_probs: NotRequired[npt.NDArray[np.float32]]
    search_teacher_logits: NotRequired[npt.NDArray[np.float32]]
    candidate_set_key: NotRequired[npt.NDArray[np.bool_]]
    app_conv_event_values_usd: NotRequired[npt.NDArray[np.float32]]
    aux_value_content_view_ratio: NotRequired[npt.NDArray[np.float32]]
    aux_value_content_view_valid: NotRequired[npt.NDArray[np.bool_]]
    aux_value_content_view_baseline_mean_usd: NotRequired[npt.NDArray[np.float32]]
    aux_value_add_to_cart_ratio: NotRequired[npt.NDArray[np.float32]]
    aux_value_add_to_cart_valid: NotRequired[npt.NDArray[np.bool_]]
    aux_value_add_to_cart_baseline_mean_usd: NotRequired[npt.NDArray[np.float32]]
    safety_label_mask: npt.NDArray[np.int64] | None
    embedding: npt.NDArray[np.float32] | npt.NDArray[np.float16] | jax.Array | None
    search_query_embeddings: npt.NDArray[np.float32] | None
    categorical_features: npt.NDArray[np.int16]
    int64_features: npt.NDArray[np.int64]
    float_features: npt.NDArray[np.float32]
    bool_features: npt.NDArray[np.bool_]
    post_creation_ts_sec: npt.NDArray[np.int32]
    post_sids: npt.NDArray[np.uint16] | None
    ads_count_buckets: NotRequired[npt.NDArray[np.uint8]]
    ads_ctr_buckets: NotRequired[npt.NDArray[np.uint8]]
    ad_side_ids: NotRequired[npt.NDArray[np.int32]]
    teacher_ad_emb: NotRequired[npt.NDArray[np.int8]]
    teacher_ad_src: NotRequired[npt.NDArray[np.int8]]
    ranker_group_features: NotRequired[npt.NDArray[np.float32]]
    rl_served_slot: NotRequired[npt.NDArray[np.int32]]
    rl_weighted_score: NotRequired[npt.NDArray[np.float32]]
    rl_final_score: NotRequired[npt.NDArray[np.float32]]
    rl_rerank_prob: NotRequired[npt.NDArray[np.float32]]
    rl_decode_prob: NotRequired[npt.NDArray[np.float32]]
    rl_impressed: NotRequired[npt.NDArray[np.bool_]]
    feed_position_rank: NotRequired[npt.NDArray[np.int32]]
    entry_role: NotRequired[npt.NDArray[np.int8]]
    entry_watch_label: NotRequired[npt.NDArray[np.float32]]


FEED_POSITION_COLUMN = "tweetPositionSeq"


def _read_feed_position(
    record_batch: pa.RecordBatch, shape: tuple[int, ...], alloc: ArrayAllocator
) -> np.ndarray:
    if FEED_POSITION_COLUMN not in record_batch.schema.names:
        return alloc.full(shape, -1, dtype=np.int32)
    position = _col(record_batch, FEED_POSITION_COLUMN, shape[0], np.int32, -1, alloc=alloc)
    null_rows = ~record_batch.column(FEED_POSITION_COLUMN).is_valid().to_numpy(zero_copy_only=False)
    position[null_rows] = -1
    return position


def feed_position_rank(raw: np.ndarray) -> np.ndarray:
    unknown = np.iinfo(np.int32).max
    smallest = np.where(raw > 0, raw, unknown).min(axis=1, keepdims=True)
    top = (raw == 0) & ((smallest == 1) | (smallest == 2))
    p = np.where(raw > 0, raw + 1, np.where(top, 1, unknown)).astype(np.int32)
    order = np.argsort(p, axis=1, kind="stable")
    sorted_p = np.take_along_axis(p, order, axis=1)
    new_value = np.ones(sorted_p.shape, dtype=np.bool_)
    new_value[:, 1:] = sorted_p[:, 1:] != sorted_p[:, :-1]
    dense = np.cumsum(new_value & (sorted_p != unknown), axis=1, dtype=np.int32)
    rank = np.empty_like(dense)
    np.put_along_axis(rank, order, dense, axis=1)
    rank[p == unknown] = 0
    return rank


def _extend_feed_position_rank(post_seq: PostSeq, num_slots: int) -> dict[str, np.ndarray]:
    rank = post_seq.get("feed_position_rank")
    if rank is None:
        return {}
    widened = np.zeros((rank.shape[0], num_slots), dtype=np.int32)
    widened[:, : rank.shape[1]] = rank
    return {"feed_position_rank": widened}


PAGE_RECORD_COLUMNS: dict[str, tuple[str, type, float]] = {
    "rl_served_slot": ("servedSlotSeq", np.int32, -1),
    "rl_weighted_score": ("weightedScoreSeq", np.float32, 0.0),
    "rl_final_score": ("finalScoreSeq", np.float32, 0.0),
    "rl_rerank_prob": ("rewardRerankSlotProbSeq", np.float32, 0.0),
    "rl_decode_prob": ("pageDecodeSlotProbSeq", np.float32, 0.0),
}


class CandidateDropCounts:
    def __init__(self) -> None:
        self._lock: threading.Lock = threading.Lock()
        self._totals: tuple[int, int] = (0, 0)

    def __reduce__(self):
        return CandidateDropCounts, ()

    def add(self, candidates: int, dropped: int) -> None:
        with self._lock:
            self._totals = (self._totals[0] + candidates, self._totals[1] + dropped)

    @property
    def totals(self) -> tuple[int, int]:
        return self._totals


class CandidateTruncationCounts:
    def __init__(self) -> None:
        self._lock: threading.Lock = threading.Lock()
        self._truncated_rows: int = 0
        self._truncated_candidates: int = 0
        self._warned: bool = False

    def __reduce__(self):
        return CandidateTruncationCounts, ()

    def add(self, truncated_rows: int, truncated_candidates: int, max_candidates: int) -> None:
        with self._lock:
            self._truncated_rows += truncated_rows
            self._truncated_candidates += truncated_candidates
            if self._warned or not truncated_candidates:
                return
            self._warned = True
        rank_logger.warning(
            "Candidate truncation: max_candidates=%d truncated_candidates=%d truncated_rows=%d "
            "in this batch; warned once, later truncations are only counted",
            max_candidates,
            truncated_candidates,
            truncated_rows,
        )

    @property
    def totals(self) -> tuple[int, int]:
        with self._lock:
            return self._truncated_rows, self._truncated_candidates


def empty_page_record_arrays(batch_size: int, seq_len: int) -> dict[str, np.ndarray]:
    arrays = {
        key: np.full((batch_size, seq_len), fill, dtype=dtype)
        for key, (_, dtype, fill) in PAGE_RECORD_COLUMNS.items()
    }
    arrays["rl_impressed"] = np.zeros((batch_size, seq_len), dtype=np.bool_)
    return arrays


def empty_feature_arrays(
    batch_size: int,
    seq_len: int,
    post_int64_size: int = POST_INT64_FEATURE_SIZE,
) -> dict[str, np.ndarray]:
    return {
        "categorical_features": np.zeros(
            (batch_size, seq_len, POST_CATEGORICAL_FEATURE_SIZE), dtype=np.int16
        ),
        "bool_features": np.zeros((batch_size, seq_len, POST_BOOL_FEATURE_SIZE), dtype=np.bool_),
        "float_features": np.zeros(
            (batch_size, seq_len, POST_FLOAT_FEATURE_SIZE), dtype=np.float32
        ),
        "int64_features": np.zeros((batch_size, seq_len, post_int64_size), dtype=np.int64),
    }


def empty_user_feature_arrays(
    batch_size: int, user_int64_size: int = USER_INT64_FEATURE_SIZE
) -> dict[str, typing.Any]:
    return {
        "user_categorical_features": np.zeros(
            (batch_size, USER_CATEGORICAL_FEATURE_SIZE), dtype=np.int16
        ),
        "user_bool_features": np.zeros((batch_size, USER_BOOL_FEATURE_SIZE), dtype=np.bool_),
        "user_float_features": np.zeros((batch_size, USER_FLOAT_FEATURE_SIZE), dtype=np.float32),
        "user_int64_features": np.zeros((batch_size, user_int64_size), dtype=np.int64),
    }


def _extract_user_features(
    record_batch: pa.RecordBatch,
    batch_size: int,
) -> dict[str, typing.Any]:
    user_categorical = np.zeros((batch_size, USER_CATEGORICAL_FEATURE_SIZE), dtype=np.int16)
    user_bool = np.zeros((batch_size, USER_BOOL_FEATURE_SIZE), dtype=np.bool_)
    user_float = np.zeros((batch_size, USER_FLOAT_FEATURE_SIZE), dtype=np.float32)
    user_int64 = np.zeros((batch_size, USER_INT64_FEATURE_SIZE), dtype=np.int64)

    schema_names = record_batch.schema.names

    for feat in UserCategoricalFeature:
        if feat.name in schema_names:
            user_categorical[:, feat.value] = (
                record_batch.column(feat.name).to_numpy(zero_copy_only=False).astype(np.int16)
            )

    for feat in UserBoolFeature:
        if feat.name in schema_names:
            user_bool[:, feat.value] = (
                record_batch.column(feat.name).to_numpy(zero_copy_only=False).astype(np.bool_)
            )

    for feat in UserFloatFeature:
        if feat.name in schema_names:
            user_float[:, feat.value] = (
                record_batch.column(feat.name).to_numpy(zero_copy_only=False).astype(np.float32)
            )

    for feat in UserInt64Feature:
        if feat.name in schema_names:
            user_int64[:, feat.value] = (
                record_batch.column(feat.name).to_numpy(zero_copy_only=False).astype(np.int64)
            )

    return {
        "user_categorical_features": user_categorical,
        "user_bool_features": user_bool,
        "user_float_features": user_float,
        "user_int64_features": user_int64,
    }


class RecsysFeaturesBatch(TypedDict):
    user_hashes: np.ndarray
    user_ip_hashes: np.ndarray
    history_seq: PostSeq
    candidate_seq: PostSeq
    user_categorical_features: npt.NDArray[np.int16]
    user_bool_features: npt.NDArray[np.bool_]
    user_float_features: npt.NDArray[np.float32]
    user_int64_features: npt.NDArray[np.int64]
    user_installed_apps_multihot: npt.NDArray[np.bool_]
    num_positive_candidates: npt.NDArray[np.int32] | None
    sample_weights: NotRequired[npt.NDArray[np.float32] | None]
    sample_source: NotRequired[npt.NDArray[np.int8] | None]
    candidate_positions: NotRequired[npt.NDArray[np.int32] | None]
    user_id_list_hashes: NotRequired[npt.NDArray[np.int32]]
    user_id_list_mask: NotRequired[npt.NDArray[np.bool_]]
    user_long_term_author_hashes: NotRequired[npt.NDArray[np.int32]]
    user_long_term_author_mask: NotRequired[npt.NDArray[np.bool_]]
    user_long_term_author_post_counts: NotRequired[npt.NDArray[np.int32]]
    user_long_term_author_strong_counts: NotRequired[npt.NDArray[np.int32]]
    user_long_term_author_age_sec: NotRequired[npt.NDArray[np.int32]]
    user_long_term_author_in_window: NotRequired[npt.NDArray[np.bool_]]
    user_long_term_author_dwell_post_counts: NotRequired[npt.NDArray[np.int32]]
    user_long_term_author_avg_dwell_ms: NotRequired[npt.NDArray[np.int32]]
    user_history_stats: NotRequired[npt.NDArray[np.float32]]
    packing_layout: NotRequired[SequencePackedLayout | None]
    dwell_cread_power: NotRequired[npt.NDArray[np.float32] | None]
    dwell_cread_scale: NotRequired[npt.NDArray[np.float32] | None]
    immersive_dwell_cread_power: NotRequired[npt.NDArray[np.float32] | None]
    immersive_dwell_cread_scale: NotRequired[npt.NDArray[np.float32] | None]
    video_continuation_cread_power: NotRequired[npt.NDArray[np.float32] | None]
    video_continuation_cread_scale: NotRequired[npt.NDArray[np.float32] | None]
    profile_visit_cread_power: NotRequired[npt.NDArray[np.float32] | None]
    profile_visit_cread_scale: NotRequired[npt.NDArray[np.float32] | None]


LEXICAL_TEXT_COLUMN = "lexicalTextSeq"
LEXICAL_QUERY_COLUMN = "lexicalQuerySeq"
LEXICAL_AUTHOR_COLUMN = "lexicalAuthorSeq"
LEXICAL_AUTHOR_NAME_COLUMN = "lexicalAuthorNameSeq"
UNSERVED_CANDIDATE_COLUMN = "unservedCandidateSeq"
TEACHER_TARGET_KEYS = ("teacher_probs", "search_teacher_logits")

AUX_VALUE_EVENTS: dict[str, str] = {"content_view": "ContentView", "add_to_cart": "AddToCart"}


def aux_value_label_keys(event: str) -> tuple[str, str, str]:
    if event not in AUX_VALUE_EVENTS:
        raise ValueError(f"unknown auxiliary value event {event!r}; known: {[*AUX_VALUE_EVENTS]}")
    return (
        f"aux_value_{event}_ratio",
        f"aux_value_{event}_valid",
        f"aux_value_{event}_baseline_mean_usd",
    )


def _aux_value_label_columns(event: str) -> tuple[str, str, str]:
    camel = AUX_VALUE_EVENTS[event]
    return (
        f"auxValue{camel}RatioSeq",
        f"auxValue{camel}ValidSeq",
        f"auxValue{camel}BaselineMeanUsdSeq",
    )


VALUE_LINE_ITEM_OPERAND = "line_item_id"
VALUE_LINE_ITEM_KEY = "value_line_item_id"

APP_PURCHASE_VALUE_OPERAND = "app_purchase"
APP_PURCHASE_VALUE_KEYS = (
    "app_purchase_value_ratio",
    "app_purchase_value_valid",
    "app_purchase_value_baseline_mean_usd",
)
APP_EVENT_VALUE_COLUMNS = ("appEventValuesUsd", "appEventValueMeansUsd")
VALUE_BASELINE_CONTEXT_COLUMN = "valueBaselineContextSeq"
MAX_BASELINE_CONTEXT_BYTES = 128

HISTORY_APP_VALUES_OPERAND = "history_app_values"
HISTORY_APP_VALUES_KEY = "app_conv_event_values_usd"
HISTORY_APP_VALUES_COLUMN = "appConvEventValuesUsdSeq"


def value_label_columns(
    aux_value_events: tuple[str, ...] = (),
) -> tuple[tuple[str, str, type], ...]:
    events = tuple(
        e
        for e in aux_value_events
        if e
        not in (VALUE_LINE_ITEM_OPERAND, APP_PURCHASE_VALUE_OPERAND, HISTORY_APP_VALUES_OPERAND)
    )
    return (
        ("value_label_valid", "valueLabelValidSeq", np.bool_),
        ("value_baseline_mean_usd", "valueBaselineMeanUsdSeq", np.float32),
        *(
            (key, column, dtype)
            for event in events
            for key, column, dtype in zip(
                aux_value_label_keys(event),
                _aux_value_label_columns(event),
                (np.float32, np.bool_, np.float32),
                strict=True,
            )
        ),
        *(
            ((VALUE_LINE_ITEM_KEY, "lineItemIdSeq", np.int32),)
            if VALUE_LINE_ITEM_OPERAND in aux_value_events
            else ()
        ),
    )


def value_label_dtypes(aux_value_events: tuple[str, ...] = ()) -> dict[str, type]:
    dtypes = {key: dtype for key, _, dtype in value_label_columns(aux_value_events)}
    if APP_PURCHASE_VALUE_OPERAND in aux_value_events:
        dtypes.update(zip(APP_PURCHASE_VALUE_KEYS, (np.float32, np.bool_, np.float32), strict=True))
    return dtypes


VALUE_LABEL_COLUMNS = value_label_columns((*AUX_VALUE_EVENTS, VALUE_LINE_ITEM_OPERAND))
VALUE_LABEL_DTYPES = value_label_dtypes(
    (*AUX_VALUE_EVENTS, VALUE_LINE_ITEM_OPERAND, APP_PURCHASE_VALUE_OPERAND)
)


def _check_app_event_column(col: pa.Array, column: str, seq_len: int) -> None:
    if not (
        pa.types.is_fixed_size_list(col.type)
        and col.type.list_size == seq_len
        and pa.types.is_fixed_size_list(col.type.value_type)
        and col.type.value_type.list_size == APP_EVENT_SLOTS
        and pa.types.is_floating(col.type.value_type.value_type)
    ):
        raise ValueError(
            f"{column} must be FixedSizeList<FixedSizeList<float>[{APP_EVENT_SLOTS}]>[{seq_len}], "
            f"got {col.type}"
        )


def _app_purchase_slot(
    record_batch: pa.RecordBatch, column: str, shape: tuple[int, int]
) -> np.ndarray:
    if column not in record_batch.schema.names:
        return np.zeros(shape, dtype=np.float32)
    col = record_batch.column(column)
    _check_app_event_column(col, column, shape[1])
    slots = _nested_list_values(col).fill_null(0.0).to_numpy(zero_copy_only=False)
    values = slots.reshape(*shape, APP_EVENT_SLOTS)[..., APP_PURCHASE_EVENT_SLOT].astype(np.float32)
    values[col.is_null().to_numpy(zero_copy_only=False)] = 0
    return values


def _decode_app_purchase_baseline_mean(
    encoded: bytes | bytearray | memoryview,
    expected_impression_id: int,
    baseline_msg: recsys_pb2.PurchaseValueBaseline,
) -> float:
    if expected_impression_id <= 0 or not encoded or len(encoded) > MAX_BASELINE_CONTEXT_BYTES:
        return 0.0
    baseline_msg.Clear()
    try:
        baseline_msg.ParseFromString(encoded)
    except DecodeError:
        return 0.0
    if (
        baseline_msg.impression_id != expected_impression_id
        or baseline_msg.advertiser_account_id <= 0
    ):
        return 0.0
    mean_usd = float(baseline_msg.mean_app_purchase_usd_28d)
    return mean_usd if (math.isfinite(mean_usd) and mean_usd > 0.0) else 0.0


def _fill_app_purchase_mean_from_baseline_context(
    record_batch: pa.RecordBatch,
    shape: tuple[int, int],
    existing_mean: np.ndarray,
    has_purchase: np.ndarray,
    promoted_ids: np.ndarray,
) -> np.ndarray:
    if VALUE_BASELINE_CONTEXT_COLUMN not in record_batch.schema.names:
        return existing_mean
    col = record_batch.column(VALUE_BASELINE_CONTEXT_COLUMN)
    num_rows, seq_len = shape
    if not (
        pa.types.is_fixed_size_list(col.type)
        and col.type.list_size == seq_len
        and (
            pa.types.is_binary(col.type.value_type) or pa.types.is_large_binary(col.type.value_type)
        )
    ):
        raise ValueError(
            f"{VALUE_BASELINE_CONTEXT_COLUMN} must be FixedSizeList<binary>[{seq_len}], "
            f"got {col.type}"
        )
    if col.null_count == len(col) or num_rows == 0 or seq_len == 0:
        return existing_mean
    flat_values = col.values.slice(col.offset * seq_len, num_rows * seq_len)
    if flat_values.null_count == len(flat_values):
        return existing_mean
    expected_ids = promoted_ids.reshape(shape)
    row_valid = ~col.is_null().to_numpy(zero_copy_only=False)
    cell_valid = (~flat_values.is_null().to_numpy(zero_copy_only=False)).reshape(shape)
    need_decode = (
        row_valid[:, None]
        & cell_valid
        & (existing_mean <= 0.0)
        & (~has_purchase)
        & (expected_ids > 0)
    )
    flat_indices = np.flatnonzero(need_decode)
    if flat_indices.size == 0:
        return existing_mean
    raw_cells = flat_values.take(pa.array(flat_indices, type=pa.int64())).to_pylist()
    expected_flat = expected_ids.reshape(-1)[flat_indices]
    filled_flat = existing_mean.reshape(-1).copy()
    baseline_msg = recsys_pb2.PurchaseValueBaseline()
    for idx, raw, expected_id in zip(flat_indices, raw_cells, expected_flat, strict=True):
        if raw is not None:
            decoded = _decode_app_purchase_baseline_mean(raw, int(expected_id), baseline_msg)
            if decoded > 0.0:
                filled_flat[idx] = decoded
    return filled_flat.reshape(shape)


def empty_history_app_values(
    batch_size: int, history_seq_len: int, aux_value_events: tuple[str, ...]
) -> dict[str, np.ndarray]:
    if HISTORY_APP_VALUES_OPERAND not in aux_value_events:
        return {}
    shape = (batch_size, history_seq_len, APP_EVENT_SLOTS)
    return {HISTORY_APP_VALUES_KEY: np.zeros(shape, dtype=np.float32)}


def _read_app_event_slots(
    record_batch: pa.RecordBatch, column: str, shape: tuple[int, int]
) -> np.ndarray:
    values = np.zeros((*shape, APP_EVENT_SLOTS), dtype=np.float32)
    if column not in record_batch.schema.names:
        return values
    col = record_batch.column(column)
    _check_app_event_column(col, column, shape[1])
    slots = _nested_list_values(col).fill_null(0.0).to_numpy(zero_copy_only=False)
    values[...] = slots.reshape(*shape, APP_EVENT_SLOTS)
    values[col.is_null().to_numpy(zero_copy_only=False)] = 0
    return values


def _read_value_labels(
    record_batch: pa.RecordBatch,
    shape: tuple[int, int],
    aux_value_events: tuple[str, ...] = (),
    promoted_ids: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    columns = value_label_columns(aux_value_events)
    labels: dict[str, np.ndarray] = {key: np.zeros(shape, dtype=dtype) for key, _, dtype in columns}
    for key, column, dtype in columns:
        if column not in record_batch.schema.names:
            continue
        is_bool = dtype is np.bool_
        is_int = dtype is np.int32
        arrow_type = pa.bool_() if is_bool else pa.int64() if is_int else pa.float32()
        col = record_batch.column(column)
        if col.type != pa.list_(arrow_type, shape[1]):
            raise ValueError(f"{column} must have type {pa.list_(arrow_type, shape[1])}")
        values = col.values.slice(col.offset * shape[1], shape[0] * shape[1])
        values = values.fill_null(False if is_bool else 0 if is_int else 0.0)
        values = values.to_numpy(zero_copy_only=False).reshape(shape)
        labels[key] = (values & 0x7FFFFFFF if is_int else values).astype(dtype)
        labels[key][col.is_null().to_numpy(zero_copy_only=False)] = 0
    if APP_PURCHASE_VALUE_OPERAND in aux_value_events:
        usd, dlp_mean = (
            _app_purchase_slot(record_batch, c, shape) for c in APP_EVENT_VALUE_COLUMNS
        )
        valid = (usd > 0) & (dlp_mean > 0)
        ratio = np.divide(usd, dlp_mean, out=np.zeros(shape, dtype=np.float32), where=valid)
        mean = (
            _fill_app_purchase_mean_from_baseline_context(
                record_batch, shape, dlp_mean, usd > 0, promoted_ids
            )
            if promoted_ids is not None
            else dlp_mean
        )
        labels.update(zip(APP_PURCHASE_VALUE_KEYS, (ratio, valid, mean), strict=True))
    return labels


def _read_conversion_delays(record_batch: pa.RecordBatch, shape: tuple[int, int]) -> np.ndarray:
    rows, seq_len = shape
    out = np.full((rows, seq_len, len(CONVERSION_DELAY_COLUMNS)), CONVERSION_DELAY_NONE, np.int32)
    for k, column in enumerate(CONVERSION_DELAY_COLUMNS):
        if column not in record_batch.schema.names:
            continue
        col = record_batch.column(column)
        if col.type != pa.list_(pa.int64(), seq_len):
            raise ValueError(f"{column} must have type {pa.list_(pa.int64(), seq_len)}")
        values = col.values.slice(col.offset * seq_len, rows * seq_len)
        values = values.fill_null(CONVERSION_DELAY_NONE)
        delays = values.to_numpy(zero_copy_only=False).reshape(shape)
        out[:, :, k] = np.clip(delays, CONVERSION_DELAY_NONE, _INT32_MAX)
        out[col.is_null().to_numpy(zero_copy_only=False), :, k] = CONVERSION_DELAY_NONE
    return out


def empty_conversion_delays(batch_size: int, candidate_seq_len: int) -> np.ndarray:
    return np.full(
        (batch_size, candidate_seq_len, len(CONVERSION_DELAY_COLUMNS)),
        CONVERSION_DELAY_NONE,
        np.int32,
    )


def empty_history_url_embedding(
    batch_size: int,
    history_seq_len: int,
    history_url_embedding_dim: int,
    history_url_page_slots: int = 1,
) -> npt.NDArray[np.float16] | None:
    if history_url_embedding_dim <= 0:
        return None
    return np.zeros(
        (batch_size, history_seq_len, history_url_page_slots * history_url_embedding_dim),
        np.float16,
    )


def _extend_conversion_delays(post_seq: PostSeq, shape: tuple[int, int]) -> np.ndarray:
    out = empty_conversion_delays(*shape)
    values = post_seq.get("conversion_delay_ms")
    if isinstance(values, np.ndarray):
        out[:, : values.shape[1]] = values
    return out


def _scatter_candidate_slots(
    slots: np.ndarray, candidate_mask: np.ndarray, fill: float = 0
) -> np.ndarray:
    rank = np.cumsum(candidate_mask, axis=1) - 1
    keep = candidate_mask & (rank < slots.shape[1])
    trailing = (1,) * (slots.ndim - 2)
    index = np.clip(rank, 0, slots.shape[1] - 1).reshape(*rank.shape, *trailing)
    gathered = np.take_along_axis(slots, index, axis=1)
    return np.where(keep.reshape(index.shape), gathered, np.asarray(fill, dtype=slots.dtype))


def _read_string_slots(
    record_batch: pa.RecordBatch, column: str, candidate_mask: np.ndarray
) -> np.ndarray | None:
    if column not in record_batch.schema.names:
        return None
    col = record_batch.column(column)
    width = col.type.list_size
    values = col.values.slice(col.offset * width, candidate_mask.shape[0] * width)
    slots = np.asarray(values.to_numpy(zero_copy_only=False), dtype=object)
    return _scatter_candidate_slots(slots.reshape(candidate_mask.shape[0], width), candidate_mask)


def _post_nsfw_labels(safety_label_mask: np.ndarray) -> npt.NDArray[np.int16]:
    labels = (safety_label_mask >> POST_NSFW_FIRST_BIT) & ((1 << POST_NSFW_NUM_BITS) - 1)
    return labels.astype(np.int16)


def _is_reply(record_batch: pa.RecordBatch, shape: tuple[int, int]) -> npt.NDArray[np.int16]:
    if "inReplyToPostIdSeq" not in record_batch.schema.names:
        return np.zeros(shape, dtype=np.int16)
    in_reply_to = _col_null_filled(record_batch, "inReplyToPostIdSeq", shape[0], np.int64)
    return (in_reply_to != 0).astype(np.int16)


def _read_teacher_probs(
    record_batch: pa.RecordBatch,
    teacher: str,
    actions: tuple[int, ...],
    candidate_mask: np.ndarray,
    impressed_ms: np.ndarray,
    bad_spans_ms: tuple[tuple[int, int], ...],
) -> np.ndarray:
    slots = read_teacher_slots(record_batch, teacher, actions)
    if slots is None:
        return np.full((*candidate_mask.shape, len(actions)), np.nan, dtype=np.float32)
    probs = _scatter_candidate_slots(slots, candidate_mask, fill=np.nan)
    return mask_bad_spans(probs, impressed_ms, bad_spans_ms)


def _read_unserved(
    record_batch: pa.RecordBatch, candidate_mask: np.ndarray, *, alloc: ArrayAllocator
) -> npt.NDArray[np.bool_]:
    if UNSERVED_CANDIDATE_COLUMN not in record_batch.schema.names:
        return np.zeros(candidate_mask.shape, dtype=np.bool_)
    unserved = _col(
        record_batch, UNSERVED_CANDIDATE_COLUMN, candidate_mask.shape[0], np.bool_, alloc=alloc
    )
    return unserved & candidate_mask


def _read_search_teacher_logits(
    record_batch: pa.RecordBatch, shape: tuple[int, int], *, alloc: ArrayAllocator
) -> npt.NDArray[np.float32]:
    logits = np.full((*shape, len(SEARCH_TEACHER_LOGIT_COLUMNS)), np.nan, dtype=np.float32)
    for head, column in enumerate(SEARCH_TEACHER_LOGIT_COLUMNS):
        if column not in record_batch.schema.names:
            continue
        values = _col(record_batch, column, shape[0], np.float32, np.nan, alloc=alloc)
        values[~record_batch.column(column).is_valid().to_numpy(zero_copy_only=False)] = np.nan
        logits[:, :, head] = values
    return logits


def _candidate_set_key(post_hashes: np.ndarray, unserved: np.ndarray) -> npt.NDArray[np.bool_]:
    unserved_keep_rate = np.random.uniform(size=(unserved.shape[0], 1))
    kept_unserved = np.random.uniform(size=unserved.shape) < unserved_keep_rate
    return (post_hashes[:, :, 0] != 0) & (~unserved | kept_unserved)


def _extend_candidate_set_key(post_seq: PostSeq, shape: tuple[int, int]) -> dict[str, np.ndarray]:
    if (key := post_seq.get("candidate_set_key")) is None:
        return {}
    widened = np.zeros(shape, dtype=np.bool_)
    widened[:, : key.shape[1]] = key
    return {"candidate_set_key": widened}


def _extend_distill_targets(post_seq: PostSeq, shape: tuple[int, int]) -> dict[str, np.ndarray]:
    targets: dict[str, np.ndarray] = {}
    for key in TEACHER_TARGET_KEYS:
        if (values := post_seq.get(key)) is None:
            continue
        targets[key] = np.full((*shape, values.shape[-1]), np.nan, dtype=np.float32)
        targets[key][:, : values.shape[1]] = values
    return targets


def _extend_value_labels(post_seq: PostSeq, shape: tuple[int, int]) -> dict[str, np.ndarray]:
    labels: dict[str, np.ndarray] = {}
    for key, dtype in VALUE_LABEL_DTYPES.items():
        values = post_seq.get(key)
        if values is None and key not in value_label_dtypes():
            continue
        labels[key] = np.zeros(shape, dtype=dtype)
        if isinstance(values, np.ndarray):
            labels[key][:, : values.shape[1]] = values
    return labels


def _extend_head_eligible_mask(post_seq: PostSeq, num_slots: int) -> dict[str, np.ndarray]:
    mask = post_seq.get("head_eligible_mask")
    if mask is None:
        return {}
    widened = np.ones((mask.shape[0], num_slots, mask.shape[-1]), dtype=np.bool_)
    widened[:, : mask.shape[1]] = mask
    return {"head_eligible_mask": widened}


def _extend_page_record_fields(post_seq: PostSeq, shape: tuple[int, int]) -> dict[str, np.ndarray]:
    if "rl_served_slot" not in post_seq:
        return {}
    fields = empty_page_record_arrays(*shape)
    for key, values in fields.items():
        values[:, : post_seq[key].shape[1]] = post_seq[key]
    return fields


def _attach_dpa_sid_levels(
    record_batch: pa.RecordBatch,
    batch_size: int,
    seq_len: int,
    raw_int64_columns: tuple[dict[str, npt.NDArray], ...],
) -> None:
    if "dpaSidCodesSeq" not in record_batch.schema.names:
        return
    col = record_batch.column("dpaSidCodesSeq")
    inner = getattr(col.type, "value_type", None)
    if not (
        pa.types.is_fixed_size_list(col.type)
        and inner is not None
        and pa.types.is_fixed_size_list(inner)
        and pa.types.is_integer(inner.value_type)
        and inner.list_size == DPA_SID_NUM_LEVELS
        and col.type.list_size == seq_len
        and len(col) == batch_size
    ):
        raise ValueError(
            f"dpaSidCodesSeq must have shape ({batch_size}, {seq_len}, "
            f"{DPA_SID_NUM_LEVELS}) with integer codes, got {col.type}"
        )
    levels = _list_values(col)
    values = _list_values(levels)
    shape = (batch_size, seq_len, DPA_SID_NUM_LEVELS)
    codes = values.fill_null(0).to_numpy(zero_copy_only=False).reshape(shape)
    valid = values.is_valid().to_numpy(zero_copy_only=False).reshape(shape) & (codes >= 0)
    stored = np.clip(codes, 0, DPA_SID_CODEBOOK_SIZE - 1).astype(np.int64) + 1
    stored = np.where(valid, stored, 0)
    stored[levels.is_null().to_numpy(zero_copy_only=False).reshape(batch_size, seq_len)] = 0
    stored[col.is_null().to_numpy(zero_copy_only=False)] = 0
    for level, name in enumerate(DPA_SID_LEVEL_NAMES):
        for raw in raw_int64_columns:
            raw[name] = stored[:, :, level]


_CATEGORICAL_FEATURE_ITEMS: tuple[tuple[str, int], ...] = tuple(
    (f.name, int(f.value)) for f in CategoricalFeature
)
_BOOL_FEATURE_ITEMS: tuple[tuple[str, int], ...] = tuple(
    (f.name, int(f.value)) for f in BoolFeature
)
_FLOAT_FEATURE_ITEMS: tuple[tuple[str, int], ...] = tuple(
    (f.name, int(f.value)) for f in FloatFeature
)
_INT64_FEATURE_ITEMS: tuple[tuple[str, int], ...] = tuple(
    (f.name, int(f.value)) for f in Int64Feature
)


def _extract_feature_columns(
    record_batch: pa.RecordBatch,
    feature_list: list[str],
    batch_size: int,
    dtype: type[np.generic],
    *,
    alloc: ArrayAllocator | None = None,
) -> dict[str, npt.NDArray]:
    del alloc
    schema_names = set(record_batch.schema.names)
    out: dict[str, npt.NDArray] = {}
    for col_name in feature_list:
        if col_name in schema_names:
            out[col_name] = _col_view(record_batch, col_name, batch_size, dtype)
    return out


BatchGatherMode = _bg_verify.BatchGatherMode
VALID_BATCH_GATHER_MODES = _bg_verify.VALID_BATCH_GATHER_MODES
take_batch_gather_verify_mismatches = _bg_verify.take_batch_gather_verify_mismatches


def _validate_from_record_batch_args(
    *,
    num_negatives_per_example: int,
    num_global_negatives_per_example: int,
    candidate_negative_filter: CandidateNegativeFilter | None,
    page_records: bool,
    dump_keep_rate_per_10000: int | None,
    read_ads_engagement_counts: bool,
    read_ads_ctr_features: bool,
    per_candidate_sample_weight: bool,
    read_ad_side_ids: bool,
    drop_unimpressed_candidates: bool,
    teacher_ad_emb_dim: int,
    teacher_ad_emb_hist: bool,
    teacher_ad_emb_hist_exact: bool,
    teacher_ad_emb_cand: bool,
    ranker_group_reader: RankerGroupFeatureReader | None,
) -> None:
    has_negatives = bool(num_negatives_per_example or num_global_negatives_per_example)
    if teacher_ad_emb_dim and not (
        teacher_ad_emb_hist or teacher_ad_emb_cand or teacher_ad_emb_hist_exact
    ):
        raise ValueError(
            "teacher_ad_emb_dim needs teacher_ad_emb_hist or teacher_ad_emb_cand, or "
            "teacher_ad_emb_hist_exact"
        )
    if teacher_ad_emb_dim and teacher_ad_emb_cand and has_negatives:
        raise ValueError(
            "teacher_ad_emb_cand fills real candidate slots only; negatives are unsupported"
        )
    if drop_unimpressed_candidates and page_records:
        raise ValueError(
            "drop_unimpressed_candidates removes the backfilled slots page RL reads; page_records "
            "already keeps them out of the heads' losses"
        )
    if drop_unimpressed_candidates and (read_ads_engagement_counts or read_ads_ctr_features):
        raise ValueError(
            "drop_unimpressed_candidates shifts candidate slots; read_ads_engagement_counts and "
            "read_ads_ctr_features fill slot j from raw candidate j"
        )
    if read_ads_engagement_counts and has_negatives:
        raise ValueError(
            "read_ads_engagement_counts aligns count slots with candidates; negatives are unsupported"
        )
    if read_ads_ctr_features and has_negatives:
        raise ValueError(
            "read_ads_ctr_features aligns CTR slots with candidates; negatives are unsupported"
        )
    if ranker_group_reader is not None and (
        has_negatives
        or (
            candidate_negative_filter is not None
            and candidate_negative_filter != CandidateNegativeFilter.NONE
        )
    ):
        raise ValueError(
            "ranker_group_reader fills the impressed candidate slots in record order; negatives "
            "and candidate_negative_filter are unsupported"
        )
    if read_ad_side_ids and has_negatives:
        raise ValueError(
            "read_ad_side_ids fills real candidate slots only; negatives are unsupported"
        )
    if per_candidate_sample_weight and dump_keep_rate_per_10000 is not None:
        raise ValueError(
            "per_candidate_sample_weight does not combine with dump_keep_rate_per_10000"
        )


def _build_candidate_gather_plan(
    raw_cand_mask: npt.NDArray[np.bool_],
    impressed_candidates: npt.NDArray[np.bool_] | None,
    max_candidate_post_action_pairs: int,
    candidate_negative_filter: CandidateNegativeFilter | None,
    candidate_negative_mode: CandidateNegativeMode,
    action_reader: _bg.ActionBitmapReader,
    continuous_actions: npt.NDArray[np.float32],
) -> tuple[_bg.GatherPlan, npt.NDArray[np.intp], npt.NDArray[np.int32], int, int, bool]:
    batch_size = raw_cand_mask.shape[0]
    num_positive_per_user = np.full(batch_size, max_candidate_post_action_pairs, dtype=np.int32)
    has_neg_filter = (
        candidate_negative_filter is not None
        and candidate_negative_filter != CandidateNegativeFilter.NONE
    )
    if not has_neg_filter:
        effective_cand_mask = (
            raw_cand_mask & impressed_candidates
            if impressed_candidates is not None
            else raw_cand_mask
        )
        cand_plan, truncated_rows, truncated_candidates = _bg.build_candidate_plan_simple(
            effective_cand_mask, max_candidate_post_action_pairs
        )
        cand_offsets = (
            np.argmax(raw_cand_mask, axis=1)
            if raw_cand_mask.shape[1] > 0
            else np.zeros(batch_size, dtype=np.intp)
        )
        return (
            cand_plan,
            cand_offsets,
            num_positive_per_user,
            truncated_rows,
            truncated_candidates,
            False,
        )

    assert candidate_negative_filter is not None
    truncated_rows = 0
    truncated_candidates = 0
    cand_src_idx = np.zeros((batch_size, max_candidate_post_action_pairs), dtype=np.intp)
    cand_valid = np.zeros((batch_size, max_candidate_post_action_pairs), dtype=np.bool_)
    cand_offsets = np.zeros(batch_size, dtype=np.intp)
    dense_actions = action_reader.dense()
    for user_idx in range(batch_size):
        all_candidate_indices = np.where(raw_cand_mask[user_idx])[0]
        cand_offsets[user_idx] = all_candidate_indices[0] if len(all_candidate_indices) > 0 else 0
        if impressed_candidates is not None:
            all_candidate_indices = all_candidate_indices[
                impressed_candidates[user_idx, all_candidate_indices]
            ]
        if len(all_candidate_indices) > 0:
            is_positive = _apply_candidate_negative_filter(
                candidate_negative_filter,
                dense_actions[user_idx, all_candidate_indices, :],
                continuous_actions[user_idx, all_candidate_indices, :],
            )
            pos_indices = all_candidate_indices[is_positive]
            neg_indices = all_candidate_indices[~is_positive]
            user_candidate_indices = (
                pos_indices
                if candidate_negative_mode == CandidateNegativeMode.FILTER
                else np.concatenate([pos_indices, neg_indices])
            )
            num_positive_per_user[user_idx] = min(len(pos_indices), max_candidate_post_action_pairs)
        else:
            user_candidate_indices = all_candidate_indices
        num_candidates = min(len(user_candidate_indices), max_candidate_post_action_pairs)
        if len(user_candidate_indices) > num_candidates:
            truncated_rows += 1
            truncated_candidates += len(user_candidate_indices) - num_candidates
        if num_candidates > 0:
            cand_src_idx[user_idx, :num_candidates] = user_candidate_indices[:num_candidates]
            cand_valid[user_idx, :num_candidates] = True
    all_valid = bool(cand_valid.all())
    cand_plan = _bg.GatherPlan(
        None,
        cand_src_idx,
        cand_valid,
        all_valid,
        np.arange(batch_size, dtype=np.intp)[:, None],
        _bg.compute_max_src_idx(None, cand_src_idx, cand_valid, all_valid),
    )
    return (
        cand_plan,
        cand_offsets,
        num_positive_per_user,
        truncated_rows,
        truncated_candidates,
        True,
    )


def _apply_stale_post_candidate_zeroing(
    candidate_impr_ts: npt.NDArray[np.int32],
    candidate_post_creation_ts_sec: npt.NDArray[np.int32],
    cand_int64_features: npt.NDArray[np.int64],
    cand_bool_features: npt.NDArray[np.bool_],
    *,
    stale_post_30d: bool,
) -> None:
    ttl_sec = np.int64(STALE_POST_30D_TTL_SEC if stale_post_30d else STALE_POST_14D_TTL_SEC)
    original_age_sec = candidate_impr_ts.astype(np.int64) - candidate_post_creation_ts_sec.astype(
        np.int64
    )
    stale_post_14d = (
        (candidate_impr_ts > 0)
        & (candidate_post_creation_ts_sec > 0)
        & (original_age_sec > ttl_sec)
    )
    for ec_idx in _ENGAGEMENT_COUNT_INT64_INDICES:
        cand_int64_features[:, :, ec_idx] = np.where(
            stale_post_14d, 0, cand_int64_features[:, :, ec_idx]
        )
    if cand_bool_features.shape[2] > BoolFeature.isStalePost14d.value:
        cand_bool_features[:, :, BoolFeature.isStalePost14d.value] = stale_post_14d


def _extract_user_latest_ip_ids(
    candidate_ip_ids: npt.NDArray[np.int64],
    history_ip_ids: npt.NDArray[np.int64],
    batch_size: int,
) -> npt.NDArray[np.int64]:
    row_arange = np.arange(batch_size, dtype=np.intp)
    if candidate_ip_ids.shape[1] > 0:
        cand_nz = candidate_ip_ids != 0
        has_cand_ip = cand_nz.any(axis=1)
        cand_last_col = candidate_ip_ids.shape[1] - 1 - np.argmax(cand_nz[:, ::-1], axis=1)
        cand_ip = candidate_ip_ids[row_arange, cand_last_col]
    else:
        has_cand_ip = np.zeros(batch_size, dtype=np.bool_)
        cand_ip = np.zeros(batch_size, dtype=np.int64)
    if history_ip_ids.shape[1] > 0:
        hist_nz = history_ip_ids != 0
        has_hist_ip = hist_nz.any(axis=1)
        hist_last_col = history_ip_ids.shape[1] - 1 - np.argmax(hist_nz[:, ::-1], axis=1)
        hist_ip = history_ip_ids[row_arange, hist_last_col]
    else:
        has_hist_ip = np.zeros(batch_size, dtype=np.bool_)
        hist_ip = np.zeros(batch_size, dtype=np.int64)
    return np.where(has_cand_ip, cand_ip, np.where(has_hist_ip, hist_ip, 0))


def _history_arrays(
    actions: np.ndarray,
    author_ids: np.ndarray,
    tweet_ids: np.ndarray,
    promoted_ids: np.ndarray,
    impressed_ms: np.ndarray,
    served_ms: np.ndarray | None,
    continuous_actions: np.ndarray,
    padding_mask: np.ndarray,
    new_event_mask: np.ndarray,
) -> history_id_lists.HistoryArrays:
    history_mask = padding_mask & ~new_event_mask
    return history_id_lists.HistoryArrays(
        actions=actions,
        author_ids=author_ids,
        tweet_ids=tweet_ids,
        promoted_ids=promoted_ids,
        impressed_ms=impressed_ms,
        request_ms=history_id_lists.request_time_ms(
            impressed_ms, served_ms, padding_mask & new_event_mask, history_mask
        ),
        history_mask=history_mask,
        dwell_secs=continuous_actions[:, :, history_id_lists.DWELL_TIME_SLOT],
    )


_zeroed_history_ads_warned = False


def _warn_once_on_zeroed_history_ads(arrays: history_id_lists.HistoryArrays) -> None:
    global _zeroed_history_ads_warned
    if _zeroed_history_ads_warned:
        return
    if history_id_lists.promoted_history_share(arrays) == 0.0:
        _zeroed_history_ads_warned = True
        rank_logger.warning(
            "history id lists: no history event in this batch has a promoted id (records "
            "written before the joiner kept the history ad flag, xai PR 1007310); promoted-only "
            "lists read empty and organic lists include the ads on such records"
        )


ADS_COUNT_COLUMNS: tuple[str, ...] = tuple(
    f"{level}{family}Count{window}Seq"
    for level in ("ads", "userAdvertiser")
    for family in ADS_COUNT_FAMILIES
    for window in ADS_COUNT_WINDOWS
)
USER_ADS_COUNT_COLUMNS: tuple[str, ...] = tuple(
    f"userAds{family}Count{window}" for family in ADS_COUNT_FAMILIES for window in ADS_COUNT_WINDOWS
)
assert len(ADS_COUNT_COLUMNS) + len(USER_ADS_COUNT_COLUMNS) == NUM_ADS_COUNT_FEATURES

ADS_CTR_COUNT_PAIRS: tuple[tuple[str, str], ...] = tuple(
    (f"{level}ClickCount{window}Seq", f"{level}ViewCount{window}Seq")
    for level in ("ads", "userAdvertiser", "userAd")
    for window in ADS_COUNT_WINDOWS
)
assert len(ADS_CTR_COUNT_PAIRS) == NUM_ADS_CTR_FEATURES


def ads_count_bucket(counts: npt.ArrayLike) -> npt.NDArray[np.uint8]:
    x = np.asarray(counts, dtype=np.float64)
    out = np.zeros(x.shape, dtype=np.uint8)
    nz = x > 0
    out[nz] = np.minimum(np.floor(np.log2(x[nz])) + 1, ADS_COUNT_BUCKETS - 1).astype(np.uint8)
    return out


def ads_ctr_bucket(clicks: npt.ArrayLike, views: npt.ArrayLike) -> npt.NDArray[np.uint8]:
    c = np.asarray(clicks, dtype=np.int64)
    v = np.asarray(views, dtype=np.int64)
    out = np.zeros(np.broadcast_shapes(c.shape, v.shape), dtype=np.uint8)
    has_views = v > 0
    out[has_views & (c <= 0)] = 1
    pos = has_views & (c > 0)
    if np.any(pos):
        bps = np.maximum(c[pos] * 10_000 // v[pos], 1)
        out[pos] = np.minimum(2 + np.floor(np.log2(bps)), ADS_CTR_BUCKETS - 1).astype(np.uint8)
    return out


def read_ads_ctr_buckets(
    record_batch: pa.RecordBatch, batch_size: int, num_slots: int
) -> npt.NDArray[np.uint8]:
    out = np.zeros((batch_size, num_slots, NUM_ADS_CTR_FEATURES), dtype=np.uint8)
    names = set(record_batch.schema.names)
    zeros = np.zeros((batch_size, num_slots), dtype=np.int64)

    def _seq(col: str) -> npt.NDArray[np.int64] | None:
        if col not in names:
            return None
        values = _list_values(record_batch.column(col)).fill_null(0)
        values = values.to_numpy(zero_copy_only=False).reshape(batch_size, -1)
        width = min(values.shape[1], num_slots)
        padded = zeros.copy()
        padded[:, :width] = values[:, :width]
        return padded

    for j, (click_col, view_col) in enumerate(ADS_CTR_COUNT_PAIRS):
        views = _seq(view_col)
        if views is None:
            continue
        clicks = _seq(click_col)
        out[:, :, j] = ads_ctr_bucket(zeros if clicks is None else clicks, views)
    return out


def read_ad_side_seq(
    record_batch: pa.RecordBatch,
    batch_size: int,
    alloc: ArrayAllocator,
    fields: tuple[str, ...],
    *,
    line_item_objective: np.ndarray,
    impression_timestamps_ms: np.ndarray,
) -> np.ndarray:
    names = set(record_batch.schema.names)
    needed = [c for f in fields for c in ad_side.AD_SIDE_FIELD_COLUMNS[f]]
    cols = {"lineItemObjectiveSeq": line_item_objective}
    zeros = np.broadcast_to(np.int64(0), impression_timestamps_ms.shape)
    for column in needed:
        if column not in cols:
            cols[column] = (
                _col(record_batch, column, batch_size, np.int64, alloc=alloc)
                if column in names
                else zeros
            )
    return ad_side.ad_side_ids(fields, cols, impressed_time_ms=impression_timestamps_ms)


def read_ads_count_buckets(
    record_batch: pa.RecordBatch, batch_size: int, num_slots: int
) -> npt.NDArray[np.uint8]:
    out = np.zeros((batch_size, num_slots, NUM_ADS_COUNT_FEATURES), dtype=np.uint8)
    names = set(record_batch.schema.names)
    for j, col in enumerate(ADS_COUNT_COLUMNS):
        if col in names:
            values = _list_values(record_batch.column(col)).fill_null(0)
            values = values.to_numpy(zero_copy_only=False).reshape(batch_size, -1)
            width = min(values.shape[1], num_slots)
            out[:, :width, j] = ads_count_bucket(values[:, :width])
    for j, col in enumerate(USER_ADS_COUNT_COLUMNS):
        if col in names:
            values = record_batch.column(col).fill_null(0).to_numpy(zero_copy_only=False)
            out[:, :, len(ADS_COUNT_COLUMNS) + j] = ads_count_bucket(values)[:, None]
    return out


@_bg_verify.with_batch_gather_mode
def from_record_batch(
    record_batch: pa.RecordBatch,
    max_history_post_action_pairs: int,
    max_candidate_post_action_pairs: int,
    num_negatives_per_example: int,
    output_vocab_size: int,
    num_continuous_actions: int,
    hash_table: HashTable,
    include_candidate_post_ids: bool = False,
    num_global_negatives_per_example: int = 0,
    global_post_ids: np.ndarray | None = None,
    global_author_ids: np.ndarray | None = None,
    max_candidates_for_embeddings: int = 64,
    embedding_type: EmbeddingType | None = None,
    offline_embedding_table: PostEmbeddingTable | None = None,
    filter_candidates_require_embedding: bool = False,
    search_query_embedding_dim: int = 0,
    candidate_negative_filter: CandidateNegativeFilter | None = None,
    candidate_negative_mode: CandidateNegativeMode = CandidateNegativeMode.FILTER,
    global_post_sids: np.ndarray | None = None,
    sid_num_levels: int = 0,
    compute_post_unexplored_label: bool = False,
    ld_label_exclude_clicks: bool = False,
    zero_stale_post_14d_candidate_counts: bool = False,
    stale_post_30d: bool = False,
    search_negative_clear_word_match: bool = False,
    reply_parent_mode: bool = False,
    ads_head_masking: bool = False,
    ads_pixel_head_masking: bool = False,
    ads_late_window_heads: bool = False,
    page_records: bool = False,
    id_list_specs: typing.Sequence[id_list_features.IdListFeatureSpec] | None = None,
    history_url_embedding_dim: int = 0,
    history_url_embedding_fn: EmbeddingLookupFn | None = None,
    candidate_embedding_fn: EmbeddingLookupFn | None = None,
    dump_keep_rate_per_10000: int | None = None,
    read_ads_engagement_counts: bool = False,
    read_ads_ctr_features: bool = False,
    per_candidate_sample_weight: bool = False,
    user_history_stats_dim: int = 0,
    *,
    alloc: ArrayAllocator,
    aux_value_events: tuple[str, ...] = (),
    read_ad_side_ids: bool = False,
    ad_side_fields: tuple[str, ...] = ad_side.AD_SIDE_DEFAULT_FIELDS,
    long_term_author_profile_size: int = 0,
    history_url_id_columns: tuple[str, ...] = (HISTORY_URL_ID_COLUMN,),
    history_url_page_slots: int = 1,
    distill_teacher: str = "",
    distill_actions: tuple[int, ...] = (),
    distill_bad_spans_ms: tuple[tuple[int, int], ...] = (),
    drop_unimpressed_candidates: bool = False,
    drop_counts: CandidateDropCounts | None = None,
    truncation_counts: CandidateTruncationCounts | None = None,
    search_distill: bool = False,
    candidate_set_attention: bool = False,
    teacher_ad_emb_dim: int = 0,
    teacher_ad_emb_hist: bool = False,
    teacher_ad_emb_hist_exact: bool = False,
    teacher_ad_emb_cand: bool = False,
    teacher_ad_table: teacher_ad.TeacherAdTable | teacher_ad.TeacherAdChain | None = None,
    teacher_ad_table_lag_ms: int = teacher_ad.DEFAULT_LAG_MS,
    ranker_group_reader: RankerGroupFeatureReader | None = None,
    read_feed_position: bool = False,
    entry_token: bool = False,
    entry_token_initial_only: bool = True,
    entry_token_dropout: float = 0.0,
    batch_gather_mode: BatchGatherMode | None = None,
    verify_batch_gather_batches: int = 0,
) -> RecsysFeaturesBatch:
    _validate_from_record_batch_args(
        num_negatives_per_example=num_negatives_per_example,
        num_global_negatives_per_example=num_global_negatives_per_example,
        candidate_negative_filter=candidate_negative_filter,
        page_records=page_records,
        dump_keep_rate_per_10000=dump_keep_rate_per_10000,
        read_ads_engagement_counts=read_ads_engagement_counts,
        read_ads_ctr_features=read_ads_ctr_features,
        per_candidate_sample_weight=per_candidate_sample_weight,
        read_ad_side_ids=read_ad_side_ids,
        drop_unimpressed_candidates=drop_unimpressed_candidates,
        teacher_ad_emb_dim=teacher_ad_emb_dim,
        teacher_ad_emb_hist=teacher_ad_emb_hist,
        teacher_ad_emb_hist_exact=teacher_ad_emb_hist_exact,
        teacher_ad_emb_cand=teacher_ad_emb_cand,
        ranker_group_reader=ranker_group_reader,
    )
    start = time.time()
    batch_size = record_batch.num_rows

    user_ids = record_batch.column("userId").to_numpy(zero_copy_only=False)
    tweet_ids = _col_view(record_batch, "tweetIdSeq", batch_size, np.int64)
    author_ids = _col_view(record_batch, "authorIdSeq", batch_size, np.int64)
    impression_timestamps_ms = _col_view(record_batch, "impressedTimeMsSeq", batch_size, np.int64)
    page_record = np.zeros(batch_size, dtype=np.bool_)
    page_columns: dict[str, np.ndarray] = {}
    if page_records:
        page_record = (
            record_batch.column("validPageRecord")
            .fill_null(False)
            .to_numpy(zero_copy_only=False)
            .astype(np.bool_)
        )
        page_columns = {
            key: _col_view(record_batch, column, batch_size, dtype, fill)
            for key, (column, dtype, fill) in PAGE_RECORD_COLUMNS.items()
        }
        page_columns["rl_served_slot"] = np.where(
            page_record[:, None], page_columns["rl_served_slot"], np.int32(-1)
        )
        page_columns["rl_impressed"] = impression_timestamps_ms > 0
    product_surface = _col_view(record_batch, "productSurfaceSeq", batch_size, np.int32)
    new_event_mask = _col_view(record_batch, "newEventMask", batch_size, np.bool_)
    padding_mask = _col_view(record_batch, "paddingMask", batch_size, np.bool_)
    impressed_candidates: npt.NDArray[np.bool_] | None = None
    if drop_unimpressed_candidates:
        impressed_candidates = impression_timestamps_ms > 0
        if drop_counts is not None:
            candidate_rows = new_event_mask & padding_mask
            drop_counts.add(
                int(candidate_rows.sum()), int((candidate_rows & ~impressed_candidates).sum())
            )
    promoted_ids = _col_view(record_batch, "promotedIdSeq", batch_size, np.int64)
    if per_candidate_sample_weight and SAMPLE_WEIGHT_SEQ_COLUMN in record_batch.schema.names:
        sample_weight_seq = _col(
            record_batch, SAMPLE_WEIGHT_SEQ_COLUMN, batch_size, np.float32, alloc=alloc
        )
        null_rows = ~record_batch.column(SAMPLE_WEIGHT_SEQ_COLUMN).is_valid().to_numpy(
            zero_copy_only=False
        )
        sample_weight_seq[null_rows] = np.nan
    else:
        sample_weight_seq = None
    if "lineItemObjectiveSeq" in record_batch.schema.names:
        line_item_objective = _col_view(record_batch, "lineItemObjectiveSeq", batch_size, np.int16)
    else:
        line_item_objective = np.zeros(promoted_ids.shape, dtype=np.int16)
    if "safetyLabelMaskSeq" in record_batch.schema.names:
        safety_label_mask = _col_view(record_batch, "safetyLabelMaskSeq", batch_size, np.int64)
    else:
        safety_label_mask = np.zeros(promoted_ids.shape, dtype=np.int64)

    reply_cand_int64_cols: dict[int, np.ndarray] = {}
    reply_cand_categorical_cols: dict[int, np.ndarray] = {}
    candidate_positions: np.ndarray | None = None
    post_int64_size = POST_INT64_FEATURE_SIZE
    if reply_parent_mode:
        post_int64_size = reply_features.REPLY_POST_INT64_FEATURE_SIZE
        reply_cand_int64_cols, reply_cand_categorical_cols = reply_features.read_candidate_columns(
            record_batch, batch_size
        )
        if "tweetPositionSeq" in record_batch.schema.names:
            candidate_positions = _col(
                record_batch, "tweetPositionSeq", batch_size, np.int32, alloc=alloc
            )

    action_col = record_batch.column("actionNameMultiHotSeqSeq")
    assert action_col.type.value_type.list_size == output_vocab_size, (
        f"output_vocab_size ({output_vocab_size}) != record_batch action vocab size ({action_col.type.value_type.list_size})"
    )
    raw_seq_len = tweet_ids.shape[1]
    action_reader = _bg.ActionBitmapReader(
        _nested_list_values(action_col),
        batch_size,
        raw_seq_len,
        output_vocab_size,
        alloc,
        _bg.get_rust_batch_gather(),
    )

    if "continuousActionValuesSeqSeq" in record_batch.schema.names:
        continuous_values_col = record_batch.column("continuousActionValuesSeqSeq")
        flat_values = _nested_list_values(continuous_values_col).to_numpy(zero_copy_only=False)
        assert continuous_values_col.type.value_type.list_size == num_continuous_actions, (
            f"num_continuous_actions ({num_continuous_actions}) != record_batch continuous action size ({continuous_values_col.type.value_type.list_size})"
        )
        cont_view = flat_values.reshape(batch_size, -1, num_continuous_actions)
        if ld_label_exclude_clicks:
            continuous_actions = alloc.copy(cont_view, np.float32)
        elif cont_view.dtype == np.float32:
            continuous_actions = cont_view
        else:
            continuous_actions = cont_view.astype(np.float32)
    else:
        seq_len = raw_seq_len
        continuous_actions = np.zeros(
            (batch_size, seq_len, num_continuous_actions), dtype=np.float32
        )

    if ld_label_exclude_clicks:
        _drop_click_only_long_dwell(
            action_reader.dense(mutate=True), continuous_actions, new_event_mask
        )

    value_labels = _read_value_labels(
        record_batch, (batch_size, raw_seq_len), aux_value_events, promoted_ids=promoted_ids
    )
    history_app_values: dict[str, np.ndarray] = {}
    app_event_values: np.ndarray | None = None
    if HISTORY_APP_VALUES_OPERAND in aux_value_events:
        history_app_values[HISTORY_APP_VALUES_KEY] = alloc.zeros(
            (batch_size, max_history_post_action_pairs, APP_EVENT_SLOTS), dtype=np.float32
        )
        app_event_values = _read_app_event_slots(
            record_batch, HISTORY_APP_VALUES_COLUMN, (batch_size, raw_seq_len)
        )
    ad_side_seq = (
        read_ad_side_seq(
            record_batch,
            batch_size,
            alloc,
            tuple(ad_side_fields),
            line_item_objective=line_item_objective,
            impression_timestamps_ms=impression_timestamps_ms,
        )
        if read_ad_side_ids
        else None
    )
    conversion_delays = _read_conversion_delays(record_batch, (batch_size, raw_seq_len))
    lexical_strings = {
        column: slots
        for column in (
            LEXICAL_TEXT_COLUMN,
            LEXICAL_QUERY_COLUMN,
            LEXICAL_AUTHOR_COLUMN,
            LEXICAL_AUTHOR_NAME_COLUMN,
        )
        if (slots := _read_string_slots(record_batch, column, new_event_mask & padding_mask))
        is not None
    }
    teacher_probs = (
        _read_teacher_probs(
            record_batch,
            distill_teacher,
            distill_actions,
            new_event_mask & padding_mask,
            impression_timestamps_ms,
            distill_bad_spans_ms,
        )
        if distill_teacher
        else None
    )
    unserved = _read_unserved(record_batch, new_event_mask & padding_mask, alloc=alloc)
    search_teacher_logits = (
        _read_search_teacher_logits(record_batch, (batch_size, raw_seq_len), alloc=alloc)
        if search_distill
        else None
    )

    if "clientAppIdSeq" in record_batch.schema.names:
        client_app_id = _col_view(record_batch, "clientAppIdSeq", batch_size, np.int32)
    else:
        seq_len = raw_seq_len
        client_app_id = np.zeros((batch_size, seq_len), dtype=np.int32)
    feed_position = (
        _read_feed_position(record_batch, (batch_size, raw_seq_len), alloc)
        if read_feed_position
        else None
    )
    if "isBroadcastSeq" in record_batch.schema.names:
        is_broadcast = _col_view(record_batch, "isBroadcastSeq", batch_size, np.bool_)
    else:
        is_broadcast = np.zeros((batch_size, raw_seq_len), dtype=np.bool_)
    if "conversionKeepBits" in record_batch.schema.names:
        conversion_keep_bits = _col(
            record_batch, "conversionKeepBits", batch_size, np.uint8, alloc=alloc
        )
        null_rows = ~record_batch.column("conversionKeepBits").is_valid().to_numpy(
            zero_copy_only=False
        )
        conversion_keep_bits[null_rows] = CONVERSION_KEEP_WEB | CONVERSION_KEEP_APP
    else:
        conversion_keep_bits = None
    if ads_pixel_head_masking and "conversionEligibleTypesSeq" in record_batch.schema.names:
        conversion_eligible_types = _col(
            record_batch, "conversionEligibleTypesSeq", batch_size, np.uint64, alloc=alloc
        )
        null_rows = ~record_batch.column("conversionEligibleTypesSeq").is_valid().to_numpy(
            zero_copy_only=False
        )
        conversion_eligible_types[null_rows] = 0
    else:
        conversion_eligible_types = None
    sample_source = (
        record_batch.column("sample_source")
        .fill_null(0)
        .to_numpy(zero_copy_only=False)
        .astype(np.int8)
        .reshape(-1, 1)
        if "sample_source" in record_batch.schema.names
        else alloc.zeros((batch_size, 1), dtype=np.int8)
    )
    if ads_late_window_heads:
        _late_actions = action_reader.dense(mutate=True)
        early_counterparts = None
        late_rows = np.asarray(sample_source).reshape(-1) == LATE_WINDOW_STREAM_ID
        if late_rows.any() and EARLY_ACTIONS_COLUMN in record_batch.schema.names:
            early_col = record_batch.column(EARLY_ACTIONS_COLUMN)
            take = late_rows & early_col.is_valid().to_numpy(zero_copy_only=False)
            early_counterparts = _late_actions[:, :, ADS_LATE_ENGAGEMENT_COUNTERPART_INDICES]
            if take.any():
                flat_early = _nested_list_values(early_col.filter(pa.array(take)))
                early_counterparts[take] = (
                    flat_early.fill_null(False)
                    .to_numpy(zero_copy_only=False)
                    .reshape(-1, *_late_actions.shape[1:])[
                        :, :, ADS_LATE_ENGAGEMENT_COUNTERPART_INDICES
                    ]
                    .astype(np.bool_)
                )
        apply_late_engagement_labels(
            _late_actions, early_counterparts, sample_source, new_event_mask
        )

    post_creation_ts_sec = (((tweet_ids >> 22) + TWITTER_EPOCH_MS) // 1000).astype(np.int32)
    post_creation_ts_sec = np.where(tweet_ids == 0, 0, post_creation_ts_sec)

    if compute_post_unexplored_label:
        post_unexplored_idx = action_type_map["ServerTweetPostUnexplored"]
        if post_unexplored_idx >= output_vocab_size:
            raise ValueError(
                f"compute_post_unexplored_label: ServerTweetPostUnexplored index "
                f"{post_unexplored_idx} >= output_vocab_size {output_vocab_size}"
            )
        gate_columns = ("authorFollowerCountSeq", "viewCountSeq", "inReplyToPostIdSeq")
        missing_columns = [c for c in gate_columns if c not in record_batch.schema.names]
        if missing_columns:
            raise ValueError(
                f"compute_post_unexplored_label: missing columns {missing_columns} in record batch"
            )
        post_unexplored = compute_post_unexplored_labels(
            follower_counts=_col_null_filled(
                record_batch, "authorFollowerCountSeq", batch_size, np.float64
            ),
            view_counts=_col_null_filled(record_batch, "viewCountSeq", batch_size, np.float64),
            post_creation_ts_sec=post_creation_ts_sec,
            impression_ts_sec=impression_timestamps_ms // 1000,
            in_reply_to_post_ids=_col_null_filled(
                record_batch, "inReplyToPostIdSeq", batch_size, np.int64
            ),
        )
        _unexplored_actions = action_reader.dense(mutate=True)
        _unexplored_actions[:, :, post_unexplored_idx] = np.where(
            new_event_mask, post_unexplored, _unexplored_actions[:, :, post_unexplored_idx]
        )

    embedding_raw: npt.NDArray[np.float32] | None = None
    embedding_dim: int = 0

    if candidate_embedding_fn is not None and (
        embedding_type is None or offline_embedding_table is not None
    ):
        raise ValueError("candidate_embedding_fn needs embedding_type and no offline table")
    if embedding_type is not None:
        col_name, embedding_dim = EMBEDDING_CONFIG[embedding_type]
        if offline_embedding_table is not None:
            assert offline_embedding_table.dim == embedding_dim, (
                f"offline embedding table dim {offline_embedding_table.dim} != "
                f"{embedding_type} dim {embedding_dim}"
            )
        elif candidate_embedding_fn is None and col_name in record_batch.schema.names:
            try:
                embedding_raw = _read_embedding_seq(
                    record_batch.column(col_name),
                    batch_size,
                    max_candidates_for_embeddings,
                    embedding_dim,
                    alloc,
                )
            except Exception as e:
                raise ValueError(f"Failed to extract {col_name}: {e}") from e

    search_query_embeddings: np.ndarray | None = None
    if search_query_embedding_dim > 0 and "searchQueryEmbeddingSeq" in record_batch.schema.names:
        search_query_col = record_batch.column("searchQueryEmbeddingSeq")
        flat_search_query = _nested_list_values(search_query_col).to_numpy(zero_copy_only=False)
        max_candidates_in_data = search_query_col.type.list_size
        actual_embedding_dim = search_query_col.type.value_type.list_size
        assert actual_embedding_dim == search_query_embedding_dim, (
            f"search_query_embedding_dim ({search_query_embedding_dim}) != record_batch embedding dim ({actual_embedding_dim})"
        )
        search_query_embeddings = alloc.copy(
            flat_search_query.reshape(
                batch_size, max_candidates_in_data, search_query_embedding_dim
            ),
            np.float32,
        )

    semantic_ids_full_raw: np.ndarray | None = None
    if "semanticIdSeq" in record_batch.schema.names:
        sid_col = record_batch.column("semanticIdSeq")
        flat_sid = _nested_list_values(sid_col).to_numpy(zero_copy_only=False)
        sid_seq_len = sid_col.type.list_size
        upstream_sid_dim = sid_col.type.value_type.list_size
        assert sid_seq_len == tweet_ids.shape[1], (
            f"semanticIdSeq seq_len ({sid_seq_len}) must match tweetIdSeq seq_len "
            f"({tweet_ids.shape[1]}) for 1:1 alignment"
        )
        semantic_ids_full_raw = alloc.copy(
            flat_sid.reshape(batch_size, sid_seq_len, upstream_sid_dim), np.int32
        )

    hist_raw_categorical = _extract_feature_columns(
        record_batch, POST_CATEGORICAL_FEATURE_LIST, batch_size, np.int16
    )
    hist_raw_bool = _extract_feature_columns(
        record_batch, POST_BOOL_FEATURE_LIST, batch_size, np.bool_
    )
    hist_raw_float = _extract_feature_columns(
        record_batch, POST_FLOAT_FEATURE_LIST, batch_size, np.float32
    )
    hist_raw_int64 = _extract_feature_columns(
        record_batch, POST_INT64_FEATURE_LIST, batch_size, np.int64
    )

    if not reply_parent_mode:
        _attach_dpa_sid_levels(
            record_batch,
            batch_size,
            impression_timestamps_ms.shape[1],
            (hist_raw_int64,),
        )
    else:
        for idx in _NOTIFICATION_COUNT_INT64_INDICES:
            hist_raw_int64.pop(Int64Feature(idx).name, None)

    cand_raw_categorical = dict(hist_raw_categorical)
    cand_raw_bool = dict(hist_raw_bool)
    cand_raw_float = dict(hist_raw_float)
    cand_raw_int64 = dict(hist_raw_int64)

    _timezone_enum = hist_raw_categorical.get(
        "timezoneSeq",
        np.zeros((batch_size, impression_timestamps_ms.shape[1]), dtype=np.int16),
    )
    feature_timestamps_ms = impression_timestamps_ms
    if page_records:
        served_ms = _col(record_batch, "servedTimeMsSeq", batch_size, np.int64, alloc=alloc)
        base_rule = np.where(impression_timestamps_ms > 0, impression_timestamps_ms, served_ms)
        page_rule = np.where(served_ms > 0, served_ms, base_rule)
        feature_timestamps_ms = np.where(
            page_record[:, None] & new_event_mask, page_rule, base_rule
        )
    _local_hour, _local_dow = compute_local_time_features(feature_timestamps_ms, _timezone_enum)
    hist_raw_categorical["localHourOfDaySeq"] = _local_hour
    hist_raw_categorical["localDayOfWeekSeq"] = _local_dow
    cand_raw_categorical["localHourOfDaySeq"] = _local_hour
    cand_raw_categorical["localDayOfWeekSeq"] = _local_dow

    _author_is_nsfw = ((safety_label_mask >> AUTHOR_NSFW_BIT) & 1).astype(np.int16)
    hist_raw_categorical["authorIsNsfwSeq"] = _author_is_nsfw
    cand_raw_categorical["authorIsNsfwSeq"] = _author_is_nsfw
    cand_raw_categorical["postNsfwLabelsSeq"] = _post_nsfw_labels(safety_label_mask)
    cand_raw_categorical["isReplySeq"] = _is_reply(record_batch, (batch_size, raw_seq_len))

    _exact_phrase_col = CategoricalFeature.exactPhraseSeq.name
    if _exact_phrase_col in record_batch.schema.names:
        _exact_phrase = _bool_col_as_categorical(record_batch, _exact_phrase_col, batch_size)
        hist_raw_categorical[_exact_phrase_col] = _exact_phrase
        cand_raw_categorical[_exact_phrase_col] = _exact_phrase

    apps_col = record_batch.column("installedAppsMultiHot")
    user_installed_apps_multihot = (
        _list_values(apps_col)
        .to_numpy(zero_copy_only=False)
        .reshape(batch_size, -1)
        .astype(np.bool_)
    )

    user_long_term_authors: dict[str, np.ndarray] | None = None
    if long_term_author_profile_size > 0:
        request_served_ms = (
            _col(record_batch, "servedTimeMsSeq", batch_size, np.int64, alloc=alloc)
            if "servedTimeMsSeq" in record_batch.schema.names
            else None
        )
        user_long_term_authors = long_term_author_profile.read(
            record_batch,
            batch_size,
            long_term_author_profile_size,
            history_id_lists.request_time_ms(
                impression_timestamps_ms,
                request_served_ms,
                padding_mask & new_event_mask,
                padding_mask & ~new_event_mask,
            ),
            hash_table.get_author_hash,
        )

    user_id_lists: tuple[np.ndarray, np.ndarray] | None = None
    if id_list_specs:
        id_list_col = (
            record_batch.column(id_list_features.COLUMN)
            if id_list_features.COLUMN in record_batch.schema.names
            else None
        )
        id_list_ids, id_list_mask = id_list_features.parse_id_lists(
            id_list_col, id_list_specs, batch_size
        )
        if any(s.is_history for s in id_list_specs):
            served_ms = (
                _col(record_batch, "servedTimeMsSeq", batch_size, np.int64, alloc=alloc)
                if "servedTimeMsSeq" in record_batch.schema.names
                else None
            )
            history_arrays = _history_arrays(
                action_reader.dense(),
                author_ids,
                tweet_ids,
                promoted_ids,
                impression_timestamps_ms,
                served_ms,
                continuous_actions,
                padding_mask,
                new_event_mask,
            )
            _warn_once_on_zeroed_history_ads(history_arrays)
            history_id_lists.fill(
                id_list_ids,
                id_list_mask,
                id_list_specs,
                history_arrays,
                history_id_lists.ActionBits.for_vocab(action_type_map_raw, output_vocab_size),
            )
        user_id_lists = (
            id_list_features.hash_id_lists(
                id_list_ids, id_list_specs, hash_table.get_item_hash, hash_table.get_author_hash
            ),
            id_list_mask,
        )

    hist_shape_2d = (batch_size, max_history_post_action_pairs)
    hist_shape_3d = (batch_size, max_history_post_action_pairs, output_vocab_size)
    hist_shape_3d_continuous = (batch_size, max_history_post_action_pairs, num_continuous_actions)

    history_post_ids = alloc.empty(hist_shape_2d, dtype=tweet_ids.dtype)
    history_auth_ids = alloc.empty(hist_shape_2d, dtype=author_ids.dtype)
    history_impr_ts = alloc.empty(hist_shape_2d, dtype=np.int32)
    history_product_surface = alloc.empty(hist_shape_2d, dtype=np.int32)
    history_client_app_id = alloc.empty(hist_shape_2d, dtype=np.int32)
    history_post_creation_ts_sec = alloc.empty(hist_shape_2d, dtype=np.int32)
    history_safety_label_mask = alloc.empty(hist_shape_2d, dtype=np.int64)
    history_actions = alloc.empty(hist_shape_3d, dtype=np.bool_)
    history_continuous_actions = alloc.empty(hist_shape_3d_continuous, dtype=np.float32)

    hist_categorical_features = alloc.empty(
        (batch_size, max_history_post_action_pairs, POST_CATEGORICAL_FEATURE_SIZE),
        dtype=np.int16,
    )
    hist_bool_features = alloc.empty(
        (batch_size, max_history_post_action_pairs, POST_BOOL_FEATURE_SIZE), dtype=np.bool_
    )
    hist_float_features = alloc.empty(
        (batch_size, max_history_post_action_pairs, POST_FLOAT_FEATURE_SIZE),
        dtype=np.float32,
    )
    hist_int64_features = alloc.empty(
        (batch_size, max_history_post_action_pairs, post_int64_size), dtype=np.int64
    )

    cand_shape_2d = (batch_size, max_candidate_post_action_pairs)
    cand_shape_3d = (batch_size, max_candidate_post_action_pairs, output_vocab_size)
    cand_shape_3d_continuous = (batch_size, max_candidate_post_action_pairs, num_continuous_actions)

    candidate_post_ids = alloc.zeros(cand_shape_2d, dtype=tweet_ids.dtype)
    candidate_auth_ids = alloc.zeros(cand_shape_2d, dtype=author_ids.dtype)
    candidate_impr_ts = alloc.zeros(cand_shape_2d, dtype=np.int32)
    candidate_product_surface = alloc.zeros(cand_shape_2d, dtype=np.int32)
    candidate_client_app_id = alloc.zeros(cand_shape_2d, dtype=np.int32)
    candidate_is_broadcast = alloc.zeros(cand_shape_2d, dtype=np.bool_)
    candidate_feed_position = (
        alloc.full(cand_shape_2d, -1, dtype=np.int32) if feed_position is not None else None
    )
    candidate_trained_actions_bits = alloc.full(
        cand_shape_2d, CONVERSION_KEEP_WEB | CONVERSION_KEEP_APP, dtype=np.uint8
    )
    candidate_eligible_types = alloc.zeros(cand_shape_2d, dtype=np.uint64)
    candidate_page = (
        empty_page_record_arrays(batch_size, max_candidate_post_action_pairs)
        if page_records
        else {}
    )
    candidate_value_labels: dict[str, np.ndarray] = {
        key: alloc.zeros(cand_shape_2d, dtype=dtype)
        for key, dtype in value_label_dtypes(aux_value_events).items()
    }
    candidate_conversion_delays = alloc.full(
        (*cand_shape_2d, len(CONVERSION_DELAY_COLUMNS)), CONVERSION_DELAY_NONE, dtype=np.int32
    )
    candidate_ad_side = (
        alloc.zeros((*cand_shape_2d, ad_side_seq.shape[-1]), dtype=np.int32)
        if ad_side_seq is not None
        else None
    )
    candidate_lexical_strings = {
        column: np.zeros(cand_shape_2d, dtype=object) for column in lexical_strings
    }
    candidate_teacher_probs: dict[str, np.ndarray] = {}
    if teacher_probs is not None:
        candidate_teacher_probs["teacher_probs"] = alloc.full(
            (*cand_shape_2d, teacher_probs.shape[-1]), np.nan, dtype=np.float32
        )
    candidate_unserved = alloc.zeros(cand_shape_2d, dtype=np.bool_)
    candidate_search_teacher_logits: dict[str, np.ndarray] = {}
    if search_teacher_logits is not None:
        candidate_search_teacher_logits["search_teacher_logits"] = alloc.full(
            (*cand_shape_2d, search_teacher_logits.shape[-1]), np.nan, dtype=np.float32
        )
    candidate_post_creation_ts_sec = alloc.zeros(cand_shape_2d, dtype=np.int32)
    candidate_actions = alloc.empty(cand_shape_3d, dtype=np.bool_)
    candidate_continuous_actions = alloc.zeros(
        cand_shape_3d_continuous, dtype=continuous_actions.dtype
    )
    candidate_promoted_ids = alloc.zeros(cand_shape_2d, dtype=promoted_ids.dtype)
    candidate_sample_weight = (
        alloc.zeros(cand_shape_2d, dtype=np.float32) if sample_weight_seq is not None else None
    )
    candidate_line_item_objective = alloc.zeros(cand_shape_2d, dtype=np.int16)
    candidate_safety_label_mask = alloc.zeros(cand_shape_2d, dtype=np.int64)
    candidate_search_query_embeddings: np.ndarray | None = None
    if search_query_embedding_dim > 0:
        candidate_search_query_embeddings = alloc.zeros(
            (batch_size, max_candidate_post_action_pairs, search_query_embedding_dim),
            dtype=np.float32,
        )

    cand_categorical_features = alloc.zeros(
        (batch_size, max_candidate_post_action_pairs, POST_CATEGORICAL_FEATURE_SIZE),
        dtype=np.int16,
    )
    cand_bool_features = alloc.zeros(
        (batch_size, max_candidate_post_action_pairs, POST_BOOL_FEATURE_SIZE),
        dtype=np.bool_,
    )
    cand_float_features = alloc.zeros(
        (batch_size, max_candidate_post_action_pairs, POST_FLOAT_FEATURE_SIZE),
        dtype=np.float32,
    )
    cand_int64_features = alloc.zeros(
        (batch_size, max_candidate_post_action_pairs, post_int64_size),
        dtype=np.int64,
    )
    cand_positions_aligned: np.ndarray | None = None
    if candidate_positions is not None or reply_parent_mode:
        cand_positions_aligned = alloc.zeros(
            (batch_size, max_candidate_post_action_pairs), dtype=np.int32
        )

    history_post_sids: np.ndarray | None = (
        alloc.zeros((batch_size, max_history_post_action_pairs, sid_num_levels), dtype=np.uint16)
        if sid_num_levels > 0
        else None
    )
    candidate_post_sids: np.ndarray | None = (
        alloc.zeros((batch_size, max_candidate_post_action_pairs, sid_num_levels), dtype=np.uint16)
        if sid_num_levels > 0
        else None
    )

    url_columns: list[tuple[npt.NDArray[np.int64], npt.NDArray[np.bool_]] | None] = []
    history_url: tuple[npt.NDArray[np.int64], npt.NDArray[np.bool_]] | None = None
    if history_url_embedding_fn is not None and history_url_embedding_dim > 0:
        url_shape = (*hist_shape_2d, len(history_url_id_columns))
        history_url = (alloc.zeros(url_shape, np.int64), alloc.zeros(url_shape, np.bool_))
        url_columns = [
            _nullable_i64_col(record_batch, name, batch_size, alloc)
            if name in record_batch.schema.names
            else None
            for name in history_url_id_columns
        ]

    candidate_embedding: npt.NDArray[np.float32] | None = None
    if embedding_type is not None and embedding_dim > 0:
        candidate_embedding = alloc.zeros(
            (batch_size, max_candidate_post_action_pairs, embedding_dim), dtype=np.float32
        )
        if embedding_raw is not None and impressed_candidates is None:
            copy_len = min(max_candidates_for_embeddings, max_candidate_post_action_pairs)
            candidate_embedding[:, :copy_len, :] = embedding_raw[:, :copy_len, :]

    teacher_ad_hist_pos = (
        np.full(hist_shape_2d, -1, dtype=np.int32)
        if teacher_ad_emb_dim and (teacher_ad_emb_hist or teacher_ad_emb_hist_exact)
        else None
    )
    teacher_ad_cand_pos = (
        np.full(cand_shape_2d, -1, dtype=np.int32)
        if teacher_ad_emb_dim and teacher_ad_emb_cand
        else None
    )

    truncated_rows = 0
    truncated_candidates = 0

    hist_mask = ~new_event_mask & padding_mask
    hist_plan = _bg.build_history_plan(hist_mask, max_history_post_action_pairs)

    _bg.gather_2d(tweet_ids, history_post_ids, hist_plan)
    _bg.gather_2d(author_ids, history_auth_ids, hist_plan)
    if history_url is not None:
        for k, column in enumerate(url_columns):
            if column is not None:
                for dst, src in zip(history_url, column, strict=True):
                    _bg.gather_2d(src, dst[:, :, k], hist_plan)
    if history_post_sids is not None and semantic_ids_full_raw is not None:
        _bg.gather_post_sids(semantic_ids_full_raw, history_post_sids, hist_plan)
    _bg.gather_timestamps_ms_to_sec(impression_timestamps_ms, history_impr_ts, hist_plan)
    _bg.gather_2d(product_surface, history_product_surface, hist_plan)
    _bg.gather_2d(client_app_id, history_client_app_id, hist_plan)
    _bg.gather_2d(post_creation_ts_sec, history_post_creation_ts_sec, hist_plan)
    _bg.gather_2d(safety_label_mask, history_safety_label_mask, hist_plan)
    action_reader.gather(history_actions, hist_plan)
    _bg.gather_3d(continuous_actions, history_continuous_actions, hist_plan)
    if teacher_ad_hist_pos is not None and max_history_post_action_pairs > 0:
        if hist_plan.slice_start is not None:
            teacher_ad_hist_pos[...] = np.arange(
                hist_plan.slice_start,
                hist_plan.slice_start + max_history_post_action_pairs,
                dtype=np.int32,
            )[None, :]
        else:
            assert hist_plan.src_idx is not None
            np.copyto(teacher_ad_hist_pos, hist_plan.src_idx, casting="unsafe")
        if not hist_plan.all_valid:
            teacher_ad_hist_pos[~hist_plan.valid] = -1
    if app_event_values is not None:
        _bg.gather_3d(app_event_values, history_app_values[HISTORY_APP_VALUES_KEY], hist_plan)

    _saturate_idx = _ENGAGEMENT_COUNT_INT64_INDICES + (
        reply_features.REPLY_SATURATE_INT64_INDICES
        if reply_parent_mode
        else _NOTIFICATION_COUNT_INT64_INDICES
    )
    _bg.stack_features_vec(
        hist_raw_categorical, _CATEGORICAL_FEATURE_ITEMS, hist_categorical_features, hist_plan
    )
    _bg.stack_features_vec(hist_raw_bool, _BOOL_FEATURE_ITEMS, hist_bool_features, hist_plan)
    _bg.stack_features_vec(hist_raw_float, _FLOAT_FEATURE_ITEMS, hist_float_features, hist_plan)
    _hist_i64_sat, _hist_i64_dpa = _bg.stack_features_vec(
        hist_raw_int64,
        _INT64_FEATURE_ITEMS,
        hist_int64_features,
        hist_plan,
        saturate_slots=_saturate_idx,
        dpa_slot1=Int64Feature.firstDpaProductKey.value,
        dpa_slot2=Int64Feature.firstDpaProductKeyHash2.value,
    )

    (
        cand_plan,
        cand_offsets,
        num_positive_per_user,
        truncated_rows,
        truncated_candidates,
        has_neg_filter,
    ) = _build_candidate_gather_plan(
        new_event_mask & padding_mask,
        impressed_candidates,
        max_candidate_post_action_pairs,
        candidate_negative_filter,
        candidate_negative_mode,
        action_reader,
        continuous_actions,
    )

    _bg.gather_2d(tweet_ids, candidate_post_ids, cand_plan)
    _bg.gather_2d(author_ids, candidate_auth_ids, cand_plan)
    if candidate_post_sids is not None and semantic_ids_full_raw is not None:
        _bg.gather_post_sids(semantic_ids_full_raw, candidate_post_sids, cand_plan)
    _bg.gather_timestamps_ms_to_sec(feature_timestamps_ms, candidate_impr_ts, cand_plan)
    _bg.gather_2d(product_surface, candidate_product_surface, cand_plan)
    _bg.gather_2d(client_app_id, candidate_client_app_id, cand_plan)
    _bg.gather_2d(is_broadcast, candidate_is_broadcast, cand_plan, fill_value=False)
    if candidate_feed_position is not None and feed_position is not None:
        _bg.gather_2d(feed_position, candidate_feed_position, cand_plan, fill_value=-1)
    if conversion_keep_bits is not None:
        _bg.gather_2d(
            conversion_keep_bits,
            candidate_trained_actions_bits,
            cand_plan,
            fill_value=CONVERSION_KEEP_WEB | CONVERSION_KEEP_APP,
        )
    if conversion_eligible_types is not None:
        _bg.gather_2d(conversion_eligible_types, candidate_eligible_types, cand_plan)
    for key, values in page_columns.items():
        _bg.gather_2d(
            values,
            candidate_page[key],
            cand_plan,
            fill_value=PAGE_RECORD_COLUMNS[key][2] if key in PAGE_RECORD_COLUMNS else False,
        )
    _bg.gather_2d(post_creation_ts_sec, candidate_post_creation_ts_sec, cand_plan)
    action_reader.gather(candidate_actions, cand_plan)
    _bg.gather_3d(continuous_actions, candidate_continuous_actions, cand_plan)
    for key, values in value_labels.items():
        _bg.gather_2d(values, candidate_value_labels[key], cand_plan)
    if candidate_ad_side is not None:
        _bg.gather_3d(ad_side_seq, candidate_ad_side, cand_plan)
    _bg.gather_3d(
        conversion_delays, candidate_conversion_delays, cand_plan, fill_value=CONVERSION_DELAY_NONE
    )
    for column, values in lexical_strings.items():
        _bg.gather_2d(values, candidate_lexical_strings[column], cand_plan, fill_value=0)
    if teacher_probs is not None:
        _bg.gather_3d(
            teacher_probs, candidate_teacher_probs["teacher_probs"], cand_plan, fill_value=np.nan
        )
    _bg.gather_2d(unserved, candidate_unserved, cand_plan, fill_value=False)
    if search_teacher_logits is not None:
        _bg.gather_3d(
            search_teacher_logits,
            candidate_search_teacher_logits["search_teacher_logits"],
            cand_plan,
            fill_value=np.nan,
        )
    _bg.gather_2d(promoted_ids, candidate_promoted_ids, cand_plan)
    if teacher_ad_cand_pos is not None and max_candidate_post_action_pairs > 0:
        if cand_plan.slice_start is not None:
            teacher_ad_cand_pos[...] = np.arange(
                cand_plan.slice_start,
                cand_plan.slice_start + max_candidate_post_action_pairs,
                dtype=np.int32,
            )[None, :]
        else:
            assert cand_plan.src_idx is not None
            np.copyto(teacher_ad_cand_pos, cand_plan.src_idx, casting="unsafe")
        if not cand_plan.all_valid:
            teacher_ad_cand_pos[~cand_plan.valid] = -1
    if candidate_sample_weight is not None and sample_weight_seq is not None:
        _bg.gather_2d(sample_weight_seq, candidate_sample_weight, cand_plan)
    _bg.gather_2d(line_item_objective, candidate_line_item_objective, cand_plan)
    _bg.gather_2d(safety_label_mask, candidate_safety_label_mask, cand_plan)
    if candidate_positions is not None and cand_positions_aligned is not None:
        _bg.gather_2d(candidate_positions, cand_positions_aligned, cand_plan)

    if candidate_search_query_embeddings is not None and search_query_embeddings is not None:
        sqe_width = search_query_embeddings.shape[1]
        max_cand_count = (
            max_candidate_post_action_pairs
            if cand_plan.all_valid
            else int(cand_plan.valid.sum(axis=1).max(initial=0))
        )
        if sqe_width != 1 and max_cand_count > sqe_width:
            raise ValueError(
                f"searchQueryEmbeddingSeq has {sqe_width} candidate slots, "
                f"but row has {max_cand_count} candidates"
            )
        if not (impressed_candidates is not None or has_neg_filter):
            sqe_copy = (
                max_candidate_post_action_pairs
                if sqe_width == 1
                else min(sqe_width, max_candidate_post_action_pairs)
            )
            candidate_search_query_embeddings[:, :sqe_copy, :] = search_query_embeddings[
                :, : min(sqe_copy, sqe_width), :
            ]
            if not cand_plan.all_valid:
                candidate_search_query_embeddings[~cand_plan.valid] = 0

    if (impressed_candidates is not None or has_neg_filter) and max_candidate_post_action_pairs > 0:
        if cand_plan.slice_start is not None:
            cand_raw_pos = (
                np.arange(
                    cand_plan.slice_start,
                    cand_plan.slice_start + max_candidate_post_action_pairs,
                    dtype=np.intp,
                )[None, :]
                - cand_offsets[:, None]
            )
        else:
            assert cand_plan.src_idx is not None
            cand_raw_pos = cand_plan.src_idx - cand_offsets[:, None]

        if candidate_embedding is not None and embedding_raw is not None:
            _bg.regather_relative_3d(
                embedding_raw,
                candidate_embedding,
                cand_plan,
                cand_raw_pos,
                min(max_candidates_for_embeddings, embedding_raw.shape[1]),
                preserve_invalid=impressed_candidates is None,
            )
        if candidate_search_query_embeddings is not None and search_query_embeddings is not None:
            _bg.regather_relative_3d(
                search_query_embeddings,
                candidate_search_query_embeddings,
                cand_plan,
                cand_raw_pos,
                search_query_embeddings.shape[1],
            )

    _bg.stack_features_vec(
        cand_raw_categorical, _CATEGORICAL_FEATURE_ITEMS, cand_categorical_features, cand_plan
    )
    _bg.stack_features_vec(cand_raw_bool, _BOOL_FEATURE_ITEMS, cand_bool_features, cand_plan)
    _bg.stack_features_vec(cand_raw_float, _FLOAT_FEATURE_ITEMS, cand_float_features, cand_plan)
    _cand_i64_sat, _cand_i64_dpa = _bg.stack_features_vec(
        cand_raw_int64,
        _INT64_FEATURE_ITEMS,
        cand_int64_features,
        cand_plan,
        saturate_slots=_saturate_idx if not reply_cand_int64_cols else None,
        dpa_slot1=None if reply_cand_int64_cols else Int64Feature.firstDpaProductKey.value,
        dpa_slot2=None if reply_cand_int64_cols else Int64Feature.firstDpaProductKeyHash2.value,
    )

    for _slot, _col_arr in reply_cand_int64_cols.items():
        _bg.gather_2d(_col_arr, cand_int64_features[:, :, _slot], cand_plan)
    for _slot, _col_arr in reply_cand_categorical_cols.items():
        _bg.gather_2d(_col_arr, cand_categorical_features[:, :, _slot], cand_plan)

    if truncation_counts is not None:
        truncation_counts.add(truncated_rows, truncated_candidates, max_candidate_post_action_pairs)

    if offline_embedding_table is not None:
        table_embs, found_mask = offline_embedding_table.lookup(candidate_post_ids)

        if filter_candidates_require_embedding:
            not_found = ~found_mask
            candidate_post_ids[not_found] = 0
            candidate_auth_ids[not_found] = 0
            candidate_impr_ts[not_found] = 0
            candidate_product_surface[not_found] = 0
            candidate_client_app_id[not_found] = 0
            candidate_is_broadcast[not_found] = False
            if candidate_feed_position is not None:
                candidate_feed_position[not_found] = -1
            candidate_post_creation_ts_sec[not_found] = 0
            candidate_actions[not_found] = 0
            candidate_continuous_actions[not_found] = 0
            for values in candidate_value_labels.values():
                values[not_found] = 0
            if candidate_ad_side is not None:
                candidate_ad_side[not_found] = 0
            candidate_conversion_delays[not_found] = CONVERSION_DELAY_NONE
            for values in candidate_teacher_probs.values():
                values[not_found] = np.nan
            candidate_promoted_ids[not_found] = 0
            if teacher_ad_cand_pos is not None:
                teacher_ad_cand_pos[not_found] = -1
            if candidate_sample_weight is not None:
                candidate_sample_weight[not_found] = 0
            candidate_line_item_objective[not_found] = 0
            candidate_safety_label_mask[not_found] = 0
            table_embs[not_found] = 0.0

        candidate_embedding = table_embs

    _ip_idx = Int64Feature.ipAddressSeq.value
    history_ip_ids = hist_int64_features[:, :, _ip_idx]
    candidate_ip_ids = cand_int64_features[:, :, _ip_idx]

    _dpa_idx = Int64Feature.firstDpaProductKey.value
    _dpa_idx2 = Int64Feature.firstDpaProductKeyHash2.value
    _bg.apply_ads_int64_postproc(
        hist_int64_features,
        _saturate_idx,
        _dpa_idx,
        _dpa_idx2,
        did_saturate=_hist_i64_sat,
        did_dpa_hash=_hist_i64_dpa,
    )
    _bg.apply_ads_int64_postproc(
        cand_int64_features,
        _saturate_idx,
        _dpa_idx,
        _dpa_idx2,
        did_saturate=_cand_i64_sat,
        did_dpa_hash=_cand_i64_dpa,
    )

    if zero_stale_post_14d_candidate_counts:
        _apply_stale_post_candidate_zeroing(
            candidate_impr_ts,
            candidate_post_creation_ts_sec,
            cand_int64_features,
            cand_bool_features,
            stale_post_30d=stale_post_30d,
        )

    user_features = _extract_user_features(record_batch, batch_size)
    if reply_parent_mode:
        user_features["user_int64_features"] = reply_features.read_user_int64(
            record_batch, batch_size
        )
        reply_features.place_focal_post(
            rb=record_batch,
            batch_size=batch_size,
            new_event_mask=new_event_mask,
            padding_mask=padding_mask,
            user_ids=user_ids,
            history_post_ids=history_post_ids,
            history_auth_ids=history_auth_ids,
            history_post_sids=history_post_sids,
            user_int64=user_features["user_int64_features"],
        )

    if candidate_embedding_fn is not None and candidate_embedding is not None:
        candidate_embedding_fn(
            candidate_post_ids[..., None],
            (candidate_post_ids != 0)[..., None],
            candidate_embedding,
        )

    history_url_embedding: npt.NDArray[np.float16] | None = None
    if history_url_embedding_dim > 0:
        history_url_embedding = alloc.zeros(
            (*hist_shape_2d, history_url_page_slots * history_url_embedding_dim), np.float16
        )
        if history_url_embedding_fn is not None and history_url is not None:
            history_url_embedding_fn(
                *history_url,
                history_url_embedding
                if history_url_page_slots == 1
                else history_url_embedding.reshape(
                    *hist_shape_2d, history_url_page_slots, history_url_embedding_dim
                ),
            )

    history_entry: dict[str, np.ndarray] = {}
    if entry_token:
        history_entry = apply_entry_token(
            record_batch,
            user_ids.astype(np.int64),
            history_post_ids,
            history_actions,
            history_continuous_actions,
            history_product_surface,
            initial_request_only=entry_token_initial_only,
            dropout=entry_token_dropout,
        )
    history_seq = PostSeq(
        impr_ts=history_impr_ts,
        actions=history_actions,
        post_hashes=hash_table.get_item_hash(history_post_ids),
        auth_hashes=hash_table.get_author_hash(history_auth_ids),
        ip_hashes=hash_table.get_ip_hash(history_ip_ids),
        product_surface=history_product_surface,
        client_app_id=history_client_app_id,
        post_ids=None,
        continuous_actions=history_continuous_actions,
        promoted_ids=None,
        line_item_objective=None,
        safety_label_mask=history_safety_label_mask,
        embedding=history_url_embedding,
        search_query_embeddings=None,
        categorical_features=hist_categorical_features,
        bool_features=hist_bool_features,
        float_features=hist_float_features,
        int64_features=hist_int64_features,
        post_creation_ts_sec=history_post_creation_ts_sec,
        post_sids=history_post_sids,
        **history_app_values,
        **history_entry,
    )
    candidate_trained_mask = build_trained_candidate_mask(
        candidate_actions,
        sample_source,
        candidate_trained_actions_bits,
        ads_head_masking=ads_head_masking,
        ads_late_window_heads=ads_late_window_heads,
    )
    candidate_head_eligible: dict[str, np.ndarray] = {}
    if ads_pixel_head_masking:
        candidate_head_eligible["head_eligible_mask"] = build_head_eligible_mask(
            candidate_actions,
            candidate_eligible_types if conversion_eligible_types is not None else None,
        )
    if page_records:
        candidate_trained_mask &= candidate_page["rl_impressed"][:, :, None]
    candidate_trained_mask &= ~candidate_unserved[:, :, None]
    candidate_seq = PostSeq(
        impr_ts=candidate_impr_ts,
        actions=candidate_actions,
        post_hashes=hash_table.get_item_hash(candidate_post_ids),
        auth_hashes=hash_table.get_author_hash(candidate_auth_ids),
        ip_hashes=hash_table.get_ip_hash(candidate_ip_ids),
        product_surface=candidate_product_surface,
        client_app_id=candidate_client_app_id,
        is_broadcast=candidate_is_broadcast,
        post_ids=candidate_post_ids if include_candidate_post_ids else None,
        trained_candidate_mask=candidate_trained_mask,
        **candidate_head_eligible,
        **candidate_value_labels,
        conversion_delay_ms=candidate_conversion_delays,
        **candidate_teacher_probs,
        **candidate_search_teacher_logits,
        continuous_actions=candidate_continuous_actions,
        promoted_ids=candidate_promoted_ids,
        line_item_objective=candidate_line_item_objective,
        safety_label_mask=candidate_safety_label_mask,
        embedding=candidate_embedding,
        search_query_embeddings=candidate_search_query_embeddings,
        categorical_features=cand_categorical_features,
        bool_features=cand_bool_features,
        float_features=cand_float_features,
        int64_features=cand_int64_features,
        post_creation_ts_sec=candidate_post_creation_ts_sec,
        post_sids=candidate_post_sids,
        **candidate_page,
        **(
            {}
            if candidate_feed_position is None
            else {"feed_position_rank": feed_position_rank(candidate_feed_position)}
        ),
    )
    if candidate_set_attention:
        candidate_seq["candidate_set_key"] = _candidate_set_key(
            candidate_seq["post_hashes"], candidate_unserved
        )

    candidate_seq_with_negatives = apply_negative_sampling(
        user_ids,
        candidate_seq,
        num_negatives_per_example,
        batch_size,
        max_candidate_post_action_pairs,
        sample_source=sample_source,
        ads_head_masking=ads_head_masking,
        negatives_from_trained_rows=page_records,
        unserved=candidate_unserved,
        clear_negative_word_match=search_negative_clear_word_match,
        lexical_text=candidate_lexical_strings.get(LEXICAL_TEXT_COLUMN),
        lexical_query=candidate_lexical_strings.get(LEXICAL_QUERY_COLUMN),
        lexical_author=candidate_lexical_strings.get(LEXICAL_AUTHOR_COLUMN),
        lexical_author_name=candidate_lexical_strings.get(LEXICAL_AUTHOR_NAME_COLUMN),
        alloc=alloc,
    )

    candidate_seq_with_negatives = apply_global_negative_sampling(
        global_post_ids,
        global_author_ids,
        hash_table,
        candidate_seq_with_negatives,
        num_global_negatives_per_example,
        batch_size,
        global_post_sids=global_post_sids,
        sample_source=sample_source,
        ads_head_masking=ads_head_masking,
        alloc=alloc,
    )

    if not reply_parent_mode:
        hist_request_sec, cand_request_sec, cand_latest_history_sec = compute_time_gap_timestamps(
            history_seq, candidate_seq_with_negatives, max_candidate_post_action_pairs
        )
        cand_int64 = candidate_seq_with_negatives["int64_features"]
        history_seq["int64_features"][..., Int64Feature.requestTimeSecSeq] = hist_request_sec
        cand_int64[..., Int64Feature.requestTimeSecSeq] = cand_request_sec
        cand_int64[..., Int64Feature.latestHistoryImpressionTimeSecSeq] = cand_latest_history_sec

    user_ip_ids = _extract_user_latest_ip_ids(candidate_ip_ids, history_ip_ids, batch_size)

    rank_logger.debug(f"from_record_batch took: {time.time() - start}")
    if read_ads_engagement_counts:
        candidate_seq_with_negatives["ads_count_buckets"] = read_ads_count_buckets(
            record_batch, batch_size, max_candidate_post_action_pairs
        )
    if read_ads_ctr_features:
        candidate_seq_with_negatives["ads_ctr_buckets"] = read_ads_ctr_buckets(
            record_batch, batch_size, max_candidate_post_action_pairs
        )
    if candidate_ad_side is not None:
        candidate_seq_with_negatives["ad_side_ids"] = candidate_ad_side
    teacher_ad_version = teacher_ad.current(teacher_ad_table)
    hist_teacher_ad: tuple[np.ndarray, np.ndarray] | None = None
    for seq, positions, ad_rows_only in (
        (history_seq, teacher_ad_hist_pos if teacher_ad_emb_hist else None, True),
        (candidate_seq_with_negatives, teacher_ad_cand_pos, False),
    ):
        if positions is not None:
            per_ad = teacher_ad.per_ad_slots(
                teacher_ad_version,
                record_batch,
                teacher_ad_emb_dim,
                teacher_ad_table_lag_ms,
                tweet_ids,
                promoted_ids,
                positions,
                ad_rows_only=ad_rows_only,
                alloc=alloc,
                zero_pad=teacher_ad_emb_hist_exact,
            )
            seq["teacher_ad_emb"], seq["teacher_ad_src"] = per_ad
            if ad_rows_only:
                hist_teacher_ad = per_ad
    if teacher_ad_hist_pos is not None and teacher_ad_emb_hist_exact:
        history_seq["teacher_ad_emb"], history_seq["teacher_ad_src"] = teacher_ad.exact_hist_slots(
            record_batch,
            teacher_ad_emb_dim,
            promoted_ids,
            teacher_ad_hist_pos,
            alloc=alloc,
            per_ad=hist_teacher_ad,
        )
    if ranker_group_reader is not None:
        candidate_seq_with_negatives[RANKER_GROUP_FEATURES_KEY] = ranker_group_reader.read(
            record_batch,
            batch_size,
            max_candidate_post_action_pairs,
            new_event_mask=new_event_mask,
            padding_mask=padding_mask,
            tweet_ids=tweet_ids,
            author_ids=author_ids,
            impression_timestamps_ms=impression_timestamps_ms,
        )
    record_sample_weights = (
        dump_keep_sample_weights(action_reader.dense(), new_event_mask, dump_keep_rate_per_10000)
        if dump_keep_rate_per_10000 is not None
        else record_batch.column("sampleWeight")
        .to_numpy(zero_copy_only=False)
        .astype(np.float32)
        .reshape(-1, 1)
        if "sampleWeight" in record_batch.schema.names
        else np.ones((batch_size, 1), dtype=np.float32)
    )
    if per_candidate_sample_weight:
        weights = alloc.zeros(
            (batch_size, candidate_seq_with_negatives["post_hashes"].shape[1]), dtype=np.float32
        )
        weights[:] = record_sample_weights
        if candidate_sample_weight is not None:
            np.copyto(
                weights[:, :max_candidate_post_action_pairs],
                candidate_sample_weight,
                where=~np.isnan(candidate_sample_weight),
            )
        candidate_seq_with_negatives["sample_weight"] = weights
    batch = RecsysFeaturesBatch(
        user_hashes=hash_table.get_user_hash(user_ids),
        user_ip_hashes=hash_table.get_ip_hash(user_ip_ids),
        history_seq=history_seq,
        candidate_seq=candidate_seq_with_negatives,
        **user_features,
        user_installed_apps_multihot=user_installed_apps_multihot,
        sample_weights=record_sample_weights,
        sample_source=sample_source,
    )
    if cand_positions_aligned is not None:
        batch["candidate_positions"] = cand_positions_aligned
    if user_id_lists is not None:
        batch["user_id_list_hashes"], batch["user_id_list_mask"] = user_id_lists
    if user_long_term_authors is not None:
        typing.cast(dict[str, np.ndarray], batch).update(user_long_term_authors)
    if user_history_stats_dim:
        stats = history_stats_from_batch(record_batch)
        if stats.shape[1] != user_history_stats_dim:
            raise ValueError(
                f"user_history_stats_dim={user_history_stats_dim}, but the featurizer gives "
                f"{stats.shape[1]} columns"
            )
        batch["user_history_stats"] = stats
    batch["num_positive_candidates"] = (
        num_positive_per_user.reshape(-1, 1)
        if candidate_negative_filter is not None
        and candidate_negative_filter != CandidateNegativeFilter.NONE
        else None
    )
    return batch


def apply_negative_sampling(
    user_ids: npt.NDArray[np.int64],
    post_seq: PostSeq,
    num_negatives_per_example: int,
    batch_size: int,
    max_candidate_post_action_pairs: int,
    *,
    sample_source: npt.NDArray[np.integer] | None = None,
    ads_head_masking: bool = False,
    clear_negative_word_match: bool = False,
    lexical_text: np.ndarray | None = None,
    lexical_query: np.ndarray | None = None,
    lexical_author: np.ndarray | None = None,
    lexical_author_name: np.ndarray | None = None,
    negatives_from_trained_rows: bool = False,
    unserved: npt.NDArray[np.bool_] | None = None,
    alloc: ArrayAllocator,
) -> PostSeq:
    if num_negatives_per_example == 0:
        return post_seq

    impr_ts = post_seq["impr_ts"]
    actions = post_seq["actions"]
    post_hashes = post_seq["post_hashes"]
    auth_hashes = post_seq["auth_hashes"]
    ip_hashes = post_seq["ip_hashes"]
    post_ids = post_seq["post_ids"]
    product_surface = post_seq["product_surface"]
    client_app_id = post_seq["client_app_id"]
    is_broadcast = post_seq.get("is_broadcast")
    trained_candidate_mask = post_seq.get("trained_candidate_mask")
    post_creation_ts_sec = post_seq["post_creation_ts_sec"]
    continuous_actions = post_seq["continuous_actions"]
    promoted_ids = post_seq["promoted_ids"]
    line_item_objective = post_seq["line_item_objective"]
    safety_label_mask = post_seq["safety_label_mask"]
    _emb = post_seq.get("embedding")
    embedding: npt.NDArray[np.float32] | None = (
        np.asarray(_emb, dtype=np.float32) if _emb is not None else None
    )
    search_query_embeddings = post_seq["search_query_embeddings"]
    categorical_features = post_seq["categorical_features"]
    bool_features = post_seq["bool_features"]
    float_features = post_seq["float_features"]
    int64_features = post_seq["int64_features"]
    _post_sids = post_seq.get("post_sids")

    if num_negatives_per_example >= batch_size:
        raise ValueError(
            f"num_negatives_per_example ({num_negatives_per_example}) must be less than batch_size ({batch_size})"
        )

    has_search_query = search_query_embeddings is not None
    num_neg_blocks = 2 if has_search_query else 1
    total_candidate_slots = max_candidate_post_action_pairs * (
        1 + num_neg_blocks * num_negatives_per_example
    )

    assert actions is not None, "actions cannot be None for negative sampling"
    assert impr_ts is not None, "impr_ts cannot be None for negative sampling"

    new_impr_ts = alloc.zeros((batch_size, total_candidate_slots), dtype=impr_ts.dtype)
    new_actions = alloc.zeros(
        (batch_size, total_candidate_slots, actions.shape[2]), dtype=actions.dtype
    )
    num_continuous_actions = continuous_actions.shape[2]
    new_continuous_actions = alloc.zeros(
        (batch_size, total_candidate_slots, num_continuous_actions), dtype=np.float32
    )
    new_post_hashes = alloc.zeros(
        (batch_size, total_candidate_slots, post_hashes.shape[2]), dtype=post_hashes.dtype
    )
    new_auth_hashes = alloc.zeros(
        (batch_size, total_candidate_slots, auth_hashes.shape[2]), dtype=auth_hashes.dtype
    )
    new_ip_hashes = alloc.zeros(
        (batch_size, total_candidate_slots, ip_hashes.shape[2]), dtype=ip_hashes.dtype
    )
    new_product_surface = alloc.zeros(
        (batch_size, total_candidate_slots), dtype=product_surface.dtype
    )
    new_client_app_id = alloc.zeros((batch_size, total_candidate_slots), dtype=client_app_id.dtype)
    new_is_broadcast = alloc.zeros((batch_size, total_candidate_slots), dtype=np.bool_)
    new_trained_mask = alloc.ones(
        (batch_size, total_candidate_slots, actions.shape[-1]), dtype=np.bool_
    )
    new_post_creation_ts_sec = alloc.zeros(
        (batch_size, total_candidate_slots), dtype=post_creation_ts_sec.dtype
    )

    new_categorical_features = alloc.zeros(
        (batch_size, total_candidate_slots, categorical_features.shape[2]),
        dtype=categorical_features.dtype,
    )
    new_bool_features = alloc.zeros(
        (batch_size, total_candidate_slots, bool_features.shape[2]), dtype=bool_features.dtype
    )
    new_float_features = alloc.zeros(
        (batch_size, total_candidate_slots, float_features.shape[2]), dtype=float_features.dtype
    )
    new_int64_features = alloc.zeros(
        (batch_size, total_candidate_slots, int64_features.shape[2]), dtype=int64_features.dtype
    )
    new_post_sids = (
        alloc.zeros((batch_size, total_candidate_slots, _post_sids.shape[-1]), dtype=np.uint16)
        if _post_sids is not None
        else None
    )
    positive_slice = slice(0, max_candidate_post_action_pairs)
    new_impr_ts[:, positive_slice] = impr_ts
    new_actions[:, positive_slice, :] = actions
    new_post_hashes[:, positive_slice, :] = post_hashes
    new_auth_hashes[:, positive_slice, :] = auth_hashes
    new_ip_hashes[:, positive_slice, :] = ip_hashes
    new_product_surface[:, positive_slice] = product_surface
    new_client_app_id[:, positive_slice] = client_app_id
    if is_broadcast is not None:
        new_is_broadcast[:, positive_slice] = is_broadcast
    if trained_candidate_mask is not None:
        new_trained_mask[:, positive_slice] = trained_candidate_mask
    new_post_creation_ts_sec[:, positive_slice] = post_creation_ts_sec
    if new_post_sids is not None and _post_sids is not None:
        new_post_sids[:, positive_slice, :] = _post_sids
    new_continuous_actions[:, positive_slice, :] = continuous_actions
    if categorical_features.shape[2] > 0:
        new_categorical_features[:, positive_slice, :] = categorical_features
    if bool_features.shape[2] > 0:
        new_bool_features[:, positive_slice, :] = bool_features
    if float_features.shape[2] > 0:
        new_float_features[:, positive_slice, :] = float_features
    if int64_features.shape[2] > 0:
        new_int64_features[:, positive_slice, :] = int64_features

    if post_ids is not None:
        new_post_ids = alloc.zeros((batch_size, total_candidate_slots), dtype=post_ids.dtype)
        new_post_ids[:, positive_slice] = post_ids
    else:
        new_post_ids = None
    if promoted_ids is not None:
        new_promoted_ids = alloc.zeros(
            (batch_size, total_candidate_slots), dtype=promoted_ids.dtype
        )
        new_promoted_ids[:, positive_slice] = promoted_ids
    else:
        new_promoted_ids = None
    if line_item_objective is not None:
        new_line_item_objective = alloc.zeros(
            (batch_size, total_candidate_slots), dtype=line_item_objective.dtype
        )
        new_line_item_objective[:, positive_slice] = line_item_objective
    else:
        new_line_item_objective = None
    if safety_label_mask is not None:
        new_safety_label_mask = alloc.zeros(
            (batch_size, total_candidate_slots), dtype=safety_label_mask.dtype
        )
        new_safety_label_mask[:, positive_slice] = safety_label_mask
    else:
        new_safety_label_mask = None
    if search_query_embeddings is not None:
        search_query_embedding_dim = search_query_embeddings.shape[2]
        new_search_query_embeddings = alloc.zeros(
            (batch_size, total_candidate_slots, search_query_embedding_dim), dtype=np.float32
        )
        new_search_query_embeddings[:, positive_slice, :] = search_query_embeddings
    else:
        new_search_query_embeddings = None

    new_embedding: npt.NDArray[np.float32] | None = None
    if embedding is not None:
        new_embedding = alloc.zeros(
            (batch_size, total_candidate_slots, embedding.shape[2]), dtype=embedding.dtype
        )
        new_embedding[:, positive_slice, :] = embedding

    all_indices = np.arange(batch_size)

    def negative_rows(user_idx: int) -> npt.NDArray[np.int64]:
        pool = [i for i in all_indices if user_ids[i] != user_ids[user_idx]]
        pool = pool or [i for i in all_indices if i != user_idx]
        return np.random.choice(
            pool, size=num_negatives_per_example, replace=len(pool) < num_negatives_per_example
        )

    neg_user_indices = np.array([negative_rows(user_idx) for user_idx in range(batch_size)])

    if has_search_query:
        q = search_query_embeddings[:, 0, :]
        q_norm = np.linalg.norm(q, axis=1, keepdims=True).clip(min=1e-8)
        q_normed = q / q_norm
        query_dissimilar = np.ones((batch_size, num_negatives_per_example), dtype=np.bool_)
        for i in range(num_negatives_per_example):
            neg_q = q_normed[neg_user_indices[:, i]]
            cos_sim = (q_normed * neg_q).sum(axis=1)
            query_dissimilar[:, i] = cos_sim < 0.9
    else:
        query_dissimilar = None

    lexical = (
        (lexical_text, lexical_query, lexical_author)
        if clear_negative_word_match
        and lexical_text is not None
        and lexical_query is not None
        and lexical_author is not None
        else None
    )
    new_lexical_text = np.zeros((batch_size, total_candidate_slots), dtype=object)
    new_lexical_query = np.zeros((batch_size, total_candidate_slots), dtype=object)
    new_lexical_author = np.zeros((batch_size, total_candidate_slots), dtype=object)
    author_names = lexical_author_name if lexical is not None else None
    new_lexical_author_name = np.zeros((batch_size, total_candidate_slots), dtype=object)

    def _copy_neg_features(curr_user_idx, start_slot, end_slot, post_src, query_src):
        src_hashes = post_hashes[post_src]
        if negatives_from_trained_rows:
            assert trained_candidate_mask is not None
            src_hashes = np.where(
                trained_candidate_mask[post_src].any(-1)[..., None], src_hashes, 0
            )
        if unserved is not None:
            src_hashes = np.where(unserved[post_src][..., None], 0, src_hashes)
        new_post_hashes[curr_user_idx, start_slot:end_slot, :] = src_hashes
        new_auth_hashes[curr_user_idx, start_slot:end_slot, :] = auth_hashes[post_src]
        new_ip_hashes[curr_user_idx, start_slot:end_slot, :] = ip_hashes[post_src]
        new_impr_ts[curr_user_idx, start_slot:end_slot] = impr_ts[post_src]
        new_product_surface[curr_user_idx, start_slot:end_slot] = product_surface[post_src]
        new_client_app_id[curr_user_idx, start_slot:end_slot] = client_app_id[post_src]
        new_post_creation_ts_sec[curr_user_idx, start_slot:end_slot] = post_creation_ts_sec[
            post_src
        ]
        new_actions[
            curr_user_idx, start_slot:end_slot, action_type_map["ClientTweetRecapNotDwelled"]
        ] = 1
        if post_ids is not None and new_post_ids is not None:
            new_post_ids[curr_user_idx, start_slot:end_slot] = post_ids[post_src]
        if promoted_ids is not None and new_promoted_ids is not None:
            new_promoted_ids[curr_user_idx, start_slot:end_slot] = promoted_ids[post_src]
        if line_item_objective is not None and new_line_item_objective is not None:
            new_line_item_objective[curr_user_idx, start_slot:end_slot] = line_item_objective[
                post_src
            ]
        if safety_label_mask is not None and new_safety_label_mask is not None:
            new_safety_label_mask[curr_user_idx, start_slot:end_slot] = safety_label_mask[post_src]
        if embedding is not None and new_embedding is not None:
            new_embedding[curr_user_idx, start_slot:end_slot, :] = embedding[post_src]
        if search_query_embeddings is not None and new_search_query_embeddings is not None:
            new_search_query_embeddings[curr_user_idx, start_slot:end_slot, :] = (
                search_query_embeddings[query_src, 0:1, :]
            )
        if categorical_features.shape[2] > 0:
            new_categorical_features[curr_user_idx, start_slot:end_slot, :] = categorical_features[
                post_src
            ]
        if bool_features.shape[2] > 0:
            new_bool_features[curr_user_idx, start_slot:end_slot, :] = bool_features[post_src]
        if float_features.shape[2] > 0:
            new_float_features[curr_user_idx, start_slot:end_slot, :] = float_features[post_src]
        if int64_features.shape[2] > 0:
            new_int64_features[curr_user_idx, start_slot:end_slot, :] = int64_features[post_src]
        if new_post_sids is not None and _post_sids is not None:
            new_post_sids[curr_user_idx, start_slot:end_slot, :] = _post_sids[post_src]
        if lexical is not None:
            new_lexical_text[curr_user_idx, start_slot:end_slot] = lexical[0][post_src]
            new_lexical_query[curr_user_idx, start_slot:end_slot] = lexical[1][query_src, 0:1]
            new_lexical_author[curr_user_idx, start_slot:end_slot] = lexical[2][post_src]
        if author_names is not None:
            new_lexical_author_name[curr_user_idx, start_slot:end_slot] = author_names[post_src]

    for i in range(num_negatives_per_example):
        neg_user_idx = neg_user_indices[:, i]
        start_slot = max_candidate_post_action_pairs * (i + 1)
        end_slot = start_slot + max_candidate_post_action_pairs

        if query_dissimilar is not None:
            row_mask = query_dissimilar[:, i]
            if not row_mask.any():
                continue
            neg_user_idx = neg_user_idx[row_mask]
        else:
            row_mask = None

        curr_user_idx = row_mask if row_mask is not None else slice(None)
        _copy_neg_features(
            curr_user_idx, start_slot, end_slot, post_src=neg_user_idx, query_src=curr_user_idx
        )

    if has_search_query:
        block2_start = max_candidate_post_action_pairs * (1 + num_negatives_per_example)
        for i in range(num_negatives_per_example):
            neg_user_idx = neg_user_indices[:, i]
            start_slot = block2_start + max_candidate_post_action_pairs * i
            end_slot = start_slot + max_candidate_post_action_pairs

            if query_dissimilar is not None:
                row_mask = query_dissimilar[:, i]
                if not row_mask.any():
                    continue
                neg_user_idx = neg_user_idx[row_mask]
            else:
                row_mask = None

            curr_user_idx = row_mask if row_mask is not None else slice(None)
            _copy_neg_features(
                curr_user_idx, start_slot, end_slot, post_src=curr_user_idx, query_src=neg_user_idx
            )

    negative_slots = new_post_hashes[:, :, 0] != 0
    negative_slots[:, :max_candidate_post_action_pairs] = False
    if has_search_query and clear_negative_word_match:
        clear_word_match(new_categorical_features, new_float_features, negative_slots)
        clear_author_match(new_categorical_features, new_float_features, negative_slots)
    if has_search_query and lexical is not None:
        compute_word_match(
            new_categorical_features,
            new_float_features,
            negative_slots,
            new_lexical_text,
            new_lexical_query,
            new_lexical_author,
        )
    if has_search_query and author_names is not None:
        compute_author_match(
            new_categorical_features,
            new_float_features,
            negative_slots,
            new_lexical_query,
            new_lexical_author,
            new_lexical_author_name,
        )

    negative_slice = slice(max_candidate_post_action_pairs, total_candidate_slots)
    new_trained_mask[:, negative_slice] = build_trained_candidate_mask(
        new_actions[:, negative_slice].astype(np.bool_, copy=False),
        sample_source,
        np.full(
            (batch_size, total_candidate_slots - max_candidate_post_action_pairs),
            CONVERSION_KEEP_WEB | CONVERSION_KEEP_APP,
            dtype=np.uint8,
        ),
        ads_head_masking=ads_head_masking,
    )
    return PostSeq(
        impr_ts=new_impr_ts,
        actions=new_actions,
        post_hashes=new_post_hashes,
        auth_hashes=new_auth_hashes,
        ip_hashes=new_ip_hashes,
        product_surface=new_product_surface,
        client_app_id=new_client_app_id,
        is_broadcast=new_is_broadcast,
        post_ids=new_post_ids,
        trained_candidate_mask=new_trained_mask,
        **_extend_head_eligible_mask(post_seq, total_candidate_slots),
        **_extend_value_labels(post_seq, (batch_size, total_candidate_slots)),
        conversion_delay_ms=_extend_conversion_delays(
            post_seq, (batch_size, total_candidate_slots)
        ),
        **_extend_distill_targets(post_seq, (batch_size, total_candidate_slots)),
        **_extend_candidate_set_key(post_seq, (batch_size, total_candidate_slots)),
        continuous_actions=new_continuous_actions,
        promoted_ids=new_promoted_ids,
        line_item_objective=new_line_item_objective,
        safety_label_mask=new_safety_label_mask,
        embedding=new_embedding,
        search_query_embeddings=new_search_query_embeddings,
        categorical_features=new_categorical_features,
        bool_features=new_bool_features,
        float_features=new_float_features,
        int64_features=new_int64_features,
        post_creation_ts_sec=new_post_creation_ts_sec,
        post_sids=new_post_sids,
        **_extend_page_record_fields(post_seq, (batch_size, total_candidate_slots)),
        **_extend_feed_position_rank(post_seq, total_candidate_slots),
    )


def apply_global_negative_sampling(
    global_post_ids: npt.NDArray | None,
    global_author_ids: npt.NDArray | None,
    hash_table: HashTable,
    post_seq: PostSeq,
    num_global_negatives_per_example: int,
    batch_size: int,
    global_post_sids: npt.NDArray | None = None,
    *,
    sample_source: npt.NDArray[np.integer] | None = None,
    ads_head_masking: bool = False,
    alloc: ArrayAllocator,
) -> PostSeq:
    if num_global_negatives_per_example == 0:
        return post_seq

    impr_ts = post_seq["impr_ts"]
    actions = post_seq["actions"]
    continuous_actions = post_seq["continuous_actions"]
    post_hashes = post_seq["post_hashes"]
    auth_hashes = post_seq["auth_hashes"]
    ip_hashes = post_seq["ip_hashes"]
    post_ids = post_seq["post_ids"]
    product_surface = post_seq["product_surface"]
    client_app_id = post_seq["client_app_id"]
    is_broadcast = post_seq.get("is_broadcast")
    post_creation_ts_sec = post_seq["post_creation_ts_sec"]
    promoted_ids = post_seq["promoted_ids"]
    line_item_objective = post_seq["line_item_objective"]
    safety_label_mask = post_seq["safety_label_mask"]
    _emb = post_seq.get("embedding")
    embedding: npt.NDArray[np.float32] | None = (
        np.asarray(_emb, dtype=np.float32) if _emb is not None else None
    )
    search_query_embeddings = post_seq["search_query_embeddings"]
    categorical_features = post_seq["categorical_features"]
    bool_features = post_seq["bool_features"]
    float_features = post_seq["float_features"]
    int64_features = post_seq["int64_features"]
    assert global_post_ids is not None
    assert global_author_ids is not None

    original_candidate_slots = post_hashes.shape[1]
    expanded_candidate_slots = original_candidate_slots + num_global_negatives_per_example
    new_post_hashes = alloc.zeros(
        (batch_size, expanded_candidate_slots, post_hashes.shape[2]), dtype=post_hashes.dtype
    )
    new_auth_hashes = alloc.zeros(
        (batch_size, expanded_candidate_slots, auth_hashes.shape[2]), dtype=auth_hashes.dtype
    )
    new_ip_hashes = alloc.zeros(
        (batch_size, expanded_candidate_slots, ip_hashes.shape[2]), dtype=ip_hashes.dtype
    )
    new_product_surface = alloc.zeros(
        (batch_size, expanded_candidate_slots),
        dtype=product_surface.dtype,
    )
    new_client_app_id = alloc.zeros(
        (batch_size, expanded_candidate_slots),
        dtype=client_app_id.dtype,
    )
    new_is_broadcast = alloc.zeros((batch_size, expanded_candidate_slots), dtype=np.bool_)
    _gn_trained_mask = post_seq.get("trained_candidate_mask")
    new_post_creation_ts_sec = alloc.zeros(
        (batch_size, expanded_candidate_slots),
        dtype=post_creation_ts_sec.dtype,
    )
    num_continuous_actions = continuous_actions.shape[2]
    new_continuous_actions = alloc.zeros(
        (batch_size, expanded_candidate_slots, num_continuous_actions),
        dtype=continuous_actions.dtype,
    )

    new_categorical_features = alloc.zeros(
        (batch_size, expanded_candidate_slots, categorical_features.shape[2]),
        dtype=categorical_features.dtype,
    )
    new_bool_features = alloc.zeros(
        (batch_size, expanded_candidate_slots, bool_features.shape[2]), dtype=bool_features.dtype
    )
    new_float_features = alloc.zeros(
        (batch_size, expanded_candidate_slots, float_features.shape[2]),
        dtype=float_features.dtype,
    )
    new_int64_features = alloc.zeros(
        (batch_size, expanded_candidate_slots, int64_features.shape[2]),
        dtype=int64_features.dtype,
    )

    original_slice = slice(0, original_candidate_slots)
    expanded_slice = slice(original_candidate_slots, expanded_candidate_slots)
    new_post_hashes[:, original_slice, :] = post_hashes
    new_auth_hashes[:, original_slice, :] = auth_hashes
    new_ip_hashes[:, original_slice, :] = ip_hashes
    new_product_surface[:, original_slice] = product_surface
    new_client_app_id[:, original_slice] = client_app_id
    if is_broadcast is not None:
        new_is_broadcast[:, original_slice] = is_broadcast
    new_post_creation_ts_sec[:, original_slice] = post_creation_ts_sec
    new_continuous_actions[:, original_slice, :] = continuous_actions
    if categorical_features.shape[2] > 0:
        new_categorical_features[:, original_slice, :] = categorical_features
    if bool_features.shape[2] > 0:
        new_bool_features[:, original_slice, :] = bool_features
    if float_features.shape[2] > 0:
        new_float_features[:, original_slice, :] = float_features
    if int64_features.shape[2] > 0:
        new_int64_features[:, original_slice, :] = int64_features

    _gn_post_sids = post_seq.get("post_sids")
    new_gn_post_sids: np.ndarray | None = None
    if _gn_post_sids is not None:
        new_gn_post_sids = alloc.zeros(
            (batch_size, expanded_candidate_slots, _gn_post_sids.shape[-1]), dtype=np.uint16
        )
        new_gn_post_sids[:, original_slice, :] = _gn_post_sids

    if post_ids is not None:
        new_post_ids = alloc.zeros((batch_size, expanded_candidate_slots), dtype=post_ids.dtype)
        new_post_ids[:, original_slice] = post_ids
    else:
        new_post_ids = None
    if promoted_ids is not None:
        new_promoted_ids = alloc.zeros(
            (batch_size, expanded_candidate_slots), dtype=promoted_ids.dtype
        )
        new_promoted_ids[:, original_slice] = promoted_ids
    else:
        new_promoted_ids = None
    if line_item_objective is not None:
        new_line_item_objective = alloc.zeros(
            (batch_size, expanded_candidate_slots), dtype=line_item_objective.dtype
        )
        new_line_item_objective[:, original_slice] = line_item_objective
    else:
        new_line_item_objective = None
    if safety_label_mask is not None:
        new_safety_label_mask = alloc.zeros(
            (batch_size, expanded_candidate_slots), dtype=safety_label_mask.dtype
        )
        new_safety_label_mask[:, original_slice] = safety_label_mask
    else:
        new_safety_label_mask = None
    if impr_ts is not None:
        new_impr_ts = alloc.zeros((batch_size, expanded_candidate_slots), dtype=impr_ts.dtype)
        new_impr_ts[:, original_slice] = impr_ts
    else:
        new_impr_ts = None
    if actions is not None:
        new_actions = alloc.zeros(
            (batch_size, expanded_candidate_slots, actions.shape[2]), dtype=actions.dtype
        )
        new_actions[:, original_slice, :] = actions
        new_actions[:, expanded_slice, action_type_map["ClientTweetRecapNotDwelled"]] = 1
        new_gn_trained_mask = alloc.ones(
            (batch_size, expanded_candidate_slots, actions.shape[-1]), dtype=np.bool_
        )
        if _gn_trained_mask is not None:
            new_gn_trained_mask[:, original_slice] = _gn_trained_mask
        new_gn_trained_mask[:, expanded_slice] = build_trained_candidate_mask(
            new_actions[:, expanded_slice].astype(np.bool_, copy=False),
            sample_source,
            np.full(
                (batch_size, num_global_negatives_per_example),
                CONVERSION_KEEP_WEB | CONVERSION_KEEP_APP,
                dtype=np.uint8,
            ),
            ads_head_masking=ads_head_masking,
        )
    else:
        new_actions = None
        new_gn_trained_mask = None
        if _gn_trained_mask is not None:
            new_gn_trained_mask = alloc.ones(
                (batch_size, expanded_candidate_slots, _gn_trained_mask.shape[-1]), dtype=np.bool_
            )
            new_gn_trained_mask[:, original_slice] = _gn_trained_mask
    if search_query_embeddings is not None:
        search_query_embedding_dim = search_query_embeddings.shape[2]
        new_search_query_embeddings = alloc.zeros(
            (batch_size, expanded_candidate_slots, search_query_embedding_dim), dtype=np.float32
        )
        new_search_query_embeddings[:, original_slice, :] = search_query_embeddings
        new_search_query_embeddings[:, expanded_slice, :] = search_query_embeddings[:, 0:1, :]
    else:
        new_search_query_embeddings = None

    new_embedding: npt.NDArray[np.float32] | None = None
    if embedding is not None:
        new_embedding = alloc.zeros(
            (batch_size, expanded_candidate_slots, embedding.shape[2]), dtype=embedding.dtype
        )
        new_embedding[:, original_slice, :] = embedding

    user_ctx = categorical_features[:, 0:1, :]
    num_cat = categorical_features.shape[2]
    global_ctx = np.broadcast_to(
        user_ctx, (batch_size, num_global_negatives_per_example, num_cat)
    ).copy()
    new_categorical_features[:, expanded_slice, :] = global_ctx

    random_negative_indices = np.random.choice(
        len(global_post_ids), size=(batch_size, num_global_negatives_per_example), replace=True
    )
    random_post_ids = global_post_ids[random_negative_indices]
    random_auth_ids = global_author_ids[random_negative_indices]
    random_post_hashes = hash_table.get_item_hash(random_post_ids)
    random_auth_hashes = hash_table.get_author_hash(random_auth_ids)
    new_post_hashes[:, expanded_slice] = random_post_hashes
    new_auth_hashes[:, expanded_slice] = random_auth_hashes
    if new_post_ids is not None:
        new_post_ids[:, expanded_slice] = random_post_ids

    if (
        new_gn_post_sids is not None
        and global_post_sids is not None
        and global_post_sids.shape[0] == len(global_post_ids)
    ):
        sampled_sids_raw = global_post_sids[random_negative_indices]
        target_dim = new_gn_post_sids.shape[-1]
        if sampled_sids_raw.shape[-1] >= target_dim:
            sampled_sids_raw = sampled_sids_raw[..., :target_dim]
        else:
            pad = target_dim - sampled_sids_raw.shape[-1]
            sampled_sids_raw = np.pad(
                sampled_sids_raw,
                ((0, 0), (0, 0), (0, pad)),
                constant_values=-1,
            )
        new_gn_post_sids[:, expanded_slice, :] = (sampled_sids_raw + 1).astype(np.uint16)

    new_product_surface[:, expanded_slice] = product_surface[:, 0:1]

    return PostSeq(
        impr_ts=new_impr_ts,
        actions=new_actions,
        post_hashes=new_post_hashes,
        auth_hashes=new_auth_hashes,
        ip_hashes=new_ip_hashes,
        product_surface=new_product_surface,
        client_app_id=new_client_app_id,
        is_broadcast=new_is_broadcast,
        post_ids=new_post_ids,
        trained_candidate_mask=new_gn_trained_mask,
        **_extend_head_eligible_mask(post_seq, expanded_candidate_slots),
        **_extend_value_labels(post_seq, (batch_size, expanded_candidate_slots)),
        conversion_delay_ms=_extend_conversion_delays(
            post_seq, (batch_size, expanded_candidate_slots)
        ),
        **_extend_distill_targets(post_seq, (batch_size, expanded_candidate_slots)),
        **_extend_candidate_set_key(post_seq, (batch_size, expanded_candidate_slots)),
        continuous_actions=new_continuous_actions,
        promoted_ids=new_promoted_ids,
        line_item_objective=new_line_item_objective,
        safety_label_mask=new_safety_label_mask,
        embedding=new_embedding,
        search_query_embeddings=new_search_query_embeddings,
        categorical_features=new_categorical_features,
        bool_features=new_bool_features,
        float_features=new_float_features,
        int64_features=new_int64_features,
        post_creation_ts_sec=new_post_creation_ts_sec,
        post_sids=new_gn_post_sids,
        **_extend_page_record_fields(post_seq, (batch_size, expanded_candidate_slots)),
        **_extend_feed_position_rank(post_seq, expanded_candidate_slots),
    )


_TZ_ENUM_TO_UTC_OFFSET: np.ndarray = np.array(
    [
        0.0,
        -5.0,
        -6.0,
        -8.0,
        -7.0,
        -3.0,
        0.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        3.0,
        3.0,
        9.0,
        5.5,
        8.0,
        9.0,
        7.0,
        7.0,
        4.0,
        3.0,
        8.0,
        8.0,
        11.0,
        -10.0,
        -7.0,
        -5.0,
        -6.0,
        -3.0,
        1.0,
        0.0,
    ],
    dtype=np.float64,
)


_TZ_ENUM_TO_UTC_OFFSET_SEC: list[int] = [int(x * 3600) for x in _TZ_ENUM_TO_UTC_OFFSET]


def compute_local_time_features(
    timestamp_ms: np.ndarray,
    timezone_enum: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    rs = _bg.get_rust_batch_gather()
    if (
        rs is not None
        and timestamp_ms.dtype == np.int64
        and timezone_enum.dtype == np.int16
        and _bg.rust_can_read(timestamp_ms)
        and _bg.rust_can_read(timezone_enum)
        and timestamp_ms.shape == timezone_enum.shape
    ):
        out_hour = np.empty(timestamp_ms.shape, dtype=np.int16)
        out_dow = np.empty(timestamp_ms.shape, dtype=np.int16)
        rs.compute_local_time_features_rs(
            timestamp_ms, timezone_enum, _TZ_ENUM_TO_UTC_OFFSET_SEC, out_hour, out_dow
        )
        return out_hour, out_dow

    tz_clipped = np.clip(timezone_enum, 0, len(_TZ_ENUM_TO_UTC_OFFSET) - 1)
    offset_sec = (_TZ_ENUM_TO_UTC_OFFSET[tz_clipped] * 3600.0).astype(np.int64)
    local_epoch_sec = (timestamp_ms // 1000) + offset_sec

    local_sec_of_day = local_epoch_sec % 86400
    hour = np.clip(local_sec_of_day // 3600, 0, 23).astype(np.int16)

    local_days = local_epoch_sec // 86400
    dow = ((local_days + 3) % 7).astype(np.int16)

    valid = timestamp_ms > 0
    return (
        np.where(valid, hour + 1, np.int16(0)),
        np.where(valid, dow + 1, np.int16(0)),
    )


def compute_time_gap_timestamps(
    history_seq: PostSeq, candidate_seq: PostSeq, num_own_candidates: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hist_ts = history_seq["impr_ts"].astype(np.int64)
    cand_ts = candidate_seq["impr_ts"].astype(np.int64)
    hist_real = history_seq["post_hashes"][..., 0] != 0
    cand_real = candidate_seq["post_hashes"][..., 0] != 0

    no_ts = np.iinfo(np.int64).max
    own_ts = np.where(cand_real & (cand_ts > 0), cand_ts, no_ts)[:, :num_own_candidates]
    request = own_ts.min(axis=1, keepdims=True, initial=no_ts)
    request = np.where(request == no_ts, 0, request)
    hist_counts = hist_real & (hist_ts > 0) & (hist_ts <= request)
    latest = np.where(hist_counts, hist_ts, 0).max(axis=1, keepdims=True, initial=0)
    return (
        np.where(hist_real, request, 0),
        np.where(cand_real, request, 0),
        np.where(cand_real, latest, 0),
    )


def main():
    path = "example_batch.parquet"
    pf = pq.ParquetFile(path)
    arrow_schema = pf.schema_arrow
    excluded_columns = ["productSurfaceSeq", "firstPageSeq"]
    valid_columns = [name for name in arrow_schema.names if name not in excluded_columns]

    it = pf.iter_batches(16, columns=valid_columns)
    rb = next(it)

    user_vocab_size = 100_000
    item_vocab_size = 100_000
    author_vocab_size = 100_000
    INPUT_VOCAB_K = 512
    output_vocab_k = 64

    input_vocab_size = (
        user_vocab_size + item_vocab_size + author_vocab_size + len(action_type_map) + 1
    )

    input_vocab_size = (input_vocab_size + INPUT_VOCAB_K - 1) // INPUT_VOCAB_K * INPUT_VOCAB_K
    output_vocab_size = (
        (len(action_type_map) + output_vocab_k - 1) // output_vocab_k * output_vocab_k
    )

    mparams = {}
    mparams["user_vocab_size"] = user_vocab_size
    mparams["item_vocab_size"] = item_vocab_size
    mparams["author_vocab_size"] = author_vocab_size

    mparams["input_vocab_size"] = input_vocab_size
    mparams["output_vocab_size"] = output_vocab_size
    mparams["num_continuous_actions"] = 8

    input_vocab_size = (
        user_vocab_size + item_vocab_size + author_vocab_size + len(action_type_map) + 1
    )

    input_vocab_size = (input_vocab_size + INPUT_VOCAB_K - 1) // INPUT_VOCAB_K * INPUT_VOCAB_K
    output_vocab_size = (
        (len(action_type_map) + output_vocab_k - 1) // output_vocab_k * output_vocab_k
    )

    mparams["user_hash_scales"] = [196_742_702, 1_852_108_266]
    mparams["user_biases"] = [193_5840_681, 16_7407_236]
    mparams["user_modulus"] = 2_859_568_897
    mparams["item_hash_scales"] = [2_161_410_491, 1_754_358_832]
    mparams["item_biases"] = [1_935_840_681, 167_407_236]
    mparams["item_modulus"] = 2_361_375_383
    mparams["author_hash_scales"] = [371_965_780, 328_930_218]
    mparams["author_biases"] = [139_686_260, 37_755_056]
    mparams["author_modulus"] = 631_860_353

    hash_table = HashTable(
        hash_keys=HashKeys(
            user_id_table_size=mparams["user_vocab_size"],
            user_hash_scales=mparams["user_hash_scales"],
            user_biases=mparams["user_biases"],
            user_modulus=mparams["user_modulus"],
            item_id_table_size=mparams["item_vocab_size"],
            item_hash_scales=mparams["item_hash_scales"],
            item_biases=mparams["item_biases"],
            item_modulus=mparams["item_modulus"],
            author_id_table_size=mparams["author_vocab_size"],
            author_hash_scales=mparams["author_hash_scales"],
            author_biases=mparams["author_biases"],
            author_modulus=mparams["author_modulus"],
        ),
        output_vocab_size=mparams["output_vocab_size"],
    )

    from_record_batch(
        rb,
        1000,
        64,
        4,
        mparams["output_vocab_size"],
        mparams["num_continuous_actions"],
        hash_table,
        include_candidate_post_ids=True,
        alloc=ArrayAllocator(),
    )


if __name__ == "__main__":
    main()
