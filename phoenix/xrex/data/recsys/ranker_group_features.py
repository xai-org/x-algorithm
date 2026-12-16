# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 X.AI Corp.
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pyarrow as pa

from xrex.data.recsys import id_list_features
from xrex.data.recsys.ad_side_ids import (
    AD_SIDE_ID_BUCKETS,
    AD_SIDE_OBJECTIVES,
    creative_format,
    hash_ad_side_ids,
)
from xrex.data.recsys.feature_config import ADS_COUNT_WINDOWS

KEY = "ranker_group_features"

URL_DOMAIN_BUCKETS = AD_SIDE_ID_BUCKETS
TAXONOMY_BUCKETS = 4096
REQUEST_CONTEXT_VOCAB = 16
CURSOR_DIRECTION_VOCAB = 8

WEB_CONV_COLUMNS: tuple[str, ...] = tuple(f"adsWebConversionCount{w}Seq" for w in ADS_COUNT_WINDOWS)
_WEB_CONV_SCALE = math.log1p(3e6)
_BUDGET_SCALE = 8.0

LONG_TERM_LISTS: tuple[str, ...] = (
    "latest_au_10_7d_BRAND_ENGAGE",
    "latest_au_15_28d_BRAND_ENGAGE",
    "latest_au_30_7d_ENGAGE",
    "latest_au_50_28d_ENGAGE",
    "latest_au_5_28d_DPA_CLICK",
    "latest_au_5_4hr_CLIENT_TWEET_OPEN_LINK",
    "latest_au_5_90d_CLIENT_TWEET_TAKE_SCREENSHOT",
    "latest_au_65_180d_CLIENT_TWEET_CLICK",
    "latest_p_10_7d_CLIENT_TWEET_CLICK",
    "latest_p_10_90d_CLIENT_EXTERNAL_LINK_SESSION",
    "latest_p_10_90d_CLIENT_TWEET_OPEN_LINK",
    "latest_p_15_7d_CLIENT_TWEET_VIDEO_QUALITY_VIEW",
    "latest_p_15_7d_ENGAGE",
    "latest_p_25_28d_CLIENT_TWEET_CLICK",
    "latest_p_30_1d_CLIENT_TWEET_RECAP_DWELLED",
    "latest_p_30_28d_CLIENT_TWEET_VIDEO_QUALITY_VIEW",
    "latest_p_30_28d_ENGAGE",
    "latest_p_50_180d_ENGAGE",
    "latest_p_5_1d_CLIENT_TWEET_CLICK",
    "latest_p_5_1d_CLIENT_TWEET_OPEN_LINK",
    "latest_p_5_28d_DPA_CLICK",
    "latest_p_5_2d_CLIENT_TWEET_CLICK",
    "latest_p_5_4hr_CLIENT_TWEET_OPEN_LINK",
    "latest_p_5_7d_CLIENT_EXTERNAL_LINK_SESSION",
    "latest_p_5_7d_CLIENT_TWEET_OPEN_LINK",
    "latest_p_65_7d_CLIENT_TWEET_RECAP_DWELLED",
    "latest_p_80_28d_CLIENT_TWEET_RECAP_DWELLED",
    "top_au_25_28d_POST_CLICK",
    "top_p_50_28d_LINGER_VIEW",
    "top_p_50_2d_VIEW",
    "top_p_50_7d_LINGER_VIEW",
    "top_cau_10_180d_CONVERSION_CONTENT_VIEW_CLICK_THROUGH",
    "top_cau_10_180d_CONVERSION_PURCHASE_CLICK_THROUGH",
    "top_cau_10_28d_CONVERSION_LANDING_PAGE_CLICK_THROUGH",
    "top_cau_10_28d_CONVERSION_LANDING_PAGE_VIEW_CLICK_THROUGH",
    "top_cau_15_28d_CONVERSION_SESSION_CLICK_THROUGH",
    "top_cau_15_7d_CONVERSION_SESSION_CLICK_THROUGH",
    "top_cau_25_180d_CONVERSION_LANDING_PAGE_CLICK_THROUGH",
    "top_cau_25_180d_CONVERSION_LANDING_PAGE_VIEW_CLICK_THROUGH",
    "top_cau_5_180d_CONVERSION_ADD_TO_CART_CLICK_THROUGH",
    "top_cau_5_180d_CONVERSION_CUSTOM_CLICK_THROUGH",
    "top_cau_5_180d_CONVERSION_OTHER_CLICK_THROUGH",
    "top_cau_5_180d_CONVERSION_SIGN_UP_CLICK_THROUGH",
    "top_cau_5_28d_CONVERSION_PURCHASE_CLICK_THROUGH",
    "top_cau_65_180d_CONVERSION_SESSION_CLICK_THROUGH",
    "top_cp_10_28d_CONVERSION_ALL_CLICK_THROUGH",
    "top_cp_25_180d_CONVERSION_ALL_CLICK_THROUGH",
    "top_cp_5_180d_CONVERSION_PURCHASE_CLICK_THROUGH",
)

_SESSION_ACTIONS: tuple[str, ...] = (
    "BLOCK",
    "CAROUSEL_SWIPE",
    "DETAIL",
    "DPA_CLICK",
    "FAV",
    "LINK_LONG_DWELL",
    "MUTE",
    "NOT_INTERESTED",
    "PROFILE_CLICK",
    "REPORT",
    "URL",
    "VIDEO_COMPLETE",
    "VIDEO_MRC",
    "VIDEO_QUALITY",
)
SESSION_LISTS: tuple[str, ...] = (
    "latest_au_20_5m_AD_SERVE",
    "latest_p_20_5m_AD_SERVE",
    *(f"latest_au_10_10m_AD_{a}" for a in _SESSION_ACTIONS),
)
AGE_SUFFIX = "_AGE_S"
NUM_ENGAGEMENT_LISTS = 31
assert len(LONG_TERM_LISTS) == 48 and len(SESSION_LISTS) == 16
assert all(
    (n.split("_")[1] in ("cau", "cp")) == (i >= NUM_ENGAGEMENT_LISTS)
    for i, n in enumerate(LONG_TERM_LISTS)
)


def list_capacity(name: str) -> int:
    return int(name.split("_")[2])


def list_is_author(name: str) -> bool:
    return name.split("_")[1] in ("au", "cau")


def session_window_s(name: str) -> float:
    token = name.split("_")[3]
    assert token.endswith("m"), name
    return 60.0 * int(token[:-1])


@dataclasses.dataclass(frozen=True)
class _Layout:
    campaign: int = 0
    line_item: int = 1
    url_domain: int = 2
    taxonomy: int = 3
    creative: int = 4
    objective: int = 5
    follow: int = 6
    request_context: int = 7
    cursor_direction: int = 8
    valid: int = 9
    budget: slice = slice(10, 12)
    web_conv: slice = slice(12, 12 + len(WEB_CONV_COLUMNS) + 1)

    @property
    def long_term(self) -> slice:
        start = self.web_conv.stop
        return slice(start, start + 2 * len(LONG_TERM_LISTS))

    @property
    def engagement_lists(self) -> slice:
        return slice(self.long_term.start, self.long_term.start + 2 * NUM_ENGAGEMENT_LISTS)

    @property
    def conversion_lists(self) -> slice:
        return slice(self.engagement_lists.stop, self.long_term.stop)

    @property
    def session(self) -> slice:
        start = self.long_term.stop
        return slice(start, start + 2 * len(SESSION_LISTS))

    @property
    def size(self) -> int:
        return self.session.stop


LAYOUT = _Layout()
NUM_FEATURES = LAYOUT.size

RECORD_COLUMNS: tuple[str, ...] = (
    "campaignIdSeq",
    "lineItemIdSeq",
    "urlDomainIdSeq",
    "adTaxonomyIdSeq",
    "unifiedCardTypeSeq",
    "mediaContentTypeSeq",
    "lineItemObjectiveSeq",
    "lineItemDailyBudgetLocalMicroSeq",
    "isAuthorFollowedByViewerSeq",
    "feedRequestContext",
    "feedCursorDirection",
    *WEB_CONV_COLUMNS,
    id_list_features.COLUMN,
)


def parse_named_lists(
    col: pa.Array | pa.ChunkedArray | None,
    names: tuple[str, ...],
    batch_size: int,
    width: int,
) -> tuple[np.ndarray, np.ndarray]:
    values_out = np.zeros((batch_size, len(names), width), dtype=np.int64)
    len_out = np.zeros((batch_size, len(names)), dtype=np.int32)
    if col is None or not names:
        return values_out, len_out
    if isinstance(col, pa.ChunkedArray):
        col = col.combine_chunks() if col.num_chunks else pa.array([], type=col.type)
        if isinstance(col, pa.ChunkedArray):
            col = col.chunk(0)
    arr: pa.Array = col
    if len(arr) != batch_size:
        raise ValueError(f"{id_list_features.COLUMN}: {len(arr)} rows != batch_size {batch_size}")
    if pa.types.is_null(arr.type) or arr.null_count == len(arr):
        return values_out, len_out
    if not pa.types.is_list(arr.type) and not pa.types.is_large_list(arr.type):
        raise ValueError(f"{id_list_features.COLUMN}: expected List<Struct>, got {arr.type}")

    outer = np.asarray(arr.offsets, dtype=np.int64)
    base = outer[0]
    outer = outer - base
    structs = arr.values.slice(base, outer[-1])
    if len(structs) == 0:
        return values_out, len_out
    struct_row = np.repeat(np.arange(batch_size, dtype=np.int64), np.diff(outer))
    valid = np.ones(len(structs), dtype=np.bool_)
    if arr.null_count:
        valid &= arr.is_valid().to_numpy(zero_copy_only=False)[struct_row]
    if structs.null_count:
        valid &= structs.is_valid().to_numpy(zero_copy_only=False)

    encoded = structs.field("name").dictionary_encode()
    vocab = encoded.dictionary.to_pylist()
    if not vocab:
        return values_out, len_out
    index = {name: i for i, name in enumerate(names)}
    slot_of_vocab = np.asarray([index.get(v, -1) for v in vocab], dtype=np.int64)
    codes = encoded.indices.fill_null(-1).to_numpy(zero_copy_only=False).astype(np.int64)
    slot = np.where(codes >= 0, slot_of_vocab[np.clip(codes, 0, None)], -1)
    valid &= slot >= 0

    lists = structs.field("ids")
    if lists.null_count:
        valid &= lists.is_valid().to_numpy(zero_copy_only=False)
    inner = np.asarray(lists.offsets, dtype=np.int64)
    inner_base = inner[0]
    inner = inner - inner_base
    flat = lists.values.slice(inner_base, inner[-1])
    flat_np = flat.fill_null(0).to_numpy(zero_copy_only=False).astype(np.int64, copy=False)

    take = np.where(valid, np.minimum(np.diff(inner), width), 0)
    sel = np.nonzero(take)[0]
    if len(sel) == 0:
        return values_out, len_out
    rep = take[sel]
    total = int(rep.sum())
    pos = np.arange(total, dtype=np.int64) - np.repeat(np.cumsum(rep) - rep, rep)
    src = np.repeat(inner[sel], rep) + pos
    values_out[np.repeat(struct_row[sel], rep), np.repeat(slot[sel], rep), pos] = flat_np[src]
    len_out[struct_row[sel], slot[sel]] = rep
    return values_out, len_out


def list_match(
    entity_ids: np.ndarray, values: np.ndarray, lengths: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    k = values.shape[-1]
    in_list = np.arange(k, dtype=np.int32) < lengths[..., None]
    eq = (values == entity_ids[..., None]) & in_list & (entity_ids[..., None] != 0)
    return eq.any(-1), eq.argmax(-1)


class RankerGroupFeatureReader:
    def __init__(self) -> None:
        self._lt_width = max(list_capacity(n) for n in LONG_TERM_LISTS)
        self._lt_capacity = np.asarray([list_capacity(n) for n in LONG_TERM_LISTS], np.float32)
        self._lt_author = np.asarray([list_is_author(n) for n in LONG_TERM_LISTS])
        self._ss_width = max(list_capacity(n) for n in SESSION_LISTS)
        self._ss_author = np.asarray([list_is_author(n) for n in SESSION_LISTS])
        self._ss_window = np.asarray([session_window_s(n) for n in SESSION_LISTS], np.float32)
        self._ss_names = (*SESSION_LISTS, *(n + AGE_SUFFIX for n in SESSION_LISTS))

    def read(
        self,
        record_batch: pa.RecordBatch,
        batch_size: int,
        num_slots: int,
        *,
        new_event_mask: np.ndarray,
        padding_mask: np.ndarray,
        tweet_ids: np.ndarray,
        author_ids: np.ndarray,
        impression_timestamps_ms: np.ndarray,
    ) -> np.ndarray:
        names = set(record_batch.schema.names)
        seq_len = new_event_mask.shape[1]
        out = np.zeros((batch_size, num_slots, NUM_FEATURES), dtype=np.float32)
        lay = LAYOUT

        candidate_mask = new_event_mask & padding_mask
        order = np.argsort(~candidate_mask, axis=1, kind="stable")[:, :num_slots]
        slots = order.shape[1]
        valid = np.take_along_axis(candidate_mask, order, 1)
        event_rank = np.take_along_axis(np.cumsum(new_event_mask, axis=1) - 1, order, 1)

        def seq_column(name: str) -> tuple[np.ndarray, np.ndarray] | None:
            if name not in names:
                return None
            col = record_batch.column(name)
            if isinstance(col, pa.ChunkedArray):
                col = col.combine_chunks()
            flat = _flat_values(col)
            present = np.ones(len(flat), np.bool_)
            if flat.null_count:
                present = flat.is_valid().to_numpy(zero_copy_only=False)
                flat = flat.fill_null(False if pa.types.is_boolean(flat.type) else 0)
            values = flat.to_numpy(zero_copy_only=False).reshape(batch_size, -1)
            present = present.reshape(batch_size, -1)
            width = values.shape[1]
            if width == seq_len:
                index, ok = order, valid
            else:
                index, ok = np.clip(event_rank, 0, width - 1), valid & (event_rank < width)
            got = np.take_along_axis(values, index, 1)
            return np.where(ok, got, 0), np.take_along_axis(present, index, 1) & ok

        def ids(name: str) -> np.ndarray:
            got = seq_column(name)
            return (
                np.zeros((batch_size, slots), np.int64) if got is None else got[0].astype(np.int64)
            )

        cand_tweet = np.where(valid, np.take_along_axis(tweet_ids, order, 1), 0).astype(np.int64)
        cand_author = np.where(valid, np.take_along_axis(author_ids, order, 1), 0).astype(np.int64)
        cand_ts = np.take_along_axis(impression_timestamps_ms, order, 1)

        out[:, :slots, lay.valid] = valid
        out[:, :slots, lay.campaign] = hash_ad_side_ids(ids("campaignIdSeq"), AD_SIDE_ID_BUCKETS)
        out[:, :slots, lay.line_item] = hash_ad_side_ids(ids("lineItemIdSeq"), AD_SIDE_ID_BUCKETS)
        out[:, :slots, lay.url_domain] = hash_ad_side_ids(ids("urlDomainIdSeq"), URL_DOMAIN_BUCKETS)
        out[:, :slots, lay.taxonomy] = hash_ad_side_ids(ids("adTaxonomyIdSeq"), TAXONOMY_BUCKETS)
        out[:, :slots, lay.creative] = np.where(
            valid,
            creative_format(ids("unifiedCardTypeSeq"), ids("mediaContentTypeSeq"), cand_ts),
            0,
        )
        out[:, :slots, lay.objective] = np.clip(
            ids("lineItemObjectiveSeq"), 0, AD_SIDE_OBJECTIVES - 1
        )
        out[:, :slots, lay.follow] = ids("isAuthorFollowedByViewerSeq") != 0

        for column, at, vocab in (
            ("feedRequestContext", lay.request_context, REQUEST_CONTEXT_VOCAB),
            ("feedCursorDirection", lay.cursor_direction, CURSOR_DIRECTION_VOCAB),
        ):
            if column in names:
                per_row = record_batch.column(column).fill_null(0).to_numpy(zero_copy_only=False)
                per_row = np.where((per_row >= 0) & (per_row < vocab), per_row, 0)
                out[:, :, at] = per_row[:, None]

        budget = seq_column("lineItemDailyBudgetLocalMicroSeq")
        if budget is not None:
            units = np.maximum(budget[0].astype(np.float64), 0.0) / 1e6
            has = budget[1] & (units > 0)
            out[:, :slots, lay.budget.start] = np.where(
                has, np.log10(1.0 + units) / _BUDGET_SCALE, 0
            )
            out[:, :slots, lay.budget.start + 1] = valid & ~has
        else:
            out[:, :slots, lay.budget.start + 1] = valid

        present_any = np.zeros((batch_size, slots), np.bool_)
        for j, column in enumerate(WEB_CONV_COLUMNS):
            got = seq_column(column)
            if got is None:
                continue
            counts = np.maximum(got[0].astype(np.float64), 0.0)
            out[:, :slots, lay.web_conv.start + j] = np.log1p(counts) / _WEB_CONV_SCALE
            present_any |= got[1]
        out[:, :slots, lay.web_conv.stop - 1] = present_any

        rows, cols = np.nonzero(valid)
        if len(rows) and id_list_features.COLUMN in names:
            lists = record_batch.column(id_list_features.COLUMN)
            post, author = cand_tweet[rows, cols][:, None], cand_author[rows, cols][:, None]

            values, lengths = parse_named_lists(lists, LONG_TERM_LISTS, batch_size, self._lt_width)
            entity = np.where(self._lt_author[None, :], author, post)
            hit, first = list_match(entity, values[rows], lengths[rows])
            feats = np.zeros((len(rows), 2 * len(LONG_TERM_LISTS)), np.float32)
            feats[:, 0::2] = hit
            feats[:, 1::2] = np.where(hit, 1.0 - first / self._lt_capacity[None, :], 0.0)
            out[rows, cols, lay.long_term] = feats

            n = len(SESSION_LISTS)
            values, lengths = parse_named_lists(lists, self._ss_names, batch_size, self._ss_width)
            entity = np.where(self._ss_author[None, :], author, post)
            hit, first = list_match(entity, values[rows, :n], lengths[rows, :n])
            ages = np.take_along_axis(values[rows, n:], first[..., None], axis=-1)[..., 0]
            has_age = first < lengths[rows, n:]
            fresh = np.clip(1.0 - ages / self._ss_window[None, :], 0.0, 1.0)
            feats = np.zeros((len(rows), 2 * n), np.float32)
            feats[:, 0::2] = hit
            feats[:, 1::2] = np.where(hit & has_age, fresh, 0.0)
            out[rows, cols, lay.session] = feats
        return out


def _flat_values(col: pa.Array) -> pa.Array:
    if pa.types.is_fixed_size_list(col.type):
        size = col.type.list_size
        return col.values.slice(col.offset * size, len(col) * size)
    return col.flatten()
