# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 X.AI Corp.
from xrex.data.recsys.entry_token import apply_entry_token
from xrex.data.recsys.recsys_batch import (
    _ENGAGEMENT_COUNT_INT64_INDICES,
    _INT32_MAX,
    _NOTIFICATION_COUNT_INT64_INDICES,
    _TZ_ENUM_TO_UTC_OFFSET,
    ADS_LATE_ENGAGEMENT_COUNTERPART_INDICES,
    ADS_PRODUCT_KEY_HASH_BIAS,
    ADS_PRODUCT_KEY_HASH_BIAS_2,
    ADS_PRODUCT_KEY_HASH_MODULUS,
    ADS_PRODUCT_KEY_HASH_SCALE,
    ADS_PRODUCT_KEY_HASH_SCALE_2,
    ADS_PRODUCT_KEY_TABLE_SIZE,
    APP_EVENT_SLOTS,
    AUTHOR_NSFW_BIT,
    CONVERSION_DELAY_COLUMNS,
    CONVERSION_DELAY_NONE,
    CONVERSION_KEEP_APP,
    CONVERSION_KEEP_WEB,
    EARLY_ACTIONS_COLUMN,
    EMBEDDING_CONFIG,
    HISTORY_APP_VALUES_COLUMN,
    HISTORY_APP_VALUES_KEY,
    HISTORY_APP_VALUES_OPERAND,
    HISTORY_URL_ID_COLUMN,
    LATE_WINDOW_STREAM_ID,
    LEXICAL_AUTHOR_COLUMN,
    LEXICAL_AUTHOR_NAME_COLUMN,
    LEXICAL_QUERY_COLUMN,
    LEXICAL_TEXT_COLUMN,
    PAGE_RECORD_COLUMNS,
    POST_BOOL_FEATURE_LIST,
    POST_BOOL_FEATURE_SIZE,
    POST_CATEGORICAL_FEATURE_LIST,
    POST_CATEGORICAL_FEATURE_SIZE,
    POST_FLOAT_FEATURE_LIST,
    POST_FLOAT_FEATURE_SIZE,
    POST_INT64_FEATURE_LIST,
    POST_INT64_FEATURE_SIZE,
    RANKER_GROUP_FEATURES_KEY,
    SAMPLE_WEIGHT_SEQ_COLUMN,
    STALE_POST_14D_TTL_SEC,
    STALE_POST_30D_TTL_SEC,
    TWITTER_EPOCH_MS,
    ArrayAllocator,
    BoolFeature,
    CandidateDropCounts,
    CandidateNegativeFilter,
    CandidateNegativeMode,
    CandidateTruncationCounts,
    CategoricalFeature,
    EmbeddingLookupFn,
    EmbeddingType,
    FloatFeature,
    HashTable,
    Int64Feature,
    PostEmbeddingTable,
    PostSeq,
    RankerGroupFeatureReader,
    RecsysFeaturesBatch,
    _apply_candidate_negative_filter,
    _attach_dpa_sid_levels,
    _bool_col_as_categorical,
    _candidate_set_key,
    _col,
    _col_null_filled,
    _drop_click_only_long_dwell,
    _extract_user_features,
    _history_arrays,
    _is_reply,
    _list_values,
    _nested_list_values,
    _nullable_i64_col,
    _post_nsfw_labels,
    _read_app_event_slots,
    _read_conversion_delays,
    _read_embedding_seq,
    _read_feed_position,
    _read_search_teacher_logits,
    _read_string_slots,
    _read_teacher_probs,
    _read_unserved,
    _read_value_labels,
    _warn_once_on_zeroed_history_ads,
    action_type_map,
    action_type_map_raw,
    ad_side,
    apply_global_negative_sampling,
    apply_late_engagement_labels,
    apply_negative_sampling,
    build_head_eligible_mask,
    build_trained_candidate_mask,
    compute_post_unexplored_labels,
    compute_time_gap_timestamps,
    dump_keep_sample_weights,
    empty_page_record_arrays,
    enum,
    feed_position_rank,
    history_id_lists,
    history_stats_from_batch,
    id_list_features,
    long_term_author_profile,
    np,
    npt,
    pa,
    rank_logger,
    read_ad_side_seq,
    read_ads_count_buckets,
    read_ads_ctr_buckets,
    reply_features,
    teacher_ad,
    time,
    typing,
    value_label_dtypes,
)


def _extract_feature_columns(
    record_batch: pa.RecordBatch,
    feature_list: list[str],
    batch_size: int,
    dtype: type[np.generic],
    *,
    alloc: ArrayAllocator,
) -> dict[str, npt.NDArray]:
    out: dict[str, npt.NDArray] = {}
    for col_name in feature_list:
        if col_name in record_batch.schema.names:
            out[col_name] = _col(record_batch, col_name, batch_size, dtype, alloc=alloc)
    return out


def _stack_features(
    raw_cols: dict[str, npt.NDArray],
    feature_enum: type[enum.IntEnum],
    indices: npt.NDArray[np.intp],
    user_idx: int,
    dest: npt.NDArray,
    dest_slice: tuple,
) -> None:
    for feat in feature_enum:
        if feat.name in raw_cols:
            dest[dest_slice + (feat.value,)] = raw_cols[feat.name][user_idx, indices]


def compute_local_time_features(
    timestamp_ms: np.ndarray,
    timezone_enum: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    tz_clipped = np.clip(timezone_enum, 0, len(_TZ_ENUM_TO_UTC_OFFSET) - 1)
    offset_hours = _TZ_ENUM_TO_UTC_OFFSET[tz_clipped]
    local_epoch_sec = (timestamp_ms / 1000.0) + (offset_hours * 3600.0)

    local_sec_of_day = np.mod(local_epoch_sec, 86400.0)
    hour = np.clip((local_sec_of_day / 3600.0).astype(np.int16), 0, 23)

    local_days = np.floor(local_epoch_sec / 86400.0).astype(np.int64)
    dow = np.mod(local_days + 3, 7).astype(np.int16)

    valid = timestamp_ms > 0
    return (
        np.where(valid, hour + 1, 0).astype(np.int16),
        np.where(valid, dow + 1, 0).astype(np.int16),
    )


def from_record_batch_legacy(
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
) -> RecsysFeaturesBatch:
    if teacher_ad_emb_dim and not (
        teacher_ad_emb_hist or teacher_ad_emb_cand or teacher_ad_emb_hist_exact
    ):
        raise ValueError(
            "teacher_ad_emb_dim needs teacher_ad_emb_hist or teacher_ad_emb_cand, or "
            "teacher_ad_emb_hist_exact"
        )
    if (
        teacher_ad_emb_dim
        and teacher_ad_emb_cand
        and (num_negatives_per_example or num_global_negatives_per_example)
    ):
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
    if read_ads_engagement_counts and (
        num_negatives_per_example or num_global_negatives_per_example
    ):
        raise ValueError(
            "read_ads_engagement_counts aligns count slots with candidates; negatives are unsupported"
        )
    if read_ads_ctr_features and (num_negatives_per_example or num_global_negatives_per_example):
        raise ValueError(
            "read_ads_ctr_features aligns CTR slots with candidates; negatives are unsupported"
        )
    if ranker_group_reader is not None and (
        num_negatives_per_example
        or num_global_negatives_per_example
        or (
            candidate_negative_filter is not None
            and candidate_negative_filter != CandidateNegativeFilter.NONE
        )
    ):
        raise ValueError(
            "ranker_group_reader fills the impressed candidate slots in record order; negatives "
            "and candidate_negative_filter are unsupported"
        )
    if read_ad_side_ids and (num_negatives_per_example or num_global_negatives_per_example):
        raise ValueError(
            "read_ad_side_ids fills real candidate slots only; negatives are unsupported"
        )
    if per_candidate_sample_weight and dump_keep_rate_per_10000 is not None:
        raise ValueError(
            "per_candidate_sample_weight does not combine with dump_keep_rate_per_10000"
        )
    start = time.time()
    batch_size = record_batch.num_rows

    user_ids = record_batch.column("userId").to_numpy(zero_copy_only=False)
    tweet_ids = _col(record_batch, "tweetIdSeq", batch_size, np.int64, alloc=alloc)
    author_ids = _col(record_batch, "authorIdSeq", batch_size, np.int64, alloc=alloc)
    impression_timestamps_ms = _col(
        record_batch, "impressedTimeMsSeq", batch_size, np.int64, alloc=alloc
    )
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
            key: _col(record_batch, column, batch_size, dtype, fill, alloc=alloc)
            for key, (column, dtype, fill) in PAGE_RECORD_COLUMNS.items()
        }
        page_columns["rl_served_slot"] = np.where(
            page_record[:, None], page_columns["rl_served_slot"], np.int32(-1)
        )
        page_columns["rl_impressed"] = impression_timestamps_ms > 0
    product_surface = _col(record_batch, "productSurfaceSeq", batch_size, np.int32, alloc=alloc)
    new_event_mask = _col(record_batch, "newEventMask", batch_size, np.bool_, alloc=alloc)
    padding_mask = _col(record_batch, "paddingMask", batch_size, np.bool_, alloc=alloc)
    impressed_candidates: npt.NDArray[np.bool_] | None = None
    if drop_unimpressed_candidates:
        impressed_candidates = impression_timestamps_ms > 0
        if drop_counts is not None:
            candidate_rows = new_event_mask & padding_mask
            drop_counts.add(
                int(candidate_rows.sum()), int((candidate_rows & ~impressed_candidates).sum())
            )
    promoted_ids = _col(record_batch, "promotedIdSeq", batch_size, np.int64, alloc=alloc)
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
        line_item_objective = _col(
            record_batch, "lineItemObjectiveSeq", batch_size, np.int16, alloc=alloc
        )
    else:
        line_item_objective = alloc.zeros(promoted_ids.shape, dtype=np.int16)
    if "safetyLabelMaskSeq" in record_batch.schema.names:
        safety_label_mask = _col(
            record_batch, "safetyLabelMaskSeq", batch_size, np.int64, alloc=alloc
        )
    else:
        safety_label_mask = alloc.zeros(promoted_ids.shape, dtype=np.int64)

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
    flat_action = _nested_list_values(action_col).to_numpy(zero_copy_only=False)
    actions = alloc.copy(flat_action.reshape(batch_size, -1, output_vocab_size), np.bool_)
    actions = typing.cast(npt.NDArray[np.bool_], actions)

    if "continuousActionValuesSeqSeq" in record_batch.schema.names:
        continuous_values_col = record_batch.column("continuousActionValuesSeqSeq")
        flat_values = _nested_list_values(continuous_values_col).to_numpy(zero_copy_only=False)
        assert continuous_values_col.type.value_type.list_size == num_continuous_actions, (
            f"num_continuous_actions ({num_continuous_actions}) != record_batch continuous action size ({continuous_values_col.type.value_type.list_size})"
        )
        continuous_actions = alloc.copy(
            flat_values.reshape(batch_size, -1, num_continuous_actions), np.float32
        )
    else:
        seq_len = actions.shape[1]
        continuous_actions = alloc.zeros(
            (batch_size, seq_len, num_continuous_actions), dtype=np.float32
        )

    if ld_label_exclude_clicks:
        _drop_click_only_long_dwell(actions, continuous_actions, new_event_mask)

    value_labels = _read_value_labels(
        record_batch, (batch_size, actions.shape[1]), aux_value_events, promoted_ids=promoted_ids
    )
    history_app_values: dict[str, np.ndarray] = {}
    app_event_values: np.ndarray | None = None
    if HISTORY_APP_VALUES_OPERAND in aux_value_events:
        history_app_values[HISTORY_APP_VALUES_KEY] = alloc.zeros(
            (batch_size, max_history_post_action_pairs, APP_EVENT_SLOTS), dtype=np.float32
        )
        app_event_values = _read_app_event_slots(
            record_batch, HISTORY_APP_VALUES_COLUMN, (batch_size, actions.shape[1])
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
    conversion_delays = _read_conversion_delays(record_batch, (batch_size, actions.shape[1]))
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
        _read_search_teacher_logits(record_batch, (batch_size, actions.shape[1]), alloc=alloc)
        if search_distill
        else None
    )

    if "clientAppIdSeq" in record_batch.schema.names:
        client_app_id = _col(record_batch, "clientAppIdSeq", batch_size, np.int32, alloc=alloc)
    else:
        seq_len = actions.shape[1]
        client_app_id = alloc.zeros((batch_size, seq_len), dtype=np.int32)
    feed_position = (
        _read_feed_position(record_batch, actions.shape[:2], alloc) if read_feed_position else None
    )
    if "isBroadcastSeq" in record_batch.schema.names:
        is_broadcast = _col(record_batch, "isBroadcastSeq", batch_size, np.bool_, alloc=alloc)
    else:
        is_broadcast = alloc.zeros(actions.shape[:2], dtype=np.bool_)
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
        early_counterparts = None
        late_rows = np.asarray(sample_source).reshape(-1) == LATE_WINDOW_STREAM_ID
        if late_rows.any() and EARLY_ACTIONS_COLUMN in record_batch.schema.names:
            early_col = record_batch.column(EARLY_ACTIONS_COLUMN)
            take = late_rows & early_col.is_valid().to_numpy(zero_copy_only=False)
            early_counterparts = actions[:, :, ADS_LATE_ENGAGEMENT_COUNTERPART_INDICES]
            if take.any():
                flat_early = _nested_list_values(early_col.filter(pa.array(take)))
                early_counterparts[take] = (
                    flat_early.fill_null(False)
                    .to_numpy(zero_copy_only=False)
                    .reshape(-1, *actions.shape[1:])[:, :, ADS_LATE_ENGAGEMENT_COUNTERPART_INDICES]
                    .astype(np.bool_)
                )
        apply_late_engagement_labels(actions, early_counterparts, sample_source, new_event_mask)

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
        actions[:, :, post_unexplored_idx] = np.where(
            new_event_mask, post_unexplored, actions[:, :, post_unexplored_idx]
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
        record_batch, POST_CATEGORICAL_FEATURE_LIST, batch_size, np.int16, alloc=alloc
    )
    hist_raw_bool = _extract_feature_columns(
        record_batch, POST_BOOL_FEATURE_LIST, batch_size, np.bool_, alloc=alloc
    )
    hist_raw_float = _extract_feature_columns(
        record_batch, POST_FLOAT_FEATURE_LIST, batch_size, np.float32, alloc=alloc
    )
    hist_raw_int64 = _extract_feature_columns(
        record_batch, POST_INT64_FEATURE_LIST, batch_size, np.int64, alloc=alloc
    )

    cand_raw_categorical = _extract_feature_columns(
        record_batch, POST_CATEGORICAL_FEATURE_LIST, batch_size, np.int16, alloc=alloc
    )
    cand_raw_bool = _extract_feature_columns(
        record_batch, POST_BOOL_FEATURE_LIST, batch_size, np.bool_, alloc=alloc
    )
    cand_raw_float = _extract_feature_columns(
        record_batch, POST_FLOAT_FEATURE_LIST, batch_size, np.float32, alloc=alloc
    )
    cand_raw_int64 = _extract_feature_columns(
        record_batch, POST_INT64_FEATURE_LIST, batch_size, np.int64, alloc=alloc
    )
    if not reply_parent_mode:
        _attach_dpa_sid_levels(
            record_batch,
            batch_size,
            impression_timestamps_ms.shape[1],
            (hist_raw_int64, cand_raw_int64),
        )
    else:
        for raw in (hist_raw_int64, cand_raw_int64):
            for idx in _NOTIFICATION_COUNT_INT64_INDICES:
                raw.pop(Int64Feature(idx).name, None)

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
    cand_raw_categorical["isReplySeq"] = _is_reply(record_batch, (batch_size, actions.shape[1]))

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
                actions,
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

    history_post_ids = alloc.zeros(hist_shape_2d, dtype=tweet_ids.dtype)
    history_auth_ids = alloc.zeros(hist_shape_2d, dtype=author_ids.dtype)
    history_impr_ts = alloc.zeros(hist_shape_2d, dtype=np.int32)
    history_product_surface = alloc.zeros(hist_shape_2d, dtype=np.int32)
    history_client_app_id = alloc.zeros(hist_shape_2d, dtype=np.int32)
    history_post_creation_ts_sec = alloc.zeros(hist_shape_2d, dtype=np.int32)
    history_safety_label_mask = alloc.zeros(hist_shape_2d, dtype=np.int64)
    history_actions = alloc.zeros(hist_shape_3d, dtype=actions.dtype)
    history_continuous_actions = alloc.zeros(hist_shape_3d_continuous, dtype=np.float32)

    hist_categorical_features = alloc.zeros(
        (batch_size, max_history_post_action_pairs, POST_CATEGORICAL_FEATURE_SIZE),
        dtype=np.int16,
    )
    hist_bool_features = alloc.zeros(
        (batch_size, max_history_post_action_pairs, POST_BOOL_FEATURE_SIZE), dtype=np.bool_
    )
    hist_float_features = alloc.zeros(
        (batch_size, max_history_post_action_pairs, POST_FLOAT_FEATURE_SIZE),
        dtype=np.float32,
    )
    hist_int64_features = alloc.zeros(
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
    candidate_actions = alloc.zeros(cand_shape_3d, dtype=actions.dtype)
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
    for user_idx in range(batch_size):
        user_new_event_mask = new_event_mask[user_idx]
        user_padding_mask = padding_mask[user_idx]
        user_history_indices = np.where(~user_new_event_mask & user_padding_mask)[0]
        num_history = min(len(user_history_indices), max_history_post_action_pairs)

        if num_history > 0:
            hslice = (user_idx, slice(0, num_history))
            dslice = (user_idx, user_history_indices[-num_history:])

            history_post_ids[*hslice] = tweet_ids[*dslice]
            history_auth_ids[*hslice] = author_ids[*dslice]
            if history_url is not None:
                for k, column in enumerate(url_columns):
                    if column is not None:
                        for dst, src in zip(history_url, column, strict=True):
                            dst[*hslice, k] = src[*dslice]
            if history_post_sids is not None and semantic_ids_full_raw is not None:
                _src = semantic_ids_full_raw[*dslice]
                _w = min(_src.shape[-1], history_post_sids.shape[-1])
                history_post_sids[*hslice, :_w] = (_src[..., :_w] + 1).astype(np.uint16)
            ts_values = impression_timestamps_ms[*dslice] / 1000
            ts_values = np.nan_to_num(ts_values, nan=0.0, posinf=0.0, neginf=0.0)
            ts_values = np.clip(ts_values, -2147483648, 2147483647)
            history_impr_ts[*hslice] = ts_values.astype(np.int32)
            history_product_surface[*hslice] = product_surface[*dslice]
            history_client_app_id[*hslice] = client_app_id[*dslice]
            history_post_creation_ts_sec[*hslice] = post_creation_ts_sec[*dslice]
            history_safety_label_mask[*hslice] = safety_label_mask[*dslice]
            history_actions[*hslice, :] = actions[*dslice, :]
            history_continuous_actions[*hslice, :] = continuous_actions[*dslice, :]
            if teacher_ad_hist_pos is not None:
                teacher_ad_hist_pos[*hslice] = user_history_indices[-num_history:]
            if app_event_values is not None:
                history_app_values[HISTORY_APP_VALUES_KEY][*hslice, :] = app_event_values[
                    *dslice, :
                ]

            src_indices = user_history_indices[-num_history:]
            _stack_features(
                hist_raw_categorical,
                CategoricalFeature,
                src_indices,
                user_idx,
                hist_categorical_features,
                hslice,
            )
            _stack_features(
                hist_raw_bool,
                BoolFeature,
                src_indices,
                user_idx,
                hist_bool_features,
                hslice,
            )
            _stack_features(
                hist_raw_float,
                FloatFeature,
                src_indices,
                user_idx,
                hist_float_features,
                hslice,
            )
            _stack_features(
                hist_raw_int64,
                Int64Feature,
                src_indices,
                user_idx,
                hist_int64_features,
                hslice,
            )

    num_positive_per_user = np.full(batch_size, max_candidate_post_action_pairs, dtype=np.int32)

    for user_idx in range(batch_size):
        user_new_event_mask = new_event_mask[user_idx]
        user_padding_mask = padding_mask[user_idx]
        all_candidate_indices = np.where(user_new_event_mask & user_padding_mask)[0]
        cand_offset = all_candidate_indices[0] if len(all_candidate_indices) > 0 else 0
        if impressed_candidates is not None:
            all_candidate_indices = all_candidate_indices[
                impressed_candidates[user_idx, all_candidate_indices]
            ]

        if (
            candidate_negative_filter is not None
            and candidate_negative_filter != CandidateNegativeFilter.NONE
            and len(all_candidate_indices) > 0
        ):
            is_positive = _apply_candidate_negative_filter(
                candidate_negative_filter,
                actions[user_idx, all_candidate_indices, :],
                continuous_actions[user_idx, all_candidate_indices, :],
            )
            pos_indices = all_candidate_indices[is_positive]
            neg_indices = all_candidate_indices[~is_positive]
            if candidate_negative_mode == CandidateNegativeMode.FILTER:
                user_candidate_indices = pos_indices
            else:
                user_candidate_indices = np.concatenate([pos_indices, neg_indices])
            num_pos = min(len(pos_indices), max_candidate_post_action_pairs)
            num_positive_per_user[user_idx] = num_pos
        else:
            user_candidate_indices = all_candidate_indices

        num_candidates = min(len(user_candidate_indices), max_candidate_post_action_pairs)
        if len(user_candidate_indices) > num_candidates:
            truncated_rows += 1
            truncated_candidates += len(user_candidate_indices) - num_candidates

        if num_candidates > 0:
            cslice = (user_idx, slice(0, num_candidates))
            dslice = (user_idx, user_candidate_indices[:num_candidates])

            candidate_post_ids[*cslice] = tweet_ids[*dslice]
            candidate_auth_ids[*cslice] = author_ids[*dslice]
            if candidate_post_sids is not None and semantic_ids_full_raw is not None:
                _src = semantic_ids_full_raw[*dslice]
                _w = min(_src.shape[-1], candidate_post_sids.shape[-1])
                candidate_post_sids[*cslice, :_w] = (_src[..., :_w] + 1).astype(np.uint16)
            ts_values = feature_timestamps_ms[*dslice] / 1000
            ts_values = np.nan_to_num(ts_values, nan=0.0, posinf=0.0, neginf=0.0)
            ts_values = np.clip(ts_values, -2147483648, 2147483647)
            candidate_impr_ts[*cslice] = ts_values.astype(np.int32)
            candidate_product_surface[*cslice] = product_surface[*dslice]
            candidate_client_app_id[*cslice] = client_app_id[*dslice]
            candidate_is_broadcast[*cslice] = is_broadcast[*dslice]
            if candidate_feed_position is not None and feed_position is not None:
                candidate_feed_position[*cslice] = feed_position[*dslice]
            if conversion_keep_bits is not None:
                candidate_trained_actions_bits[*cslice] = conversion_keep_bits[*dslice]
            if conversion_eligible_types is not None:
                candidate_eligible_types[*cslice] = conversion_eligible_types[*dslice]
            for key, values in page_columns.items():
                candidate_page[key][*cslice] = values[*dslice]
            candidate_post_creation_ts_sec[*cslice] = post_creation_ts_sec[*dslice]
            candidate_actions[*cslice] = actions[*dslice, :]
            candidate_continuous_actions[*cslice] = continuous_actions[*dslice, :]
            for key, values in value_labels.items():
                candidate_value_labels[key][*cslice] = values[*dslice]
            if candidate_ad_side is not None:
                candidate_ad_side[*cslice] = ad_side_seq[*dslice]
            candidate_conversion_delays[*cslice] = conversion_delays[*dslice, :]
            for column, values in lexical_strings.items():
                candidate_lexical_strings[column][*cslice] = values[*dslice]
            if teacher_probs is not None:
                candidate_teacher_probs["teacher_probs"][*cslice] = teacher_probs[*dslice, :]
            candidate_unserved[*cslice] = unserved[*dslice]
            if search_teacher_logits is not None:
                candidate_search_teacher_logits["search_teacher_logits"][*cslice] = (
                    search_teacher_logits[*dslice, :]
                )
            candidate_promoted_ids[*cslice] = promoted_ids[*dslice]
            if teacher_ad_cand_pos is not None:
                teacher_ad_cand_pos[*cslice] = user_candidate_indices[:num_candidates]
            if candidate_sample_weight is not None and sample_weight_seq is not None:
                candidate_sample_weight[*cslice] = sample_weight_seq[*dslice]
            candidate_line_item_objective[*cslice] = line_item_objective[*dslice]
            candidate_safety_label_mask[*cslice] = safety_label_mask[*dslice]
            if candidate_positions is not None and cand_positions_aligned is not None:
                cand_positions_aligned[*cslice] = candidate_positions[*dslice]
            if (
                candidate_search_query_embeddings is not None
                and search_query_embeddings is not None
            ):
                candidate_search_query_embeddings[user_idx, :num_candidates, :] = (
                    search_query_embeddings[user_idx, :num_candidates, :]
                )

            if impressed_candidates is not None or (
                candidate_negative_filter is not None
                and candidate_negative_filter != CandidateNegativeFilter.NONE
            ):
                emb_indices = user_candidate_indices[:num_candidates] - cand_offset

                if candidate_embedding is not None and embedding_raw is not None:
                    candidate_embedding[user_idx, :num_candidates, :] = 0
                    valid_emb = emb_indices < max_candidates_for_embeddings
                    if valid_emb.any():
                        candidate_embedding[user_idx, np.where(valid_emb)[0], :] = embedding_raw[
                            user_idx, emb_indices[valid_emb], :
                        ]

                if (
                    candidate_search_query_embeddings is not None
                    and search_query_embeddings is not None
                ):
                    sqe_limit = search_query_embeddings.shape[1]
                    valid_sqe = emb_indices < sqe_limit
                    candidate_search_query_embeddings[user_idx, :num_candidates, :] = 0
                    if valid_sqe.any():
                        candidate_search_query_embeddings[user_idx, np.where(valid_sqe)[0], :] = (
                            search_query_embeddings[user_idx, emb_indices[valid_sqe], :]
                        )

            src_indices = user_candidate_indices[:num_candidates]
            _stack_features(
                cand_raw_categorical,
                CategoricalFeature,
                src_indices,
                user_idx,
                cand_categorical_features,
                cslice,
            )
            _stack_features(
                cand_raw_bool,
                BoolFeature,
                src_indices,
                user_idx,
                cand_bool_features,
                cslice,
            )
            _stack_features(
                cand_raw_float,
                FloatFeature,
                src_indices,
                user_idx,
                cand_float_features,
                cslice,
            )
            _stack_features(
                cand_raw_int64,
                Int64Feature,
                src_indices,
                user_idx,
                cand_int64_features,
                cslice,
            )
            for _slot, _col_arr in reply_cand_int64_cols.items():
                cand_int64_features[*cslice, _slot] = _col_arr[*dslice]
            for _slot, _col_arr in reply_cand_categorical_cols.items():
                cand_categorical_features[*cslice, _slot] = _col_arr[*dslice]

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

    _saturate_idx = _ENGAGEMENT_COUNT_INT64_INDICES + (
        reply_features.REPLY_SATURATE_INT64_INDICES
        if reply_parent_mode
        else _NOTIFICATION_COUNT_INT64_INDICES
    )
    for _ec_idx in _saturate_idx:
        np.clip(
            hist_int64_features[:, :, _ec_idx],
            0,
            _INT32_MAX,
            out=hist_int64_features[:, :, _ec_idx],
        )
        np.clip(
            cand_int64_features[:, :, _ec_idx],
            0,
            _INT32_MAX,
            out=cand_int64_features[:, :, _ec_idx],
        )

    _dpa_idx = Int64Feature.firstDpaProductKey.value

    def _hash_dpa_keys(keys: npt.NDArray[np.int64], scale: int, bias: int) -> npt.NDArray:
        hashed = (
            (keys * scale + bias) % ADS_PRODUCT_KEY_HASH_MODULUS % (ADS_PRODUCT_KEY_TABLE_SIZE - 1)
        ) + 1
        return np.where(keys == 0, 0, hashed)

    _dpa_idx2 = Int64Feature.firstDpaProductKeyHash2.value
    for _dpa_arr in (hist_int64_features, cand_int64_features):
        _dpa_keys = _dpa_arr[:, :, _dpa_idx].copy()
        _dpa_arr[:, :, _dpa_idx2] = _hash_dpa_keys(
            _dpa_keys, ADS_PRODUCT_KEY_HASH_SCALE_2, ADS_PRODUCT_KEY_HASH_BIAS_2
        )
        _dpa_arr[:, :, _dpa_idx] = _hash_dpa_keys(
            _dpa_keys, ADS_PRODUCT_KEY_HASH_SCALE, ADS_PRODUCT_KEY_HASH_BIAS
        )

    if zero_stale_post_14d_candidate_counts:
        ttl_sec = np.int64(STALE_POST_30D_TTL_SEC if stale_post_30d else STALE_POST_14D_TTL_SEC)
        original_age_sec = candidate_impr_ts.astype(
            np.int64
        ) - candidate_post_creation_ts_sec.astype(np.int64)
        stale_post_14d = (
            (candidate_impr_ts > 0)
            & (candidate_post_creation_ts_sec > 0)
            & (original_age_sec > ttl_sec)
        )
        for _ec_idx in _ENGAGEMENT_COUNT_INT64_INDICES:
            cand_int64_features[:, :, _ec_idx] = np.where(
                stale_post_14d, 0, cand_int64_features[:, :, _ec_idx]
            )
        if cand_bool_features.shape[2] > BoolFeature.isStalePost14d.value:
            cand_bool_features[:, :, BoolFeature.isStalePost14d.value] = stale_post_14d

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

    user_ip_ids = np.zeros(batch_size, dtype=np.int64)
    for user_idx in range(batch_size):
        for ip_arr in (candidate_ip_ids, history_ip_ids):
            row = ip_arr[user_idx]
            nonzero = np.nonzero(row)[0]
            if len(nonzero) > 0:
                user_ip_ids[user_idx] = row[nonzero[-1]]
                break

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
        dump_keep_sample_weights(actions, new_event_mask, dump_keep_rate_per_10000)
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
