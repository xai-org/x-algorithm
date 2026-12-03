# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 X.AI Corp.
from __future__ import annotations

import numpy as np
from numpy import typing as npt

from xrex.data.recsys.feature_config import CategoricalFeature, FloatFeature


def _clear_match(
    categorical_features: npt.NDArray,
    float_features: npt.NDArray,
    negative_slots: npt.NDArray[np.bool_],
    exact_match: CategoricalFeature,
    partial_match: FloatFeature,
) -> None:
    if exact_match.value < categorical_features.shape[2]:
        categorical_features[:, :, exact_match.value][negative_slots] = 0
    if partial_match.value < float_features.shape[2]:
        float_features[:, :, partial_match.value][negative_slots] = 0.0


def clear_word_match(
    categorical_features: npt.NDArray,
    float_features: npt.NDArray,
    negative_slots: npt.NDArray[np.bool_],
) -> None:
    _clear_match(
        categorical_features,
        float_features,
        negative_slots,
        CategoricalFeature.exactPhraseSeq,
        FloatFeature.matchedWordFractionSeq,
    )


def clear_author_match(
    categorical_features: npt.NDArray,
    float_features: npt.NDArray,
    negative_slots: npt.NDArray[np.bool_],
) -> None:
    _clear_match(
        categorical_features,
        float_features,
        negative_slots,
        CategoricalFeature.authorHandleExactSeq,
        FloatFeature.authorNameOverlapSeq,
    )


def compute_word_match(
    categorical_features: npt.NDArray,
    float_features: npt.NDArray,
    negative_slots: npt.NDArray[np.bool_],
    texts: np.ndarray,
    queries: np.ndarray,
    authors: np.ndarray,
) -> None:
    exact = CategoricalFeature.exactPhraseSeq.value
    fraction = FloatFeature.matchedWordFractionSeq.value
    if exact >= categorical_features.shape[2] or fraction >= float_features.shape[2]:
        return
    from xai_search_lexical_match import search_lexical_match

    rows, slots = np.nonzero(negative_slots & _is_text(texts) & _is_text(queries))
    valid, fractions, exact_phrase = search_lexical_match(
        queries[rows, slots].tolist(),
        texts[rows, slots].tolist(),
        _texts(authors[rows, slots]),
    )
    valid = np.asarray(valid, dtype=bool)
    rows, slots = rows[valid], slots[valid]
    float_features[rows, slots, fraction] = np.asarray(fractions, dtype=np.float32)[valid]
    categorical_features[rows, slots, exact] = np.asarray(exact_phrase, dtype=bool)[valid] + 1


def compute_author_match(
    categorical_features: npt.NDArray,
    float_features: npt.NDArray,
    negative_slots: npt.NDArray[np.bool_],
    queries: np.ndarray,
    handles: np.ndarray,
    names: np.ndarray,
) -> None:
    exact = CategoricalFeature.authorHandleExactSeq.value
    overlap = FloatFeature.authorNameOverlapSeq.value
    if exact >= categorical_features.shape[2] or overlap >= float_features.shape[2]:
        return
    from xai_search_lexical_match import search_author_match

    rows, slots = np.nonzero(negative_slots & _is_text(queries))
    handle_exact, name_overlap = search_author_match(
        queries[rows, slots].tolist(), _texts(handles[rows, slots]), _texts(names[rows, slots])
    )
    categorical_features[rows, slots, exact] = np.asarray(handle_exact, dtype=bool)
    float_features[rows, slots, overlap] = np.asarray(name_overlap, dtype=np.float32)


def _texts(values: np.ndarray) -> list[str]:
    return [value if isinstance(value, str) else "" for value in values]


def _is_text(values: np.ndarray) -> npt.NDArray[np.bool_]:
    return np.vectorize(lambda value: isinstance(value, str) and bool(value), otypes=[bool])(values)
