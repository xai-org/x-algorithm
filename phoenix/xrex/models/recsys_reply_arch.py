# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 X.AI Corp.
from __future__ import annotations

import math
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt

from xai_proto import recsys_pb2
from xrex.data.recsys.constants import engagement_to_ids
from xrex.models.normalization import rms_normalize

if TYPE_CHECKING:
    from xrex.data.recsys.recsys_batch import RecsysFeaturesBatch
    from xrex.models.recsys_reply_two_tower_v2_model import RecsysReplyTwoTowerV2Model

ALLOWED_ARCH_MODES: tuple[str, ...] = (
    "two_tower",
    "cross_set_ple",
)
SMALL_FAN_IN_FLOOR = 32
DWELL_BUCKETS = 24
SURFACE_VOCAB = 16

_NUM_PLE_GROUPS = 6
_PLE_DWELL_GROUP = 4
_PLE_OTHER_GROUP = 5
_PLE_GROUP_ENGAGEMENTS: tuple[tuple[str, ...], ...] = (
    ("IsFavorited",),
    ("IsReplied",),
    (
        "IsRetweeted",
        "IsQuoted",
        "IsShared",
        "IsSharedViaCopyLink",
        "IsSharedViaDirectMessage",
        "IsBookmarked",
    ),
    (
        "IsNotInterestedIn",
        "IsMuteAuthor",
        "IsBlockAuthor",
        "IsReported",
    ),
    (
        "IsRecapDwelled",
        "IsRecapNotDwelled",
        "IsVideoQualityViewed",
    ),
)

_HEAD_BIAS_PRIORS: tuple[tuple[str, float], ...] = (
    ("IsRecapDwelled", 0.85),
    ("IsRecapNotDwelled", -0.85),
    ("IsClicked", -3.6),
    ("IsFavorited", -4.55),
    ("IsVideoQualityViewed", -4.8),
    ("IsProfileClicked", -5.2),
    ("IsReplied", -7.4),
    ("IsRetweeted", -8.3),
)


class ReplyUserInputs(NamedTuple):
    user_vec: jax.Array
    user_cat: jax.Array
    focal_in: jax.Array
    focal_item: jax.Array
    hist_tokens: jax.Array
    recency: jax.Array
    hist_dwell_bucket: jax.Array
    hist_surface: jax.Array


class ReplyCandidateInputs(NamedTuple):
    cand_item: jax.Array
    cand_parts: dict[str, jax.Array]
    cand_num_norm: jax.Array
    cand_bag_norm: jax.Array
    cand_author_scalars: jax.Array
    candidate_mask: jax.Array


class _SemanticTokens(NamedTuple):
    tok_post: jax.Array
    tok_author: jax.Array
    tok_counts: jax.Array
    tok_pair: jax.Array
    tok_focal: jax.Array
    tok_viewer: jax.Array
    tok_interact_u: jax.Array
    tok_interact_f: jax.Array
    tok_viewer_b: jax.Array
    tok_focal_b: jax.Array
    u_ctx: jax.Array
    dots: jax.Array
    interests: jax.Array

    @property
    def seq_tokens(self) -> tuple[jax.Array, ...]:
        return (
            self.tok_post,
            self.tok_author,
            self.tok_counts,
            self.tok_pair,
            self.tok_focal,
            self.tok_viewer,
            self.tok_interact_u,
            self.tok_interact_f,
        )


def masked_mean(x: jax.Array, w: jax.Array) -> jax.Array:
    w_f = w.astype(jnp.float32)
    denom = jnp.maximum(w_f.sum(axis=1, keepdims=True), 1.0)
    return ((x.astype(jnp.float32) * w_f[..., None]).sum(axis=1) / denom).astype(x.dtype)


def _round16(value: float, minimum: int = 16) -> int:
    return max(minimum, int(round(value / 16.0)) * 16)


def _small_dense(
    model: RecsysReplyTwoTowerV2Model,
    name: str,
    x: jax.Array,
    out_dim: int,
    *,
    zeros: bool = False,
) -> jax.Array:
    return model._dense(
        name,
        x,
        out_dim,
        zeros=zeros,
        fan_in=max(x.shape[-1], SMALL_FAN_IN_FLOOR),
    )


def _swiglu_act(gate_up: jax.Array, dt: jnp.dtype) -> jax.Array:
    gate, up = jnp.split(gate_up, 2, axis=-1)
    return jax.nn.silu(gate.astype(jnp.float32)).astype(dt) * up


def _swiglu_residual(
    model: RecsysReplyTwoTowerV2Model,
    name: str,
    x: jax.Array,
    hidden_dim: int,
) -> jax.Array:
    h = model._norm(f"{name}_norm", x)
    act = _swiglu_act(model._dense(f"{name}_in", h, 2 * hidden_dim), model._dtype)
    return x + model._dense(f"{name}_out", act, x.shape[-1])


def _swiglu_stack(
    model: RecsysReplyTwoTowerV2Model,
    prefix: str,
    x: jax.Array,
    hidden_dim: int,
    num_layers: int,
) -> jax.Array:
    state = model._norm(f"{prefix}_in_norm", x)
    for i in range(num_layers):
        state = _swiglu_residual(model, f"{prefix}_ffn{i}", state, hidden_dim)
    return model._norm(f"{prefix}_out_norm", state)


def _batched_swiglu(
    model: RecsysReplyTwoTowerV2Model,
    prefix: str,
    x: jax.Array,
    batch_dims: list[int],
    hidden_dim: int,
    in_spec: str,
    out_spec: str,
) -> jax.Array:
    dt = model._dtype
    in_dim = x.shape[-1]
    w_in = model._weight(f"{prefix}_in", [*batch_dims, in_dim, 2 * hidden_dim], fan_in=in_dim)
    w_out = model._weight(f"{prefix}_out", [*batch_dims, hidden_dim, in_dim], fan_in=hidden_dim)
    act = _swiglu_act(jnp.einsum(in_spec, x, w_in.astype(dt)), dt)
    return jnp.einsum(out_spec, act, w_out.astype(dt))


def _hist_slot_attn_bias(
    model: RecsysReplyTwoTowerV2Model,
    prefix: str,
    out_dim: int,
    prefix_slots: int,
    hist: dict[str, jax.Array],
    user_inputs: ReplyUserInputs,
) -> jax.Array:
    cfg = model.config
    hist_actions = hist["actions"]
    num_actions = model._output_vocab_size
    act_w = model._weight(
        f"{prefix}_action_bias",
        [num_actions, out_dim],
        zeros=True,
        fan_in=max(num_actions, SMALL_FAN_IN_FLOOR),
    )
    rec_w = model._weight(
        f"{prefix}_recency_bias",
        [cfg.count_num_buckets, out_dim],
        zeros=True,
        fan_in=max(cfg.count_num_buckets, SMALL_FAN_IN_FLOOR),
    )
    hist_bias = (
        jnp.dot(hist_actions.astype(jnp.float32), act_w.astype(jnp.float32))
        + rec_w.astype(jnp.float32)[user_inputs.recency]
    )
    if cfg.arch_xattn_rich_bias:
        dwell_w = model._weight(
            f"{prefix}_dwell_bucket_bias",
            [DWELL_BUCKETS, out_dim],
            zeros=True,
            fan_in=SMALL_FAN_IN_FLOOR,
        )
        surf_w = model._weight(
            f"{prefix}_surface_bias",
            [SURFACE_VOCAB, out_dim],
            zeros=True,
            fan_in=SMALL_FAN_IN_FLOOR,
        )
        hist_bias = (
            hist_bias
            + dwell_w.astype(jnp.float32)[user_inputs.hist_dwell_bucket]
            + surf_w.astype(jnp.float32)[user_inputs.hist_surface]
        )
    slot_bias = jnp.concatenate(
        [jnp.zeros((hist_actions.shape[0], prefix_slots, out_dim), jnp.float32), hist_bias],
        axis=1,
    )
    return jnp.transpose(slot_bias, (0, 2, 1))


def _head_bias_init_values(num_actions: int, default_init: float) -> npt.NDArray[np.float32]:
    primary_ids = engagement_to_ids("default")
    reply_negfb_ids = engagement_to_ids("reply")["IsNegativeFeedback"]
    init = np.full((num_actions,), default_init, dtype=np.float32)
    for eng, bias in _HEAD_BIAS_PRIORS:
        for idx in primary_ids.get(eng, ()):
            if 0 <= idx < num_actions:
                init[idx] = bias
    for idx in reply_negfb_ids:
        if 0 <= idx < num_actions:
            init[idx] = -9.5
    return init


def _cand_hist_pair_match(
    batch: RecsysFeaturesBatch,
    hist: dict[str, jax.Array],
    cand_sids: jax.Array | None,
    hist_sids: jax.Array | None,
    cand_content: jax.Array | None,
    hist_item_content: jax.Array | None,
) -> jax.Array:
    cs = batch["candidate_seq"]
    cand_auth = jnp.asarray(cs["auth_hashes"])
    cand_post = jnp.asarray(cs["post_hashes"])
    same_auth = (
        jnp.all(cand_auth[:, :, None, :] == hist["auth_hashes"][:, None, :, :], axis=-1)
        & (cand_auth[:, :, None, 0] != 0)
    ).astype(jnp.float32)
    same_post = (
        jnp.all(cand_post[:, :, None, :] == hist["post_hashes"][:, None, :, :], axis=-1)
        & (cand_post[:, :, None, 0] != 0)
    ).astype(jnp.float32)
    zeros = jnp.zeros_like(same_auth)
    sid_matches = [zeros, zeros, zeros]
    if cand_sids is not None and hist_sids is not None and cand_sids.shape[-1] >= 1:
        hs = hist_sids[:, 1:, :]
        prefix_eq = cand_sids[:, :, None, 0] > 0
        for lvl in range(min(3, cand_sids.shape[-1])):
            prefix_eq = prefix_eq & (cand_sids[:, :, None, lvl] == hs[:, None, :, lvl])
            sid_matches[lvl] = prefix_eq.astype(jnp.float32)
    if cand_content is not None and hist_item_content is not None:
        cc_known = jnp.sum(cand_content**2, axis=-1) > 0.5
        hc_known = jnp.sum(hist_item_content**2, axis=-1) > 0.5
        cos = jnp.einsum("bcr,bsr->bcs", cand_content, hist_item_content)
        content_cos = jnp.where(cc_known[:, :, None] & hc_known[:, None, :], cos, 0.0)
    else:
        content_cos = zeros
    valid = hist["valid"][:, None, :].astype(jnp.float32)
    pos = hist["pos"][:, None, :].astype(jnp.float32)
    neg = hist["neg"][:, None, :].astype(jnp.float32)
    return (
        jnp.stack(
            [
                same_auth,
                same_post,
                *sid_matches,
                content_cos,
                same_auth * pos,
                same_auth * neg,
                content_cos * pos,
                content_cos * neg,
            ],
            axis=-1,
        )
        * valid[..., None]
    )


def _encode_focal_and_history(
    model: RecsysReplyTwoTowerV2Model,
    user_inputs: ReplyUserInputs,
    hist: dict[str, jax.Array],
    prop_dt: jax.Array | None = None,
    debias_norm: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    cfg = model.config
    W, H = cfg.arch_width, cfg.arch_heads
    dh = W // H
    dt = model._dtype

    focal_in = user_inputs.focal_in
    B = focal_in.shape[0]
    focal_role = model._table("arch_focal_role", 1, dim=W)[None].astype(dt)
    hist_role = model._table("arch_hist_role", 1, dim=W)[None].astype(dt)
    focal_tok = model._dense("arch_focal_in", focal_in, W)[:, None, :] + focal_role
    hist_seq = model._dense("arch_hist_in", user_inputs.hist_tokens, W) + hist_role

    if cfg.arch_viewer_in_mem:
        u_id = model._norm("user_id_norm", user_inputs.user_vec)
        u_cat = model._norm("user_cat_norm", user_inputs.user_cat)
        v_in = model._dense("arch_viewer_in", jnp.concatenate([u_id, u_cat], axis=-1), W)
        if prop_dt is not None:
            v_in = v_in + _small_dense(model, "arch_viewer_in_prop", prop_dt, W, zeros=True)
        if debias_norm is not None:
            v_in = v_in + _small_dense(model, "arch_viewer_in_debias", debias_norm, W, zeros=True)
        viewer_role = model._table("arch_viewer_role", 1, dim=W)[None].astype(dt)
        viewer_tok = model._norm("arch_viewer_in_norm", v_in)[:, None, :] + viewer_role
        seq = jnp.concatenate([viewer_tok, focal_tok, hist_seq], axis=1)
        prefix_slots, focal_idx = 2, 1
    else:
        seq = jnp.concatenate([focal_tok, hist_seq], axis=1)
        prefix_slots, focal_idx = 1, 0
    mem_mask = jnp.concatenate([jnp.ones((B, prefix_slots), jnp.bool_), hist["valid"]], axis=1)
    S = seq.shape[1]

    ffn_h = _round16(W * cfg.arch_ffn_mult)
    for i in range(cfg.arch_hist_layers):
        name = f"arch_hist{i}"
        h_attn = model._norm(f"{name}_attn_norm", seq)
        qkv = model._dense(f"{name}_qkv", h_attn, 3 * W).reshape(B, S, 3, H, dh)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        if cfg.arch_qk_norm:
            q = model._norm(f"{name}_q_hnorm", q)
            k = model._norm(f"{name}_k_hnorm", k)
        logits = jnp.einsum(
            "bqhd,bkhd->bhqk", q, k, preferred_element_type=jnp.float32
        ) / math.sqrt(dh)
        if cfg.arch_hist_self_bias:
            logits = (
                logits
                + _hist_slot_attn_bias(model, name, H, prefix_slots, hist, user_inputs)[
                    :, :, None, :
                ]
            )
        logits = jnp.where(mem_mask[:, None, None, :], logits, -1e9)
        w = jnp.where(mem_mask[:, None, None, :], jax.nn.softmax(logits, axis=-1), 0.0).astype(
            v.dtype
        )
        attn_out = jnp.einsum("bhqk,bkhd->bqhd", w, v).reshape(B, S, W)
        seq = seq + model._dense(f"{name}_attn_out", attn_out, W)
        seq = _swiglu_residual(model, f"{name}_ffn", seq, ffn_h)

    mem = model._norm("arch_mem_norm", seq)
    return mem, mem[:, focal_idx, :]


def _interest_pool(
    model: RecsysReplyTwoTowerV2Model,
    hist_mem: jax.Array,
    hist: dict[str, jax.Array],
    user_inputs: ReplyUserInputs,
    focal_ctx: jax.Array,
    tok_viewer_b: jax.Array,
) -> jax.Array:
    cfg = model.config
    B, S1, W = hist_mem.shape
    M, H = cfg.num_interests, cfg.arch_heads
    dh = W // H
    D = cfg.emb_table_width
    dt = model._dtype

    seeds = model._norm(
        "arch_interest_seeds_norm",
        model._table("arch_interest_seeds", M, dim=W)[None].astype(dt),
    )
    ctx = jnp.concatenate([focal_ctx, tok_viewer_b], axis=-1)
    q = model._norm(
        "arch_interest_q_norm",
        seeds + model._dense("arch_interest_ctx", ctx, M * W, zeros=True).reshape(B, M, W),
    )
    null = jnp.broadcast_to(
        model._table("arch_interest_null", 1, dim=W)[None].astype(dt), (B, 1, W)
    )
    kv = model._norm("arch_interest_kv_norm", jnp.concatenate([null, hist_mem], axis=1))
    qh = model._dense("arch_interest_q", q, W).reshape(B, M, H, dh)
    kh = model._dense("arch_interest_k", kv, W).reshape(B, S1 + 1, H, dh)
    vh = model._dense("arch_interest_v", kv, W).reshape(B, S1 + 1, H, dh)
    if cfg.arch_qk_norm:
        qh = model._norm("arch_interest_q_hnorm", qh)
        kh = model._norm("arch_interest_k_hnorm", kh)

    logits = (
        jnp.einsum("bmhd,bshd->bhms", qh, kh, preferred_element_type=jnp.float32) / math.sqrt(dh)
        + _hist_slot_attn_bias(model, "arch_interest", M, 1, hist, user_inputs)[:, None, :, :]
    )
    mask = jnp.concatenate([jnp.ones((B, 1), jnp.bool_), hist["valid"]], axis=1)
    logits = jnp.where(mask[:, None, None, :], logits, -1e9)
    w = jnp.where(mask[:, None, None, :], jax.nn.softmax(logits, axis=-1), 0.0).astype(vh.dtype)
    out = jnp.einsum("bhms,bshd->bmhd", w, vh).reshape(B, M, W)
    pooled = model._norm("arch_interest_out_norm", q + model._dense("arch_interest_out", out, W))
    return model._norm("arch_interest_proj_norm", model._dense("arch_interest_proj", pooled, D))


def _build_semantic_tokens(
    model: RecsysReplyTwoTowerV2Model,
    cand_inputs: ReplyCandidateInputs,
    user_inputs: ReplyUserInputs,
    hist: dict[str, jax.Array],
    mem: jax.Array,
    pair: jax.Array,
    focal_ctx: jax.Array,
    prop_dt: jax.Array | None,
    debias_norm: jax.Array | None,
) -> _SemanticTokens:
    cfg = model.config
    D = cfg.emb_table_width
    dt = model._dtype
    cand_parts = cand_inputs.cand_parts
    B, C = cand_parts["post"].shape[:2]
    hist_mem = mem[:, (2 if cfg.arch_viewer_in_mem else 1) :, :]

    c_item = model._norm("arch_c_item_norm", cand_inputs.cand_item)
    c_auth = cand_parts["author"]
    u_id = model._norm("user_id_norm", user_inputs.user_vec)
    u_cat = model._norm("user_cat_norm", user_inputs.user_cat)
    f_item = model._norm("arch_f_item_norm", user_inputs.focal_item)
    f_auth = model._norm("arch_f_auth_norm", hist["authors"][:, 0, :])
    hist_pos_mem = model._norm("arch_hist_pos_mem_norm", masked_mean(hist_mem, hist["pos"]))
    hist_neg_mem = model._norm("arch_hist_neg_mem_norm", masked_mean(hist_mem, hist["neg"]))
    hist_pos_item = model._norm(
        "arch_hist_pos_item_norm", masked_mean(hist["items"][:, 1:, :], hist["pos"])
    )
    hist_neg_item = model._norm(
        "arch_hist_neg_item_norm", masked_mean(hist["items"][:, 1:, :], hist["neg"])
    )
    hist_pos_auth = model._norm(
        "arch_hist_pos_auth_norm", masked_mean(hist["authors"][:, 1:, :], hist["pos"])
    )
    hist_neg_auth = model._norm(
        "arch_hist_neg_auth_norm", masked_mean(hist["authors"][:, 1:, :], hist["neg"])
    )

    post_blocks = [c_item, cand_parts["post"]]
    if "sid" in cand_parts:
        post_blocks.append(cand_parts["sid"])
    if "content" in cand_parts:
        post_blocks.append(cand_parts["content"])
    tok_post = model._norm(
        "arch_tok_post_norm",
        model._dense("arch_tok_post", jnp.concatenate(post_blocks, axis=-1), D),
    )

    auth_scalars = cand_inputs.cand_author_scalars.astype(dt)
    tok_author = model._norm(
        "arch_tok_author_norm",
        model._dense("arch_tok_author", c_auth, D)
        + model._norm(
            "arch_tok_author_scalars_norm",
            _small_dense(model, "arch_tok_author_scalars", auth_scalars, D),
        ),
    )

    counts_in = jnp.concatenate([cand_inputs.cand_num_norm, cand_inputs.cand_bag_norm], axis=-1)
    tok_counts = model._norm("arch_tok_counts_norm", model._dense("arch_tok_counts", counts_in, D))
    tok_pair = model._norm("arch_tok_pair_norm", model._dense("arch_tok_pair", pair.astype(dt), D))

    tok_focal_b = model._norm(
        "arch_tok_focal_norm",
        model._dense("arch_tok_focal", user_inputs.focal_in, D)
        + model._dense("arch_tok_focal_ctx", focal_ctx, D, zeros=True),
    )
    tok_focal = jnp.broadcast_to(tok_focal_b[:, None, :], (B, C, D))

    viewer_sum = model._dense(
        "arch_tok_viewer", jnp.concatenate([u_id, u_cat], axis=-1), D
    ) + model._dense(
        "arch_tok_viewer_hist",
        jnp.concatenate([hist_pos_mem, hist_neg_mem], axis=-1),
        D,
        zeros=True,
    )
    if prop_dt is not None:
        viewer_sum = viewer_sum + model._norm(
            "arch_tok_viewer_prop_norm", _small_dense(model, "arch_tok_viewer_prop", prop_dt, D)
        )
    if debias_norm is not None:
        viewer_sum = viewer_sum + model._norm(
            "arch_tok_viewer_debias_norm",
            _small_dense(model, "arch_tok_viewer_debias", debias_norm, D),
        )
    tok_viewer_b = model._norm("arch_tok_viewer_norm", viewer_sum)
    tok_viewer = jnp.broadcast_to(tok_viewer_b[:, None, :], (B, C, D))

    interests = _interest_pool(model, hist_mem, hist, user_inputs, focal_ctx, tok_viewer_b)
    u_ctx_parts = [
        tok_viewer_b,
        tok_focal_b,
        focal_ctx,
        tok_viewer_b * tok_focal_b,
        hist_pos_mem,
        hist_neg_mem,
        interests.reshape(B, -1),
    ]
    u_ctx_in = model._dense("arch_u_ctx_in", jnp.concatenate(u_ctx_parts, axis=-1), D)
    if prop_dt is not None:
        u_ctx_in = u_ctx_in + _small_dense(model, "arch_u_ctx_prop", prop_dt, D, zeros=True)
    if debias_norm is not None:
        u_ctx_in = u_ctx_in + _small_dense(model, "arch_u_ctx_debias", debias_norm, D, zeros=True)
    u_ctx = _swiglu_stack(model, "arch_u_ctx", u_ctx_in, _round16(D * 2.0), num_layers=2)

    cu = c_item * u_id[:, None, :]
    au = c_auth * u_id[:, None, :]
    c_pos = c_item * hist_pos_item[:, None, :]
    c_neg = c_item * hist_neg_item[:, None, :]
    a_pos = c_auth * hist_pos_auth[:, None, :]
    a_neg = c_auth * hist_neg_auth[:, None, :]
    cf = c_item * f_item[:, None, :]
    af = c_auth * f_item[:, None, :]
    af_auth = c_auth * f_auth[:, None, :]
    dots = (
        jnp.stack(
            [
                jnp.sum(t.astype(jnp.float32), axis=-1)
                for t in (cu, au, c_pos, c_neg, a_pos, a_neg, cf, af_auth)
            ],
            axis=-1,
        )
        * (1.0 / math.sqrt(D))
    ).astype(dt)
    dots_proj = model._norm("arch_tok_dots_norm", _small_dense(model, "arch_tok_dots", dots, D))
    tok_interact_u = model._norm(
        "arch_tok_interact_u_norm",
        model._dense(
            "arch_tok_interact_u",
            jnp.concatenate([cu, au, c_pos, c_neg, a_pos, a_neg], axis=-1),
            D,
        )
        + dots_proj,
    )
    tok_interact_f = model._norm(
        "arch_tok_interact_f_norm",
        model._dense(
            "arch_tok_interact_f",
            jnp.concatenate(
                [cf, af, af_auth, tok_counts * tok_viewer, tok_pair * tok_focal], axis=-1
            ),
            D,
        ),
    )
    return _SemanticTokens(
        tok_post=tok_post,
        tok_author=tok_author,
        tok_counts=tok_counts,
        tok_pair=tok_pair,
        tok_focal=tok_focal,
        tok_viewer=tok_viewer,
        tok_interact_u=tok_interact_u,
        tok_interact_f=tok_interact_f,
        tok_viewer_b=tok_viewer_b,
        tok_focal_b=tok_focal_b,
        u_ctx=u_ctx,
        dots=dots,
        interests=interests,
    )


def _cross_attend_memory(
    model: RecsysReplyTwoTowerV2Model,
    name: str,
    h: jax.Array,
    mem: jax.Array,
    hist: dict[str, jax.Array],
    user_inputs: ReplyUserInputs,
    pair_match: jax.Array | None = None,
) -> jax.Array:
    cfg = model.config
    B, C, W = h.shape
    S = mem.shape[1]
    H = cfg.arch_heads
    dh = W // H
    dt = model._dtype

    null_slot = jnp.broadcast_to(model._table(f"{name}_null", 1, dim=W)[None].astype(dt), (B, 1, W))
    kv = model._norm(f"{name}_kv_norm", jnp.concatenate([null_slot, mem], axis=1))
    q_in = model._norm(f"{name}_q_norm", h)
    q = model._dense(f"{name}_q", q_in, W).reshape(B, C, H, dh)
    k = model._dense(f"{name}_k", kv, W).reshape(B, S + 1, H, dh)
    v = model._dense(f"{name}_v", kv, W).reshape(B, S + 1, H, dh)
    if cfg.arch_qk_norm:
        q = model._norm(f"{name}_q_hnorm", q)
        k = model._norm(f"{name}_k_hnorm", k)

    prefix_slots = 3 if cfg.arch_viewer_in_mem else 2
    logits = (
        jnp.einsum("bchd,bshd->bhcs", q, k, preferred_element_type=jnp.float32) / math.sqrt(dh)
        + _hist_slot_attn_bias(model, name, H, prefix_slots, hist, user_inputs)[:, :, None, :]
    )
    if cfg.arch_xattn_pair_bias and pair_match is not None:
        match_w = model._weight(
            f"{name}_pair_dots_bias",
            [pair_match.shape[-1], H],
            zeros=True,
            fan_in=SMALL_FAN_IN_FLOOR,
        )
        pair_bias = jnp.einsum("bcsk,kh->bhcs", pair_match, match_w.astype(jnp.float32))
        logits = logits.at[:, :, :, prefix_slots:].add(pair_bias)

    kv_mask = jnp.concatenate([jnp.ones((B, prefix_slots), jnp.bool_), hist["valid"]], axis=1)
    logits = jnp.where(kv_mask[:, None, None, :], logits, -1e9)
    w = jnp.where(kv_mask[:, None, None, :], jax.nn.softmax(logits, axis=-1), 0.0).astype(v.dtype)
    out = jnp.einsum("bhcs,bshd->bchd", w, v).reshape(B, C, W)
    return model._dense(f"{name}_out", jnp.concatenate([out, q_in * out], axis=-1), W)


def _rank_mixer_block(
    model: RecsysReplyTwoTowerV2Model,
    name: str,
    x: jax.Array,
    pffn_h: int,
) -> jax.Array:
    B, C, T, D = x.shape
    dt = model._dtype

    h_mix = model._norm(f"{name}_mix_norm", x)
    if D % T == 0:
        dh = D // T
        mixed = h_mix.reshape(B, C, T, T, dh).transpose(0, 1, 3, 2, 4).reshape(B, C, T, D)
    else:
        w_mix = model._weight(f"{name}_token_mix", [T, T], fan_in=T, lr_multiplier=1.0)
        mixed = jnp.einsum("bctd,ts->bcsd", h_mix, w_mix.astype(dt))
    x = x + mixed

    h_pffn = model._norm(f"{name}_pffn_norm", x)
    return x + _batched_swiglu(
        model, f"{name}_pffn", h_pffn, [T], pffn_h, "bctd,tdh->bcth", "bcth,thd->bctd"
    )


def _run_cross_set_ple(
    model: RecsysReplyTwoTowerV2Model,
    sem: _SemanticTokens,
    mem: jax.Array,
    hist: dict[str, jax.Array],
    user_inputs: ReplyUserInputs,
    pair_match: jax.Array | None = None,
) -> jax.Array:
    cfg = model.config
    W = cfg.arch_width
    D = cfg.emb_table_width
    x_tok = jnp.stack(sem.seq_tokens, axis=2)
    B, C = x_tok.shape[:2]

    pffn_h = _round16(D * 1.5)
    for i in range(cfg.arch_pre_mix_layers):
        x_tok = _rank_mixer_block(model, f"arch_pre_mix{i}", x_tok, pffn_h)

    h = model._dense("arch_dec_in", x_tok.reshape(B, C, 8 * D), W)
    ffn_h = _round16(W * cfg.arch_ffn_mult)
    for layer in range(cfg.arch_decoder_layers):
        h = h + _cross_attend_memory(
            model,
            f"arch_dec{layer}_xattn",
            h,
            mem,
            hist,
            user_inputs,
            pair_match=pair_match,
        )
        h = _swiglu_residual(model, f"arch_dec{layer}_ffn", h, ffn_h)
    return model._norm("arch_out_norm", h)


def _ple_action_groups(num_actions: int) -> npt.NDArray[np.float32]:
    primary_ids = engagement_to_ids("default")
    reply_negfb_ids = engagement_to_ids("reply")["IsNegativeFeedback"]
    group_sets = [
        {i for eng in engs for i in primary_ids[eng] if 0 <= i < num_actions}
        for engs in _PLE_GROUP_ENGAGEMENTS
    ]
    group_sets[3] |= {
        i
        for i in (*reply_negfb_ids, int(recsys_pb2.ActionName.SERVER_TWEET_REPORT))
        if 0 <= i < num_actions
    }

    mask = np.zeros((_NUM_PLE_GROUPS, 1, num_actions), dtype=np.float32)
    for action_id in range(num_actions):
        g = next((idx for idx, ids in enumerate(group_sets) if action_id in ids), _PLE_OTHER_GROUP)
        mask[g, 0, action_id] = 1.0
    return mask


def _per_head_ple_terms(
    model: RecsysReplyTwoTowerV2Model,
    prefix: str,
    ids: list[int],
    h_group: jax.Array,
    cand_bil_in: jax.Array,
    user_bil_in: jax.Array,
    group_mask_np: npt.NDArray[np.float32],
    *,
    is_extra: bool = False,
) -> jax.Array:
    cfg = model.config
    dt = model._dtype
    B, C, G, exp_dim = h_group.shape
    n = len(ids)
    r, r2 = cfg.head_tower_rank, cfg.bilinear_rank

    group_mask_live = jnp.asarray(group_mask_np[:, :, ids, None])

    hls = cfg.arch_ple_head_lr_scale
    w_t = model._weight(
        f"{prefix}_tower_w",
        [G, exp_dim, n, r],
        fan_in=exp_dim,
        lr_multiplier=(5.0 if is_extra else 4.0) * hls,
    )
    t = jnp.einsum("bcgd,gdlr->bclr", h_group, (w_t * group_mask_live).astype(dt))
    t = jax.nn.silu(
        (t + model._vector(f"{prefix}_tower_b", n * r).reshape(n, r).astype(dt)).astype(jnp.float32)
    ).astype(dt)
    v_t = model._weight(
        f"{prefix}_tower_v",
        [r, n],
        zeros=True,
        fan_in=r,
        lr_multiplier=(12.0 if is_extra else 10.0) * hls,
    )
    tower = jnp.einsum("bclr,rl->bcl", t, v_t.astype(dt), preferred_element_type=jnp.float32)

    pc = model._dense(f"{prefix}_bilinear_c", cand_bil_in, n * r2, lr_multiplier=4.0 * hls).reshape(
        B, C, n, r2
    )
    pu = model._dense(
        f"{prefix}_bilinear_u", user_bil_in, n * r2, zeros=True, lr_multiplier=5.0 * hls
    ).reshape(B, n, r2)
    bil = jnp.einsum("bclr,blr->bcl", pc, pu, preferred_element_type=jnp.float32) / math.sqrt(r2)
    return tower + bil


def _ple_head(
    model: RecsysReplyTwoTowerV2Model,
    h_out: jax.Array,
    sem: _SemanticTokens,
    prop_dt: jax.Array | None,
    debias_norm: jax.Array | None,
) -> tuple[jax.Array, jax.Array]:
    cfg = model.config
    B, C = h_out.shape[:2]
    V = model._output_vocab_size
    G = _NUM_PLE_GROUPS
    exp_dim = cfg.arch_ple_expert_dim
    n_shared = cfg.arch_ple_shared_experts
    n_task = cfg.arch_ple_task_experts
    D = cfg.emb_table_width
    hls = cfg.arch_ple_head_lr_scale
    dt = model._dtype

    h_u = model._norm("ple_hu_norm", model._dense("ple_h_to_u", h_out, D)) * (sem.u_ctx[:, None, :])
    cand_in = (
        model._dense("ple_in_h", h_out, exp_dim)
        + model._dense(
            "ple_in",
            jnp.concatenate(
                [
                    sem.tok_post,
                    sem.tok_author,
                    sem.tok_counts,
                    sem.tok_pair,
                    sem.tok_interact_u,
                    sem.tok_interact_f,
                    h_u,
                ],
                axis=-1,
            ),
            exp_dim,
        )
        + _small_dense(model, "ple_in_dots", sem.dots, exp_dim, zeros=True)
    )
    int_sim = None
    if cfg.arch_interest_cross:
        c_int = model._norm(
            "ple_int_q_norm",
            model._dense(
                "ple_int_q", jnp.concatenate([h_out, sem.tok_post, sem.tok_author], axis=-1), D
            ),
        )
        bank = jnp.concatenate([sem.tok_focal_b[:, None, :], sem.interests], axis=1)
        int_sim = jnp.einsum(
            "bcd,bmd->bcm", c_int.astype(jnp.float32), bank.astype(jnp.float32)
        ) / math.sqrt(D)
        int_attn = jax.nn.softmax(int_sim, axis=-1)
        u_att = jnp.einsum("bcm,bmd->bcd", int_attn, bank.astype(jnp.float32)).astype(dt)
        cand_in = (
            cand_in
            + model._dense(
                "ple_in_interest",
                jnp.concatenate(
                    [u_att, c_int * u_att, c_int * sem.tok_focal_b[:, None, :]], axis=-1
                ),
                exp_dim,
                zeros=True,
            )
            + _small_dense(model, "ple_in_interest_sim", int_sim.astype(dt), exp_dim, zeros=True)
        )

    viewer_u_ctx = jnp.concatenate([sem.tok_viewer_b, sem.u_ctx], axis=-1)
    viewer_in = (
        model._dense("ple_in_viewer", viewer_u_ctx, exp_dim, bias=True)[:, None, :]
        + model._dense("ple_in_focal", sem.tok_focal_b, exp_dim)[:, None, :]
    )
    if prop_dt is not None:
        viewer_in = (
            viewer_in + _small_dense(model, "ple_in_prop", prop_dt, exp_dim, zeros=True)[:, None, :]
        )
    if debias_norm is not None:
        viewer_in = (
            viewer_in
            + _small_dense(model, "ple_in_debias_stats", debias_norm, exp_dim, zeros=True)[
                :, None, :
            ]
        )
    base = jax.nn.silu(model._norm("ple_in_norm", cand_in + viewer_in).astype(jnp.float32)).astype(
        dt
    )
    if cfg.arch_dcn_layers > 0:
        x0 = base
        x_dcn = base
        r_dcn = cfg.arch_dcn_rank
        for i in range(cfg.arch_dcn_layers):
            xn = model._norm(f"ple_dcn{i}_norm", x_dcn)
            v_dcn = model._dense(f"ple_dcn{i}_v", xn, r_dcn)
            u_dcn = model._dense(f"ple_dcn{i}_u", v_dcn, exp_dim, bias=True, zeros=True)
            x_dcn = x_dcn + x0 * u_dcn
        base = x_dcn

    shared_state = base
    task_state = jnp.broadcast_to(base[:, :, None, :], (B, C, G, exp_dim))
    exp_hidden = _round16(exp_dim * cfg.arch_ple_expert_mult, minimum=32)

    for lvl in range(cfg.arch_ple_levels):
        s_in = model._norm(f"ple_lvl{lvl}_s_norm", shared_state)
        shared_outs = _batched_swiglu(
            model,
            f"ple_lvl{lvl}_s",
            s_in,
            [n_shared],
            exp_hidden,
            "bcd,sdh->bcsh",
            "bcsh,shd->bcsd",
        )
        t_in = model._norm(f"ple_lvl{lvl}_t_norm", task_state)
        task_outs = _batched_swiglu(
            model,
            f"ple_lvl{lvl}_t",
            t_in,
            [G, n_task],
            exp_hidden,
            "bcgd,gtdh->bcgth",
            "bcgth,gthd->bcgtd",
        )

        w_gate_t = model._weight(
            f"ple_lvl{lvl}_task_gate", [G, exp_dim, n_shared + n_task], fan_in=exp_dim
        )
        b_gate_t = model._vector(f"ple_lvl{lvl}_task_gate_b", G * (n_shared + n_task)).reshape(
            G, n_shared + n_task
        )
        gate_t_logits = (
            jnp.einsum(
                "bcgd,gde->bcge",
                t_in.astype(jnp.float32),
                w_gate_t.astype(jnp.float32),
                preferred_element_type=jnp.float32,
            )
            + b_gate_t
        )
        gate_t = jax.nn.softmax(gate_t_logits, axis=-1).astype(dt)
        pool_t = jnp.concatenate(
            [
                jnp.broadcast_to(shared_outs[:, :, None, :, :], (B, C, G, n_shared, exp_dim)),
                task_outs,
            ],
            axis=3,
        )
        task_state = task_state + jnp.einsum("bcge,bcged->bcgd", gate_t, pool_t)

        if lvl < cfg.arch_ple_levels - 1:
            w_gate_s = model._weight(
                f"ple_lvl{lvl}_shared_gate", [exp_dim, n_shared + G * n_task], fan_in=exp_dim
            )
            b_gate_s = model._vector(f"ple_lvl{lvl}_shared_gate_b", n_shared + G * n_task)
            gate_s_logits = (
                jnp.einsum(
                    "bcd,de->bce",
                    s_in.astype(jnp.float32),
                    w_gate_s.astype(jnp.float32),
                    preferred_element_type=jnp.float32,
                )
                + b_gate_s
            )
            gate_s = jax.nn.softmax(gate_s_logits, axis=-1).astype(dt)
            pool_s = jnp.concatenate(
                [shared_outs, task_outs.reshape(B, C, G * n_task, exp_dim)], axis=2
            )
            shared_state = shared_state + jnp.einsum("bce,bced->bcd", gate_s, pool_s)

    h_group = model._norm("ple_group_out_norm", task_state)
    h_shared = model._norm("ple_shared_out_norm", shared_state)
    if cfg.arch_ple_fuse_shared:
        fuse_gate = jax.nn.sigmoid(model._vector("ple_shared_fuse_gate", G)).astype(dt)
        h_group = model._norm(
            "ple_group_fused_norm",
            h_group + fuse_gate[None, None, :, None] * h_shared[:, :, None, :],
        )

    group_mask_np = _ple_action_groups(V)
    group_mask = jnp.asarray(group_mask_np)
    w_head_out = model._weight(
        "ple_head_out", [G, exp_dim, V], fan_in=exp_dim, init_scale=0.02, lr_multiplier=4.0 * hls
    )
    w_masked = (w_head_out * group_mask).astype(dt)
    head_bias_init: float | npt.NDArray[np.float32] = (
        _head_bias_init_values(V, cfg.head_bias_init)
        if cfg.arch_head_bias_prior
        else cfg.head_bias_init
    )
    head_bias = model._vector(
        "head_bias", V, head_bias_init, lr_multiplier=cfg.head_bias_lr_multiplier
    )
    user_bias_in = jnp.concatenate([sem.tok_viewer_b, sem.tok_focal_b, sem.u_ctx], axis=-1)
    cand_bias_in = jnp.concatenate(
        [h_out, sem.tok_post, sem.tok_author, sem.tok_counts, sem.tok_pair], axis=-1
    )

    vp_in = model._dense("ple_vp_in", user_bias_in, exp_dim, bias=True)
    if prop_dt is not None:
        vp_in = vp_in + _small_dense(model, "ple_vp_prop", prop_dt, exp_dim, zeros=True)
    if debias_norm is not None:
        vp_in = vp_in + _small_dense(model, "ple_vp_debias", debias_norm, exp_dim, zeros=True)
    vp_out = _swiglu_stack(
        model, "ple_vp", vp_in, _round16(exp_dim * 2.0, minimum=32), num_layers=2
    )
    vp_logits = model._dense("ple_vp_out", vp_out, V, zeros=True, lr_multiplier=4.0 * hls).astype(
        jnp.float32
    )[:, None]

    cr_dim = _round16(exp_dim * 0.75, minimum=32)
    cr_parts = (
        [sem.tok_post, sem.tok_counts, sem.tok_pair, sem.tok_author]
        if cfg.arch_cr_include_post
        else [sem.tok_counts, sem.tok_pair, sem.tok_author]
    )
    cr_in = model._dense(
        "ple_cr_in", jnp.concatenate(cr_parts, axis=-1), cr_dim, bias=True
    ) + _small_dense(model, "ple_cr_dots", sem.dots, cr_dim, zeros=True)
    if int_sim is not None:
        cr_in = cr_in + _small_dense(
            model, "ple_cr_interest_sim", int_sim.astype(dt), cr_dim, zeros=True
        )
    cr_out = _swiglu_stack(model, "ple_cr", cr_in, _round16(cr_dim * 2.0, minimum=32), num_layers=1)
    cr_logits = model._dense("ple_cr_out", cr_out, V, zeros=True, lr_multiplier=3.0 * hls).astype(
        jnp.float32
    )

    logits = (
        jnp.einsum("bcgd,gdv->bcv", h_group, w_masked, preferred_element_type=jnp.float32)
        + model._dense("ple_shared_out", h_shared, V, zeros=True, lr_multiplier=4.0 * hls).astype(
            jnp.float32
        )
        + head_bias
        + vp_logits
        + cr_logits
        + model._dense(
            "ple_user_bias", user_bias_in, V, zeros=True, lr_multiplier=4.0 * hls
        ).astype(jnp.float32)[:, None]
        + model._dense(
            "ple_cand_bias", cand_bias_in, V, zeros=True, lr_multiplier=3.0 * hls
        ).astype(jnp.float32)
    )
    if prop_dt is not None:
        logits = (
            logits
            + model._dense("ple_prop_bias", prop_dt, V, zeros=True, lr_multiplier=4.0 * hls).astype(
                jnp.float32
            )[:, None]
        )
    if debias_norm is not None:
        logits = (
            logits
            + model._dense(
                "ple_debias_bias", debias_norm, V, zeros=True, lr_multiplier=4.0 * hls
            ).astype(jnp.float32)[:, None]
        )

    for prefix, ids, is_extra in (
        ("ple_live", model._live_ids(), False),
        ("ple_extra_live", model._extra_live_ids(), True),
    ):
        if ids:
            terms = _per_head_ple_terms(
                model,
                prefix,
                ids,
                h_group,
                cand_bias_in,
                viewer_u_ctx,
                group_mask_np,
                is_extra=is_extra,
            )
            logits = logits.at[..., jnp.array(ids, jnp.int32)].add(terms)

    cont_in = jnp.concatenate([h_group[:, :, _PLE_DWELL_GROUP, :], h_shared], axis=-1)
    preds = model._dense(
        "ple_continuous_out",
        cont_in,
        cfg.num_continuous_actions,
        bias=True,
        lr_multiplier=3.0 * hls,
    )
    for lc in cfg.continuous_action_losses:
        col = jax.nn.softplus(preds[:, :, lc.action_index].astype(jnp.float32))
        preds = preds.at[:, :, lc.action_index].set(col.astype(preds.dtype))
    return logits, preds


def forward_reply_arch(
    model: RecsysReplyTwoTowerV2Model,
    batch: RecsysFeaturesBatch,
    hist: dict[str, jax.Array],
    user_inputs: ReplyUserInputs,
    cand_inputs: ReplyCandidateInputs,
    pair: jax.Array,
    prop: jax.Array | None,
    debias_stats: jax.Array | None,
    *,
    cand_sids: jax.Array | None = None,
    hist_sids: jax.Array | None = None,
    cand_content: jax.Array | None = None,
    hist_item_content: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    cfg = model.config
    if cfg.arch_mode != "cross_set_ple":
        raise ValueError(f"Unsupported arch_mode in forward_reply_arch: {cfg.arch_mode!r}")

    dt = model._dtype
    prop_dt = prop.astype(dt) if prop is not None else None
    debias_norm = (
        rms_normalize(debias_stats.astype(dt), 1.0, 1e-5) if debias_stats is not None else None
    )
    mem, focal_ctx = _encode_focal_and_history(model, user_inputs, hist, prop_dt, debias_norm)
    sem = _build_semantic_tokens(
        model, cand_inputs, user_inputs, hist, mem, pair, focal_ctx, prop_dt, debias_norm
    )
    pair_match = (
        _cand_hist_pair_match(batch, hist, cand_sids, hist_sids, cand_content, hist_item_content)
        if cfg.arch_xattn_pair_bias
        else None
    )
    h_out = _run_cross_set_ple(model, sem, mem, hist, user_inputs, pair_match=pair_match)
    logits, continuous = _ple_head(model, h_out, sem, prop_dt, debias_norm)
    return logits, continuous, cand_inputs.candidate_mask
