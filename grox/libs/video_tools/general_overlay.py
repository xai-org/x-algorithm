import logging
import math

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_MIN_FRAMES = 4
_MAX_INPUT_FRAMES = 48
_WORK_MAX_DIM = 640
_OVERVIEW_FRAMES = 9
_PAIRED_DENOISED_STILLS = 4
_SHOT_PAIRED_DENOISED_STILLS = 3
_PLAIN_STILLS = 2
_PAIR_SEPARATOR_PX = 3
_PAIR_SEPARATOR_GRAY = 200
_JPEG_QUALITY = 90
_DENOISE_ENERGY = (1.0, 3.0, 8.0)
_DENOISE_SIGMA = (2.0, 1.2, 0.0)
_WINDOW_FRAMES = 6
_ECC_CRITERIA = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 1e-3)
_ECC_MAX_DIM = 320
_STATIC_SHIFT_PX = 0.3
_STATIC_MIN_RESPONSE = 0.05
_MIN_COVER_GRADIENT = 5.0
_MAX_WARP_TRANSLATION = 0.15
_MAX_WARP_LINEAR = 0.15

_OVERLAY_WORK_MAX_DIM = 320
_OVERLAY_PATCH = 16
_OVERLAY_LOCAL_RADIUS = 3
_OVERLAY_MIN_CHANGE = 2.0
_OVERLAY_MIN_COVER_TEXTURE = 1.5
_OVERLAY_SEE_THROUGH_NCC = 0.5
_OVERLAY_DEPENDENT_NCC = 0.35
_OVERLAY_OPAQUE_NCC = 0.25
_OVERLAY_GLOBAL_WEIGHTS = (2.164, 0.581, -8.755, 22.971, -5.714, -9.539, 0.928)
_OVERLAY_LOCAL_WEIGHTS = (4.049, -0.254, 9.51, 21.771, 0.616, -1.785, 0.232)
_OVERLAY_BIAS = -4.374
_OVERLAY_LOCAL_OPAQUE_MARGIN = 0.05
_SKIN_LAB_AB = (143.0, 148.0)
_SKIN_AXIS_MAX_DISTANCE = 12.0
_FLOW_MAX_DIM = 320

_MIN_RESIDUAL_P99 = 7.5
_MIN_LOCALIZED_RESIDUAL_P995 = 10.5
_MAX_RESIDUAL_P99 = 135.0
_MIN_SCORE = -1.5
_MAX_OPAQUE_MOTION_SHARE = 0.48
_SHOT_CUT_DIFF = 18.0
_SHOT_SLIDE_MAX_DIFF = 20.0
_SHOT_MIN_WINDOW_FRAMES = 10
_SHOT_SLIDE_WINDOW_FRAMES = 12
_SHOT_SLIDE_STRIDE = 6
_SHOT_MIN_SCORE = 0.0
_SHOT_MAX_OPAQUE_MOTION_SHARE = 0.45

_FADE_MIN_COVER_LUMA = 20.0
_FADE_DARK_LUMA_ABS = 15.0
_FADE_DARK_LUMA_RATIO = 0.30
_FADE_SHIFT_LUMA_DELTA = 20.0
_FADE_COVER_CORR = 0.85

_HARD_CUT_WORK_MAX_DIM = 160
_HARD_CUT_RAW_NCC = 0.55
_HARD_CUT_EDGE_NCC = 0.50
_HARD_CUT_MIN_CONSECUTIVE_FRAMES = 3


def _decode_frame(frame_bytes: bytes) -> np.ndarray | None:
    img = cv2.imdecode(np.frombuffer(frame_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]
    scale = _WORK_MAX_DIM / max(h, w)
    if scale < 1.0:
        img = cv2.resize(
            img,
            (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    return img


def _temporal_median(stack_u8: np.ndarray) -> np.ndarray:
    n = stack_u8.shape[0]
    lower, upper = (n - 1) // 2, n // 2
    part = np.partition(stack_u8, [lower, upper], axis=0)
    return (part[lower].astype(np.float32) + part[upper].astype(np.float32)) * 0.5


def _cover_gradient(gray_u8: np.ndarray) -> float:
    g = gray_u8.astype(np.float32)
    return float(
        np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)).mean()
    )


def _residual_magnitude(stack: np.ndarray, median: np.ndarray) -> np.ndarray:
    out = np.empty(stack.shape[:3], dtype=np.float32)
    buf = np.empty(stack.shape[1:], dtype=np.float32)
    for i in range(stack.shape[0]):
        np.subtract(stack[i], median, out=buf)
        np.abs(buf, out=buf)
        np.mean(buf, axis=-1, out=out[i])
    return out


def _residual_tail_percentiles(
    stack: np.ndarray, median: np.ndarray
) -> tuple[float, float]:
    flat = _residual_magnitude(stack, median).reshape(len(stack), -1)
    p99, p995 = np.percentile(flat, (99.0, 99.5), axis=1)
    return float(np.median(p99)), float(np.median(p995))


def _above_static_noise_floor(p99: float, p995: float) -> bool:
    return p99 >= _MIN_RESIDUAL_P99 or p995 >= _MIN_LOCALIZED_RESIDUAL_P995


def _stretch_to_u8(arr: np.ndarray) -> np.ndarray:
    lo = float(np.percentile(arr, 2))
    hi = float(np.percentile(arr, 98))
    if hi <= lo + 1e-3:
        return np.zeros(arr.shape, dtype=np.uint8)
    return np.clip((arr - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)


def _plain_reveal(residual: np.ndarray) -> np.ndarray:
    smoothed = cv2.GaussianBlur(residual, (0, 0), 2.0)
    lo, hi = np.percentile(smoothed, (1, 99))
    stretched = np.clip(
        (smoothed - lo) * (255.0 / max(float(hi - lo), 1e-3)), 0, 255
    ).astype(np.uint8)
    lab = cv2.cvtColor(stretched, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def _band_pass(gray: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(gray, (0, 0), 1.0) - cv2.GaussianBlur(gray, (0, 0), 4.0)


def _patches(x: np.ndarray) -> np.ndarray:
    p = _OVERLAY_PATCH
    h, w = x.shape[-2:]
    lead = x.shape[:-2]
    x = x[..., : h // p * p, : w // p * p]
    return (
        x.reshape(*lead, h // p, p, w // p, p)
        .swapaxes(-3, -2)
        .reshape(*lead, h // p, w // p, p * p)
    )


def _patch_ncc(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a - a.mean(-1, keepdims=True)
    b = b - b.mean(-1, keepdims=True)
    return (a * b).sum(-1) / np.sqrt((a * a).sum(-1) * (b * b).sum(-1) + 1e-6)


def _opaque_motion_share(frames: np.ndarray, radius: int | None) -> float:
    def grey(image: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(
            np.clip(image, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY
        ).astype(np.float32)

    def local(x: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(x, (0, 0), 3.0)

    shares = []
    for t, frame in enumerate(frames):
        if radius is not None or t == 0:
            cover = _temporal_median(
                frames
                if radius is None
                else frames[max(0, t - radius) : t + radius + 1]
            )
            cover_grey = grey(cover)
            c = _band_pass(cover_grey)
            textured = np.sqrt(local(c * c)) > _OVERLAY_MIN_COVER_TEXTURE
        frame_grey = grey(frame)
        f = _band_pass(frame_grey)
        see_through = local(f * c) / np.sqrt(local(f * f) * local(c * c) + 1e-3)
        opaque = (
            (see_through < _OVERLAY_OPAQUE_NCC)
            & (local(np.abs(frame_grey - cover_grey)) > 6.0)
            & textured
        )
        opaque = np.clip(
            cv2.GaussianBlur(opaque.astype(np.float32), (0, 0), 4.0) * 1.5, 0.0, 1.0
        )
        change = np.abs(frame.astype(np.float32) - cover).mean(axis=-1)
        shares.append(float((change * opaque).sum() / (change.sum() + 1e-6)))
    return float(np.median(shares))


def _encode_jpeg(bgr: np.ndarray) -> bytes | None:
    ok, jpeg = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), _JPEG_QUALITY])
    return jpeg.tobytes() if ok else None


def _skin_fraction(bgr_u8: np.ndarray) -> float:
    ycrcb = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2YCrCb)
    mask = (
        (ycrcb[:, :, 0] > 60)
        & (ycrcb[:, :, 1] > 135)
        & (ycrcb[:, :, 1] < 175)
        & (ycrcb[:, :, 2] > 80)
        & (ycrcb[:, :, 2] < 130)
    )
    return float(mask.mean())


def _to_gray_u8(frame: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(np.clip(frame, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)


def _ecc_working_scale(h: int, w: int) -> float:
    return min(1.0, _ECC_MAX_DIM / max(h, w))


def _ecc_downscale(gray: np.ndarray, scale: float) -> np.ndarray:
    if scale >= 1.0:
        return gray
    h, w = gray.shape[:2]
    return cv2.resize(
        gray,
        (max(8, round(w * scale)), max(8, round(h * scale))),
        interpolation=cv2.INTER_AREA,
    )


def _ecc_align(
    reference_small: np.ndarray, small: np.ndarray, mode: int, scale: float = 1.0
) -> np.ndarray | None:
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        cc, warp = cv2.findTransformECC(
            reference_small, small, warp, mode, _ECC_CRITERIA, None, 5
        )
    except cv2.error:
        return None
    if not np.isfinite(cc) or not np.isfinite(warp).all():
        return None
    if scale < 1.0:
        warp = warp.copy()
        warp[:, 2] /= scale
    max_dim = max(reference_small.shape[:2]) / scale
    if np.hypot(warp[0, 2], warp[1, 2]) > _MAX_WARP_TRANSLATION * max_dim:
        return None
    if np.linalg.norm(warp[:, :2] - np.eye(2, dtype=np.float32)) > _MAX_WARP_LINEAR:
        return None
    return warp


def _is_static(reference_gray: np.ndarray, gray: np.ndarray) -> bool:
    try:
        (dx, dy), response = cv2.phaseCorrelate(reference_gray, gray)
    except cv2.error:
        return False
    return bool(
        np.isfinite(dx)
        and np.isfinite(dy)
        and np.isfinite(response)
        and response >= _STATIC_MIN_RESPONSE
        and abs(dx) < _STATIC_SHIFT_PX
        and abs(dy) < _STATIC_SHIFT_PX
    )


def _warp(frame: np.ndarray, warp: np.ndarray) -> np.ndarray:
    return cv2.warpAffine(
        frame,
        warp,
        (frame.shape[1], frame.shape[0]),
        flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _dense_align_residual(
    reference: np.ndarray, residual: np.ndarray, gain: float
) -> tuple[np.ndarray, np.ndarray]:
    h, w = reference.shape[:2]
    scale = min(1.0, _FLOW_MAX_DIM / max(h, w))
    size = (max(8, round(w * scale)), max(8, round(h * scale)))

    def flow_gray(frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.resize(
            np.clip(128 + gray * gain, 0, 255).astype(np.uint8),
            size,
            interpolation=cv2.INTER_AREA,
        )

    try:
        flow = cv2.calcOpticalFlowFarneback(
            flow_gray(reference), flow_gray(residual), None, 0.5, 4, 21, 4, 7, 1.5, 0
        )
        if (
            flow is None
            or flow.shape != (size[1], size[0], 2)
            or not np.isfinite(flow).all()
        ):
            raise ValueError("Invalid general-overlay optical flow")
        flow = cv2.resize(flow, (w, h), interpolation=cv2.INTER_LINEAR) / scale
        if w * scale < 8:
            flow[:, :, 0] *= w * scale / size[0]
        if h * scale < 8:
            flow[:, :, 1] *= h * scale / size[1]
        y, x = np.mgrid[:h, :w].astype(np.float32)
        map_x, map_y = x + flow[:, :, 0], y + flow[:, :, 1]
        if not np.isfinite(map_x).all() or not np.isfinite(map_y).all():
            raise ValueError("Invalid general-overlay sampling coordinates")
        valid = (
            (map_x >= 0) & (map_x < w - 1) & (map_y >= 0) & (map_y < h - 1)
        ).astype(np.float32)
        return cv2.remap(
            residual, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        ), valid
    except (cv2.error, ValueError):
        logger.warning(
            "Failed to refine general-overlay residual alignment; using the unaligned residual",
            exc_info=True,
        )
        return residual, np.ones((h, w), dtype=np.float32)


def _weighted_median(
    samples: list[np.ndarray], weights: list[np.ndarray]
) -> np.ndarray:
    stack = np.stack(samples)
    weight = np.broadcast_to(np.stack(weights)[..., None], stack.shape)
    order = np.argsort(stack, axis=0)
    sorted_values = np.take_along_axis(stack, order, axis=0)
    cumulative = np.cumsum(np.take_along_axis(weight, order, axis=0), axis=0)
    index = (cumulative >= 0.5 * cumulative[-1][None]).argmax(axis=0)
    return np.take_along_axis(sorted_values, index[None], axis=0)[0]


def _native_chroma(bgr_u8: np.ndarray) -> tuple[float, float] | None:
    lab = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2LAB).astype(np.float32)
    lum, a, b = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    bright = lum > np.percentile(lum, 70)
    if bright.sum() <= 100:
        return None
    return float(np.median(a[bright])), float(np.median(b[bright]))


def _skin_plausible(overlays: list[np.ndarray]) -> bool:
    chroma = [c for c in (_native_chroma(o) for o in overlays) if c is not None]
    if not chroma:
        return False
    point = np.array(
        [np.median([c[0] for c in chroma]), np.median([c[1] for c in chroma])],
        dtype=np.float64,
    )
    neutral = np.array([128.0, 128.0])
    axis = np.array(_SKIN_LAB_AB) - neutral
    t = float(np.clip(np.dot(point - neutral, axis) / np.dot(axis, axis), 0.0, 1.0))
    return (
        float(np.linalg.norm(point - (neutral + t * axis))) <= _SKIN_AXIS_MAX_DISTANCE
    )


def _to_grey(bgr_u8: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)


def _overlay_measures(gray: np.ndarray, radius: int | None) -> np.ndarray:
    n = len(gray)
    if radius is None:
        covers = np.median(gray, axis=0)[None]
    else:
        covers = np.stack(
            [
                np.median(gray[max(0, t - radius) : t + radius + 1], axis=0)
                for t in range(n)
            ]
        )
    residual = np.empty_like(gray)
    for t in range(n):
        cover = covers[0 if radius is None else t]
        cover = cover - cover.mean()
        frame = gray[t] - gray[t].mean()
        residual[t] = (
            frame
            - float((frame * cover).sum() / ((cover * cover).sum() + 1e-6)) * cover
        )
    cover_bp = _patches(np.stack([_band_pass(c) for c in covers]))
    frame_bp = _patches(np.stack([_band_pass(f) for f in gray]))
    residual_bp = _patches(np.stack([_band_pass(r) for r in residual]))
    change = _patches(
        np.stack([cv2.GaussianBlur(np.abs(r), (0, 0), 2.0) for r in residual])
    ).mean(-1)
    noise = _patches(
        np.stack([r - cv2.GaussianBlur(r, (0, 0), 1.0) for r in residual])
    ).std(-1)
    changed = change > max(_OVERLAY_MIN_CHANGE, 3.0 * float(np.median(noise)))
    candidates = changed & (cover_bp.std(-1) > _OVERLAY_MIN_COVER_TEXTURE)
    measures = np.zeros(len(_OVERLAY_GLOBAL_WEIGHTS))
    measures[0] = changed.mean()
    if not candidates.any():
        return measures
    see_through = _patch_ncc(frame_bp, cover_bp)
    dependent = np.abs(_patch_ncc(residual_bp, cover_bp))
    structured = residual_bp.std(-1) > 2.0 * noise
    transparent = (
        candidates
        & structured
        & (see_through > _OVERLAY_SEE_THROUGH_NCC)
        & (dependent < _OVERLAY_DEPENDENT_NCC)
    )
    opaque = candidates & (see_through < _OVERLAY_OPAQUE_NCC)
    n_changed = float(changed.sum())
    candidate_see_through = see_through[candidates]
    measures[1:] = (
        np.median(candidate_see_through),
        opaque.sum() / n_changed,
        transparent.sum() / n_changed,
        structured[candidates].mean(),
        (candidate_see_through < _OVERLAY_OPAQUE_NCC).mean(),
        np.log1p(np.median(change[changed])),
    )
    return measures


def _overlay_score_and_radius(stack_u8: np.ndarray) -> tuple[float, int | None]:
    h, w = stack_u8.shape[1:3]
    scale = min(1.0, _OVERLAY_WORK_MAX_DIM / max(h, w))
    size = (max(_OVERLAY_PATCH, int(w * scale)), max(_OVERLAY_PATCH, int(h * scale)))
    gray = np.stack(
        [
            cv2.resize(
                cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), size, interpolation=cv2.INTER_AREA
            )
            for f in stack_u8
        ]
    )
    gray = gray.astype(np.float32)
    whole, local = (
        _overlay_measures(gray, None),
        _overlay_measures(gray, _OVERLAY_LOCAL_RADIUS),
    )
    score = (
        float(
            whole @ np.array(_OVERLAY_GLOBAL_WEIGHTS)
            + local @ np.array(_OVERLAY_LOCAL_WEIGHTS)
        )
        + _OVERLAY_BIAS
    )
    cover_radius = (
        _OVERLAY_LOCAL_RADIUS
        if whole[2] > local[2] + _OVERLAY_LOCAL_OPAQUE_MARGIN
        else None
    )
    return score, cover_radius


def _drop_fade_outliers(
    stack: np.ndarray, raw_median: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    med_luma = float(raw_median.mean())
    if med_luma <= _FADE_MIN_COVER_LUMA or len(stack) <= _MIN_FRAMES:
        return stack, raw_median
    frame_lumas = stack.mean(axis=(1, 2, 3))
    cov_gray = raw_median.mean(axis=-1)
    cg = cov_gray - cov_gray.mean()
    cg_norm = float(np.sqrt((cg * cg).sum())) + 1e-6
    dark_cutoff = min(_FADE_DARK_LUMA_ABS, med_luma * _FADE_DARK_LUMA_RATIO)
    keep: list[int] = []
    for i in range(len(stack)):
        luma = float(frame_lumas[i])
        if luma < dark_cutoff:
            continue
        if abs(luma - med_luma) > _FADE_SHIFT_LUMA_DELTA:
            res = stack[i].astype(np.float32).mean(axis=-1) - cov_gray
            r = res - res.mean()
            dot = float((r * cg).sum())
            corr = dot / (float(np.sqrt((r * r).sum())) * cg_norm + 1e-6)
            if abs(corr) > _FADE_COVER_CORR:
                ortho = r - (dot / (cg_norm * cg_norm)) * cg
                ortho_p99, ortho_p995 = np.percentile(np.abs(ortho), (99.0, 99.5))
                if not _above_static_noise_floor(float(ortho_p99), float(ortho_p995)):
                    continue
        keep.append(i)
    if len(keep) < len(stack) and len(keep) >= _MIN_FRAMES:
        cleaned = stack[keep]
        return cleaned, _temporal_median(cleaned)
    return stack, raw_median


def _luma_and_edge_disagree(
    a_gray: np.ndarray,
    b_gray: np.ndarray,
    *,
    b_zero: np.ndarray | None = None,
    b_zero_norm: float | None = None,
    b_band: np.ndarray | None = None,
    b_band_norm: float | None = None,
) -> bool:
    a0 = a_gray - a_gray.mean()
    a0_norm = float(np.sqrt((a0 * a0).sum()))
    if b_zero is None or b_zero_norm is None:
        b_zero = b_gray - b_gray.mean()
        b_zero_norm = float(np.sqrt((b_zero * b_zero).sum()))
    if a0_norm < 1e-3 or b_zero_norm < 1e-3:
        return False
    raw_ncc = float((a0 * b_zero).sum() / (a0_norm * b_zero_norm + 1e-6))
    if raw_ncc >= _HARD_CUT_RAW_NCC:
        return False

    ab = _band_pass(a_gray)
    ab = ab - ab.mean()
    ab_norm = float(np.sqrt((ab * ab).sum()))
    if b_band is None or b_band_norm is None:
        b_band = _band_pass(b_gray)
        b_band = b_band - b_band.mean()
        b_band_norm = float(np.sqrt((b_band * b_band).sum()))
    if ab_norm < 1e-3 or b_band_norm < 1e-3:
        return False
    edge_ncc = float((ab * b_band).sum() / (ab_norm * b_band_norm + 1e-6))
    return edge_ncc < _HARD_CUT_EDGE_NCC


def _has_hard_scene_cut(stack: np.ndarray, raw_median: np.ndarray) -> bool:
    clean, clean_med = _drop_fade_outliers(stack, raw_median)
    if len(clean) < _MIN_FRAMES:
        return False
    diffs = np.abs(clean[1:].astype(np.float32) - clean[:-1].astype(np.float32)).mean(
        axis=(1, 2, 3)
    )
    if not (diffs > _SHOT_CUT_DIFF).any():
        return False

    h, w = clean.shape[1:3]
    scale = min(1.0, _HARD_CUT_WORK_MAX_DIM / max(h, w))
    size = (max(16, int(w * scale)), max(16, int(h * scale)))
    grays = np.stack(
        [
            cv2.resize(
                cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), size, interpolation=cv2.INTER_AREA
            )
            for f in clean
        ]
    ).astype(np.float32)

    cuts = (
        [0] + [i + 1 for i, d in enumerate(diffs) if d > _SHOT_CUT_DIFF] + [len(clean)]
    )
    seg_meds = [
        np.median(grays[a:b], axis=0).astype(np.float32)
        for a, b in zip(cuts[:-1], cuts[1:])
        if b - a >= _HARD_CUT_MIN_CONSECUTIVE_FRAMES
    ]
    for i in range(len(seg_meds)):
        for j in range(i + 1, len(seg_meds)):
            if _luma_and_edge_disagree(seg_meds[i], seg_meds[j]):
                return True

    med_gray = cv2.resize(
        cv2.cvtColor(np.clip(clean_med, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY),
        size,
        interpolation=cv2.INTER_AREA,
    ).astype(np.float32)
    m0 = med_gray - med_gray.mean()
    m0_norm = float(np.sqrt((m0 * m0).sum()))
    mb = _band_pass(med_gray)
    mb = mb - mb.mean()
    mb_norm = float(np.sqrt((mb * mb).sum()))
    if m0_norm < 1e-3 or mb_norm < 1e-3:
        return False

    run = 0
    for g in grays:
        if _luma_and_edge_disagree(
            g,
            med_gray,
            b_zero=m0,
            b_zero_norm=m0_norm,
            b_band=mb,
            b_band_norm=mb_norm,
        ):
            run += 1
            if run >= _HARD_CUT_MIN_CONSECUTIVE_FRAMES:
                return True
        else:
            run = 0
    return False


def _make_pair(orig_u8: np.ndarray, reveal_u8: np.ndarray) -> np.ndarray:
    sep = np.full(
        (orig_u8.shape[0], _PAIR_SEPARATOR_PX, 3), _PAIR_SEPARATOR_GRAY, dtype=np.uint8
    )
    return np.concatenate([orig_u8, sep, reveal_u8], axis=1)


def _render_reveal_stills(
    originals_u8: np.ndarray,
    raw_median: np.ndarray,
    cover_radius: int | None,
    *,
    max_paired_denoised: int = _PAIRED_DENOISED_STILLS,
) -> tuple[list[bytes], list[str]]:
    originals_u8, raw_median = _drop_fade_outliers(originals_u8, raw_median)
    clean_p99, clean_p995 = _residual_tail_percentiles(originals_u8, raw_median)
    if not _above_static_noise_floor(clean_p99, clean_p995):
        return [], []

    reference_gray = _to_gray_u8(raw_median)
    warps: dict[int, np.ndarray] = {}
    if cover_radius is None and _cover_gradient(reference_gray) >= _MIN_COVER_GRADIENT:
        scale = _ecc_working_scale(*originals_u8.shape[1:3])
        reference_gray_f32 = reference_gray.astype(np.float32)
        reference_small = _ecc_downscale(reference_gray, scale)
        for index, frame_u8 in enumerate(originals_u8):
            gray = cv2.cvtColor(frame_u8, cv2.COLOR_BGR2GRAY)
            if _is_static(reference_gray_f32, gray.astype(np.float32)):
                continue
            warp = _ecc_align(
                reference_small, _ecc_downscale(gray, scale), cv2.MOTION_AFFINE, scale
            )
            if warp is not None:
                warps[index] = warp
    del reference_gray

    if not warps:
        stack: np.ndarray = originals_u8
        median = raw_median
    else:
        stack = np.empty(originals_u8.shape, dtype=np.float32)
        for index, frame_u8 in enumerate(originals_u8):
            warp = warps.get(index)
            stack[index] = (
                frame_u8 if warp is None else _warp(frame_u8.astype(np.float32), warp)
            )
        median = np.median(stack, axis=0)

    windows = np.array_split(
        np.arange(len(stack)), max(1, len(stack) // _WINDOW_FRAMES)
    )
    covers = [
        median
        if cover_radius is None
        else _temporal_median(
            stack[max(0, window[0] - cover_radius) : window[-1] + cover_radius + 1]
        )
        for window in windows
    ]
    motion_energy = np.concatenate(
        [
            _residual_magnitude(stack[window], cover).mean(axis=(1, 2))
            for window, cover in zip(windows, covers)
        ]
    )
    sigma = float(
        np.interp(float(np.median(motion_energy)), _DENOISE_ENERGY, _DENOISE_SIGMA)
    )

    overlays: list[np.ndarray] = []
    overlay_energy: list[float] = []
    skin: list[float] = []
    reference_frames: list[int] = []
    for window, cover in zip(windows, covers):
        ref = int(window[np.argmax(motion_energy[window])])
        reference = stack[ref] - cover
        samples = [reference]
        sample_weights = [np.ones(reference.shape[:2], dtype=np.float32)]
        magnitude = max(1.0, float(np.percentile(np.abs(reference), 85)))
        for i in window:
            if i == ref:
                continue
            aligned_residual, valid = _dense_align_residual(
                reference, stack[i] - cover, min(16.0, 96 / magnitude)
            )
            difference = cv2.GaussianBlur(
                np.abs(aligned_residual - reference).mean(axis=-1), (0, 0), 1.2
            )
            samples.append(aligned_residual)
            sample_weights.append(
                np.exp(-((difference / (0.7 * magnitude)) ** 2)) * valid
            )
        overlay = _weighted_median(samples, sample_weights)
        overlay_energy.append(float(np.abs(overlay).mean()))
        if sigma > 0:
            overlay = cv2.bilateralFilter(overlay, 5, max(1.0, magnitude * 0.18), sigma)
        stretched = _stretch_to_u8(overlay)
        skin.append(_skin_fraction(stretched))
        overlays.append(stretched)
        reference_frames.append(ref)

    skin_plausible = _skin_plausible(overlays)
    if not skin_plausible:
        overlays = [_to_grey(o) for o in overlays]

    score = np.array(overlay_energy) * (0.5 + np.array(skin))

    out: list[bytes] = []
    labels: list[str] = []

    n_paired_denoised = min(max_paired_denoised, len(overlays))
    top_win_idxs = sorted(int(i) for i in np.argsort(-score)[:n_paired_denoised])
    for wi in top_win_idxs:
        encoded = _encode_jpeg(
            _make_pair(originals_u8[reference_frames[wi]], overlays[wi])
        )
        if encoded:
            out.append(encoded)
            labels.append(
                f"Motion-reveal still {len(out)} (left: original frame, right: denoised motion reveal at the same moment)"
            )

    peaks = [int(window[np.argmax(motion_energy[window])]) for window in windows]
    strongest = sorted(range(len(windows)), key=lambda i: -motion_energy[peaks[i]])[
        :_PLAIN_STILLS
    ]
    for wi in sorted(strongest):
        pk = peaks[wi]
        plain = _plain_reveal(stack[pk].astype(np.float32) - covers[wi])
        plain_vis = plain if skin_plausible else _to_grey(plain)
        encoded = _encode_jpeg(_make_pair(originals_u8[pk], plain_vis))
        if encoded:
            out.append(encoded)
            labels.append(
                f"Motion-reveal still {len(out)} (left: original frame, right: raw peak motion reveal at the same moment)"
            )

    picks = np.linspace(
        0, len(overlays) - 1, min(_OVERVIEW_FRAMES, len(overlays))
    ).astype(int)
    tiles = [overlays[i] for i in picks]
    h, w = tiles[0].shape[:2]
    cols = math.ceil(math.sqrt(len(tiles)))
    rows = math.ceil(len(tiles) / cols)
    canvas = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
    for i, tile in enumerate(tiles):
        row, col = divmod(i, cols)
        canvas[row * h : (row + 1) * h, col * w : (col + 1) * w] = tile
    encoded = _encode_jpeg(canvas)
    if encoded:
        out.append(encoded)
        labels.append(
            f"Motion-reveal still {len(out)} (chronological overview grid of motion reveals across the video)"
        )

    return out, labels


def _shot_overlay_score_with_radius(
    sub_u8: np.ndarray,
    sub_gray: np.ndarray,
    min_score: float,
    *,
    max_residual_p99: float = _MAX_RESIDUAL_P99,
    max_opaque_share: float = _SHOT_MAX_OPAQUE_MOTION_SHARE,
) -> tuple[float, int | None] | None:
    whole, local = (
        _overlay_measures(sub_gray, None),
        _overlay_measures(sub_gray, _OVERLAY_LOCAL_RADIUS),
    )
    score = (
        float(
            whole @ np.array(_OVERLAY_GLOBAL_WEIGHTS)
            + local @ np.array(_OVERLAY_LOCAL_WEIGHTS)
        )
        + _OVERLAY_BIAS
    )
    if score < min_score:
        return None
    raw_median = _temporal_median(sub_u8)
    raw_p99, raw_p995 = _residual_tail_percentiles(sub_u8, raw_median)
    if not _above_static_noise_floor(raw_p99, raw_p995) or raw_p99 > max_residual_p99:
        return None
    cover_radius = (
        _OVERLAY_LOCAL_RADIUS
        if whole[2] > local[2] + _OVERLAY_LOCAL_OPAQUE_MARGIN
        else None
    )
    if _opaque_motion_share(sub_u8, cover_radius) > max_opaque_share:
        return None
    return score, cover_radius


def build_general_overlay_exhibits(
    frame_jpegs: list[bytes],
) -> tuple[list[bytes], list[str]]:
    if len(frame_jpegs) < _MIN_FRAMES:
        return [], []
    if len(frame_jpegs) > _MAX_INPUT_FRAMES:
        indices = np.linspace(0, len(frame_jpegs) - 1, _MAX_INPUT_FRAMES).astype(int)
        frame_jpegs = [frame_jpegs[i] for i in indices]

    decoded: list[np.ndarray] = []
    target_hw: tuple[int, int] | None = None
    for frame_bytes in frame_jpegs:
        img = _decode_frame(frame_bytes)
        if img is None:
            continue
        if target_hw is None:
            target_hw = (img.shape[0], img.shape[1])
        elif (img.shape[0], img.shape[1]) != target_hw:
            img = cv2.resize(
                img, (target_hw[1], target_hw[0]), interpolation=cv2.INTER_AREA
            )
        decoded.append(img)
    if len(decoded) < _MIN_FRAMES:
        return [], []

    stack = np.stack(decoded, axis=0)
    raw_median = _temporal_median(stack)
    raw_p99, raw_p995 = _residual_tail_percentiles(stack, raw_median)
    whole_score, whole_cover_radius = _overlay_score_and_radius(stack)

    if (
        _above_static_noise_floor(raw_p99, raw_p995)
        and raw_p99 <= _MAX_RESIDUAL_P99
        and whole_score >= _MIN_SCORE
        and not _has_hard_scene_cut(stack, raw_median)
    ):
        opaque_share = _opaque_motion_share(stack, whole_cover_radius)
        if opaque_share <= _MAX_OPAQUE_MOTION_SHARE:
            stills, labels = _render_reveal_stills(
                stack, raw_median, whole_cover_radius
            )
            if stills:
                return stills, labels

    if len(stack) < _SHOT_SLIDE_WINDOW_FRAMES:
        return [], []
    diffs = np.abs(stack[1:].astype(np.float32) - stack[:-1].astype(np.float32)).mean(
        axis=(1, 2, 3)
    )
    cuts = (
        [0] + [i + 1 for i, d in enumerate(diffs) if d > _SHOT_CUT_DIFF] + [len(stack)]
    )
    windows: set[tuple[int, int]] = {
        (a, b) for a, b in zip(cuts[:-1], cuts[1:]) if b - a >= _SHOT_MIN_WINDOW_FRAMES
    }
    for start in range(
        0, len(stack) - _SHOT_SLIDE_WINDOW_FRAMES + 1, _SHOT_SLIDE_STRIDE
    ):
        end = start + _SHOT_SLIDE_WINDOW_FRAMES
        if float(diffs[start : end - 1].max()) <= _SHOT_SLIDE_MAX_DIFF:
            windows.add((start, end))
    if not windows:
        return [], []

    h, w = stack.shape[1:3]
    scale = min(1.0, _OVERLAY_WORK_MAX_DIM / max(h, w))
    size = (max(_OVERLAY_PATCH, int(w * scale)), max(_OVERLAY_PATCH, int(h * scale)))
    gray_stack = np.stack(
        [
            cv2.resize(
                cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), size, interpolation=cv2.INTER_AREA
            )
            for f in stack
        ]
    ).astype(np.float32)

    candidates: list[tuple[float, int | None, int, int]] = []
    for a, b in sorted(windows):
        scored = _shot_overlay_score_with_radius(
            stack[a:b],
            gray_stack[a:b],
            _SHOT_MIN_SCORE,
            max_residual_p99=_MAX_RESIDUAL_P99,
            max_opaque_share=_SHOT_MAX_OPAQUE_MOTION_SHARE,
        )
        if scored is not None:
            score, radius = scored
            candidates.append((score, radius, a, b))

    candidates.sort(key=lambda item: item[0], reverse=True)
    for _, radius, wa, wb in candidates:
        win_stack = stack[wa:wb]
        win_median = _temporal_median(win_stack)
        stills, labels = _render_reveal_stills(
            win_stack,
            win_median,
            radius,
            max_paired_denoised=_SHOT_PAIRED_DENOISED_STILLS,
        )
        if stills:
            return stills, labels

    return [], []


def build_general_overlay_images(frame_jpegs: list[bytes]) -> list[bytes]:
    stills, _ = build_general_overlay_exhibits(frame_jpegs)
    return stills
