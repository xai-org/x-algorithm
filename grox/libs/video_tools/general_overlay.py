import io
import logging
import math

import av
import cv2
import numpy as np
from av.container import InputContainer
from av.stream import Stream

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

_HARD_CUT_FALLBACK_MIN_SCORE = 1.5
_HARD_CUT_FALLBACK_MIN_SEE_THROUGH = 0.45

_OUTLIER_BLOWOUT_MIN_BASE_P99 = 15.0
_OUTLIER_BLOWOUT_MIN_WIN_P99 = 80.0
_OUTLIER_BLOWOUT_RATIO = 2.5
_RAW_PEAK_DISTINCT_MIN_RATIO = 0.35

_INTERLACE_STD_SMOOTH_SIGMA = 0.4
_INTERLACE_LOCAL_MEAN_SIGMA = 6.0
_INTERLACE_MIN_ACTIVE_STD = 3.5
_INTERLACE_MIN_ACTIVE_FRAC = 0.15
_INTERLACE_RIDGE_RATIO = 1.25
_INTERLACE_RIDGE_MIN_STD = 4.0
_INTERLACE_TROUGH_RATIO = 0.68
_INTERLACE_RUN_WINDOW = 31
_INTERLACE_MIN_RUNS = 5.0
_INTERLACE_DENSITY_BOX = 25
_INTERLACE_MIN_RIDGE_FRAC = 0.22
_INTERLACE_MIN_TROUGH_FRAC = 0.22
_INTERLACE_MIN_FRAME_FRAC = 0.18
_INTERLACE_MIN_ACTIVE_RATIO = 0.30
_INTERLACE_PAIRED_STILLS = 6

_PATH_C_CROP_MARGIN = 0.2
_PATH_C_ALPHA_PINCH_MIN_SPAN = 1.0
_PATH_C_ALPHA_PINCH_MAX_SPAN = 160.0
_PATH_C_ALPHA_PINCH_DARK_LUMA = 15
_PATH_C_ALPHA_PINCH_MAX_DARK = 0.005
_PATH_C_ALPHA_PINCH_BRIGHT_LUMA = 240
_PATH_C_ALPHA_PINCH_MAX_BRIGHT = 0.005

_PATH_C_GATE_CENTERS = (0.33, 0.67)
_PATH_C_BURST_WINDOW_SEC = 0.73
_PATH_C_BURST_FPS = 15.0
_PATH_C_BURST_MAX_FRAMES = 11
_PATH_C_BURST_MIN_FRAMES = 5
_PATH_C_BURST_CUT_DIFF = 28.0
_PATH_C_FLOW_MAX_DIM = 240
_PATH_C_EDGE_MIN_GRAD = 25.0
_PATH_C_EDGE_PERCENTILE = 70.0
_PATH_C_EDGE_DILATE_KERNEL = 11
_PATH_C_BORDER_MARGIN = 0.1
_PATH_C_MIN_FLAT_FRAC = 0.05
_PATH_C_MIN_COVER_P90_GRAD = 40.0
_PATH_C_MAX_COVER_P90_GRAD = 140.0
_PATH_C_MIN_FGR_C = 7.5

_PATH_C_EXHIBIT_MAX_DIM = 480
_PATH_C_SOFT_CLIP_TAU = 12.0
_PATH_C_HIGHPASS_SIGMA = 40.0
_PATH_C_CLAHE_CLIP = 2.2
_PATH_C_CLAHE_GRID = (8, 8)
_PATH_C_STRETCH_PERCENTILES = (1.5, 98.5)

_PATH_C_SLOW_WINDOW_SEC = 6.0
_PATH_C_SLOW_FPS = 7.5
_PATH_C_SLOW_MAX_FRAMES = 45
_PATH_C_SLOW_MIN_FRAMES = 8
_PATH_C_SLOW_PROBE_CENTER = 0.50
_PATH_C_SLOW_MIN_FLOW_MED = 1.0
_PATH_C_SLOW_MIN_GRAD = 0.75
_PATH_C_SLOW_MIN_RATIO = 0.20

_PATH_C_SLOW_EXHIBIT_CENTERS = (0.20, 0.40, 0.60, 0.80)
_PATH_C_SLOW_FAST_EXHIBIT_CENTERS = (0.15, 0.32, 0.50, 0.68, 0.85)
_PATH_C_FAST_ONLY_EXHIBIT_CENTERS = (0.15, 0.29, 0.43, 0.57, 0.71, 0.85)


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


def _overlay_score_and_radius(
    stack_u8: np.ndarray,
) -> tuple[float, int | None, float, float]:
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
    return score, cover_radius, float(whole[1]), float(local[1])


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
    win_blowouts: list[bool] = []
    win_p99s: list[float] = []
    blowout_thresh = max(
        _OUTLIER_BLOWOUT_MIN_WIN_P99, _OUTLIER_BLOWOUT_RATIO * clean_p99
    )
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
        win_p99 = float(np.percentile(np.abs(overlay).mean(axis=-1), 99.0))
        is_blowout = (
            clean_p99 >= _OUTLIER_BLOWOUT_MIN_BASE_P99 and win_p99 > blowout_thresh
        )
        win_blowouts.append(is_blowout)
        win_p99s.append(win_p99)
        if is_blowout:
            clipped_cap = 1.5 * clean_p99
            eff_energy = float(np.minimum(np.abs(overlay), clipped_cap).mean()) * (
                clean_p99 / max(win_p99, 1.0)
            )
            overlay_energy.append(eff_energy)
            clip_bound = 2.0 * clean_p99
            overlay = np.clip(overlay, -clip_bound, clip_bound)
        else:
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
    peak_residuals: list[np.ndarray] = []
    peak_blowouts: list[bool] = []
    peak_scores: list[float] = []
    for i, pk in enumerate(peaks):
        raw_res = stack[pk].astype(np.float32) - covers[i]
        pk_p99 = float(np.percentile(np.abs(raw_res).mean(axis=-1), 99.0))
        pk_blowout = win_blowouts[i] or (
            clean_p99 >= _OUTLIER_BLOWOUT_MIN_BASE_P99 and pk_p99 > blowout_thresh
        )
        peak_residuals.append(raw_res)
        peak_blowouts.append(pk_blowout)
        if pk_blowout:
            clipped_cap = 1.5 * clean_p99
            eff_peak = float(np.minimum(np.abs(raw_res), clipped_cap).mean()) * (
                clean_p99 / max(pk_p99, win_p99s[i], 1.0)
            )
            peak_scores.append(eff_peak)
        else:
            peak_scores.append(float(motion_energy[pk]))
    max_peak_score = max(peak_scores) if peak_scores else 0.0
    top_set = set(top_win_idxs)
    distinct_pool = [
        i
        for i in range(len(windows))
        if i not in top_set
        and peak_scores[i] >= _RAW_PEAK_DISTINCT_MIN_RATIO * max_peak_score
    ]
    strongest = sorted(distinct_pool, key=lambda i: -peak_scores[i])[:_PLAIN_STILLS]
    if len(strongest) < min(_PLAIN_STILLS, len(windows)):
        fallback_pool = [
            i
            for i in sorted(range(len(windows)), key=lambda i: -peak_scores[i])
            if i not in strongest
        ]
        strongest.extend(
            fallback_pool[: min(_PLAIN_STILLS, len(windows)) - len(strongest)]
        )
    for wi in sorted(strongest):
        pk = peaks[wi]
        raw_res = peak_residuals[wi]
        if peak_blowouts[wi]:
            clip_bound = 2.0 * clean_p99
            raw_res = np.clip(raw_res, -clip_bound, clip_bound)
        plain = _plain_reveal(raw_res)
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


def _detect_spatial_interlace(stack_u8: np.ndarray) -> tuple[np.ndarray, float] | None:
    if len(stack_u8) < _MIN_FRAMES:
        return None
    h, w = stack_u8.shape[1:3]
    if h < _INTERLACE_RUN_WINDOW or w < _INTERLACE_RUN_WINDOW:
        return None

    acc = np.zeros(stack_u8.shape[1:], dtype=np.float32)
    acc_sq = np.zeros(stack_u8.shape[1:], dtype=np.float32)
    for frame in stack_u8:
        f = frame.astype(np.float32)
        acc += f
        acc_sq += f * f
    n = float(len(stack_u8))
    mean = acc / n
    t_std = np.sqrt(np.maximum(acc_sq / n - mean * mean, 0.0)).mean(axis=-1)

    t_std_s = (
        cv2.GaussianBlur(t_std, (0, 0), _INTERLACE_STD_SMOOTH_SIGMA)
        if _INTERLACE_STD_SMOOTH_SIGMA > 0
        else t_std
    )
    loc_mean = cv2.GaussianBlur(t_std_s, (0, 0), _INTERLACE_LOCAL_MEAN_SIGMA)
    active = loc_mean > _INTERLACE_MIN_ACTIVE_STD
    active_frac = float(active.mean())
    if active_frac < _INTERLACE_MIN_ACTIVE_FRAC:
        return None

    ridge = (t_std_s > _INTERLACE_RIDGE_RATIO * loc_mean) & (
        t_std_s > _INTERLACE_RIDGE_MIN_STD
    )
    trough = t_std_s < _INTERLACE_TROUGH_RATIO * loc_mean

    pos = t_std_s > loc_mean
    h_flips = np.zeros_like(t_std_s)
    h_flips[:, 1:] = (pos[:, 1:] != pos[:, :-1]).astype(np.float32)
    v_flips = np.zeros_like(t_std_s)
    v_flips[1:, :] = (pos[1:, :] != pos[:-1, :]).astype(np.float32)
    h_runs = cv2.boxFilter(
        h_flips, cv2.CV_32F, (_INTERLACE_RUN_WINDOW, 1), normalize=False
    )
    v_runs = cv2.boxFilter(
        v_flips, cv2.CV_32F, (1, _INTERLACE_RUN_WINDOW), normalize=False
    )
    max_runs = np.maximum(h_runs, v_runs)

    box = (_INTERLACE_DENSITY_BOX, _INTERLACE_DENSITY_BOX)
    ridge_frac = cv2.boxFilter(
        ridge.astype(np.float32), cv2.CV_32F, box, normalize=True
    )
    trough_frac = cv2.boxFilter(
        trough.astype(np.float32), cv2.CV_32F, box, normalize=True
    )

    interlaced = (
        active
        & (max_runs >= _INTERLACE_MIN_RUNS)
        & (ridge_frac >= _INTERLACE_MIN_RIDGE_FRAC)
        & (trough_frac >= _INTERLACE_MIN_TROUGH_FRAC)
    )
    interlaced_frac = float(interlaced.mean())
    if (
        interlaced_frac < _INTERLACE_MIN_FRAME_FRAC
        or (interlaced_frac / active_frac) < _INTERLACE_MIN_ACTIVE_RATIO
    ):
        return None

    med_runs = float(np.median(max_runs[interlaced]))
    recon_sigma = float(
        np.clip(0.75 * (_INTERLACE_RUN_WINDOW / max(med_runs, 1.0)), 1.5, 6.0)
    )
    return t_std, recon_sigma


def _render_spatial_interlace_stills(
    originals_u8: np.ndarray,
    t_std: np.ndarray,
    recon_sigma: float,
) -> tuple[list[bytes], list[str]]:
    loc_mean = cv2.GaussianBlur(t_std, (0, 0), _INTERLACE_LOCAL_MEAN_SIGMA)
    w_raw = np.maximum(t_std - 0.95 * loc_mean, 0.0)
    w_norm = cv2.GaussianBlur(w_raw, (0, 0), 15.0)
    w_soft = np.clip(w_raw / (w_norm + 1e-4), 0.0, 3.0)
    denom = cv2.GaussianBlur(w_soft, (0, 0), recon_sigma)[..., None] + 1e-4

    def _reconstruct(frame_u8: np.ndarray) -> np.ndarray:
        num = cv2.GaussianBlur(
            frame_u8.astype(np.float32) * w_soft[..., None], (0, 0), recon_sigma
        )
        return np.clip(num / denom, 0.0, 255.0).astype(np.uint8)

    n = len(originals_u8)
    pair_idxs = np.unique(
        np.linspace(0, n - 1, min(_INTERLACE_PAIRED_STILLS, n)).astype(int)
    )
    grid_idxs = np.unique(np.linspace(0, n - 1, min(_OVERVIEW_FRAMES, n)).astype(int))
    recons: dict[int, np.ndarray] = {
        int(i): _reconstruct(originals_u8[int(i)])
        for i in np.union1d(pair_idxs, grid_idxs)
    }

    out: list[bytes] = []
    labels: list[str] = []
    for idx in pair_idxs:
        encoded = _encode_jpeg(_make_pair(originals_u8[int(idx)], recons[int(idx)]))
        if encoded:
            out.append(encoded)
            labels.append(
                f"Motion-reveal still {len(out)} (left: original frame, right: de-interlaced hidden-layer reveal at the same moment)"
            )

    grid = _build_overview_grid([recons[int(idx)] for idx in grid_idxs])
    if grid:
        out.append(grid)
        labels.append(
            f"Motion-reveal still {len(out)} (chronological overview grid of de-interlaced hidden-layer reveals across the video)"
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


def _get_video_time_base(container: InputContainer, video_stream: Stream) -> float:
    if video_stream.time_base is not None:
        return float(video_stream.time_base)
    if video_stream.average_rate is not None:
        return float(1 / video_stream.average_rate)
    container_format = container.format.name.lower()
    if "mpegts" in container_format:
        return 1 / 90000
    if "mp4" in container_format or "mov" in container_format:
        return 1 / 30000
    if "avi" in container_format:
        return 1 / 1000000
    return 1 / 1000


def _passes_alpha_pinch(stack: np.ndarray) -> bool:
    h, w = stack.shape[1:3]
    y0 = int(h * _PATH_C_CROP_MARGIN)
    y1 = max(y0 + 1, int(h * (1.0 - _PATH_C_CROP_MARGIN)))
    x0 = int(w * _PATH_C_CROP_MARGIN)
    x1 = max(x0 + 1, int(w * (1.0 - _PATH_C_CROP_MARGIN)))

    p2s: list[float] = []
    p98s: list[float] = []
    darks: list[float] = []
    brights: list[float] = []
    for frame in stack:
        gray = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        p2, p98 = np.percentile(gray, (2.0, 98.0))
        p2s.append(float(p2))
        p98s.append(float(p98))
        darks.append(float((gray < _PATH_C_ALPHA_PINCH_DARK_LUMA).mean()))
        brights.append(float((gray > _PATH_C_ALPHA_PINCH_BRIGHT_LUMA).mean()))

    span = float(np.median(p98s)) - float(np.median(p2s))
    dark = float(np.median(darks))
    bright = float(np.median(brights))
    return (
        _PATH_C_ALPHA_PINCH_MIN_SPAN <= span < _PATH_C_ALPHA_PINCH_MAX_SPAN
        and dark < _PATH_C_ALPHA_PINCH_MAX_DARK
        and bright < _PATH_C_ALPHA_PINCH_MAX_BRIGHT
    )


def _window_bounds(
    total_duration: float, center_frac: float, window_sec: float
) -> tuple[float, float]:
    half = window_sec * 0.5
    center = center_frac * total_duration
    t0 = max(0.0, min(center - half, max(0.0, total_duration - window_sec)))
    t1 = min(total_duration, t0 + window_sec)
    return t0, t1


def _decode_burst(
    container: InputContainer,
    total_duration: float,
    center_frac: float,
    window_sec: float,
    fps: float,
    max_frames: int,
    max_dim: int,
    *,
    grayscale: bool = False,
) -> list[np.ndarray]:
    video_stream = next((s for s in container.streams if s.type == "video"), None)
    if video_stream is None or total_duration <= 0:
        return []
    time_base = _get_video_time_base(container, video_stream)
    t0, t1 = _window_bounds(total_duration, center_frac, window_sec)
    if t1 <= t0 + 1e-3:
        return []

    min_dt = 0.9 / fps
    fmt = "gray" if grayscale else "bgr24"
    out: list[np.ndarray] = []
    target_hw: tuple[int, int] | None = None
    last_t: float | None = None

    try:
        container.seek(int(t0 / time_base), stream=video_stream)
        for frame in container.decode(video=0):
            if frame.pts is None:
                continue
            t = float(frame.pts * time_base)
            if t < t0 - 1e-3:
                continue
            if t > t1 + 1e-3:
                break
            if last_t is not None and (t - last_t) < min_dt:
                continue
            fw, fh = frame.width, frame.height
            if fw <= 0 or fh <= 0:
                continue
            scale = min(1.0, max_dim / max(fw, fh))
            rw = max(1, round(fw * scale))
            rh = max(1, round(fh * scale))
            arr = frame.to_ndarray(width=rw, height=rh, format=fmt)
            if target_hw is None:
                target_hw = (arr.shape[0], arr.shape[1])
            elif (arr.shape[0], arr.shape[1]) != target_hw:
                arr = cv2.resize(
                    arr, (target_hw[1], target_hw[0]), interpolation=cv2.INTER_AREA
                )
            out.append(arr)
            last_t = t
            if len(out) >= max_frames:
                break
    except Exception:
        logger.warning(
            "Failed to decode Path C burst at center_frac=%.2f",
            center_frac,
            exc_info=True,
        )
        return []
    return out


def _farneback_step(prev_gray: np.ndarray, curr_gray: np.ndarray) -> np.ndarray | None:
    try:
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, curr_gray, None, 0.5, 3, 21, 3, 5, 1.1, 0
        )
    except cv2.error:
        return None
    if (
        flow is None
        or flow.shape[:2] != prev_gray.shape[:2]
        or not np.isfinite(flow).all()
    ):
        return None
    return flow


def _chain_flow_align(
    frames: np.ndarray,
    *,
    flow_grays: list[np.ndarray] | None = None,
    flow_max_dim: int = _PATH_C_FLOW_MAX_DIM,
) -> tuple[np.ndarray, float]:
    n = len(frames)
    h, w = frames.shape[1:3]
    mid = n // 2

    if flow_grays is None:
        scale = min(1.0, flow_max_dim / max(h, w))
        fw, fh = max(8, round(w * scale)), max(8, round(h * scale))
        grays: list[np.ndarray] = []
        for f in frames:
            g = (
                f
                if f.ndim == 2
                else cv2.cvtColor(
                    np.clip(f, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY
                )
            )
            if g.dtype != np.uint8:
                g = np.clip(g, 0, 255).astype(np.uint8)
            if (g.shape[0], g.shape[1]) != (fh, fw):
                g = cv2.resize(g, (fw, fh), interpolation=cv2.INTER_AREA)
            grays.append(g)
    else:
        grays = flow_grays
        fh, fw = grays[0].shape[:2]

    gy_small, gx_small = np.mgrid[:fh, :fw].astype(np.float32)
    gy_full, gx_full = np.mgrid[:h, :w].astype(np.float32)
    sx, sy = float(w) / float(fw), float(h) / float(fh)

    aligned = np.empty(frames.shape, dtype=np.float32)
    aligned[mid] = frames[mid].astype(np.float32)
    step_mags: list[float] = []

    def _warp_with_flow(idx: int, cum_flow: np.ndarray) -> np.ndarray:
        if (fh, fw) != (h, w):
            up = cv2.resize(cum_flow, (w, h), interpolation=cv2.INTER_LINEAR)
            dx = up[..., 0] * sx
            dy = up[..., 1] * sy
        else:
            dx = cum_flow[..., 0]
            dy = cum_flow[..., 1]
        return cv2.remap(
            frames[idx].astype(np.float32),
            gx_full + dx,
            gy_full + dy,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    def _compose(cum_flow: np.ndarray, step_flow: np.ndarray) -> np.ndarray:
        map_x = gx_small + cum_flow[..., 0]
        map_y = gy_small + cum_flow[..., 1]
        sampled = cv2.remap(
            step_flow, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        return cum_flow + sampled

    cum = np.zeros((fh, fw, 2), dtype=np.float32)
    for i in range(mid + 1, n):
        step = _farneback_step(grays[i - 1], grays[i])
        if step is not None:
            step_mags.append(float(np.median(np.hypot(step[..., 0], step[..., 1]))))
            cum = _compose(cum, step)
        aligned[i] = _warp_with_flow(i, cum)

    cum = np.zeros((fh, fw, 2), dtype=np.float32)
    for i in range(mid - 1, -1, -1):
        step = _farneback_step(grays[i + 1], grays[i])
        if step is not None:
            step_mags.append(float(np.median(np.hypot(step[..., 0], step[..., 1]))))
            cum = _compose(cum, step)
        aligned[i] = _warp_with_flow(i, cum)

    flow_med = float(np.median(step_mags)) if step_mags else 0.0
    return aligned, flow_med


def _trim_burst_at_cuts(burst_grays: list[np.ndarray]) -> list[np.ndarray]:
    n = len(burst_grays)
    if n < 2:
        return burst_grays
    mid = n // 2
    lo = mid
    while (
        lo > 0
        and float(cv2.absdiff(burst_grays[lo], burst_grays[lo - 1]).mean())
        <= _PATH_C_BURST_CUT_DIFF
    ):
        lo -= 1
    hi = mid + 1
    while (
        hi < n
        and float(cv2.absdiff(burst_grays[hi], burst_grays[hi - 1]).mean())
        <= _PATH_C_BURST_CUT_DIFF
    ):
        hi += 1
    return burst_grays[lo:hi]


def _flat_interior_residual_gradient(
    burst_grays: list[np.ndarray],
) -> tuple[float, float]:
    if len(burst_grays) < _PATH_C_BURST_MIN_FRAMES:
        return 0.0, 0.0
    stack = np.stack(burst_grays, axis=0)
    aligned, flow_med = _chain_flow_align(stack, flow_grays=burst_grays)
    med = np.median(aligned, axis=0).astype(np.float32)
    h, w = med.shape

    cg = np.hypot(
        cv2.Sobel(med, cv2.CV_32F, 1, 0, ksize=3),
        cv2.Sobel(med, cv2.CV_32F, 0, 1, ksize=3),
    )
    cg_p90 = float(np.percentile(cg, 90.0))
    if cg_p90 < _PATH_C_MIN_COVER_P90_GRAD or cg_p90 > _PATH_C_MAX_COVER_P90_GRAD:
        return 0.0, flow_med
    edge_thresh = max(
        _PATH_C_EDGE_MIN_GRAD, float(np.percentile(cg, _PATH_C_EDGE_PERCENTILE))
    )
    edges = (cg > edge_thresh).astype(np.uint8)
    kernel = np.ones(
        (_PATH_C_EDGE_DILATE_KERNEL, _PATH_C_EDGE_DILATE_KERNEL), dtype=np.uint8
    )
    flat = cv2.dilate(edges, kernel) == 0

    by = max(1, int(h * _PATH_C_BORDER_MARGIN))
    bx = max(1, int(w * _PATH_C_BORDER_MARGIN))
    flat[:by, :] = False
    flat[h - by :, :] = False
    flat[:, :bx] = False
    flat[:, w - bx :] = False
    if float(flat.mean()) < _PATH_C_MIN_FLAT_FRAC:
        return 0.0, flow_med

    frame_fgr: list[float] = []
    for frame in aligned:
        res = frame - med
        rg = np.hypot(
            cv2.Sobel(res, cv2.CV_32F, 1, 0, ksize=3),
            cv2.Sobel(res, cv2.CV_32F, 0, 1, ksize=3),
        )
        frame_fgr.append(float(rg[flat].mean()))
    return float(np.median(frame_fgr)), flow_med


def _screen_path_c_bursts(
    container: InputContainer, total_duration: float
) -> tuple[float, float]:
    fgrs: list[float] = []
    flows: list[float] = []
    for center in _PATH_C_GATE_CENTERS:
        burst = _decode_burst(
            container,
            total_duration,
            center,
            _PATH_C_BURST_WINDOW_SEC,
            _PATH_C_BURST_FPS,
            _PATH_C_BURST_MAX_FRAMES,
            _PATH_C_FLOW_MAX_DIM,
            grayscale=True,
        )
        burst = _trim_burst_at_cuts(burst)
        if len(burst) < _PATH_C_BURST_MIN_FRAMES:
            continue
        fgr, flow_med = _flat_interior_residual_gradient(burst)
        fgrs.append(fgr)
        flows.append(flow_med)
    if not fgrs:
        return 0.0, 0.0
    return max(fgrs), float(np.median(flows))


def _poisson_2d_neumann(gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    h, w = gx.shape
    div = np.zeros((h, w), dtype=np.float32)
    div[:, 0] = gx[:, 0]
    if w > 1:
        div[:, 1:] = gx[:, 1:] - gx[:, :-1]
    div[0, :] += gy[0, :]
    if h > 1:
        div[1:, :] += gy[1:, :] - gy[:-1, :]

    div_pad = np.concatenate([div, div[:, ::-1]], axis=1)
    div_pad = np.concatenate([div_pad, div_pad[::-1, :]], axis=0)

    fy = np.fft.fftfreq(2 * h)[:, None]
    fx = np.fft.rfftfreq(2 * w)[None, :]
    denom = (2.0 * np.cos(2.0 * np.pi * fx) - 2.0) + (
        2.0 * np.cos(2.0 * np.pi * fy) - 2.0
    )
    denom[0, 0] = 1.0

    spectrum = np.fft.rfft2(div_pad) / denom
    spectrum[0, 0] = 0.0
    recon = np.fft.irfft2(spectrum, s=(2 * h, 2 * w))[:h, :w]
    return recon.astype(np.float32)


def _forward_gradients(stack: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gx = np.zeros_like(stack, dtype=np.float32)
    gy = np.zeros_like(stack, dtype=np.float32)
    gx[..., :, :-1, :] = stack[..., :, 1:, :] - stack[..., :, :-1, :]
    gy[..., :-1, :, :] = stack[..., 1:, :, :] - stack[..., :-1, :, :]
    return gx, gy


def _stretch_and_clahe(bgr_f32: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(bgr_f32, _PATH_C_STRETCH_PERCENTILES)
    scale = 255.0 / max(float(hi - lo), 1e-3)
    u8 = np.clip((bgr_f32 - lo) * scale, 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(u8, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(
        clipLimit=_PATH_C_CLAHE_CLIP, tileGridSize=_PATH_C_CLAHE_GRID
    ).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def _slow_grad_poisson(
    frames_bgr: list[np.ndarray],
) -> tuple[np.ndarray, float, float] | None:
    if len(frames_bgr) < _PATH_C_SLOW_MIN_FRAMES:
        return None
    stack = np.stack(frames_bgr, axis=0).astype(np.float32)
    gx, gy = _forward_gradients(stack)
    med_gx = np.median(gx, axis=0)
    med_gy = np.median(gy, axis=0)

    slow_g = float(np.hypot(med_gx, med_gy).mean())
    orig_g = float(np.hypot(gx, gy).mean())
    slow_ratio = slow_g / (orig_g + 1e-6)

    recon = np.stack(
        [_poisson_2d_neumann(med_gx[..., c], med_gy[..., c]) for c in range(3)], axis=-1
    )
    return _stretch_and_clahe(recon), slow_g, slow_ratio


def _fast_flow_grad_poisson(
    frames_bgr: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray] | None:
    if len(frames_bgr) < _PATH_C_BURST_MIN_FRAMES:
        return None
    stack_u8 = np.stack(frames_bgr, axis=0)
    mid = len(stack_u8) // 2
    aligned, _ = _chain_flow_align(stack_u8)
    gx, gy = _forward_gradients(aligned)
    med_gx = np.median(gx, axis=0)
    med_gy = np.median(gy, axis=0)

    tau = _PATH_C_SOFT_CLIP_TAU
    rgx = np.tanh((gx - med_gx) / tau) * tau
    rgy = np.tanh((gy - med_gy) / tau) * tau

    n, h, w = aligned.shape[:3]
    residuals = np.empty((n, h, w, 3), dtype=np.float32)
    for t in range(n):
        for c in range(3):
            u = _poisson_2d_neumann(rgx[t, ..., c], rgy[t, ..., c])
            residuals[t, ..., c] = u - cv2.GaussianBlur(
                u, (0, 0), _PATH_C_HIGHPASS_SIGMA
            )

    scale = min(1.0, _PATH_C_FLOW_MAX_DIM / max(h, w))
    fw, fh = max(8, round(w * scale)), max(8, round(h * scale))
    res_grays: list[np.ndarray] = []
    for t in range(n):
        gray_f = residuals[t].mean(axis=-1)
        g_u8 = _stretch_to_u8(gray_f)
        if (g_u8.shape[0], g_u8.shape[1]) != (fh, fw):
            g_u8 = cv2.resize(g_u8, (fw, fh), interpolation=cv2.INTER_AREA)
        res_grays.append(g_u8)

    aligned_res, _ = _chain_flow_align(residuals, flow_grays=res_grays)
    reveal_u8 = _stretch_and_clahe(np.median(aligned_res, axis=0))
    return stack_u8[mid], reveal_u8


def _probe_hidden_slow(
    container: InputContainer, total_duration: float, flow_med: float
) -> bool:
    if flow_med < _PATH_C_SLOW_MIN_FLOW_MED:
        return False
    probe_frames = _decode_burst(
        container,
        total_duration,
        _PATH_C_SLOW_PROBE_CENTER,
        _PATH_C_SLOW_WINDOW_SEC,
        _PATH_C_SLOW_FPS,
        _PATH_C_SLOW_MAX_FRAMES,
        _PATH_C_EXHIBIT_MAX_DIM,
    )
    probe = _slow_grad_poisson(probe_frames)
    if probe is None:
        return False
    _, slow_g, slow_ratio = probe
    return slow_g >= _PATH_C_SLOW_MIN_GRAD and slow_ratio >= _PATH_C_SLOW_MIN_RATIO


def _build_overview_grid(tiles: list[np.ndarray]) -> bytes | None:
    if not tiles:
        return None
    h, w = tiles[0].shape[:2]
    cols = math.ceil(math.sqrt(len(tiles)))
    rows = math.ceil(len(tiles) / cols)
    canvas = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
    for i, tile in enumerate(tiles):
        if tile.shape[:2] != (h, w):
            tile = cv2.resize(tile, (w, h), interpolation=cv2.INTER_AREA)
        row, col = divmod(i, cols)
        canvas[row * h : (row + 1) * h, col * w : (col + 1) * w] = tile
    return _encode_jpeg(canvas)


def _render_path_c_exhibits(
    container: InputContainer,
    total_duration: float,
    *,
    has_hidden_slow: bool,
) -> tuple[list[bytes], list[str]]:
    out: list[bytes] = []
    labels: list[str] = []
    grid_tiles: list[np.ndarray] = []

    if has_hidden_slow:
        seen_slow: set[tuple[float, float]] = set()
        for center in _PATH_C_SLOW_EXHIBIT_CENTERS:
            t0, t1 = _window_bounds(total_duration, center, _PATH_C_SLOW_WINDOW_SEC)
            key = (round(t0, 1), round(t1, 1))
            if key in seen_slow:
                continue
            seen_slow.add(key)
            frames = _decode_burst(
                container,
                total_duration,
                center,
                _PATH_C_SLOW_WINDOW_SEC,
                _PATH_C_SLOW_FPS,
                _PATH_C_SLOW_MAX_FRAMES,
                _PATH_C_EXHIBIT_MAX_DIM,
            )
            res = _slow_grad_poisson(frames)
            if res is None:
                continue
            reveal_u8, _, _ = res
            orig_u8 = frames[len(frames) // 2]
            encoded = _encode_jpeg(_make_pair(orig_u8, reveal_u8))
            if encoded:
                out.append(encoded)
                labels.append(
                    f"Motion-reveal still {len(out)} (left: original frame, right: slow hidden-layer gradient reveal over the surrounding 6s window)"
                )
                grid_tiles.append(reveal_u8)

    fast_centers = (
        _PATH_C_SLOW_FAST_EXHIBIT_CENTERS
        if has_hidden_slow
        else _PATH_C_FAST_ONLY_EXHIBIT_CENTERS
    )
    seen_fast: set[tuple[float, float]] = set()
    for center in fast_centers:
        t0, t1 = _window_bounds(total_duration, center, _PATH_C_BURST_WINDOW_SEC)
        key = (round(t0, 2), round(t1, 2))
        if key in seen_fast:
            continue
        seen_fast.add(key)
        frames = _decode_burst(
            container,
            total_duration,
            center,
            _PATH_C_BURST_WINDOW_SEC,
            _PATH_C_BURST_FPS,
            _PATH_C_BURST_MAX_FRAMES,
            _PATH_C_EXHIBIT_MAX_DIM,
        )
        res = _fast_flow_grad_poisson(frames)
        if res is None:
            continue
        orig_u8, reveal_u8 = res
        encoded = _encode_jpeg(_make_pair(orig_u8, reveal_u8))
        if encoded:
            out.append(encoded)
            labels.append(
                f"Motion-reveal still {len(out)} (left: original frame, right: flow-aligned hidden-layer gradient reveal at the same moment)"
            )
            grid_tiles.append(reveal_u8)

    grid = _build_overview_grid(grid_tiles[:_OVERVIEW_FRAMES])
    if grid:
        out.append(grid)
        labels.append(
            f"Motion-reveal still {len(out)} (chronological overview grid of hidden-layer reveals across the video)"
        )

    return out, labels


def _resolve_container_duration(
    container: InputContainer, total_duration: float | None
) -> float:
    if total_duration is not None and total_duration > 0:
        return float(total_duration)
    if container.duration:
        return float(container.duration / av.time_base)
    return 0.0


def build_general_overlay_exhibits(
    frame_jpegs: list[bytes],
    *,
    container: InputContainer | None = None,
    total_duration: float | None = None,
    video_bytes: bytes | None = None,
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
    if _above_static_noise_floor(raw_p99, raw_p995):
        clean_stack, _ = _drop_fade_outliers(stack, raw_median)
        interlace = _detect_spatial_interlace(clean_stack)
        if interlace is not None:
            t_std, recon_sigma = interlace
            stills, labels = _render_spatial_interlace_stills(
                clean_stack, t_std, recon_sigma
            )
            if stills:
                return stills, labels

    whole_score, whole_cover_radius, whole_see_through, local_see_through = (
        _overlay_score_and_radius(stack)
    )

    has_video_source = container is not None or video_bytes is not None
    owned_container: InputContainer | None = None
    path_c_screen_cache: tuple[bool, float, float] | None = None

    def _get_container_and_duration() -> tuple[InputContainer, float] | None:
        nonlocal owned_container
        if container is not None:
            dur = _resolve_container_duration(container, total_duration)
            return (container, dur) if dur > 0 else None
        if video_bytes is None:
            return None
        if owned_container is None:
            try:
                opened = av.open(io.BytesIO(video_bytes))
                if not isinstance(opened, InputContainer):
                    opened.close()
                    return None
                owned_container = opened
            except Exception:
                logger.warning(
                    "Failed to open video_bytes for Path C screening", exc_info=True
                )
                return None
        dur = _resolve_container_duration(owned_container, total_duration)
        return (owned_container, dur) if dur > 0 else None

    def _run_path_c_screen() -> tuple[bool, float, float]:
        nonlocal path_c_screen_cache
        if path_c_screen_cache is not None:
            return path_c_screen_cache
        if not has_video_source or not _passes_alpha_pinch(stack):
            path_c_screen_cache = (False, 0.0, 0.0)
            return path_c_screen_cache
        resolved = _get_container_and_duration()
        if resolved is None:
            path_c_screen_cache = (False, 0.0, 0.0)
            return path_c_screen_cache
        src_container, src_duration = resolved
        fgr_c, flow_med = _screen_path_c_bursts(src_container, src_duration)
        path_c_screen_cache = (fgr_c >= _PATH_C_MIN_FGR_C, fgr_c, flow_med)
        return path_c_screen_cache

    def _try_path_c(
        *, require_hidden_slow: bool = False
    ) -> tuple[list[bytes], list[str]]:
        passed, _, flow_med = _run_path_c_screen()
        if not passed:
            return [], []
        if require_hidden_slow and flow_med < _PATH_C_SLOW_MIN_FLOW_MED:
            return [], []
        resolved = _get_container_and_duration()
        if resolved is None:
            return [], []
        src_container, src_duration = resolved
        has_hidden_slow = _probe_hidden_slow(src_container, src_duration, flow_med)
        if require_hidden_slow and not has_hidden_slow:
            return [], []
        return _render_path_c_exhibits(
            src_container, src_duration, has_hidden_slow=has_hidden_slow
        )

    try:
        path_a_gates_passed = (
            _above_static_noise_floor(raw_p99, raw_p995)
            and raw_p99 <= _MAX_RESIDUAL_P99
            and whole_score >= _MIN_SCORE
        )
        has_hard_cut = (
            _has_hard_scene_cut(stack, raw_median) if path_a_gates_passed else False
        )
        if path_a_gates_passed and not has_hard_cut:
            opaque_share = _opaque_motion_share(stack, whole_cover_radius)
            if opaque_share <= _MAX_OPAQUE_MOTION_SHARE:
                slow_stills, slow_labels = _try_path_c(require_hidden_slow=True)
                if slow_stills:
                    return slow_stills, slow_labels
                stills, labels = _render_reveal_stills(
                    stack, raw_median, whole_cover_radius
                )
                if stills:
                    return stills, labels

        if len(stack) >= _SHOT_SLIDE_WINDOW_FRAMES:
            diffs = np.abs(
                stack[1:].astype(np.float32) - stack[:-1].astype(np.float32)
            ).mean(axis=(1, 2, 3))
            cuts = (
                [0]
                + [i + 1 for i, d in enumerate(diffs) if d > _SHOT_CUT_DIFF]
                + [len(stack)]
            )
            windows: set[tuple[int, int]] = {
                (a, b)
                for a, b in zip(cuts[:-1], cuts[1:])
                if b - a >= _SHOT_MIN_WINDOW_FRAMES
            }
            for start in range(
                0, len(stack) - _SHOT_SLIDE_WINDOW_FRAMES + 1, _SHOT_SLIDE_STRIDE
            ):
                end = start + _SHOT_SLIDE_WINDOW_FRAMES
                if float(diffs[start : end - 1].max()) <= _SHOT_SLIDE_MAX_DIFF:
                    windows.add((start, end))

            if windows:
                h, w = stack.shape[1:3]
                scale = min(1.0, _OVERLAY_WORK_MAX_DIM / max(h, w))
                size = (
                    max(_OVERLAY_PATCH, int(w * scale)),
                    max(_OVERLAY_PATCH, int(h * scale)),
                )
                gray_stack = np.stack(
                    [
                        cv2.resize(
                            cv2.cvtColor(f, cv2.COLOR_BGR2GRAY),
                            size,
                            interpolation=cv2.INTER_AREA,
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
                        path_c_stills, path_c_labels = _try_path_c()
                        if path_c_stills:
                            return path_c_stills, path_c_labels
                        return stills, labels

            if (
                has_hard_cut
                and whole_score >= _HARD_CUT_FALLBACK_MIN_SCORE
                and min(whole_see_through, local_see_through)
                >= _HARD_CUT_FALLBACK_MIN_SEE_THROUGH
            ):
                fallback_radius = (
                    None
                    if (
                        whole_cover_radius is None
                        and whole_see_through > local_see_through
                    )
                    else _OVERLAY_LOCAL_RADIUS
                )
                if (
                    _opaque_motion_share(stack, fallback_radius)
                    <= _MAX_OPAQUE_MOTION_SHARE
                ):
                    fallback_stills, fallback_labels = _render_reveal_stills(
                        stack, raw_median, fallback_radius
                    )
                    if fallback_stills:
                        return fallback_stills, fallback_labels

        path_c_stills, path_c_labels = _try_path_c()
        if path_c_stills:
            return path_c_stills, path_c_labels

        return [], []
    finally:
        if owned_container is not None:
            owned_container.close()


def build_general_overlay_images(
    frame_jpegs: list[bytes],
    *,
    container: InputContainer | None = None,
    total_duration: float | None = None,
    video_bytes: bytes | None = None,
) -> list[bytes]:
    stills, _ = build_general_overlay_exhibits(
        frame_jpegs,
        container=container,
        total_duration=total_duration,
        video_bytes=video_bytes,
    )
    return stills
