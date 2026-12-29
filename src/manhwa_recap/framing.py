"""Zero-mosaic 9:16 framing rules, pan velocity capping, and stacked-strip assembly."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from manhwa_recap.models import TimelineSegment

FramingKind = Literal["card", "tall_pan", "near_fill", "short_wide"]

# Solid deep-ink background (#09090d) and subtle hairline border (#2a2a36).
DEEP_INK_BGR: tuple[int, int, int] = (13, 9, 9)
DEEP_INK_RGB: tuple[int, int, int] = (9, 9, 13)
HAIRLINE_BGR: tuple[int, int, int] = (54, 42, 42)
HAIRLINE_RGB: tuple[int, int, int] = (42, 42, 54)

TALL_RATIO_MIN: float = 1.80
NEAR_FILL_RATIO_MIN: float = 1.38
NEAR_FILL_MAX_SIDE_TRIM: float = 0.12
MAX_PAN_SPEED_1080W: float = 380.0
DEFAULT_GUTTER_1080W: int = 18


@dataclass(frozen=True)
class FramePlacement:
    """Rigid 2D affine mapping between output pixel coordinates and normalized source UVs.

    For an output pixel center ``(px, py)`` in ``[0, out_w] x [0, out_h]`` (origin top-left):
        u = (px - out_cx) / (img_w * scale) + src_cx_norm
        v = (py - out_cy) / (img_h * scale) + src_cy_norm
    """

    framing: FramingKind
    scale: float
    src_cx_norm: float
    src_cy_norm: float
    out_cx: float
    out_cy: float
    bg_rgb: tuple[int, int, int]
    draw_hairline: bool
    parallax_px: tuple[float, float]


def classify_framing(width: int, height: int, is_card: bool = False) -> FramingKind:
    """Classify panel framing according to the zero-mosaic 9:16 aspect rules."""
    if is_card:
        return "card"
    if width <= 0 or height <= 0:
        raise ValueError(f"Panel dimensions must be positive, got ({width}, {height})")
    ratio = height / float(width)
    if ratio >= TALL_RATIO_MIN:
        return "tall_pan"
    if ratio >= NEAR_FILL_RATIO_MIN:
        return "near_fill"
    return "short_wide"


def group_stacked_short_panels(segments: list[TimelineSegment]) -> list[list[TimelineSegment]]:
    """Group consecutive ``short_wide`` panels within the same beat for vertical stacking."""
    if not segments:
        return []

    groups: list[list[TimelineSegment]] = []
    current: list[TimelineSegment] = []

    def _is_stackable(seg: TimelineSegment) -> bool:
        if seg.is_card or seg.width <= 0 or seg.height <= 0:
            return False
        return classify_framing(seg.width, seg.height, is_card=False) == "short_wide"

    for seg in segments:
        if _is_stackable(seg):
            if current and current[0].beat_id == seg.beat_id and current[-1].panel_id != seg.panel_id:
                current.append(seg)
            else:
                if current:
                    groups.append(current)
                current = [seg]
        else:
            if current:
                groups.append(current)
                current = []
            groups.append([seg])

    if current:
        groups.append(current)
    return groups


def capped_pan_travel(
    panel_h: int,
    view_h: int,
    dur_s: float,
    out_w: int = 1080,
) -> tuple[float, float]:
    """Return centered vertical pan bounds ``(y0, y1)`` capped at 380 px/s at 1080w."""
    avail = max(0.0, float(panel_h - view_h))
    if avail <= 0.0 or dur_s <= 0.0:
        mid = avail * 0.5
        return (mid, mid)

    max_speed = MAX_PAN_SPEED_1080W * (max(out_w, 1) / 1080.0)
    travel = min(avail, max_speed * float(dur_s))
    y0 = (avail - travel) * 0.5
    return (y0, y0 + travel)


def scaled_gutter(out_w: int, base_gutter_1080: int = DEFAULT_GUTTER_1080W) -> int:
    """Scale the 1080w gutter thickness proportionally for another output width."""
    return max(2, int(round(base_gutter_1080 * (max(out_w, 1) / 1080.0))))


def _to_bgr_uint8(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    elif arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected 2D or 3/4-channel image, got shape {arr.shape}")
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def build_stacked_strip(
    images: list[np.ndarray],
    out_w: int,
    gutter_px: int = DEFAULT_GUTTER_1080W,
) -> np.ndarray:
    """Vertically stack OpenCV BGR images to width ``out_w`` with solid ``#09090d`` gutters.

    Expects and returns OpenCV BGR uint8 ``(H, W, 3)`` arrays.
    """
    if not images:
        raise ValueError("images must contain at least one image")
    if out_w <= 0:
        raise ValueError(f"out_w must be positive, got {out_w}")
    gutter_px = max(0, int(gutter_px))

    resized: list[np.ndarray] = []
    for raw in images:
        img = _to_bgr_uint8(raw)
        h, w = img.shape[:2]
        if w <= 0 or h <= 0:
            raise ValueError(f"Invalid image dimensions: ({w}, {h})")
        new_h = max(1, int(round(h * (out_w / float(w)))))
        if w == out_w and h == new_h:
            resized.append(img.copy())
        else:
            interp = cv2.INTER_AREA if out_w < w else cv2.INTER_CUBIC
            resized.append(cv2.resize(img, (out_w, new_h), interpolation=interp))

    total_h = sum(r.shape[0] for r in resized) + gutter_px * max(0, len(resized) - 1)
    canvas = np.empty((total_h, out_w, 3), dtype=np.uint8)
    canvas[:, :] = DEEP_INK_BGR

    y = 0
    for idx, r in enumerate(resized):
        h = r.shape[0]
        canvas[y : y + h, :] = r
        y += h + (gutter_px if idx < len(resized) - 1 else 0)
    return canvas


def edge_median_rgb(img_rgb: np.ndarray) -> tuple[int, int, int]:
    """Compute the median RGB color along the outer border strips of a card image."""
    h, w = img_rgb.shape[:2]
    band = max(1, min(6, min(h, w) // 16))
    strips = [
        img_rgb[:band, :].reshape(-1, 3),
        img_rgb[-band:, :].reshape(-1, 3),
        img_rgb[:, :band].reshape(-1, 3),
        img_rgb[:, -band:].reshape(-1, 3),
    ]
    border = np.concatenate(strips, axis=0)
    med = np.median(border, axis=0)
    return (int(round(med[0])), int(round(med[1])), int(round(med[2])))


def _ease_smooth(u: float) -> float:
    t = max(0.0, min(1.0, float(u)))
    return t * t * (3.0 - 2.0 * t)


def _ease_out_cubic(u: float) -> float:
    t = max(0.0, min(1.0, float(u)))
    inv = 1.0 - t
    return 1.0 - inv * inv * inv


def estimate_subject_focus(
    panel_bgr: np.ndarray,
    fg_mask: np.ndarray | None = None,
) -> tuple[float, float]:
    """Estimate normalized ``(subject_x, subject_y)`` focal point for framing/zooms.

    Uses the foreground cutout mask centroid (biased upward toward faces) when
    available with >= 2% coverage; otherwise falls back to a fast downscaled
    Sobel-edge + HSV-saturation saliency centroid.
    """
    if panel_bgr is None or panel_bgr.size == 0:
        return (0.5, 0.45)

    if fg_mask is not None and fg_mask.size > 0:
        mask_u8 = fg_mask[..., 0] if fg_mask.ndim == 3 else fg_mask
        mh, mw = mask_u8.shape[:2]
        if mh > 0 and mw > 0:
            fg_bool = mask_u8 > 127
            cov = float(fg_bool.mean())
            if cov >= 0.02:
                ys, xs = np.nonzero(fg_bool)
                cx = float(xs.mean()) / float(mw)
                cy = (0.35 * float(ys.min()) + 0.65 * float(ys.mean())) / float(mh)
                return (
                    max(0.22, min(0.78, cx)),
                    max(0.18, min(0.75, cy)),
                )

    img = _to_bgr_uint8(panel_bgr)
    h, w = img.shape[:2]
    if h <= 0 or w <= 0:
        return (0.5, 0.45)

    longest = max(h, w)
    if longest > 160:
        scale = 160.0 / float(longest)
        sw = max(1, int(round(w * scale)))
        sh = max(1, int(round(h * scale)))
        small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        small = img
        sh, sw = h, w

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    grad = gx + gy
    g_max = float(grad.max())
    norm_grad = (grad / g_max) if g_max > 1e-5 else np.zeros_like(grad)

    sat = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[..., 1].astype(np.float32) / 255.0
    saliency = 0.72 * norm_grad + 0.28 * sat
    saliency = cv2.GaussianBlur(saliency, (15, 15), 0)

    # Suppress outer 5% border strips (gutters/frames).
    by = max(1, int(round(sh * 0.05)))
    bx = max(1, int(round(sw * 0.05)))
    if sh > 2 * by and sw > 2 * bx:
        saliency[:by, :] = 0.0
        saliency[-by:, :] = 0.0
        saliency[:, :bx] = 0.0
        saliency[:, -bx:] = 0.0

    peak = float(saliency.max())
    if peak < 1e-3:
        return (0.5, 0.45)

    thresh = float(np.quantile(saliency, 0.80))
    weights = np.where(saliency >= max(thresh, 1e-4), saliency, 0.0)
    total_w = float(weights.sum())
    if total_w <= 1e-5:
        return (0.5, 0.45)

    ys = np.arange(sh, dtype=np.float32)[:, None]
    xs = np.arange(sw, dtype=np.float32)[None, :]
    sal_x = float((weights * xs).sum() / total_w) / float(sw)
    sal_y = float((weights * ys).sum() / total_w) / float(sh)

    cx = 0.75 * sal_x + 0.25 * 0.50
    cy = 0.75 * sal_y + 0.25 * 0.42
    return (
        max(0.22, min(0.78, cx)),
        max(0.18, min(0.75, cy)),
    )


def compute_frame_placement(
    img_w: int,
    img_h: int,
    out_w: int,
    out_h: int,
    framing: FramingKind,
    camera: str,
    u: float,
    dur_s: float,
    img_rgb: np.ndarray | None = None,
    subject_x: float = 0.5,
    subject_y: float = 0.45,
) -> FramePlacement:
    """Compute crisp zero-mosaic placement and subtle camera motion for one frame."""
    t_smooth = _ease_smooth(u)
    t_out = _ease_out_cubic(u)
    sx = max(0.0, min(1.0, float(subject_x)))
    sy = max(0.0, min(1.0, float(subject_y)))

    # Default subtle parallax vector (scaled in pixels inside cinematic shaders)
    p_amp_x = out_w * 0.014
    p_amp_y = out_h * 0.008
    if camera == "drift_left":
        parallax = (p_amp_x * (0.5 - t_smooth), 0.0)
    elif camera == "drift_right":
        parallax = (p_amp_x * (t_smooth - 0.5), 0.0)
    elif camera == "pan_up":
        parallax = (0.0, p_amp_y * (0.5 - t_smooth))
    elif camera == "pan_down":
        parallax = (0.0, p_amp_y * (t_smooth - 0.5))
    elif camera in ("punch_in", "gentle_in", "card_zoom"):
        parallax = (p_amp_x * 0.35 * (t_smooth - 0.5), p_amp_y * 0.3 * (t_smooth - 0.5))
    elif camera == "zoom_out":
        parallax = (p_amp_x * 0.3 * (0.5 - t_smooth), 0.0)
    else:
        parallax = (0.0, 0.0)

    if framing == "card":
        bg_rgb = edge_median_rgb(img_rgb) if img_rgb is not None else DEEP_INK_RGB
        fit_scale = min((out_w * 0.94) / img_w, (out_h * 0.90) / img_h)
        if camera == "outro":
            zoom = 1.04 - 0.04 * t_smooth
        else:
            zoom = 1.0 + 0.06 * t_out
        return FramePlacement(
            framing="card",
            scale=fit_scale * zoom,
            src_cx_norm=0.5,
            src_cy_norm=0.5,
            out_cx=out_w * 0.5,
            out_cy=out_h * 0.5,
            bg_rgb=bg_rgb,
            draw_hairline=False,
            parallax_px=(parallax[0] * 0.4, parallax[1] * 0.4),
        )

    if framing == "tall_pan":
        base_scale = max(out_w / img_w, out_h / img_h)
        if camera == "punch_in":
            zoom = 1.0 + 0.06 * t_out
        elif camera == "zoom_out":
            zoom = 1.06 - 0.06 * t_smooth
        elif camera == "gentle_in":
            zoom = 1.0 + 0.035 * t_smooth
        else:
            zoom = 1.0

        scale = base_scale * zoom
        scaled_h = img_h * scale
        scaled_w = img_w * scale

        avail_y = max(0.0, scaled_h - out_h)
        if avail_y > 0.5:
            y0, y1 = capped_pan_travel(int(round(scaled_h)), out_h, dur_s, out_w=out_w)
            if camera == "pan_up":
                top_y = y1 + (y0 - y1) * t_smooth
            else:
                top_y = y0 + (y1 - y0) * t_smooth
            src_cy_norm = (top_y + out_h * 0.5) / scaled_h
        else:
            src_cy_norm = 0.5

        avail_x = max(0.0, scaled_w - out_w)
        if avail_x > 0.5:
            if camera == "drift_left":
                left_x = avail_x * (1.0 - t_smooth)
            elif camera == "drift_right":
                left_x = avail_x * t_smooth
            else:
                left_x = max(0.0, min(avail_x, sx * scaled_w - out_w * 0.5))
            src_cx_norm = (left_x + out_w * 0.5) / scaled_w
        else:
            src_cx_norm = 0.5

        return FramePlacement(
            framing="tall_pan",
            scale=scale,
            src_cx_norm=src_cx_norm,
            src_cy_norm=src_cy_norm,
            out_cx=out_w * 0.5,
            out_cy=out_h * 0.5,
            bg_rgb=DEEP_INK_RGB,
            draw_hairline=False,
            parallax_px=parallax,
        )

    if framing == "near_fill":
        width_scale = out_w / img_w
        cover_scale = max(width_scale, out_h / img_h)
        # Keep horizontal crop <= 12% per side (<= 24% total width trimmed).
        max_allowed_scale = width_scale / (1.0 - 2.0 * NEAR_FILL_MAX_SIDE_TRIM)
        base_scale = min(cover_scale, max_allowed_scale)

        if camera == "punch_in":
            zoom = 1.0 + 0.04 * t_out
        elif camera == "zoom_out":
            zoom = 1.04 - 0.04 * t_smooth
        elif camera == "gentle_in":
            zoom = 1.0 + 0.025 * t_smooth
        else:
            zoom = 1.0

        # Ensure side trim stays <= 12% per side even with Ken Burns zoom.
        scale = min(base_scale * zoom, max_allowed_scale)
        scaled_w = img_w * scale
        scaled_h = img_h * scale

        avail_x = max(0.0, scaled_w - out_w)
        if avail_x > 0.5:
            if camera == "drift_left":
                left_x = avail_x * (0.75 - 0.5 * t_smooth)
            elif camera == "drift_right":
                left_x = avail_x * (0.25 + 0.5 * t_smooth)
            else:
                left_x = max(0.0, min(avail_x, sx * scaled_w - out_w * 0.5))
            src_cx_norm = (left_x + out_w * 0.5) / scaled_w
        else:
            src_cx_norm = 0.5

        avail_y = max(0.0, scaled_h - out_h)
        if avail_y > 0.5:
            if camera == "pan_up":
                top_y = avail_y * (1.0 - t_smooth)
            elif camera == "pan_down":
                top_y = avail_y * t_smooth
            else:
                top_y = max(0.0, min(avail_y, sy * scaled_h - out_h * 0.5))
            src_cy_norm = (top_y + out_h * 0.5) / scaled_h
        else:
            src_cy_norm = 0.5

        return FramePlacement(
            framing="near_fill",
            scale=scale,
            src_cx_norm=src_cx_norm,
            src_cy_norm=src_cy_norm,
            out_cx=out_w * 0.5,
            out_cy=out_h * 0.5,
            bg_rgb=DEEP_INK_RGB,
            draw_hairline=False,
            parallax_px=parallax,
        )

    # short_wide: crisp solid deep-ink letterbox (#09090d) + 1px hairline border (#2a2a36).
    pad = max(2, int(round(2 * (out_w / 360.0))))
    fit_scale = min((out_w - 2 * pad) / img_w, (out_h - 2 * pad) / img_h)
    if camera == "punch_in":
        zoom = 1.0 + 0.04 * t_out
    elif camera == "zoom_out":
        zoom = 1.04 - 0.04 * t_smooth
    elif camera == "gentle_in":
        zoom = 1.0 + 0.025 * t_smooth
    else:
        zoom = 1.0

    # Cap zoom so the panel stays cleanly framed inside the deep-ink letterbox with visible border.
    scale = min(fit_scale * zoom, (out_w - 2) / img_w, (out_h - 2) / img_h)
    scaled_w = img_w * scale
    # Bound horizontal drift so the 1px hairline border never clips off-screen.
    max_drift = min(0.0075, max(0.0, (out_w - scaled_w) * 0.5 - 1.0) / max(scaled_w, 1.0))
    src_cx_norm = 0.5
    if camera == "drift_left":
        src_cx_norm = 0.5 + max_drift * (1.0 - 2.0 * t_smooth)
    elif camera == "drift_right":
        src_cx_norm = 0.5 + max_drift * (2.0 * t_smooth - 1.0)

    return FramePlacement(
        framing="short_wide",
        scale=scale,
        src_cx_norm=src_cx_norm,
        src_cy_norm=0.5,
        out_cx=out_w * 0.5,
        out_cy=out_h * 0.5,
        bg_rgb=DEEP_INK_RGB,
        draw_hairline=True,
        parallax_px=(parallax[0] * 0.65, parallax[1] * 0.65),
    )
