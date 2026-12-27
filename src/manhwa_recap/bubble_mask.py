"""Lightweight speech-bubble and dialogue-text protector mask for 2.5D compositing."""

from __future__ import annotations

import cv2
import numpy as np

# Bright low-saturation candidate thresholds for speech bubble interiors.
BRIGHT_GRAY_THRESHOLD = 210
BRIGHT_SAT_THRESHOLD = 45

# Contour geometry and interior dark-text-stroke heuristics.
MIN_BUBBLE_AREA_PX = 400
MIN_BUBBLE_AREA_FRAC = 0.002
MAX_BUBBLE_AREA_FRAC = 0.45
MIN_ASPECT_RATIO = 0.15
MAX_ASPECT_RATIO = 8.0
MIN_INTERIOR_BRIGHT_FRAC = 0.50
DARK_STROKE_GRAY_THRESHOLD = 140
MIN_DARK_STROKE_FRAC = 0.008
MAX_DARK_STROKE_FRAC = 0.45
MIN_STROKE_COMPONENTS = 2
MIN_STROKE_COMPONENT_AREA = 4

# Contrast/enclosure check against outer ring around candidate contour.
RING_CONTRAST_DELTA = 30.0
RING_DARK_GRAY_THRESHOLD = 160
RING_DARK_BORDER_FRAC = 0.35

# ONNX detector mask threshold.
ONNX_MASK_THRESHOLD = 0.35


def _infer_input_hw(onnx_session) -> tuple[int, int]:
    """Infer target (height, width) from an ONNX session's first input."""
    default = (1024, 1024)
    try:
        shape = onnx_session.get_inputs()[0].shape
    except Exception:
        return default
    if not shape or len(shape) < 4:
        return default
    h_dim, w_dim = shape[2], shape[3]
    in_h = int(h_dim) if isinstance(h_dim, (int, np.integer)) and h_dim > 0 else 1024
    in_w = int(w_dim) if isinstance(w_dim, (int, np.integer)) and w_dim > 0 else 1024
    return in_h, in_w


def _extract_spatial_mask(outputs: list, in_h: int, in_w: int) -> np.ndarray | None:
    """Locate a 2D segmentation mask matching the detector input aspect/shape."""
    for arr in outputs:
        if not isinstance(arr, np.ndarray):
            continue
        squeezed = np.squeeze(arr)
        if squeezed.ndim == 2:
            sh, sw = squeezed.shape
            if (sh, sw) == (in_h, in_w):
                return squeezed
    for arr in outputs:
        if not isinstance(arr, np.ndarray):
            continue
        squeezed = np.squeeze(arr)
        if squeezed.ndim == 2 and min(squeezed.shape) >= 16:
            return squeezed
    return None


def _normalize_mask_prob(raw_mask: np.ndarray) -> np.ndarray:
    """Normalize a raw ONNX mask (uint8 [0..255], float [0..1]/[0..255], or logits) to float32 [0..1]."""
    is_uint8 = raw_mask.dtype == np.uint8
    mask_f = raw_mask.astype(np.float32)
    m_min = float(mask_f.min())
    m_max = float(mask_f.max())
    if is_uint8:
        if m_max > 1.0:
            mask_f = mask_f / 255.0
        return np.clip(mask_f, 0.0, 1.0)
    if m_min < -0.05:
        return 1.0 / (1.0 + np.exp(-np.clip(mask_f, -20.0, 20.0)))
    if m_max > 1.5:
        return np.clip(mask_f / 255.0, 0.0, 1.0)
    return np.clip(mask_f, 0.0, 1.0)


def _detect_with_onnx(bgr: np.ndarray, onnx_session) -> np.ndarray:
    """Run comic-text-detector style ONNX inference and return a 0/255 uint8 mask."""
    orig_h, orig_w = bgr.shape[:2]
    in_h, in_w = _infer_input_hw(onnx_session)

    # Top-left letterbox preserving aspect ratio (comic-text-detector convention).
    scale = min(in_w / float(orig_w), in_h / float(orig_h))
    resized_w = max(1, min(in_w, int(round(orig_w * scale))))
    resized_h = max(1, min(in_h, int(round(orig_h * scale))))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(bgr, (resized_w, resized_h), interpolation=interp)
    canvas = np.zeros((in_h, in_w, 3), dtype=np.uint8)
    canvas[:resized_h, :resized_w] = resized

    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    nchw = np.transpose(rgb, (2, 0, 1))[np.newaxis, ...]

    input_name = onnx_session.get_inputs()[0].name
    outputs = onnx_session.run(None, {input_name: nchw})
    raw_mask = _extract_spatial_mask(outputs, in_h, in_w)
    if raw_mask is None:
        return np.zeros((orig_h, orig_w), dtype=np.uint8)

    mask_f = _normalize_mask_prob(raw_mask)

    # Map cropped region back to original dimensions.
    crop_h = max(1, int(round(mask_f.shape[0] * (resized_h / float(in_h)))))
    crop_w = max(1, int(round(mask_f.shape[1] * (resized_w / float(in_w)))))
    cropped = mask_f[:crop_h, :crop_w]
    full_prob = cv2.resize(cropped, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

    binary = np.where(full_prob > ONNX_MASK_THRESHOLD, 255, 0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    return cv2.dilate(binary, kernel, iterations=1)


def _detect_heuristic(bgr: np.ndarray) -> np.ndarray:
    """Detect bright enclosed speech bubbles containing dark text strokes."""
    h, w = bgr.shape[:2]
    out_mask = np.zeros((h, w), dtype=np.uint8)
    total_area = float(h * w)
    if total_area <= 0:
        return out_mask

    min_area = max(MIN_BUBBLE_AREA_PX, int(total_area * MIN_BUBBLE_AREA_FRAC))
    max_area = int(total_area * MAX_BUBBLE_AREA_FRAC)

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]

    bright = np.where(
        (gray >= BRIGHT_GRAY_THRESHOLD) & (sat <= BRIGHT_SAT_THRESHOLD),
        255,
        0,
    ).astype(np.uint8)

    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, open_kernel)

    contours, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return out_mask

    erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    ring_outer_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    ring_inner_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    pad = 8

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue

        x, y, bw, bh = cv2.boundingRect(cnt)
        aspect = bw / float(max(1, bh))
        if aspect < MIN_ASPECT_RATIO or aspect > MAX_ASPECT_RATIO:
            continue

        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(w, x + bw + pad)
        y1 = min(h, y + bh + pad)

        roi_gray = gray[y0:y1, x0:x1]
        roi_filled = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        shifted = cnt - np.array([[[x0, y0]]], dtype=cnt.dtype)
        cv2.drawContours(roi_filled, [shifted], -1, 255, thickness=-1)

        interior = cv2.erode(roi_filled, erode_kernel, iterations=1)
        interior_pixels = int(np.count_nonzero(interior))
        if interior_pixels < 100:
            continue

        interior_bool = interior > 0
        interior_gray = roi_gray[interior_bool]
        bright_frac = float((interior_gray >= BRIGHT_GRAY_THRESHOLD - 15).mean())
        if bright_frac < MIN_INTERIOR_BRIGHT_FRAC:
            continue

        dark_interior = ((roi_gray < DARK_STROKE_GRAY_THRESHOLD) & interior_bool).astype(np.uint8)
        dark_count = int(np.count_nonzero(dark_interior))
        dark_frac = dark_count / float(interior_pixels)
        if dark_frac < MIN_DARK_STROKE_FRAC or dark_frac > MAX_DARK_STROKE_FRAC:
            continue

        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(dark_interior, connectivity=8)
        stroke_components = 0
        for label_idx in range(1, num_labels):
            if int(stats[label_idx, cv2.CC_STAT_AREA]) >= MIN_STROKE_COMPONENT_AREA:
                stroke_components += 1
        if stroke_components < MIN_STROKE_COMPONENTS:
            continue

        ring = cv2.subtract(
            cv2.dilate(roi_filled, ring_outer_kernel, iterations=1),
            cv2.dilate(roi_filled, ring_inner_kernel, iterations=1),
        )
        ring_bool = ring > 0
        if np.count_nonzero(ring_bool) >= 20:
            ring_gray = roi_gray[ring_bool]
            bright_mean = float(interior_gray[interior_gray >= BRIGHT_GRAY_THRESHOLD - 15].mean())
            ring_mean = float(ring_gray.mean())
            dark_border_frac = float((ring_gray < RING_DARK_GRAY_THRESHOLD).mean())
            is_enclosed = (
                ring_mean < bright_mean - RING_CONTRAST_DELTA
                or dark_border_frac >= RING_DARK_BORDER_FRAC
            )
            if not is_enclosed:
                continue

        cv2.drawContours(out_mask, [cnt], -1, 255, thickness=-1)

    if np.any(out_mask):
        dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        out_mask = cv2.dilate(out_mask, dilate_kernel, iterations=1)

    return np.where(out_mask > 0, 255, 0).astype(np.uint8)


def detect_bubble_mask(bgr: np.ndarray, onnx_session=None) -> np.ndarray:
    """Return a uint8 (0/255) mask protecting speech bubbles and dialogue text."""
    if bgr is None or bgr.size == 0:
        return np.zeros((0, 0), dtype=np.uint8)
    if bgr.ndim == 2:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    if bgr.ndim != 3 or bgr.shape[2] < 3:
        raise ValueError(f"Expected BGR image array, got shape {bgr.shape}")
    if bgr.shape[2] > 3:
        bgr = bgr[:, :, :3]

    if onnx_session is not None:
        return _detect_with_onnx(bgr, onnx_session)
    return _detect_heuristic(bgr)


__all__ = ["detect_bubble_mask"]
