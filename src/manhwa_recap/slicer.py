"""Stage 1: Smart panel slicer with cross-file stitching, internal splits, and adaptive sheets."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import cv2
import numpy as np

from manhwa_recap.bubble_mask import detect_bubble_mask
from manhwa_recap.models import PanelInfo, PanelManifest
from manhwa_recap.sources import IMAGE_EXTENSIONS, natural_sort_key

GUTTER_STD_THRESHOLD = 6.0
GUTTER_WHITE_MEAN = 240.0
GUTTER_BLACK_MEAN = 15.0
MIN_GUTTER_HEIGHT = 6
MIN_PANEL_HEIGHT = 220

INTERNAL_SPLIT_ASPECT = 2.8
INTERNAL_BAND_MIN_HEIGHT = 10
INTERNAL_BAND_FLAT_FRACTION = 0.90
INTERNAL_BAND_TOLERANCE = 8.0

MIN_EDGE_DENSITY = 0.45

FULL_JPEG_QUALITY = 92
DIRECTOR_JPEG_QUALITY = 88
SHEET_JPEG_QUALITY = 88

SHEET_COL_W = 800
SHEET_HEADER_H = 40
SHEET_PAD = 16
SHEET_MAX_CELL_H = 1600
SHEET_MAX_CANVAS_H = 2100
SHEET_MAX_PANELS = 4
SHEET_MIN_RENDER_W = 540
SHEET_WIDE_ASPECT = 2.2
SHEET_MAX_UPSCALE = 1.5

COMPACT_SHEET_COL_W = 540
COMPACT_SHEET_MAX_CELL_H = 960
COMPACT_SHEET_MAX_CANVAS_H = 2000
COMPACT_SHEET_MAX_PANELS = 6
COMPACT_SHEET_MIN_RENDER_W = 360
COMPACT_SHEET_JPEG_QUALITY = 82

INTERNAL_GRADIENT_MIN_HEIGHT = 14
INTERNAL_GRADIENT_FLAT_FRACTION = 0.92
INTERNAL_GRADIENT_TOLERANCE = 6.0


def _read_image_bgr(path: Path) -> np.ndarray:
    """Decode an image file to 3-channel BGR (handles Unicode paths on Windows)."""
    raw = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to decode image: {path}")
    return img


def _encode_jpeg(img: np.ndarray, quality: int) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("Failed to encode JPEG image")
    return buf.tobytes()


def _gutter_row_mask(img: np.ndarray) -> np.ndarray:
    """Return a boolean mask marking uniform white or black horizontal gutter rows."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g32 = gray.astype(np.float32)
    row_mean = g32.mean(axis=1)
    row_var = np.maximum(0.0, (g32 * g32).mean(axis=1) - row_mean * row_mean)
    row_std = np.sqrt(row_var)
    return (row_std < GUTTER_STD_THRESHOLD) & (
        (row_mean >= GUTTER_WHITE_MEAN) | (row_mean <= GUTTER_BLACK_MEAN)
    )


def _find_runs(mask: np.ndarray) -> list[tuple[int, int, bool]]:
    """Return contiguous (start, end, value) runs across a 1D boolean array."""
    if mask.size == 0:
        return []
    changes = np.flatnonzero(mask[1:] != mask[:-1]) + 1
    boundaries = np.concatenate(([0], changes, [mask.size]))
    return [
        (int(boundaries[i]), int(boundaries[i + 1]), bool(mask[boundaries[i]]))
        for i in range(len(boundaries) - 1)
    ]


def _edge_density(img: np.ndarray) -> float:
    """Mean Canny edge response across a panel (blank/flat panels score < 0.45)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    return float(edges.mean())


def _is_bubble_only_panel(img: np.ndarray) -> bool:
    """Return True when a panel holds only speech bubble(s), floating text, or a flat text box."""
    if img is None or img.size == 0 or img.ndim != 3:
        return False
    h, w = img.shape[:2]
    if h < 16 or w < 16:
        return False

    margin_y = max(1, min(h // 2, max(4, int(round(h * 0.04)))))
    margin_x = max(1, min(w // 2, max(4, int(round(w * 0.04)))))
    border_pixels = np.concatenate(
        [
            img[:margin_y, :].reshape(-1, 3),
            img[-margin_y:, :].reshape(-1, 3),
            img[:, :margin_x].reshape(-1, 3),
            img[:, -margin_x:].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_bgr = np.median(border_pixels, axis=0).astype(np.uint8)
    border_diff = np.max(np.abs(border_pixels.astype(np.int16) - bg_bgr.astype(np.int16)), axis=1)
    border_uniform_frac = float((border_diff <= 22).mean())
    if border_uniform_frac < 0.80:
        return False

    bg_hsv = cv2.cvtColor(bg_bgr.reshape(1, 1, 3), cv2.COLOR_BGR2HSV)[0, 0]
    bg_sat = int(bg_hsv[1])
    bmean = float(bg_bgr.mean())
    is_gutter_bg = (
        (bmean >= 220.0 and bg_sat <= 32)
        or (bmean <= 32.0 and bg_sat <= 38)
        or (bg_sat <= 20)
    )
    if not is_gutter_bg:
        return False

    fg_mask = np.max(np.abs(img.astype(np.int16) - bg_bgr.astype(np.int16)), axis=2) > 24
    fg_frac = float(fg_mask.mean())
    if fg_frac < 0.005:
        return True
    if fg_frac > 0.78:
        return False

    # Check A: enclosed speech bubble(s) absorbing almost all foreground pixels.
    bmask = detect_bubble_mask(img)
    if float((bmask > 0).mean()) >= 0.01:
        k = min(35, max(15, int(min(h, w) * 0.035) | 1))
        dil_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        dilated = cv2.dilate(bmask, dil_kernel, iterations=1)
        rem_frac = float((fg_mask & (dilated == 0)).mean())
        if rem_frac < 0.035:
            return True

    # Check B: floating text strokes or flat single-color narration boxes.
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    fg_count = max(1, int(fg_mask.sum()))
    color_ratio = float(((sat > 42) & (val > 40) & fg_mask).sum()) / float(fg_count)
    if color_ratio < 0.14:
        # B1: thin floating text / bubble outline strokes on a uniform gutter.
        fg_u8 = (fg_mask.astype(np.uint8) * 255)
        erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        eroded_fg = cv2.erode(fg_u8, erode_k, iterations=1)
        if fg_frac < 0.24 and float((eroded_fg > 0).mean()) < 0.015:
            return True

        # B2: 1-3 flat rectangular narration/dialogue boxes covering most foreground.
        close_k = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        closed = cv2.morphologyEx(fg_u8, cv2.MORPH_CLOSE, close_k)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_major_area = 0.005 * float(h * w)
        major_contours = [c for c in contours if cv2.contourArea(c) >= min_major_area]
        if 1 <= len(major_contours) <= 3:
            total_major_area = sum(cv2.contourArea(c) for c in major_contours)
            if total_major_area >= 0.85 * float(fg_count):
                inner_erode = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
                all_flat_boxes = True
                for cnt in major_contours:
                    area = cv2.contourArea(cnt)
                    x, y, bw, bh = cv2.boundingRect(cnt)
                    rect_area = float(max(1, bw * bh))
                    if bw < 40 or bh < 24 or (area / rect_area) < 0.78:
                        all_flat_boxes = False
                        break
                    roi_mask = np.zeros((bh, bw), dtype=np.uint8)
                    shifted = cnt - np.array([[[x, y]]], dtype=cnt.dtype)
                    cv2.drawContours(roi_mask, [shifted], -1, 255, thickness=-1)
                    interior = cv2.erode(roi_mask, inner_erode, iterations=1)
                    interior_bool = interior > 0
                    if int(interior_bool.sum()) < 100:
                        all_flat_boxes = False
                        break
                    roi_bgr = img[y : y + bh, x : x + bw]
                    interior_px = roi_bgr[interior_bool]
                    med_bgr = np.median(interior_px, axis=0).astype(np.uint8)
                    flat_diff = np.max(
                        np.abs(interior_px.astype(np.int16) - med_bgr.astype(np.int16)),
                        axis=1,
                    )
                    if float((flat_diff <= 24).mean()) < 0.72:
                        all_flat_boxes = False
                        break
                if all_flat_boxes:
                    return True

    return False


def _split_tall_panel(img: np.ndarray) -> list[np.ndarray]:
    """Recursively split ultra-tall panels (h/w > 2.8) on low-variance internal bands."""
    h, w = img.shape[:2]
    if w == 0 or (h / float(w)) <= INTERNAL_SPLIT_ASPECT:
        return [img]

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    row_median = np.median(gray, axis=1, keepdims=True)
    flat_fraction = (np.abs(gray - row_median) < INTERNAL_BAND_TOLERANCE).mean(axis=1)
    band_mask = flat_fraction >= INTERNAL_BAND_FLAT_FRACTION

    candidates = [
        (start, end)
        for start, end, is_band in _find_runs(band_mask)
        if is_band
        and (end - start) >= INTERNAL_BAND_MIN_HEIGHT
        and start >= MIN_PANEL_HEIGHT
        and (h - end) >= MIN_PANEL_HEIGHT
    ]
    if not candidates and w > 1:
        # Conservative fallback for JPEG-noisy or subtle-gradient internal gutters.
        horiz_diff = np.abs(gray[:, 1:] - gray[:, :-1])
        vert_diff = np.zeros_like(gray)
        vert_diff[1:, :] = np.abs(gray[1:, :] - gray[:-1, :])
        local_diff = np.maximum(
            np.pad(horiz_diff, ((0, 0), (0, 1)), mode="edge"),
            vert_diff,
        )
        row_std = gray.std(axis=1)
        grad_flat = (local_diff < INTERNAL_GRADIENT_TOLERANCE).mean(axis=1)
        grad_mask = (grad_flat >= INTERNAL_GRADIENT_FLAT_FRACTION) & (row_std < 15.0)
        candidates = [
            (start, end)
            for start, end, is_band in _find_runs(grad_mask)
            if is_band
            and (end - start) >= INTERNAL_GRADIENT_MIN_HEIGHT
            and start >= MIN_PANEL_HEIGHT
            and (h - end) >= MIN_PANEL_HEIGHT
        ]
    if not candidates:
        return [img]

    # Pick the widest valid internal band to avoid splitting on thin decorative rules.
    split_start, split_end = max(candidates, key=lambda span: span[1] - span[0])
    top = img[:split_start]
    bottom = img[split_end:]
    return [*_split_tall_panel(top), *_split_tall_panel(bottom)]


def _resize_to_max_edge(img: np.ndarray, max_edge: int) -> np.ndarray:
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= max_edge:
        return img
    scale = max_edge / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _resize_to_scale(img: np.ndarray, scale: float) -> np.ndarray:
    h, w = img.shape[:2]
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    if new_w == w and new_h == h:
        return img.copy()
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    return cv2.resize(img, (new_w, new_h), interpolation=interp)


def _sheet_params(compact_sheets: bool) -> dict[str, int]:
    if compact_sheets:
        return {
            "col_w": COMPACT_SHEET_COL_W,
            "max_cell_h": COMPACT_SHEET_MAX_CELL_H,
            "max_canvas_h": COMPACT_SHEET_MAX_CANVAS_H,
            "max_panels": COMPACT_SHEET_MAX_PANELS,
            "min_render_w": COMPACT_SHEET_MIN_RENDER_W,
            "jpeg_quality": COMPACT_SHEET_JPEG_QUALITY,
        }
    return {
        "col_w": SHEET_COL_W,
        "max_cell_h": SHEET_MAX_CELL_H,
        "max_canvas_h": SHEET_MAX_CANVAS_H,
        "max_panels": SHEET_MAX_PANELS,
        "min_render_w": SHEET_MIN_RENDER_W,
        "jpeg_quality": SHEET_JPEG_QUALITY,
    }


def _build_sheet_tiles(
    panel_id: str,
    piece: np.ndarray,
    *,
    is_bubble_only: bool = False,
    compact_sheets: bool = False,
) -> list[tuple[str, np.ndarray, bool]]:
    """Build readable contact-sheet tile(s) from a full-resolution panel.

    Returns a list of ``(badge_label, fitted_bgr, span_full_width)`` tuples.
    """
    h, w = piece.shape[:2]
    if h <= 0 or w <= 0:
        return []

    params = _sheet_params(compact_sheets)
    col_w = params["col_w"]
    max_cell_h = params["max_cell_h"]
    min_render_w = params["min_render_w"]

    tag_suffix = " [BUBBLE-SKIP]" if is_bubble_only else ""
    full_w = col_w * 2 + SHEET_PAD
    # Wide panels span both columns so horizontal dialogue stays legible.
    if (w / float(h)) >= SHEET_WIDE_ASPECT and w > col_w:
        scale = min(1.0, full_w / float(w), max_cell_h / float(h))
        return [(f"{panel_id}  {w}x{h}{tag_suffix}", _resize_to_scale(piece, scale), True)]

    # Ultra-tall continuous panels split into vertical preview tiles instead of shrinking into slivers.
    projected_scale = min(col_w / float(w), max_cell_h / float(h))
    projected_w = w * projected_scale
    if w >= min_render_w and projected_w < min_render_w:
        target_w = min(w, col_w)
        tile_scale = target_w / float(w)
        scaled_h = h * tile_scale
        n_parts = max(2, int(math.ceil(scaled_h / float(max_cell_h))))
        tiles: list[tuple[str, np.ndarray, bool]] = []
        for part_idx in range(n_parts):
            y0 = int(round((part_idx * h) / float(n_parts)))
            y1 = int(round(((part_idx + 1) * h) / float(n_parts)))
            y1 = max(y0 + 1, min(h, y1))
            crop = piece[y0:y1]
            label = f"{panel_id} ({part_idx + 1}/{n_parts})  {w}x{h}{tag_suffix}"
            tiles.append((label, _resize_to_scale(crop, tile_scale), False))
        return tiles

    # Standard and moderately tall panels fit cleanly in one readable column.
    scale = min(SHEET_MAX_UPSCALE, col_w / float(w), max_cell_h / float(h))
    return [(f"{panel_id}  {w}x{h}{tag_suffix}", _resize_to_scale(piece, scale), False)]


def _render_sheet_canvas(
    rows: list[list[tuple[str, np.ndarray, bool]]],
    sheets_dir: Path,
    sheet_num: int,
    *,
    compact_sheets: bool = False,
) -> str:
    params = _sheet_params(compact_sheets)
    col_w = params["col_w"]
    jpeg_quality = params["jpeg_quality"]

    single_col = (
        len(rows) == 1
        and len(rows[0]) == 1
        and not rows[0][0][2]
    )
    canvas_w = (SHEET_PAD * 2 + col_w) if single_col else (SHEET_PAD * 3 + col_w * 2)
    row_heights = [max(tile[1].shape[0] for tile in row) + SHEET_HEADER_H for row in rows]
    canvas_h = SHEET_PAD + sum(rh + SHEET_PAD for rh in row_heights)
    canvas = np.full((canvas_h, canvas_w, 3), (20, 20, 24), dtype=np.uint8)

    font_scale = 0.58 if compact_sheets else 0.7
    y_cursor = SHEET_PAD
    for row, row_h in zip(rows, row_heights):
        area_h = row_h - SHEET_HEADER_H
        for col_idx, (label, img, span_full) in enumerate(row):
            cell_w = (col_w * 2 + SHEET_PAD) if span_full else col_w
            x0 = SHEET_PAD + (0 if span_full else col_idx * (col_w + SHEET_PAD))
            y0 = y_cursor

            cv2.rectangle(canvas, (x0, y0), (x0 + cell_w, y0 + SHEET_HEADER_H), (36, 36, 44), -1)
            cv2.putText(
                canvas,
                label,
                (x0 + 12, y0 + 27),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (240, 240, 245),
                2,
                cv2.LINE_AA,
            )

            area_y0 = y0 + SHEET_HEADER_H
            cv2.rectangle(canvas, (x0, area_y0), (x0 + cell_w, area_y0 + area_h), (12, 12, 16), -1)
            fit_h, fit_w = img.shape[:2]
            dx = x0 + (cell_w - fit_w) // 2
            dy = area_y0 + (area_h - fit_h) // 2
            canvas[dy : dy + fit_h, dx : dx + fit_w] = img

        y_cursor += row_h + SHEET_PAD

    sheet_path = sheets_dir / f"sheet_{sheet_num:02d}.jpg"
    sheet_path.write_bytes(_encode_jpeg(canvas, jpeg_quality))
    return str(sheet_path)


def _write_contact_sheets(
    panels: list[PanelInfo],
    sheets_dir: Path,
    tiles_by_id: dict[str, list[tuple[str, np.ndarray, bool]]] | None = None,
    *,
    compact_sheets: bool = False,
) -> list[str]:
    """Pack adaptive contact sheets with readable panel dimensions and reading order."""
    if not panels:
        return []
    sheets_dir.mkdir(parents=True, exist_ok=True)
    params = _sheet_params(compact_sheets)
    max_canvas_h = params["max_canvas_h"]
    max_panels = params["max_panels"]

    # Flatten into (panel_id, label, img, span_full) stream in strict reading order.
    rows: list[list[tuple[str, str, np.ndarray, bool]]] = []
    pending_row: list[tuple[str, str, np.ndarray, bool]] = []

    for info in panels:
        if tiles_by_id is not None and info.id in tiles_by_id:
            panel_tiles = tiles_by_id[info.id]
        else:
            src_path = Path(info.path) if info.path else Path(info.director_path)
            panel_tiles = _build_sheet_tiles(
                info.id,
                _read_image_bgr(src_path),
                is_bubble_only=info.is_bubble_only,
                compact_sheets=compact_sheets,
            )

        for label, img, span_full in panel_tiles:
            entry = (info.id, label, img, span_full)
            if span_full:
                if pending_row:
                    rows.append(pending_row)
                    pending_row = []
                rows.append([entry])
            else:
                pending_row.append(entry)
                if len(pending_row) == 2:
                    rows.append(pending_row)
                    pending_row = []

    if pending_row:
        rows.append(pending_row)

    sheet_paths: list[str] = []
    cur_rows: list[list[tuple[str, np.ndarray, bool]]] = []
    cur_panel_ids: set[str] = set()
    cur_h = SHEET_PAD

    def _flush_sheet() -> None:
        nonlocal cur_rows, cur_panel_ids, cur_h
        if not cur_rows:
            return
        sheet_paths.append(
            _render_sheet_canvas(
                cur_rows, sheets_dir, len(sheet_paths) + 1, compact_sheets=compact_sheets
            )
        )
        cur_rows = []
        cur_panel_ids = set()
        cur_h = SHEET_PAD

    for row in rows:
        row_h = max(item[2].shape[0] for item in row) + SHEET_HEADER_H
        row_pids = {item[0] for item in row}
        projected_h = cur_h + row_h + SHEET_PAD
        projected_panels = len(cur_panel_ids | row_pids)

        if cur_rows and (projected_h > max_canvas_h or projected_panels > max_panels):
            _flush_sheet()

        cur_rows.append([(label, img, span_full) for _, label, img, span_full in row])
        cur_panel_ids.update(row_pids)
        cur_h += row_h + SHEET_PAD

    _flush_sheet()
    return sheet_paths


def build_compact_batch_sheets(panels: list[PanelInfo], out_dir: Path) -> list[Path]:
    """Pack a panel batch into compact VLM-friendly contact sheets under *out_dir*."""
    paths = _write_contact_sheets(panels, Path(out_dir), compact_sheets=True)
    return [Path(p) for p in paths]


def slice_chapter(
    input_dir: Path,
    output_dir: Path,
    chapter_id: str,
    max_panel_edge: int = 1024,
    build_director_assets: bool = True,
    compact_sheets: bool = False,
) -> PanelManifest:
    """Slice naturally-ordered chapter strips into panels and optional director/sheet assets."""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    panels_dir = output_dir / "panels"
    director_dir = output_dir / "director_panels"
    sheets_dir = output_dir / "sheets"

    output_dir.mkdir(parents=True, exist_ok=True)
    panels_dir.mkdir(parents=True, exist_ok=True)
    if build_director_assets:
        director_dir.mkdir(parents=True, exist_ok=True)
        sheets_dir.mkdir(parents=True, exist_ok=True)

    strip_files = sorted(
        (p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
        key=lambda p: natural_sort_key(p.name),
    )

    emitted: list[PanelInfo] = []
    sheet_tiles: dict[str, list[tuple[str, np.ndarray, bool]]] = {}
    stem_counts: dict[str, int] = {}

    pending_parts: list[np.ndarray] = []
    pending_width = 0
    pending_stem = ""
    pending_sources: list[str] = []
    pending_gutter_parts: list[np.ndarray] = []
    pending_gutter_height = 0

    def _reset_pending() -> None:
        nonlocal pending_width, pending_stem, pending_gutter_height
        pending_parts.clear()
        pending_sources.clear()
        pending_gutter_parts.clear()
        pending_width = 0
        pending_stem = ""
        pending_gutter_height = 0

    def _append_source(filename: str) -> None:
        if not pending_sources or pending_sources[-1] != filename:
            pending_sources.append(filename)

    def _emit_panel(panel_img: np.ndarray, stem: str, sources: list[str]) -> None:
        for piece in _split_tall_panel(panel_img):
            ph, pw = piece.shape[:2]
            if ph < MIN_PANEL_HEIGHT:
                continue
            if _edge_density(piece) < MIN_EDGE_DENSITY:
                continue

            idx = stem_counts.get(stem, 0) + 1
            stem_counts[stem] = idx
            panel_id = f"{stem}_{idx:02d}"

            full_bytes = _encode_jpeg(piece, FULL_JPEG_QUALITY)
            panel_path = panels_dir / f"{panel_id}.jpg"
            panel_path.write_bytes(full_bytes)

            bubble_only = _is_bubble_only_panel(piece)

            if build_director_assets:
                director_img = _resize_to_max_edge(piece, max_panel_edge)
                director_path = director_dir / f"{panel_id}.jpg"
                director_path.write_bytes(_encode_jpeg(director_img, DIRECTOR_JPEG_QUALITY))
                director_path_str = str(director_path)
                # Build readable contact-sheet tiles directly from full-res `piece`.
                sheet_tiles[panel_id] = _build_sheet_tiles(
                    panel_id,
                    piece,
                    is_bubble_only=bubble_only,
                    compact_sheets=compact_sheets,
                )
            else:
                director_path_str = ""

            emitted.append(
                PanelInfo(
                    id=panel_id,
                    path=str(panel_path),
                    width=pw,
                    height=ph,
                    source_files=list(sources),
                    director_path=director_path_str,
                    is_card=False,
                    is_bubble_only=bubble_only,
                    content_hash=hashlib.sha256(full_bytes).hexdigest(),
                )
            )

    def _flush_pending() -> None:
        if not pending_parts:
            _reset_pending()
            return
        combined = pending_parts[0] if len(pending_parts) == 1 else np.vstack(pending_parts)
        stem = pending_stem
        sources = list(pending_sources)
        _reset_pending()
        _emit_panel(combined, stem, sources)

    for strip_path in strip_files:
        strip = _read_image_bgr(strip_path)
        _, strip_w = strip.shape[:2]

        if pending_parts and strip_w != pending_width:
            _flush_pending()

        runs = _find_runs(_gutter_row_mask(strip))
        for start, end, is_gutter in runs:
            if is_gutter:
                if pending_parts:
                    run_len = end - start
                    if pending_gutter_height + run_len >= MIN_GUTTER_HEIGHT:
                        _flush_pending()
                    else:
                        pending_gutter_parts.append(strip[start:end].copy())
                        pending_gutter_height += run_len
            else:
                if pending_parts:
                    if pending_gutter_parts:
                        pending_parts.extend(pending_gutter_parts)
                        pending_gutter_parts.clear()
                        pending_gutter_height = 0
                    pending_parts.append(strip[start:end].copy())
                    _append_source(strip_path.name)
                else:
                    pending_parts.append(strip[start:end].copy())
                    pending_width = strip_w
                    pending_stem = strip_path.stem
                    pending_sources.append(strip_path.name)

    _flush_pending()

    sheet_paths = (
        _write_contact_sheets(
            emitted, sheets_dir, tiles_by_id=sheet_tiles, compact_sheets=compact_sheets
        )
        if build_director_assets
        else []
    )
    sheet_tiles.clear()
    manifest = PanelManifest(
        chapter_id=chapter_id,
        panels=emitted,
        sheets=sheet_paths,
    )
    manifest_path = output_dir / "panel_manifest.json"
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return manifest


__all__ = ["build_compact_batch_sheets", "slice_chapter"]
