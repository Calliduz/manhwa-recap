"""Stage 1: Smart panel slicer with cross-file stitching, internal splits, and 4-up sheets."""

from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np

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

SHEET_CELL_W = 600
SHEET_CELL_H = 600
SHEET_HEADER_H = 38
SHEET_PAD = 12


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


def _write_contact_sheets(
    panels: list[PanelInfo],
    sheets_dir: Path,
    thumbs: dict[str, np.ndarray] | None = None,
) -> list[str]:
    """Render readable 2x2 contact sheets with panel ID and dimension badges."""
    if not panels:
        return []
    sheets_dir.mkdir(parents=True, exist_ok=True)
    sheet_paths: list[str] = []

    cell_total_h = SHEET_CELL_H + SHEET_HEADER_H
    canvas_w = SHEET_PAD * 3 + SHEET_CELL_W * 2
    canvas_h = SHEET_PAD * 3 + cell_total_h * 2

    for batch_idx in range(0, len(panels), 4):
        batch = panels[batch_idx : batch_idx + 4]
        canvas = np.full((canvas_h, canvas_w, 3), (20, 20, 24), dtype=np.uint8)

        for slot, info in enumerate(batch):
            col = slot % 2
            row = slot // 2
            x0 = SHEET_PAD + col * (SHEET_CELL_W + SHEET_PAD)
            y0 = SHEET_PAD + row * (cell_total_h + SHEET_PAD)

            # Badge header bar
            cv2.rectangle(canvas, (x0, y0), (x0 + SHEET_CELL_W, y0 + SHEET_HEADER_H), (36, 36, 44), -1)
            label = f"{info.id}  {info.width}x{info.height}"
            cv2.putText(
                canvas,
                label,
                (x0 + 10, y0 + 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (240, 240, 245),
                2,
                cv2.LINE_AA,
            )

            # Use pre-fitted in-memory thumbnail when available to avoid re-reading JPEGs.
            if thumbs is not None and info.id in thumbs:
                resized = thumbs[info.id]
                fit_h, fit_w = resized.shape[:2]
            else:
                thumb_src = Path(info.director_path) if info.director_path else Path(info.path)
                thumb = _read_image_bgr(thumb_src)
                th, tw = thumb.shape[:2]
                scale = min(SHEET_CELL_W / float(tw), SHEET_CELL_H / float(th))
                fit_w = max(1, int(round(tw * scale)))
                fit_h = max(1, int(round(th * scale)))
                interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
                resized = cv2.resize(thumb, (fit_w, fit_h), interpolation=interp)

            area_y0 = y0 + SHEET_HEADER_H
            cv2.rectangle(canvas, (x0, area_y0), (x0 + SHEET_CELL_W, area_y0 + SHEET_CELL_H), (12, 12, 16), -1)
            dx = x0 + (SHEET_CELL_W - fit_w) // 2
            dy = area_y0 + (SHEET_CELL_H - fit_h) // 2
            canvas[dy : dy + fit_h, dx : dx + fit_w] = resized

        sheet_num = (batch_idx // 4) + 1
        sheet_path = sheets_dir / f"sheet_{sheet_num:02d}.jpg"
        sheet_path.write_bytes(_encode_jpeg(canvas, SHEET_JPEG_QUALITY))
        sheet_paths.append(str(sheet_path))

    return sheet_paths


def slice_chapter(
    input_dir: Path,
    output_dir: Path,
    chapter_id: str,
    max_panel_edge: int = 1024,
) -> PanelManifest:
    """Slice naturally-ordered chapter strips into panels, director copies, and 4-up sheets."""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    panels_dir = output_dir / "panels"
    director_dir = output_dir / "director_panels"
    sheets_dir = output_dir / "sheets"

    output_dir.mkdir(parents=True, exist_ok=True)
    panels_dir.mkdir(parents=True, exist_ok=True)
    director_dir.mkdir(parents=True, exist_ok=True)
    sheets_dir.mkdir(parents=True, exist_ok=True)

    strip_files = sorted(
        (p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
        key=lambda p: natural_sort_key(p.name),
    )

    emitted: list[PanelInfo] = []
    sheet_thumbs: dict[str, np.ndarray] = {}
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

            director_img = _resize_to_max_edge(piece, max_panel_edge)
            director_path = director_dir / f"{panel_id}.jpg"
            director_path.write_bytes(_encode_jpeg(director_img, DIRECTOR_JPEG_QUALITY))

            dh, dw = director_img.shape[:2]
            t_scale = min(SHEET_CELL_W / float(dw), SHEET_CELL_H / float(dh))
            fit_w = max(1, int(round(dw * t_scale)))
            fit_h = max(1, int(round(dh * t_scale)))
            t_interp = cv2.INTER_AREA if t_scale < 1.0 else cv2.INTER_LINEAR
            sheet_thumbs[panel_id] = cv2.resize(director_img, (fit_w, fit_h), interpolation=t_interp)

            emitted.append(
                PanelInfo(
                    id=panel_id,
                    path=str(panel_path),
                    width=pw,
                    height=ph,
                    source_files=list(sources),
                    director_path=str(director_path),
                    is_card=False,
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

    sheet_paths = _write_contact_sheets(emitted, sheets_dir, thumbs=sheet_thumbs)
    sheet_thumbs.clear()
    manifest = PanelManifest(
        chapter_id=chapter_id,
        panels=emitted,
        sheets=sheet_paths,
    )
    manifest_path = output_dir / "panel_manifest.json"
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return manifest


__all__ = ["slice_chapter"]
