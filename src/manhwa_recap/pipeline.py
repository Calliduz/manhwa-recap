"""Checkpointed single- and multi-chapter streaming orchestrator (Stages 0-6)."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import gc
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
import time
from typing import Any, Callable

import cv2
import numpy as np

from manhwa_recap.align import align_byo_audio, build_timeline
from manhwa_recap.audio import (
    build_mood_reactive_bgm,
    filter_sfx_events,
    master_audio_mix,
    time_stretch_audio,
)
from manhwa_recap.captions import (
    CaptionRenderer,
    chunk_captions,
    remap_display_words,
    write_srt,
)
from manhwa_recap.config import load_env_keys, resolution_for
from manhwa_recap.director import (
    direct_with_gemini,
    export_readable_script,
    load_pronunciations,
    strip_tone_tags,
    validate_beat_sheet,
)
from manhwa_recap.encoder import (
    StreamingVideoWriter,
    concat_segments_mux_audio,
    probe_h264_encoder,
    probe_segment_frame_count,
    verify_segment_file,
)
from manhwa_recap.framing import (
    build_stacked_strip,
    classify_framing,
    estimate_subject_focus,
    group_stacked_short_panels,
    scaled_gutter,
)
from manhwa_recap.models import (
    Beat,
    BeatSheet,
    ChapterRef,
    PanelManifest,
    RenderConfig,
    TimelineSegment,
    WordTiming,
)
from manhwa_recap.onnx_layers import prepare_chapter_layers
from manhwa_recap.renderer_gl import GLRenderer, create_renderer
from manhwa_recap.slicer import slice_chapter
from manhwa_recap.sources import SourceRegistry
from manhwa_recap.storage import (
    InsufficientDiskSpaceError,
    _estimate_source_bytes,
    ensure_sufficient_storage,
    estimate_mux_storage,
    estimate_render_storage,
)
from manhwa_recap.tts import (
    SAMPLE_RATE,
    SynthesizedBeat,
    decode_audio_stereo_44k,
    synthesize_chapter,
)
from manhwa_recap.vfx import ImpactCooldown

logger = logging.getLogger(__name__)

TRANS_FRAMES = 6
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


class PipelineCancelledError(RuntimeError):
    """Raised when ``cancel_event`` is triggered during a pipeline run."""


@dataclass
class ProgressEvent:
    """Structured progress update emitted to CLI or UI subscribers."""

    stage: str
    message: str
    current: int = 0
    total: int = 0
    chapter_id: str = ""
    elapsed_s: float = 0.0
    eta_s: float | None = None
    chapter_index: int = 0
    chapter_total: int = 0
    progress: float | None = None


class _EtaTracker:
    """Frame-rate-based ETA estimator that excludes resumed checkpoints and setup spikes."""

    def __init__(self, total_chapters: int) -> None:
        self.total_chapters = max(1, int(total_chapters))
        self.completed_chapter_frames: list[int] = []
        self.rendered_frames_total = 0
        self.render_active_s = 0.0
        self.ewma_fps: float | None = None

    def record_group(self, frames_delta: int, dt_s: float) -> None:
        if frames_delta <= 0 or dt_s <= 0.0:
            return
        self.rendered_frames_total += int(frames_delta)
        self.render_active_s += float(dt_s)
        inst_fps = float(frames_delta) / float(dt_s)
        if self.ewma_fps is None:
            self.ewma_fps = inst_fps
        else:
            alpha = 0.25
            self.ewma_fps = (1.0 - alpha) * self.ewma_fps + alpha * inst_fps

    def record_chapter_done(self, chapter_frames: int) -> None:
        if chapter_frames > 0:
            self.completed_chapter_frames.append(int(chapter_frames))

    def estimate_eta_s(
        self,
        chapter_idx: int,
        remaining_chapters_after_current: int,
        ch_written: int,
        ch_total_frames: int,
        mux_overhead_frac: float = 0.04,
    ) -> float | None:
        _ = chapter_idx
        if self.render_active_s < 1.5 or self.rendered_frames_total < 12:
            return None
        overall_fps = float(self.rendered_frames_total) / max(1e-6, self.render_active_s)
        blended_fps = (
            0.55 * overall_fps + 0.45 * self.ewma_fps
            if self.ewma_fps is not None
            else overall_fps
        )
        avg_ch_frames = (
            sum(self.completed_chapter_frames) / float(len(self.completed_chapter_frames))
            if self.completed_chapter_frames
            else float(max(1, ch_total_frames))
        )
        rem_current = max(0, int(ch_total_frames) - int(ch_written))
        rem_after = max(0, int(remaining_chapters_after_current)) * avg_ch_frames
        rem_render_s = (rem_current + rem_after) / max(1e-3, blended_fps)
        mux_s = max(1.5, min(25.0, (rem_render_s + self.render_active_s) * mux_overhead_frac))
        return round(max(0.0, rem_render_s + mux_s), 1)


def _check_cancel(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise PipelineCancelledError("Render cancelled by user.")


def _safe_slug(raw: str, used: set[str]) -> str:
    base = _SAFE_NAME_RE.sub("_", raw.strip()).strip("._-") or "chapter"
    if base not in used:
        used.add(base)
        return base
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:6]
    candidate = f"{base}_{digest}"
    used.add(candidate)
    return candidate


def _read_bgr_unicode(path: Path) -> np.ndarray:
    raw = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to read image: {path}")
    return img


def _read_gray_unicode(path: Path) -> np.ndarray:
    raw = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Failed to read grayscale image: {path}")
    return img


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _char_weighted_words(text: str, start_s: float, end_s: float) -> list[WordTiming]:
    tokens = [tok for tok in text.split() if tok]
    if not tokens:
        return []
    dur = max(0.0, end_s - start_s)
    weights = [max(1, len(tok)) for tok in tokens]
    total = float(sum(weights))
    cursor = start_s
    out: list[WordTiming] = []
    for idx, (tok, w) in enumerate(zip(tokens, weights)):
        ws = cursor
        if idx == len(tokens) - 1:
            we = end_s
        else:
            cursor += (w / total) * dur
            we = max(ws, cursor)
        out.append(WordTiming(text=tok, start=round(ws, 4), end=round(we, 4)))
    return out


def _resolve_output_path(cfg: RenderConfig, first_chapter_id: str) -> Path:
    src = Path(cfg.source).expanduser()
    if cfg.output:
        out = Path(cfg.output).expanduser().resolve()
        if out.is_dir() or out.suffix == "":
            try:
                stem = (src.stem if src.is_file() else src.name) if src.exists() else first_chapter_id
            except OSError:
                stem = first_chapter_id
            return (out / f"{stem or first_chapter_id}_9x16.mp4").resolve()
        return out
    try:
        if src.exists():
            stem = src.stem if src.is_file() else src.name
            return (src.parent / f"{stem}_9x16.mp4").resolve()
    except OSError:
        pass
    return (Path.cwd() / f"{first_chapter_id}_9x16.mp4").resolve()


def _detect_series_dir(cfg: RenderConfig, chapters: list[ChapterRef]) -> Path | None:
    src = Path(cfg.source).expanduser()
    if src.is_dir():
        if len(chapters) > 1:
            return src.resolve()
        if (src / "pronunciations.json").exists() or (src / "series_context.md").exists():
            return src.resolve()
        if src.parent.exists():
            return src.parent.resolve()
    if src.is_file():
        return src.parent.resolve()
    return None


def _load_series_context(series_dir: Path | None) -> str:
    if series_dir is None:
        return ""
    ctx_path = series_dir / "series_context.md"
    if ctx_path.is_file():
        return ctx_path.read_text(encoding="utf-8")
    return ""


def _resolve_script_path_for_chapter(
    script_path_str: str,
    chapter_id: str,
    total_chapters: int,
    chapter_index: int,
) -> Path | None:
    sp = Path(script_path_str).expanduser()
    if sp.is_dir():
        for cand in (sp / f"{chapter_id}.json", sp / chapter_id / "beats.json"):
            if cand.is_file():
                return cand
        return None
    if sp.is_file():
        if total_chapters == 1 or chapter_index == 0:
            return sp
        return None
    raise FileNotFoundError(f"Script path not found: {sp}")


def _normalize_chapter_id(raw: str) -> str:
    s = re.sub(r"^\d{3}_", "", (raw or "").strip())
    s = re.sub(r"^[0-9a-f]{12}_", "", s, flags=re.IGNORECASE)
    return re.sub(r"[\s_-]+", "_", s.lower()).strip("_")


def _load_beat_sheet_from_script_path(
    script_path_str: str,
    chapter_id: str,
    total_chapters: int,
    chapter_index: int,
) -> BeatSheet | None:
    sp = Path(script_path_str).expanduser()
    if sp.is_dir():
        for cand in (sp / f"{chapter_id}.json", sp / chapter_id / "beats.json"):
            if cand.is_file():
                return BeatSheet.model_validate_json(cand.read_text(encoding="utf-8"))
        return None
    if sp.is_file():
        parsed = json.loads(sp.read_text(encoding="utf-8"))
        if isinstance(parsed, list):
            for item in parsed:
                if isinstance(item, dict) and item.get("chapter_id") == chapter_id:
                    return BeatSheet.model_validate(item)
            stripped_id = re.sub(r"^\d{3}_", "", chapter_id)
            for item in parsed:
                if isinstance(item, dict) and item.get("chapter_id") == stripped_id:
                    return BeatSheet.model_validate(item)
            norm_target = _normalize_chapter_id(chapter_id)
            if norm_target:
                for item in parsed:
                    if (
                        isinstance(item, dict)
                        and _normalize_chapter_id(str(item.get("chapter_id") or "")) == norm_target
                    ):
                        return BeatSheet.model_validate(item)
            if chapter_index < len(parsed):
                return BeatSheet.model_validate(parsed[chapter_index])
            return None
        if isinstance(parsed, dict):
            if (
                total_chapters == 1
                or parsed.get("chapter_id") == chapter_id
                or chapter_index == 0
            ):
                return BeatSheet.model_validate(parsed)
            return None
        raise ValueError(f"Script JSON must be a BeatSheet object or array: {sp}")
    raise FileNotFoundError(f"Script path not found: {sp}")


def _obtain_beat_sheet(
    *,
    cfg: RenderConfig,
    manifest: PanelManifest,
    chapter_index: int,
    total_chapters: int,
    director_dir: Path,
    series_context: str,
    prev_recap: str,
    env_keys: dict[str, str],
) -> BeatSheet:
    director_dir.mkdir(parents=True, exist_ok=True)
    saved_beats = director_dir / "beats.json"
    beat_sheet: BeatSheet | None = None

    if cfg.script_path:
        beat_sheet = _load_beat_sheet_from_script_path(
            cfg.script_path, manifest.chapter_id, total_chapters, chapter_index
        )
        if beat_sheet is None and total_chapters > 1:
            raise FileNotFoundError(
                f"No beat sheet found for chapter '{manifest.chapter_id}' inside {cfg.script_path}."
            )

    if beat_sheet is None and cfg.resume and saved_beats.is_file():
        beat_sheet = BeatSheet.model_validate_json(saved_beats.read_text(encoding="utf-8"))

    if beat_sheet is None:
        api_key = env_keys.get("GEMINI_API_KEY") or os.environ.get("GEMINI_API_KEY", "")
        beat_sheet = direct_with_gemini(
            manifest,
            api_key=api_key,
            series_context=series_context,
            prev_recap=prev_recap,
        )

    errors = validate_beat_sheet(beat_sheet, manifest)
    if errors:
        logger.warning(
            "BeatSheet validation warnings for chapter '%s': %s",
            manifest.chapter_id,
            "; ".join(errors),
        )

    _atomic_write_text(saved_beats, beat_sheet.model_dump_json(indent=2))
    export_readable_script(beat_sheet, director_dir / "script.txt")
    return beat_sheet


def _fit_voice_pcm_samples(
    voice_pcm: np.ndarray,
    target_samples: int,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Normalize stereo float32 PCM and pad/trim to exactly ``target_samples``."""
    target = max(0, int(target_samples))
    arr = np.asarray(voice_pcm, dtype=np.float32)
    if arr.size == 0:
        return np.zeros((2, target), dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=0)
    elif arr.shape[0] == 1:
        arr = np.repeat(arr, 2, axis=0)
    elif arr.shape[0] > 2:
        arr = arr[:2, :]

    cur = arr.shape[1]
    if cur == target:
        return np.ascontiguousarray(arr, dtype=np.float32)
    if cur < target:
        pad = np.zeros((2, target - cur), dtype=np.float32)
        return np.ascontiguousarray(np.concatenate([arr, pad], axis=1), dtype=np.float32)

    trimmed = np.ascontiguousarray(arr[:, :target].copy(), dtype=np.float32)
    if target > 0 and float(np.max(np.abs(trimmed[:, -min(target, 16) :]))) > 1e-4:
        fade_len = min(target, max(1, int(round(0.002 * sr))))
        trimmed[:, -fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)[np.newaxis, :]
    return trimmed


def _resolved_audio_source_str(cfg: RenderConfig) -> str:
    if not cfg.audio_path:
        return ""
    return str(Path(cfg.audio_path).expanduser().resolve())


def _checkpoint_valid(
    *,
    seg_mp4: Path,
    meta_path: Path,
    done_path: Path,
    width: int,
    height: int,
    fps: int,
    mode: str,
    codec: str,
    cfg: RenderConfig,
) -> dict[str, Any] | None:
    if not (seg_mp4.is_file() and meta_path.is_file() and done_path.is_file()):
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if (
        meta.get("width") != width
        or meta.get("height") != height
        or meta.get("fps") != fps
        or meta.get("mode") != mode
        or meta.get("captions") != cfg.captions
        or meta.get("caption_style", "pill") != cfg.caption_style
        or meta.get("karaoke") != cfg.karaoke
        or meta.get("codec") != codec
        or abs(float(meta.get("voice_speed", 1.0)) - cfg.voice_speed) > 1e-3
        or abs(float(meta.get("max_panel_s", 3.0)) - cfg.max_panel_s) > 1e-3
    ):
        return None
    if "tts_provider" in meta and meta.get("tts_provider") != cfg.tts_provider:
        return None
    if "tts_voice" in meta and str(meta.get("tts_voice") or "") != str(cfg.tts_voice or ""):
        return None
    if "tts_model" in meta and str(meta.get("tts_model") or "") != str(cfg.tts_model or ""):
        return None
    if "audio_path" in meta and str(meta.get("audio_path") or "") != _resolved_audio_source_str(cfg):
        return None
    voice_path = Path(meta.get("voice_pcm_path", ""))
    if not voice_path.is_file():
        return None
    if not verify_segment_file(seg_mp4):
        return None
    return meta


def _timeline_mood_spans(
    timeline: list[TimelineSegment],
    fps: int,
    fallback_mood: str,
    chapter_dur_s: float,
) -> list[tuple[float, float, str]]:
    if not timeline or fps <= 0:
        return [(0.0, max(0.0, chapter_dur_s), fallback_mood)] if chapter_dur_s > 0.0 else []
    spans: list[tuple[float, float, str]] = []
    for seg in timeline:
        s = seg.start_frame / float(fps)
        e = (seg.start_frame + seg.n_frames) / float(fps)
        if e <= s:
            continue
        m = seg.mood or fallback_mood
        if spans and spans[-1][2] == m and s <= spans[-1][1] + 0.05:
            spans[-1] = (spans[-1][0], max(spans[-1][1], e), m)
        else:
            spans.append((s, e, m))
    if not spans:
        return [(0.0, max(0.0, chapter_dur_s), fallback_mood)] if chapter_dur_s > 0.0 else []
    return spans


def _dominant_mood(beat_sheet: BeatSheet) -> str:
    if not beat_sheet.beats:
        return "tense"
    counts = Counter(b.mood for b in beat_sheet.beats)
    return counts.most_common(1)[0][0]


def _render_group_items(timeline: list[TimelineSegment]) -> list[tuple[list[TimelineSegment], int, int]]:
    """Convert stacked-panel groups into (group, start_frame, n_frames) tuples."""
    raw_groups = group_stacked_short_panels(timeline)
    items: list[tuple[list[TimelineSegment], int, int]] = []
    for grp in raw_groups:
        start_f = grp[0].start_frame
        end_f = max(seg.start_frame + seg.n_frames for seg in grp)
        items.append((grp, start_f, max(1, end_f - start_f)))
    return items


def _load_cinematic_layers_for_panel(
    layer_info: dict[str, Any] | None,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Return (depth_gray, fg_bgra, bg_bgr, bubble_gray) from the ONNX cache."""
    if not layer_info or layer_info.get("kind") == "card":
        return None, None, None, None

    depth_img = (
        _read_gray_unicode(Path(layer_info["depth_path"]))
        if layer_info.get("depth_path") and Path(layer_info["depth_path"]).is_file()
        else None
    )
    bubble_img = (
        _read_gray_unicode(Path(layer_info["bubble_mask_path"]))
        if layer_info.get("bubble_mask_path") and Path(layer_info["bubble_mask_path"]).is_file()
        else None
    )

    fg_bgra: np.ndarray | None = None
    bg_bgr: np.ndarray | None = None
    if layer_info.get("kind") == "fg_bg":
        fg_mask_p = layer_info.get("fg_mask_path")
        panel_p = layer_info.get("panel_path")
        bg_p = layer_info.get("bg_path")
        if fg_mask_p and panel_p and Path(fg_mask_p).is_file() and Path(panel_p).is_file():
            panel_bgr = _read_bgr_unicode(Path(panel_p))
            fg_mask = _read_gray_unicode(Path(fg_mask_p))
            if fg_mask.shape[:2] != panel_bgr.shape[:2]:
                fg_mask = cv2.resize(
                    fg_mask,
                    (panel_bgr.shape[1], panel_bgr.shape[0]),
                    interpolation=cv2.INTER_LINEAR,
                )
            fg_bgra = np.dstack([panel_bgr, fg_mask])
        if bg_p and Path(bg_p).is_file():
            bg_bgr = _read_bgr_unicode(Path(bg_p))

    return depth_img, fg_bgra, bg_bgr, bubble_img


def _choose_transition_style(
    prev_seg: TimelineSegment | None,
    cur_seg: TimelineSegment,
) -> str:
    """Select mood/SFX-matched transition style for entering ``cur_seg``."""
    _ = prev_seg
    if "whoosh" in cur_seg.sfx:
        return "wipe_up" if cur_seg.camera in ("pan_down", "pan_up") else "wipe_left"
    if (
        cur_seg.mood == "action"
        or "impact" in cur_seg.sfx
        or "slash" in cur_seg.sfx
    ):
        return "cut"
    return "dissolve"


def _blend_transition_frame(
    prev_frame: np.ndarray,
    cur_frame: np.ndarray,
    local_i: int,
    overlap_in: int,
    style: str,
) -> np.ndarray:
    """Composite one transition overlap frame without ghosting action cuts."""
    if style == "cut":
        return cur_frame

    t = (local_i + 1) / float(overlap_in + 1)
    if style == "wipe_left":
        u = 1.0 - (1.0 - t) ** 3
        h, w = cur_frame.shape[:2]
        dx = max(0, min(w, int(round(u * w))))
        out = np.empty_like(cur_frame)
        if dx < w:
            out[:, : w - dx] = prev_frame[:, dx:]
        if dx > 0:
            out[:, w - dx :] = cur_frame[:, :dx]
        # Subtle motion crossfade softens hard edge without slideshow ghosting.
        blended = out.astype(np.float32) * 0.85 + cur_frame.astype(np.float32) * 0.15
        return np.clip(blended, 0, 255).astype(np.uint8)

    if style == "wipe_up":
        u = 1.0 - (1.0 - t) ** 3
        h, _w = cur_frame.shape[:2]
        dy = max(0, min(h, int(round(u * h))))
        out = np.empty_like(cur_frame)
        if dy < h:
            out[: h - dy, :] = prev_frame[dy:, :]
        if dy > 0:
            out[h - dy :, :] = cur_frame[:dy, :]
        blended = out.astype(np.float32) * 0.85 + cur_frame.astype(np.float32) * 0.15
        return np.clip(blended, 0, 255).astype(np.uint8)

    # Smoothstep dissolve for calm/somber/reveal transitions.
    alpha = t * t * (3.0 - 2.0 * t)
    blended = (
        prev_frame.astype(np.float32) * (1.0 - alpha)
        + cur_frame.astype(np.float32) * alpha
    )
    return np.clip(blended, 0, 255).astype(np.uint8)


def _render_chapter_segment(
    *,
    cfg: RenderConfig,
    seg_mp4: Path,
    width: int,
    height: int,
    codec: str,
    timeline: list[TimelineSegment],
    chapter_words: list[WordTiming],
    chapter_dur_s: float,
    layers: dict[str, dict[str, Any]],
    chapter_id: str,
    start_clock: float,
    emit: Callable[[ProgressEvent], None],
    cancel_event: threading.Event | None,
    chapter_index: int = 1,
    chapter_total: int = 1,
    ch_progress_base: float = 0.0,
    ch_progress_span: float = 1.0,
    eta_tracker: _EtaTracker | None = None,
    renderer: Any | None = None,
) -> int:
    total_frames = max(1, int(math.ceil(chapter_dur_s * cfg.fps - 1e-9)))
    chunks = chunk_captions(chapter_words) if (cfg.captions and chapter_words) else []
    caption_renderer = (
        CaptionRenderer(chunks, width=width, height=height, style=cfg.caption_style)
        if cfg.captions and chunks
        else None
    )
    impact_guard = ImpactCooldown()
    items = _render_group_items(timeline)
    if not items:
        raise ValueError(f"Timeline for chapter '{chapter_id}' is empty.")

    owns_renderer = renderer is None
    if owns_renderer:
        renderer = create_renderer(width, height, mode=cfg.mode, backend=cfg.renderer)
    use_rgba = isinstance(renderer, GLRenderer) and cfg.mode == "recap"
    writer = StreamingVideoWriter(
        seg_mp4,
        width=width,
        height=height,
        fps=cfg.fps,
        codec=codec,
        fast=cfg.fast,
    )
    written = 0
    last_raw_frame: np.ndarray | None = None
    last_skip_caption = False
    tail_frames: list[np.ndarray] = []
    prev_lead_seg: TimelineSegment | None = None

    def _write_out(
        raw_frame_rgb: np.ndarray,
        skip_caption: bool,
        *,
        keep_raw: bool = True,
    ) -> None:
        nonlocal written, last_raw_frame, last_skip_caption
        if written >= total_frames:
            return
        if caption_renderer is not None and not skip_caption:
            out_frame = caption_renderer.stamp(
                raw_frame_rgb,
                time_s=written / float(cfg.fps),
                karaoke=cfg.karaoke,
                in_place=not keep_raw,
            )
        else:
            out_frame = raw_frame_rgb
        writer.write_frame(out_frame)
        if keep_raw:
            last_raw_frame = raw_frame_rgb
            last_skip_caption = skip_caption
        written += 1

    try:
        prev_group_end = time.monotonic()
        for item_idx, (grp, start_f, n_frames) in enumerate(items):
            _check_cancel(cancel_event)
            if written >= total_frames:
                break
            written_before = written

            # Hold the last uncaptioned frame across any gap before start_f so captions stay locked.
            if last_raw_frame is not None:
                while written < start_f and written < total_frames:
                    _check_cancel(cancel_event)
                    _write_out(last_raw_frame, skip_caption=last_skip_caption)

            lead_seg = grp[0]
            dur_s = n_frames / float(cfg.fps)
            skip_caption = bool(lead_seg.is_card and lead_seg.mood == "title")

            if len(grp) > 1:
                for seg in grp:
                    if not seg.panel_path:
                        raise FileNotFoundError(f"Panel '{seg.panel_id}' has no image path in manifest.")
                bgr_images = [_read_bgr_unicode(Path(seg.panel_path)) for seg in grp]
                panel_bgr = build_stacked_strip(
                    bgr_images,
                    out_w=width,
                    gutter_px=scaled_gutter(width),
                )
                ph, pw = panel_bgr.shape[:2]
                framing = "tall_pan" if (ph / max(pw, 1)) >= 1.80 else classify_framing(pw, ph, is_card=False)
                depth_img = fg_bgra = bg_bgr = bubble_img = None
                is_card = False
                camera = "pan_down"
                vfx_name = "none"
                subj_x, subj_y = (0.5, 0.45)
            else:
                if not lead_seg.panel_path:
                    raise FileNotFoundError(f"Panel '{lead_seg.panel_id}' has no image path in manifest.")
                panel_bgr = _read_bgr_unicode(Path(lead_seg.panel_path))
                ph, pw = panel_bgr.shape[:2]
                framing = classify_framing(pw, ph, is_card=lead_seg.is_card)
                is_card = lead_seg.is_card
                camera = lead_seg.camera
                vfx_name = lead_seg.vfx if cfg.mode == "cinematic" else "none"
                if cfg.mode == "cinematic":
                    depth_img, fg_bgra, bg_bgr, bubble_img = _load_cinematic_layers_for_panel(
                        layers.get(lead_seg.panel_id)
                    )
                else:
                    depth_img = fg_bgra = bg_bgr = bubble_img = None
                if is_card:
                    subj_x, subj_y = (0.5, 0.45)
                else:
                    fg_mask_arr = fg_bgra[..., 3] if fg_bgra is not None else None
                    subj_x, subj_y = estimate_subject_focus(panel_bgr, fg_mask=fg_mask_arr)

            trans_style = _choose_transition_style(prev_lead_seg, lead_seg)

            # Cross-dissolve overlap with previous group's held tail buffer.
            overlap_in = min(len(tail_frames), n_frames)
            if item_idx < len(items) - 1:
                next_start = items[item_idx + 1][1]
                overlap_out = max(0, min(TRANS_FRAMES, (start_f + n_frames) - next_start))
            else:
                overlap_out = 0

            # Ensure overlap_in + overlap_out does not exceed n_frames.
            if overlap_in + overlap_out > n_frames:
                overlap_out = max(0, n_frames - overlap_in)

            prev_tail = tail_frames
            new_tail: list[np.ndarray] = []

            denom = float(max(1, n_frames - 1))
            for local_i in range(n_frames):
                _check_cancel(cancel_event)
                global_f = start_f + local_i
                u = local_i / denom
                local_t = local_i / float(cfg.fps)
                global_t = global_f / float(cfg.fps)

                render_kwargs: dict[str, Any] = {
                    "framing": framing,
                    "camera": camera,
                    "u": u,
                    "local_t": local_t,
                    "global_t": global_t,
                    "dur_s": dur_s,
                    "vfx": vfx_name,
                    "depth_map": depth_img,
                    "fg_rgba": fg_bgra,
                    "bg_inpaint": bg_bgr,
                    "bubble_mask": bubble_img,
                    "impact_guard": impact_guard,
                    "is_card": is_card,
                    "input_is_bgr": True,
                    "subject_x": subj_x,
                    "subject_y": subj_y,
                }
                if use_rgba:
                    render_kwargs["return_rgba"] = True
                frame_rgb = renderer.render_panel_frame(panel_bgr, **render_kwargs)

                if local_i < overlap_in:
                    frame_rgb = _blend_transition_frame(
                        prev_tail[local_i],
                        frame_rgb,
                        local_i,
                        overlap_in,
                        trans_style,
                    )

                if local_i >= n_frames - overlap_out:
                    new_tail.append(frame_rgb)
                else:
                    is_group_last_written = local_i == (n_frames - overlap_out - 1)
                    _write_out(frame_rgb, skip_caption=skip_caption, keep_raw=is_group_last_written)

            tail_frames = new_tail
            group_t0 = time.monotonic() if item_idx == 0 else prev_group_end
            group_dt = max(1e-4, time.monotonic() - group_t0)
            prev_group_end = time.monotonic()
            if eta_tracker is not None:
                eta_tracker.record_group(written - written_before, group_dt)
            render_start_frac = 0.15 if cfg.mode == "cinematic" else 0.08
            frac = min(1.0, written / float(max(1, total_frames)))
            overall = min(
                0.96,
                ch_progress_base + (render_start_frac + (1.0 - render_start_frac) * frac) * ch_progress_span,
            )
            eta_s = (
                eta_tracker.estimate_eta_s(
                    chapter_idx=chapter_index,
                    remaining_chapters_after_current=max(0, chapter_total - chapter_index),
                    ch_written=written,
                    ch_total_frames=total_frames,
                )
                if eta_tracker is not None
                else None
            )
            emit(
                ProgressEvent(
                    stage="render",
                    message=f"Rendered {item_idx + 1}/{len(items)} groups for {chapter_id}",
                    current=item_idx + 1,
                    total=len(items),
                    chapter_id=chapter_id,
                    elapsed_s=time.monotonic() - start_clock,
                    eta_s=eta_s,
                    chapter_index=chapter_index,
                    chapter_total=chapter_total,
                    progress=round(overall, 4),
                )
            )

            # Release per-group GPU textures and image buffers promptly to respect RAM/VRAM limits.
            prev_lead_seg = lead_seg
            if hasattr(renderer, "clear_cache"):
                renderer.clear_cache()
            del panel_bgr, depth_img, fg_bgra, bg_bgr, bubble_img

        # Flush any remaining tail buffer frames after the final group.
        for tail_f in tail_frames:
            _check_cancel(cancel_event)
            _write_out(tail_f, skip_caption=last_skip_caption)

        # Pad slightly using the uncaptioned last frame so captions clear cleanly after speech ends.
        if last_raw_frame is not None:
            while written < total_frames:
                _check_cancel(cancel_event)
                _write_out(last_raw_frame, skip_caption=last_skip_caption)

        writer.close()
    except Exception:
        writer.abort()
        raise
    finally:
        if owns_renderer:
            renderer.close()
        elif hasattr(renderer, "clear_cache"):
            renderer.clear_cache()

    return written


def _prepare_tts_chapter_audio(
    *,
    cfg: RenderConfig,
    beat_sheet: BeatSheet,
    tts_cache_dir: Path,
    pronunciations: dict[str, str],
    env_keys: dict[str, str],
) -> tuple[np.ndarray, list[tuple[str, float, float]], list[WordTiming]]:
    synth_kwargs: dict[str, Any] = {
        "provider": cfg.tts_provider,
        "voice": cfg.tts_voice,
        "pronunciations": pronunciations,
        "api_keys": env_keys,
        "model": cfg.tts_model,
    }
    native_kokoro_speed = cfg.tts_provider == "kokoro" and abs(cfg.voice_speed - 1.0) > 1e-3
    if native_kokoro_speed:
        synth_kwargs["speed"] = cfg.voice_speed
    synthesized: list[SynthesizedBeat] = synthesize_chapter(
        beat_sheet,
        tts_cache_dir,
        **synth_kwargs,
    )
    synth_by_id = {sb.beat_id: sb for sb in synthesized}

    pcm_parts: list[np.ndarray] = []
    beat_durations: list[tuple[str, float, float]] = []
    chapter_words: list[WordTiming] = []
    cursor_s = 0.0

    for beat in beat_sheet.beats:
        sb = synth_by_id.get(beat.id)
        if sb is None:
            continue
        pcm = np.asarray(sb.pcm, dtype=np.float32)
        if pcm.ndim == 1:
            pcm = np.stack([pcm, pcm], axis=0)
        elif pcm.shape[0] == 1:
            pcm = np.repeat(pcm, 2, axis=0)
        orig_dur_s = float(pcm.shape[1]) / float(SAMPLE_RATE) if pcm.shape[1] > 0 else float(sb.duration_s)
        time_scale = 1.0
        if cfg.tts_provider != "kokoro" and abs(cfg.voice_speed - 1.0) > 1e-3 and pcm.shape[1] > 0:
            pcm = time_stretch_audio(pcm, cfg.voice_speed, sr=SAMPLE_RATE)
            new_dur_s = float(pcm.shape[1]) / float(SAMPLE_RATE)
            if orig_dur_s > 1e-6:
                time_scale = new_dur_s / orig_dur_s
            dur_s = new_dur_s
        else:
            dur_s = orig_dur_s
        pcm_parts.append(pcm)
        beat_durations.append((beat.id, cursor_s, dur_s))

        display_text = strip_tone_tags(beat.text)
        if display_text and dur_s > 0.0:
            if sb.words:
                shifted = [
                    WordTiming(
                        text=w.text,
                        start=cursor_s + float(w.start) * time_scale,
                        end=cursor_s + float(w.end) * time_scale,
                    )
                    for w in sb.words
                ]
                # Per-beat remap keeps interior pauses intact when pronunciation changes token count.
                chapter_words.extend(remap_display_words(display_text, shifted))
            else:
                chapter_words.extend(_char_weighted_words(display_text, cursor_s, cursor_s + dur_s))

        cursor_s += dur_s

    voice_pcm = (
        np.ascontiguousarray(np.concatenate(pcm_parts, axis=1), dtype=np.float32)
        if pcm_parts
        else np.zeros((2, 0), dtype=np.float32)
    )
    return voice_pcm, beat_durations, chapter_words


def _prepare_byo_multi_chapter_audio(
    *,
    audio_path: Path,
    whisper_model: str,
    chapter_beat_sheets: list[tuple[str, BeatSheet]],
    voice_speed: float = 1.0,
) -> dict[str, tuple[np.ndarray, list[tuple[str, float, float]], list[WordTiming]]]:
    full_pcm, orig_dur_s = decode_audio_stereo_44k(audio_path, trim_silence=False)
    time_scale = 1.0
    if abs(voice_speed - 1.0) > 1e-3 and full_pcm.shape[1] > 0:
        full_pcm = time_stretch_audio(full_pcm, voice_speed, sr=SAMPLE_RATE)
        full_dur_s = float(full_pcm.shape[1]) / float(SAMPLE_RATE)
        if orig_dur_s > 1e-6:
            time_scale = full_dur_s / orig_dur_s
    else:
        full_dur_s = orig_dur_s
    combined_beats: list[Beat] = []
    origin: dict[str, tuple[str, Beat]] = {}
    for ch_id, bs in chapter_beat_sheets:
        for beat in bs.beats:
            ns_id = f"{ch_id}::{beat.id}"
            combined_beats.append(beat.model_copy(update={"id": ns_id}))
            origin[ns_id] = (ch_id, beat)

    combined_bs = BeatSheet(
        series_title=chapter_beat_sheets[0][1].series_title if chapter_beat_sheets else "",
        chapter_id="combined",
        beats=combined_beats,
    )
    aligned = align_byo_audio(audio_path, combined_bs, model_size=whisper_model)
    by_chapter: dict[str, list[tuple[Beat, float, float, list[WordTiming]]]] = {
        ch_id: [] for ch_id, _ in chapter_beat_sheets
    }
    for ns_id, b_start, b_end, b_words in aligned:
        ch_id, orig_beat = origin[ns_id]
        if abs(time_scale - 1.0) > 1e-6:
            b_start = float(b_start) * time_scale
            b_end = float(b_end) * time_scale
            b_words = [
                WordTiming(
                    text=w.text,
                    start=float(w.start) * time_scale,
                    end=float(w.end) * time_scale,
                )
                for w in b_words
            ]
        by_chapter[ch_id].append((orig_beat, b_start, b_end, b_words))

    output: dict[str, tuple[np.ndarray, list[tuple[str, float, float]], list[WordTiming]]] = {}
    total_samples = full_pcm.shape[1]
    prev_end_sample = 0

    for idx, (ch_id, _) in enumerate(chapter_beat_sheets):
        entries = by_chapter[ch_id]
        if not entries:
            output[ch_id] = (np.zeros((2, 0), dtype=np.float32), [], [])
            continue
        ch_start_s = 0.0 if idx == 0 else (prev_end_sample / float(SAMPLE_RATE))
        ch_end_s = full_dur_s if idx == len(chapter_beat_sheets) - 1 else max(ch_start_s, entries[-1][2])
        start_sample = prev_end_sample
        end_sample = min(total_samples, max(start_sample, int(round(ch_end_s * SAMPLE_RATE))))
        ch_pcm = np.ascontiguousarray(full_pcm[:, start_sample:end_sample], dtype=np.float32)
        prev_end_sample = end_sample

        ch_dur_s = (
            (ch_pcm.shape[1] / float(SAMPLE_RATE))
            if ch_pcm.shape[1] > 0
            else max(0.0, ch_end_s - ch_start_s)
        )
        beat_durations: list[tuple[str, float, float]] = []
        chapter_words: list[WordTiming] = []
        for entry_idx, (beat, b_start, b_end, b_words) in enumerate(entries):
            rel_start = max(0.0, b_start - ch_start_s)
            rel_end = max(rel_start, b_end - ch_start_s)
            dur_s = rel_end - rel_start

            # Contiguous visual slot spanning leading silence, inter-beat pauses, and trailing tail.
            vis_start = 0.0 if entry_idx == 0 else rel_start
            if entry_idx < len(entries) - 1:
                next_rel_start = max(vis_start, entries[entry_idx + 1][1] - ch_start_s)
                vis_end = next_rel_start
            else:
                vis_end = max(vis_start, ch_dur_s)
            beat_durations.append((beat.id, vis_start, max(0.0, vis_end - vis_start)))

            display_text = strip_tone_tags(beat.text)
            if display_text and dur_s > 0.0:
                if b_words:
                    rel_words = [
                        WordTiming(
                            text=w.text,
                            start=max(0.0, float(w.start) - ch_start_s),
                            end=max(0.0, float(w.end) - ch_start_s),
                        )
                        for w in b_words
                    ]
                    # Per-beat remap preserves interior silence between beats.
                    chapter_words.extend(remap_display_words(display_text, rel_words))
                else:
                    chapter_words.extend(_char_weighted_words(display_text, rel_start, rel_end))

        output[ch_id] = (ch_pcm, beat_durations, chapter_words)

    return output


def _needs_director_assets(cfg: RenderConfig, director_dir: Path) -> bool:
    if cfg.script_path:
        return False
    if cfg.resume and (director_dir / "beats.json").is_file():
        return False
    return True


def run_pipeline(
    cfg: RenderConfig,
    progress_cb: Callable[[ProgressEvent], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> Path:
    """Execute Stages 0-6 sequentially per chapter with checkpoint resume and PyAV output."""
    start_clock = time.monotonic()

    def _emit(event: ProgressEvent) -> None:
        if progress_cb is not None:
            progress_cb(event)

    _check_cancel(cancel_event)
    env_keys = load_env_keys()
    width, height = resolution_for(cfg.fast)
    codec = probe_h264_encoder(cfg.encoder)

    # Stage 0: Resolve chapter source and discover chapters.
    registry = SourceRegistry()
    registry.load_plugins()
    source = registry.resolve(cfg.source, source_id=cfg.source_id)
    chapters = source.list_chapters(cfg.source)
    if not chapters:
        raise ValueError(f"No chapters found for source: {cfg.source!r}")
    if cfg.chapter_start is not None or cfg.chapter_end is not None:
        start_idx = max(1, int(cfg.chapter_start or 1)) - 1
        end_idx = min(len(chapters), int(cfg.chapter_end or len(chapters)))
        chapters = chapters[start_idx:end_idx]
        if not chapters:
            raise ValueError(
                f"Chapter range {cfg.chapter_start or 1}-{cfg.chapter_end or 'end'} matched 0 chapters."
            )

    out_mp4 = _resolve_output_path(cfg, chapters[0].id)
    work_dir = (
        Path(cfg.work_dir).expanduser().resolve()
        if cfg.work_dir
        else (out_mp4.parent / f".{out_mp4.stem}_work")
    )
    raw_root = work_dir / "raw"
    sliced_root = work_dir / "sliced"
    director_root = work_dir / "director"
    tts_cache_dir = work_dir / "tts_cache"
    segments_dir = work_dir / "segments"
    audio_dir = work_dir / "audio"
    onnx_cache_dir = work_dir / "onnx_cache"

    used_slugs: set[str] = set()
    chapter_slugs = [_safe_slug(ch.id, used_slugs) for ch in chapters]

    if not cfg.skip_storage_check:
        completed_chapters = 0
        completed_seg_bytes = 0
        completed_dur_s = 0.0
        if cfg.resume and segments_dir.is_dir():
            for slug in chapter_slugs:
                seg_mp4 = segments_dir / f"{slug}.mp4"
                meta_path = segments_dir / f"{slug}.meta.json"
                done_path = segments_dir / f"{slug}.done"
                meta = _checkpoint_valid(
                    seg_mp4=seg_mp4,
                    meta_path=meta_path,
                    done_path=done_path,
                    width=width,
                    height=height,
                    fps=cfg.fps,
                    mode=cfg.mode,
                    codec=codec,
                    cfg=cfg,
                )
                if meta is not None:
                    completed_chapters += 1
                    try:
                        completed_seg_bytes += int(seg_mp4.stat().st_size)
                    except OSError:
                        pass
                    completed_dur_s += float(meta.get("duration_s", 0.0) or 0.0)
        storage_est = estimate_render_storage(
            cfg,
            chapter_count=len(chapters),
            output_path=out_mp4,
            work_dir=work_dir,
            completed_chapters=completed_chapters,
            completed_segment_bytes=completed_seg_bytes,
            completed_duration_s=completed_dur_s,
            source_bytes=_estimate_source_bytes(cfg.source),
        )
        ensure_sufficient_storage(storage_est, stage="preflight")
        _emit(
            ProgressEvent(
                stage="preflight",
                message=storage_est.summary,
                current=0,
                total=len(chapters),
                elapsed_s=time.monotonic() - start_clock,
                chapter_index=0,
                chapter_total=len(chapters),
                progress=0.01,
            )
        )

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    for d in (raw_root, sliced_root, director_root, tts_cache_dir, segments_dir, audio_dir):
        d.mkdir(parents=True, exist_ok=True)

    series_dir = _detect_series_dir(cfg, chapters)
    series_context = _load_series_context(series_dir)
    extra_pron_path = Path(cfg.pronunciations_path).expanduser() if cfg.pronunciations_path else None
    if extra_pron_path is not None and not extra_pron_path.is_file():
        raise FileNotFoundError(f"Pronunciations file not found: {extra_pron_path}")

    # If BYO audio is provided, prepare slice + director sheets upfront so we align once.
    byo_prepared: dict[str, tuple[np.ndarray, list[tuple[str, float, float]], list[WordTiming]]] = {}
    cached_manifests: dict[str, PanelManifest] = {}
    cached_beat_sheets: dict[str, BeatSheet] = {}
    if cfg.audio_path:
        audio_p = Path(cfg.audio_path).expanduser()
        if not audio_p.is_file():
            raise FileNotFoundError(f"Audio file not found: {audio_p}")
        rolling_recap = ""
        sheet_pairs: list[tuple[str, BeatSheet]] = []
        for idx, (ch_ref, slug) in enumerate(zip(chapters, chapter_slugs)):
            _check_cancel(cancel_event)
            ch_input = source.fetch_chapter(ch_ref, raw_root / slug)
            manifest = slice_chapter(
                ch_input,
                sliced_root / slug,
                chapter_id=ch_ref.id,
                build_director_assets=_needs_director_assets(cfg, director_root / slug),
            )
            cached_manifests[ch_ref.id] = manifest
            bs = _obtain_beat_sheet(
                cfg=cfg,
                manifest=manifest,
                chapter_index=idx,
                total_chapters=len(chapters),
                director_dir=director_root / slug,
                series_context=series_context,
                prev_recap=rolling_recap,
                env_keys=env_keys,
            )
            cached_beat_sheets[ch_ref.id] = bs
            sheet_pairs.append((ch_ref.id, bs))
            if bs.chapter_recap.strip():
                rolling_recap = bs.chapter_recap.strip()
        _emit(
            ProgressEvent(
                stage="align",
                message="Aligning bring-your-own voiceover",
                current=0,
                total=len(chapters),
                elapsed_s=time.monotonic() - start_clock,
                eta_s=None,
                chapter_index=0,
                chapter_total=len(chapters),
                progress=0.02,
            )
        )
        byo_prepared = _prepare_byo_multi_chapter_audio(
            audio_path=audio_p,
            whisper_model=cfg.whisper_model,
            chapter_beat_sheets=sheet_pairs,
            voice_speed=cfg.voice_speed,
        )

    segment_paths: list[Path] = []
    voice_entries: list[tuple[Path, int]] = []
    all_words: list[WordTiming] = []
    all_sfx: list[tuple[float, str]] = []
    all_mood_spans: list[tuple[float, float, str]] = []
    mood_votes: Counter[str] = Counter()
    cum_video_frames = 0
    cum_audio_samples = 0
    global_time_offset_s = 0.0
    rolling_recap = ""
    n_ch = len(chapters)
    ch_span = 0.92 / float(max(1, n_ch))
    eta_tracker = _EtaTracker(total_chapters=n_ch)
    shared_renderer: Any | None = None
    prefetch_abort = threading.Event()
    prefetch_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ch-prefetch")
    prefetched_idx: int | None = None
    prefetched_fut: Future[Any] | None = None

    def _can_prefetch_chapter(next_idx: int) -> bool:
        if next_idx >= n_ch or cfg.audio_path:
            return False
        if prefetch_abort.is_set() or (cancel_event is not None and cancel_event.is_set()):
            return False
        next_ch = chapters[next_idx]
        next_slug = chapter_slugs[next_idx]
        if cfg.resume:
            if (
                _checkpoint_valid(
                    seg_mp4=segments_dir / f"{next_slug}.mp4",
                    meta_path=segments_dir / f"{next_slug}.meta.json",
                    done_path=segments_dir / f"{next_slug}.done",
                    width=width,
                    height=height,
                    fps=cfg.fps,
                    mode=cfg.mode,
                    codec=codec,
                    cfg=cfg,
                )
                is not None
            ):
                return False
        has_independent_script = (
            bool(cfg.script_path)
            or next_ch.id in cached_beat_sheets
            or (cfg.resume and (director_root / next_slug / "beats.json").is_file())
        )
        return has_independent_script

    def _prefetch_chapter_prep(
        target_idx: int,
    ) -> tuple[
        PanelManifest,
        BeatSheet,
        dict[str, str],
        np.ndarray,
        list[tuple[str, float, float]],
        list[WordTiming],
    ]:
        t_ch = chapters[target_idx]
        t_slug = chapter_slugs[target_idx]
        if prefetch_abort.is_set():
            raise PipelineCancelledError("Prefetch aborted.")
        _check_cancel(cancel_event)
        if t_ch.id in cached_manifests:
            p_manifest = cached_manifests[t_ch.id]
        else:
            p_input = source.fetch_chapter(t_ch, raw_root / t_slug)
            p_manifest = slice_chapter(
                p_input,
                sliced_root / t_slug,
                chapter_id=t_ch.id,
                build_director_assets=_needs_director_assets(cfg, director_root / t_slug),
            )
        if prefetch_abort.is_set():
            raise PipelineCancelledError("Prefetch aborted.")
        _check_cancel(cancel_event)
        if t_ch.id in cached_beat_sheets:
            p_bs = cached_beat_sheets[t_ch.id]
        else:
            p_bs = _obtain_beat_sheet(
                cfg=cfg,
                manifest=p_manifest,
                chapter_index=target_idx,
                total_chapters=len(chapters),
                director_dir=director_root / t_slug,
                series_context=series_context,
                prev_recap="",
                env_keys=env_keys,
            )
        if prefetch_abort.is_set():
            raise PipelineCancelledError("Prefetch aborted.")
        _check_cancel(cancel_event)
        p_pron = load_pronunciations(series_dir, extra_path=extra_pron_path, beat_sheet=p_bs)
        p_voice, p_durs, p_words = _prepare_tts_chapter_audio(
            cfg=cfg,
            beat_sheet=p_bs,
            tts_cache_dir=tts_cache_dir,
            pronunciations=p_pron,
            env_keys=env_keys,
        )
        return p_manifest, p_bs, p_pron, p_voice, p_durs, p_words

    try:
        for idx, (ch_ref, slug) in enumerate(zip(chapters, chapter_slugs)):
            _check_cancel(cancel_event)
            ch_base = 0.04 + idx * ch_span
            ch_num = idx + 1
            seg_mp4 = segments_dir / f"{slug}.mp4"
            meta_path = segments_dir / f"{slug}.meta.json"
            done_path = segments_dir / f"{slug}.done"
            voice_npy = audio_dir / f"{slug}_voice.npy"

            if cfg.resume:
                meta = _checkpoint_valid(
                    seg_mp4=seg_mp4,
                    meta_path=meta_path,
                    done_path=done_path,
                    width=width,
                    height=height,
                    fps=cfg.fps,
                    mode=cfg.mode,
                    codec=codec,
                    cfg=cfg,
                )
                if meta is not None:
                    ch_n_frames = int(meta.get("n_frames") or 0)
                    if ch_n_frames <= 0:
                        ch_n_frames = probe_segment_frame_count(seg_mp4)
                    if ch_n_frames <= 0:
                        ch_n_frames = max(1, int(round(float(meta["duration_s"]) * cfg.fps)))
                    cum_video_frames += ch_n_frames
                    target_cum_samples = int(round((cum_video_frames / float(cfg.fps)) * SAMPLE_RATE))
                    target_ch_samples = max(0, target_cum_samples - cum_audio_samples)
                    ch_dur_s = target_ch_samples / float(SAMPLE_RATE)
                    ch_words = [
                        WordTiming(
                            text=w["text"],
                            start=global_time_offset_s + float(w["start"]),
                            end=global_time_offset_s + float(w["end"]),
                        )
                        for w in meta.get("words", [])
                    ]
                    ch_sfx = [
                        (global_time_offset_s + float(t_s), str(cue))
                        for t_s, cue in meta.get("sfx_events", [])
                    ]
                    if meta.get("chapter_recap"):
                        rolling_recap = str(meta["chapter_recap"])
                    ch_dom_mood = str(meta.get("dominant_mood", "tense"))
                    raw_spans = meta.get("mood_spans")
                    if isinstance(raw_spans, list) and raw_spans:
                        all_mood_spans.extend(
                            (
                                global_time_offset_s + float(sp[0]),
                                global_time_offset_s + float(sp[1]),
                                str(sp[2]),
                            )
                            for sp in raw_spans
                            if isinstance(sp, (list, tuple)) and len(sp) == 3
                        )
                    else:
                        all_mood_spans.append(
                            (global_time_offset_s, global_time_offset_s + ch_dur_s, ch_dom_mood)
                        )
                    mood_votes[ch_dom_mood] += 1
                    segment_paths.append(seg_mp4)
                    voice_entries.append((Path(str(meta["voice_pcm_path"])), target_ch_samples))
                    all_words.extend(ch_words)
                    all_sfx.extend(ch_sfx)
                    cum_audio_samples += target_ch_samples
                    global_time_offset_s = cum_audio_samples / float(SAMPLE_RATE)
                    _emit(
                        ProgressEvent(
                            stage="resume",
                            message=f"Reused intact segment for {ch_ref.id}",
                            current=ch_num,
                            total=n_ch,
                            chapter_id=ch_ref.id,
                            elapsed_s=time.monotonic() - start_clock,
                            chapter_index=ch_num,
                            chapter_total=n_ch,
                            progress=round(ch_base + ch_span, 4),
                        )
                    )
                    continue
                else:
                    done_path.unlink(missing_ok=True)

            if prefetched_idx == idx and prefetched_fut is not None:
                _emit(
                    ProgressEvent(
                        stage="audio",
                        message=f"Preparing voiceover for {ch_ref.id}",
                        current=ch_num,
                        total=n_ch,
                        chapter_id=ch_ref.id,
                        elapsed_s=time.monotonic() - start_clock,
                        chapter_index=ch_num,
                        chapter_total=n_ch,
                        progress=round(ch_base + 0.06 * ch_span, 4),
                    )
                )
                fut_to_read = prefetched_fut
                prefetched_idx = None
                prefetched_fut = None
                manifest, beat_sheet, pronunciations, ch_voice, beat_durations, ch_words = (
                    fut_to_read.result()
                )
            else:
                # Stage 1: Fetch & slice chapter.
                _emit(
                    ProgressEvent(
                        stage="slice",
                        message=f"Slicing chapter {ch_ref.id} ({ch_num}/{n_ch})",
                        current=ch_num,
                        total=n_ch,
                        chapter_id=ch_ref.id,
                        elapsed_s=time.monotonic() - start_clock,
                        chapter_index=ch_num,
                        chapter_total=n_ch,
                        progress=round(ch_base + 0.02 * ch_span, 4),
                    )
                )
                if ch_ref.id in cached_manifests:
                    manifest = cached_manifests[ch_ref.id]
                else:
                    ch_input = source.fetch_chapter(ch_ref, raw_root / slug)
                    manifest = slice_chapter(
                        ch_input,
                        sliced_root / slug,
                        chapter_id=ch_ref.id,
                        build_director_assets=_needs_director_assets(cfg, director_root / slug),
                    )

                _check_cancel(cancel_event)

                # Stage 2: Director & script.
                _emit(
                    ProgressEvent(
                        stage="direct",
                        message=f"Preparing script for {ch_ref.id}",
                        current=ch_num,
                        total=n_ch,
                        chapter_id=ch_ref.id,
                        elapsed_s=time.monotonic() - start_clock,
                        chapter_index=ch_num,
                        chapter_total=n_ch,
                        progress=round(ch_base + 0.04 * ch_span, 4),
                    )
                )
                if ch_ref.id in cached_beat_sheets:
                    beat_sheet = cached_beat_sheets[ch_ref.id]
                else:
                    beat_sheet = _obtain_beat_sheet(
                        cfg=cfg,
                        manifest=manifest,
                        chapter_index=idx,
                        total_chapters=len(chapters),
                        director_dir=director_root / slug,
                        series_context=series_context,
                        prev_recap=rolling_recap,
                        env_keys=env_keys,
                    )

                _check_cancel(cancel_event)
                pronunciations = load_pronunciations(series_dir, extra_path=extra_pron_path, beat_sheet=beat_sheet)

                # Stage 3: Voiceover & alignment.
                _emit(
                    ProgressEvent(
                        stage="audio",
                        message=f"Preparing voiceover for {ch_ref.id}",
                        current=ch_num,
                        total=n_ch,
                        chapter_id=ch_ref.id,
                        elapsed_s=time.monotonic() - start_clock,
                        chapter_index=ch_num,
                        chapter_total=n_ch,
                        progress=round(ch_base + 0.06 * ch_span, 4),
                    )
                )
                if cfg.audio_path:
                    ch_voice, beat_durations, ch_words = byo_prepared[ch_ref.id]
                else:
                    ch_voice, beat_durations, ch_words = _prepare_tts_chapter_audio(
                        cfg=cfg,
                        beat_sheet=beat_sheet,
                        tts_cache_dir=tts_cache_dir,
                        pronunciations=pronunciations,
                        env_keys=env_keys,
                    )

            _check_cancel(cancel_event)

            ch_dur_s = (
                float(ch_voice.shape[1]) / float(SAMPLE_RATE)
                if ch_voice.shape[1] > 0
                else sum(d for _, _, d in beat_durations)
            )
            timeline = build_timeline(
                beat_sheet,
                manifest,
                beat_durations,
                fps=cfg.fps,
                trans_frames=TRANS_FRAMES,
                max_panel_frames=(
                    int(round(cfg.max_panel_s * cfg.fps)) if cfg.max_panel_s > 0.0 else None
                ),
            )

            # Stage 4: Serialized ONNX layers (cinematic mode only).
            layers: dict[str, dict[str, Any]] = {}
            if cfg.mode == "cinematic":
                _emit(
                    ProgressEvent(
                        stage="onnx",
                        message=f"Computing 2.5D layers for {ch_ref.id}",
                        current=ch_num,
                        total=n_ch,
                        chapter_id=ch_ref.id,
                        elapsed_s=time.monotonic() - start_clock,
                        chapter_index=ch_num,
                        chapter_total=n_ch,
                        progress=round(ch_base + 0.14 * ch_span, 4),
                    )
                )
                layers = prepare_chapter_layers(
                    manifest,
                    onnx_cache_dir,
                    device=cfg.device,
                    hq_seg=cfg.hq_seg,
                    fast_inpaint=cfg.fast_inpaint,
                )

            _check_cancel(cancel_event)

            # Overlap Chapter N+1 slice/director/TTS with Chapter N rendering when independent.
            if prefetched_fut is None and _can_prefetch_chapter(idx + 1):
                prefetched_idx = idx + 1
                prefetched_fut = prefetch_pool.submit(_prefetch_chapter_prep, idx + 1)

            if shared_renderer is None:
                shared_renderer = create_renderer(width, height, mode=cfg.mode, backend=cfg.renderer)

            # Stage 5: Render video segment atomically.
            done_path.unlink(missing_ok=True)
            n_frames = _render_chapter_segment(
                cfg=cfg,
                seg_mp4=seg_mp4,
                width=width,
                height=height,
                codec=codec,
                timeline=timeline,
                chapter_words=ch_words,
                chapter_dur_s=ch_dur_s,
                layers=layers,
                chapter_id=ch_ref.id,
                start_clock=start_clock,
                emit=_emit,
                cancel_event=cancel_event,
                chapter_index=ch_num,
                chapter_total=n_ch,
                ch_progress_base=ch_base,
                ch_progress_span=ch_span,
                eta_tracker=eta_tracker,
                renderer=shared_renderer,
            )
            eta_tracker.record_chapter_done(n_frames)
            if not verify_segment_file(seg_mp4):
                raise RuntimeError(f"Rendered segment failed integrity check: {seg_mp4}")

            cum_video_frames += n_frames
            target_cum_samples = int(round((cum_video_frames / float(cfg.fps)) * SAMPLE_RATE))
            target_ch_samples = max(0, target_cum_samples - cum_audio_samples)
            ch_voice = _fit_voice_pcm_samples(ch_voice, target_ch_samples, sr=SAMPLE_RATE)
            ch_dur_s = ch_voice.shape[1] / float(SAMPLE_RATE)

            tmp_npy = voice_npy.with_suffix(".tmp.npy")
            with open(tmp_npy, "wb") as fh:
                np.save(fh, ch_voice)
            os.replace(tmp_npy, voice_npy)

            ch_sfx = [(seg.start_frame / float(cfg.fps), cue) for seg in timeline for cue in seg.sfx]
            dom_mood = _dominant_mood(beat_sheet)
            ch_mood_spans = _timeline_mood_spans(timeline, cfg.fps, dom_mood, ch_dur_s)
            meta = {
                "chapter_id": ch_ref.id,
                "chapter_recap": beat_sheet.chapter_recap,
                "width": width,
                "height": height,
                "fps": cfg.fps,
                "mode": cfg.mode,
                "codec": codec,
                "captions": cfg.captions,
                "caption_style": cfg.caption_style,
                "karaoke": cfg.karaoke,
                "voice_speed": cfg.voice_speed,
                "max_panel_s": cfg.max_panel_s,
                "tts_provider": cfg.tts_provider,
                "tts_voice": cfg.tts_voice or "",
                "tts_model": cfg.tts_model or "",
                "audio_path": _resolved_audio_source_str(cfg),
                "duration_s": ch_dur_s,
                "n_frames": n_frames,
                "dominant_mood": dom_mood,
                "mood_spans": [[s, e, m] for s, e, m in ch_mood_spans],
                "voice_pcm_path": str(voice_npy),
                "words": [w.model_dump() for w in ch_words],
                "sfx_events": [[t_s, cue] for t_s, cue in ch_sfx],
            }
            _atomic_write_text(meta_path, json.dumps(meta, indent=2))
            _atomic_write_text(done_path, "ok\n")

            if beat_sheet.chapter_recap.strip():
                rolling_recap = beat_sheet.chapter_recap.strip()
            mood_votes[dom_mood] += 1
            all_mood_spans.extend(
                (global_time_offset_s + s, global_time_offset_s + e, m)
                for s, e, m in ch_mood_spans
            )
            segment_paths.append(seg_mp4)
            voice_entries.append((voice_npy, ch_voice.shape[1]))
            all_words.extend(
                WordTiming(
                    text=w.text,
                    start=global_time_offset_s + w.start,
                    end=global_time_offset_s + w.end,
                )
                for w in ch_words
            )
            all_sfx.extend((global_time_offset_s + t_s, cue) for t_s, cue in ch_sfx)
            cum_audio_samples += ch_voice.shape[1]
            global_time_offset_s = cum_audio_samples / float(SAMPLE_RATE)
            del ch_voice
    finally:
        prefetch_abort.set()
        if prefetched_fut is not None:
            prefetched_fut.cancel()
        prefetch_pool.shutdown(wait=True, cancel_futures=True)
        if shared_renderer is not None:
            shared_renderer.close()

    _check_cancel(cancel_event)

    # Stage 6: Master audio mix, PyAV concat/mux, and SRT sidecar.
    # Release chapter-loop memory before assembling multi-chapter audio buffers.
    gc.collect()
    mux_elapsed = time.monotonic() - start_clock
    _emit(
        ProgressEvent(
            stage="mux",
            message="Mastering audio and assembling final MP4",
            current=n_ch,
            total=n_ch,
            elapsed_s=mux_elapsed,
            eta_s=max(2.0, round(min(20.0, 0.03 * mux_elapsed), 1)),
            chapter_index=n_ch,
            chapter_total=n_ch,
            progress=0.96,
        )
    )
    total_samples = sum(max(0, n) for _, n in voice_entries)
    if total_samples <= 0:
        total_samples = max(1, int(round(global_time_offset_s * SAMPLE_RATE)))
    total_dur_s = total_samples / float(SAMPLE_RATE)
    dominant_series_mood = mood_votes.most_common(1)[0][0] if mood_votes else "tense"
    bgm_path = Path(cfg.bgm_path).expanduser() if cfg.bgm_path else None

    # Use disk-backed memmaps for long renders (>= 128 MB per stereo track) so Stage 6
    # stays well under Colab's 12.7 GB RAM limit even on 50-100+ chapter batches.
    track_bytes = total_samples * 2 * 4
    use_memmap = track_bytes >= (128 * 1024 * 1024)
    mux_tmp_obj: tempfile.TemporaryDirectory[str] | None = None
    voice_master: np.ndarray | None = None
    bgm_stereo: np.ndarray | None = None
    mixed_audio: np.ndarray | None = None
    voice_mm_path: Path | None = None
    bgm_mm_path: Path | None = None
    try:
        if use_memmap:
            need_bytes = track_bytes * 2 + 128 * 1024 * 1024
            mm_parent: Path | None = None
            try:
                tmp_root = Path(tempfile.gettempdir())
                if shutil.disk_usage(tmp_root).free >= need_bytes:
                    mm_parent = tmp_root
            except OSError:
                mm_parent = None
            if mm_parent is None:
                mm_parent = audio_dir
            mux_tmp_obj = tempfile.TemporaryDirectory(prefix="manhwa_mux_", dir=str(mm_parent))
            mm_dir = Path(mux_tmp_obj.name)
            voice_mm_path = mm_dir / "voice_master.f32"
            bgm_mm_path = mm_dir / "bgm_master.f32"
            voice_master = np.memmap(
                str(voice_mm_path), dtype=np.float32, mode="w+", shape=(2, total_samples)
            )
            voice_master[...] = 0.0
        else:
            voice_master = np.zeros((2, total_samples), dtype=np.float32)

        cursor = 0
        for pcm_path, n_expected in voice_entries:
            if n_expected <= 0:
                continue
            ch_arr = np.load(str(pcm_path))
            fitted = _fit_voice_pcm_samples(ch_arr, n_expected, sr=SAMPLE_RATE)
            voice_master[:, cursor : cursor + n_expected] = fitted
            cursor += n_expected
            del ch_arr, fitted

        if use_memmap and bgm_mm_path is not None:
            bgm_stereo = np.memmap(
                str(bgm_mm_path), dtype=np.float32, mode="w+", shape=(2, total_samples)
            )
            bgm_stereo[...] = 0.0
        else:
            bgm_stereo = np.zeros((2, total_samples), dtype=np.float32)

        if cfg.bgm_volume_db > -60.0:
            bgm_stereo = build_mood_reactive_bgm(
                bgm_path,
                total_dur_s,
                mood_spans=all_mood_spans,
                default_mood=dominant_series_mood,
                sr=SAMPLE_RATE,
                out=bgm_stereo,
            )
        sfx_to_mix = filter_sfx_events(all_sfx, mode=cfg.mode)
        mixed_audio = master_audio_mix(
            voice_master,
            bgm_stereo,
            sfx_to_mix,
            sr=SAMPLE_RATE,
            normalize_voice=True,
            bgm_target_lufs=cfg.bgm_volume_db,
            in_place=True,
        )
        # Release BGM memmap immediately before muxing to halve peak temporary disk usage.
        del bgm_stereo
        bgm_stereo = None
        if bgm_mm_path is not None:
            gc.collect()
            bgm_mm_path.unlink(missing_ok=True)

        if not cfg.skip_storage_check:
            mux_est = estimate_mux_storage(segment_paths, total_dur_s, out_mp4)
            ensure_sufficient_storage(mux_est, stage="mux")

        concat_segments_mux_audio(segment_paths, mixed_audio, out_mp4, sr=SAMPLE_RATE, faststart=True)
    finally:
        del mixed_audio, voice_master, bgm_stereo
        if mux_tmp_obj is not None:
            gc.collect()
            mux_tmp_obj.cleanup()

    if cfg.captions:
        final_chunks = chunk_captions(all_words) if all_words else []
        write_srt(final_chunks, out_mp4.with_suffix(".srt"))

    if cfg.clean_work and verify_segment_file(out_mp4):
        work_resolved = work_dir.resolve()
        out_resolved = out_mp4.resolve()
        if (
            work_resolved != out_resolved.parent
            and work_resolved not in out_resolved.parents
        ):
            shutil.rmtree(work_resolved, ignore_errors=True)

    _emit(
        ProgressEvent(
            stage="done",
            message=f"Finished {out_mp4.name}",
            current=n_ch,
            total=n_ch,
            elapsed_s=time.monotonic() - start_clock,
            eta_s=0.0,
            chapter_index=n_ch,
            chapter_total=n_ch,
            progress=1.0,
        )
    )
    return out_mp4


__all__ = [
    "PipelineCancelledError",
    "ProgressEvent",
    "TRANS_FRAMES",
    "run_pipeline",
    "synthesize_chapter",
]
