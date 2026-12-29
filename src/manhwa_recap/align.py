"""Stage 4: BYO audio forced alignment (faster-whisper) and zero-drift timeline builder."""

from __future__ import annotations

from difflib import SequenceMatcher
import logging
import math
from pathlib import Path
import re

from manhwa_recap.director import strip_tone_tags
from manhwa_recap.models import (
    BeatSheet,
    CameraMove,
    PanelInfo,
    PanelManifest,
    TimelineSegment,
    WordTiming,
)

logger = logging.getLogger(__name__)

_NORM_TOKEN_RE = re.compile(r"[^a-z0-9']+")
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "for",
        "from",
        "he",
        "her",
        "his",
        "i",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "she",
        "that",
        "the",
        "their",
        "they",
        "this",
        "to",
        "was",
        "were",
        "with",
    }
)


def _normalize_token(token: str) -> str:
    return _NORM_TOKEN_RE.sub("", token.lower()).strip("'")


def _tokenize_text(text: str) -> list[str]:
    cleaned = strip_tone_tags(text)
    tokens: list[str] = []
    for raw in cleaned.split():
        norm = _normalize_token(raw)
        if norm:
            tokens.append(norm)
    return tokens


def _decode_audio_16k_mono(audio_path: Path):
    """Decode audio to 16 kHz mono float32 via PyAV (avoids faster-whisper's removed metadata_errors arg on PyAV 19+)."""
    import av
    import numpy as np

    container = av.open(str(audio_path), mode="r")
    try:
        resampler = av.AudioResampler(format="flt", layout="mono", rate=16000)
        chunks: list[np.ndarray] = []
        for frame in container.decode(audio=0):
            for rf in resampler.resample(frame):
                chunks.append(rf.to_ndarray().reshape(-1))
        for rf in resampler.resample(None):
            chunks.append(rf.to_ndarray().reshape(-1))
    finally:
        container.close()

    if not chunks:
        return np.zeros((0,), dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32, copy=False)


def _transcribe_with_faster_whisper(audio_path: Path, model_size: str) -> list[WordTiming]:
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise ImportError(
            "The optional `faster-whisper` package is required for BYO audio alignment. "
            'Install it with: pip install "manhwa-recap[align]"'
        ) from exc

    audio_16k = _decode_audio_16k_mono(audio_path)
    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    segments, _info = model.transcribe(audio_16k, word_timestamps=True)
    words: list[WordTiming] = []
    for seg in segments:
        for w in getattr(seg, "words", None) or []:
            text = str(w.word).strip()
            if text:
                start = float(w.start)
                end = max(start, float(w.end))
                words.append(WordTiming(text=text, start=start, end=end))
    return words


def _find_best_window_match(
    btoks: list[str],
    norm_words: list[str],
    cursor: int,
    *,
    extra_lookahead: int = 0,
    strict: bool = False,
) -> tuple[int, int] | None:
    """Locate the earliest strong dense cluster of matching tokens at or after ``cursor``."""
    m = len(btoks)
    n = len(norm_words)
    if m == 0 or cursor >= n:
        return None

    base_lookahead = 8 if m == 1 else max(m * 6, m + 40)
    lookahead = base_lookahead + max(0, int(extra_lookahead))
    win_end = min(n, cursor + lookahead)
    window = norm_words[cursor:win_end]

    matcher = SequenceMatcher(None, btoks, window, autojunk=False)
    blocks = [blk for blk in matcher.get_matching_blocks() if blk.size > 0]
    if not blocks:
        return None

    # Group matching blocks into dense clusters so stray stopwords far away cannot merge.
    max_gap = max(6, m)
    clusters: list[list[tuple[int, int]]] = []
    for blk in blocks:
        b_start = blk.b
        b_end = blk.b + blk.size
        if clusters and (b_start - clusters[-1][-1][1]) <= max_gap:
            clusters[-1].append((b_start, b_end))
        else:
            clusters.append([(b_start, b_end)])

    best_span: tuple[int, int] | None = None
    best_score = -1e9

    for cluster in clusters:
        matched = sum(e - s for s, e in cluster)
        longest = max(e - s for s, e in cluster)
        first_rel = cluster[0][0]
        last_rel = cluster[-1][1]
        coverage = matched / float(m)
        non_stop = any(
            norm_words[cursor + idx] not in _STOPWORDS
            for s, e in cluster
            for idx in range(s, e)
        )

        accepted = False
        if strict:
            accepted = matched >= min(m, 3) and coverage >= 0.55 and non_stop
        elif m == 1:
            accepted = matched == 1
        elif m == 2:
            accepted = (longest >= 2) or (matched >= 1 and non_stop)
        else:
            accepted = (
                (longest >= 2 and non_stop)
                or (matched >= 2 and coverage >= 0.45 and non_stop)
                or (coverage >= 0.50 and non_stop)
            )

        if not accepted:
            continue

        # Prefer highest matched token count with a gentle bias toward earlier anchors.
        score = float(matched) - 0.015 * (first_rel / float(max(1, m)))
        if score > best_score:
            best_score = score
            best_span = (cursor + first_rel, cursor + last_rel)

    return best_span


def align_byo_audio(
    audio_path: Path,
    beat_sheet: BeatSheet,
    model_size: str = "base.en",
    transcribed_words: list[WordTiming] | None = None,
) -> list[tuple[str, float, float, list[WordTiming]]]:
    """Align external narration audio to ``beat_sheet`` beats with monotonic sliding-window matching.

    Runs local ``faster-whisper`` with ``word_timestamps=True`` when ``transcribed_words`` is None.
    Unmatched (skipped or heavily ad-libbed) beats interpolate smoothly between neighboring
    matched anchors without collapsing timestamps.
    """
    if not beat_sheet.beats:
        return []

    if transcribed_words is None:
        words = _transcribe_with_faster_whisper(Path(audio_path), model_size)
    else:
        words = list(transcribed_words)

    words.sort(key=lambda w: (w.start, w.end))
    if not words:
        return [(beat.id, 0.0, 0.0, []) for beat in beat_sheet.beats]

    norm_words = [_normalize_token(w.text) for w in words]
    beat_tokens = [_tokenize_text(beat.text) for beat in beat_sheet.beats]

    anchors: list[tuple[int, int] | None] = []
    cursor = 0
    unmatched_tokens = 0
    for btoks in beat_tokens:
        span = _find_best_window_match(btoks, norm_words, cursor)
        if span is None and unmatched_tokens > 0:
            span = _find_best_window_match(
                btoks,
                norm_words,
                cursor,
                extra_lookahead=unmatched_tokens * 3 + 80,
                strict=unmatched_tokens >= 20,
            )
        anchors.append(span)
        if span is not None:
            cursor = span[1]
            unmatched_tokens = 0
        else:
            unmatched_tokens += len(btoks)

    n_beats = len(beat_sheet.beats)
    results: list[tuple[str, float, float, list[WordTiming]] | None] = [None] * n_beats

    # Populate matched anchors first.
    for i, span in enumerate(anchors):
        if span is None:
            continue
        w_start, w_end = span
        beat_words = words[w_start:w_end]
        results[i] = (
            beat_sheet.beats[i].id,
            float(beat_words[0].start),
            float(beat_words[-1].end),
            beat_words,
        )

    # Interpolate contiguous runs of unmatched beats between neighboring matched anchors.
    i = 0
    while i < n_beats:
        if results[i] is not None:
            i += 1
            continue
        run_start = i
        while i < n_beats and results[i] is None:
            i += 1
        run_end = i  # exclusive

        if run_start > 0 and results[run_start - 1] is not None:
            prev_end_t = results[run_start - 1][2]  # type: ignore[index]
        else:
            prev_end_t = float(words[0].start)

        if run_end < n_beats and results[run_end] is not None:
            next_start_t = results[run_end][1]  # type: ignore[index]
        else:
            next_start_t = float(words[-1].end)

        next_start_t = max(prev_end_t, next_start_t)
        gap = next_start_t - prev_end_t

        weights = [max(1, len(beat_tokens[k])) for k in range(run_start, run_end)]
        total_w = float(sum(weights))
        elapsed = prev_end_t
        for offset, k in enumerate(range(run_start, run_end)):
            seg_start = elapsed
            if offset == (run_end - run_start - 1):
                seg_end = next_start_t
            else:
                elapsed += (weights[offset] / total_w) * gap
                seg_end = elapsed
            results[k] = (
                beat_sheet.beats[k].id,
                round(seg_start, 4),
                round(max(seg_start, seg_end), 4),
                [],
            )

    # Final defensive monotonic pass.
    final: list[tuple[str, float, float, list[WordTiming]]] = []
    prev_end = 0.0
    for item in results:
        assert item is not None
        bid, start_s, end_s, bwords = item
        clamped_start = max(prev_end, start_s) if final else start_s
        clamped_end = max(clamped_start, end_s)
        final.append((bid, clamped_start, clamped_end, bwords))
        prev_end = clamped_end
    return final


def _panel_weight(panel: PanelInfo | None) -> float:
    if panel is None:
        return 1.0
    if panel.is_card:
        return 0.75
    if panel.width > 0 and (panel.height / float(panel.width)) >= 1.80:
        return 1.45
    return 1.0


def _default_camera(panel: PanelInfo | None) -> CameraMove:
    if panel is not None and panel.is_card:
        return "card_zoom"
    if panel is not None and panel.width > 0 and (panel.height / float(panel.width)) >= 1.80:
        return "pan_down"
    return "gentle_in"


def _subcut_camera(base_cam: CameraMove, pinfo: PanelInfo, sub_idx: int) -> CameraMove:
    if sub_idx <= 0:
        return base_cam
    if pinfo.is_card:
        cycle: list[CameraMove] = ["card_zoom", "gentle_in"]
    elif base_cam == "pan_down":
        cycle = ["pan_down", "punch_in", "drift_right", "zoom_out"]
    elif base_cam == "punch_in":
        cycle = ["punch_in", "drift_right", "zoom_out", "gentle_in"]
    else:
        cycle = ["gentle_in", "punch_in", "drift_left", "zoom_out"]
    return cycle[sub_idx % len(cycle)]


def _allocate_slot_lengths(
    total_frames: int,
    weights: list[float],
    min_panel_frames: int,
) -> list[int]:
    """Allocate integer frame counts summing exactly to ``total_frames`` with floor enforcement."""
    count = len(weights)
    if count == 0:
        return []
    total_w = float(sum(weights)) or float(count)

    lengths: list[int] = []
    cum_before = 0.0
    for w in weights:
        cum_after = cum_before + w
        start = int(round((cum_before / total_w) * total_frames))
        end = int(round((cum_after / total_w) * total_frames))
        lengths.append(end - start)
        cum_before = cum_after

    if total_frames >= count * min_panel_frames:
        # Redistribute deficit from the largest slots while keeping sum exact.
        for idx in range(count):
            while lengths[idx] < min_panel_frames:
                donor = max(range(count), key=lambda j: lengths[j])
                if lengths[donor] <= min_panel_frames:
                    break
                lengths[donor] -= 1
                lengths[idx] += 1
    else:
        lengths = [max(min_panel_frames, length) for length in lengths]

    return lengths


def build_timeline(
    beat_sheet: BeatSheet,
    manifest: PanelManifest,
    beat_durations: list[tuple[str, float, float]],
    fps: int = 24,
    trans_frames: int = 6,
    min_panel_frames: int = 24,
    max_panel_frames: int | None = None,
) -> list[TimelineSegment]:
    """Build a zero-drift frame-locked timeline with proportional panel weighting.

    Weights:
    - card: ``0.75x``
    - tall (``height / width >= 1.80``): ``1.45x``
    - standard: ``1.00x``

    Consecutive segments overlap by exactly ``trans_frames`` frames (clamped to neighbor
    slot lengths when necessary) so the final segment ends strictly on ``round(end_s * fps)``.
    """
    all_with_path = [panel for panel in manifest.panels if panel.path]
    art_panels = [panel for panel in all_with_path if not panel.is_bubble_only]
    bubble_only_ids = {panel.id for panel in manifest.panels if panel.is_bubble_only}
    usable_panels = art_panels if art_panels else all_with_path
    panel_map = {panel.id: panel for panel in usable_panels}
    last_valid_panel: PanelInfo | None = usable_panels[0] if usable_panels else None
    dur_map = {bid: (float(start_s), float(dur_s)) for bid, start_s, dur_s in beat_durations}

    pending: list[tuple[TimelineSegment, int]] = []  # (segment, non_overlap_slot_len)
    cursor_frame = 0

    for beat in beat_sheet.beats:
        if beat.id not in dur_map or not beat.panels:
            continue
        start_s, dur_s = dur_map[beat.id]
        end_s = start_s + max(0.0, dur_s)
        beat_start_f = int(round(start_s * fps))
        beat_end_f = int(round(end_s * fps))
        effective_start = max(beat_start_f, cursor_frame) if pending else beat_start_f
        total_frames = max(0, beat_end_f - effective_start)

        valid_pairs: list[tuple[str, PanelInfo]] = []
        for pid in beat.panels:
            if pid in bubble_only_ids and art_panels:
                logger.info(
                    "Skipping bubble-only panel '%s' in beat '%s' of chapter '%s'.",
                    pid,
                    beat.id,
                    manifest.chapter_id,
                )
                continue
            pinfo = panel_map.get(pid)
            if pinfo is None:
                logger.warning(
                    "Skipping unknown panel ID '%s' in beat '%s' of chapter '%s'.",
                    pid,
                    beat.id,
                    manifest.chapter_id,
                )
            else:
                valid_pairs.append((pid, pinfo))

        if not valid_pairs:
            if last_valid_panel is None:
                continue
            logger.warning(
                "Beat '%s' in chapter '%s' has no valid panel IDs; holding '%s'.",
                beat.id,
                manifest.chapter_id,
                last_valid_panel.id,
            )
            valid_pairs = [(last_valid_panel.id, last_valid_panel)]

        weights = [_panel_weight(pinfo) for _, pinfo in valid_pairs]
        slot_lengths = _allocate_slot_lengths(total_frames, weights, min_panel_frames)

        cur_frame = effective_start
        for p_idx, ((pid, pinfo), slot_len) in enumerate(zip(valid_pairs, slot_lengths)):
            override = beat.panel_overrides.get(pid)
            camera = (
                override.camera
                if (override is not None and override.camera is not None)
                else (beat.camera if beat.camera is not None else _default_camera(pinfo))
            )
            vfx = (
                override.vfx
                if (override is not None and override.vfx is not None)
                else beat.vfx
            )
            sfx = (
                list(override.sfx)
                if (override is not None and override.sfx is not None)
                else (list(beat.sfx) if p_idx == 0 else [])
            )

            if (
                max_panel_frames is not None
                and max_panel_frames >= min_panel_frames
                and slot_len > max_panel_frames
            ):
                n_cuts = max(2, int(math.ceil(slot_len / float(max_panel_frames))))
                sub_lengths = _allocate_slot_lengths(slot_len, [1.0] * n_cuts, min_panel_frames)
            else:
                sub_lengths = [slot_len]

            for sub_idx, sub_len in enumerate(sub_lengths):
                seg = TimelineSegment(
                    beat_id=beat.id,
                    panel_id=pid,
                    start_frame=cur_frame,
                    n_frames=sub_len,
                    mood=beat.mood,
                    camera=_subcut_camera(camera, pinfo, sub_idx),
                    vfx=vfx,
                    sfx=sfx if sub_idx == 0 else [],
                    is_card=pinfo.is_card,
                    panel_path=pinfo.path,
                    width=pinfo.width,
                    height=pinfo.height,
                )
                pending.append((seg, sub_len))
                cur_frame += sub_len
            last_valid_panel = pinfo
        cursor_frame = cur_frame

    # Add transition overlap to non-final segments when adjacent without shifting cut boundaries.
    segments: list[TimelineSegment] = []
    for idx, (seg, slot_len) in enumerate(pending):
        if idx < len(pending) - 1 and trans_frames > 0:
            next_seg, next_slot_len = pending[idx + 1]
            if next_seg.start_frame <= seg.start_frame + slot_len:
                overlap = min(trans_frames, slot_len, next_slot_len)
                seg = seg.model_copy(update={"n_frames": slot_len + overlap})
        segments.append(seg)

    return segments


__all__ = [
    "align_byo_audio",
    "build_timeline",
]
