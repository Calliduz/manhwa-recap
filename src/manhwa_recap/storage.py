"""Pre-flight storage estimation and disk-space gating utilities.

Calibrated from real 50-chapter 1080p renders without heavy ML/CV imports.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from manhwa_recap.models import RenderConfig

AUDIO_PCM_BYTES_PER_SEC = 44100 * 2 * 4  # 352,800 B/s stereo float32 *_voice.npy
AAC_BYTES_PER_SEC = 160_000 // 8  # 20,000 B/s 160 kbps AAC stereo
VIDEO_BYTES_PER_SEC_HQ = 620_000  # ~5.0 Mbps 1080x1920 @ 24fps
VIDEO_BYTES_PER_SEC_FAST = 320_000  # ~2.6 Mbps 720x1280 @ 24fps
TTS_CACHE_BYTES_PER_SEC = 55_000  # TTS chunk cache
DEFAULT_CHAPTER_DURATION_S = 135.0
DEFAULT_RAW_SLICED_BYTES_PER_CHAPTER = 25 * 1024 * 1024
CINEMATIC_OVERHEAD_BYTES_PER_CHAPTER = 18 * 1024 * 1024
DEFAULT_PREP_BYTES_PER_CHAPTER = 60 * 1024 * 1024
FASTSTART_OVERHEAD_RATIO = 0.03
SAFETY_MARGIN_RATIO = 0.15
SAFETY_MARGIN_MIN_BYTES = 256 * 1024 * 1024
TIGHT_HEADROOM_BYTES = 1024 * 1024 * 1024

_TONE_TAG_RE = re.compile(r"\[[^\]]+\]")
_SOURCE_EXTS = {".cbz", ".zip", ".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def format_bytes(num_bytes: int) -> str:
    """Format a byte count as a compact human-readable string."""
    value = max(0.0, float(num_bytes))
    if value < 1024:
        return f"{int(round(value))} B"
    if value < 1024 * 1024:
        kb = value / 1024.0
        return f"{kb:.0f} KB" if kb >= 10 else f"{kb:.1f} KB"
    if value < 1024 * 1024 * 1024:
        mb = value / (1024.0 * 1024.0)
        return f"{mb:.0f} MB" if mb >= 10 else f"{mb:.1f} MB"
    gb = value / (1024.0 * 1024.0 * 1024.0)
    return f"{gb:.2f} GB" if gb < 10 else f"{gb:.1f} GB"


def _existing_ancestor(path: Path) -> Path:
    """Walk parent directories until an existing path is found."""
    try:
        candidate = path.expanduser()
    except OSError:
        candidate = path
    for p in (candidate, *candidate.parents):
        try:
            if p.exists():
                return p
        except OSError:
            continue
    return Path.cwd()


def drive_mount_for(path: Path) -> str:
    """Return the normalized drive/mount root for *path*."""
    ancestor = _existing_ancestor(path)
    try:
        resolved = ancestor.resolve()
    except OSError:
        resolved = ancestor
    if os.name == "nt":
        drive = resolved.drive
        if drive:
            return f"{drive.upper()}\\"
        return resolved.anchor or str(resolved)
    current = resolved
    while True:
        if os.path.ismount(str(current)):
            return str(current)
        parent = current.parent
        if parent == current:
            return str(current)
        current = parent


def get_disk_usage(path: Path) -> tuple[str, int, int]:
    """Return ``(mount, total_bytes, free_bytes)`` for the filesystem holding *path*."""
    ancestor = _existing_ancestor(path)
    mount = drive_mount_for(ancestor)
    usage = shutil.disk_usage(ancestor)
    return mount, int(usage.total), int(usage.free)


@dataclass(frozen=True)
class DriveStorageCheck:
    """Storage requirement versus free capacity for a single drive/mount."""

    mount: str
    total_bytes: int
    available_bytes: int
    required_bytes: int
    work_bytes: int
    output_bytes: int
    safety_bytes: int
    shortfall_bytes: int
    free_after_bytes: int
    sufficient: bool
    tight: bool
    roles: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "mount": self.mount,
            "total_bytes": self.total_bytes,
            "available_bytes": self.available_bytes,
            "required_bytes": self.required_bytes,
            "work_bytes": self.work_bytes,
            "output_bytes": self.output_bytes,
            "safety_bytes": self.safety_bytes,
            "shortfall_bytes": self.shortfall_bytes,
            "free_after_bytes": self.free_after_bytes,
            "sufficient": self.sufficient,
            "tight": self.tight,
            "roles": list(self.roles),
        }


@dataclass(frozen=True)
class StorageEstimate:
    """Pre-flight disk usage estimate across all affected drives."""

    action: Literal["render", "mux", "bulk", "prep_prompt"]
    precision: Literal["exact", "extrapolated", "estimated"]
    total_chapters: int
    completed_chapters: int
    remaining_chapters: int
    work_remaining_bytes: int
    output_bytes: int
    safety_bytes: int
    required_bytes: int
    drives: tuple[DriveStorageCheck, ...]
    sufficient: bool
    status: Literal["ok", "tight", "insufficient"]
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "precision": self.precision,
            "total_chapters": self.total_chapters,
            "completed_chapters": self.completed_chapters,
            "remaining_chapters": self.remaining_chapters,
            "work_remaining_bytes": self.work_remaining_bytes,
            "output_bytes": self.output_bytes,
            "safety_bytes": self.safety_bytes,
            "required_bytes": self.required_bytes,
            "drives": [d.to_dict() for d in self.drives],
            "sufficient": self.sufficient,
            "status": self.status,
            "summary": self.summary,
        }


class InsufficientDiskSpaceError(RuntimeError):
    """Raised before work begins when available disk space is below requirement."""

    def __init__(self, estimate: StorageEstimate, *, stage: str = "preflight") -> None:
        self.estimate = estimate
        self.stage = stage
        failing = [d for d in estimate.drives if not d.sufficient]
        if failing:
            worst = max(failing, key=lambda d: d.shortfall_bytes)
            msg = (
                f"Insufficient disk space on {worst.mount}: "
                f"needs {format_bytes(worst.required_bytes)}, "
                f"only {format_bytes(worst.available_bytes)} free "
                f"(short {format_bytes(worst.shortfall_bytes)}). "
                "Free up space, clear Studio cache, or choose an output folder on another drive."
            )
        else:
            msg = (
                f"Insufficient disk space: needs {format_bytes(estimate.required_bytes)}. "
                "Free up space, clear Studio cache, or choose an output folder on another drive."
            )
        super().__init__(msg)

    def to_dict(self) -> dict[str, Any]:
        data = self.estimate.to_dict()
        data["stage"] = self.stage
        data["message"] = str(self)
        return data


def _estimate_script_duration_s(
    script_path: Path | None,
    voice_speed: float,
) -> tuple[float | None, int | None]:
    """Estimate narration duration (seconds) and chapter count from a BeatSheet JSON."""
    if script_path is None:
        return None, None
    try:
        if not script_path.is_file():
            return None, None
        parsed = json.loads(script_path.read_text(encoding="utf-8"))
    except Exception:
        return None, None

    if isinstance(parsed, dict):
        sheets = [parsed]
    elif isinstance(parsed, list) and parsed:
        sheets = parsed
    else:
        return None, None

    speed = max(0.5, float(voice_speed or 1.0))
    total_chars = 0
    valid_chapters = 0
    for sheet in sheets:
        if not isinstance(sheet, dict):
            continue
        beats = sheet.get("beats")
        if not isinstance(beats, list):
            continue
        valid_chapters += 1
        for beat in beats:
            if not isinstance(beat, dict):
                continue
            raw_text = str(beat.get("text") or "")
            cleaned = _TONE_TAG_RE.sub("", raw_text).strip()
            total_chars += len(cleaned)

    if valid_chapters <= 0 or total_chars <= 0:
        return None, None

    est_dur = total_chars / (15.5 * speed)
    min_dur = 25.0 * valid_chapters
    return max(min_dur, est_dur), valid_chapters


def scan_work_checkpoints(work_dir: Path | None) -> tuple[int, int, float]:
    """Read-only scan of ``work_dir/segments`` for completed chapter checkpoints.

    Returns ``(completed_chapters, completed_segment_bytes, completed_duration_s)``.
    """
    if work_dir is None:
        return 0, 0, 0.0
    seg_dir = Path(work_dir) / "segments"
    try:
        if not seg_dir.is_dir():
            return 0, 0, 0.0
        done_files = list(seg_dir.glob("*.done"))
    except OSError:
        return 0, 0, 0.0

    completed = 0
    seg_bytes = 0
    dur_s = 0.0
    for done_path in done_files:
        slug = done_path.name[:-5]  # strip ".done"
        mp4_path = seg_dir / f"{slug}.mp4"
        meta_path = seg_dir / f"{slug}.meta.json"
        try:
            if not (mp4_path.is_file() and meta_path.is_file()):
                continue
            mp4_size = int(mp4_path.stat().st_size)
            meta_size = int(meta_path.stat().st_size)
            if mp4_size <= 0 or meta_size <= 0:
                continue
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            ch_dur = float(meta.get("duration_s", 0.0) or 0.0)
        except Exception:
            continue
        completed += 1
        seg_bytes += mp4_size
        if ch_dur > 0.0:
            dur_s += ch_dur
    return completed, seg_bytes, dur_s


def _estimate_source_bytes(
    source: str | None,
    sources: list[str] | None = None,
) -> int | None:
    """Shallow, fast estimate of local source size in bytes."""
    if sources:
        total = 0
        found = False
        for item in sources:
            if not item:
                continue
            try:
                p = Path(item).expanduser()
                if p.is_file():
                    total += int(p.stat().st_size)
                    found = True
            except OSError:
                continue
        return total if found else None

    if not source:
        return None
    try:
        p = Path(source).expanduser()
        if not p.exists():
            return None
        if p.is_file():
            return int(p.stat().st_size)
        if p.is_dir():
            total = 0
            found = False
            for child in p.iterdir():
                if child.is_file() and child.suffix.lower() in _SOURCE_EXTS:
                    total += int(child.stat().st_size)
                    found = True
            return total if found else None
    except OSError:
        return None
    return None


def _build_drive_checks(
    demands: dict[str, dict[str, Any]],
    *,
    safety_ratio: float = SAFETY_MARGIN_RATIO,
    safety_min_bytes: int = SAFETY_MARGIN_MIN_BYTES,
) -> tuple[tuple[DriveStorageCheck, ...], int, bool, Literal["ok", "tight", "insufficient"]]:
    checks: list[DriveStorageCheck] = []
    total_safety = 0
    all_ok = True
    any_tight = False

    for mount, info in demands.items():
        work_b = int(info.get("work_bytes", 0))
        out_b = int(info.get("output_bytes", 0))
        base_b = work_b + out_b
        if base_b <= 0:
            continue
        sample_path: Path = info["sample_path"]
        _, total_b, free_b = get_disk_usage(sample_path)
        safety_b = max(safety_min_bytes, int(base_b * safety_ratio))
        required_b = base_b + safety_b
        shortfall_b = max(0, required_b - free_b)
        free_after_b = max(0, free_b - required_b)
        sufficient = free_b >= required_b
        tight = sufficient and (free_after_b < TIGHT_HEADROOM_BYTES)
        if not sufficient:
            all_ok = False
        elif tight:
            any_tight = True
        total_safety += safety_b
        roles_list = sorted(info.get("roles", set()))
        checks.append(
            DriveStorageCheck(
                mount=mount,
                total_bytes=total_b,
                available_bytes=free_b,
                required_bytes=required_b,
                work_bytes=work_b,
                output_bytes=out_b,
                safety_bytes=safety_b,
                shortfall_bytes=shortfall_b,
                free_after_bytes=free_after_b,
                sufficient=sufficient,
                tight=tight,
                roles=tuple(roles_list),
            )
        )

    status: Literal["ok", "tight", "insufficient"]
    if not all_ok:
        status = "insufficient"
    elif any_tight:
        status = "tight"
    else:
        status = "ok"
    return tuple(checks), total_safety, all_ok, status


def _summarize_estimate(
    drives: tuple[DriveStorageCheck, ...],
    status: Literal["ok", "tight", "insufficient"],
    *,
    action: str,
    completed_chapters: int,
    total_chapters: int,
) -> str:
    if not drives:
        return "No additional disk space required."
    if status == "insufficient":
        worst = max((d for d in drives if not d.sufficient), key=lambda d: d.shortfall_bytes)
        return (
            f"Needs {format_bytes(worst.required_bytes)} on {worst.mount}, "
            f"only {format_bytes(worst.available_bytes)} free "
            f"(short {format_bytes(worst.shortfall_bytes)})."
        )
    primary = max(drives, key=lambda d: d.required_bytes)
    label = (
        "mastering"
        if action == "mux" or (total_chapters > 0 and completed_chapters >= total_chapters)
        else action.replace("_", " ")
    )
    prefix = "Tight" if status == "tight" else "OK"
    return (
        f"{prefix}: ~{format_bytes(primary.required_bytes)} needed for {label} "
        f"({format_bytes(primary.available_bytes)} free on {primary.mount})."
    )


def estimate_render_storage(
    cfg: RenderConfig,
    chapter_count: int,
    output_path: Path,
    work_dir: Path,
    *,
    completed_chapters: int = 0,
    completed_segment_bytes: int = 0,
    completed_duration_s: float = 0.0,
    source_bytes: int | None = None,
) -> StorageEstimate:
    """Estimate peak disk space required for a render or checkpointed resume."""
    total_ch = max(1, int(chapter_count))
    done_ch = min(max(0, int(completed_chapters)), total_ch)
    remaining_ch = max(0, total_ch - done_ch)
    speed = max(0.5, float(cfg.voice_speed or 1.0))

    fps_factor = 0.6 + 0.4 * max(0.5, min(2.5, float(cfg.fps or 24) / 24.0))
    video_bps = (VIDEO_BYTES_PER_SEC_FAST if cfg.fast else VIDEO_BYTES_PER_SEC_HQ) * fps_factor

    precision: Literal["exact", "extrapolated", "estimated"]
    work_remaining_bytes = 0
    output_bytes = 0

    if remaining_ch == 0 and done_ch > 0 and completed_segment_bytes > 0:
        # Case A: All chapters already rendered — Stage 6 mastering/mux only.
        precision = "exact"
        eff_dur = (
            float(completed_duration_s)
            if completed_duration_s > 0.0
            else (done_ch * DEFAULT_CHAPTER_DURATION_S / speed)
        )
        aac_bytes = int(eff_dur * AAC_BYTES_PER_SEC)
        work_remaining_bytes = 0
        output_bytes = int(completed_segment_bytes * (1.0 + FASTSTART_OVERHEAD_RATIO)) + aac_bytes
        action: Literal["render", "mux"] = "mux"
    else:
        action = "render"
        if 0 < done_ch < total_ch and completed_segment_bytes > 0:
            # Case B: Partial resume — extrapolate remaining chapters from completed ones.
            precision = "extrapolated"
            avg_seg = completed_segment_bytes / float(done_ch)
            avg_dur = (
                (float(completed_duration_s) / float(done_ch))
                if completed_duration_s > 0.0
                else (DEFAULT_CHAPTER_DURATION_S / speed)
            )
            remaining_seg = int(avg_seg * remaining_ch)
            remaining_dur = avg_dur * remaining_ch
            total_dur = float(completed_duration_s) + remaining_dur
        else:
            # Case C: Fresh render — use script narration length if available.
            script_path = Path(cfg.script_path).expanduser() if cfg.script_path else None
            script_dur, script_ch = _estimate_script_duration_s(script_path, speed)
            if script_dur is not None and script_ch is not None and script_ch > 0:
                precision = "extrapolated"
                total_dur = (
                    script_dur
                    if script_ch == total_ch
                    else (script_dur / float(script_ch)) * total_ch
                )
            else:
                precision = "estimated"
                total_dur = total_ch * (DEFAULT_CHAPTER_DURATION_S / speed)
            remaining_dur = total_dur
            remaining_seg = int(remaining_dur * video_bps)

        if source_bytes is not None and source_bytes > 0:
            raw_sliced_per_ch = max(12 * 1024 * 1024, int((source_bytes / float(total_ch)) * 2.6))
        else:
            raw_sliced_per_ch = DEFAULT_RAW_SLICED_BYTES_PER_CHAPTER
        tts_bytes = 0 if cfg.audio_path else int(remaining_dur * TTS_CACHE_BYTES_PER_SEC)
        audio_npy_bytes = int(remaining_dur * AUDIO_PCM_BYTES_PER_SEC)
        cinematic_bytes = (
            CINEMATIC_OVERHEAD_BYTES_PER_CHAPTER * remaining_ch if cfg.mode == "cinematic" else 0
        )
        work_remaining_bytes = (
            remaining_ch * raw_sliced_per_ch
            + tts_bytes
            + audio_npy_bytes
            + remaining_seg
            + cinematic_bytes
        )
        output_bytes = (
            int((completed_segment_bytes + remaining_seg) * (1.0 + FASTSTART_OVERHEAD_RATIO))
            + int(total_dur * AAC_BYTES_PER_SEC)
        )

    work_mount = drive_mount_for(work_dir)
    out_mount = drive_mount_for(output_path)
    demands: dict[str, dict[str, Any]] = {}

    if work_remaining_bytes > 0:
        entry = demands.setdefault(
            work_mount,
            {"work_bytes": 0, "output_bytes": 0, "sample_path": work_dir, "roles": set()},
        )
        entry["work_bytes"] += work_remaining_bytes
        entry["roles"].add("work")

    if output_bytes > 0:
        entry = demands.setdefault(
            out_mount,
            {"work_bytes": 0, "output_bytes": 0, "sample_path": output_path, "roles": set()},
        )
        entry["output_bytes"] += output_bytes
        entry["roles"].add("output")

    safety_ratio = 0.10 if precision == "exact" else SAFETY_MARGIN_RATIO
    drives, safety_bytes, sufficient, status = _build_drive_checks(
        demands, safety_ratio=safety_ratio
    )
    required_bytes = work_remaining_bytes + output_bytes + safety_bytes
    summary = _summarize_estimate(
        drives,
        status,
        action=action,
        completed_chapters=done_ch,
        total_chapters=total_ch,
    )
    return StorageEstimate(
        action=action,
        precision=precision,
        total_chapters=total_ch,
        completed_chapters=done_ch,
        remaining_chapters=remaining_ch,
        work_remaining_bytes=work_remaining_bytes,
        output_bytes=output_bytes,
        safety_bytes=safety_bytes,
        required_bytes=required_bytes,
        drives=drives,
        sufficient=sufficient,
        status=status,
        summary=summary,
    )


def estimate_mux_storage(
    segment_paths: list[Path],
    audio_duration_s: float,
    out_mp4: Path,
) -> StorageEstimate:
    """Exact Stage 6 pre-mux storage check using actual rendered segment sizes."""
    seg_bytes = 0
    for seg in segment_paths:
        try:
            seg_bytes += int(Path(seg).stat().st_size)
        except OSError:
            continue
    aac_bytes = int(max(0.0, float(audio_duration_s)) * AAC_BYTES_PER_SEC)
    output_bytes = int(seg_bytes * (1.0 + FASTSTART_OVERHEAD_RATIO)) + aac_bytes

    out_mount = drive_mount_for(out_mp4)
    demands = {
        out_mount: {
            "work_bytes": 0,
            "output_bytes": output_bytes,
            "sample_path": out_mp4,
            "roles": {"output"},
        }
    }
    drives, safety_bytes, sufficient, status = _build_drive_checks(demands, safety_ratio=0.10)
    required_bytes = output_bytes + safety_bytes
    n_seg = len(segment_paths)
    summary = _summarize_estimate(
        drives,
        status,
        action="mux",
        completed_chapters=n_seg,
        total_chapters=n_seg,
    )
    return StorageEstimate(
        action="mux",
        precision="exact",
        total_chapters=n_seg,
        completed_chapters=n_seg,
        remaining_chapters=0,
        work_remaining_bytes=0,
        output_bytes=output_bytes,
        safety_bytes=safety_bytes,
        required_bytes=required_bytes,
        drives=drives,
        sufficient=sufficient,
        status=status,
        summary=summary,
    )


def estimate_bulk_storage(
    job_estimates: list[tuple[StorageEstimate, bool]],
) -> StorageEstimate:
    """Aggregate sequential bulk-queue storage demand per drive mount.

    Each tuple is ``(job_estimate, clean_work)``. Jobs with ``clean_work=True``
    share a peak work slot (max single job) while their outputs accumulate.
    """
    if not job_estimates:
        return StorageEstimate(
            action="bulk",
            precision="estimated",
            total_chapters=0,
            completed_chapters=0,
            remaining_chapters=0,
            work_remaining_bytes=0,
            output_bytes=0,
            safety_bytes=0,
            required_bytes=0,
            drives=(),
            sufficient=True,
            status="ok",
            summary="No queued jobs to estimate.",
        )

    per_mount: dict[str, dict[str, Any]] = {}
    total_ch = 0
    done_ch = 0
    rem_ch = 0
    precisions: set[str] = set()

    for est, clean_work in job_estimates:
        total_ch += est.total_chapters
        done_ch += est.completed_chapters
        rem_ch += est.remaining_chapters
        precisions.add(est.precision)
        for drv in est.drives:
            slot = per_mount.setdefault(
                drv.mount,
                {
                    "persistent_work": 0,
                    "transient_work_max": 0,
                    "output_bytes": 0,
                    "sample_path": Path(drv.mount),
                    "roles": set(),
                },
            )
            if drv.work_bytes > 0:
                if clean_work:
                    slot["transient_work_max"] = max(slot["transient_work_max"], drv.work_bytes)
                else:
                    slot["persistent_work"] += drv.work_bytes
                slot["roles"].add("work")
            if drv.output_bytes > 0:
                slot["output_bytes"] += drv.output_bytes
                slot["roles"].add("output")

    demands: dict[str, dict[str, Any]] = {}
    total_work = 0
    total_out = 0
    for mount, slot in per_mount.items():
        peak_work = int(slot["persistent_work"]) + int(slot["transient_work_max"])
        out_b = int(slot["output_bytes"])
        total_work += peak_work
        total_out += out_b
        demands[mount] = {
            "work_bytes": peak_work,
            "output_bytes": out_b,
            "sample_path": slot["sample_path"],
            "roles": slot["roles"],
        }

    precision: Literal["exact", "extrapolated", "estimated"]
    if precisions == {"exact"}:
        precision = "exact"
    elif "estimated" in precisions:
        precision = "estimated"
    else:
        precision = "extrapolated"

    drives, safety_bytes, sufficient, status = _build_drive_checks(demands)
    required_bytes = total_work + total_out + safety_bytes
    summary = _summarize_estimate(
        drives,
        status,
        action="bulk",
        completed_chapters=done_ch,
        total_chapters=total_ch,
    )
    return StorageEstimate(
        action="bulk",
        precision=precision,
        total_chapters=total_ch,
        completed_chapters=done_ch,
        remaining_chapters=rem_ch,
        work_remaining_bytes=total_work,
        output_bytes=total_out,
        safety_bytes=safety_bytes,
        required_bytes=required_bytes,
        drives=drives,
        sufficient=sufficient,
        status=status,
        summary=summary,
    )


def estimate_prep_prompt_storage(
    chapter_count: int,
    prep_dir: Path,
    *,
    source_bytes: int | None = None,
) -> StorageEstimate:
    """Estimate disk space required for prompt preparation (raw + sliced + sheets)."""
    total_ch = max(1, int(chapter_count))
    if source_bytes is not None and source_bytes > 0:
        per_ch = max(20 * 1024 * 1024, int((source_bytes / float(total_ch)) * 6.3))
    else:
        per_ch = DEFAULT_PREP_BYTES_PER_CHAPTER
    work_bytes = total_ch * per_ch
    mount = drive_mount_for(prep_dir)
    demands = {
        mount: {
            "work_bytes": work_bytes,
            "output_bytes": 0,
            "sample_path": prep_dir,
            "roles": {"prep_cache"},
        }
    }
    drives, safety_bytes, sufficient, status = _build_drive_checks(demands)
    required_bytes = work_bytes + safety_bytes
    summary = _summarize_estimate(
        drives,
        status,
        action="prep_prompt",
        completed_chapters=0,
        total_chapters=total_ch,
    )
    return StorageEstimate(
        action="prep_prompt",
        precision="estimated",
        total_chapters=total_ch,
        completed_chapters=0,
        remaining_chapters=total_ch,
        work_remaining_bytes=work_bytes,
        output_bytes=0,
        safety_bytes=safety_bytes,
        required_bytes=required_bytes,
        drives=drives,
        sufficient=sufficient,
        status=status,
        summary=summary,
    )


def ensure_sufficient_storage(
    estimate: StorageEstimate,
    *,
    stage: str = "preflight",
) -> None:
    """Raise :class:`InsufficientDiskSpaceError` if any affected drive lacks space."""
    if not estimate.sufficient:
        raise InsufficientDiskSpaceError(estimate, stage=stage)
