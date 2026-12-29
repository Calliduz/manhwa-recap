"""Local FastAPI studio server with SSE progress streaming and safe secret handling."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from email.parser import BytesParser
from email.policy import default as email_default_policy
import json
import logging
import os
from pathlib import Path, PurePosixPath
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Literal
from urllib.parse import unquote
import uuid
import wave
import webbrowser

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
import numpy as np
from pydantic import BaseModel, Field

from manhwa_recap.config import (
    CACHE_DIR,
    JOBS_PATH,
    JOBS_PATH_VAR,
    default_output_dir,
    delete_series_profile,
    load_env_keys,
    load_series_profiles,
    mask_secret,
    save_env_keys,
    save_series_profile,
)
from manhwa_recap.director import (
    AI_STUDIO_VOICE_STYLE_PROMPT,
    _extract_json_text,
    build_readable_script,
    chunk_readable_script,
    export_combined_director_prompt,
    export_director_prompt,
    strip_tone_tags,
)
from manhwa_recap.models import BeatSheet, RenderConfig
from manhwa_recap.pipeline import PipelineCancelledError, ProgressEvent, run_pipeline
from manhwa_recap.slicer import slice_chapter
from manhwa_recap.sources import SourceRegistry
from manhwa_recap.storage import (
    InsufficientDiskSpaceError,
    StorageEstimate,
    _estimate_source_bytes,
    ensure_sufficient_storage,
    estimate_bulk_storage,
    estimate_prep_prompt_storage,
    estimate_render_storage,
    scan_work_checkpoints,
)
from manhwa_recap.tts import (
    SAMPLE_RATE,
    decode_audio_stereo_44k,
    estimate_tts_usage,
    list_voices,
)
from manhwa_recap.ui.launcher import (
    ensure_studio_icon,
    is_frozen,
    is_studio_running,
    open_studio_window,
    static_dir,
)
from pydantic import ValidationError

KNOWN_SECRET_KEYS: tuple[str, ...] = (
    "GEMINI_API_KEY",
    "ELEVENLABS_API_KEY",
    "FISH_API_KEY",
)
VALID_TTS_PROVIDERS: frozenset[str] = frozenset({"edge", "elevenlabs", "fish", "kokoro"})
UPLOAD_EXTENSIONS_BY_KIND: dict[str, frozenset[str]] = {
    "audio": frozenset({".mp3", ".wav", ".ogg", ".flac", ".m4a"}),
    "bgm": frozenset({".mp3", ".wav", ".ogg", ".flac", ".m4a"}),
    "script": frozenset({".json"}),
    "pronunciations": frozenset({".json"}),
    "archive": frozenset({".cbz", ".zip"}),
}
ALL_ALLOWED_UPLOAD_EXTS: frozenset[str] = frozenset().union(*UPLOAD_EXTENSIONS_BY_KIND.values())
MAX_UPLOAD_BYTES: int = 512 * 1024 * 1024  # 512 MB

_ENV_KEY_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")
_SAFE_STEM_RE = re.compile(r"[^A-Za-z0-9._-]+")
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_STATIC_DIR: Path = static_dir()
_STATIC_INDEX: Path = _STATIC_DIR / "index.html"
_STATIC_CSS: Path = _STATIC_DIR / "studio.css"
_STATIC_JS: Path = _STATIC_DIR / "studio.js"
_KEEPALIVE_INTERVAL_S = 15.0
_JOB_PERSIST_INTERVAL_S = 2.0
_MAX_PERSISTED_JOBS = 100
_PERSIST_IMMEDIATE_STAGES: frozenset[str] = frozenset(
    {"queued", "starting", "preflight", "resume", "slice", "direct", "audio", "align", "mux", "done", "cancelled", "error"}
)
logger = logging.getLogger(__name__)


class RenderRequest(BaseModel):
    """JSON payload accepted by ``POST /api/render``."""

    source: str = ""
    sources: list[str] | None = None
    label: str | None = None
    source_id: str | None = None
    output: str | None = None
    work_dir: str | None = None
    mode: Literal["recap", "cinematic"] = "recap"
    fast: bool = False
    fps: int = Field(default=24, ge=1, le=60)
    script_path: str | None = None
    audio_path: str | None = None
    bgm_path: str | None = None
    bgm_volume_db: float = Field(default=-21.0, ge=-60.0, le=-12.0)
    voice_speed: float = Field(default=1.0, ge=0.75, le=1.50)
    max_panel_s: float = Field(default=3.0, ge=0.0, le=10.0)
    pronunciations_path: str | None = None
    pronunciations: dict[str, str] | None = None
    tts_provider: Literal["edge", "elevenlabs", "fish", "kokoro"] = "edge"
    tts_voice: str | None = None
    tts_model: str | None = None
    chapter_start: int | None = Field(default=None, ge=1)
    chapter_end: int | None = Field(default=None, ge=1)
    whisper_model: str = "base.en"
    encoder: Literal["auto", "nvenc", "qsv", "x264"] = "auto"
    renderer: Literal["auto", "gl", "cpu"] = "auto"
    device: Literal["auto", "cuda", "directml", "cpu"] = "auto"
    captions: bool = True
    caption_style: Literal["outline", "pill"] = "outline"
    karaoke: bool = True
    fast_inpaint: bool = False
    hq_seg: bool = False
    resume: bool = False
    clean_work: bool = False
    skip_storage_check: bool = False


class SeriesProfileRequest(BaseModel):
    """JSON payload accepted by ``POST /api/profiles``."""

    name: str
    pronunciations: dict[str, str] | None = None
    bgm_path: str | None = None
    bgm_label: str | None = None
    bgm_volume_db: float = Field(default=-21.0, ge=-60.0, le=-12.0)
    voice_speed: float = Field(default=1.0, ge=0.75, le=1.50)
    tts_provider: Literal["edge", "elevenlabs", "fish", "kokoro"] = "edge"
    tts_voice: str | None = None
    tts_model: str | None = None
    mode: Literal["recap", "cinematic"] = "recap"
    fast: bool = False
    encoder: Literal["auto", "nvenc", "qsv", "x264"] = "auto"
    caption_style: Literal["outline", "pill"] = "outline"
    captions: bool = True
    karaoke: bool = True
    clean_work: bool = False
    output_dir: str | None = None
    last_source: str | None = None


class BulkRenderRequest(BaseModel):
    """JSON payload accepted by ``POST /api/render/bulk``."""

    items: list[RenderRequest] | None = None
    base: RenderRequest | None = None
    chapters_per_job: int = Field(default=1, ge=1)
    output_dir: str | None = None


class OpenFolderRequest(BaseModel):
    """JSON payload accepted by ``POST /api/open-folder``."""

    path: str | None = None
    job_id: str | None = None


class PickFolderRequest(BaseModel):
    """JSON payload accepted by ``POST /api/pick-folder``."""

    title: str = "Select Folder"
    initial_dir: str | None = None


class ShutdownRequest(BaseModel):
    """JSON payload accepted by ``POST /api/shutdown``."""

    force: bool = False


class InspectRequest(BaseModel):
    """JSON payload accepted by ``POST /api/inspect``."""

    source: str
    source_id: str | None = None


class PrepPromptRequest(BaseModel):
    """JSON payload accepted by ``POST /api/prep-prompt``."""

    source: str = ""
    sources: list[str] | None = None
    source_id: str | None = None
    chapter_start: int | None = Field(default=None, ge=1)
    chapter_end: int | None = Field(default=None, ge=1)
    chapters_per_prompt: int | None = Field(default=None, ge=1)
    skip_storage_check: bool = False


class SaveScriptRequest(BaseModel):
    """JSON payload accepted by ``POST /api/save-script``."""

    raw_json: str
    pronunciations: dict[str, str] | None = None
    existing_script_path: str | None = None
    mode: Literal["replace", "append"] = "replace"
    vo_chapters_per_chunk: int = Field(default=3, ge=1)


class JoinAudioRequest(BaseModel):
    """JSON payload accepted by ``POST /api/join-audio``."""

    audio_paths: list[str]
    gap_s: float = Field(default=0.10, ge=0.0, le=3.0)


class EstimateScriptRequest(BaseModel):
    """JSON payload accepted by ``POST /api/estimate-script``."""

    script_path: str
    pronunciations: dict[str, str] | None = None


class StorageEstimateRequest(BaseModel):
    """JSON payload accepted by ``POST /api/estimate-storage``."""

    job_id: str | None = None
    render: RenderRequest | None = None
    bulk: BulkRenderRequest | None = None
    prep_prompt: PrepPromptRequest | None = None


@dataclass
class RenderJob:
    """Thread-safe state container for a queued or running pipeline job."""

    job_id: str
    label: str = ""
    source: str = ""
    mode: str = "recap"
    fast: bool = False
    chapter_start: int | None = None
    chapter_end: int | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)
    status: str = "queued"
    stage: str = "queued"
    message: str = "Waiting in queue..."
    current: int = 0
    total: int = 0
    chapter_id: str = ""
    chapter_index: int = 0
    chapter_total: int = 0
    progress: float | None = None
    elapsed_s: float = 0.0
    eta_s: float | None = None
    events: list[dict[str, Any]] = field(default_factory=list)
    output_path: Path | None = None
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    started_at: float = field(default_factory=time.monotonic)
    finished_at: float | None = None
    done: bool = False
    request_config: RenderConfig | None = None

    def push_event(self, payload: dict[str, Any], *, terminal: bool = False) -> None:
        with self.lock:
            self.events.append(payload)
            if "stage" in payload:
                self.stage = str(payload["stage"])
            if "message" in payload:
                self.message = str(payload["message"])
            if "current" in payload:
                self.current = int(payload["current"])
            if "total" in payload:
                self.total = int(payload["total"])
            if "chapter_id" in payload:
                self.chapter_id = str(payload["chapter_id"])
            if "chapter_index" in payload and payload["chapter_index"] is not None:
                self.chapter_index = int(payload["chapter_index"])
            if "chapter_total" in payload and payload["chapter_total"] is not None:
                self.chapter_total = int(payload["chapter_total"])
            if "progress" in payload:
                self.progress = payload["progress"]
            if "elapsed_s" in payload:
                self.elapsed_s = float(payload["elapsed_s"])
            if "eta_s" in payload:
                self.eta_s = payload["eta_s"]
            if payload.get("status"):
                self.status = str(payload["status"])
            if payload.get("output_path"):
                self.output_path = Path(str(payload["output_path"])).resolve()
            if payload.get("error") is not None:
                self.error = payload["error"]
            if terminal:
                self.done = True
                if self.finished_at is None:
                    self.finished_at = time.time()

    def snapshot_from(self, cursor: int) -> tuple[list[dict[str, Any]], bool]:
        with self.lock:
            return list(self.events[cursor:]), self.done

    def summary(self, queue_position: int | None = None) -> dict[str, Any]:
        with self.lock:
            return {
                "job_id": self.job_id,
                "label": self.label or self.job_id,
                "source": self.source,
                "mode": self.mode,
                "fast": self.fast,
                "chapter_start": self.chapter_start,
                "chapter_end": self.chapter_end,
                "status": self.status,
                "stage": self.stage,
                "message": self.message,
                "current": self.current,
                "total": self.total,
                "chapter_id": self.chapter_id,
                "chapter_index": self.chapter_index,
                "chapter_total": self.chapter_total,
                "progress": self.progress,
                "elapsed_s": round(self.elapsed_s, 2),
                "eta_s": self.eta_s,
                "output_path": str(self.output_path) if self.output_path else None,
                "error": self.error,
                "queue_position": queue_position,
                "done": self.done,
                "can_retry": bool(
                    self.done
                    and self.request_config is not None
                    and self.status in {"error", "cancelled"}
                ),
                "created_at": self.created_at,
                "finished_at": self.finished_at,
            }

    def to_persisted(self) -> dict[str, Any]:
        with self.lock:
            return {
                "job_id": self.job_id,
                "label": self.label,
                "source": self.source,
                "mode": self.mode,
                "fast": self.fast,
                "chapter_start": self.chapter_start,
                "chapter_end": self.chapter_end,
                "status": self.status,
                "stage": self.stage,
                "message": self.message,
                "current": self.current,
                "total": self.total,
                "chapter_id": self.chapter_id,
                "chapter_index": self.chapter_index,
                "chapter_total": self.chapter_total,
                "progress": self.progress,
                "elapsed_s": round(self.elapsed_s, 2),
                "eta_s": self.eta_s,
                "output_path": str(self.output_path) if self.output_path else None,
                "error": self.error,
                "created_at": self.created_at,
                "finished_at": self.finished_at,
                "done": self.done,
                "request_config": (
                    self.request_config.model_dump(mode="json")
                    if self.request_config is not None
                    else None
                ),
            }

    @classmethod
    def from_persisted(cls, data: dict[str, Any]) -> RenderJob | None:
        job_id = str(data.get("job_id") or "").strip()
        if not job_id:
            return None
        raw_cfg = data.get("request_config")
        req_cfg: RenderConfig | None = None
        if isinstance(raw_cfg, dict):
            try:
                req_cfg = RenderConfig.model_validate(raw_cfg)
            except Exception:
                req_cfg = None
        raw_out = data.get("output_path")
        out_path = Path(str(raw_out)).resolve() if raw_out else None
        status = str(data.get("status") or "cancelled")
        stage = str(data.get("stage") or status)
        message = str(data.get("message") or "")
        done = bool(data.get("done", False))
        eta_s = data.get("eta_s")
        ch_idx = int(data.get("chapter_index") or 0)
        ch_total = int(data.get("chapter_total") or 0)
        finished_at = data.get("finished_at")

        if not done or status in {"running", "queued"}:
            done = True
            status = "cancelled"
            stage = "interrupted"
            eta_s = None
            if finished_at is None:
                finished_at = time.time()
            if ch_idx > 0 and ch_total > 0:
                message = f"Interrupted at {ch_idx}/{ch_total} when app closed — click Retry to resume."
            else:
                message = "Interrupted when app closed — click Retry to resume."

        job = cls(
            job_id=job_id,
            label=str(data.get("label") or ""),
            source=str(data.get("source") or ""),
            mode=str(data.get("mode") or "recap"),
            fast=bool(data.get("fast", False)),
            chapter_start=data.get("chapter_start"),
            chapter_end=data.get("chapter_end"),
            status=status,
            stage=stage,
            message=message,
            current=int(data.get("current") or 0),
            total=int(data.get("total") or 0),
            chapter_id=str(data.get("chapter_id") or ""),
            chapter_index=ch_idx,
            chapter_total=ch_total,
            progress=data.get("progress"),
            elapsed_s=float(data.get("elapsed_s") or 0.0),
            eta_s=eta_s,
            output_path=out_path,
            error=data.get("error"),
            created_at=float(data.get("created_at") or time.time()),
            finished_at=float(finished_at) if finished_at is not None else None,
            done=done,
            request_config=req_cfg,
        )
        job.events.append(
            {
                "stage": job.stage,
                "message": job.message,
                "current": job.current,
                "total": job.total,
                "chapter_id": job.chapter_id,
                "chapter_index": job.chapter_index,
                "chapter_total": job.chapter_total,
                "progress": job.progress,
                "elapsed_s": round(job.elapsed_s, 2),
                "eta_s": job.eta_s,
                "status": job.status,
                "output_path": str(job.output_path) if job.output_path else None,
                "error": job.error,
            }
        )
        return job


def _resolve_jobs_path() -> Path:
    override = os.environ.get(JOBS_PATH_VAR, "").strip()
    return Path(override).expanduser() if override else JOBS_PATH


def _load_persisted_jobs(path: Path) -> list[RenderJob]:
    if not path.is_file():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    items = raw.get("jobs") if isinstance(raw, dict) else raw
    if not isinstance(items, list):
        return []
    loaded: list[RenderJob] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        job = RenderJob.from_persisted(item)
        if job is not None:
            loaded.append(job)
    return loaded[-_MAX_PERSISTED_JOBS:]


def _write_persisted_jobs(path: Path, payloads: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    content = json.dumps(
        {"version": 1, "jobs": payloads[-_MAX_PERSISTED_JOBS:]},
        indent=2,
        ensure_ascii=False,
    )
    tmp.write_text(content + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _default_job_label(
    source: str,
    chapter_start: int | None = None,
    chapter_end: int | None = None,
    chapter_id: str | None = None,
) -> str:
    src = source.strip()
    name = Path(src).stem if Path(src).suffix else Path(src).name
    if not name:
        name = src[:40] or "Chapter"
    if chapter_id:
        if name and name != chapter_id:
            return f"{name} · {chapter_id}"
        return chapter_id
    if chapter_start is not None or chapter_end is not None:
        s = chapter_start or 1
        e = chapter_end or s
        if s == e:
            return f"{name} · Ch {s}"
        return f"{name} · Ch {s}–{e}"
    return name


def _unique_output_path(base_dir: Path, stem: str, used_paths: set[Path]) -> Path:
    safe_stem = _SAFE_STEM_RE.sub("_", stem.strip()).strip("._-") or "chapter"
    candidate = (base_dir / f"{safe_stem}.mp4").resolve()
    counter = 2
    while candidate in used_paths:
        candidate = (base_dir / f"{safe_stem}_{counter}.mp4").resolve()
        counter += 1
    used_paths.add(candidate)
    return candidate


def _upload_root() -> Path:
    override = os.environ.get("MANHWA_RECAP_UPLOAD_DIR", "").strip()
    root = Path(override).expanduser() if override else (CACHE_DIR / "uploads")
    root.mkdir(parents=True, exist_ok=True)
    return root.resolve()


_PROTECTED_OUTPUT_EXTS: frozenset[str] = frozenset({".mp4", ".srt"})


def _prep_root() -> Path:
    override = os.environ.get("MANHWA_RECAP_PREP_DIR", "").strip()
    root = Path(override).expanduser() if override else (CACHE_DIR / "prep_prompts")
    root.mkdir(parents=True, exist_ok=True)
    return root.resolve()


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        try:
            return path.stat().st_size
        except OSError:
            return 0
    total = 0
    stack = [path]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                        elif entry.is_file(follow_symlinks=False):
                            total += entry.stat(follow_symlinks=False).st_size
                    except OSError:
                        continue
        except OSError:
            continue
    return total


def _protected_cache_paths() -> set[Path]:
    protected: set[Path] = set()
    for profile in load_series_profiles(None).values():
        bgm = str(profile.get("bgm_path") or "").strip()
        if bgm:
            try:
                protected.add(Path(bgm).expanduser().resolve())
            except OSError:
                continue
    return protected


def _scan_cache_entries() -> tuple[list[tuple[Path, int]], int]:
    upload_dir = _upload_root()
    prep_dir = _prep_root()
    protected_paths = _protected_cache_paths()

    roots: list[tuple[Path, bool]] = [(upload_dir, True)]
    if prep_dir != upload_dir:
        roots.append((prep_dir, False))

    entries: list[tuple[Path, int]] = []
    preserved_outputs = 0
    for root, protect_outputs in roots:
        if not root.is_dir():
            continue
        for child in root.iterdir():
            resolved = child.resolve()
            if protect_outputs and child.is_file() and child.suffix.lower() in _PROTECTED_OUTPUT_EXTS:
                preserved_outputs += 1
                continue
            if resolved in protected_paths:
                continue
            entries.append((child, _dir_size_bytes(child)))
    return entries, preserved_outputs


def _parse_beat_sheets_payload(parsed: Any) -> list[BeatSheet]:
    if isinstance(parsed, dict):
        return [BeatSheet.model_validate(parsed)]
    if isinstance(parsed, list) and parsed:
        return [BeatSheet.model_validate(item) for item in parsed]
    raise ValueError("JSON must be a BeatSheet object or a non-empty array of BeatSheet objects.")


def _merge_beat_sheets(
    existing: list[BeatSheet],
    incoming: list[BeatSheet],
) -> tuple[list[BeatSheet], int, int]:
    """Merge incoming BeatSheets into existing ones, replacing duplicates by chapter_id."""
    merged = list(existing)
    index_by_key: dict[str, int] = {
        s.chapter_id.strip().lower(): idx for idx, s in enumerate(merged)
    }
    added = 0
    replaced = 0
    for sheet in incoming:
        key = sheet.chapter_id.strip().lower()
        if key in index_by_key:
            merged[index_by_key[key]] = sheet
            replaced += 1
        else:
            index_by_key[key] = len(merged)
            merged.append(sheet)
            added += 1
    return merged, added, replaced


def _clean_pronunciations(raw: dict[str, str] | None) -> dict[str, str] | None:
    if not raw:
        return None
    cleaned = {
        str(k).strip(): str(v).strip()
        for k, v in raw.items()
        if str(k).strip() and str(v).strip()
    }
    return cleaned or None


def _masked_settings_payload() -> dict[str, dict[str, Any]]:
    stored = load_env_keys(None)
    keys: list[str] = list(KNOWN_SECRET_KEYS)
    for k in sorted(stored.keys()):
        if k not in keys and _ENV_KEY_NAME_RE.match(k):
            keys.append(k)
    return {
        k: {
            "configured": bool(stored.get(k, "").strip()),
            "masked": mask_secret(stored.get(k, "")),
        }
        for k in keys
    }


def _validate_upload_filename(raw_name: str, kind: str) -> tuple[str, str]:
    """Validate filename against traversal attacks and extension allowlists."""
    decoded = unquote(raw_name or "").strip()
    if not decoded:
        raise HTTPException(status_code=400, detail="Missing upload filename.")
    if "\x00" in decoded:
        raise HTTPException(status_code=400, detail="Invalid filename.")
    if "/" in decoded or "\\" in decoded or ".." in decoded or _WINDOWS_DRIVE_RE.match(decoded):
        raise HTTPException(status_code=400, detail="Path traversal is not allowed in filename.")

    base = PurePosixPath(decoded).name
    if not base or base in {".", ".."}:
        raise HTTPException(status_code=400, detail="Invalid upload filename.")

    ext = Path(base).suffix.lower()
    allowed = (
        ALL_ALLOWED_UPLOAD_EXTS
        if kind == "any"
        else UPLOAD_EXTENSIONS_BY_KIND.get(kind, frozenset())
    )
    if not allowed:
        raise HTTPException(status_code=400, detail=f"Unsupported upload category: {kind!r}.")
    if ext not in allowed:
        opts = ", ".join(sorted(allowed))
        raise HTTPException(
            status_code=400,
            detail=f"Disallowed file extension {ext or '(none)'!r} for {kind}. Allowed: {opts}.",
        )

    stem = _SAFE_STEM_RE.sub("_", Path(base).stem).strip("._-") or "upload"
    return f"{stem[:80]}{ext}", ext


def _extract_upload_payload(
    content_type: str,
    raw_body: bytes,
    query_filename: str | None,
    header_filename: str | None,
    query_kind: str,
) -> tuple[str, bytes, str]:
    """Parse multipart/form-data via stdlib email parser or fall back to raw binary body."""
    ct_lower = (content_type or "").lower()
    if ct_lower.startswith("multipart/form-data"):
        msg_bytes = (
            f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1")
            + raw_body
        )
        msg = BytesParser(policy=email_default_policy).parsebytes(msg_bytes)
        if not msg.is_multipart():
            raise HTTPException(status_code=400, detail="Malformed multipart upload payload.")

        filename: str | None = None
        data: bytes | None = None
        kind = query_kind
        for part in msg.iter_parts():
            field_name = part.get_param("name", header="content-disposition")
            part_filename = part.get_filename()
            payload = part.get_payload(decode=True)
            if payload is None:
                continue
            if field_name == "kind" and not part_filename:
                val = payload.decode("utf-8", errors="ignore").strip().lower()
                if val:
                    kind = val
            elif part_filename is not None and data is None:
                filename = part_filename
                data = payload

        if data is None or filename is None:
            raise HTTPException(status_code=400, detail="No file part found in multipart upload.")
        return filename, data, kind

    filename = (query_filename or header_filename or "").strip()
    if not filename:
        raise HTTPException(
            status_code=400,
            detail="Provide a filename via ?filename= or X-Filename header for raw uploads.",
        )
    return filename, raw_body, query_kind


def _validate_open_path(raw_path: str) -> Path:
    cleaned = raw_path.strip()
    if not cleaned or "\x00" in cleaned:
        raise HTTPException(status_code=400, detail="Invalid folder path.")
    normalized = cleaned.replace("\\", "/")
    if ".." in normalized.split("/"):
        raise HTTPException(status_code=400, detail="Path traversal is not allowed.")

    target = Path(cleaned).expanduser()
    resolved = target.resolve()
    if not resolved.exists():
        raise HTTPException(status_code=404, detail=f"Path does not exist: {resolved}")
    return resolved.parent if resolved.is_file() else resolved


_UPLOAD_UUID_PREFIX_RE = re.compile(r"^[0-9a-f]{12}_", re.IGNORECASE)


def _clean_upload_stem(stem: str) -> str:
    cleaned = _UPLOAD_UUID_PREFIX_RE.sub("", (stem or "").strip())
    return _SAFE_STEM_RE.sub("_", cleaned).strip("._-") or "chapter"


def run_folder_picker_dialog(title: str = "Select Folder", initial_dir: str = "") -> str | None:
    """Display the native OS folder chooser dialog in the current process."""
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    kwargs: dict[str, str] = {"title": title or "Select Folder"}
    if initial_dir:
        kwargs["initialdir"] = initial_dir
    chosen = filedialog.askdirectory(**kwargs)
    root.destroy()
    return chosen or None


def _pick_folder_native(title: str = "Select Folder", initial_dir: str | None = None) -> str | None:
    """Open a native OS folder dialog in a clean subprocess so Tk never touches worker threads."""
    init = ""
    if initial_dir:
        cand = Path(initial_dir).expanduser()
        if cand.is_file():
            cand = cand.parent
        if cand.is_dir():
            init = str(cand.resolve())
    label = title or "Select Folder"
    if is_frozen():
        cmd = [sys.executable, "--pick-folder", label, init]
    else:
        script = (
            "import sys; "
            "from manhwa_recap.ui.server import run_folder_picker_dialog; "
            "p = run_folder_picker_dialog(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else ''); "
            "print(p) if p else None"
        )
        cmd = [sys.executable, "-c", script, label, init]
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=120,
        shell=False,
        creationflags=flags,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or "Folder picker failed.")
    chosen = proc.stdout.strip()
    return chosen or None


def _schedule_server_shutdown(delay_s: float = 0.25) -> None:
    """Exit the local studio server cleanly shortly after the HTTP response flushes."""
    timer = threading.Timer(delay_s, lambda: os._exit(0))
    timer.daemon = True
    timer.start()


def _open_directory(folder: Path) -> None:
    """Open ``folder`` in the native OS file manager without invoking a shell."""
    if sys.platform == "win32":
        os.startfile(str(folder))  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(folder)], shell=False)
    else:
        subprocess.Popen(["xdg-open", str(folder)], shell=False)


def _compute_eta_s(event: ProgressEvent, elapsed_s: float) -> float | None:
    if event.eta_s is not None:
        return round(max(0.0, float(event.eta_s)), 1)
    if event.progress is not None:
        if event.progress >= 1.0:
            return 0.0
        if event.progress >= 0.04 and elapsed_s >= 2.0:
            return round(elapsed_s * (1.0 - event.progress) / event.progress, 1)
        return None
    if event.total > 0 and event.current >= event.total:
        return 0.0
    if event.total > 0 and event.current > 0 and elapsed_s > 0.0:
        return round(elapsed_s * (event.total - event.current) / float(event.current), 1)
    return None


def _event_to_payload(
    event: ProgressEvent,
    *,
    status: str,
    elapsed_fallback: float,
    output_path: str | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    elapsed = round(event.elapsed_s if event.elapsed_s > 0 else elapsed_fallback, 2)
    return {
        "stage": event.stage,
        "message": event.message,
        "current": int(event.current),
        "total": int(event.total),
        "chapter_id": event.chapter_id,
        "chapter_index": int(event.chapter_index),
        "chapter_total": int(event.chapter_total),
        "progress": event.progress,
        "elapsed_s": elapsed,
        "eta_s": _compute_eta_s(event, elapsed),
        "status": status,
        "output_path": output_path,
        "error": error,
    }


def create_app() -> FastAPI:
    """Create and configure the local Manhwa Recap Studio FastAPI application."""
    app = FastAPI(title="Manhwa Recap Studio", version="0.1.0")
    jobs_path = _resolve_jobs_path()
    jobs: dict[str, RenderJob] = {}
    job_order: list[str] = []
    job_queue: queue.Queue[tuple[RenderJob, RenderConfig]] = queue.Queue()
    jobs_lock = threading.Lock()
    persist_lock = threading.Lock()
    last_persist_t = [0.0]
    worker_state: dict[str, threading.Thread | None] = {"thread": None}

    for persisted_job in _load_persisted_jobs(jobs_path):
        if persisted_job.job_id not in jobs:
            jobs[persisted_job.job_id] = persisted_job
            job_order.append(persisted_job.job_id)

    def _persist_jobs(*, force: bool = False) -> None:
        now = time.monotonic()
        with persist_lock:
            if not force and (now - last_persist_t[0]) < _JOB_PERSIST_INTERVAL_S:
                return
            with jobs_lock:
                ordered = [jobs[jid] for jid in job_order if jid in jobs]
            payloads = [j.to_persisted() for j in ordered[-_MAX_PERSISTED_JOBS:]]
            try:
                _write_persisted_jobs(jobs_path, payloads)
                last_persist_t[0] = now
            except OSError as exc:
                logger.warning("Failed to persist job history to %s: %s", jobs_path, exc)

    def _get_job(job_id: str) -> RenderJob:
        with jobs_lock:
            job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Unknown render job: {job_id}")
        return job

    def _execute_job(job: RenderJob, cfg: RenderConfig) -> None:
        with job.lock:
            if job.done or job.cancel_event.is_set():
                if not job.done:
                    job.status = "cancelled"
                    job.done = True
                    job.finished_at = time.time()
                    job.events.append(
                        {
                            "stage": "cancelled",
                            "message": "Cancelled before start.",
                            "current": 0,
                            "total": 0,
                            "chapter_id": "",
                            "elapsed_s": 0.0,
                            "eta_s": None,
                            "status": "cancelled",
                            "output_path": None,
                            "error": None,
                        }
                    )
                return
            job.started_at = time.monotonic()
            job.status = "running"

        job.push_event(
            {
                "stage": "starting",
                "message": "Preparing pipeline...",
                "current": 0,
                "total": 0,
                "chapter_id": "",
                "elapsed_s": 0.0,
                "eta_s": None,
                "status": "running",
                "output_path": None,
                "error": None,
            }
        )
        _persist_jobs(force=True)

        def _on_progress(event: ProgressEvent) -> None:
            elapsed = time.monotonic() - job.started_at
            job.push_event(
                _event_to_payload(event, status="running", elapsed_fallback=elapsed)
            )
            _persist_jobs(force=event.stage in _PERSIST_IMMEDIATE_STAGES)

        try:
            out_path = run_pipeline(
                cfg,
                progress_cb=_on_progress,
                cancel_event=job.cancel_event,
            )
            elapsed = round(time.monotonic() - job.started_at, 2)
            with job.lock:
                job.output_path = Path(out_path).resolve()
                resolved_str = str(job.output_path)
            job.push_event(
                {
                    "stage": "done",
                    "message": f"Render complete: {Path(resolved_str).name}",
                    "current": 1,
                    "total": 1,
                    "chapter_id": "",
                    "chapter_index": 0,
                    "chapter_total": 0,
                    "progress": 1.0,
                    "elapsed_s": elapsed,
                    "eta_s": 0.0,
                    "status": "done",
                    "output_path": resolved_str,
                    "error": None,
                },
                terminal=True,
            )
            _persist_jobs(force=True)
        except PipelineCancelledError as exc:
            elapsed = round(time.monotonic() - job.started_at, 2)
            job.push_event(
                {
                    "stage": "cancelled",
                    "message": str(exc) or "Render cancelled by user.",
                    "current": 0,
                    "total": 0,
                    "chapter_id": "",
                    "chapter_index": 0,
                    "chapter_total": 0,
                    "progress": None,
                    "elapsed_s": elapsed,
                    "eta_s": None,
                    "status": "cancelled",
                    "output_path": None,
                    "error": None,
                },
                terminal=True,
            )
            _persist_jobs(force=True)
        except Exception as exc:
            elapsed = round(time.monotonic() - job.started_at, 2)
            err_msg = str(exc) or type(exc).__name__
            job.push_event(
                {
                    "stage": "error",
                    "message": err_msg,
                    "current": 0,
                    "total": 0,
                    "chapter_id": "",
                    "chapter_index": 0,
                    "chapter_total": 0,
                    "progress": None,
                    "elapsed_s": elapsed,
                    "eta_s": None,
                    "status": "error",
                    "output_path": None,
                    "error": err_msg,
                },
                terminal=True,
            )
            _persist_jobs(force=True)

    def _queue_worker() -> None:
        while True:
            job, cfg = job_queue.get()
            try:
                _execute_job(job, cfg)
            finally:
                job_queue.task_done()

    def _ensure_worker_locked() -> None:
        thread = worker_state["thread"]
        if thread is None or not thread.is_alive():
            thread = threading.Thread(
                target=_queue_worker,
                name="manhwa-render-worker",
                daemon=True,
            )
            worker_state["thread"] = thread
            thread.start()

    def _build_render_config(
        req: RenderRequest,
        job_id: str,
        *,
        output_override: str | None = None,
    ) -> RenderConfig:
        source_list = [s.strip() for s in (req.sources or []) if s and s.strip()]
        is_combined_batch = len(source_list) >= 2
        source_id = req.source_id or None
        resolved_output = output_override or req.output or None

        if is_combined_batch:
            batch_dir = (_upload_root() / f"batch_{job_id}").resolve()
            batch_dir.mkdir(parents=True, exist_ok=True)
            for idx, src_item in enumerate(source_list, start=1):
                src_p = Path(src_item).expanduser().resolve()
                if not src_p.is_file():
                    raise HTTPException(status_code=400, detail=f"Archive file not found: {src_item}")
                safe_name = _SAFE_STEM_RE.sub("_", src_p.stem).strip("._-") or f"chapter_{idx}"
                dest = batch_dir / f"{idx:03d}_{safe_name}{src_p.suffix.lower()}"
                try:
                    os.link(src_p, dest)
                except OSError:
                    shutil.copy2(src_p, dest)
            source = str(batch_dir)
            source_id = "archive"
            if not resolved_output:
                raw_lbl = (req.label or "").strip() or f"combined_{len(source_list)}ch_{job_id}"
                safe_lbl = _SAFE_STEM_RE.sub("_", raw_lbl).strip("._-") or f"combined_{job_id}"
                resolved_output = str((default_output_dir() / f"{safe_lbl}_9x16.mp4").resolve())
        elif len(source_list) == 1:
            source = source_list[0]
        else:
            source = (req.source or "").strip()

        if not source:
            raise HTTPException(status_code=400, detail="Source path or URI is required.")

        if resolved_output:
            try:
                out_p = Path(resolved_output).expanduser().resolve()
                if out_p.is_dir() or out_p.suffix == "":
                    if is_combined_batch:
                        raw_lbl = (req.label or "").strip() or f"combined_{len(source_list)}ch_{job_id}"
                        clean_stem = _SAFE_STEM_RE.sub("_", raw_lbl).strip("._-") or f"combined_{job_id}"
                    else:
                        clean_stem = ""
                        try:
                            src_p = Path(source).expanduser().resolve()
                            if src_p.exists():
                                upload_root = _upload_root()
                                stem_raw = (src_p.stem if src_p.is_file() else src_p.name) or "chapter"
                                in_uploads = (
                                    src_p.parent == upload_root or upload_root in src_p.parents
                                )
                                clean_stem = _clean_upload_stem(stem_raw) if in_uploads else stem_raw
                        except OSError:
                            clean_stem = ""
                        if not clean_stem:
                            raw_lbl = (req.label or "").strip()
                            clean_stem = _SAFE_STEM_RE.sub("_", raw_lbl).strip("._-") or "chapter"
                    resolved_output = str((out_p / f"{clean_stem}_9x16.mp4").resolve())
            except OSError:
                pass
        else:
            try:
                src_p = Path(source).expanduser().resolve()
                upload_root = _upload_root()
                if src_p.exists() and (src_p.parent == upload_root or upload_root in src_p.parents):
                    stem_raw = src_p.stem if src_p.is_file() else src_p.name
                    clean_stem = _clean_upload_stem(stem_raw)
                    resolved_output = str((default_output_dir() / f"{clean_stem}_9x16.mp4").resolve())
            except OSError:
                pass

        pron_path = req.pronunciations_path
        if req.pronunciations:
            cleaned = {
                str(k).strip(): str(v).strip()
                for k, v in req.pronunciations.items()
                if str(k).strip() and str(v).strip()
            }
            if cleaned:
                pron_file = _upload_root() / f"pron_{job_id}.json"
                pron_file.write_text(json.dumps(cleaned, indent=2, ensure_ascii=False), encoding="utf-8")
                pron_path = str(pron_file)

        return RenderConfig(
            source=source,
            source_id=source_id,
            output=resolved_output,
            work_dir=req.work_dir or None,
            mode=req.mode,
            fast=req.fast,
            fps=req.fps,
            script_path=req.script_path or None,
            audio_path=req.audio_path or None,
            bgm_path=req.bgm_path or None,
            bgm_volume_db=req.bgm_volume_db,
            voice_speed=req.voice_speed,
            max_panel_s=req.max_panel_s,
            pronunciations_path=pron_path or None,
            tts_provider=req.tts_provider,
            tts_voice=req.tts_voice or None,
            tts_model=req.tts_model or None,
            chapter_start=req.chapter_start,
            chapter_end=req.chapter_end,
            whisper_model=req.whisper_model,
            encoder=req.encoder,
            renderer=req.renderer,
            device=req.device,
            captions=req.captions,
            caption_style=req.caption_style,
            karaoke=req.karaoke,
            fast_inpaint=req.fast_inpaint,
            hq_seg=req.hq_seg,
            resume=req.resume,
            clean_work=req.clean_work,
            skip_storage_check=req.skip_storage_check,
        )

    def _reclaimable_cache_bytes() -> int:
        entries, _ = _scan_cache_entries()
        return int(sum(size for _, size in entries))

    def _storage_error_response(exc: InsufficientDiskSpaceError) -> JSONResponse:
        payload = exc.to_dict()
        payload["reclaimable_cache_bytes"] = _reclaimable_cache_bytes()
        return JSONResponse(
            status_code=507,
            content={
                "detail": str(exc),
                "code": "insufficient_storage",
                "storage": payload,
            },
        )

    def _count_source_chapters(
        src_uri: str,
        source_id: str | None,
        chapter_start: int | None,
        chapter_end: int | None,
        *,
        strict: bool = False,
    ) -> tuple[int, str | None]:
        try:
            registry = SourceRegistry()
            registry.load_plugins()
            resolved = registry.resolve(src_uri, source_id=source_id or None)
            chapters = resolved.list_chapters(src_uri)
        except Exception:
            if strict:
                raise
            return 1, None
        if not chapters:
            return 0 if strict else 1, None
        start_idx = max(1, int(chapter_start or 1)) - 1
        end_idx = min(len(chapters), int(chapter_end or len(chapters)))
        sliced = chapters[start_idx:end_idx]
        if not sliced:
            return 0 if strict else 1, chapters[0].id
        return len(sliced), sliced[0].id

    def _preview_output_and_work(
        req: RenderRequest,
        *,
        source_hint: str,
        is_combined_batch: bool,
        batch_len: int,
        first_chapter_id: str | None,
        output_dir_override: str | None = None,
    ) -> tuple[Path, Path]:
        resolved_output = req.output or None
        if not resolved_output and output_dir_override:
            resolved_output = output_dir_override

        upload_root = _upload_root()
        if is_combined_batch:
            raw_lbl = (req.label or "").strip() or f"combined_{batch_len}ch"
            safe_lbl = _SAFE_STEM_RE.sub("_", raw_lbl).strip("._-") or "combined"
            if resolved_output:
                out_p = Path(resolved_output).expanduser().resolve()
                if out_p.is_dir() or out_p.suffix == "":
                    out_path = (out_p / f"{safe_lbl}_9x16.mp4").resolve()
                else:
                    out_path = out_p
            else:
                out_path = (default_output_dir() / f"{safe_lbl}_9x16.mp4").resolve()
        elif resolved_output:
            out_p = Path(resolved_output).expanduser().resolve()
            if out_p.is_dir() or out_p.suffix == "":
                clean_stem = ""
                try:
                    src_p = Path(source_hint).expanduser().resolve()
                    if src_p.exists():
                        stem_raw = (src_p.stem if src_p.is_file() else src_p.name) or "chapter"
                        in_uploads = (
                            src_p.parent == upload_root or upload_root in src_p.parents
                        )
                        clean_stem = _clean_upload_stem(stem_raw) if in_uploads else stem_raw
                except OSError:
                    clean_stem = ""
                if not clean_stem:
                    raw_lbl = (req.label or "").strip()
                    clean_stem = (
                        _SAFE_STEM_RE.sub("_", raw_lbl).strip("._-")
                        or first_chapter_id
                        or "chapter"
                    )
                out_path = (out_p / f"{clean_stem}_9x16.mp4").resolve()
            else:
                out_path = out_p
        else:
            out_path = (default_output_dir() / "chapter_9x16.mp4").resolve()
            if source_hint:
                try:
                    src_p = Path(source_hint).expanduser().resolve()
                    if src_p.exists():
                        stem_raw = (src_p.stem if src_p.is_file() else src_p.name) or "chapter"
                        in_uploads = (
                            src_p.parent == upload_root or upload_root in src_p.parents
                        )
                        if in_uploads:
                            clean_stem = _clean_upload_stem(stem_raw)
                            out_path = (default_output_dir() / f"{clean_stem}_9x16.mp4").resolve()
                        else:
                            out_path = (src_p.parent / f"{stem_raw}_9x16.mp4").resolve()
                except OSError:
                    pass

        work_dir = (
            Path(req.work_dir).expanduser().resolve()
            if req.work_dir
            else (out_path.parent / f".{out_path.stem}_work")
        )
        return out_path, work_dir

    def _estimate_single_render_request(
        req: RenderRequest,
        *,
        output_dir_override: str | None = None,
    ) -> StorageEstimate:
        source_list = [s.strip() for s in (req.sources or []) if s and s.strip()]
        is_combined_batch = len(source_list) >= 2
        if is_combined_batch:
            chapter_count = len(source_list)
            first_ch_id = None
            source_hint = source_list[0]
            source_bytes = _estimate_source_bytes(None, source_list)
        else:
            source_hint = source_list[0] if len(source_list) == 1 else (req.source or "").strip()
            if source_hint:
                chapter_count, first_ch_id = _count_source_chapters(
                    source_hint,
                    req.source_id,
                    req.chapter_start,
                    req.chapter_end,
                    strict=False,
                )
            else:
                chapter_count, first_ch_id = 1, None
            source_bytes = _estimate_source_bytes(source_hint)

        out_path, work_dir = _preview_output_and_work(
            req,
            source_hint=source_hint,
            is_combined_batch=is_combined_batch,
            batch_len=len(source_list),
            first_chapter_id=first_ch_id,
            output_dir_override=output_dir_override,
        )
        mem_cfg = RenderConfig(
            source=source_hint or "pending",
            source_id="archive" if is_combined_batch else (req.source_id or None),
            output=str(out_path),
            work_dir=str(work_dir),
            mode=req.mode,
            fast=req.fast,
            fps=req.fps,
            script_path=req.script_path or None,
            audio_path=req.audio_path or None,
            bgm_path=req.bgm_path or None,
            bgm_volume_db=req.bgm_volume_db,
            voice_speed=req.voice_speed,
            max_panel_s=req.max_panel_s,
            tts_provider=req.tts_provider,
            tts_voice=req.tts_voice or None,
            tts_model=req.tts_model or None,
            chapter_start=req.chapter_start,
            chapter_end=req.chapter_end,
            whisper_model=req.whisper_model,
            encoder=req.encoder,
            renderer=req.renderer,
            device=req.device,
            captions=req.captions,
            caption_style=req.caption_style,
            karaoke=req.karaoke,
            fast_inpaint=req.fast_inpaint,
            hq_seg=req.hq_seg,
            resume=req.resume,
            clean_work=req.clean_work,
            skip_storage_check=req.skip_storage_check,
        )
        done_ch, seg_bytes, dur_s = (
            scan_work_checkpoints(work_dir) if req.resume else (0, 0, 0.0)
        )
        return estimate_render_storage(
            mem_cfg,
            chapter_count=max(1, chapter_count),
            output_path=out_path,
            work_dir=work_dir,
            completed_chapters=done_ch,
            completed_segment_bytes=seg_bytes,
            completed_duration_s=dur_s,
            source_bytes=source_bytes,
        )

    def _estimate_config_storage(cfg: RenderConfig) -> StorageEstimate:
        chapter_count, first_ch_id = _count_source_chapters(
            cfg.source,
            cfg.source_id,
            cfg.chapter_start,
            cfg.chapter_end,
            strict=False,
        )
        if cfg.output:
            out_p = Path(cfg.output).expanduser().resolve()
            if out_p.is_dir() or out_p.suffix == "":
                src_p = Path(cfg.source).expanduser()
                stem = (src_p.stem if src_p.is_file() else src_p.name) if src_p.exists() else (first_ch_id or "chapter")
                out_path = (out_p / f"{stem}_9x16.mp4").resolve()
            else:
                out_path = out_p
        else:
            src_p = Path(cfg.source).expanduser()
            stem = (src_p.stem if src_p.is_file() else src_p.name) if src_p.exists() else (first_ch_id or "chapter")
            out_path = (default_output_dir() / f"{stem}_9x16.mp4").resolve()

        work_dir = (
            Path(cfg.work_dir).expanduser().resolve()
            if cfg.work_dir
            else (out_path.parent / f".{out_path.stem}_work")
        )
        done_ch, seg_bytes, dur_s = (
            scan_work_checkpoints(work_dir) if cfg.resume else (0, 0, 0.0)
        )
        return estimate_render_storage(
            cfg,
            chapter_count=max(1, chapter_count),
            output_path=out_path,
            work_dir=work_dir,
            completed_chapters=done_ch,
            completed_segment_bytes=seg_bytes,
            completed_duration_s=dur_s,
            source_bytes=_estimate_source_bytes(cfg.source),
        )

    def _estimate_request_storage(
        *,
        job_id: str | None = None,
        render: RenderRequest | None = None,
        bulk: BulkRenderRequest | None = None,
        prep: PrepPromptRequest | None = None,
    ) -> StorageEstimate:
        if job_id is not None:
            job = _get_job(job_id)
            with job.lock:
                base_cfg = job.request_config
            if base_cfg is None:
                raise HTTPException(
                    status_code=400,
                    detail="Job configuration is unavailable for storage estimation.",
                )
            retry_cfg = base_cfg.model_copy(update={"resume": True})
            return _estimate_config_storage(retry_cfg)

        if render is not None:
            return _estimate_single_render_request(render)

        if bulk is not None:
            job_ests: list[tuple[StorageEstimate, bool]] = []
            if bulk.items:
                for item in bulk.items:
                    est = _estimate_single_render_request(item, output_dir_override=bulk.output_dir)
                    job_ests.append((est, bool(item.clean_work)))
                return estimate_bulk_storage(job_ests)
            if bulk.base is not None:
                base = bulk.base
                src_uri = (base.source or "").strip()
                if not src_uri:
                    raise HTTPException(status_code=400, detail="Source path or URI is required.")
                total_ch, _ = _count_source_chapters(
                    src_uri,
                    base.source_id,
                    base.chapter_start,
                    base.chapter_end,
                    strict=False,
                )
                range_start = max(1, int(base.chapter_start or 1))
                range_end = range_start + max(1, total_ch) - 1
                step = max(1, int(bulk.chapters_per_job))
                for chunk_start in range(range_start, range_end + 1, step):
                    chunk_end = min(range_end, chunk_start + step - 1)
                    chunk_req = base.model_copy(
                        update={
                            "chapter_start": chunk_start,
                            "chapter_end": chunk_end,
                            "label": f"ch{chunk_start}-{chunk_end}",
                        }
                    )
                    est = _estimate_single_render_request(
                        chunk_req, output_dir_override=bulk.output_dir
                    )
                    job_ests.append((est, bool(base.clean_work)))
                return estimate_bulk_storage(job_ests)
            raise HTTPException(status_code=400, detail="Provide either 'items' or 'base' for bulk estimate.")

        if prep is not None:
            source_list = [s.strip() for s in (prep.sources or []) if s and s.strip()]
            if not source_list and (prep.source or "").strip():
                source_list = [prep.source.strip()]
            if not source_list:
                raise HTTPException(status_code=400, detail="Source path or URI is required.")
            is_single = len(source_list) == 1
            total_ch = 0
            for src_uri in source_list:
                cnt, _ = _count_source_chapters(
                    src_uri,
                    prep.source_id,
                    prep.chapter_start if is_single else None,
                    prep.chapter_end if is_single else None,
                    strict=False,
                )
                total_ch += max(1, cnt)
            src_bytes = _estimate_source_bytes(None, source_list)
            return estimate_prep_prompt_storage(
                max(1, total_ch), _prep_root(), source_bytes=src_bytes
            )

        raise HTTPException(
            status_code=400,
            detail="Provide one of 'job_id', 'render', 'bulk', or 'prep_prompt'.",
        )

    def _enqueue_config(
        cfg: RenderConfig,
        *,
        label: str,
    ) -> tuple[RenderJob, int]:
        job_id = uuid.uuid4().hex[:12]
        job = RenderJob(
            job_id=job_id,
            label=label,
            source=cfg.source,
            mode=cfg.mode,
            fast=cfg.fast,
            chapter_start=cfg.chapter_start,
            chapter_end=cfg.chapter_end,
            request_config=cfg,
        )
        with jobs_lock:
            jobs[job_id] = job
            job_order.append(job_id)
            queued_pos = sum(
                1 for jid in job_order if jobs[jid].status == "queued" and not jobs[jid].done
            )
            job.push_event(
                {
                    "stage": "queued",
                    "message": f"Queued (#{queued_pos}) — waiting for turn...",
                    "current": 0,
                    "total": 0,
                    "chapter_id": "",
                    "elapsed_s": 0.0,
                    "eta_s": None,
                    "status": "queued",
                    "output_path": None,
                    "error": None,
                }
            )
            _ensure_worker_locked()
            job_queue.put((job, cfg))
        _persist_jobs(force=True)
        return job, queued_pos

    def _enqueue_single(
        req: RenderRequest,
        *,
        label_override: str | None = None,
        output_override: str | None = None,
    ) -> tuple[RenderJob, int]:
        job_id = uuid.uuid4().hex[:12]
        cfg = _build_render_config(req, job_id, output_override=output_override)
        label = (
            (label_override or req.label or "").strip()
            or _default_job_label(cfg.source, cfg.chapter_start, cfg.chapter_end)
        )
        return _enqueue_config(cfg, label=label)

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        if not _STATIC_INDEX.is_file():
            raise HTTPException(status_code=500, detail="Studio UI asset is missing.")
        return HTMLResponse(
            content=_STATIC_INDEX.read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/static/studio.css")
    def studio_css() -> FileResponse:
        if not _STATIC_CSS.is_file():
            raise HTTPException(status_code=404, detail="studio.css not found.")
        return FileResponse(
            path=str(_STATIC_CSS),
            media_type="text/css; charset=utf-8",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/static/studio.js")
    def studio_js() -> FileResponse:
        if not _STATIC_JS.is_file():
            raise HTTPException(status_code=404, detail="studio.js not found.")
        return FileResponse(
            path=str(_STATIC_JS),
            media_type="application/javascript; charset=utf-8",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/favicon.ico")
    def favicon() -> FileResponse:
        try:
            ico = ensure_studio_icon()
        except Exception as exc:
            raise HTTPException(status_code=404, detail=f"Icon unavailable: {exc}") from exc
        if not ico.is_file():
            raise HTTPException(status_code=404, detail="Icon not found.")
        return FileResponse(path=str(ico), media_type="image/x-icon")

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {
            "status": "ok",
            "app": "manhwa-recap-studio",
            "default_output_dir": str(default_output_dir()),
        }

    @app.get("/api/sources")
    def get_sources() -> dict[str, list[dict[str, str]]]:
        registry = SourceRegistry()
        registry.load_plugins()
        return {
            "sources": [{"id": s.id, "label": s.label} for s in registry.list_sources()]
        }

    @app.get("/api/voices/{provider}")
    def get_voices(provider: str) -> dict[str, Any]:
        prov = provider.strip().lower()
        if prov not in VALID_TTS_PROVIDERS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported TTS provider: {provider!r}.",
            )
        try:
            voices = list_voices(prov)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Failed to list voices: {exc}") from exc
        return {"provider": prov, "voices": voices}

    @app.get("/api/settings")
    def get_settings() -> dict[str, dict[str, Any]]:
        return _masked_settings_payload()

    @app.post("/api/settings")
    def update_settings(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
        updates: dict[str, str] = {}
        for key, raw_value in payload.items():
            key_name = str(key).strip()
            if not _ENV_KEY_NAME_RE.match(key_name):
                raise HTTPException(status_code=400, detail=f"Invalid setting key: {key!r}.")
            if raw_value is None:
                continue
            updates[key_name] = str(raw_value).strip()
        if updates:
            save_env_keys(updates, None)
        return _masked_settings_payload()

    @app.get("/api/profiles")
    def get_profiles() -> dict[str, Any]:
        profiles = load_series_profiles(None)
        return {"profiles": list(profiles.values())}

    @app.post("/api/profiles")
    def upsert_profile(req: SeriesProfileRequest) -> dict[str, Any]:
        name = req.name.strip()
        if not name:
            raise HTTPException(status_code=400, detail="Profile name is required.")
        payload = req.model_dump()
        payload["name"] = name
        payload["pronunciations"] = _clean_pronunciations(req.pronunciations) or {}
        profiles = save_series_profile(name, payload, None)
        return {"profile": profiles[name], "profiles": list(profiles.values())}

    @app.delete("/api/profiles/{name}")
    def remove_profile(name: str) -> dict[str, Any]:
        cleaned = unquote(name).strip()
        if not cleaned:
            raise HTTPException(status_code=400, detail="Profile name is required.")
        try:
            profiles = delete_series_profile(cleaned, None)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"Profile not found: {cleaned}") from exc
        return {"deleted": cleaned, "profiles": list(profiles.values())}

    @app.post("/api/upload")
    async def upload_file(
        request: Request,
        kind: str = Query(default="any"),
        filename: str | None = Query(default=None),
    ) -> dict[str, Any]:
        declared_len = request.headers.get("content-length")
        if declared_len:
            try:
                if int(declared_len) > MAX_UPLOAD_BYTES + (1024 * 1024):
                    raise HTTPException(status_code=413, detail="Upload exceeds 512 MB limit.")
            except ValueError:
                pass

        raw_body = await request.body()
        if len(raw_body) > MAX_UPLOAD_BYTES + (1024 * 1024):
            raise HTTPException(status_code=413, detail="Upload exceeds 512 MB limit.")

        raw_name, data, resolved_kind = _extract_upload_payload(
            content_type=request.headers.get("content-type", ""),
            raw_body=raw_body,
            query_filename=filename,
            header_filename=request.headers.get("x-filename"),
            query_kind=(kind or "any").strip().lower(),
        )
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Upload exceeds 512 MB limit.")

        safe_name, _ = _validate_upload_filename(raw_name, resolved_kind)
        upload_dir = _upload_root()
        dest = (upload_dir / f"{uuid.uuid4().hex[:12]}_{safe_name}").resolve()
        if dest.parent != upload_dir:
            raise HTTPException(status_code=400, detail="Invalid upload destination.")

        dest.write_bytes(data)
        return {
            "filename": safe_name,
            "path": str(dest),
            "size": len(data),
            "kind": resolved_kind,
        }

    @app.post("/api/inspect")
    def inspect_source(req: InspectRequest) -> dict[str, Any]:
        src_uri = req.source.strip()
        if not src_uri:
            raise HTTPException(status_code=400, detail="Source path or URI is required.")
        try:
            registry = SourceRegistry()
            registry.load_plugins()
            resolved = registry.resolve(src_uri, source_id=req.source_id or None)
            chapters = resolved.list_chapters(src_uri)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "source_id": resolved.id,
            "label": resolved.label,
            "chapter_count": len(chapters),
            "chapters": [
                {"index": idx, "id": ch.id, "title": ch.title}
                for idx, ch in enumerate(chapters, start=1)
            ],
        }

    @app.post("/api/prep-prompt")
    def prep_prompt(req: PrepPromptRequest) -> Any:
        source_list = [s.strip() for s in (req.sources or []) if s and s.strip()]
        if not source_list:
            src_uri = (req.source or "").strip()
            if src_uri:
                source_list = [src_uri]
        if not source_list:
            raise HTTPException(status_code=400, detail="Source path or URI is required.")

        is_single_source = len(source_list) == 1
        try:
            registry = SourceRegistry()
            registry.load_plugins()
            discovered: list[tuple[Any, Any]] = []
            for src_uri in source_list:
                resolved = registry.resolve(src_uri, source_id=req.source_id or None)
                chapters = resolved.list_chapters(src_uri)
                if not chapters:
                    raise ValueError(f"No chapters found for source: {src_uri!r}")
                if is_single_source and (req.chapter_start is not None or req.chapter_end is not None):
                    start_idx = max(1, int(req.chapter_start or 1)) - 1
                    end_idx = min(len(chapters), int(req.chapter_end or len(chapters)))
                    chapters = chapters[start_idx:end_idx]
                    if not chapters:
                        raise ValueError(
                            f"Chapter range {req.chapter_start or 1}-{req.chapter_end or 'end'} matched 0 chapters."
                        )
                for ch in chapters:
                    discovered.append((resolved, ch))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if not req.skip_storage_check:
            prep_est = estimate_prep_prompt_storage(
                len(discovered),
                _prep_root(),
                source_bytes=_estimate_source_bytes(None, source_list),
            )
            try:
                ensure_sufficient_storage(prep_est, stage="prep_prompt")
            except InsufficientDiskSpaceError as exc:
                return _storage_error_response(exc)

        out_dir = _prep_root() / f"prep_{uuid.uuid4().hex[:10]}"
        out_dir.mkdir(parents=True, exist_ok=True)
        series_ctx = ""
        if is_single_source:
            src_path = Path(source_list[0]).expanduser()
            if src_path.is_dir() and (src_path / "series_context.md").is_file():
                series_ctx = (src_path / "series_context.md").read_text(encoding="utf-8")

        results: list[dict[str, Any]] = []
        manifest_pairs: list[tuple[str, Any]] = []
        used_slugs: set[str] = set()
        for resolved, ch in discovered:
            base_slug = _SAFE_STEM_RE.sub("_", ch.id.strip()).strip("._-") or "chapter"
            slug = base_slug
            n = 2
            while slug in used_slugs:
                slug = f"{base_slug}_{n}"
                n += 1
            used_slugs.add(slug)

            try:
                ch_dir = resolved.fetch_chapter(ch, out_dir / "raw" / slug)
                sliced_dir = out_dir / slug
                manifest = slice_chapter(ch_dir, sliced_dir, chapter_id=ch.id)
                prompt_path = export_director_prompt(
                    manifest,
                    sliced_dir,
                    series_context=series_ctx,
                    sheets_dir=sliced_dir / "sheets",
                )
                prompt_text = prompt_path.read_text(encoding="utf-8")
            except Exception as exc:
                raise HTTPException(
                    status_code=400,
                    detail=f"Failed preparing prompt for chapter '{ch.id}': {exc}",
                ) from exc

            manifest_pairs.append((slug, manifest))
            results.append(
                {
                    "chapter_id": ch.id,
                    "panel_count": len(manifest.panels),
                    "sheet_count": len(manifest.sheets),
                    "sheets_dir": str((sliced_dir / "sheets").resolve()),
                    "prompt_path": str(prompt_path.resolve()),
                    "prompt_text": prompt_text,
                }
            )

        if len(manifest_pairs) > 1:
            combined_path = export_combined_director_prompt(
                manifest_pairs, out_dir, series_context=series_ctx
            )
            combined_text = combined_path.read_text(encoding="utf-8")
        elif results:
            combined_path = Path(results[0]["prompt_path"])
            combined_text = results[0]["prompt_text"]
        else:
            combined_path = out_dir / "director_prompt.txt"
            combined_text = ""

        batches: list[dict[str, Any]] = []
        if manifest_pairs:
            chunk_size = (
                max(1, int(req.chapters_per_prompt))
                if req.chapters_per_prompt is not None
                else max(1, len(manifest_pairs))
            )
            batch_slices = [
                manifest_pairs[i : i + chunk_size]
                for i in range(0, len(manifest_pairs), chunk_size)
            ]
            batch_total = len(batch_slices)
            for b_idx, slice_pairs in enumerate(batch_slices, start=1):
                batch_dir = out_dir / f"batch_{b_idx:02d}"
                batch_sheets_dir = batch_dir / "sheets"
                batch_sheets_dir.mkdir(parents=True, exist_ok=True)
                flat_sheet_names: dict[str, list[str]] = {}
                batch_chapter_ids: list[str] = []
                batch_panel_count = 0
                batch_sheet_count = 0
                for local_idx, (slug, manifest) in enumerate(slice_pairs, start=1):
                    batch_chapter_ids.append(manifest.chapter_id)
                    batch_panel_count += len(manifest.panels)
                    names_for_slug: list[str] = []
                    for sheet in manifest.sheets:
                        src_sheet = Path(sheet)
                        flat_name = f"{local_idx:02d}_{slug}_{src_sheet.name}"
                        dest_sheet = batch_sheets_dir / flat_name
                        if not dest_sheet.exists():
                            try:
                                os.link(src_sheet, dest_sheet)
                            except OSError:
                                shutil.copy2(src_sheet, dest_sheet)
                        names_for_slug.append(flat_name)
                        batch_sheet_count += 1
                    flat_sheet_names[slug] = names_for_slug

                if len(slice_pairs) > 1:
                    b_prompt_path = export_combined_director_prompt(
                        slice_pairs,
                        batch_dir,
                        series_context=series_ctx,
                        batch_index=b_idx,
                        batch_total=batch_total,
                        flat_sheet_names=flat_sheet_names,
                        sheets_dir=batch_sheets_dir,
                    )
                else:
                    solo_slug, solo_manifest = slice_pairs[0]
                    solo_note = ""
                    if batch_total > 1:
                        if b_idx == 1:
                            solo_note = (
                                f"Batch 1 of {batch_total}. Open Beat 1 with a 3-second hook "
                                "and end `chapter_recap` with a concise summary for Batch 2."
                            )
                        else:
                            solo_note = (
                                f"Batch {b_idx} of {batch_total}. Continue seamlessly from "
                                f"Batch {b_idx - 1}'s final `chapter_recap` without re-introducing "
                                "the story from scratch."
                            )
                    b_prompt_path = export_director_prompt(
                        solo_manifest,
                        batch_dir,
                        series_context=series_ctx,
                        sheet_refs=[f"sheets/{n}" for n in flat_sheet_names[solo_slug]],
                        batch_note=solo_note,
                        sheets_dir=batch_sheets_dir,
                    )

                b_prompt_text = b_prompt_path.read_text(encoding="utf-8")
                if len(batch_chapter_ids) == 1:
                    b_label = f"Batch {b_idx}: {batch_chapter_ids[0]}"
                else:
                    b_label = (
                        f"Batch {b_idx}: {batch_chapter_ids[0]} – {batch_chapter_ids[-1]} "
                        f"({len(batch_chapter_ids)} ch)"
                    )
                batches.append(
                    {
                        "index": b_idx,
                        "label": b_label,
                        "chapter_ids": batch_chapter_ids,
                        "panel_count": batch_panel_count,
                        "sheet_count": batch_sheet_count,
                        "sheets_dir": str(batch_sheets_dir.resolve()),
                        "prompt_path": str(b_prompt_path.resolve()),
                        "prompt_text": b_prompt_text,
                    }
                )

        return {
            "out_dir": str(out_dir.resolve()),
            "combined_prompt_path": str(combined_path.resolve()),
            "combined_prompt_text": combined_text,
            "chapters": results,
            "batches": batches,
        }

    @app.post("/api/save-script")
    def save_script(req: SaveScriptRequest) -> dict[str, Any]:
        raw = req.raw_json.strip()
        if not raw:
            raise HTTPException(status_code=400, detail="Paste a valid JSON beat sheet first.")
        json_text = _extract_json_text(raw)
        try:
            parsed = json.loads(json_text)
            incoming_sheets = _parse_beat_sheets_payload(parsed)
        except json.JSONDecodeError as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid JSON: {exc.msg} (line {exc.lineno}, col {exc.colno}).",
            ) from exc
        except (ValidationError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=f"Invalid BeatSheet JSON: {exc}") from exc

        added_count = len(incoming_sheets)
        replaced_count = 0
        sheets = incoming_sheets
        if req.mode == "append" and req.existing_script_path:
            existing_raw = req.existing_script_path.strip()
            if not existing_raw or "\x00" in existing_raw:
                raise HTTPException(status_code=400, detail="Invalid existing script path.")
            if ".." in existing_raw.replace("\\", "/").split("/"):
                raise HTTPException(status_code=400, detail="Path traversal is not allowed.")
            existing_target = Path(existing_raw).expanduser().resolve()
            if not existing_target.is_file() or existing_target.suffix.lower() != ".json":
                raise HTTPException(
                    status_code=404,
                    detail=f"Existing script JSON file not found: {existing_target}",
                )
            try:
                existing_parsed = json.loads(existing_target.read_text(encoding="utf-8"))
                existing_sheets = _parse_beat_sheets_payload(existing_parsed)
            except Exception as exc:
                raise HTTPException(
                    status_code=400,
                    detail=f"Could not parse existing script JSON: {exc}",
                ) from exc
            sheets, added_count, replaced_count = _merge_beat_sheets(existing_sheets, incoming_sheets)

        upload_dir = _upload_root()
        filename = f"pasted_{uuid.uuid4().hex[:10]}_beats.json"
        dest = (upload_dir / filename).resolve()
        payload_obj: Any = sheets[0].model_dump() if len(sheets) == 1 else [s.model_dump() for s in sheets]
        dest.write_text(json.dumps(payload_obj, indent=2, ensure_ascii=False), encoding="utf-8")
        clean_pron = _clean_pronunciations(req.pronunciations)
        est = estimate_tts_usage(sheets, pronunciations=clean_pron)
        readable_script = build_readable_script(sheets, pronunciations=clean_pron)
        vo_chunks = chunk_readable_script(
            sheets,
            pronunciations=clean_pron,
            chapters_per_chunk=req.vo_chapters_per_chunk,
        )
        return {
            "path": str(dest),
            "filename": filename,
            "chapter_ids": [s.chapter_id for s in sheets],
            "added_count": added_count,
            "replaced_count": replaced_count,
            "estimate": est,
            "readable_script": readable_script,
            "vo_chunks": vo_chunks,
            "ai_studio_style_prompt": AI_STUDIO_VOICE_STYLE_PROMPT,
            "has_hook": bool(sheets and sheets[0].beats and sheets[0].beats[0].is_hook),
            "hook_preview": strip_tone_tags(sheets[0].beats[0].text) if (sheets and sheets[0].beats) else "",
        }

    @app.post("/api/join-audio")
    def join_audio(req: JoinAudioRequest) -> dict[str, Any]:
        if not req.audio_paths:
            raise HTTPException(status_code=400, detail="Provide at least one audio file path.")

        upload_dir = _upload_root()
        allowed_exts = UPLOAD_EXTENSIONS_BY_KIND["audio"]
        resolved_paths: list[Path] = []
        for raw_p in req.audio_paths:
            cleaned = (raw_p or "").strip()
            if not cleaned or "\x00" in cleaned:
                raise HTTPException(status_code=400, detail="Invalid audio file path.")
            if ".." in cleaned.replace("\\", "/").split("/"):
                raise HTTPException(status_code=400, detail="Path traversal is not allowed.")
            target = Path(cleaned).expanduser().resolve()
            if target.parent != upload_dir:
                raise HTTPException(
                    status_code=400,
                    detail="Audio files must reside inside the studio upload directory.",
                )
            if not target.is_file() or target.suffix.lower() not in allowed_exts:
                raise HTTPException(status_code=400, detail=f"Invalid or missing audio file: {target.name}")
            resolved_paths.append(target)

        clips: list[np.ndarray] = []
        gap_samples = int(round(req.gap_s * SAMPLE_RATE))
        gap_pcm = np.zeros((2, gap_samples), dtype=np.float32) if gap_samples > 0 else None

        for p in resolved_paths:
            try:
                pcm, _ = decode_audio_stereo_44k(p, trim_silence=True)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Failed to decode audio '{p.name}': {exc}") from exc
            if pcm.shape[1] == 0:
                continue
            if clips and gap_pcm is not None:
                clips.append(gap_pcm)
            clips.append(pcm)

        if not clips:
            raise HTTPException(status_code=400, detail="All selected audio files were empty.")

        joined = np.ascontiguousarray(np.concatenate(clips, axis=1), dtype=np.float32)
        clipped = np.clip(joined, -1.0, 1.0)
        interleaved_i16 = np.round(clipped.T * 32767.0).astype("<i2")

        filename = f"joined_{uuid.uuid4().hex[:10]}.wav"
        dest = (upload_dir / filename).resolve()
        tmp_dest = dest.with_suffix(".wav.tmp")
        with wave.open(str(tmp_dest), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(interleaved_i16.tobytes())
        os.replace(tmp_dest, dest)

        return {
            "path": str(dest),
            "filename": filename,
            "duration_s": round(joined.shape[1] / float(SAMPLE_RATE), 2),
            "part_count": len(resolved_paths),
        }

    @app.post("/api/estimate-script")
    def estimate_script(req: EstimateScriptRequest) -> dict[str, Any]:
        raw_path = req.script_path.strip()
        if not raw_path or "\x00" in raw_path:
            raise HTTPException(status_code=400, detail="Invalid script path.")
        if ".." in raw_path.replace("\\", "/").split("/"):
            raise HTTPException(status_code=400, detail="Path traversal is not allowed.")
        target = Path(raw_path).expanduser().resolve()
        if not target.is_file() or target.suffix.lower() != ".json":
            raise HTTPException(status_code=404, detail=f"Script JSON file not found: {target}")
        try:
            parsed = json.loads(target.read_text(encoding="utf-8"))
            sheets = _parse_beat_sheets_payload(parsed)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not parse script JSON: {exc}") from exc
        clean_pron = _clean_pronunciations(req.pronunciations)
        est = estimate_tts_usage(sheets, pronunciations=clean_pron)
        readable_script = build_readable_script(sheets, pronunciations=clean_pron)
        vo_chunks = chunk_readable_script(sheets, pronunciations=clean_pron)
        return {
            "chapter_ids": [s.chapter_id for s in sheets],
            "estimate": est,
            "readable_script": readable_script,
            "vo_chunks": vo_chunks,
            "ai_studio_style_prompt": AI_STUDIO_VOICE_STYLE_PROMPT,
            "has_hook": bool(sheets and sheets[0].beats and sheets[0].beats[0].is_hook),
            "hook_preview": strip_tone_tags(sheets[0].beats[0].text) if (sheets and sheets[0].beats) else "",
        }

    @app.post("/api/estimate-storage")
    def estimate_storage(req: StorageEstimateRequest) -> dict[str, Any]:
        est = _estimate_request_storage(
            job_id=req.job_id,
            render=req.render,
            bulk=req.bulk,
            prep=req.prep_prompt,
        )
        payload = est.to_dict()
        payload["reclaimable_cache_bytes"] = _reclaimable_cache_bytes()
        return payload

    @app.post("/api/render", status_code=202)
    def start_render(req: RenderRequest) -> Any:
        if not req.skip_storage_check:
            est = _estimate_request_storage(render=req)
            try:
                ensure_sufficient_storage(est, stage="preflight")
            except InsufficientDiskSpaceError as exc:
                return _storage_error_response(exc)
        job, pos = _enqueue_single(req)
        return {
            "job_id": job.job_id,
            "status": "queued",
            "label": job.label,
            "queue_position": pos,
        }

    @app.post("/api/render/bulk", status_code=202)
    def start_bulk_render(req: BulkRenderRequest) -> Any:
        skip_check = (
            bool(req.base.skip_storage_check)
            if (req.base is not None and not req.items)
            else bool(req.items and all(i.skip_storage_check for i in req.items))
        )
        if not skip_check:
            est = _estimate_request_storage(bulk=req)
            try:
                ensure_sufficient_storage(est, stage="preflight")
            except InsufficientDiskSpaceError as exc:
                return _storage_error_response(exc)
        created: list[dict[str, Any]] = []
        used_outputs: set[Path] = set()

        if req.items:
            for item in req.items:
                src = item.source.strip()
                if not src:
                    raise HTTPException(status_code=400, detail="Every bulk item must include a source.")
                out_override: str | None = item.output
                if not out_override:
                    src_p = Path(src).expanduser()
                    upload_root = _upload_root()
                    in_uploads = False
                    if src_p.exists():
                        try:
                            sr_p = src_p.resolve()
                            in_uploads = sr_p.parent == upload_root or upload_root in sr_p.parents
                        except OSError:
                            in_uploads = False
                    if req.output_dir:
                        base_dir = Path(req.output_dir).expanduser().resolve()
                    elif in_uploads:
                        base_dir = default_output_dir()
                    elif src_p.exists():
                        base_dir = src_p.parent.resolve()
                    else:
                        base_dir = default_output_dir()
                    stem_raw = src_p.stem if src_p.is_file() else src_p.name
                    clean_stem = _clean_upload_stem(stem_raw) if in_uploads else (stem_raw or "chapter")
                    out_override = str(
                        _unique_output_path(base_dir, f"{clean_stem}_9x16", used_outputs)
                    )
                else:
                    cand = Path(out_override).expanduser().resolve()
                    if cand.is_dir() or cand.suffix == "":
                        clean_stem = ""
                        try:
                            src_p = Path(src).expanduser()
                            upload_root = _upload_root()
                            if src_p.exists():
                                sr_p = src_p.resolve()
                                in_uploads = (
                                    sr_p.parent == upload_root or upload_root in sr_p.parents
                                )
                                stem_raw = src_p.stem if src_p.is_file() else src_p.name
                                clean_stem = (
                                    _clean_upload_stem(stem_raw)
                                    if in_uploads
                                    else (stem_raw or "chapter")
                                )
                        except OSError:
                            clean_stem = ""
                        if not clean_stem:
                            raw_lbl = (item.label or "").strip()
                            clean_stem = _SAFE_STEM_RE.sub("_", raw_lbl).strip("._-") or "chapter"
                        out_override = str(
                            _unique_output_path(cand, f"{clean_stem}_9x16", used_outputs)
                        )
                    elif cand in used_outputs:
                        out_override = str(_unique_output_path(cand.parent, cand.stem, used_outputs))
                    else:
                        used_outputs.add(cand)
                job, pos = _enqueue_single(item, output_override=out_override)
                created.append(
                    {
                        "job_id": job.job_id,
                        "label": job.label,
                        "status": "queued",
                        "queue_position": pos,
                    }
                )
            return {"jobs": created}

        if req.base is not None:
            base = req.base
            src_uri = base.source.strip()
            if not src_uri:
                raise HTTPException(status_code=400, detail="Source path or URI is required.")
            try:
                registry = SourceRegistry()
                registry.load_plugins()
                resolved = registry.resolve(src_uri, source_id=base.source_id or None)
                chapters = resolved.list_chapters(src_uri)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            if not chapters:
                raise HTTPException(status_code=400, detail=f"No chapters found for source: {src_uri!r}")

            range_start = max(1, int(base.chapter_start or 1))
            range_end = min(len(chapters), int(base.chapter_end or len(chapters)))
            if range_start > range_end:
                raise HTTPException(
                    status_code=400,
                    detail=f"Chapter range {range_start}-{range_end} matched 0 chapters.",
                )

            src_p = Path(src_uri).expanduser()
            series_stem = (
                src_p.stem if src_p.is_file() else src_p.name
            ) or "series"
            out_prefix = series_stem

            if req.output_dir:
                out_base_dir = Path(req.output_dir).expanduser().resolve()
            elif base.output:
                raw_out = base.output.strip()
                out_p = Path(raw_out).expanduser()
                if out_p.suffix.lower() == ".mp4":
                    out_base_dir = out_p.parent.resolve()
                    out_prefix = out_p.stem
                else:
                    out_base_dir = out_p.resolve()
            elif src_p.exists():
                out_base_dir = src_p.parent.resolve()
            else:
                out_base_dir = Path.cwd().resolve()
            out_base_dir.mkdir(parents=True, exist_ok=True)

            step = max(1, int(req.chapters_per_job))
            for chunk_start in range(range_start, range_end + 1, step):
                chunk_end = min(range_end, chunk_start + step - 1)
                if chunk_start == chunk_end:
                    ch_ref = chapters[chunk_start - 1]
                    label = _default_job_label(src_uri, chunk_start, chunk_end, chapter_id=ch_ref.id)
                    stem = f"{out_prefix}_{ch_ref.id}_9x16"
                else:
                    label = _default_job_label(src_uri, chunk_start, chunk_end)
                    stem = f"{out_prefix}_ch{chunk_start:02d}-{chunk_end:02d}_9x16"
                out_path = _unique_output_path(out_base_dir, stem, used_outputs)
                chunk_req = base.model_copy(
                    update={
                        "chapter_start": chunk_start,
                        "chapter_end": chunk_end,
                        "output": str(out_path),
                        "label": label,
                    }
                )
                job, pos = _enqueue_single(
                    chunk_req,
                    label_override=label,
                    output_override=str(out_path),
                )
                created.append(
                    {
                        "job_id": job.job_id,
                        "label": job.label,
                        "status": "queued",
                        "queue_position": pos,
                    }
                )
            return {"jobs": created}

        raise HTTPException(
            status_code=400,
            detail="Provide either 'items' or 'base' for bulk render.",
        )

    @app.get("/api/jobs")
    def list_jobs() -> dict[str, Any]:
        with jobs_lock:
            ordered = [jobs[jid] for jid in job_order if jid in jobs]
        summaries: list[dict[str, Any]] = []
        active_job_id: str | None = None
        queued_idx = 0
        running_count = 0
        for job in ordered:
            with job.lock:
                st = job.status
                is_done = job.done
            pos: int | None = None
            if st == "queued" and not is_done:
                queued_idx += 1
                pos = queued_idx
            elif st == "running" and not is_done:
                running_count += 1
                if active_job_id is None:
                    active_job_id = job.job_id
            summaries.append(job.summary(queue_position=pos))
        return {
            "jobs": summaries,
            "active_job_id": active_job_id,
            "queued_count": queued_idx,
            "running_count": running_count,
        }

    @app.post("/api/jobs/clear-finished")
    def clear_finished_jobs() -> dict[str, int]:
        removed = 0
        with jobs_lock:
            keep_ids: list[str] = []
            for jid in job_order:
                job = jobs.get(jid)
                if job is None:
                    continue
                if job.done:
                    jobs.pop(jid, None)
                    removed += 1
                else:
                    keep_ids.append(jid)
            job_order[:] = keep_ids
        _persist_jobs(force=True)
        return {"removed": removed}

    @app.delete("/api/jobs/{job_id}")
    def delete_job(job_id: str) -> dict[str, str]:
        with jobs_lock:
            job = jobs.get(job_id)
            if job is None:
                raise HTTPException(status_code=404, detail=f"Unknown render job: {job_id}")
            with job.lock:
                is_running = job.status == "running" and not job.done
                is_queued = job.status == "queued" and not job.done
            if is_running:
                raise HTTPException(
                    status_code=409,
                    detail="Cannot remove a running job; cancel it first.",
                )
            if is_queued:
                job.cancel_event.set()
                job.push_event(
                    {
                        "stage": "cancelled",
                        "message": "Removed from queue.",
                        "current": 0,
                        "total": 0,
                        "chapter_id": "",
                        "elapsed_s": 0.0,
                        "eta_s": None,
                        "status": "cancelled",
                        "output_path": None,
                        "error": None,
                    },
                    terminal=True,
                )
            jobs.pop(job_id, None)
            if job_id in job_order:
                job_order.remove(job_id)
        _persist_jobs(force=True)
        return {"removed": job_id}

    @app.get("/api/jobs/{job_id}/events")
    async def job_events(job_id: str, request: Request) -> StreamingResponse:
        job = _get_job(job_id)

        async def _stream():
            cursor = 0
            last_send = time.monotonic()
            while True:
                if await request.is_disconnected():
                    break
                batch, is_done = job.snapshot_from(cursor)
                if batch:
                    for item in batch:
                        cursor += 1
                        yield f"data: {json.dumps(item)}\n\n"
                    last_send = time.monotonic()
                    if is_done:
                        break
                    continue
                if is_done:
                    break
                if time.monotonic() - last_send >= _KEEPALIVE_INTERVAL_S:
                    yield ": ping\n\n"
                    last_send = time.monotonic()
                await asyncio.sleep(0.05)

        return StreamingResponse(
            _stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str) -> dict[str, str]:
        job = _get_job(job_id)
        with job.lock:
            is_done = job.done
            status = job.status
        if is_done:
            return {"job_id": job_id, "status": status}
        job.cancel_event.set()
        if status == "queued":
            job.push_event(
                {
                    "stage": "cancelled",
                    "message": "Cancelled from queue.",
                    "current": 0,
                    "total": 0,
                    "chapter_id": "",
                    "elapsed_s": 0.0,
                    "eta_s": None,
                    "status": "cancelled",
                    "output_path": None,
                    "error": None,
                },
                terminal=True,
            )
            _persist_jobs(force=True)
            return {"job_id": job_id, "status": "cancelled"}
        return {"job_id": job_id, "status": "cancelling"}

    @app.post("/api/jobs/{job_id}/retry", status_code=202)
    def retry_job(job_id: str) -> Any:
        job = _get_job(job_id)
        with job.lock:
            is_done = job.done
            base_cfg = job.request_config
            label = job.label
        if not is_done:
            raise HTTPException(
                status_code=409,
                detail="Cannot retry a job that is still queued or running.",
            )
        if base_cfg is None:
            raise HTTPException(
                status_code=400,
                detail="Job configuration is unavailable for retry.",
            )
        retry_cfg = base_cfg.model_copy(update={"resume": True})
        if not retry_cfg.skip_storage_check:
            est = _estimate_config_storage(retry_cfg)
            try:
                ensure_sufficient_storage(est, stage="preflight")
            except InsufficientDiskSpaceError as exc:
                return _storage_error_response(exc)
        new_job, pos = _enqueue_config(retry_cfg, label=label)
        return {
            "job_id": new_job.job_id,
            "status": "queued",
            "label": new_job.label,
            "queue_position": pos,
        }

    @app.get("/api/jobs/{job_id}/video")
    def get_job_video(job_id: str) -> FileResponse:
        job = _get_job(job_id)
        with job.lock:
            out_path = job.output_path
        if out_path is None or not out_path.is_file():
            raise HTTPException(status_code=404, detail="Rendered video is not available yet.")
        return FileResponse(path=str(out_path), media_type="video/mp4", filename=out_path.name)

    @app.get("/api/cache/stats")
    def get_cache_stats() -> dict[str, int]:
        entries, preserved_outputs = _scan_cache_entries()
        total_bytes = sum(size for _, size in entries)
        return {
            "reclaimable_bytes": total_bytes,
            "item_count": len(entries),
            "preserved_output_count": preserved_outputs,
        }

    @app.post("/api/cache/clear")
    def clear_cache() -> dict[str, int]:
        with jobs_lock:
            has_active = any(not job.done for job in jobs.values())
        if has_active:
            raise HTTPException(
                status_code=409,
                detail="Cannot clear cache while render jobs are running or queued.",
            )

        entries, preserved_outputs = _scan_cache_entries()
        removed_items = 0
        freed_bytes = 0
        for path, size in entries:
            try:
                if path.is_dir():
                    shutil.rmtree(path, ignore_errors=True)
                else:
                    path.unlink(missing_ok=True)
                if not path.exists():
                    removed_items += 1
                    freed_bytes += size
            except OSError:
                continue

        with jobs_lock:
            for job in jobs.values():
                if job.done:
                    with job.lock:
                        job.request_config = None
        _persist_jobs(force=True)

        remaining_entries, remaining_preserved = _scan_cache_entries()
        return {
            "removed_items": removed_items,
            "freed_bytes": freed_bytes,
            "preserved_outputs": remaining_preserved if remaining_preserved else preserved_outputs,
            "reclaimable_bytes": sum(size for _, size in remaining_entries),
        }

    @app.post("/api/open-outputs")
    def open_outputs() -> dict[str, str]:
        folder = default_output_dir()
        try:
            _open_directory(folder)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Failed to open outputs folder: {exc}") from exc
        return {"opened": str(folder)}

    @app.post("/api/pick-folder")
    def pick_folder(req: PickFolderRequest | None = None) -> dict[str, Any]:
        payload = req or PickFolderRequest()
        try:
            chosen = _pick_folder_native(title=payload.title, initial_dir=payload.initial_dir)
        except subprocess.TimeoutExpired as exc:
            raise HTTPException(status_code=504, detail="Folder picker timed out.") from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Could not open folder picker: {exc}") from exc
        if not chosen:
            return {"path": None, "cancelled": True}
        return {"path": chosen, "cancelled": False}

    @app.post("/api/shutdown")
    def shutdown_server(req: ShutdownRequest | None = None) -> dict[str, str]:
        payload = req or ShutdownRequest()
        if not payload.force:
            with jobs_lock:
                has_active = any(not job.done for job in jobs.values())
            if has_active:
                raise HTTPException(
                    status_code=409,
                    detail="A render job is currently active or queued. Cancel it first or confirm force quit.",
                )
        _schedule_server_shutdown()
        return {"status": "shutting_down"}

    @app.post("/api/open-folder")
    def open_folder(req: OpenFolderRequest) -> dict[str, str]:
        if req.job_id:
            job = _get_job(req.job_id)
            with job.lock:
                out_path = job.output_path
            if out_path is None or not out_path.exists():
                raise HTTPException(status_code=404, detail="Job output folder does not exist yet.")
            folder = out_path.parent.resolve() if out_path.is_file() else out_path.resolve()
        elif req.path:
            folder = _validate_open_path(req.path)
        else:
            raise HTTPException(status_code=400, detail="Provide either 'path' or 'job_id'.")

        try:
            _open_directory(folder)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Failed to open folder: {exc}") from exc
        return {"opened": str(folder)}

    return app


def launch_ui(
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
) -> None:
    """Run the local Studio UI server bound strictly to ``127.0.0.1``."""
    if host != "127.0.0.1":
        raise ValueError("Local Studio UI must bind to 127.0.0.1 only.")

    import uvicorn

    app = create_app()
    if open_browser:
        url = f"http://127.0.0.1:{port}"
        if is_studio_running(port):
            open_studio_window(url)
            return
        timer = threading.Timer(0.6, lambda: open_studio_window(url))
        timer.daemon = True
        timer.start()

    kwargs: dict[str, Any] = {"host": "127.0.0.1", "port": port, "log_level": "info"}
    if sys.stderr is None or not hasattr(sys.stderr, "isatty"):
        kwargs["log_config"] = None
    uvicorn.run(app, **kwargs)


__all__ = ["create_app", "launch_ui", "run_folder_picker_dialog"]
