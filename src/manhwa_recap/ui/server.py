"""Local FastAPI studio server with SSE progress streaming and safe secret handling."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from email.parser import BytesParser
from email.policy import default as email_default_policy
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import threading
import time
from typing import Any, Literal
from urllib.parse import unquote
import uuid
import webbrowser

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from manhwa_recap.config import CACHE_DIR, load_env_keys, mask_secret, save_env_keys
from manhwa_recap.director import (
    _extract_json_text,
    build_readable_script,
    export_combined_director_prompt,
    export_director_prompt,
)
from manhwa_recap.models import BeatSheet, RenderConfig
from manhwa_recap.pipeline import PipelineCancelledError, ProgressEvent, run_pipeline
from manhwa_recap.slicer import slice_chapter
from manhwa_recap.sources import SourceRegistry
from manhwa_recap.tts import estimate_tts_usage, list_voices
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
_STATIC_INDEX: Path = Path(__file__).resolve().parent / "static" / "index.html"
_KEEPALIVE_INTERVAL_S = 15.0


class RenderRequest(BaseModel):
    """JSON payload accepted by ``POST /api/render``."""

    source: str
    source_id: str | None = None
    output: str | None = None
    work_dir: str | None = None
    mode: Literal["recap", "cinematic"] = "recap"
    fast: bool = False
    fps: int = Field(default=24, ge=1, le=60)
    script_path: str | None = None
    audio_path: str | None = None
    bgm_path: str | None = None
    pronunciations_path: str | None = None
    pronunciations: dict[str, str] | None = None
    tts_provider: Literal["edge", "elevenlabs", "fish", "kokoro"] = "edge"
    tts_voice: str | None = None
    tts_model: str | None = None
    chapter_start: int | None = Field(default=None, ge=1)
    chapter_end: int | None = Field(default=None, ge=1)
    whisper_model: str = "base.en"
    encoder: Literal["auto", "qsv", "x264"] = "auto"
    renderer: Literal["auto", "gl", "cpu"] = "auto"
    device: Literal["auto", "cuda", "directml", "cpu"] = "auto"
    captions: bool = True
    karaoke: bool = True
    fast_inpaint: bool = False
    hq_seg: bool = False
    resume: bool = False


class OpenFolderRequest(BaseModel):
    """JSON payload accepted by ``POST /api/open-folder``."""

    path: str | None = None
    job_id: str | None = None


class InspectRequest(BaseModel):
    """JSON payload accepted by ``POST /api/inspect``."""

    source: str
    source_id: str | None = None


class PrepPromptRequest(BaseModel):
    """JSON payload accepted by ``POST /api/prep-prompt``."""

    source: str
    source_id: str | None = None
    chapter_start: int | None = Field(default=None, ge=1)
    chapter_end: int | None = Field(default=None, ge=1)


class SaveScriptRequest(BaseModel):
    """JSON payload accepted by ``POST /api/save-script``."""

    raw_json: str
    pronunciations: dict[str, str] | None = None


class EstimateScriptRequest(BaseModel):
    """JSON payload accepted by ``POST /api/estimate-script``."""

    script_path: str
    pronunciations: dict[str, str] | None = None


@dataclass
class RenderJob:
    """Thread-safe state container for a background pipeline run."""

    job_id: str
    cancel_event: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)
    status: str = "queued"
    events: list[dict[str, Any]] = field(default_factory=list)
    output_path: Path | None = None
    error: str | None = None
    started_at: float = field(default_factory=time.monotonic)
    done: bool = False

    def push_event(self, payload: dict[str, Any], *, terminal: bool = False) -> None:
        with self.lock:
            self.events.append(payload)
            if terminal:
                self.done = True

    def snapshot_from(self, cursor: int) -> tuple[list[dict[str, Any]], bool]:
        with self.lock:
            return list(self.events[cursor:]), self.done


def _upload_root() -> Path:
    override = os.environ.get("MANHWA_RECAP_UPLOAD_DIR", "").strip()
    root = Path(override).expanduser() if override else (CACHE_DIR / "uploads")
    root.mkdir(parents=True, exist_ok=True)
    return root.resolve()


def _prep_root() -> Path:
    override = os.environ.get("MANHWA_RECAP_PREP_DIR", "").strip()
    root = Path(override).expanduser() if override else (CACHE_DIR / "prep_prompts")
    root.mkdir(parents=True, exist_ok=True)
    return root.resolve()


def _parse_beat_sheets_payload(parsed: Any) -> list[BeatSheet]:
    if isinstance(parsed, dict):
        return [BeatSheet.model_validate(parsed)]
    if isinstance(parsed, list) and parsed:
        return [BeatSheet.model_validate(item) for item in parsed]
    raise ValueError("JSON must be a BeatSheet object or a non-empty array of BeatSheet objects.")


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
        "elapsed_s": elapsed,
        "eta_s": _compute_eta_s(event, elapsed),
        "status": status,
        "output_path": output_path,
        "error": error,
    }


def create_app() -> FastAPI:
    """Create and configure the local Manhwa Recap Studio FastAPI application."""
    app = FastAPI(title="Manhwa Recap Studio", version="0.1.0")
    jobs: dict[str, RenderJob] = {}
    jobs_lock = threading.Lock()

    def _get_job(job_id: str) -> RenderJob:
        with jobs_lock:
            job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Unknown render job: {job_id}")
        return job

    def _run_job_thread(job: RenderJob, cfg: RenderConfig) -> None:
        with job.lock:
            job.status = "running"

        def _on_progress(event: ProgressEvent) -> None:
            elapsed = time.monotonic() - job.started_at
            job.push_event(
                _event_to_payload(event, status="running", elapsed_fallback=elapsed)
            )

        try:
            out_path = run_pipeline(
                cfg,
                progress_cb=_on_progress,
                cancel_event=job.cancel_event,
            )
            elapsed = round(time.monotonic() - job.started_at, 2)
            with job.lock:
                job.output_path = Path(out_path).resolve()
                job.status = "done"
                resolved_str = str(job.output_path)
            job.push_event(
                {
                    "stage": "done",
                    "message": f"Render complete: {Path(resolved_str).name}",
                    "current": 1,
                    "total": 1,
                    "chapter_id": "",
                    "elapsed_s": elapsed,
                    "eta_s": 0.0,
                    "status": "done",
                    "output_path": resolved_str,
                    "error": None,
                },
                terminal=True,
            )
        except PipelineCancelledError as exc:
            elapsed = round(time.monotonic() - job.started_at, 2)
            with job.lock:
                job.status = "cancelled"
                job.error = str(exc)
            job.push_event(
                {
                    "stage": "cancelled",
                    "message": str(exc) or "Render cancelled by user.",
                    "current": 0,
                    "total": 0,
                    "chapter_id": "",
                    "elapsed_s": elapsed,
                    "eta_s": None,
                    "status": "cancelled",
                    "output_path": None,
                    "error": None,
                },
                terminal=True,
            )
        except Exception as exc:
            elapsed = round(time.monotonic() - job.started_at, 2)
            with job.lock:
                job.status = "error"
                job.error = str(exc)
            job.push_event(
                {
                    "stage": "error",
                    "message": str(exc) or "Render failed.",
                    "current": 0,
                    "total": 0,
                    "chapter_id": "",
                    "elapsed_s": elapsed,
                    "eta_s": None,
                    "status": "error",
                    "output_path": None,
                    "error": str(exc),
                },
                terminal=True,
            )

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        if not _STATIC_INDEX.is_file():
            raise HTTPException(status_code=500, detail="Studio UI asset is missing.")
        return HTMLResponse(
            content=_STATIC_INDEX.read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-store"},
        )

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
    def prep_prompt(req: PrepPromptRequest) -> dict[str, Any]:
        src_uri = req.source.strip()
        if not src_uri:
            raise HTTPException(status_code=400, detail="Source path or URI is required.")
        try:
            registry = SourceRegistry()
            registry.load_plugins()
            resolved = registry.resolve(src_uri, source_id=req.source_id or None)
            chapters = resolved.list_chapters(src_uri)
            if not chapters:
                raise ValueError(f"No chapters found for source: {src_uri!r}")
            if req.chapter_start is not None or req.chapter_end is not None:
                start_idx = max(1, int(req.chapter_start or 1)) - 1
                end_idx = min(len(chapters), int(req.chapter_end or len(chapters)))
                chapters = chapters[start_idx:end_idx]
                if not chapters:
                    raise ValueError(
                        f"Chapter range {req.chapter_start or 1}-{req.chapter_end or 'end'} matched 0 chapters."
                    )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        out_dir = _prep_root() / f"prep_{uuid.uuid4().hex[:10]}"
        out_dir.mkdir(parents=True, exist_ok=True)
        src_path = Path(src_uri).expanduser()
        series_ctx = ""
        if src_path.is_dir() and (src_path / "series_context.md").is_file():
            series_ctx = (src_path / "series_context.md").read_text(encoding="utf-8")

        results: list[dict[str, Any]] = []
        manifest_pairs: list[tuple[str, Any]] = []
        used_slugs: set[str] = set()
        for ch in chapters:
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
                prompt_path = export_director_prompt(manifest, sliced_dir, series_context=series_ctx)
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

        return {
            "out_dir": str(out_dir.resolve()),
            "combined_prompt_path": str(combined_path.resolve()),
            "combined_prompt_text": combined_text,
            "chapters": results,
        }

    @app.post("/api/save-script")
    def save_script(req: SaveScriptRequest) -> dict[str, Any]:
        raw = req.raw_json.strip()
        if not raw:
            raise HTTPException(status_code=400, detail="Paste a valid JSON beat sheet first.")
        json_text = _extract_json_text(raw)
        try:
            parsed = json.loads(json_text)
            sheets = _parse_beat_sheets_payload(parsed)
        except json.JSONDecodeError as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid JSON: {exc.msg} (line {exc.lineno}, col {exc.colno}).",
            ) from exc
        except (ValidationError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=f"Invalid BeatSheet JSON: {exc}") from exc

        upload_dir = _upload_root()
        filename = f"pasted_{uuid.uuid4().hex[:10]}_beats.json"
        dest = (upload_dir / filename).resolve()
        payload_obj: Any = sheets[0].model_dump() if len(sheets) == 1 else [s.model_dump() for s in sheets]
        dest.write_text(json.dumps(payload_obj, indent=2, ensure_ascii=False), encoding="utf-8")
        clean_pron = _clean_pronunciations(req.pronunciations)
        est = estimate_tts_usage(sheets, pronunciations=clean_pron)
        readable_script = build_readable_script(sheets, pronunciations=clean_pron)
        return {
            "path": str(dest),
            "filename": filename,
            "chapter_ids": [s.chapter_id for s in sheets],
            "estimate": est,
            "readable_script": readable_script,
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
        return {
            "chapter_ids": [s.chapter_id for s in sheets],
            "estimate": est,
            "readable_script": readable_script,
        }

    @app.post("/api/render", status_code=202)
    def start_render(req: RenderRequest) -> dict[str, str]:
        source = req.source.strip()
        if not source:
            raise HTTPException(status_code=400, detail="Source path or URI is required.")

        job_id = uuid.uuid4().hex[:12]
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

        cfg = RenderConfig(
            source=source,
            source_id=req.source_id or None,
            output=req.output or None,
            work_dir=req.work_dir or None,
            mode=req.mode,
            fast=req.fast,
            fps=req.fps,
            script_path=req.script_path or None,
            audio_path=req.audio_path or None,
            bgm_path=req.bgm_path or None,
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
            karaoke=req.karaoke,
            fast_inpaint=req.fast_inpaint,
            hq_seg=req.hq_seg,
            resume=req.resume,
        )

        job = RenderJob(job_id=job_id)
        job.push_event(
            {
                "stage": "queued",
                "message": "Preparing pipeline...",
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
        with jobs_lock:
            jobs[job_id] = job

        worker = threading.Thread(
            target=_run_job_thread,
            args=(job, cfg),
            name=f"manhwa-render-{job_id}",
            daemon=True,
        )
        worker.start()
        return {"job_id": job_id, "status": "queued"}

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
        if not is_done:
            job.cancel_event.set()
            return {"job_id": job_id, "status": "cancelling"}
        return {"job_id": job_id, "status": status}

    @app.get("/api/jobs/{job_id}/video")
    def get_job_video(job_id: str) -> FileResponse:
        job = _get_job(job_id)
        with job.lock:
            out_path = job.output_path
        if out_path is None or not out_path.is_file():
            raise HTTPException(status_code=404, detail="Rendered video is not available yet.")
        return FileResponse(path=str(out_path), media_type="video/mp4", filename=out_path.name)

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
        timer = threading.Timer(0.6, lambda: webbrowser.open(url))
        timer.daemon = True
        timer.start()

    uvicorn.run(app, host="127.0.0.1", port=port, log_level="info")


__all__ = ["create_app", "launch_ui"]
