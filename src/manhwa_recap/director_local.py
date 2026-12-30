"""Free local Vision-LLM scene director (Qwen2.5-VL 4-bit on T4 GPU).

Imports ``torch``, ``transformers``, and ``bitsandbytes`` strictly lazily inside
:meth:`LocalVLMDirector.load` so local Windows installs and unit tests stay lightweight.
"""

from __future__ import annotations

import gc
import json
import logging
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
from typing import Any, get_args

from manhwa_recap.director import (
    _build_prompt_body,
    _extract_json_text,
    _parse_and_validate_batch,
    _renumber_beats,
    validate_beat_sheet,
)
from manhwa_recap.models import (
    Beat,
    BeatSheet,
    CameraMove,
    Mood,
    PanelInfo,
    PanelManifest,
    PanelOverride,
    SfxCue,
    VfxName,
)
from manhwa_recap.slicer import build_compact_batch_sheets, slice_chapter
from manhwa_recap.sources import SourceRegistry

logger = logging.getLogger(__name__)

DEFAULT_LOCAL_VLM_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"

_VALID_MOODS = frozenset(get_args(Mood))
_VALID_CAMERAS = frozenset(get_args(CameraMove))
_VALID_VFX = frozenset(get_args(VfxName))
_VALID_SFX = frozenset(get_args(SfxCue))
_SAFE_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")
_NUM_PAIR_RE = re.compile(r"(\d+)\D+(\d+)")


def _normalize_panel_key(raw: str) -> str:
    cleaned = str(raw or "").strip().strip("[]()\"'")
    match = _NUM_PAIR_RE.fullmatch(cleaned)
    if match:
        return f"{int(match.group(1))}_{int(match.group(2))}"
    return re.sub(r"[\s-]+", "_", cleaned.lower()).strip("_")


def _sanitize_sfx(raw: Any) -> list[SfxCue]:
    if not isinstance(raw, list):
        return []
    out: list[SfxCue] = []
    for item in raw:
        name = str(item or "").strip().lower()
        if name in _VALID_SFX and name not in out:
            out.append(name)  # type: ignore[arg-type]
        if len(out) >= 2:
            break
    return out


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def repair_beat_sheet(
    raw_text: str,
    manifest: PanelManifest,
    *,
    series_title: str = "",
    prev_recap: str = "",
    allow_hook: bool = True,
) -> BeatSheet:
    """Parse VLM JSON output and deterministically repair enum/coverage/order issues.

    Raises ``ValueError`` only when *raw_text* does not contain parseable JSON.
    """
    extracted = _extract_json_text(raw_text)
    parsed = json.loads(extracted)
    if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
        parsed = parsed[0]
    if not isinstance(parsed, dict):
        raise ValueError("Expected a JSON object for BeatSheet.")

    ordered_ids = [p.id for p in manifest.panels]
    rank = {pid: idx for idx, pid in enumerate(ordered_ids)}
    bubble_only_ids = {p.id for p in manifest.panels if p.is_bubble_only}

    # Build unambiguous fuzzy lookup (e.g. "1-1" / "1_1" -> "001_01").
    fuzzy_hits: dict[str, list[str]] = {}
    for pid in ordered_ids:
        key = _normalize_panel_key(pid)
        fuzzy_hits.setdefault(key, []).append(pid)
    fuzzy_map = {k: v[0] for k, v in fuzzy_hits.items() if len(v) == 1}

    def _resolve_pid(raw_pid: Any) -> str | None:
        s = str(raw_pid or "").strip()
        if s in rank:
            return s
        return fuzzy_map.get(_normalize_panel_key(s))

    raw_beats = parsed.get("beats") if isinstance(parsed.get("beats"), list) else []
    raw_skip = parsed.get("skip_panels") if isinstance(parsed.get("skip_panels"), list) else []

    explicit_skip: set[str] = set()
    for item in raw_skip:
        resolved = _resolve_pid(item)
        if resolved is not None:
            explicit_skip.add(resolved)

    hook_beat: Beat | None = None
    normal_beats: list[dict[str, Any]] = []

    for idx, raw_beat in enumerate(raw_beats):
        if not isinstance(raw_beat, dict):
            continue
        text = str(raw_beat.get("text") or "").strip()
        if not text:
            continue
        raw_panels = raw_beat.get("panels") if isinstance(raw_beat.get("panels"), list) else []
        resolved_panels: list[str] = []
        for rp in raw_panels:
            pid = _resolve_pid(rp)
            if pid is None:
                continue
            if pid in bubble_only_ids:
                explicit_skip.add(pid)
                continue
            if pid not in resolved_panels:
                resolved_panels.append(pid)
        if not resolved_panels:
            continue

        mood_raw = str(raw_beat.get("mood") or "tense").strip().lower()
        mood: Mood = mood_raw if mood_raw in _VALID_MOODS else "tense"  # type: ignore[assignment]

        cam_raw = raw_beat.get("camera")
        cam_str = str(cam_raw).strip().lower() if cam_raw is not None else ""
        camera: CameraMove | None = (
            cam_str if cam_str in _VALID_CAMERAS else None  # type: ignore[assignment]
        )

        vfx_raw = str(raw_beat.get("vfx") or "none").strip().lower()
        vfx: VfxName = vfx_raw if vfx_raw in _VALID_VFX else "none"  # type: ignore[assignment]

        sfx = _sanitize_sfx(raw_beat.get("sfx"))

        raw_overrides = (
            raw_beat.get("panel_overrides")
            if isinstance(raw_beat.get("panel_overrides"), dict)
            else {}
        )
        overrides: dict[str, PanelOverride] = {}
        for ov_k, ov_v in raw_overrides.items():
            ov_pid = _resolve_pid(ov_k)
            if ov_pid is None or ov_pid not in resolved_panels or not isinstance(ov_v, dict):
                continue
            ov_cam_raw = ov_v.get("camera")
            ov_cam_str = str(ov_cam_raw).strip().lower() if ov_cam_raw is not None else ""
            ov_cam = ov_cam_str if ov_cam_str in _VALID_CAMERAS else None
            ov_vfx_raw = ov_v.get("vfx")
            ov_vfx_str = str(ov_vfx_raw).strip().lower() if ov_vfx_raw is not None else ""
            ov_vfx = ov_vfx_str if ov_vfx_str in _VALID_VFX else None
            ov_sfx = _sanitize_sfx(ov_v["sfx"]) if "sfx" in ov_v and ov_v["sfx"] is not None else None
            overrides[ov_pid] = PanelOverride(
                camera=ov_cam,  # type: ignore[arg-type]
                vfx=ov_vfx,  # type: ignore[arg-type]
                sfx=ov_sfx,
            )

        is_hook = bool(raw_beat.get("is_hook")) and allow_hook and idx == 0 and hook_beat is None
        if is_hook:
            hook_beat = Beat(
                id="b01",
                panels=sorted(resolved_panels, key=lambda p: rank[p]),
                text=text,
                mood=mood,
                is_hook=True,
                camera=camera,
                vfx=vfx,
                sfx=sfx,
                panel_overrides=overrides,
            )
            continue

        normal_beats.append(
            {
                "panels": sorted(resolved_panels, key=lambda p: rank[p]),
                "text": text,
                "mood": mood,
                "camera": camera,
                "vfx": vfx,
                "sfx": sfx,
                "overrides": overrides,
            }
        )

    # Deduplicate panels across normal beats (first occurrence wins).
    assigned: set[str] = set()
    deduped_entries: list[dict[str, Any]] = []
    for entry in normal_beats:
        kept = [p for p in entry["panels"] if p not in assigned]
        if not kept:
            continue
        assigned.update(kept)
        entry["panels"] = kept
        deduped_entries.append(entry)

    # Sort beats by their earliest panel rank to enforce reading order.
    deduped_entries.sort(key=lambda e: rank[e["panels"][0]])

    # Break any interleaved panel overlap between adjacent beats so ranks strictly increase.
    repaired_normal: list[Beat] = []
    last_rank = -1
    for entry in deduped_entries:
        in_order = [p for p in entry["panels"] if rank[p] > last_rank]
        if not in_order:
            continue
        last_rank = rank[in_order[-1]]
        keep_set = set(in_order)
        clean_overrides = {k: v for k, v in entry["overrides"].items() if k in keep_set}
        repaired_normal.append(
            Beat(
                id="b00",
                panels=in_order,
                text=entry["text"],
                mood=entry["mood"],
                is_hook=False,
                camera=entry["camera"],
                vfx=entry["vfx"],
                sfx=entry["sfx"],
                panel_overrides=clean_overrides,
            )
        )

    final_beats: list[Beat] = []
    if hook_beat is not None:
        final_beats.append(hook_beat)
    final_beats.extend(repaired_normal)
    final_beats = _renumber_beats(final_beats)

    used_in_normal = {p for b in repaired_normal for p in b.panels}
    hook_panels = set(hook_beat.panels) if hook_beat is not None else set()
    final_skip = [
        pid
        for pid in ordered_ids
        if pid not in used_in_normal and (pid in explicit_skip or pid not in hook_panels)
    ]

    raw_pron = parsed.get("pronunciations") if isinstance(parsed.get("pronunciations"), dict) else {}
    pronunciations = {
        str(k).strip(): str(v).strip()
        for k, v in raw_pron.items()
        if str(k).strip() and str(v).strip()
    }
    raw_title = str(parsed.get("series_title") or "").strip()
    raw_recap = str(parsed.get("chapter_recap") or "").strip()

    sheet = BeatSheet(
        series_title=raw_title or series_title,
        chapter_id=manifest.chapter_id,
        chapter_recap=raw_recap or prev_recap,
        skip_panels=final_skip,
        pronunciations=pronunciations,
        beats=final_beats,
    )
    errs = validate_beat_sheet(sheet, manifest)
    if errs:
        logger.warning("Repair left validation notes for %s: %s", manifest.chapter_id, "; ".join(errs))
    return sheet


class LocalVLMDirector:
    """Lazy-loading Qwen2.5-VL 4-bit NF4 director sized for a 15 GB Colab T4."""

    def __init__(
        self,
        model_id: str = DEFAULT_LOCAL_VLM_MODEL,
        *,
        load_in_4bit: bool = True,
        max_new_tokens: int = 2400,
        max_pixels: int = 512 * 28 * 28,
    ) -> None:
        self.model_id = model_id
        self.load_in_4bit = bool(load_in_4bit)
        self.max_new_tokens = int(max_new_tokens)
        self.max_pixels = int(max_pixels)
        self._model: Any = None
        self._processor: Any = None
        self._torch: Any = None
        self._image_mod: Any = None

    def load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from PIL import Image
            import transformers
            from transformers import AutoProcessor, BitsAndBytesConfig
        except ImportError as exc:
            raise ImportError(
                "Local VLM directing requires optional GPU dependencies. "
                'Install them with: pip install "manhwa-recap[local-vlm]"'
            ) from exc

        model_cls = getattr(transformers, "Qwen2_5_VLForConditionalGeneration", None)
        if model_cls is None:
            model_cls = getattr(transformers, "AutoModelForImageTextToText", None)
        if model_cls is None:
            model_cls = getattr(transformers, "AutoModelForVision2Seq")

        kwargs: dict[str, Any] = {
            "device_map": "auto",
            "torch_dtype": torch.float16,
        }
        if torch.cuda.is_available() and self.load_in_4bit:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )

        logger.info("Loading local VLM model: %s (4-bit=%s)", self.model_id, self.load_in_4bit)
        self._processor = AutoProcessor.from_pretrained(
            self.model_id,
            min_pixels=256 * 28 * 28,
            max_pixels=self.max_pixels,
        )
        try:
            self._model = model_cls.from_pretrained(
                self.model_id, attn_implementation="sdpa", **kwargs
            )
        except Exception as exc:
            logger.debug("SDPA attention unavailable (%s); retrying default attention.", exc)
            self._model = model_cls.from_pretrained(self.model_id, **kwargs)
        self._model.eval()
        self._torch = torch
        self._image_mod = Image

    def generate(self, prompt_text: str, image_paths: list[Path]) -> str:
        self.load()
        torch = self._torch
        Image = self._image_mod
        images = [Image.open(p).convert("RGB") for p in image_paths]
        try:
            content: list[dict[str, Any]] = [
                {"type": "image", "image": img} for img in images
            ]
            content.append({"type": "text", "text": prompt_text})
            messages = [{"role": "user", "content": content}]
            text = self._processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self._processor(
                text=[text],
                images=images,
                padding=True,
                return_tensors="pt",
            )
            device = next(self._model.parameters()).device
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.inference_mode():
                generated = self._model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                )
            prompt_len = inputs["input_ids"].shape[1]
            trimmed = generated[:, prompt_len:]
            decoded = self._processor.batch_decode(
                trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            return str(decoded[0]) if decoded else ""
        finally:
            for img in images:
                try:
                    img.close()
                except Exception:
                    pass
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def close(self) -> None:
        torch = self._torch
        self._model = None
        self._processor = None
        self._torch = None
        self._image_mod = None
        gc.collect()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def __enter__(self) -> "LocalVLMDirector":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def direct_chapter_with_vlm(
    manifest: PanelManifest,
    vlm: Any,
    *,
    series_title: str = "",
    series_context: str = "",
    prev_recap: str = "",
    batch_size: int = 12,
    allow_hook: bool = True,
    temp_sheets_dir: Path | None = None,
) -> BeatSheet:
    """Direct one chapter using a local VLM in compact batches with retry + repair."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if not manifest.panels:
        return BeatSheet(
            series_title=series_title,
            chapter_id=manifest.chapter_id,
            chapter_recap=prev_recap,
            beats=[],
        )

    rolling_recap = prev_recap
    resolved_title = series_title.strip()
    all_beats: list[Beat] = []
    all_skip: list[str] = []
    skip_seen: set[str] = set()
    all_pronunciations: dict[str, str] = {}

    n_panels = len(manifest.panels)
    for batch_idx, start in enumerate(range(0, n_panels, batch_size)):
        batch_panels = manifest.panels[start : start + batch_size]
        batch_manifest = PanelManifest(chapter_id=manifest.chapter_id, panels=batch_panels)
        use_hook = bool(allow_hook and batch_idx == 0)

        tmp_obj: tempfile.TemporaryDirectory[str] | None = None
        if temp_sheets_dir is not None:
            sheets_dir = Path(temp_sheets_dir) / f"batch_{batch_idx:03d}"
        else:
            tmp_obj = tempfile.TemporaryDirectory(prefix="manhwa_vlm_")
            sheets_dir = Path(tmp_obj.name)

        try:
            sheet_paths = build_compact_batch_sheets(batch_panels, sheets_dir)
            batch_note_lines = [
                f"Batch {batch_idx + 1}: panels {start + 1}-{start + len(batch_panels)} of {n_panels}.",
                "Respond with ONLY the raw JSON object (no markdown commentary).",
            ]
            if resolved_title:
                batch_note_lines.append(f'Set "series_title" to "{resolved_title}".')
            if not use_hook:
                batch_note_lines.append('Set "is_hook": false on EVERY beat in this batch.')
            batch_note = "\n".join(batch_note_lines)

            validation_errors: list[str] | None = None
            batch_sheet: BeatSheet | None = None
            last_raw = ""

            for attempt in range(2):
                prompt_text = _build_prompt_body(
                    chapter_id=manifest.chapter_id,
                    panels=batch_panels,
                    series_context=series_context,
                    prev_recap=rolling_recap,
                    sheet_refs=[p.name for p in sheet_paths],
                    batch_note=batch_note,
                    validation_errors=validation_errors,
                )
                last_raw = str(vlm.generate(prompt_text, sheet_paths) or "")
                parsed_sheet, errors = _parse_and_validate_batch(last_raw, batch_manifest)
                if not errors and parsed_sheet is not None:
                    batch_sheet = parsed_sheet
                    break
                validation_errors = errors

            if batch_sheet is None:
                batch_sheet = repair_beat_sheet(
                    last_raw,
                    batch_manifest,
                    series_title=resolved_title,
                    prev_recap=rolling_recap,
                    allow_hook=use_hook,
                )
        finally:
            if tmp_obj is not None:
                tmp_obj.cleanup()
            elif temp_sheets_dir is not None and sheets_dir.is_dir():
                shutil.rmtree(sheets_dir, ignore_errors=True)

        if not resolved_title and batch_sheet.series_title.strip():
            resolved_title = batch_sheet.series_title.strip()
        if batch_sheet.chapter_recap.strip():
            rolling_recap = batch_sheet.chapter_recap.strip()
        for pid in batch_sheet.skip_panels:
            if pid not in skip_seen:
                skip_seen.add(pid)
                all_skip.append(pid)
        all_pronunciations.update(batch_sheet.pronunciations)
        for beat in batch_sheet.beats:
            if not use_hook and beat.is_hook:
                beat = beat.model_copy(update={"is_hook": False})
            all_beats.append(beat)

    return BeatSheet(
        series_title=resolved_title,
        chapter_id=manifest.chapter_id,
        chapter_recap=rolling_recap,
        skip_panels=all_skip,
        pronunciations=all_pronunciations,
        beats=_renumber_beats(all_beats),
    )


def _safe_chapter_slug(raw: str, used: set[str]) -> str:
    base = _SAFE_SLUG_RE.sub("_", raw.strip()).strip("._-") or "chapter"
    slug = base
    counter = 2
    while slug in used:
        slug = f"{base}_{counter}"
        counter += 1
    used.add(slug)
    return slug


def run_direct_local(
    source: str,
    output_json: Path,
    *,
    source_id: str | None = None,
    series_title: str = "",
    work_dir: Path | None = None,
    model_id: str = DEFAULT_LOCAL_VLM_MODEL,
    batch_size: int = 12,
    chapter_start: int | None = None,
    chapter_end: int | None = None,
    resume: bool = True,
    vlm: Any | None = None,
) -> Path:
    """Slice chapters compactly and generate checkpointed BeatSheet JSON with a local VLM."""
    out_path = Path(output_json).expanduser().resolve()
    prep_root = (
        Path(work_dir).expanduser().resolve()
        if work_dir is not None
        else (out_path.parent / f".{out_path.stem}_prep")
    )
    prep_root.mkdir(parents=True, exist_ok=True)

    registry = SourceRegistry()
    registry.load_plugins()
    resolved_src = registry.resolve(source, source_id=source_id)
    chapters = resolved_src.list_chapters(source)
    if not chapters:
        raise ValueError(f"No chapters found for source: {source!r}")
    if chapter_start is not None or chapter_end is not None:
        start_idx = max(1, int(chapter_start or 1)) - 1
        end_idx = min(len(chapters), int(chapter_end or len(chapters)))
        chapters = chapters[start_idx:end_idx]
        if not chapters:
            raise ValueError(
                f"Chapter range {chapter_start or 1}-{chapter_end or 'end'} matched 0 chapters."
            )

    series_context = ""
    src_path = Path(source).expanduser()
    if src_path.is_dir() and (src_path / "series_context.md").is_file():
        series_context = (src_path / "series_context.md").read_text(encoding="utf-8")

    # Load existing progress for resume.
    completed_by_id: dict[str, dict[str, Any]] = {}
    if resume and out_path.is_file():
        try:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
            if isinstance(existing, dict):
                existing = [existing]
            if isinstance(existing, list):
                for item in existing:
                    if isinstance(item, dict) and item.get("chapter_id"):
                        completed_by_id[str(item["chapter_id"])] = item
        except Exception as exc:
            logger.warning("Could not read existing beats JSON for resume (%s): %s", out_path, exc)

    ordered_ids = [ch.id for ch in chapters]
    pending_exists = any(cid not in completed_by_id for cid in ordered_ids)

    owns_vlm = vlm is None
    active_vlm = vlm
    rolling_recap = ""
    used_slugs: set[str] = set()
    total = len(chapters)

    try:
        for idx, ch in enumerate(chapters):
            slug = _safe_chapter_slug(ch.id, used_slugs)
            if ch.id in completed_by_id:
                recap = str(completed_by_id[ch.id].get("chapter_recap") or "").strip()
                if recap:
                    rolling_recap = recap
                print(
                    f"[direct-local] ({ch.id}) {idx + 1}/{total} skipped (already in {out_path.name})",
                    flush=True,
                )
                continue

            if active_vlm is None and pending_exists:
                active_vlm = LocalVLMDirector(model_id=model_id)
                active_vlm.load()

            t0 = time.monotonic()
            sliced_dir = prep_root / slug
            manifest_path = sliced_dir / "panel_manifest.json"
            if manifest_path.is_file():
                manifest = PanelManifest.model_validate_json(
                    manifest_path.read_text(encoding="utf-8")
                )
            else:
                ch_dir = resolved_src.fetch_chapter(ch, prep_root / "raw" / slug)
                manifest = slice_chapter(
                    ch_dir,
                    sliced_dir,
                    chapter_id=ch.id,
                    compact_sheets=True,
                )

            sheet = direct_chapter_with_vlm(
                manifest,
                active_vlm,
                series_title=series_title,
                series_context=series_context,
                prev_recap=rolling_recap,
                batch_size=batch_size,
                allow_hook=(idx == 0),
                temp_sheets_dir=sliced_dir / "_vlm_batches",
            )
            if sheet.chapter_recap.strip():
                rolling_recap = sheet.chapter_recap.strip()
            completed_by_id[ch.id] = sheet.model_dump()

            ordered_output = [
                completed_by_id[cid] for cid in ordered_ids if cid in completed_by_id
            ]
            # Preserve any extra chapters that were already in out_path outside current range.
            for cid, item in completed_by_id.items():
                if cid not in ordered_ids:
                    ordered_output.append(item)
            _atomic_write_json(out_path, ordered_output)

            elapsed = time.monotonic() - t0
            print(
                f"[direct-local] ({ch.id}) {idx + 1}/{total} done — "
                f"{len(sheet.beats)} beats, {elapsed:.1f}s",
                flush=True,
            )
    finally:
        if owns_vlm and active_vlm is not None and hasattr(active_vlm, "close"):
            active_vlm.close()

    if not out_path.is_file():
        _atomic_write_json(out_path, [])
    return out_path


__all__ = [
    "DEFAULT_LOCAL_VLM_MODEL",
    "LocalVLMDirector",
    "direct_chapter_with_vlm",
    "repair_beat_sheet",
    "run_direct_local",
]
