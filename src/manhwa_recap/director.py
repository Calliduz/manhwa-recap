"""Stage 2: Multi-chapter scene director, glossary, and pronunciation overrides."""

from __future__ import annotations

import json
import mimetypes
from pathlib import Path
import re
from typing import Any, get_args

from pydantic import ValidationError

from manhwa_recap.models import (
    Beat,
    BeatSheet,
    CameraMove,
    Mood,
    PanelInfo,
    PanelManifest,
    SfxCue,
    VfxName,
)

_TONE_TAG_RE = re.compile(r"\[[a-zA-Z0-9_\s-]+\]")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"[ \t]+([,.;:!?])")
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```$", re.DOTALL | re.IGNORECASE)

AI_STUDIO_VOICE_STYLE_PROMPT = (
    "Read aloud as an energetic, fast-paced YouTube manhwa recap narrator. "
    "Keep a brisk, punchy rhythm (~1.15x normal speed) with minimal pauses between sentences, "
    "sharp urgency on the opening hook and fight scenes, and a crisp drop in tone on major reveals. "
    "Never drag out sentences or sound slow."
)


def _read_pronunciations_file(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Pronunciation file must contain a JSON object: {path}")
    return {
        str(k): str(v)
        for k, v in raw.items()
        if str(k).strip()
    }


def load_pronunciations(
    series_dir: Path | None,
    extra_path: Path | None = None,
    beat_sheet: BeatSheet | None = None,
) -> dict[str, str]:
    """Merge pronunciation overrides from series_dir, extra_path, and beat_sheet.

    Precedence (lowest to highest):
    1. ``<series_dir>/pronunciations.json`` (if present)
    2. ``extra_path`` JSON (if present)
    3. ``beat_sheet.pronunciations`` (if provided)
    """
    merged: dict[str, str] = {}
    if series_dir is not None:
        merged.update(_read_pronunciations_file(Path(series_dir) / "pronunciations.json"))
    if extra_path is not None:
        merged.update(_read_pronunciations_file(Path(extra_path)))
    if beat_sheet is not None:
        for key, value in beat_sheet.pronunciations.items():
            if key.strip():
                merged[key] = value
    return merged


def apply_pronunciations(text: str, mapping: dict[str, str]) -> str:
    """Apply case-insensitive word-boundary substitutions longest-key-first in one pass."""
    cleaned = {k: v for k, v in mapping.items() if k and k.strip()}
    if not cleaned or not text:
        return text

    lookup = {k.lower(): v for k, v in cleaned.items()}
    ordered_keys = sorted(cleaned.keys(), key=len, reverse=True)
    pattern = re.compile(
        r"(?<!\w)(?:" + "|".join(re.escape(k) for k in ordered_keys) + r")(?!\w)",
        re.IGNORECASE,
    )
    return pattern.sub(lambda match: lookup[match.group(0).lower()], text)


def strip_tone_tags(text: str) -> str:
    """Remove inline bracket tone tags (e.g. ``[whispering]``) without leaving extra spaces."""
    if not text:
        return ""
    without_tags = _TONE_TAG_RE.sub("", text)
    cleaned_lines: list[str] = []
    for line in without_tags.splitlines():
        collapsed = _MULTI_SPACE_RE.sub(" ", line)
        collapsed = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", collapsed)
        cleaned_lines.append(collapsed.strip())
    return "\n".join(cleaned_lines).strip()


def export_readable_script(beat_sheet: BeatSheet, out_path: Path) -> Path:
    """Export clean narration text stripped of tone tags for external TTS or recording."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    content = build_readable_script([beat_sheet])
    target.write_text(content, encoding="utf-8")
    return target


def build_readable_script(
    beat_sheets: list[BeatSheet],
    pronunciations: dict[str, str] | None = None,
) -> str:
    """Build clean spoken narration text across one or more BeatSheets for external TTS."""
    paragraphs: list[str] = []
    for sheet in beat_sheets:
        mapping = dict(sheet.pronunciations)
        if pronunciations:
            mapping.update(pronunciations)
        for beat in sheet.beats:
            cleaned = strip_tone_tags(beat.text)
            if mapping:
                cleaned = apply_pronunciations(cleaned, mapping)
            if cleaned:
                paragraphs.append(cleaned)
    return ("\n\n".join(paragraphs) + "\n") if paragraphs else ""


def chunk_readable_script(
    beat_sheets: list[BeatSheet],
    pronunciations: dict[str, str] | None = None,
    chapters_per_chunk: int = 3,
    max_chars: int = 5500,
) -> list[dict[str, Any]]:
    """Split spoken narration across chapters into bite-sized chunks for external TTS tools."""
    limit_ch = max(1, int(chapters_per_chunk))
    limit_chars = max(1, int(max_chars))

    groups: list[tuple[list[str], list[str]]] = []
    cur_ids: list[str] = []
    cur_texts: list[str] = []
    cur_len = 0

    for sheet in beat_sheets:
        text = build_readable_script([sheet], pronunciations=pronunciations).strip()
        add_len = len(text) + (2 if cur_texts and text else 0)
        if cur_ids and (len(cur_ids) >= limit_ch or (cur_len + add_len > limit_chars)):
            groups.append((cur_ids, cur_texts))
            cur_ids = []
            cur_texts = []
            cur_len = 0
            add_len = len(text)
        cur_ids.append(sheet.chapter_id)
        if text:
            cur_texts.append(text)
        cur_len += add_len

    if cur_ids:
        groups.append((cur_ids, cur_texts))

    chunks: list[dict[str, Any]] = []
    for idx, (c_ids, texts) in enumerate(groups, start=1):
        joined = "\n\n".join(texts)
        words = len(joined.split()) if joined else 0
        if len(c_ids) == 1:
            label = f"Part {idx}: {c_ids[0]}"
        else:
            label = f"Part {idx}: {c_ids[0]} – {c_ids[-1]} ({len(c_ids)} ch)"
        chunks.append(
            {
                "index": idx,
                "label": label,
                "chapter_ids": c_ids,
                "characters": len(joined),
                "words": words,
                "est_duration_min": round(words / 150.0, 1) if joined else 0.0,
                "text": (joined + "\n") if joined else "",
            }
        )
    return chunks


def validate_beat_sheet(beat_sheet: BeatSheet, manifest: PanelManifest) -> list[str]:
    """Validate that beat_sheet covers every non-skipped manifest panel once in reading order."""
    errors: list[str] = []
    order_index = {panel.id: idx for idx, panel in enumerate(manifest.panels)}

    skipped: set[str] = set()
    for pid in beat_sheet.skip_panels:
        if pid not in order_index:
            errors.append(f"Unknown panel ID in skip_panels: {pid}")
            continue
        if pid in skipped:
            errors.append(f"Duplicate panel ID in skip_panels: {pid}")
            continue
        skipped.add(pid)

    seen_in_beats: dict[str, str] = {}
    hook_seen: set[str] = set()
    last_index = -1
    last_panel_id = ""

    for beat_idx, beat in enumerate(beat_sheet.beats):
        beat_panel_set = set(beat.panels)
        is_opening_hook = beat_idx == 0 and bool(beat.is_hook)
        for pid in beat.panels:
            if pid not in order_index:
                errors.append(f"Unknown panel ID '{pid}' in beat '{beat.id}'.")
                continue
            if pid in skipped:
                errors.append(f"Panel '{pid}' in beat '{beat.id}' is also listed in skip_panels.")
            if is_opening_hook:
                hook_seen.add(pid)
                continue
            if pid in seen_in_beats:
                errors.append(
                    f"Duplicate panel ID '{pid}' in beat '{beat.id}' "
                    f"(already used in beat '{seen_in_beats[pid]}')."
                )
            else:
                seen_in_beats[pid] = beat.id
                idx = order_index[pid]
                if idx < last_index:
                    errors.append(
                        f"Panel '{pid}' in beat '{beat.id}' is out of reading order "
                        f"(appears after '{last_panel_id}')."
                    )
                else:
                    last_index = idx
                    last_panel_id = pid

        for override_pid in beat.panel_overrides:
            if override_pid not in order_index:
                errors.append(
                    f"Unknown panel ID '{override_pid}' in panel_overrides of beat '{beat.id}'."
                )
            elif override_pid not in beat_panel_set:
                errors.append(
                    f"panel_overrides key '{override_pid}' is not listed in beat '{beat.id}' panels."
                )

    for panel in manifest.panels:
        if panel.id not in seen_in_beats and panel.id not in hook_seen and panel.id not in skipped:
            errors.append(f"Missing panel ID from beats and skip_panels: {panel.id}")

    return errors


def _schema_guide() -> str:
    moods = " | ".join(get_args(Mood))
    cameras = " | ".join(get_args(CameraMove))
    vfx = " | ".join(get_args(VfxName))
    sfx = " | ".join(get_args(SfxCue))
    return (
        "{\n"
        '  "series_title": "string",\n'
        '  "chapter_id": "string",\n'
        '  "chapter_recap": "string (concise rolling summary for continuity)",\n'
        '  "skip_panels": ["panel_id", "..."],\n'
        '  "pronunciations": {"Display Name": "Pho-net-ic"},\n'
        '  "beats": [\n'
        "    {\n"
        '      "id": "b01",\n'
        '      "panels": ["001_01", "001_02"],\n'
        '      "text": "Engaging spoken recap narration (optional inline tags like [whispering], [pause]).",\n'
        f'      "mood": "{moods}",\n'
        '      "is_hook": false,  // set true ONLY on Beat 1 opening hook (flash-forward panel allowed)\n'
        f'      "camera": null | "{cameras}",\n'
        f'      "vfx": "{vfx}",\n'
        f'      "sfx": [],  // optional subset of: {sfx}\n'
        '      "panel_overrides": {"001_02": {"camera": "punch_in", "vfx": "none", "sfx": []}},\n'
        '      "clip_override": null\n'
        "    }\n"
        "  ]\n"
        "}"
    )


def _format_panel_list(panels: list[PanelInfo]) -> str:
    lines: list[str] = []
    for panel in panels:
        card_tag = " [card]" if panel.is_card else ""
        bubble_tag = " [bubble-only: put in skip_panels]" if panel.is_bubble_only else ""
        lines.append(f"- {panel.id} ({panel.width}x{panel.height}){card_tag}{bubble_tag}")
    return "\n".join(lines)


def _build_prompt_body(
    *,
    chapter_id: str,
    panels: list[PanelInfo],
    series_context: str,
    prev_recap: str,
    sheet_refs: list[str] | None = None,
    sheets_dir: Path | str | None = None,
    batch_note: str = "",
    validation_errors: list[str] | None = None,
) -> str:
    sections: list[str] = [
        "You are an expert manhwa recap director creating a tightly paced 9:16 video beat sheet.",
        f"Chapter ID: {chapter_id}",
    ]

    if batch_note.strip():
        sections.append(batch_note.strip())

    if sheet_refs is not None:
        sheet_block = "\n".join(f"- {ref}" for ref in sheet_refs) if sheet_refs else "(no sheets)"
        if sheets_dir is not None:
            resolved_dir = Path(sheets_dir).resolve()
            sections.append(
                f"Contact sheets folder (local path): {resolved_dir}\n"
                f"Contact sheets (attach these images in order):\n{sheet_block}"
            )
        else:
            sections.append(f"Contact sheets (attach these images in order):\n{sheet_block}")

    if series_context.strip():
        sections.append(f"Series context & character glossary:\n{series_context.strip()}")

    if prev_recap.strip():
        sections.append(f"Recap so far:\n{prev_recap.strip()}")

    sections.append(
        "Panels in strict reading order (every panel MUST appear exactly once in `beats` "
        "or in `skip_panels`, and NEVER out of order):\n"
        + _format_panel_list(panels)
    )

    sections.append(
        "Return ONLY valid JSON matching this exact BeatSheet schema:\n"
        + _schema_guide()
    )

    sections.append(
        "Rules:\n"
        "- Cover EVERY panel ID above once, strictly in reading order (except Beat 1 when `is_hook: true`, which may flash-forward to 1-2 peak action/character/reveal panels before Beat 2 starts chronologically).\n"
        "- Put blank/credit/watermark panels in `skip_panels`.\n"
        "- No single-bubble / text-only panels: NEVER show a standalone speech-bubble, narration-box, or text-only panel on screen. Put EVERY panel marked `[bubble-only]` AND any other panel showing only a speech bubble/text box without a character, face, or scene artwork into `skip_panels`. Still read its text and weave the dialogue into narration over the surrounding character/art panels.\n"
        "- If an ultra-tall panel appears split across preview tiles labeled `(1/2)`, `(2/2)`, treat them as one single panel ID.\n"
        "- Mandatory Opening Hook: Beat 1 MUST ALWAYS be a 1-3 second cold-open hook (`\"is_hook\": true`, 5-10 words max, 3-second retention grab). NEVER open with \"In this chapter...\", \"Welcome back...\", chapter banners, title cards, credits, or slow establishing sky/scenery. If the first chronological panels are slow exposition, pull 1-2 high-impact action/character/reveal panels from later in the chapter into Beat 1 (`\"is_hook\": true`, `camera: \"punch_in\"`, `sfx: [\"whoosh\"]` or `[\"impact\"]`), then cut into chronological story panels starting at Beat 2 (the teased panel can still appear in its normal chronological spot).\n"
        "- Fast Storytelling & 1-3s Panel Rule: keep every panel on screen for 1-3 seconds (~4-9 spoken words per panel at brisk recap pace). Write tight, punchy active-voice sentences; summarize dialogue instead of reciting slow back-and-forth line by line; cut filler.\n"
        "- NEVER put a long 15-30 word monologue on a single panel — split narration across 2-4 sequential art panels or condense ruthlessly.\n"
        "- Match rhythm to mood: crisp short clauses (4-8 words) during `action` fights; keep `[pause]` rare (max 1-2 major reveals per chapter).\n"
        "- End the chapter on a sharp cliffhanger or lingering tension hook that pulls viewers into the next chapter.\n"
        "- Keep narration faithful to the artwork and speech bubbles, with smooth transitions.\n"
        "- Sound effects: leave `sfx` empty (`[]`) on most beats. Only use `impact` or `slash` sparingly for major/important moments (heavy hits, weapon clashes, dramatic reveals). Use `whoosh` for crisp scene/panel transitions where appropriate.\n"
        "- Update `chapter_recap` with a concise cumulative summary for the next batch/chapter.\n"
        "- Add phonetic entries to `pronunciations` for tricky character/place names if helpful."
    )

    if validation_errors:
        err_lines = "\n".join(f"- {err}" for err in validation_errors)
        sections.append(
            "Your previous response failed validation. Fix ALL errors below and return corrected JSON:\n"
            + err_lines
        )

    return "\n\n".join(sections)


def export_director_prompt(
    manifest: PanelManifest,
    out_dir: Path,
    series_context: str = "",
    prev_recap: str = "",
    sheet_refs: list[str] | None = None,
    batch_note: str = "",
    sheets_dir: Path | None = None,
) -> Path:
    """Write ``director_prompt.txt`` referencing ``sheets/sheet_XX.jpg`` and absolute local paths."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    resolved_sheets_dir = (
        Path(sheets_dir) if sheets_dir is not None else (target_dir / "sheets")
    ).resolve()
    raw_refs = (
        list(sheet_refs)
        if sheet_refs is not None
        else [f"sheets/{Path(sheet).name}" for sheet in manifest.sheets]
    )
    resolved_refs: list[str] = []
    for rel_ref in raw_refs:
        candidate = (target_dir / rel_ref).resolve()
        abs_sheet = candidate if candidate.exists() else (resolved_sheets_dir / Path(rel_ref).name).resolve()
        resolved_refs.append(f"{rel_ref} ({abs_sheet})")
    prompt_text = _build_prompt_body(
        chapter_id=manifest.chapter_id,
        panels=manifest.panels,
        series_context=series_context,
        prev_recap=prev_recap,
        sheet_refs=resolved_refs,
        sheets_dir=resolved_sheets_dir,
        batch_note=batch_note,
    )
    prompt_path = target_dir / "director_prompt.txt"
    prompt_path.write_text(prompt_text + "\n", encoding="utf-8")
    return prompt_path


def export_combined_director_prompt(
    manifests: list[tuple[str, PanelManifest]],
    out_dir: Path,
    series_context: str = "",
    batch_index: int | None = None,
    batch_total: int | None = None,
    flat_sheet_names: dict[str, list[str]] | None = None,
    sheets_dir: Path | None = None,
) -> Path:
    """Write ``combined_director_prompt.txt`` covering multiple chapters as a JSON array."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    sections: list[str] = [
        f"You are an expert manhwa recap director creating a cohesive, tightly paced 9:16 video beat sheet across {len(manifests)} chapters.",
        "Return ONLY a valid JSON array `[BeatSheet, ...]` with EXACTLY one BeatSheet object per chapter below, in the same chapter order.",
    ]

    if batch_index is not None and batch_total is not None and batch_total > 1:
        sections.append(
            f"Batch {batch_index} of {batch_total} ({len(manifests)} chapters in this batch)."
        )
        if batch_index == 1:
            sections.append(
                "Continuity note: Open Beat 1 of Chapter 1 with an immediate 3-second cold-open hook "
                "(`\"is_hook\": true`, 5-10 words max; flash-forward action/character panel allowed), "
                "and end the final chapter's `chapter_recap` with a concise cumulative summary "
                "so Batch 2 can continue seamlessly."
            )
        else:
            sections.append(
                f"Continuity note: This continues directly from Batch {batch_index - 1} in the "
                "same single-video recap. Set `\"is_hook\": false` on Beat 1. Continue seamlessly "
                "from the previous batch's final `chapter_recap` without re-introducing the story "
                "from scratch. (If starting a fresh chat, paste the previous batch's final "
                "`chapter_recap` right below.)"
            )

    batch_sheets_dir: Path | None = None
    if flat_sheet_names is not None:
        batch_sheets_dir = (
            Path(sheets_dir) if sheets_dir is not None else (target_dir / "sheets")
        ).resolve()
        sections.append(f"Contact sheets folder (local path): {batch_sheets_dir}")

    if series_context.strip():
        sections.append(f"Series context & character glossary:\n{series_context.strip()}")

    sections.append(
        "Each element of the returned JSON array MUST match this exact BeatSheet schema:\n"
        + _schema_guide()
    )

    sections.append(
        "Rules:\n"
        "- Maintain rolling continuity across chapters via `chapter_recap` and natural transitions.\n"
        "- Cover EVERY panel ID in each chapter once, strictly in reading order (except Beat 1 of the opening chapter when `is_hook: true`, which may flash-forward to 1-2 peak action/character/reveal panels).\n"
        "- Put blank/credit/watermark panels in `skip_panels`.\n"
        "- No single-bubble / text-only panels: NEVER show a standalone speech-bubble, narration-box, or text-only panel on screen. Put EVERY panel marked `[bubble-only]` AND any other panel showing only a speech bubble/text box without a character, face, or scene artwork into `skip_panels`. Still read its text and weave the dialogue into narration over the surrounding character/art panels.\n"
        "- If an ultra-tall panel appears split across preview tiles labeled `(1/2)`, `(2/2)`, treat them as one single panel ID.\n"
        "- Mandatory Opening Hook (first chapter of video / Batch 1): Beat 1 MUST ALWAYS be a 1-3 second cold-open hook (`\"is_hook\": true`, 5-10 words max, 3-second retention grab). NEVER open with \"In this chapter...\", \"Welcome back...\", chapter banners, title cards, credits, or slow establishing sky/scenery. Pull 1-2 high-impact action/character/reveal panels from later in the chapter if the opening panels are slow exposition, then cut into chronological panels starting at Beat 2. For Batch 2+, set `\"is_hook\": false` and continue seamlessly.\n"
        "- Fast Storytelling & 1-3s Panel Rule: keep every panel on screen for 1-3 seconds (~4-9 spoken words per panel at brisk recap pace). Write tight, punchy active-voice sentences; summarize dialogue instead of reciting slow back-and-forth line by line; cut filler. NEVER put a 15-30 word monologue on a single panel.\n"
        "- Match rhythm to mood: crisp short clauses (4-8 words) during `action` fights; keep `[pause]` rare (max 1-2 major reveals per chapter); end each chapter on a sharp cliffhanger hook.\n"
        "- Keep narration faithful to the artwork and speech bubbles.\n"
        "- Sound effects: leave `sfx` empty (`[]`) on most beats. Only use `impact` or `slash` sparingly for major/important moments (heavy hits, weapon clashes, dramatic reveals). Use `whoosh` for crisp scene/panel transitions where appropriate.\n"
        "- Add phonetic entries to `pronunciations` for tricky character/place names if helpful."
    )

    for idx, (slug, manifest) in enumerate(manifests, start=1):
        if flat_sheet_names and slug in flat_sheet_names:
            base_dir = (
                batch_sheets_dir
                if batch_sheets_dir is not None
                else (target_dir / "sheets").resolve()
            )
            sheet_refs = [
                f"sheets/{name} ({(base_dir / name).resolve()})"
                for name in flat_sheet_names[slug]
            ]
            chapter_folder_line = ""
        else:
            chapter_sheets_dir = (target_dir / slug / "sheets").resolve()
            sheet_refs = [
                f"{slug}/sheets/{Path(sheet).name} ({(chapter_sheets_dir / Path(sheet).name).resolve()})"
                for sheet in manifest.sheets
            ]
            chapter_folder_line = f"Contact sheets folder (local path): {chapter_sheets_dir}\n"
        sheet_block = "\n".join(f"  - {ref}" for ref in sheet_refs) if sheet_refs else "  (no sheets)"
        panel_lines = "\n".join(f"  {_format_panel_list([p])}" for p in manifest.panels)
        sections.append(
            f"### Chapter {idx}: {manifest.chapter_id}\n"
            f"{chapter_folder_line}"
            f"Contact sheets:\n{sheet_block}\n"
            f"Panels in reading order ({len(manifest.panels)}):\n{panel_lines}"
        )

    prompt_path = target_dir / "combined_director_prompt.txt"
    prompt_path.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    return prompt_path


def _extract_json_text(raw_text: str) -> str:
    stripped = raw_text.strip()
    match = _CODE_FENCE_RE.match(stripped)
    if match:
        return match.group(1).strip()
    return stripped


def _resolve_panel_image_path(panel: PanelInfo) -> Path:
    if panel.director_path:
        director_p = Path(panel.director_path)
        if director_p.exists():
            return director_p
    full_p = Path(panel.path)
    if full_p.exists():
        return full_p
    raise FileNotFoundError(
        f"Image file not found for panel '{panel.id}' "
        f"(director_path={panel.director_path!r}, path={panel.path!r})."
    )


def _guess_mime_type(path: Path) -> str:
    mime, _ = mimetypes.guess_type(path.name)
    return mime or "image/jpeg"


def _parse_and_validate_batch(
    raw_text: str,
    batch_manifest: PanelManifest,
) -> tuple[BeatSheet | None, list[str]]:
    json_text = _extract_json_text(raw_text)
    try:
        parsed = json.loads(json_text)
    except json.JSONDecodeError as exc:
        return None, [f"Invalid JSON response: {exc.msg} (line {exc.lineno}, col {exc.colno})."]
    try:
        batch_sheet = BeatSheet.model_validate(parsed)
    except ValidationError as exc:
        return None, [f"Schema validation error: {err['msg']}" for err in exc.errors()]
    errors = validate_beat_sheet(batch_sheet, batch_manifest)
    return batch_sheet, errors


def _renumber_beats(beats: list[Beat]) -> list[Beat]:
    width = max(2, len(str(len(beats))))
    return [
        beat.model_copy(update={"id": f"b{idx:0{width}d}"})
        for idx, beat in enumerate(beats, start=1)
    ]


def direct_with_gemini(
    manifest: PanelManifest,
    api_key: str,
    model: str = "gemini-2.5-flash",
    series_context: str = "",
    prev_recap: str = "",
    batch_size: int = 40,
) -> BeatSheet:
    """Direct a chapter using Gemini Flash in batches of ``<= batch_size`` panels.

    Imports ``google.genai`` lazily so non-Gemini workflows and tests work without it installed.
    Retries once per batch on JSON, schema, or coverage/order validation errors.
    """
    cleaned_key = (api_key or "").strip()
    if not cleaned_key:
        raise ValueError(
            "GEMINI_API_KEY is missing or empty. Set GEMINI_API_KEY in your environment or .env "
            "file, or use `manhwa-recap prep-prompt` / `--script beats.json` instead."
        )
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise ImportError(
            "The optional `google-genai` package is required for Gemini directing. "
            'Install it with: pip install "manhwa-recap[director]"'
        ) from exc

    if not manifest.panels:
        return BeatSheet(
            series_title="",
            chapter_id=manifest.chapter_id,
            chapter_recap=prev_recap,
            beats=[],
        )

    client = genai.Client(api_key=cleaned_key)
    config = types.GenerateContentConfig(response_mime_type="application/json")

    rolling_recap = prev_recap
    series_title = ""
    all_beats: list[Beat] = []
    all_skip: list[str] = []
    skip_seen: set[str] = set()
    all_pronunciations: dict[str, str] = {}

    for start in range(0, len(manifest.panels), batch_size):
        batch_panels = manifest.panels[start : start + batch_size]
        batch_manifest = PanelManifest(chapter_id=manifest.chapter_id, panels=batch_panels)

        image_parts: list[Any] = []
        for panel in batch_panels:
            img_path = _resolve_panel_image_path(panel)
            image_parts.append(f"Panel ID: {panel.id}")
            image_parts.append(
                types.Part.from_bytes(
                    data=img_path.read_bytes(),
                    mime_type=_guess_mime_type(img_path),
                )
            )

        validation_errors: list[str] | None = None
        batch_sheet: BeatSheet | None = None

        for attempt in range(2):
            prompt_text = _build_prompt_body(
                chapter_id=manifest.chapter_id,
                panels=batch_panels,
                series_context=series_context,
                prev_recap=rolling_recap,
                validation_errors=validation_errors,
            )
            contents: list[Any] = [prompt_text, *image_parts]
            response = client.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            )
            raw_text = response.text or ""
            batch_sheet, errors = _parse_and_validate_batch(raw_text, batch_manifest)
            if not errors and batch_sheet is not None:
                break
            validation_errors = errors
            if attempt == 1:
                joined = "; ".join(errors)
                raise ValueError(
                    f"Gemini director validation failed after retry for batch "
                    f"{start + 1}-{start + len(batch_panels)}: {joined}"
                )

        assert batch_sheet is not None
        if not series_title and batch_sheet.series_title.strip():
            series_title = batch_sheet.series_title.strip()
        if batch_sheet.chapter_recap.strip():
            rolling_recap = batch_sheet.chapter_recap.strip()
        for pid in batch_sheet.skip_panels:
            if pid not in skip_seen:
                skip_seen.add(pid)
                all_skip.append(pid)
        all_pronunciations.update(batch_sheet.pronunciations)
        all_beats.extend(batch_sheet.beats)

    return BeatSheet(
        series_title=series_title,
        chapter_id=manifest.chapter_id,
        chapter_recap=rolling_recap,
        skip_panels=all_skip,
        pronunciations=all_pronunciations,
        beats=_renumber_beats(all_beats),
    )


__all__ = [
    "AI_STUDIO_VOICE_STYLE_PROMPT",
    "load_pronunciations",
    "apply_pronunciations",
    "strip_tone_tags",
    "build_readable_script",
    "chunk_readable_script",
    "export_readable_script",
    "validate_beat_sheet",
    "export_director_prompt",
    "export_combined_director_prompt",
    "direct_with_gemini",
]
