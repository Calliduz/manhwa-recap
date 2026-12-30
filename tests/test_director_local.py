"""Tests for compact contact sheets, local VLM director, repair, and CLI wiring."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from manhwa_recap.cli import _build_parser
from manhwa_recap.director import validate_beat_sheet
from manhwa_recap.director_local import (
    direct_chapter_with_vlm,
    repair_beat_sheet,
    run_direct_local,
)
from manhwa_recap.models import ChapterRef, PanelInfo, PanelManifest
from manhwa_recap.slicer import slice_chapter


def _make_panel_image(path: Path, w: int = 400, h: int = 500, color=(40, 100, 180)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((h, w, 3), color, dtype=np.uint8)
    # Add high-contrast stripes so slicer edge-density check keeps the panel.
    for y in range(20, h - 20, 40):
        cv2.line(img, (20, y), (w - 20, y), (240, 240, 245), 3)
    for x in range(30, w - 30, 60):
        cv2.line(img, (x, 20), (x, h - 20), (15, 15, 20), 2)
    cv2.imwrite(str(path), img)
    return path


def _make_manifest(tmp_path: Path, count: int = 5, *, bubble_idx: int | None = None) -> PanelManifest:
    panels: list[PanelInfo] = []
    for i in range(1, count + 1):
        pid = f"{i:03d}_01"
        p = _make_panel_image(tmp_path / f"{pid}.jpg")
        panels.append(
            PanelInfo(
                id=pid,
                path=str(p),
                width=400,
                height=500,
                is_bubble_only=(bubble_idx == i),
            )
        )
    return PanelManifest(chapter_id="Chapter_01", panels=panels)


def test_repair_beat_sheet_fixes_enums_order_bubbles_duplicates_and_hooks(tmp_path):
    manifest = _make_manifest(tmp_path, count=6, bubble_idx=3)
    messy_output = """```json
    {
      "series_title": "",
      "chapter_id": "wrong",
      "chapter_recap": "Hero enters the hall.",
      "skip_panels": ["999_99", "006_01", "006_01"],
      "beats": [
        {
          "id": "x1",
          "panels": ["004_01"],
          "text": "Cold open clash!",
          "mood": "invalid_mood",
          "is_hook": true,
          "camera": "mega_zoom",
          "vfx": "lasers",
          "sfx": ["boom", "impact", "slash", "whoosh"],
          "panel_overrides": {"004_01": {"camera": "punch_in", "vfx": "unknown"}, "bad": {"camera": "pan_up"}}
        },
        {
          "id": "x2",
          "panels": ["004_01", "5-1"],
          "text": "He lunges forward.",
          "mood": "action",
          "is_hook": true
        },
        {
          "id": "x3",
          "panels": ["1_1", "003_01", "002_01", "004_01", "unknown_01"],
          "text": "Back at the start.",
          "mood": "tense",
          "is_hook": true
        }
      ]
    }
    ```"""

    sheet = repair_beat_sheet(
        messy_output,
        manifest,
        series_title="Muscle Joseon",
        prev_recap="Prev recap.",
        allow_hook=True,
    )
    assert sheet.series_title == "Muscle Joseon"
    assert sheet.chapter_id == "Chapter_01"
    assert sheet.chapter_recap == "Hero enters the hall."
    assert validate_beat_sheet(sheet, manifest) == []

    # Only beat 1 may keep is_hook=True
    assert sheet.beats[0].is_hook is True
    assert all(not b.is_hook for b in sheet.beats[1:])
    assert sheet.beats[0].mood == "tense"
    assert sheet.beats[0].camera is None
    assert sheet.beats[0].vfx == "none"
    assert sheet.beats[0].sfx == ["impact", "slash"]
    # Bubble-only panel 003_01 must be in skip_panels, never shown
    assert "003_01" in sheet.skip_panels
    assert all("003_01" not in b.panels for b in sheet.beats if not b.is_hook)


def test_direct_chapter_with_vlm_batches_retries_and_repairs(tmp_path):
    manifest = _make_manifest(tmp_path, count=5)
    calls: list[tuple[str, list[Path]]] = []

    class _FakeVLM:
        def __init__(self):
            self.n = 0

        def generate(self, prompt_text: str, image_paths: list[Path]) -> str:
            calls.append((prompt_text, list(image_paths)))
            self.n += 1
            if self.n == 1:
                # Batch 1 attempt 1: invalid (missing 002_01) -> triggers retry
                return json.dumps(
                    {
                        "series_title": "Test Series",
                        "chapter_id": "Chapter_01",
                        "chapter_recap": "Batch 1 start.",
                        "skip_panels": [],
                        "beats": [{"id": "b1", "panels": ["001_01"], "text": "Hook!", "mood": "action", "is_hook": True}],
                    }
                )
            if self.n == 2:
                # Batch 1 attempt 2: valid
                return json.dumps(
                    {
                        "series_title": "Test Series",
                        "chapter_id": "Chapter_01",
                        "chapter_recap": "After batch 1.",
                        "skip_panels": [],
                        "beats": [
                            {"id": "b1", "panels": ["001_01"], "text": "Hook!", "mood": "action", "is_hook": True},
                            {"id": "b2", "panels": ["002_01"], "text": "Next beat.", "mood": "tense", "is_hook": False},
                        ],
                    }
                )
            # Batch 2 (panels 003_01-005_01): intentionally return invalid mood/missing panel on both attempts -> repair kicks in
            return json.dumps(
                {
                    "series_title": "Test Series",
                    "chapter_id": "Chapter_01",
                    "chapter_recap": "End of chapter.",
                    "skip_panels": [],
                    "beats": [
                        {"id": "b1", "panels": ["003_01"], "text": "Second batch beat.", "mood": "nope", "is_hook": True}
                    ],
                }
            )

    sheet = direct_chapter_with_vlm(
        manifest,
        _FakeVLM(),
        series_title="Test Series",
        batch_size=2,
        allow_hook=True,
        temp_sheets_dir=tmp_path / "tmp_sheets",
    )
    assert validate_beat_sheet(sheet, manifest) == []
    assert sheet.chapter_recap == "End of chapter."
    assert sheet.beats[0].is_hook is True
    assert all(not b.is_hook for b in sheet.beats[1:])
    # Verify batch 2 received rolling recap from batch 1
    assert "After batch 1." in calls[2][0]
    # Verify temp batch sheets were cleaned up
    assert not any((tmp_path / "tmp_sheets").glob("batch_*"))


def test_run_direct_local_checkpoints_and_resumes(tmp_path, monkeypatch):
    ch1_dir = tmp_path / "src" / "Chapter_01"
    ch2_dir = tmp_path / "src" / "Chapter_02"
    _make_panel_image(ch1_dir / "001.png")
    _make_panel_image(ch2_dir / "001.png")

    class _FakeSource:
        def list_chapters(self, uri):
            return [
                ChapterRef(id="Chapter_01", title="Ch 1", uri=str(ch1_dir), source_id="local_folder"),
                ChapterRef(id="Chapter_02", title="Ch 2", uri=str(ch2_dir), source_id="local_folder"),
            ]

        def fetch_chapter(self, ref, dest):
            return Path(ref.uri)

    class _FakeRegistry:
        def load_plugins(self):
            return None

        def resolve(self, uri, source_id=None):
            return _FakeSource()

    monkeypatch.setattr("manhwa_recap.director_local.SourceRegistry", _FakeRegistry)

    seen_prompts: list[str] = []

    class _FakeVLM:
        def generate(self, prompt_text: str, image_paths: list[Path]) -> str:
            seen_prompts.append(prompt_text)
            assert image_paths and all(p.is_file() for p in image_paths)
            return json.dumps(
                {
                    "series_title": "Muscle Joseon",
                    "chapter_id": "ignored",
                    "chapter_recap": "Ch2 recap.",
                    "skip_panels": [],
                    "beats": [
                        {
                            "id": "b01",
                            "panels": ["001_01"],
                            "text": "Hero strikes in chapter 2.",
                            "mood": "action",
                            "is_hook": False,
                        }
                    ],
                }
            )

    out_json = tmp_path / "beats.json"
    # Pre-seed Chapter_01 so resume skips it and forwards its recap to Chapter_02
    out_json.write_text(
        json.dumps(
            [
                {
                    "series_title": "Muscle Joseon",
                    "chapter_id": "Chapter_01",
                    "chapter_recap": "Seeded Ch1 recap.",
                    "skip_panels": [],
                    "pronunciations": {},
                    "beats": [
                        {
                            "id": "b01",
                            "panels": ["001_01"],
                            "text": "Opening hook.",
                            "mood": "tense",
                            "is_hook": True,
                        }
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )

    result_path = run_direct_local(
        str(tmp_path / "src"),
        out_json,
        series_title="Muscle Joseon",
        work_dir=tmp_path / "prep",
        resume=True,
        vlm=_FakeVLM(),
    )
    assert result_path == out_json.resolve()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert [c["chapter_id"] for c in data] == ["Chapter_01", "Chapter_02"]
    assert len(seen_prompts) == 1
    assert "Seeded Ch1 recap." in seen_prompts[0]


def test_slice_chapter_compact_sheets_smaller_than_default(tmp_path):
    in_dir = tmp_path / "in"
    for i in range(1, 5):
        _make_panel_image(in_dir / f"{i:03d}.png", w=900, h=1200)

    default_manifest = slice_chapter(in_dir, tmp_path / "out_default", "ch1", compact_sheets=False)
    compact_manifest = slice_chapter(in_dir, tmp_path / "out_compact", "ch1", compact_sheets=True)

    assert len(default_manifest.panels) == len(compact_manifest.panels)
    default_bytes = sum(Path(p).stat().st_size for p in default_manifest.sheets)
    compact_bytes = sum(Path(p).stat().st_size for p in compact_manifest.sheets)
    assert compact_bytes < default_bytes


def test_cli_direct_local_and_compact_sheets_flags():
    parser = _build_parser()
    args_prep = parser.parse_args(["prep-prompt", "series_dir", "--compact-sheets"])
    assert args_prep.command == "prep-prompt"
    assert args_prep.compact_sheets is True

    args_local = parser.parse_args(
        [
            "direct-local",
            "series_dir",
            "-o",
            "beats.json",
            "--series-title",
            "Muscle Joseon",
            "--batch-size",
            "8",
            "--no-resume",
        ]
    )
    assert args_local.command == "direct-local"
    assert args_local.output == "beats.json"
    assert args_local.series_title == "Muscle Joseon"
    assert args_local.batch_size == 8
    assert args_local.resume is False
