"""Tests for pre-flight storage estimation and disk-space gating."""

from __future__ import annotations

import json
import os
from collections import namedtuple
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from manhwa_recap import pipeline as pipeline_mod
from manhwa_recap.models import Beat, BeatSheet, ChapterRef, PanelManifest, RenderConfig
from manhwa_recap.storage import (
    InsufficientDiskSpaceError,
    drive_mount_for,
    ensure_sufficient_storage,
    estimate_bulk_storage,
    estimate_mux_storage,
    estimate_prep_prompt_storage,
    estimate_render_storage,
    format_bytes,
    scan_work_checkpoints,
)

_Usage = namedtuple("usage", ["total", "used", "free"])


def _gb(val: float) -> int:
    return int(val * 1024 * 1024 * 1024)


def _mb(val: float) -> int:
    return int(val * 1024 * 1024)


def test_format_bytes_and_drive_mount(tmp_path):
    assert format_bytes(0) == "0 B"
    assert format_bytes(512) == "512 B"
    assert format_bytes(1024 * 5) == "5.0 KB"
    assert format_bytes(1024 * 1024 * 545) == "545 MB"
    assert format_bytes(int(4.43 * 1024**3)) == "4.43 GB"

    mount = drive_mount_for(tmp_path / "does_not_exist" / "out.mp4")
    assert mount
    if os.name == "nt":
        assert mount.endswith("\\")
        assert mount[1] == ":"


def test_estimate_render_storage_quality_and_speed(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "manhwa_recap.storage.shutil.disk_usage",
        lambda _: _Usage(_gb(100), _gb(50), _gb(50)),
    )
    cfg_hq = RenderConfig(source=str(tmp_path), fast=False, voice_speed=1.0)
    cfg_fast = RenderConfig(source=str(tmp_path), fast=True, voice_speed=1.0)
    cfg_quick = RenderConfig(source=str(tmp_path), fast=False, voice_speed=1.4)

    est_hq = estimate_render_storage(
        cfg_hq, chapter_count=5, output_path=tmp_path / "out.mp4", work_dir=tmp_path / ".work"
    )
    est_fast = estimate_render_storage(
        cfg_fast, chapter_count=5, output_path=tmp_path / "out.mp4", work_dir=tmp_path / ".work"
    )
    est_quick = estimate_render_storage(
        cfg_quick, chapter_count=5, output_path=tmp_path / "out.mp4", work_dir=tmp_path / ".work"
    )

    assert est_hq.precision == "estimated"
    assert est_hq.sufficient is True
    assert est_hq.status == "ok"
    assert est_hq.required_bytes > est_fast.required_bytes
    assert est_hq.required_bytes > est_quick.required_bytes


def test_estimate_render_storage_script_extrapolation(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "manhwa_recap.storage.shutil.disk_usage",
        lambda _: _Usage(_gb(100), _gb(50), _gb(50)),
    )
    script = tmp_path / "beats.json"
    sheets = [
        {
            "series_title": "Demo",
            "chapter_id": f"ch{i}",
            "beats": [{"beat_id": "b1", "text": "[tense] " + ("Word " * 300)}],
        }
        for i in range(1, 3)
    ]
    script.write_text(json.dumps(sheets), encoding="utf-8")

    cfg = RenderConfig(source=str(tmp_path), script_path=str(script), voice_speed=1.0)
    est = estimate_render_storage(
        cfg, chapter_count=2, output_path=tmp_path / "out.mp4", work_dir=tmp_path / ".work"
    )
    assert est.precision == "extrapolated"
    assert est.action == "render"
    assert est.output_bytes > 0
    assert est.work_remaining_bytes > 0


def test_estimate_render_storage_partial_and_full_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "manhwa_recap.storage.shutil.disk_usage",
        lambda _: _Usage(_gb(100), _gb(90), _gb(10)),
    )
    cfg = RenderConfig(source=str(tmp_path), resume=True)

    # Partial resume: 2/10 done
    partial = estimate_render_storage(
        cfg,
        chapter_count=10,
        output_path=tmp_path / "out.mp4",
        work_dir=tmp_path / ".work",
        completed_chapters=2,
        completed_segment_bytes=_mb(160),
        completed_duration_s=240.0,
    )
    assert partial.precision == "extrapolated"
    assert partial.action == "render"
    assert partial.completed_chapters == 2
    assert partial.remaining_chapters == 8
    assert partial.work_remaining_bytes > 0

    # Full mastering-only resume: 50/50 done (~3.87 GB segments)
    full = estimate_render_storage(
        cfg,
        chapter_count=50,
        output_path=tmp_path / "out.mp4",
        work_dir=tmp_path / ".work",
        completed_chapters=50,
        completed_segment_bytes=int(3.87 * 1024**3),
        completed_duration_s=6000.0,
    )
    assert full.precision == "exact"
    assert full.action == "mux"
    assert full.work_remaining_bytes == 0
    assert full.remaining_chapters == 0
    assert full.sufficient is True


def test_separate_drives_and_insufficient_error(tmp_path, monkeypatch):
    fake_usage = {
        "C:\\": _Usage(_gb(100), _gb(99), _gb(1)),
        "D:\\": _Usage(_gb(500), _gb(100), _gb(400)),
    }

    def _fake_mount(path: Path) -> str:
        s = str(path)
        return "D:\\" if s.upper().startswith("D:") else "C:\\"

    def _fake_disk_usage(path: Path):
        m = _fake_mount(path)
        return fake_usage[m]

    monkeypatch.setattr("manhwa_recap.storage.drive_mount_for", _fake_mount)
    monkeypatch.setattr("manhwa_recap.storage.shutil.disk_usage", _fake_disk_usage)

    cfg = RenderConfig(source=str(tmp_path), resume=True)
    # Output on D: (plenty free), work remaining = 0 -> OK!
    ok_est = estimate_render_storage(
        cfg,
        chapter_count=50,
        output_path=Path("D:/Videos/out.mp4"),
        work_dir=Path("C:/work"),
        completed_chapters=50,
        completed_segment_bytes=int(3.5 * 1024**3),
        completed_duration_s=5000.0,
    )
    assert ok_est.sufficient is True
    assert len(ok_est.drives) == 1
    assert ok_est.drives[0].mount == "D:\\"

    # Output on C: (only 1 GB free) -> InsufficientDiskSpaceError!
    bad_est = estimate_render_storage(
        cfg,
        chapter_count=50,
        output_path=Path("C:/Videos/out.mp4"),
        work_dir=Path("C:/work"),
        completed_chapters=50,
        completed_segment_bytes=int(3.5 * 1024**3),
        completed_duration_s=5000.0,
    )
    assert bad_est.sufficient is False
    assert bad_est.status == "insufficient"
    with pytest.raises(InsufficientDiskSpaceError) as exc_info:
        ensure_sufficient_storage(bad_est, stage="preflight")
    err = exc_info.value
    assert "C:\\" in str(err)
    assert "short" in str(err).lower()
    assert err.to_dict()["stage"] == "preflight"


def test_estimate_bulk_storage_clean_work_difference(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "manhwa_recap.storage.shutil.disk_usage",
        lambda _: _Usage(_gb(100), _gb(20), _gb(80)),
    )
    cfg = RenderConfig(source=str(tmp_path))
    e1 = estimate_render_storage(
        cfg, chapter_count=3, output_path=tmp_path / "a.mp4", work_dir=tmp_path / ".a"
    )
    e2 = estimate_render_storage(
        cfg, chapter_count=3, output_path=tmp_path / "b.mp4", work_dir=tmp_path / ".b"
    )

    bulk_clean = estimate_bulk_storage([(e1, True), (e2, True)])
    bulk_keep = estimate_bulk_storage([(e1, False), (e2, False)])

    assert bulk_clean.action == "bulk"
    assert bulk_clean.output_bytes == e1.output_bytes + e2.output_bytes
    assert bulk_keep.output_bytes == e1.output_bytes + e2.output_bytes
    assert bulk_clean.work_remaining_bytes == max(e1.work_remaining_bytes, e2.work_remaining_bytes)
    assert bulk_keep.work_remaining_bytes == e1.work_remaining_bytes + e2.work_remaining_bytes
    assert bulk_keep.required_bytes > bulk_clean.required_bytes


def test_estimate_prep_and_mux_and_scan_checkpoints(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "manhwa_recap.storage.shutil.disk_usage",
        lambda _: _Usage(_gb(100), _gb(50), _gb(50)),
    )
    prep = estimate_prep_prompt_storage(4, tmp_path / "prep", source_bytes=_mb(40))
    assert prep.action == "prep_prompt"
    assert prep.sufficient is True
    assert prep.work_remaining_bytes > _mb(200)

    seg_dir = tmp_path / "work" / "segments"
    seg_dir.mkdir(parents=True)
    seg_mp4 = seg_dir / "ch1.mp4"
    seg_mp4.write_bytes(b"0" * _mb(10))
    (seg_dir / "ch1.meta.json").write_text(json.dumps({"duration_s": 120.5}), encoding="utf-8")
    (seg_dir / "ch1.done").write_text("ok", encoding="utf-8")
    # Corrupt entry should be skipped cleanly
    (seg_dir / "ch2.mp4").write_bytes(b"1" * 100)
    (seg_dir / "ch2.meta.json").write_text("{bad json", encoding="utf-8")
    (seg_dir / "ch2.done").write_text("ok", encoding="utf-8")

    cnt, seg_bytes, dur = scan_work_checkpoints(tmp_path / "work")
    assert cnt == 1
    assert seg_bytes == _mb(10)
    assert dur == pytest.approx(120.5)

    mux = estimate_mux_storage([seg_mp4], 120.5, tmp_path / "out.mp4")
    assert mux.action == "mux"
    assert mux.precision == "exact"
    assert mux.sufficient is True


def test_run_pipeline_preflight_blocks_before_fetch(tmp_path, monkeypatch):
    fetch_called = False
    slice_called = False

    class _FakeSource:
        def list_chapters(self, uri):
            return [ChapterRef(id="ch1", title="Chapter 1", source_id="local_folder", uri=uri)]

        def fetch_chapter(self, ch, dest):
            nonlocal fetch_called
            fetch_called = True
            return dest

    class _FakeRegistry:
        def load_plugins(self):
            return None

        def resolve(self, uri, source_id=None):
            return _FakeSource()

    def _fake_slice(*args, **kwargs):
        nonlocal slice_called
        slice_called = True
        raise AssertionError("slice_chapter should not be called when preflight fails")

    monkeypatch.setattr(pipeline_mod, "SourceRegistry", _FakeRegistry)
    monkeypatch.setattr(pipeline_mod, "slice_chapter", _fake_slice)
    monkeypatch.setattr(pipeline_mod, "probe_h264_encoder", lambda enc: "libx264")
    monkeypatch.setattr(
        "manhwa_recap.storage.shutil.disk_usage",
        lambda _: _Usage(_gb(100), _gb(99.95), _mb(50)),
    )

    work_dir = tmp_path / "blocked_work"
    cfg = RenderConfig(
        source=str(tmp_path),
        output=str(tmp_path / "out.mp4"),
        work_dir=str(work_dir),
    )
    with pytest.raises(InsufficientDiskSpaceError) as exc_info:
        pipeline_mod.run_pipeline(cfg)
    assert exc_info.value.stage == "preflight"
    assert fetch_called is False
    assert slice_called is False
    assert not work_dir.exists()


def test_run_pipeline_skip_storage_check_and_stage6_mux_gate(tmp_path, monkeypatch):
    img = tmp_path / "p1.png"
    img.write_bytes(b"img")
    script = tmp_path / "beats.json"
    script.write_text(
        json.dumps(
            {
                "series_title": "S",
                "chapter_id": "ch1",
                "beats": [
                    {
                        "beat_id": "b1",
                        "text": "Hero strikes.",
                        "panel_ids": ["001_01"],
                        "mood": "action",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    class _FakeSource:
        def list_chapters(self, uri):
            return [ChapterRef(id="ch1", title="Chapter 1", source_id="local_folder", uri=uri)]

        def fetch_chapter(self, ch, dest):
            dest.mkdir(parents=True, exist_ok=True)
            return dest

    class _FakeRegistry:
        def load_plugins(self):
            return None

        def resolve(self, uri, source_id=None):
            return _FakeSource()

    def _fake_slice(ch_input, out_dir, chapter_id, build_director_assets=True):
        out_dir.mkdir(parents=True, exist_ok=True)
        return PanelManifest(
            chapter_id=chapter_id,
            panels=[],
            sheets=[],
        )

    concat_called = False

    def _fake_concat(*args, **kwargs):
        nonlocal concat_called
        concat_called = True
        return Path(args[2])

    monkeypatch.setattr(pipeline_mod, "SourceRegistry", _FakeRegistry)
    monkeypatch.setattr(pipeline_mod, "slice_chapter", _fake_slice)
    monkeypatch.setattr(pipeline_mod, "probe_h264_encoder", lambda enc: "libx264")
    monkeypatch.setattr(pipeline_mod, "concat_segments_mux_audio", _fake_concat)
    monkeypatch.setattr(pipeline_mod, "verify_segment_file", lambda p: True)
    monkeypatch.setattr(pipeline_mod, "build_mood_reactive_bgm", lambda *a, **k: np.zeros((2, 100), dtype=np.float32))
    monkeypatch.setattr(pipeline_mod, "master_audio_mix", lambda *a, **k: np.zeros((2, 100), dtype=np.float32))

    # Build a pre-existing valid checkpoint so we reach Stage 6 cleanly
    work_dir = tmp_path / "work"
    seg_dir = work_dir / "segments"
    aud_dir = work_dir / "audio"
    seg_dir.mkdir(parents=True)
    aud_dir.mkdir(parents=True)
    seg_mp4 = seg_dir / "ch1.mp4"
    seg_mp4.write_bytes(b"0" * _mb(50))
    voice_npy = aud_dir / "ch1_voice.npy"
    np.save(str(voice_npy), np.zeros((2, 44100), dtype=np.float32))
    (seg_dir / "ch1.meta.json").write_text(
        json.dumps(
            {
                "width": 1080,
                "height": 1920,
                "fps": 24,
                "mode": "recap",
                "captions": True,
                "caption_style": "outline",
                "karaoke": True,
                "codec": "libx264",
                "voice_speed": 1.0,
                "max_panel_s": 3.0,
                "voice_pcm_path": str(voice_npy),
                "duration_s": 1.0,
                "words": [],
                "sfx_events": [],
            }
        ),
        encoding="utf-8",
    )
    (seg_dir / "ch1.done").write_text("ok", encoding="utf-8")

    # Stage 0 passes with 500 MB free, then Stage 6 fails when free space drops to 10 MB
    free_values = iter([_mb(500), _mb(10)])
    monkeypatch.setattr(
        "manhwa_recap.storage.shutil.disk_usage",
        lambda _: _Usage(_gb(100), _gb(99), next(free_values)),
    )

    cfg = RenderConfig(
        source=str(tmp_path),
        output=str(tmp_path / "out.mp4"),
        work_dir=str(work_dir),
        script_path=str(script),
        resume=True,
    )
    with pytest.raises(InsufficientDiskSpaceError) as exc_info:
        pipeline_mod.run_pipeline(cfg)
    assert exc_info.value.stage == "mux"
    assert concat_called is False

    # With skip_storage_check=True, both checks are bypassed
    monkeypatch.setattr(
        "manhwa_recap.storage.shutil.disk_usage",
        lambda _: _Usage(_gb(100), _gb(99.99), _mb(1)),
    )
    cfg_skip = cfg.model_copy(update={"skip_storage_check": True})
    pipeline_mod.run_pipeline(cfg_skip)
    assert concat_called is True
