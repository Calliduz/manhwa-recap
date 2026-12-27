"""Tests for Task 9: PyAV QSV/x264 encoder, checkpointed pipeline, CLI, and drop_chapter.bat."""

from __future__ import annotations

import json
from pathlib import Path
import threading
import types
import sys

import av
import cv2
import numpy as np
import pytest

from manhwa_recap.cli import main as cli_main
from manhwa_recap.encoder import (
    StreamingVideoWriter,
    concat_segments_mux_audio,
    probe_h264_encoder,
    verify_segment_file,
)
from manhwa_recap.models import Beat, BeatSheet, RenderConfig, WordTiming
from manhwa_recap.pipeline import PipelineCancelledError, run_pipeline
from manhwa_recap.tts import SynthesizedBeat


def _write_synthetic_panel(path: Path, color_bgr: tuple[int, int, int] = (200, 120, 60)) -> None:
    img = np.full((900, 400, 3), 40, dtype=np.uint8)
    cv2.rectangle(img, (40, 40), (360, 860), color_bgr, 6)
    # Add uniform black top/bottom gutters so separate strip files slice cleanly per file.
    img[:20, :] = 0
    img[-20:, :] = 0
    cv2.imwrite(str(path), img)


def _write_beat_sheet(path: Path, chapter_id: str, text: str = "Smoke test line.") -> None:
    bs = BeatSheet(
        series_title="Smoke",
        chapter_id=chapter_id,
        chapter_recap=f"Recap for {chapter_id}.",
        beats=[Beat(id="b01", panels=["001_01"], text=text, mood="calm")],
    )
    path.write_text(bs.model_dump_json(), encoding="utf-8")


def test_encoder_qsv_probe_fallback_to_x264(monkeypatch):
    monkeypatch.setattr("manhwa_recap.encoder._try_qsv_one_frame", lambda: False)
    assert probe_h264_encoder("auto") == "libx264"
    assert probe_h264_encoder("qsv") == "libx264"
    assert probe_h264_encoder("x264") == "libx264"


def test_encoder_qsv_probe_caches_when_available(monkeypatch):
    calls = {"n": 0}

    def fake_probe() -> bool:
        calls["n"] += 1
        return True

    monkeypatch.setattr("manhwa_recap.encoder._try_qsv_one_frame", fake_probe)
    assert probe_h264_encoder("auto") == "h264_qsv"
    assert probe_h264_encoder("qsv") == "h264_qsv"
    assert probe_h264_encoder("x264") == "libx264"
    assert calls["n"] == 1


def test_resume_rebuilds_corrupt_segment_only(tmp_path: Path):
    good = tmp_path / "ch01.mp4"
    w = StreamingVideoWriter(good, 360, 640, fps=24, codec="libx264", fast=True)
    for _ in range(12):
        w.write_frame(np.full((640, 360, 3), 50, dtype=np.uint8))
    w.close()
    assert verify_segment_file(good) is True

    bad = tmp_path / "ch02.mp4"
    bad.write_bytes(b"truncated-not-an-mp4")
    assert verify_segment_file(bad) is False


def test_pipeline_resume_skips_intact_and_rebuilds_corrupt_chapter(tmp_path: Path, monkeypatch):
    series = tmp_path / "series"
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for ch_name, color in (("ch01", (200, 100, 50)), ("ch02", (50, 180, 220))):
        ch_dir = series / ch_name
        ch_dir.mkdir(parents=True)
        _write_synthetic_panel(ch_dir / "001.png", color_bgr=color)
        _write_beat_sheet(scripts / f"{ch_name}.json", ch_name, text=f"Line for {ch_name}.")

    work_dir = tmp_path / "work"
    out_mp4 = tmp_path / "joined.mp4"
    cfg = RenderConfig(
        source=str(series),
        output=str(out_mp4),
        work_dir=str(work_dir),
        mode="recap",
        fast=True,
        script_path=str(scripts),
        encoder="x264",
        renderer="cpu",
        resume=True,
    )

    synth_calls: list[str] = []

    def fake_synth(beat_sheet, *a, **k):
        synth_calls.append(beat_sheet.chapter_id)
        return [
            SynthesizedBeat(
                beat_id=beat_sheet.beats[0].id,
                audio_path=tmp_path / f"{beat_sheet.chapter_id}.wav",
                pcm=np.zeros((2, 44100), dtype=np.float32),
                duration_s=1.0,
                words=[],
            )
        ]

    monkeypatch.setattr("manhwa_recap.pipeline.synthesize_chapter", fake_synth)

    first = run_pipeline(cfg)
    assert first.exists() and verify_segment_file(first)
    assert synth_calls == ["ch01", "ch02"]

    ch01_seg = work_dir / "segments" / "ch01.mp4"
    ch02_seg = work_dir / "segments" / "ch02.mp4"
    ch01_mtime_before = ch01_seg.stat().st_mtime_ns
    assert verify_segment_file(ch01_seg) is True
    assert verify_segment_file(ch02_seg) is True

    # Corrupt ch02 segment while keeping its .done marker to simulate mid-write crash/disk fault.
    ch02_seg.write_bytes(b"corrupt-truncated-segment")
    assert verify_segment_file(ch02_seg) is False

    synth_calls.clear()
    second = run_pipeline(cfg)
    assert second.exists() and verify_segment_file(second)
    assert synth_calls == ["ch02"]
    assert ch01_seg.stat().st_mtime_ns == ch01_mtime_before
    assert verify_segment_file(ch02_seg) is True


def test_end_to_end_recap_smoke_render(tmp_path: Path, monkeypatch):
    ch = tmp_path / "ch01"
    ch.mkdir()
    _write_synthetic_panel(ch / "001.png")
    script = tmp_path / "beats.json"
    _write_beat_sheet(script, "ch01", text="Smoke test line.")

    out_mp4 = tmp_path / "out.mp4"
    cfg = RenderConfig(
        source=str(ch),
        output=str(out_mp4),
        mode="recap",
        fast=True,
        script_path=str(script),
        encoder="x264",
        renderer="cpu",
    )
    monkeypatch.setattr(
        "manhwa_recap.pipeline.synthesize_chapter",
        lambda *a, **k: [
            SynthesizedBeat(
                "b01",
                tmp_path / "a.wav",
                np.zeros((2, 44100), dtype=np.float32),
                1.0,
                [],
            )
        ],
    )
    result = run_pipeline(cfg)
    assert result.exists() and verify_segment_file(result)
    srt_path = result.with_suffix(".srt")
    assert srt_path.exists()
    assert "Smoke test line." in srt_path.read_text(encoding="utf-8")


def test_remap_display_words_per_beat_preserves_interior_pause(tmp_path: Path, monkeypatch):
    ch = tmp_path / "ch01"
    ch.mkdir()
    _write_synthetic_panel(ch / "001.png")
    _write_synthetic_panel(ch / "002.png", color_bgr=(60, 180, 90))
    script = tmp_path / "beats.json"
    bs = BeatSheet(
        series_title="Pause",
        chapter_id="ch01",
        chapter_recap="",
        beats=[
            Beat(id="b01", panels=["001_01"], text="Pyo Wol strikes.", mood="tense"),
            Beat(id="b02", panels=["002_01"], text="Silence follows.", mood="calm"),
        ],
    )
    script.write_text(bs.model_dump_json(), encoding="utf-8")

    # Simulate token count mismatch on b01 (4 spoken tokens -> 3 display tokens)
    # and a 2.5s gap before b02 starts.
    def fake_synth(*a, **k):
        return [
            SynthesizedBeat(
                beat_id="b01",
                audio_path=tmp_path / "b01.wav",
                pcm=np.zeros((2, int(44100 * 1.2)), dtype=np.float32),
                duration_s=1.2,
                words=[
                    WordTiming(text="Pyoh", start=0.0, end=0.25),
                    WordTiming(text="Wohl", start=0.25, end=0.5),
                    WordTiming(text="one", start=0.5, end=0.8),
                    WordTiming(text="strikes.", start=0.8, end=1.1),
                ],
            ),
            SynthesizedBeat(
                beat_id="b02",
                audio_path=tmp_path / "b02.wav",
                pcm=np.zeros((2, int(44100 * 3.5)), dtype=np.float32),
                duration_s=3.5,
                words=[
                    WordTiming(text="Silence", start=2.5, end=2.9),
                    WordTiming(text="follows.", start=2.9, end=3.4),
                ],
            ),
        ]

    monkeypatch.setattr("manhwa_recap.pipeline.synthesize_chapter", fake_synth)

    out_mp4 = tmp_path / "pause.mp4"
    cfg = RenderConfig(
        source=str(ch),
        output=str(out_mp4),
        mode="recap",
        fast=True,
        script_path=str(script),
        encoder="x264",
        renderer="cpu",
    )
    run_pipeline(cfg)
    srt_text = out_mp4.with_suffix(".srt").read_text(encoding="utf-8")
    assert "Pyo Wol strikes." in srt_text
    assert "Silence follows." in srt_text
    # Beat 2 starts at 1.2 + 2.5 = 3.7s, NOT stretched back to ~1.5s across the pause.
    assert "00:00:03,700" in srt_text


def test_cancel_event_stops_cleanly_without_done_marker(tmp_path: Path, monkeypatch):
    ch = tmp_path / "ch01"
    ch.mkdir()
    _write_synthetic_panel(ch / "001.png")
    script = tmp_path / "beats.json"
    _write_beat_sheet(script, "ch01")

    cancel = threading.Event()
    cancel.set()

    work_dir = tmp_path / "work"
    out_mp4 = tmp_path / "cancelled.mp4"
    cfg = RenderConfig(
        source=str(ch),
        output=str(out_mp4),
        work_dir=str(work_dir),
        mode="recap",
        fast=True,
        script_path=str(script),
        encoder="x264",
        renderer="cpu",
    )
    monkeypatch.setattr(
        "manhwa_recap.pipeline.synthesize_chapter",
        lambda *a, **k: [
            SynthesizedBeat(
                "b01",
                tmp_path / "a.wav",
                np.zeros((2, 44100), dtype=np.float32),
                1.0,
                [],
            )
        ],
    )
    with pytest.raises(PipelineCancelledError):
        run_pipeline(cfg, cancel_event=cancel)
    assert not out_mp4.exists()
    assert not (work_dir / "segments" / "ch01.done").exists()


def test_concat_segments_mux_audio_produces_valid_av_mp4(tmp_path: Path):
    segs: list[Path] = []
    for idx, shade in enumerate((40, 140), start=1):
        seg = tmp_path / f"s{idx}.mp4"
        with StreamingVideoWriter(seg, 360, 640, fps=24, codec="libx264", fast=True) as w:
            for _ in range(12):
                w.write_frame(np.full((640, 360, 3), shade, dtype=np.uint8))
        segs.append(seg)

    t = np.linspace(0.0, 1.0, 44100, endpoint=False, dtype=np.float32)
    tone = 0.2 * np.sin(2.0 * np.pi * 440.0 * t)
    audio = np.stack([tone, tone], axis=0)

    out_mp4 = tmp_path / "muxed.mp4"
    res = concat_segments_mux_audio(segs, audio, out_mp4, sr=44100, faststart=True)
    assert res == out_mp4 and out_mp4.exists()

    with av.open(str(out_mp4)) as c:
        assert len(c.streams.video) == 1
        assert len(c.streams.audio) == 1
        v_frames = sum(1 for _ in c.decode(video=0))
        assert v_frames == 24


def test_cli_sources_voices_pronunciations_and_lazy_ui(tmp_path: Path, capsys, monkeypatch):
    # sources subcommand
    assert cli_main(["sources"]) == 0
    out_sources = capsys.readouterr().out
    assert "local_folder" in out_sources
    assert "archive" in out_sources
    assert "opds" in out_sources

    # voices subcommand
    assert cli_main(["voices", "--provider", "kokoro"]) == 0
    out_voices = capsys.readouterr().out
    assert "af_heart" in out_voices

    # Explicit --pronunciations pointing to a missing file must fail clearly.
    ch = tmp_path / "ch01"
    ch.mkdir()
    missing_pron = tmp_path / "does_not_exist.json"
    code = cli_main(["render", str(ch), "--pronunciations", str(missing_pron)])
    assert code != 0
    err = capsys.readouterr().err
    assert "pronunciations" in err.lower() or "not found" in err.lower()

    # Lazy UI import inside `ui` subcommand
    captured = {}
    fake_ui_mod = types.ModuleType("manhwa_recap.ui")
    fake_server_mod = types.ModuleType("manhwa_recap.ui.server")

    def fake_launch_ui(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
        captured["host"] = host
        captured["port"] = port
        captured["open_browser"] = open_browser

    fake_server_mod.launch_ui = fake_launch_ui  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "manhwa_recap.ui", fake_ui_mod)
    monkeypatch.setitem(sys.modules, "manhwa_recap.ui.server", fake_server_mod)
    assert cli_main(["ui", "--host", "127.0.0.1", "--port", "9001", "--no-browser"]) == 0
    assert captured == {"host": "127.0.0.1", "port": 9001, "open_browser": False}


def test_drop_chapter_bat_exists_and_calls_render():
    repo_root = Path(__file__).resolve().parent.parent
    bat = repo_root / "drop_chapter.bat"
    assert bat.exists()
    content = bat.read_text(encoding="utf-8")
    assert "manhwa-recap render" in content
    assert "%~1" in content
    assert "pause" in content.lower()
