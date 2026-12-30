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
    monkeypatch.setattr("manhwa_recap.encoder._try_nvenc_one_frame", lambda: False)
    monkeypatch.setattr("manhwa_recap.encoder._try_qsv_one_frame", lambda: False)
    assert probe_h264_encoder("auto") == "libx264"
    assert probe_h264_encoder("nvenc") == "libx264"
    assert probe_h264_encoder("qsv") == "libx264"
    assert probe_h264_encoder("x264") == "libx264"


def test_encoder_qsv_probe_caches_when_available(monkeypatch):
    calls = {"n": 0}

    def fake_probe() -> bool:
        calls["n"] += 1
        return True

    monkeypatch.setattr("manhwa_recap.encoder._try_nvenc_one_frame", lambda: False)
    monkeypatch.setattr("manhwa_recap.encoder._try_qsv_one_frame", fake_probe)
    assert probe_h264_encoder("auto") == "h264_qsv"
    assert probe_h264_encoder("qsv") == "h264_qsv"
    assert probe_h264_encoder("x264") == "libx264"
    assert calls["n"] == 1


def test_encoder_nvenc_preferred_in_auto_and_qsv_skips_nvenc(monkeypatch):
    nvenc_calls = {"n": 0}
    qsv_calls = {"n": 0}

    def fake_nvenc() -> bool:
        nvenc_calls["n"] += 1
        return True

    def fake_qsv() -> bool:
        qsv_calls["n"] += 1
        return True

    monkeypatch.setattr("manhwa_recap.encoder._try_nvenc_one_frame", fake_nvenc)
    monkeypatch.setattr("manhwa_recap.encoder._try_qsv_one_frame", fake_qsv)
    assert probe_h264_encoder("auto") == "h264_nvenc"
    assert probe_h264_encoder("nvenc") == "h264_nvenc"
    assert nvenc_calls["n"] == 1
    assert qsv_calls["n"] == 0
    # Explicit qsv bypasses nvenc
    assert probe_h264_encoder("qsv") == "h264_qsv"
    assert qsv_calls["n"] == 1
    assert nvenc_calls["n"] == 1


def test_encoder_ffmpeg_nvenc_fallback_probe_and_writer(tmp_path: Path, monkeypatch):
    from manhwa_recap import encoder as enc_mod

    monkeypatch.setattr("manhwa_recap.encoder._try_pyav_nvenc_one_frame", lambda: False)
    monkeypatch.setattr("manhwa_recap.encoder._try_ffmpeg_nvenc_one_frame", lambda: "p")
    monkeypatch.setattr("manhwa_recap.encoder._try_qsv_one_frame", lambda: False)
    monkeypatch.setattr("manhwa_recap.encoder.shutil.which", lambda name: "/usr/bin/ffmpeg" if name == "ffmpeg" else None)

    assert probe_h264_encoder("auto") == "h264_nvenc"
    assert enc_mod.nvenc_backend() == "ffmpeg"

    spawned: list[dict] = []

    class _FakeStdin:
        def __init__(self, buf: bytearray):
            self.buf = buf
            self.closed = False

        def write(self, data):
            self.buf.extend(data)

        def close(self):
            self.closed = True

    class _FakeStderr:
        def read(self):
            return b""

        def close(self):
            pass

    class _FakeProc:
        def __init__(self, cmd, **kwargs):
            self.cmd = cmd
            self.buf = bytearray()
            self.stdin = _FakeStdin(self.buf)
            self.stderr = _FakeStderr()
            self.terminated = False
            self.returncode = 0
            # Simulate ffmpeg creating the output .tmp file
            self.out_path = Path(cmd[-1])
            self.out_path.write_bytes(b"fake-mp4")
            spawned.append({"cmd": cmd, "proc": self})

        def wait(self, timeout=None):
            return self.returncode

        def terminate(self):
            self.terminated = True

        def kill(self):
            self.terminated = True

    monkeypatch.setattr("manhwa_recap.encoder.subprocess.Popen", _FakeProc)

    # Normal async write + atomic commit
    out = tmp_path / "nvenc_ffmpeg.mp4"
    with StreamingVideoWriter(out, 64, 64, fps=24, codec="h264_nvenc", fast=False, async_encode=True) as w:
        w.write_frame(np.zeros((64, 64, 4), dtype=np.uint8))
        w.write_frame(np.ones((64, 64, 4), dtype=np.uint8))
    assert out.is_file()
    assert out.read_bytes() == b"fake-mp4"
    assert not out.with_suffix(".mp4.tmp").exists()
    cmd = spawned[0]["cmd"]
    assert "h264_nvenc" in cmd
    assert "rgba" in cmd
    assert len(spawned[0]["proc"].buf) == 2 * 64 * 64 * 4

    # Sync abort terminates ffmpeg and deletes .tmp
    out_abort = tmp_path / "nvenc_abort.mp4"
    w_abort = StreamingVideoWriter(out_abort, 64, 64, fps=24, codec="h264_nvenc", async_encode=False)
    w_abort.write_frame(np.zeros((64, 64, 3), dtype=np.uint8))
    w_abort.abort()
    assert spawned[1]["proc"].terminated is True
    assert "rgb24" in spawned[1]["cmd"]
    assert not out_abort.exists()
    assert not out_abort.with_suffix(".mp4.tmp").exists()


def test_streaming_video_writer_accepts_rgba_sync_and_async(tmp_path: Path):
    for async_mode in (False, True):
        out = tmp_path / f"rgba_{'async' if async_mode else 'sync'}.mp4"
        with StreamingVideoWriter(
            out, 360, 640, fps=24, codec="libx264", fast=True, async_encode=async_mode, queue_size=4
        ) as w:
            for i in range(12):
                frame = np.full((640, 360, 4), (40 + i * 10, 90, 180, 255), dtype=np.uint8)
                w.write_frame(frame)
            assert w.frame_count == 12
        assert out.is_file() and verify_segment_file(out, min_frames=12) is True


def test_cli_encoder_nvenc_argument(tmp_path: Path, monkeypatch):
    ch = tmp_path / "ch01"
    ch.mkdir()
    captured: list[RenderConfig] = []

    def fake_run(cfg: RenderConfig, progress_cb=None):
        captured.append(cfg)
        return tmp_path / "out.mp4"

    monkeypatch.setattr("manhwa_recap.cli.run_pipeline", fake_run)
    assert cli_main(["render", str(ch), "--encoder", "nvenc"]) == 0
    assert len(captured) == 1
    assert captured[0].encoder == "nvenc"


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


def test_byo_audio_gaps_extend_visuals_without_shifting_words(tmp_path: Path, monkeypatch):
    from manhwa_recap.pipeline import _prepare_byo_multi_chapter_audio

    sr = 44100
    total_dur = 6.0
    fake_pcm = np.zeros((2, int(round(total_dur * sr))), dtype=np.float32)

    bs = BeatSheet(
        series_title="Sync",
        chapter_id="ch01",
        chapter_recap="",
        beats=[
            Beat(id="b01", panels=["p1"], text="First line.", mood="calm"),
            Beat(id="b02", panels=["p2"], text="Second line.", mood="tense"),
        ],
    )
    fake_aligned = [
        (
            "ch01::b01",
            0.4,
            2.0,
            [
                WordTiming(text="First", start=0.4, end=1.1),
                WordTiming(text="line.", start=1.1, end=2.0),
            ],
        ),
        (
            "ch01::b02",
            3.5,
            5.0,
            [
                WordTiming(text="Second", start=3.5, end=4.2),
                WordTiming(text="line.", start=4.2, end=5.0),
            ],
        ),
    ]
    monkeypatch.setattr(
        "manhwa_recap.pipeline.decode_audio_stereo_44k",
        lambda path, trim_silence=False: (fake_pcm, total_dur),
    )
    monkeypatch.setattr(
        "manhwa_recap.pipeline.align_byo_audio",
        lambda path, combined_bs, model_size="base.en": fake_aligned,
    )

    out = _prepare_byo_multi_chapter_audio(
        audio_path=tmp_path / "byo.wav",
        whisper_model="base.en",
        chapter_beat_sheets=[("ch01", bs)],
    )
    _pcm, beat_durs, chapter_words = out["ch01"]

    # Contiguous visual timeline covering full [0.0, 6.0] chapter audio
    assert len(beat_durs) == 2
    assert beat_durs[0][0] == "b01" and abs(beat_durs[0][1] - 0.0) < 1e-6 and abs(beat_durs[0][2] - 3.5) < 1e-6
    assert beat_durs[1][0] == "b02" and abs(beat_durs[1][1] - 3.5) < 1e-6 and abs(beat_durs[1][2] - 2.5) < 1e-6
    assert abs(sum(d for _, _, d in beat_durs) - total_dur) < 1e-6

    # Spoken word timings remain exact (not stretched into silence gaps)
    assert [(w.text, round(w.start, 2), round(w.end, 2)) for w in chapter_words] == [
        ("First", 0.4, 1.1),
        ("line.", 1.1, 2.0),
        ("Second", 3.5, 4.2),
        ("line.", 4.2, 5.0),
    ]


def test_render_segment_stamps_captions_at_emitted_frame_and_clears_after_speech(tmp_path: Path):
    from manhwa_recap.models import TimelineSegment
    from manhwa_recap.pipeline import _render_chapter_segment

    panel_path = tmp_path / "panel.png"
    cv2.imwrite(str(panel_path), np.full((640, 360, 3), 24, dtype=np.uint8))

    seg_mp4 = tmp_path / "seg.mp4"
    timeline = [
        TimelineSegment(
            beat_id="b01",
            panel_id="001_01",
            start_frame=0,
            n_frames=24,  # 1.0s visual segment inside a 1.5s chapter (end-padded)
            mood="calm",
            camera="gentle_in",
            vfx="none",
            sfx=[],
            is_card=False,
            panel_path=str(panel_path),
            width=360,
            height=640,
        )
    ]
    words = [
        WordTiming(text="Hello", start=0.05, end=0.55),
        WordTiming(text="world.", start=0.55, end=1.05),
    ]
    cfg = RenderConfig(
        source=str(tmp_path),
        mode="recap",
        fast=True,
        fps=24,
        captions=True,
        karaoke=True,
        renderer="cpu",
        encoder="x264",
    )

    written = _render_chapter_segment(
        cfg=cfg,
        seg_mp4=seg_mp4,
        width=360,
        height=640,
        codec="libx264",
        timeline=timeline,
        chapter_words=words,
        chapter_dur_s=1.5,
        layers={},
        chapter_id="ch01",
        start_clock=0.0,
        emit=lambda _e: None,
        cancel_event=None,
    )
    assert written == 36

    with av.open(str(seg_mp4)) as c:
        frames = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]

    # Lower-third caption safe zone (y = 76%–86%, x = 8%–92%)
    y0, y1 = int(640 * 0.76), int(640 * 0.86)
    x0, x1 = int(360 * 0.08), int(360 * 0.92)
    roi_during = frames[6][y0:y1, x0:x1]   # t = 0.25s (caption active)
    roi_after = frames[30][y0:y1, x0:x1]   # t = 1.25s (trailing silence/pad)

    assert int((roi_during.max(axis=2) > 180).sum()) > 100
    assert int((roi_after.max(axis=2) > 180).sum()) == 0


def test_pipeline_chapter_range_and_multi_chapter_script_array(tmp_path: Path, monkeypatch):
    series = tmp_path / "series"
    scripts_list: list[dict] = []
    for ch_name, color in (("ch01", (200, 100, 50)), ("ch02", (50, 180, 220)), ("ch03", (80, 80, 200))):
        ch_dir = series / ch_name
        ch_dir.mkdir(parents=True)
        _write_synthetic_panel(ch_dir / "001.png", color_bgr=color)
        scripts_list.append(
            BeatSheet(
                series_title="Series",
                chapter_id=ch_name,
                beats=[Beat(id="b01", panels=["001_01"], text=f"Narration for {ch_name}.", mood="calm")],
            ).model_dump()
        )

    array_script = tmp_path / "all_beats.json"
    array_script.write_text(json.dumps(scripts_list), encoding="utf-8")

    synth_calls: list[tuple[str, str | None]] = []

    def fake_synth(beat_sheet, *a, **k):
        synth_calls.append((beat_sheet.chapter_id, k.get("model")))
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

    out_mp4 = tmp_path / "ch2_only.mp4"
    cfg = RenderConfig(
        source=str(series),
        output=str(out_mp4),
        mode="recap",
        fast=True,
        script_path=str(array_script),
        tts_provider="elevenlabs",
        tts_model="eleven_flash_v2_5",
        chapter_start=2,
        chapter_end=2,
        encoder="x264",
        renderer="cpu",
    )
    res = run_pipeline(cfg)
    assert res.exists() and verify_segment_file(res)
    assert synth_calls == [("ch02", "eleven_flash_v2_5")]
    srt_text = out_mp4.with_suffix(".srt").read_text(encoding="utf-8")
    assert "Narration for ch02." in srt_text
    assert "ch01" not in srt_text and "ch03" not in srt_text


def test_mood_matched_transitions_and_blending():
    from manhwa_recap.models import TimelineSegment
    from manhwa_recap.pipeline import _blend_transition_frame, _choose_transition_style

    seg_calm = TimelineSegment(beat_id="b1", panel_id="p1", start_frame=0, n_frames=24, mood="calm", camera="gentle_in")
    seg_action = TimelineSegment(beat_id="b2", panel_id="p2", start_frame=24, n_frames=24, mood="action", camera="punch_in")
    seg_impact = TimelineSegment(beat_id="b3", panel_id="p3", start_frame=48, n_frames=24, mood="tense", sfx=["impact"])
    seg_whoosh_h = TimelineSegment(beat_id="b4", panel_id="p4", start_frame=72, n_frames=24, mood="reveal", camera="drift_right", sfx=["whoosh"])
    seg_whoosh_v = TimelineSegment(beat_id="b5", panel_id="p5", start_frame=96, n_frames=24, mood="reveal", camera="pan_down", sfx=["whoosh"])

    assert _choose_transition_style(seg_calm, seg_calm) == "dissolve"
    assert _choose_transition_style(seg_calm, seg_action) == "cut"
    assert _choose_transition_style(seg_calm, seg_impact) == "cut"
    assert _choose_transition_style(seg_calm, seg_whoosh_h) == "wipe_left"
    assert _choose_transition_style(seg_calm, seg_whoosh_v) == "wipe_up"

    prev_f = np.full((64, 36, 3), 20, dtype=np.uint8)
    cur_f = np.full((64, 36, 3), 220, dtype=np.uint8)

    assert np.array_equal(_blend_transition_frame(prev_f, cur_f, 0, 6, "cut"), cur_f)
    for style in ("dissolve", "wipe_left", "wipe_up"):
        out = _blend_transition_frame(prev_f, cur_f, 2, 6, style)
        assert out.shape == cur_f.shape and out.dtype == np.uint8
        assert 20.0 < float(out.mean()) < 220.0


def test_pipeline_clean_work_removes_work_dir_only_when_enabled(tmp_path: Path, monkeypatch):
    ch = tmp_path / "ch01"
    ch.mkdir()
    _write_synthetic_panel(ch / "001.png", color_bgr=(120, 120, 200))
    script = tmp_path / "beats.json"
    script.write_text(
        BeatSheet(
            series_title="CleanTest",
            chapter_id="ch01",
            beats=[Beat(id="b01", panels=["001_01"], text="Short beat.", mood="calm")],
        ).model_dump_json(),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "manhwa_recap.pipeline.synthesize_chapter",
        lambda beat_sheet, *a, **k: [
            SynthesizedBeat(
                beat_id=beat_sheet.beats[0].id,
                audio_path=tmp_path / "a.wav",
                pcm=np.zeros((2, 44100), dtype=np.float32),
                duration_s=1.0,
                words=[],
            )
        ],
    )

    work_keep = tmp_path / "work_keep"
    out_keep = tmp_path / "keep.mp4"
    run_pipeline(
        RenderConfig(
            source=str(ch),
            output=str(out_keep),
            work_dir=str(work_keep),
            mode="recap",
            fast=True,
            script_path=str(script),
            encoder="x264",
            renderer="cpu",
            clean_work=False,
        )
    )
    assert out_keep.is_file() and work_keep.is_dir()

    work_clean = tmp_path / "work_clean"
    out_clean = tmp_path / "clean.mp4"
    run_pipeline(
        RenderConfig(
            source=str(ch),
            output=str(out_clean),
            work_dir=str(work_clean),
            mode="recap",
            fast=True,
            script_path=str(script),
            encoder="x264",
            renderer="cpu",
            clean_work=True,
        )
    )
    assert out_clean.is_file() and verify_segment_file(out_clean)
    assert not work_clean.exists()


def test_resolve_output_path_handles_directory(tmp_path: Path):
    from manhwa_recap.pipeline import _resolve_output_path

    src = tmp_path / "Chapter_21.cbz"
    src.write_bytes(b"zip")
    out_dir = tmp_path / "Downloads"
    out_dir.mkdir()

    cfg = RenderConfig(source=str(src), output=str(out_dir))
    assert _resolve_output_path(cfg, "ch21") == (out_dir / "Chapter_21_9x16.mp4").resolve()

    explicit_mp4 = out_dir / "custom.mp4"
    cfg_file = RenderConfig(source=str(src), output=str(explicit_mp4))
    assert _resolve_output_path(cfg_file, "ch21") == explicit_mp4.resolve()

    # Remote URI fallback when output is a directory
    cfg_remote = RenderConfig(source="https://example.com/opds/ch21", output=str(out_dir))
    assert _resolve_output_path(cfg_remote, "ch21") == (out_dir / "ch21_9x16.mp4").resolve()


def test_cli_bgm_db_argument(tmp_path: Path, monkeypatch):
    ch = tmp_path / "ch01"
    ch.mkdir()
    captured: list[RenderConfig] = []

    def fake_run(cfg: RenderConfig, progress_cb=None):
        captured.append(cfg)
        return tmp_path / "out.mp4"

    monkeypatch.setattr("manhwa_recap.cli.run_pipeline", fake_run)
    assert cli_main(["render", str(ch), "--bgm-db", "-28.5"]) == 0
    assert len(captured) == 1
    assert captured[0].bgm_volume_db == pytest.approx(-28.5)
    assert captured[0].voice_speed == pytest.approx(1.0)
    assert captured[0].max_panel_s == pytest.approx(3.0)

    captured.clear()
    assert cli_main(["render", str(ch), "--voice-speed", "1.2", "--max-panel-s", "2.5"]) == 0
    assert len(captured) == 1
    assert captured[0].bgm_volume_db == pytest.approx(-21.0)
    assert captured[0].voice_speed == pytest.approx(1.2)
    assert captured[0].max_panel_s == pytest.approx(2.5)


def test_eta_tracker_frame_rate_and_warmup():
    from manhwa_recap.pipeline import _EtaTracker

    tracker = _EtaTracker(total_chapters=4)
    # Insufficient warmup time/frames returns None
    assert tracker.estimate_eta_s(1, 3, ch_written=6, ch_total_frames=240) is None

    # Steady 20 fps rendering: 200 frames over 10s
    tracker.record_group(100, 5.0)
    tracker.record_group(100, 5.0)
    eta_ch1 = tracker.estimate_eta_s(1, 3, ch_written=200, ch_total_frames=400)
    assert eta_ch1 is not None
    # Remaining: (200 + 3 * 400) = 1400 frames @ 20 fps = 70s + 4% mux (~3.2s)
    assert 65.0 <= eta_ch1 <= 85.0

    # Complete chapter 1 and verify ETA decreases as progress advances
    tracker.record_chapter_done(400)
    tracker.record_group(200, 10.0)
    eta_ch2 = tracker.estimate_eta_s(2, 2, ch_written=100, ch_total_frames=400)
    assert eta_ch2 is not None and eta_ch2 < eta_ch1


def test_streaming_video_writer_async_encode_and_abort(tmp_path: Path):
    out = tmp_path / "async_ok.mp4"
    with StreamingVideoWriter(out, 360, 640, fps=24, codec="libx264", fast=True, async_encode=True, queue_size=4) as w:
        for i in range(18):
            frame = np.full((640, 360, 3), (i * 10 % 255, 80, 120), dtype=np.uint8)
            w.write_frame(frame)
        assert w.frame_count == 18
    assert out.is_file()
    assert not out.with_suffix(".mp4.tmp").exists()
    assert verify_segment_file(out, min_frames=18) is True

    aborted = tmp_path / "async_aborted.mp4"
    writer = StreamingVideoWriter(aborted, 360, 640, fps=24, codec="libx264", fast=True, async_encode=True, queue_size=2)
    for _ in range(4):
        writer.write_frame(np.zeros((640, 360, 3), dtype=np.uint8))
    writer.abort()
    assert not aborted.exists()
    assert not aborted.with_suffix(".mp4.tmp").exists()


def test_pipeline_reuses_renderer_and_prefetches_next_chapter(tmp_path: Path, monkeypatch):
    import manhwa_recap.pipeline as pipe_mod

    series = tmp_path / "series"
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for ch_name, color in (("ch01", (180, 90, 60)), ("ch02", (60, 160, 210))):
        ch_dir = series / ch_name
        ch_dir.mkdir(parents=True)
        _write_synthetic_panel(ch_dir / "001.png", color_bgr=color)
        _write_beat_sheet(scripts / f"{ch_name}.json", ch_name, text=f"Line for {ch_name}.")

    renderer_creations = {"n": 0}
    ch1_render_started = threading.Event()
    ch2_synth_during_ch1_render = {"overlap": False}
    real_create_renderer = pipe_mod.create_renderer

    def tracking_create_renderer(*args, **kwargs):
        renderer_creations["n"] += 1
        r = real_create_renderer(*args, **kwargs)
        orig_render = r.render_panel_frame

        def wrapped_render(*ra, **rk):
            ch1_render_started.set()
            import time as _time

            _time.sleep(0.01)
            return orig_render(*ra, **rk)

        r.render_panel_frame = wrapped_render
        return r

    def fake_synth(beat_sheet, *a, **k):
        if beat_sheet.chapter_id == "ch02":
            if ch1_render_started.wait(timeout=2.0):
                ch2_synth_during_ch1_render["overlap"] = True
        return [
            SynthesizedBeat(
                beat_id=beat_sheet.beats[0].id,
                audio_path=tmp_path / f"{beat_sheet.chapter_id}.wav",
                pcm=np.zeros((2, 44100), dtype=np.float32),
                duration_s=1.0,
                words=[],
            )
        ]

    monkeypatch.setattr("manhwa_recap.pipeline.create_renderer", tracking_create_renderer)
    monkeypatch.setattr("manhwa_recap.pipeline.synthesize_chapter", fake_synth)

    out_mp4 = tmp_path / "prefetch_joined.mp4"
    cfg = RenderConfig(
        source=str(series),
        output=str(out_mp4),
        work_dir=str(tmp_path / "work"),
        mode="recap",
        fast=True,
        script_path=str(scripts),
        encoder="x264",
        renderer="cpu",
    )
    result = run_pipeline(cfg)
    assert result.is_file() and verify_segment_file(result)
    assert renderer_creations["n"] == 1
    assert ch2_synth_during_ch1_render["overlap"] is True


def test_concat_segments_mux_audio_zero_drift_multi_segment(tmp_path: Path):
    """Multi-segment concat of B-frame H.264 segments must stay locked to frame 0 PTS with zero drift."""
    for frame_counts in ([24] * 10, [1, 24, 2, 24, 12, 3, 24]):
        segs: list[Path] = []
        for idx, nf in enumerate(frame_counts):
            seg = tmp_path / f"zd_{len(frame_counts)}_{idx}.mp4"
            with StreamingVideoWriter(
                seg, 128, 128, fps=24, codec="libx264", fast=False, async_encode=False
            ) as w:
                for f in range(nf):
                    w.write_frame(np.full((128, 128, 3), (idx * 25 + f) % 255, dtype=np.uint8))
            segs.append(seg)

        total_frames = sum(frame_counts)
        expected_dur_s = total_frames / 24.0
        audio = np.zeros((2, int(round(expected_dur_s * 44100))), dtype=np.float32)
        out_mp4 = tmp_path / f"zd_out_{len(frame_counts)}.mp4"
        concat_segments_mux_audio(segs, audio, out_mp4, sr=44100, faststart=True)

        with av.open(str(out_mp4)) as c:
            vs = c.streams.video[0]
            as_ = c.streams.audio[0]
            frames = list(c.decode(vs))
            assert len(frames) == total_frames
            assert float(frames[0].pts * vs.time_base) == pytest.approx(0.0, abs=1e-3)
            cum_f = 0
            for nf in frame_counts:
                actual_s = float(frames[cum_f].pts * vs.time_base)
                expected_s = cum_f / 24.0
                assert abs(actual_s - expected_s) <= 1e-3, (
                    f"Drift at frame {cum_f}: expected {expected_s:.4f}s, got {actual_s:.4f}s"
                )
                cum_f += nf
            assert abs(float(vs.duration * vs.time_base) - float(as_.duration * as_.time_base)) <= 0.1


def test_pipeline_multi_chapter_non_integer_durations_stay_av_locked_fresh_and_resumed(
    tmp_path: Path, monkeypatch
):
    """Non-frame-aligned chapter audio stays clock-locked across fresh and resumed runs."""
    series = tmp_path / "series"
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    ch_names = ["ch01", "ch02", "ch03", "ch04", "ch05"]
    for idx, ch_name in enumerate(ch_names):
        ch_dir = series / ch_name
        ch_dir.mkdir(parents=True)
        _write_synthetic_panel(ch_dir / "001.png", color_bgr=(40 + idx * 40, 120, 200))
        _write_beat_sheet(scripts / f"{ch_name}.json", ch_name, text=f"Beat {ch_name}.")

    # 44894 samples = 1.018005s = 24.432 frames (non-integer; would drift under old round()).
    ch_samples = 44894

    def fake_synth(beat_sheet, *a, **k):
        dur_s = ch_samples / 44100.0
        return [
            SynthesizedBeat(
                beat_id=beat_sheet.beats[0].id,
                audio_path=tmp_path / f"{beat_sheet.chapter_id}.wav",
                pcm=np.zeros((2, ch_samples), dtype=np.float32),
                duration_s=dur_s,
                words=[
                    WordTiming(text="Beat", start=0.0, end=0.4),
                    WordTiming(text=f"{beat_sheet.chapter_id}.", start=0.4, end=0.9),
                ],
            )
        ]

    monkeypatch.setattr("manhwa_recap.pipeline.synthesize_chapter", fake_synth)

    work_dir = tmp_path / "work"
    out_mp4 = tmp_path / "locked.mp4"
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

    run_pipeline(cfg)
    with av.open(str(out_mp4)) as c:
        vs = c.streams.video[0]
        as_ = c.streams.audio[0]
        v_dur = float(vs.duration * vs.time_base)
        a_dur = float(as_.duration * as_.time_base)
        assert abs(v_dur - a_dur) <= 0.05
        frames = list(c.decode(vs))
        assert float(frames[0].pts * vs.time_base) == pytest.approx(0.0, abs=1e-3)
    fresh_srt = out_mp4.with_suffix(".srt").read_text(encoding="utf-8")

    # Resume with all checkpoints intact must preserve exact lock and SRT timestamps.
    run_pipeline(cfg)
    with av.open(str(out_mp4)) as c:
        vs = c.streams.video[0]
        as_ = c.streams.audio[0]
        assert abs(float(vs.duration * vs.time_base) - float(as_.duration * as_.time_base)) <= 0.05
    resumed_srt = out_mp4.with_suffix(".srt").read_text(encoding="utf-8")
    assert resumed_srt == fresh_srt


def test_checkpoint_valid_checks_tts_metadata_and_legacy_compat(tmp_path: Path):
    from manhwa_recap.pipeline import _checkpoint_valid

    seg_mp4 = tmp_path / "ch01.mp4"
    with StreamingVideoWriter(seg_mp4, 360, 640, fps=24, codec="libx264", fast=True) as w:
        w.write_frame(np.zeros((640, 360, 3), dtype=np.uint8))
    voice_npy = tmp_path / "ch01_voice.npy"
    np.save(str(voice_npy), np.zeros((2, 44100), dtype=np.float32))
    done_path = tmp_path / "ch01.done"
    done_path.write_text("ok\n", encoding="utf-8")
    meta_path = tmp_path / "ch01.meta.json"

    base_meta = {
        "width": 360,
        "height": 640,
        "fps": 24,
        "mode": "recap",
        "codec": "libx264",
        "captions": True,
        "caption_style": "outline",
        "karaoke": True,
        "voice_speed": 1.0,
        "max_panel_s": 3.0,
        "voice_pcm_path": str(voice_npy),
    }
    cfg = RenderConfig(
        source=str(tmp_path),
        mode="recap",
        fast=True,
        tts_provider="edge",
        tts_voice="en-US-AndrewMultilingualNeural",
    )

    # Legacy meta lacking TTS keys remains valid.
    meta_path.write_text(json.dumps(base_meta), encoding="utf-8")
    assert (
        _checkpoint_valid(
            seg_mp4=seg_mp4,
            meta_path=meta_path,
            done_path=done_path,
            width=360,
            height=640,
            fps=24,
            mode="recap",
            codec="libx264",
            cfg=cfg,
        )
        is not None
    )

    # Matching TTS keys are valid; changed provider or voice invalidates checkpoint.
    full_meta = {
        **base_meta,
        "tts_provider": "edge",
        "tts_voice": "en-US-AndrewMultilingualNeural",
        "tts_model": "",
        "audio_path": "",
    }
    meta_path.write_text(json.dumps(full_meta), encoding="utf-8")
    assert (
        _checkpoint_valid(
            seg_mp4=seg_mp4,
            meta_path=meta_path,
            done_path=done_path,
            width=360,
            height=640,
            fps=24,
            mode="recap",
            codec="libx264",
            cfg=cfg,
        )
        is not None
    )

    cfg_other_voice = cfg.model_copy(update={"tts_voice": "en-US-GuyNeural"})
    assert (
        _checkpoint_valid(
            seg_mp4=seg_mp4,
            meta_path=meta_path,
            done_path=done_path,
            width=360,
            height=640,
            fps=24,
            mode="recap",
            codec="libx264",
            cfg=cfg_other_voice,
        )
        is None
    )

    cfg_other_provider = cfg.model_copy(update={"tts_provider": "kokoro"})
    assert (
        _checkpoint_valid(
            seg_mp4=seg_mp4,
            meta_path=meta_path,
            done_path=done_path,
            width=360,
            height=640,
            fps=24,
            mode="recap",
            codec="libx264",
            cfg=cfg_other_provider,
        )
        is None
    )



