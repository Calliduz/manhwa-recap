"""Tests for Stage 3/4: Pluggable TTS providers, BYO alignment, and zero-drift timeline."""

from __future__ import annotations

import base64
import io
from pathlib import Path
import sys
import types
from typing import Any
import wave

import numpy as np
import pytest

from manhwa_recap.align import align_byo_audio, build_timeline
from manhwa_recap.models import (
    Beat,
    BeatSheet,
    PanelInfo,
    PanelManifest,
    PanelOverride,
    WordTiming,
)
from manhwa_recap.tts import (
    SAMPLE_RATE,
    SynthesizedBeat,
    decode_audio_stereo_44k,
    list_voices,
    synthesize_chapter,
)


def _make_wav_bytes(
    *,
    tone_s: float = 0.4,
    lead_silence_s: float = 0.5,
    trail_silence_s: float = 0.5,
    sample_rate: int = 22050,
    freq_hz: float = 440.0,
    amp: float = 0.5,
) -> bytes:
    """Create a mono 16-bit PCM WAV with silence padding around a sine tone."""
    lead = np.zeros(int(round(lead_silence_s * sample_rate)), dtype=np.float32)
    t = np.arange(int(round(tone_s * sample_rate)), dtype=np.float32) / sample_rate
    tone = (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    trail = np.zeros(int(round(trail_silence_s * sample_rate)), dtype=np.float32)
    samples = np.concatenate([lead, tone, trail])
    pcm16 = np.clip(samples * 32767.0, -32768, 32767).astype("<i2")

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def test_byo_alignment_skipped_line_and_pause(tmp_path: Path):
    # User ad-libbed/skipped middle beat b02 and paused 4 seconds before b03
    bs = BeatSheet(
        series_title="S",
        chapter_id="ch01",
        chapter_recap="",
        beats=[
            Beat(id="b01", panels=["p1"], text="A deadly manhunt begins.", mood="tense"),
            Beat(id="b02", panels=["p2"], text="Shadows sweep the valley.", mood="tense"),
            Beat(id="b03", panels=["p3"], text="Pyo Wol hides silently.", mood="reveal"),
        ],
    )
    fake_words = [
        WordTiming(text="A", start=0.2, end=0.35),
        WordTiming(text="deadly", start=0.35, end=0.7),
        WordTiming(text="manhunt", start=0.7, end=1.1),
        WordTiming(text="begins", start=1.1, end=1.5),
        # 4.0s pause; b02 skipped entirely
        WordTiming(text="Pyo", start=5.5, end=5.8),
        WordTiming(text="Wol", start=5.8, end=6.1),
        WordTiming(text="hides", start=6.1, end=6.5),
        WordTiming(text="silently", start=6.5, end=7.0),
    ]
    aligned = align_byo_audio(tmp_path / "dummy.wav", bs, transcribed_words=fake_words)
    assert len(aligned) == 3
    starts = [a[1] for a in aligned]
    ends = [a[2] for a in aligned]
    # Strictly monotonic and b03 locks accurately to 5.5s
    assert starts[0] <= ends[0] <= starts[1] <= ends[1] <= starts[2] < ends[2]
    assert abs(starts[2] - 5.5) < 0.25


def test_byo_alignment_stopword_and_multi_skipped_interpolation(tmp_path: Path):
    bs = BeatSheet(
        series_title="S",
        chapter_id="ch01",
        beats=[
            Beat(id="b01", panels=["p1"], text="He drew the blade.", mood="tense"),
            Beat(id="b02", panels=["p2"], text="Cold wind across the hall.", mood="calm"),
            Beat(id="b03", panels=["p3"], text="Lanterns flicker near the gate.", mood="calm"),
            Beat(id="b04", panels=["p4"], text="Pyo Wol enters the room.", mood="reveal"),
        ],
    )
    fake_words = [
        WordTiming(text="He", start=0.0, end=0.2),
        WordTiming(text="drew", start=0.2, end=0.5),
        WordTiming(text="the", start=0.5, end=0.6),
        WordTiming(text="blade", start=0.6, end=1.0),
        # b02 and b03 skipped; shared stopword "the" in b04 must NOT hijack b02/b03
        WordTiming(text="Pyo", start=5.0, end=5.3),
        WordTiming(text="Wol", start=5.3, end=5.6),
        WordTiming(text="enters", start=5.6, end=6.0),
        WordTiming(text="the", start=6.0, end=6.1),
        WordTiming(text="room", start=6.1, end=6.5),
    ]
    aligned = align_byo_audio(tmp_path / "dummy.wav", bs, transcribed_words=fake_words)
    assert [a[0] for a in aligned] == ["b01", "b02", "b03", "b04"]
    starts = [a[1] for a in aligned]
    ends = [a[2] for a in aligned]
    assert starts[0] < ends[0] <= starts[1] < ends[1] <= starts[2] < ends[2] <= starts[3] < ends[3]
    assert abs(starts[3] - 5.0) < 0.05
    assert abs(ends[3] - 6.5) < 0.05
    assert aligned[1][3] == []
    assert aligned[2][3] == []
    assert len(aligned[3][3]) == 5


def test_byo_alignment_empty_and_missing_faster_whisper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    bs = BeatSheet(
        series_title="S",
        chapter_id="ch01",
        beats=[Beat(id="b01", panels=["p1"], text="Hello.", mood="calm")],
    )
    assert align_byo_audio(tmp_path / "x.wav", bs, transcribed_words=[]) == [
        ("b01", 0.0, 0.0, [])
    ]
    empty_bs = BeatSheet(series_title="S", chapter_id="ch01", beats=[])
    assert align_byo_audio(
        tmp_path / "x.wav",
        empty_bs,
        transcribed_words=[WordTiming(text="hi", start=0.0, end=0.5)],
    ) == []

    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    with pytest.raises(ImportError, match="faster-whisper"):
        align_byo_audio(tmp_path / "x.wav", bs, transcribed_words=None)


def test_build_timeline_zero_drift_one_hour_scale():
    panels = [
        PanelInfo(
            id=f"p{i}",
            path=f"{i}.jpg",
            width=800,
            height=1800 if i % 2 == 0 else 800,
            source_files=["001.webp"],
        )
        for i in range(600)
    ]
    manifest = PanelManifest(chapter_id="arc", panels=panels)
    beats = [
        Beat(id=f"b{i}", panels=[f"p{2 * i}", f"p{2 * i + 1}"], text="Line.", mood="calm")
        for i in range(300)
    ]
    bs = BeatSheet(series_title="Arc", chapter_id="arc", chapter_recap="", beats=beats)
    durs = [(f"b{i}", i * 12.0, 12.0) for i in range(300)]  # 3600s = 1 hour
    segs = build_timeline(bs, manifest, durs, fps=24, trans_frames=6, min_panel_frames=24)
    total_end_s = (segs[-1].start_frame + segs[-1].n_frames) / 24.0
    assert abs(total_end_s - 3600.0) <= 0.10
    assert all(s.n_frames >= 24 for s in segs)


def test_build_timeline_weights_overlap_and_overrides():
    panels = [
        PanelInfo(id="p_card", path="c.jpg", width=800, height=800, is_card=True),
        PanelInfo(id="p_tall", path="t.jpg", width=800, height=1600),  # ratio 2.0 >= 1.80
        PanelInfo(id="p_std", path="s.jpg", width=800, height=1000),   # ratio 1.25
    ]
    manifest = PanelManifest(chapter_id="ch01", panels=panels)
    bs = BeatSheet(
        series_title="S",
        chapter_id="ch01",
        beats=[
            Beat(
                id="b01",
                panels=["p_card", "p_tall", "p_std"],
                text="Three panels.",
                mood="action",
                vfx="dark_embers",
                sfx=["impact"],
                panel_overrides={"p_std": PanelOverride(camera="punch_in", vfx="none", sfx=["slash"])},
            )
        ],
    )
    segs = build_timeline(bs, manifest, [("b01", 0.0, 10.0)], fps=24, trans_frames=6, min_panel_frames=24)
    assert len(segs) == 3

    # Exact transition overlap of 6 frames between consecutive segments
    assert segs[0].start_frame == 0
    assert segs[0].start_frame + segs[0].n_frames - segs[1].start_frame == 6
    assert segs[1].start_frame + segs[1].n_frames - segs[2].start_frame == 6
    assert segs[2].start_frame + segs[2].n_frames == 240

    # Non-overlap slot lengths follow 0.75 : 1.45 : 1.00 ratio
    slot_card = segs[1].start_frame - segs[0].start_frame
    slot_tall = segs[2].start_frame - segs[1].start_frame
    slot_std = (segs[2].start_frame + segs[2].n_frames) - segs[2].start_frame
    assert slot_card < slot_std < slot_tall
    assert abs(slot_tall / slot_std - 1.45) < 0.05
    assert abs(slot_card / slot_std - 0.75) < 0.05

    # Overrides and SFX placement
    assert segs[0].is_card is True and segs[0].sfx == ["impact"] and segs[0].camera == "card_zoom"
    assert segs[1].sfx == [] and segs[1].vfx == "dark_embers" and segs[1].camera == "pan_down"
    assert segs[2].sfx == ["slash"] and segs[2].vfx == "none" and segs[2].camera == "punch_in"


def test_build_timeline_skips_unknown_panel_ids_and_preserves_timing():
    panels = [
        PanelInfo(id="009_07", path="009_07.jpg", width=800, height=1000),
        PanelInfo(id="009_08", path="009_08.jpg", width=800, height=1000),
    ]
    manifest = PanelManifest(chapter_id="Chapter_11", panels=panels)
    bs = BeatSheet(
        series_title="S",
        chapter_id="Chapter_11",
        beats=[
            Beat(
                id="b01",
                panels=["009_07", "009_08", "009_09"],
                text="Two real panels and one hallucinated ID.",
                mood="action",
                sfx=["whoosh"],
            ),
            Beat(
                id="b02",
                panels=["999_99"],
                text="All unknown panel IDs.",
                mood="calm",
            ),
        ],
    )
    segs = build_timeline(
        bs,
        manifest,
        [("b01", 0.0, 6.0), ("b02", 6.0, 3.0)],
        fps=24,
        trans_frames=6,
        min_panel_frames=24,
    )
    assert all(seg.panel_path for seg in segs)
    assert [(s.beat_id, s.panel_id) for s in segs] == [
        ("b01", "009_07"),
        ("b01", "009_08"),
        ("b02", "009_08"),
    ]
    assert segs[0].sfx == ["whoosh"]
    assert segs[1].sfx == []
    assert segs[-1].start_frame + segs[-1].n_frames == 216



def test_decode_audio_stereo_44k_trims_silence_and_resamples(tmp_path: Path):
    wav_path = tmp_path / "tone.wav"
    wav_path.write_bytes(
        _make_wav_bytes(tone_s=0.40, lead_silence_s=0.50, trail_silence_s=0.50, sample_rate=22050)
    )
    pcm, dur_s = decode_audio_stereo_44k(wav_path, trim_silence=True)
    assert pcm.dtype == np.float32
    assert pcm.ndim == 2 and pcm.shape[0] == 2
    assert np.isclose(dur_s, pcm.shape[1] / SAMPLE_RATE, atol=1e-6)
    # Trimmed duration should be ~0.40s tone + 0.08s lead pad + 0.08s trail pad = ~0.56s
    assert 0.50 <= dur_s <= 0.65

    pcm_raw, raw_dur_s = decode_audio_stereo_44k(wav_path, trim_silence=False)
    assert pcm_raw.shape[0] == 2
    assert 1.35 <= raw_dur_s <= 1.45


def test_synthesize_chapter_edge_pronunciations_cache_and_word_shift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    wav_bytes = _make_wav_bytes(tone_s=0.60, lead_silence_s=0.30, trail_silence_s=0.30, sample_rate=24000)
    calls: list[dict[str, Any]] = []

    class FakeCommunicate:
        def __init__(self, text: str, voice: str, *, boundary: str = "SentenceBoundary", **_: Any) -> None:
            calls.append({"text": text, "voice": voice, "boundary": boundary})

        async def stream(self):
            yield {"type": "audio", "data": wav_bytes}
            yield {
                "type": "WordBoundary",
                "offset": int(0.30 * 1e7),
                "duration": int(0.20 * 1e7),
                "text": "Pyoh",
            }
            yield {
                "type": "WordBoundary",
                "offset": int(0.55 * 1e7),
                "duration": int(0.25 * 1e7),
                "text": "Wohl",
            }

    fake_edge = types.ModuleType("edge_tts")
    fake_edge.Communicate = FakeCommunicate  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "edge_tts", fake_edge)

    bs = BeatSheet(
        series_title="Reaper",
        chapter_id="ch01",
        beats=[
            Beat(id="b01", panels=["p1"], text="[whispering] Pyo Wol rises.", mood="tense"),
        ],
    )
    cache_dir = tmp_path / "tts_cache"
    results = synthesize_chapter(
        bs,
        cache_dir=cache_dir,
        provider="edge",
        voice="en-US-GuyNeural",
        pronunciations={"Pyo Wol": "Pyoh Wohl"},
    )
    assert len(results) == 1
    beat_res = results[0]
    assert isinstance(beat_res, SynthesizedBeat)
    assert beat_res.beat_id == "b01"
    assert beat_res.audio_path.exists()
    assert beat_res.pcm.shape[0] == 2 and beat_res.pcm.dtype == np.float32
    assert len(calls) == 1
    assert calls[0]["boundary"] == "WordBoundary"
    assert "[whispering]" not in calls[0]["text"]
    assert "Pyoh Wohl" in calls[0]["text"]
    # Original beat text must remain untouched for display captions/SRT
    assert bs.beats[0].text == "[whispering] Pyo Wol rises."
    # 0.30s lead silence trimmed to 0.08s pad -> ~0.22s subtracted from 0.30s -> ~0.08s
    assert 0.0 <= beat_res.words[0].start <= 0.15
    assert beat_res.words[-1].end <= beat_res.duration_s + 1e-6

    # Second run must hit disk cache without invoking edge_tts again
    results_cached = synthesize_chapter(
        bs,
        cache_dir=cache_dir,
        provider="edge",
        voice="en-US-GuyNeural",
        pronunciations={"Pyo Wol": "Pyoh Wohl"},
    )
    assert len(calls) == 1
    assert results_cached[0].audio_path == beat_res.audio_path
    assert np.isclose(results_cached[0].duration_s, beat_res.duration_s, atol=1e-6)


def test_synthesize_chapter_edge_fallback_word_timings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    wav_bytes = _make_wav_bytes(tone_s=0.50, lead_silence_s=0.0, trail_silence_s=0.0)

    class FakeCommunicateNoBoundary:
        def __init__(self, text: str, voice: str, *, boundary: str = "SentenceBoundary", **_: Any) -> None:
            self.text = text

        async def stream(self):
            yield {"type": "audio", "data": wav_bytes}

    fake_edge = types.ModuleType("edge_tts")
    fake_edge.Communicate = FakeCommunicateNoBoundary  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "edge_tts", fake_edge)

    bs = BeatSheet(
        series_title="S",
        chapter_id="ch01",
        beats=[Beat(id="b01", panels=["p1"], text="[intense] One two three!", mood="action")],
    )
    res = synthesize_chapter(bs, tmp_path / "cache", provider="edge")
    words = res[0].words
    assert [w.text for w in words] == ["One", "two", "three!"]
    assert words[0].start == 0.0
    assert abs(words[-1].end - res[0].duration_s) < 1e-3
    assert all(words[i].end <= words[i + 1].start + 1e-6 for i in range(len(words) - 1))


def test_synthesize_chapter_edge_retries_and_sentence_boundary_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import manhwa_recap.tts as tts_mod

    monkeypatch.setattr(tts_mod, "_EDGE_RETRY_BASE_DELAY_S", 0.0)
    monkeypatch.setattr(tts_mod, "_EDGE_BATCH_PACE_S", 0.0)

    wav_bytes = _make_wav_bytes(tone_s=0.40, lead_silence_s=0.0, trail_silence_s=0.0)

    # Part A: transient error then empty audio, succeeds on attempt 3 with WordBoundary
    attempts_a: list[str] = []

    class FakeCommunicateTransient:
        def __init__(self, text: str, voice: str, *, boundary: str = "SentenceBoundary", **_: Any) -> None:
            self.boundary = boundary
            attempts_a.append(boundary)

        async def stream(self):
            idx = len(attempts_a)
            if idx == 1:
                raise RuntimeError("close code 1006")
            if idx == 2:
                return
            yield {"type": "audio", "data": wav_bytes}
            yield {
                "type": "WordBoundary",
                "offset": int(0.05 * 1e7),
                "duration": int(0.15 * 1e7),
                "text": "Hello",
            }
            yield {
                "type": "WordBoundary",
                "offset": int(0.22 * 1e7),
                "duration": int(0.15 * 1e7),
                "text": "world.",
            }

    fake_edge_a = types.ModuleType("edge_tts")
    fake_edge_a.Communicate = FakeCommunicateTransient  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "edge_tts", fake_edge_a)

    bs_a = BeatSheet(
        series_title="S",
        chapter_id="ch01",
        beats=[Beat(id="b01", panels=["p1"], text="Hello world.", mood="calm")],
    )
    res_a = synthesize_chapter(bs_a, tmp_path / "edge_retry_a", provider="edge")
    assert attempts_a == ["WordBoundary", "WordBoundary", "WordBoundary"]
    assert [w.text for w in res_a[0].words] == ["Hello", "world."]
    assert res_a[0].duration_s > 0.0

    # Part B: WordBoundary always fails, succeeds on final SentenceBoundary fallback
    attempts_b: list[str] = []

    class FakeCommunicateFallback:
        def __init__(self, text: str, voice: str, *, boundary: str = "SentenceBoundary", **_: Any) -> None:
            self.boundary = boundary
            attempts_b.append(boundary)

        async def stream(self):
            if self.boundary == "WordBoundary":
                raise RuntimeError("WordBoundary rejected")
            yield {"type": "audio", "data": wav_bytes}

    fake_edge_b = types.ModuleType("edge_tts")
    fake_edge_b.Communicate = FakeCommunicateFallback  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "edge_tts", fake_edge_b)

    bs_b = BeatSheet(
        series_title="S",
        chapter_id="ch01",
        beats=[Beat(id="b01", panels=["p1"], text="One two three.", mood="calm")],
    )
    res_b = synthesize_chapter(bs_b, tmp_path / "edge_retry_b", provider="edge")
    assert attempts_b[:-1] == ["WordBoundary"] * (tts_mod._EDGE_MAX_ATTEMPTS - 1)
    assert attempts_b[-1] == "SentenceBoundary"
    assert [w.text for w in res_b[0].words] == ["One", "two", "three."]
    assert res_b[0].duration_s > 0.0


def test_synthesize_chapter_edge_batch_caches_completed_beats_before_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import manhwa_recap.tts as tts_mod

    monkeypatch.setattr(tts_mod, "_EDGE_RETRY_BASE_DELAY_S", 0.0)
    monkeypatch.setattr(tts_mod, "_EDGE_BATCH_PACE_S", 0.0)
    monkeypatch.setattr(tts_mod, "_EDGE_MAX_ATTEMPTS", 2)

    wav_bytes = _make_wav_bytes(tone_s=0.35, lead_silence_s=0.0, trail_silence_s=0.0)
    allow_beat_2 = {"ok": False}
    seen_texts: list[str] = []

    class FakeCommunicateBatch:
        def __init__(self, text: str, voice: str, *, boundary: str = "SentenceBoundary", **_: Any) -> None:
            self.text = text
            seen_texts.append(text)

        async def stream(self):
            if "Second" in self.text and not allow_beat_2["ok"]:
                raise RuntimeError("transient beat 2 failure")
            yield {"type": "audio", "data": wav_bytes}

    fake_edge = types.ModuleType("edge_tts")
    fake_edge.Communicate = FakeCommunicateBatch  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "edge_tts", fake_edge)

    bs = BeatSheet(
        series_title="S",
        chapter_id="ch01",
        beats=[
            Beat(id="b01", panels=["p1"], text="First beat.", mood="calm"),
            Beat(id="b02", panels=["p2"], text="Second beat.", mood="calm"),
        ],
    )
    cache_dir = tmp_path / "edge_batch_cache"

    with pytest.raises(RuntimeError, match="transient beat 2 failure"):
        synthesize_chapter(bs, cache_dir, provider="edge")

    # Beat 1 must already be persisted in the cache despite beat 2 failing
    cached_json = list(cache_dir.glob("*.json"))
    cached_audio = [p for p in cache_dir.iterdir() if p.suffix in {".wav", ".mp3", ".ogg", ".flac"}]
    assert len(cached_json) == 1
    assert len(cached_audio) == 1

    # On retry, beat 1 must come from disk cache and never hit Communicate again
    seen_texts.clear()
    allow_beat_2["ok"] = True
    res = synthesize_chapter(bs, cache_dir, provider="edge")
    assert len(res) == 2
    assert all("First" not in t for t in seen_texts)
    assert any("Second" in t for t in seen_texts)


def test_synthesize_chapter_elevenlabs_timestamps_and_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    wav_bytes = _make_wav_bytes(tone_s=0.50, lead_silence_s=0.0, trail_silence_s=0.0)
    b64_audio = base64.b64encode(wav_bytes).decode("ascii")
    bs = BeatSheet(
        series_title="S",
        chapter_id="ch01",
        beats=[Beat(id="b01", panels=["p1"], text="[low] Hi Pyo.", mood="calm")],
    )

    with pytest.raises(ValueError, match="ELEVENLABS_API_KEY"):
        synthesize_chapter(bs, tmp_path / "c0", provider="elevenlabs", api_keys={})

    posted: list[tuple[str, dict[str, Any]]] = []

    class FakeResp:
        def __init__(self, status_code: int, *, json_data: Any = None, content: bytes = b"") -> None:
            self.status_code = status_code
            self._json = json_data
            self.content = content

        def json(self) -> Any:
            return self._json

    def fake_post_ok(url: str, *, headers: dict[str, str], json: dict[str, Any], timeout: float) -> FakeResp:
        posted.append((url, json))
        return FakeResp(
            200,
            json_data={
                "audio_base64": b64_audio,
                "alignment": {
                    "characters": list("Hi Pyoh."),
                    "character_start_times_seconds": [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35],
                    "character_end_times_seconds": [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4],
                },
            },
        )

    import httpx

    monkeypatch.setattr(httpx, "post", fake_post_ok)
    res_ok = synthesize_chapter(
        bs,
        tmp_path / "c1",
        provider="elevenlabs",
        voice="voice123",
        pronunciations={"Pyo": "Pyoh"},
        api_keys={"ELEVENLABS_API_KEY": "el-secret-test"},
    )
    assert posted[0][0].endswith("/voice123/with-timestamps")
    assert posted[0][1]["text"] == "Hi Pyoh."
    assert [w.text for w in res_ok[0].words] == ["Hi", "Pyoh."]

    # Fallback when with-timestamps returns 404
    posted.clear()

    def fake_post_fallback(url: str, *, headers: dict[str, str], json: dict[str, Any], timeout: float) -> FakeResp:
        posted.append((url, json))
        if url.endswith("/with-timestamps"):
            return FakeResp(404)
        return FakeResp(200, content=wav_bytes)

    monkeypatch.setattr(httpx, "post", fake_post_fallback)
    res_fb = synthesize_chapter(
        bs,
        tmp_path / "c2",
        provider="elevenlabs",
        voice="voice123",
        api_keys={"ELEVENLABS_API_KEY": "el-secret-test"},
    )
    assert len(posted) == 2
    assert posted[0][0].endswith("/with-timestamps")
    assert posted[1][0].endswith("/voice123")
    assert len(res_fb[0].words) == 2


def test_synthesize_chapter_fish_keeps_tone_tags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    wav_bytes = _make_wav_bytes(tone_s=0.40, lead_silence_s=0.0, trail_silence_s=0.0)
    captured: list[dict[str, Any]] = []

    class FakeResp:
        status_code = 200
        content = wav_bytes

    def fake_post(url: str, *, headers: dict[str, str], json: dict[str, Any], timeout: float) -> FakeResp:
        captured.append(json)
        return FakeResp()

    import httpx

    monkeypatch.setattr(httpx, "post", fake_post)
    bs = BeatSheet(
        series_title="S",
        chapter_id="ch01",
        beats=[Beat(id="b01", panels=["p1"], text="[whispering] Pyo hides.", mood="tense")],
    )
    res = synthesize_chapter(
        bs,
        tmp_path / "fish_cache",
        provider="fish",
        pronunciations={"Pyo": "Pyoh", "whispering": "WRONG"},
        api_keys={"FISH_API_KEY": "fish-secret-test"},
    )
    assert captured[0]["text"] == "[whispering] Pyoh hides."
    assert [w.text for w in res[0].words] == ["Pyo", "hides."]


def test_synthesize_chapter_kokoro_missing_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    bs = BeatSheet(
        series_title="S",
        chapter_id="ch01",
        beats=[Beat(id="b01", panels=["p1"], text="Hello world.", mood="calm")],
    )
    monkeypatch.setitem(sys.modules, "kokoro_onnx", None)
    with pytest.raises(ImportError, match="kokoro-onnx"):
        synthesize_chapter(bs, tmp_path / "kokoro_cache", provider="kokoro")


def test_list_voices_providers(monkeypatch: pytest.MonkeyPatch):
    async def fake_list_voices() -> list[dict[str, str]]:
        return [{"ShortName": "en-US-AriaNeural"}, {"ShortName": "en-US-GuyNeural"}]

    fake_edge = types.ModuleType("edge_tts")
    fake_edge.list_voices = fake_list_voices  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "edge_tts", fake_edge)

    assert list_voices("edge") == ["en-US-AriaNeural", "en-US-GuyNeural"]
    assert len(list_voices("elevenlabs")) > 0
    assert len(list_voices("fish")) > 0
    assert len(list_voices("kokoro")) > 0
    with pytest.raises(ValueError, match="Unsupported TTS provider"):
        list_voices("unknown_provider")


def test_build_timeline_short_multipanel_beat_stays_monotonic_and_zero_drift():
    panels = [
        PanelInfo(id="p1", path="1.jpg", width=800, height=1000),
        PanelInfo(id="p2", path="2.jpg", width=800, height=1000),
        PanelInfo(id="p3", path="3.jpg", width=800, height=1000),
    ]
    manifest = PanelManifest(chapter_id="ch01", panels=panels)
    bs = BeatSheet(
        series_title="S",
        chapter_id="ch01",
        beats=[
            # 0.8s = 19 frames @ 24fps, but 2 panels require 2 * 24 = 48 frames
            Beat(id="b01", panels=["p1", "p2"], text="No!", mood="action"),
            Beat(id="b02", panels=["p3"], text="Silence follows across the room.", mood="calm"),
        ],
    )
    segs = build_timeline(
        bs,
        manifest,
        [("b01", 0.0, 0.8), ("b02", 0.8, 10.0)],
        fps=24,
        trans_frames=6,
        min_panel_frames=24,
    )
    starts = [s.start_frame for s in segs]
    assert starts == [0, 24, 48]
    assert all(starts[i] < starts[i + 1] for i in range(len(starts) - 1))
    assert all(s.n_frames >= 24 for s in segs)
    # Subsequent beat absorbs overrun and still finishes at exact round(10.8 * 24) = 259
    assert segs[-1].start_frame + segs[-1].n_frames == round(10.8 * 24)


def test_byo_alignment_stopword_bigram_does_not_hijack_skipped_beat(tmp_path: Path):
    bs = BeatSheet(
        series_title="S",
        chapter_id="ch01",
        beats=[
            Beat(id="b01", panels=["p1"], text="Morning breaks.", mood="calm"),
            # Skipped beat shares stopword bigram "in the" with b03
            Beat(id="b02", panels=["p2"], text="Shadows linger in the valley.", mood="tense"),
            Beat(id="b03", panels=["p3"], text="Pyo Wol waits in the doorway.", mood="reveal"),
        ],
    )
    fake_words = [
        WordTiming(text="Morning", start=0.0, end=0.4),
        WordTiming(text="breaks", start=0.4, end=0.8),
        WordTiming(text="Pyo", start=4.0, end=4.3),
        WordTiming(text="Wol", start=4.3, end=4.6),
        WordTiming(text="waits", start=4.6, end=5.0),
        WordTiming(text="in", start=5.0, end=5.15),
        WordTiming(text="the", start=5.15, end=5.3),
        WordTiming(text="doorway", start=5.3, end=5.8),
    ]
    aligned = align_byo_audio(tmp_path / "dummy.wav", bs, transcribed_words=fake_words)
    assert aligned[0][0] == "b01" and len(aligned[0][3]) == 2
    assert aligned[1][0] == "b02" and aligned[1][3] == []
    assert aligned[2][0] == "b03" and len(aligned[2][3]) == 6
    assert abs(aligned[2][1] - 4.0) < 0.05
    assert abs(aligned[2][2] - 5.8) < 0.05
    assert aligned[0][2] <= aligned[1][1] <= aligned[1][2] <= aligned[2][1] < aligned[2][2]


def test_synthesize_chapter_kokoro_reuses_single_instance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    init_count = {"n": 0}
    tone = (0.3 * np.sin(2.0 * np.pi * 440.0 * np.arange(4800) / 24000.0)).astype(np.float32)

    class FakeKokoro:
        def __init__(self, model_path: str, voices_path: str) -> None:
            init_count["n"] += 1

        def create(self, text: str, *, voice: str, speed: float, lang: str) -> tuple[np.ndarray, int]:
            return tone, 24000

    fake_mod = types.ModuleType("kokoro_onnx")
    fake_mod.Kokoro = FakeKokoro  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "kokoro_onnx", fake_mod)

    import manhwa_recap.tts as tts_mod
    import onnxruntime as ort

    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    monkeypatch.setattr(tts_mod, "_KOKORO_CACHE", None)

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "kokoro-v1.0.int8.onnx").write_bytes(b"fake")
    (models_dir / "voices-v1.0.bin").write_bytes(b"fake")

    monkeypatch.setattr(tts_mod, "MODELS_DIR", models_dir)

    bs = BeatSheet(
        series_title="S",
        chapter_id="ch01",
        beats=[
            Beat(id="b01", panels=["p1"], text="First beat.", mood="calm"),
            Beat(id="b02", panels=["p2"], text="Second beat.", mood="calm"),
        ],
    )
    res = synthesize_chapter(bs, tmp_path / "kokoro_cache", provider="kokoro")
    assert len(res) == 2
    assert init_count["n"] == 1


def test_load_kokoro_auto_downloads_missing_model_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import manhwa_recap.tts as tts_mod
    import onnxruntime as ort

    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    monkeypatch.setattr(tts_mod, "_KOKORO_CACHE", None)

    init_args: list[tuple[str, str]] = []

    class FakeKokoro:
        def __init__(self, model_path: str, voices_path: str) -> None:
            init_args.append((model_path, voices_path))

    fake_mod = types.ModuleType("kokoro_onnx")
    fake_mod.Kokoro = FakeKokoro  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "kokoro_onnx", fake_mod)

    models_dir = tmp_path / "models"
    monkeypatch.setattr(tts_mod, "MODELS_DIR", models_dir)

    requested_urls: list[str] = []
    payloads = {
        tts_mod._KOKORO_INT8_MODEL_URL: b"onnx-int8-bytes",
        tts_mod._KOKORO_VOICES_URL: b"voices-bin-bytes",
    }

    class FakeStreamResp:
        def __init__(self, data: bytes) -> None:
            self._data = data

        def __enter__(self) -> "FakeStreamResp":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def raise_for_status(self) -> None:
            return None

        def iter_bytes(self, chunk_size: int = 65536):
            for i in range(0, len(self._data), chunk_size):
                yield self._data[i : i + chunk_size]

    def fake_stream(method: str, url: str, **kwargs: Any) -> FakeStreamResp:
        assert method == "GET"
        requested_urls.append(url)
        return FakeStreamResp(payloads[url])

    monkeypatch.setattr(tts_mod.httpx, "stream", fake_stream)

    tts_mod._load_kokoro()
    assert requested_urls == [tts_mod._KOKORO_INT8_MODEL_URL, tts_mod._KOKORO_VOICES_URL]
    model_path = models_dir / "kokoro-v1.0.int8.onnx"
    voices_path = models_dir / "voices-v1.0.bin"
    assert model_path.read_bytes() == b"onnx-int8-bytes"
    assert voices_path.read_bytes() == b"voices-bin-bytes"
    assert list(models_dir.glob("*.part")) == []
    assert init_args == [(str(model_path), str(voices_path))]

    # Second call reuses existing files without additional HTTP requests
    tts_mod._load_kokoro()
    assert requested_urls == [tts_mod._KOKORO_INT8_MODEL_URL, tts_mod._KOKORO_VOICES_URL]


def test_synthesize_chapter_elevenlabs_model_and_cache_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from manhwa_recap.tts import estimate_tts_usage

    wav_bytes = _make_wav_bytes(tone_s=0.40, lead_silence_s=0.0, trail_silence_s=0.0)
    b64_audio = base64.b64encode(wav_bytes).decode("ascii")
    posted: list[dict[str, Any]] = []

    class FakeResp:
        status_code = 200

        def json(self) -> Any:
            return {"audio_base64": b64_audio, "alignment": None}

    def fake_post(url: str, *, headers: dict[str, str], json: dict[str, Any], timeout: float) -> FakeResp:
        posted.append(json)
        return FakeResp()

    import httpx

    monkeypatch.setattr(httpx, "post", fake_post)
    bs = BeatSheet(
        series_title="S",
        chapter_id="ch01",
        beats=[Beat(id="b01", panels=["p1"], text="[intense] Hello Pyo.", mood="action")],
    )
    cache = tmp_path / "el_cache"
    res_default = synthesize_chapter(
        bs, cache, provider="elevenlabs", api_keys={"ELEVENLABS_API_KEY": "k"}
    )
    res_flash = synthesize_chapter(
        bs,
        cache,
        provider="elevenlabs",
        model="eleven_flash_v2_5",
        api_keys={"ELEVENLABS_API_KEY": "k"},
    )
    assert posted[0]["model_id"] == "eleven_multilingual_v2"
    assert posted[1]["model_id"] == "eleven_flash_v2_5"
    assert res_default[0].audio_path != res_flash[0].audio_path

    est = estimate_tts_usage([bs], pronunciations={"Pyo": "Pyoh"})
    # "Hello Pyoh." => 11 chars, display "Hello Pyo." => 2 words
    assert est["chapters"] == 1
    assert est["beats"] == 1
    assert est["characters"] == 11
    assert est["words"] == 2
    assert est["elevenlabs_credits_multilingual_v2"] == 11
    assert est["elevenlabs_credits_flash_v2_5"] == 6


def test_synthesize_chapter_concurrent_edge_and_elevenlabs_dedup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import threading

    wav_a = _make_wav_bytes(tone_s=0.25, lead_silence_s=0.0, trail_silence_s=0.0, freq_hz=440.0)
    wav_b = _make_wav_bytes(tone_s=0.45, lead_silence_s=0.0, trail_silence_s=0.0, freq_hz=660.0)
    edge_calls: list[str] = []

    class FakeEdgeComm:
        def __init__(self, text: str, voice: str, *, boundary: str = "SentenceBoundary", **_: Any) -> None:
            self.text = text
            edge_calls.append(text)

        async def stream(self):
            yield {"type": "audio", "data": wav_b if "Second" in self.text else wav_a}

    fake_edge = types.ModuleType("edge_tts")
    fake_edge.Communicate = FakeEdgeComm  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "edge_tts", fake_edge)

    bs = BeatSheet(
        series_title="Conc",
        chapter_id="ch01",
        beats=[
            Beat(id="b01", panels=["p1"], text="First line.", mood="calm"),
            Beat(id="b02", panels=["p2"], text="Second longer line.", mood="action"),
            Beat(id="b03", panels=["p3"], text="First line.", mood="calm"),  # duplicate!
        ],
    )
    res = synthesize_chapter(bs, tmp_path / "edge_conc", provider="edge")
    assert [r.beat_id for r in res] == ["b01", "b02", "b03"]
    assert res[1].duration_s > res[0].duration_s
    assert res[0].audio_path == res[2].audio_path
    assert len(edge_calls) == 2

    # Concurrent ElevenLabs preserves order and deduplicates identical text
    el_calls: list[str] = []
    el_lock = threading.Lock()
    b64_a = base64.b64encode(wav_a).decode("ascii")
    b64_b = base64.b64encode(wav_b).decode("ascii")

    class FakeResp:
        status_code = 200

        def __init__(self, audio_b64: str) -> None:
            self._b64 = audio_b64

        def json(self) -> Any:
            return {"audio_base64": self._b64, "alignment": None}

    def fake_post(url: str, *, headers: dict[str, str], json: dict[str, Any], timeout: float) -> FakeResp:
        with el_lock:
            el_calls.append(json["text"])
        return FakeResp(b64_b if "Second" in json["text"] else b64_a)

    import httpx

    monkeypatch.setattr(httpx, "post", fake_post)
    res_el = synthesize_chapter(
        bs,
        tmp_path / "el_conc",
        provider="elevenlabs",
        api_keys={"ELEVENLABS_API_KEY": "k"},
    )
    assert [r.beat_id for r in res_el] == ["b01", "b02", "b03"]
    assert res_el[1].duration_s > res_el[0].duration_s
    assert res_el[0].audio_path == res_el[2].audio_path
    assert len(el_calls) == 2


def test_build_timeline_skips_bubble_only_and_enforces_max_panel_frames():
    panels = [
        PanelInfo(id="p_art1", path="a1.jpg", width=800, height=1000, is_bubble_only=False),
        PanelInfo(id="p_bub", path="b1.jpg", width=800, height=1000, is_bubble_only=True),
        PanelInfo(id="p_art2", path="a2.jpg", width=800, height=1000, is_bubble_only=False),
    ]
    manifest = PanelManifest(chapter_id="ch01", panels=panels)
    bs = BeatSheet(
        series_title="S",
        chapter_id="ch01",
        beats=[
            Beat(id="b01", panels=["p_art1", "p_bub"], text="Long hold.", mood="tense", camera="pan_down"),
            Beat(id="b02", panels=["p_bub"], text="Bubble only beat.", mood="calm"),
            Beat(id="b03", panels=["p_art2"], text="Seven seconds.", mood="action"),
        ],
    )
    segs = build_timeline(
        bs,
        manifest,
        [("b01", 0.0, 2.0), ("b02", 2.0, 2.0), ("b03", 4.0, 7.0)],
        fps=24,
        trans_frames=6,
        min_panel_frames=24,
        max_panel_frames=72,  # 3.0s cap
    )
    # Bubble-only panel must never appear in the rendered timeline
    assert all(seg.panel_id != "p_bub" for seg in segs)
    # 7.0s = 168 frames -> 3 sub-cuts of 56 frames each (each <= 72)
    b03_segs = [s for s in segs if s.beat_id == "b03"]
    assert len(b03_segs) == 3
    assert len({s.camera for s in b03_segs}) >= 2
    for idx, seg in enumerate(segs):
        slot = (segs[idx + 1].start_frame - seg.start_frame) if idx < len(segs) - 1 else seg.n_frames
        assert slot <= 72
    assert segs[-1].start_frame + segs[-1].n_frames == round(11.0 * 24)


def test_load_kokoro_singleton_reused_across_chapters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import manhwa_recap.tts as tts_mod
    import onnxruntime as ort

    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CPUExecutionProvider"])

    init_count = {"n": 0}
    tone = (0.25 * np.sin(2.0 * np.pi * 440.0 * np.arange(4800) / 24000.0)).astype(np.float32)

    class FakeKokoro:
        def __init__(self, model_path: str, voices_path: str) -> None:
            init_count["n"] += 1

        def create(self, text: str, *, voice: str, speed: float, lang: str) -> tuple[np.ndarray, int]:
            return tone, 24000

    fake_mod = types.ModuleType("kokoro_onnx")
    fake_mod.Kokoro = FakeKokoro  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "kokoro_onnx", fake_mod)
    monkeypatch.setattr(tts_mod, "_KOKORO_CACHE", None)

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "kokoro-v1.0.int8.onnx").write_bytes(b"fake")
    (models_dir / "voices-v1.0.bin").write_bytes(b"fake")
    monkeypatch.setattr(tts_mod, "MODELS_DIR", models_dir)

    bs1 = BeatSheet(
        series_title="S",
        chapter_id="ch01",
        beats=[Beat(id="b01", panels=["p1"], text="Chapter one line.", mood="calm")],
    )
    bs2 = BeatSheet(
        series_title="S",
        chapter_id="ch02",
        beats=[Beat(id="b01", panels=["p1"], text="Chapter two line.", mood="calm")],
    )
    synthesize_chapter(bs1, tmp_path / "cache1", provider="kokoro")
    synthesize_chapter(bs2, tmp_path / "cache2", provider="kokoro")
    assert init_count["n"] == 1


def test_kokoro_model_selection_native_speed_and_incremental_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import manhwa_recap.tts as tts_mod
    import onnxruntime as ort

    # CUDA selects FP32 by default; CPU selects INT8 by default; explicit overrides win
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])
    assert tts_mod._resolve_kokoro_model_spec(None) == (
        "kokoro-v1.0.onnx",
        tts_mod._KOKORO_MODEL_URL,
        True,
    )
    assert tts_mod._resolve_kokoro_model_spec("int8") == (
        "kokoro-v1.0.int8.onnx",
        tts_mod._KOKORO_INT8_MODEL_URL,
        False,
    )
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    assert tts_mod._resolve_kokoro_model_spec(None) == (
        "kokoro-v1.0.int8.onnx",
        tts_mod._KOKORO_INT8_MODEL_URL,
        False,
    )
    assert tts_mod._resolve_kokoro_model_spec("fp32") == (
        "kokoro-v1.0.onnx",
        tts_mod._KOKORO_MODEL_URL,
        False,
    )

    # Native speed forwarded, cache key isolated by speed, and completed beat persisted before error
    tone = (0.25 * np.sin(2.0 * np.pi * 440.0 * np.arange(4800) / 24000.0)).astype(np.float32)
    seen_speeds: list[float] = []
    fail_second = {"on": True}

    class FakeKokoro:
        def __init__(self, model_path: str, voices_path: str) -> None:
            pass

        def create(self, text: str, *, voice: str, speed: float, lang: str) -> tuple[np.ndarray, int]:
            seen_speeds.append(speed)
            if "Second" in text and fail_second["on"]:
                raise RuntimeError("mid-chapter stop")
            return tone, 24000

    fake_mod = types.ModuleType("kokoro_onnx")
    fake_mod.Kokoro = FakeKokoro  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "kokoro_onnx", fake_mod)
    monkeypatch.setattr(tts_mod, "_KOKORO_CACHE", None)

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "kokoro-v1.0.int8.onnx").write_bytes(b"fake")
    (models_dir / "voices-v1.0.bin").write_bytes(b"fake")
    monkeypatch.setattr(tts_mod, "MODELS_DIR", models_dir)

    bs = BeatSheet(
        series_title="S",
        chapter_id="ch01",
        beats=[
            Beat(id="b01", panels=["p1"], text="First beat.", mood="calm"),
            Beat(id="b02", panels=["p2"], text="Second beat.", mood="calm"),
        ],
    )
    cache_dir = tmp_path / "kokoro_inc_cache"
    with pytest.raises(RuntimeError, match="mid-chapter stop"):
        synthesize_chapter(bs, cache_dir, provider="kokoro", speed=1.2)

    # First beat must already be cached on disk despite second beat failing
    assert len(list(cache_dir.glob("*.wav"))) == 1
    assert len(list(cache_dir.glob("*.json"))) == 1
    assert seen_speeds == [1.2, 1.2]

    # Retrying at same speed reuses first beat; different speed gets its own cache entry
    seen_speeds.clear()
    fail_second["on"] = False
    res_fast = synthesize_chapter(bs, cache_dir, provider="kokoro", speed=1.2)
    assert seen_speeds == [1.2]
    assert len(res_fast) == 2

    seen_speeds.clear()
    res_norm = synthesize_chapter(bs, cache_dir, provider="kokoro", speed=1.0)
    assert seen_speeds == [1.0, 1.0]
    assert res_norm[0].audio_path != res_fast[0].audio_path


def test_byo_alignment_recovers_after_long_adlib_and_missed_beats(tmp_path: Path):
    """After a 60-word ad-lib and skipped beats, subsequent beats re-lock instead of cascading."""
    bs = BeatSheet(
        series_title="S",
        chapter_id="ch01",
        beats=[
            Beat(id="b01", panels=["p1"], text="The storm gathers overhead.", mood="tense"),
            Beat(id="b02", panels=["p2"], text="Lightning splits the sky.", mood="action"),
            Beat(id="b03", panels=["p3"], text="Thunder shakes every tower.", mood="action"),
            Beat(id="b04", panels=["p4"], text="Pyo Wol steps through smoke.", mood="reveal"),
            Beat(id="b05", panels=["p5"], text="Nobody dares breathe now.", mood="tense"),
        ],
    )
    words: list[WordTiming] = [
        WordTiming(text="The", start=0.0, end=0.2),
        WordTiming(text="storm", start=0.2, end=0.5),
        WordTiming(text="gathers", start=0.5, end=0.9),
        WordTiming(text="overhead", start=0.9, end=1.4),
    ]
    # 60-word off-script ad-lib (exceeds default narrow lookahead of ~44 words) + b02/b03 skipped.
    t = 1.6
    for i in range(60):
        words.append(WordTiming(text=f"improvised{i}", start=t, end=t + 0.25))
        t += 0.28
    b04_start = t + 0.5
    words.extend(
        [
            WordTiming(text="Pyo", start=b04_start, end=b04_start + 0.3),
            WordTiming(text="Wol", start=b04_start + 0.3, end=b04_start + 0.6),
            WordTiming(text="steps", start=b04_start + 0.6, end=b04_start + 0.9),
            WordTiming(text="through", start=b04_start + 0.9, end=b04_start + 1.2),
            WordTiming(text="smoke", start=b04_start + 1.2, end=b04_start + 1.6),
            WordTiming(text="Nobody", start=b04_start + 2.0, end=b04_start + 2.3),
            WordTiming(text="dares", start=b04_start + 2.3, end=b04_start + 2.6),
            WordTiming(text="breathe", start=b04_start + 2.6, end=b04_start + 3.0),
            WordTiming(text="now", start=b04_start + 3.0, end=b04_start + 3.4),
        ]
    )

    aligned = align_byo_audio(tmp_path / "dummy.wav", bs, transcribed_words=words)
    assert aligned[0][0] == "b01" and len(aligned[0][3]) == 4
    assert aligned[1][3] == []
    assert aligned[2][3] == []
    assert aligned[3][0] == "b04" and len(aligned[3][3]) == 5
    assert abs(aligned[3][1] - b04_start) < 0.05
    assert aligned[4][0] == "b05" and len(aligned[4][3]) == 4
    assert abs(aligned[4][1] - (b04_start + 2.0)) < 0.05


def test_character_weighted_timings_respects_silence_bounds_and_punctuation_pauses():
    from manhwa_recap.tts import _character_weighted_timings

    words = _character_weighted_timings(
        "Wait. Nobody moves.",
        duration_s=3.0,
        speech_start_s=0.1,
        speech_end_s=2.8,
    )
    assert [w.text for w in words] == ["Wait.", "Nobody", "moves."]
    assert words[0].start == pytest.approx(0.1, abs=1e-3)
    assert words[-1].end == pytest.approx(2.8, abs=1e-3)
    # Period after "Wait." creates a clear pause before "Nobody" starts.
    assert words[1].start - words[0].end > 0.3
    # No extra pause between "Nobody" and "moves."
    assert abs(words[2].start - words[1].end) < 1e-3

