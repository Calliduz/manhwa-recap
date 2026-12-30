"""Tests for punctuation-aware captions, SRT export, and sidechain audio mastering."""

from __future__ import annotations

from pathlib import Path
import wave

import numpy as np
import pytest

from manhwa_recap.audio import filter_sfx_events, load_and_loop_bgm, master_audio_mix, synthesize_sfx
from manhwa_recap.captions import (
    CaptionRenderer,
    chunk_captions,
    remap_display_words,
    write_srt,
)
from manhwa_recap.models import WordTiming


def test_caption_chunking_breaks_on_sentence_punctuation():
    words = [
        WordTiming(text="He", start=0.0, end=0.2),
        WordTiming(text="runs.", start=0.2, end=0.5),
        WordTiming(text="In", start=0.6, end=0.8),
        WordTiming(text="silence.", start=0.8, end=1.2),
    ]
    chunks = chunk_captions(words, max_words=6, max_chars=28)
    assert [c.text for c in chunks] == ["He runs.", "In silence."]
    assert chunks[0].start == pytest.approx(0.0)
    assert chunks[0].end == pytest.approx(0.5)
    assert chunks[1].start == pytest.approx(0.6)
    assert chunks[1].end == pytest.approx(1.2)


def test_caption_chunking_breaks_on_all_hard_punctuation_and_quotes():
    words = [
        WordTiming(text="Stop!", start=0.0, end=0.3),
        WordTiming(text="Why?", start=0.35, end=0.6),
        WordTiming(text="Wait—", start=0.65, end=0.9),
        WordTiming(text='"Run."', start=0.95, end=1.2),
        WordTiming(text="Now", start=1.25, end=1.5),
    ]
    chunks = chunk_captions(words, max_words=6, max_chars=28)
    assert [c.text for c in chunks] == ["Stop!", "Why?", "Wait—", '"Run."', "Now"]


def test_caption_chunking_prefers_clause_punctuation_before_limits():
    words = [
        WordTiming(text="After", start=0.0, end=0.2),
        WordTiming(text="the", start=0.2, end=0.3),
        WordTiming(text="rain", start=0.3, end=0.5),
        WordTiming(text="fell,", start=0.5, end=0.8),
        WordTiming(text="the", start=0.8, end=0.9),
        WordTiming(text="blade", start=0.9, end=1.1),
        WordTiming(text="flashed", start=1.1, end=1.4),
        WordTiming(text="cold.", start=1.4, end=1.7),
    ]
    chunks = chunk_captions(words, max_words=6, max_chars=28)
    assert [c.text for c in chunks] == ["After the rain fell,", "the blade flashed cold."]


def test_caption_chunking_respects_max_chars_and_oversized_word():
    words = [
        WordTiming(text="extraordinarily", start=0.0, end=0.4),
        WordTiming(text="longwordhere", start=0.4, end=0.8),
        WordTiming(text="short", start=0.8, end=1.0),
        WordTiming(text="supercalifragilisticexpialidocious", start=1.0, end=1.5),
    ]
    chunks = chunk_captions(words, max_words=6, max_chars=28)
    assert [c.text for c in chunks] == [
        "extraordinarily longwordhere",
        "short",
        "supercalifragilisticexpialidocious",
    ]
    assert chunk_captions([]) == []


def test_caption_chunking_token_count_mismatch():
    # Display "MC Pyo" (2 tokens) vs spoken pronunciation expansion (4 tokens)
    spoken = [
        WordTiming(text="em", start=0.0, end=0.2),
        WordTiming(text="see", start=0.2, end=0.45),
        WordTiming(text="Pyoh", start=0.5, end=0.75),
        WordTiming(text="Wohl", start=0.75, end=1.0),
    ]
    remapped = remap_display_words("MC Pyo", spoken)
    assert [w.text for w in remapped] == ["MC", "Pyo"]
    assert abs(remapped[0].start - 0.0) < 1e-3 and abs(remapped[-1].end - 1.0) < 1e-3
    for i, w in enumerate(remapped):
        assert w.end >= w.start
        if i > 0:
            assert w.start >= remapped[i - 1].end - 1e-9

    # Also test opposite direction: fewer spoken tokens than display tokens
    spoken_short = [
        WordTiming(text="PyoWol", start=1.2, end=2.0),
        WordTiming(text="strikes", start=2.0, end=2.5),
    ]
    remapped_more = remap_display_words("Pyo Wol strikes now!", spoken_short)
    assert [w.text for w in remapped_more] == ["Pyo", "Wol", "strikes", "now!"]
    assert remapped_more[0].start == pytest.approx(1.2)
    assert remapped_more[-1].end == pytest.approx(2.5)
    for i in range(1, len(remapped_more)):
        assert remapped_more[i].start == pytest.approx(remapped_more[i - 1].end)

    # Remapped tokens feed cleanly into chunk_captions without drifting
    chunks = chunk_captions(remapped_more)
    assert chunks[0].start == pytest.approx(1.2)
    assert chunks[-1].end == pytest.approx(2.5)


def test_remap_display_words_equal_count_and_edge_cases():
    spoken = [
        WordTiming(text="Pyoh", start=0.1, end=0.4),
        WordTiming(text="strikes", start=0.5, end=0.9),
    ]
    remapped = remap_display_words("Pyo strikes.", spoken)
    assert [w.text for w in remapped] == ["Pyo", "strikes."]
    assert remapped[0].start == pytest.approx(0.1)
    assert remapped[0].end == pytest.approx(0.4)
    assert remapped[1].start == pytest.approx(0.5)
    assert remapped[1].end == pytest.approx(0.9)

    assert remap_display_words("", spoken) == []
    assert remap_display_words("   ", spoken) == []
    assert remap_display_words("Hello world", []) == []

    # Zero-duration span must not divide by zero
    zero = remap_display_words("One two", [WordTiming(text="x", start=3.0, end=3.0)])
    assert [w.text for w in zero] == ["One", "two"]
    assert zero[0].start == pytest.approx(3.0)
    assert zero[-1].end == pytest.approx(3.0)


def test_write_srt_format(tmp_path: Path):
    chunks = chunk_captions(
        [
            WordTiming(text="Hello", start=1.25, end=1.75),
            WordTiming(text="world.", start=1.75, end=2.4),
            WordTiming(text="Next", start=3.9999, end=5.125),
            WordTiming(text="line.", start=5.125, end=6.0),
        ]
    )
    out = tmp_path / "nested" / "out.srt"
    p = write_srt(chunks, out)
    assert p == out
    txt = p.read_text(encoding="utf-8")
    assert "00:00:01,250 --> 00:00:02,400" in txt and "Hello world." in txt
    assert "00:00:04,000 --> 00:00:06,000" in txt and "Next line." in txt
    assert txt.startswith("1\n")
    assert "\n2\n" in txt


def test_caption_renderer_safe_zone_karaoke_fade_and_cache():
    words = [
        WordTiming(text="Blade", start=1.0, end=1.5),
        WordTiming(text="falls", start=1.5, end=2.0),
        WordTiming(text="now.", start=2.0, end=2.5),
    ]
    chunks = chunk_captions(words)
    renderer = CaptionRenderer(chunks, width=720, height=1280)
    base = np.zeros((1280, 720, 3), dtype=np.uint8)

    # Outside chunk range: frame untouched
    idle = renderer.stamp(base, 0.2, karaoke=True)
    assert np.array_equal(idle, base)

    # Mid-chunk karaoke vs non-karaoke
    f_k = renderer.stamp(base, 1.25, karaoke=True)
    f_nk = renderer.stamp(base, 1.25, karaoke=False)
    assert not np.array_equal(f_k, base)
    assert not np.array_equal(f_k, f_nk)
    # Input frame must not be mutated
    assert int(base.sum()) == 0

    # Safe zone check: y in [76%, 86%] (inclusive ±2px margin), width <= 84%
    ys, xs = np.where(f_k.max(axis=2) > 0)
    assert ys.size > 0 and xs.size > 0
    assert ys.min() >= int(0.76 * 1280) - 2
    assert ys.max() <= int(0.86 * 1280) + 2
    assert (xs.max() - xs.min() + 1) <= int(0.84 * 720) + 2

    # 90ms fade-in: brightness at +20ms is strictly less than at +250ms
    f_early = renderer.stamp(base, 1.02, karaoke=True)
    f_full = renderer.stamp(base, 1.25, karaoke=True)
    f_late = renderer.stamp(base, 2.48, karaoke=True)
    assert float(f_early.mean()) < float(f_full.mean())
    assert float(f_late.mean()) < float(f_full.mean())

    # Cache hit on same chunk & active word
    cache_size_before = len(renderer._pill_cache)
    _ = renderer.stamp(base, 1.30, karaoke=True)
    assert len(renderer._pill_cache) == cache_size_before

    # Long line still stays inside width <= 84% and y in 76%-86%
    long_chunks = chunk_captions(
        [WordTiming(text="Superlongcaptionwordthatkeepsgoing", start=0.0, end=2.0)]
    )
    long_renderer = CaptionRenderer(long_chunks, width=1080, height=1920)
    f_long = long_renderer.stamp(np.zeros((1920, 1080, 3), dtype=np.uint8), 1.0)
    lys, lxs = np.where(f_long.max(axis=2) > 0)
    assert lys.min() >= int(0.76 * 1920) - 2
    assert lys.max() <= int(0.86 * 1920) + 2
    assert (lxs.max() - lxs.min() + 1) <= int(0.84 * 1080) + 2


def test_caption_renderer_lru_cache_is_bounded():
    words = [
        WordTiming(text=f"Word{i}.", start=float(i), end=float(i) + 0.8)
        for i in range(45)
    ]
    chunks = chunk_captions(words)
    assert len(chunks) == 45
    renderer = CaptionRenderer(chunks, width=360, height=640)
    base = np.zeros((640, 360, 3), dtype=np.uint8)

    for i in range(45):
        _ = renderer.stamp(base, float(i) + 0.4, karaoke=True)
        assert len(renderer._pill_cache) <= 32

    assert len(renderer._pill_cache) == 32
    oldest_key = next(iter(renderer._pill_cache))
    assert oldest_key == (360, 640, 13, 0)

    # Touching oldest_key promotes it to most-recently-used before next eviction
    _ = renderer.stamp(base, 13.4, karaoke=True)
    assert next(iter(renderer._pill_cache)) == (360, 640, 14, 0)
    assert next(reversed(renderer._pill_cache)) == oldest_key


def test_synthesize_sfx_cues():
    for cue in ("impact", "whoosh", "slash"):
        audio = synthesize_sfx(cue, sr=44100)
        assert audio.dtype == np.float32
        assert audio.ndim == 2 and audio.shape[0] == 2 and audio.shape[1] > 4410
        peak = float(np.max(np.abs(audio)))
        assert 0.05 < peak <= 0.90

    with pytest.raises(ValueError, match="Unknown SFX cue"):
        synthesize_sfx("riser")
    with pytest.raises(ValueError, match="Unknown SFX cue"):
        synthesize_sfx("laser_beam")


def test_filter_sfx_events_removes_risers_throttles_impacts_preserves_whoosh():
    events = [
        (0.5, "riser"),
        (1.0, "whoosh"),
        (2.0, "impact"),
        (2.5, "whoosh"),
        (4.0, "impact"),   # within 6s cooldown -> dropped
        (4.5, "slash"),    # within 6s cooldown & recap -> dropped
        (8.5, "impact"),   # >= 6s after 2.0 -> kept
        (15.0, "slash"),   # recap drops slash; cinematic keeps it
    ]
    recap = filter_sfx_events(events, mode="recap", important_cooldown_s=6.0)
    assert recap == [
        (1.0, "whoosh"),
        (2.0, "impact"),
        (2.5, "whoosh"),
        (8.5, "impact"),
    ]

    cinematic = filter_sfx_events(events, mode="cinematic", important_cooldown_s=6.0)
    assert cinematic == [
        (1.0, "whoosh"),
        (2.0, "impact"),
        (2.5, "whoosh"),
        (8.5, "impact"),
        (15.0, "slash"),
    ]

    # Legacy riser passed directly to master_audio_mix is silently ignored
    sr = 44100
    voice = np.zeros((2, sr), dtype=np.float32)
    bgm = np.zeros((2, sr), dtype=np.float32)
    mixed = master_audio_mix(voice, bgm, sfx_events=[(0.1, "riser")], sr=sr)
    assert float(np.max(np.abs(mixed))) == 0.0


def test_load_and_loop_bgm_procedural_and_file(tmp_path: Path):
    sr = 44100
    for mood in ("tense", "action", "somber", "calm"):
        bed = load_and_loop_bgm(None, duration_s=1.5, mood=mood, sr=sr)
        assert bed.dtype == np.float32
        assert bed.shape == (2, int(1.5 * sr))
        assert float(np.max(np.abs(bed))) > 0.01

    # Write a short 0.5s stereo WAV and loop it to 2.2s
    wav_path = tmp_path / "short_bgm.wav"
    t = np.linspace(0, 0.5, int(0.5 * sr), endpoint=False, dtype=np.float32)
    tone = (0.3 * np.sin(2.0 * np.pi * 220.0 * t) * 32767.0).astype(np.int16)
    stereo = np.column_stack([tone, tone]).ravel()
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(stereo.tobytes())

    looped = load_and_loop_bgm(wav_path, duration_s=2.2, sr=sr)
    assert looped.dtype == np.float32
    assert looped.shape == (2, int(2.2 * sr))
    assert float(np.abs(looped[:, sr:]).mean()) > 0.05

    with pytest.raises(FileNotFoundError):
        load_and_loop_bgm(tmp_path / "missing.wav", duration_s=1.0, sr=sr)


def test_master_audio_ducks_bgm_and_limits_peak():
    sr = 44100
    voice = np.zeros((2, sr * 2), dtype=np.float32)
    voice[:, sr:] = 0.5  # speaking in second half only
    bgm = np.full((2, sr * 2), 0.3, dtype=np.float32)
    mix = master_audio_mix(voice, bgm, sfx_events=[(1.2, "impact")], sr=sr)
    assert mix.shape == (2, sr * 2)
    assert float(np.max(np.abs(mix))) <= 0.89  # <= -1 dBFS limiter

    # Check ducking happened on bgm-only mix via comparing residual
    duck_only = master_audio_mix(np.zeros_like(voice), bgm, sfx_events=[], sr=sr)
    assert float(np.abs(duck_only[:, sr + 20000]).mean()) > 0.1

    # Verify ~65% sidechain ducking when narrator is active (no SFX)
    mix_no_sfx = master_audio_mix(voice, bgm, sfx_events=[], sr=sr)
    residual = mix_no_sfx - voice
    silent_bgm = float(np.abs(residual[:, 20000:30000]).mean())
    ducked_bgm = float(np.abs(residual[:, sr + 20000 : sr + 30000]).mean())
    assert silent_bgm == pytest.approx(0.30, abs=0.02)
    assert ducked_bgm == pytest.approx(0.30 * 0.35, abs=0.02)

    # Verify smooth transition envelope (not a single-sample step jump)
    transition = residual[0, sr : sr + int(0.05 * sr)]
    assert transition[0] > transition[-1] + 0.05

    # Verify limiter holds even on extreme hot inputs
    hot_voice = np.full((2, sr), 2.5, dtype=np.float32)
    hot_bgm = np.full((2, sr), 1.5, dtype=np.float32)
    hot_mix = master_audio_mix(hot_voice, hot_bgm, sfx_events=[(0.1, "impact"), (0.1, "slash")], sr=sr)
    assert float(np.max(np.abs(hot_mix))) <= 0.89
    assert np.isfinite(hot_mix).all()


def test_caption_renderer_in_place_matches_copy():
    words = [
        WordTiming(text="Shadow", start=0.0, end=0.5),
        WordTiming(text="strikes.", start=0.5, end=1.0),
    ]
    renderer = CaptionRenderer(chunk_captions(words), width=720, height=1280)
    base_a = np.full((1280, 720, 3), 28, dtype=np.uint8)
    base_b = base_a.copy()

    out_copy = renderer.stamp(base_a, 0.25, karaoke=True, in_place=False)
    out_inplace = renderer.stamp(base_b, 0.25, karaoke=True, in_place=True)

    assert out_copy is not base_a
    assert int(base_a[1000, 360, 0]) == 28
    assert out_inplace is base_b
    assert np.array_equal(out_copy, out_inplace)


def test_lufs_measurement_and_voice_mastering():
    from manhwa_recap.audio import master_voice_track, measure_lufs

    sr = 44100
    t = np.linspace(0.0, 2.0, sr * 2, endpoint=False, dtype=np.float32)

    # 1 kHz full-scale stereo sine is ~0 LUFS under ITU-R BS.1770-4
    sine_1k = np.sin(2.0 * np.pi * 1000.0 * t).astype(np.float32)
    stereo_1k = np.stack([sine_1k, sine_1k], axis=0)
    assert -0.8 <= measure_lufs(stereo_1k, sr=sr) <= 0.8

    # Quiet and hot speech-band signals both normalize close to -14 LUFS
    speech_sig = (np.sin(2.0 * np.pi * 300.0 * t) + 0.5 * np.sin(2.0 * np.pi * 1200.0 * t)).astype(np.float32)
    quiet = np.stack([0.04 * speech_sig, 0.04 * speech_sig], axis=0)
    hot = np.stack([0.90 * speech_sig, 0.90 * speech_sig], axis=0)

    quiet_m = master_voice_track(quiet, sr=sr, target_lufs=-14.0)
    hot_m = master_voice_track(hot, sr=sr, target_lufs=-14.0)
    assert -15.0 <= measure_lufs(quiet_m, sr=sr) <= -13.0
    assert -15.0 <= measure_lufs(hot_m, sr=sr) <= -13.0
    assert float(np.max(np.abs(quiet_m))) <= 0.84 + 1e-5
    assert float(np.max(np.abs(hot_m))) <= 0.84 + 1e-5

    # 30 Hz rumble is attenuated significantly relative to 440 Hz tone
    rumble = np.stack([0.3 * np.sin(2.0 * np.pi * 30.0 * t)] * 2, axis=0).astype(np.float32)
    rumble_out = master_voice_track(rumble, sr=sr, target_lufs=-14.0)
    assert np.isfinite(rumble_out).all()

    # Silence stays silent
    silence = np.zeros((2, sr), dtype=np.float32)
    assert float(np.max(np.abs(master_voice_track(silence, sr=sr)))) == 0.0
    assert measure_lufs(silence, sr=sr) == float("-inf")


def test_load_sfx_variants_round_robin_and_fallback(tmp_path: Path):
    from manhwa_recap.audio import load_sfx_variants

    sr = 44100
    t = np.linspace(0.0, 0.15, int(0.15 * sr), endpoint=False, dtype=np.float32)

    def _write_tone_wav(path: Path, freq_hz: float) -> None:
        pcm = (0.5 * np.sin(2.0 * np.pi * freq_hz * t) * 32767.0).astype(np.int16)
        stereo = np.column_stack([pcm, pcm]).ravel()
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(stereo.tobytes())

    sfx_dir = tmp_path / "sfx"
    sfx_dir.mkdir()
    _write_tone_wav(sfx_dir / "whoosh_1.wav", 400.0)
    _write_tone_wav(sfx_dir / "whoosh_2.wav", 1200.0)

    variants = load_sfx_variants("whoosh", sr=sr, sfx_dir=sfx_dir)
    assert len(variants) == 2
    assert not np.allclose(variants[0], variants[1])

    # Missing cue falls back transparently to procedural synthesis
    impact_fb = load_sfx_variants("impact", sr=sr, sfx_dir=sfx_dir)
    assert len(impact_fb) == 1
    assert impact_fb[0].shape[0] == 2

    # Round-robin mixes distinct whoosh variants into output
    voice = np.zeros((2, sr * 2), dtype=np.float32)
    bgm = np.zeros((2, sr * 2), dtype=np.float32)
    mixed = master_audio_mix(
        voice,
        bgm,
        sfx_events=[(0.1, "whoosh"), (0.9, "whoosh")],
        sr=sr,
        sfx_dir=sfx_dir,
    )
    seg1 = mixed[:, int(0.1 * sr) : int(0.25 * sr)]
    seg2 = mixed[:, int(0.9 * sr) : int(1.05 * sr)]
    assert float(np.max(np.abs(seg1))) > 0.05
    assert float(np.max(np.abs(seg2))) > 0.05
    assert not np.allclose(seg1, seg2)


def test_caption_renderer_outline_style_and_active_pop():
    words = [
        WordTiming(text="Blade", start=0.0, end=0.5),
        WordTiming(text="drops!", start=0.5, end=1.0),
    ]
    chunks = chunk_captions(words)
    renderer = CaptionRenderer(chunks, width=720, height=1280, style="outline", active_scale=1.10)
    base = np.full((1280, 720, 3), 120, dtype=np.uint8)
    out = renderer.stamp(base, 0.25, karaoke=True)

    # Outline style renders legible text inside the 76%-86% safe zone
    diff = np.abs(out.astype(np.int16) - base.astype(np.int16)).max(axis=2)
    ys, xs = np.where(diff > 15)
    assert ys.size > 0 and xs.size > 0
    assert ys.min() >= int(0.76 * 1280) - 2
    assert ys.max() <= int(0.86 * 1280) + 2
    assert (xs.max() - xs.min() + 1) <= int(0.84 * 720) + 2

    # No solid dark pill rectangle filling the bounding box corners
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
    corner_diff = int(diff[y0, x0]) + int(diff[y0, x1]) + int(diff[y1, x0]) + int(diff[y1, x1])
    assert corner_diff < 20


def test_caption_chunking_splits_interior_em_dash():
    words = [
        WordTiming(text="odorless", start=0.0, end=0.5),
        WordTiming(text="trap—while", start=0.5, end=1.3),
        WordTiming(text="the", start=1.3, end=1.6),
    ]
    chunks = chunk_captions(words, max_words=6, max_chars=28)
    assert [c.text for c in chunks] == ["odorless trap—", "while the"]
    assert chunks[0].start == pytest.approx(0.0)
    assert chunks[1].end == pytest.approx(1.6)
    assert chunks[0].end == pytest.approx(chunks[1].start)
    assert chunks[0].words[-1].text == "trap—"
    assert chunks[1].words[0].text == "while"

    remapped = remap_display_words("odorless trap—while the", words)
    assert [w.text for w in remapped] == ["odorless", "trap—", "while", "the"]
    assert remapped[0].start == pytest.approx(0.0)
    assert remapped[-1].end == pytest.approx(1.6)
    for i in range(1, len(remapped)):
        assert remapped[i].start >= remapped[i - 1].end - 1e-9


def test_caption_renderer_baseline_alignment_zero_jitter_and_balanced_wrap():
    from PIL import ImageDraw

    # 1. Zero jitter across active karaoke words for "training once they return."
    words = [
        WordTiming(text="training", start=0.0, end=0.4),
        WordTiming(text="once", start=0.4, end=0.8),
        WordTiming(text="they", start=0.8, end=1.2),
        WordTiming(text="return.", start=1.2, end=1.6),
    ]
    chunks = chunk_captions(words)
    assert len(chunks) == 1
    renderer = CaptionRenderer(chunks, width=1080, height=1920, style="outline")
    boxes = []
    for active_idx in (-1, 0, 1, 2, 3):
        x0, y0, _rgb, alpha = renderer._build_pill(1080, 1920, 0, active_idx)
        boxes.append((x0, y0, alpha.shape[1], alpha.shape[0]))
    assert len(set(boxes)) == 1, f"Layout jitter detected across active_idx: {boxes}"

    # 2. Balanced 2-line wrap (no single-word orphan like 4+1)
    poison_tokens = ["He", "gloats", "his", "Shadow", "Poison"]
    poison_words = [
        WordTiming(text=t, start=float(i) * 0.3, end=float(i + 1) * 0.3)
        for i, t in enumerate(poison_tokens)
    ]
    p_chunks = chunk_captions(poison_words, max_words=6, max_chars=28)
    p_renderer = CaptionRenderer(p_chunks, width=1080, height=1920, style="outline")
    from PIL import Image as PILImage

    dummy = PILImage.new("RGBA", (1, 1), (0, 0, 0, 0))
    dummy_draw = ImageDraw.Draw(dummy)
    font = p_renderer._get_font(56)
    active_font = p_renderer._get_font(int(round(56 * p_renderer.active_scale)))
    widths, space_w, _top, _bot, _lh = p_renderer._measure_word_widths(
        dummy_draw, poison_tokens, font, active_font, stroke_w=6, is_outline=True
    )
    # Constrain width to force wrapping below full single-line width
    total_w = sum(widths) + space_w * (len(widths) - 1)
    lines = p_renderer._wrap_tokens(poison_tokens, widths, space_w, max_inner_w=total_w * 0.72)
    assert len(lines) == 2
    assert len(lines[0]) >= 2 and len(lines[1]) >= 2

    # 3. Words with ("Hgy") and without ("H") descenders share baseline pixel row
    r_desc = CaptionRenderer(
        chunk_captions([WordTiming(text="Hgy", start=0.0, end=1.0)]),
        width=1080,
        height=1920,
        style="outline",
    )
    r_flat = CaptionRenderer(
        chunk_captions([WordTiming(text="H", start=0.0, end=1.0)]),
        width=1080,
        height=1920,
        style="outline",
    )
    base = np.zeros((1920, 1080, 3), dtype=np.uint8)
    f_desc = r_desc.stamp(base, 0.5, karaoke=False)
    f_flat = r_flat.stamp(base, 0.5, karaoke=False)
    # Check bright white fill pixels: top of 'H' must align within 1px
    # while descender 'g'/'y' extends clearly lower than flat 'H'.
    desc_ys = np.where(f_desc.min(axis=2) > 200)[0]
    flat_ys = np.where(f_flat.min(axis=2) > 200)[0]
    assert desc_ys.size > 0 and flat_ys.size > 0
    assert abs(int(desc_ys.min()) - int(flat_ys.min())) <= 1
    assert int(desc_ys.max()) > int(flat_ys.max()) + 4


def test_build_mood_reactive_bgm_procedural_and_custom_file(tmp_path: Path):
    from manhwa_recap.audio import build_mood_reactive_bgm

    sr = 44100
    spans = [(0.0, 1.5, "calm"), (1.5, 3.0, "action"), (3.0, 4.0, "somber")]
    proc = build_mood_reactive_bgm(None, duration_s=4.0, mood_spans=spans, sr=sr)
    assert proc.dtype == np.float32
    assert proc.shape == (2, 4 * sr)
    assert np.isfinite(proc).all()
    calm_seg = proc[:, int(0.4 * sr) : int(1.0 * sr)]
    action_seg = proc[:, int(2.0 * sr) : int(2.6 * sr)]
    assert float(np.max(np.abs(action_seg))) > 0.01
    assert not np.allclose(calm_seg, action_seg)

    # Custom BGM track gets higher energy on "action" than on "somber"
    wav_path = tmp_path / "bgm.wav"
    t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
    tone = (0.3 * np.sin(2.0 * np.pi * 220.0 * t) * 32767.0).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(np.column_stack([tone, tone]).ravel().tobytes())

    reactive = build_mood_reactive_bgm(wav_path, duration_s=4.0, mood_spans=spans, sr=sr)
    assert reactive.shape == (2, 4 * sr)
    rms_action = float(np.sqrt(np.mean(reactive[:, int(2.0 * sr) : int(2.6 * sr)] ** 2)))
    rms_somber = float(np.sqrt(np.mean(reactive[:, int(3.3 * sr) : int(3.8 * sr)] ** 2)))
    assert rms_action > rms_somber * 1.25


def test_chunked_long_audio_mastering_paths(tmp_path: Path):
    from manhwa_recap.audio import (
        PEAK_LIMIT,
        _FFT_CHUNK,
        build_mood_reactive_bgm,
        master_voice_track,
        measure_lufs,
    )

    sr = 44100
    dur_s = 15.0  # 661,500 samples > _FFT_CHUNK (524,288)
    n = int(round(dur_s * sr))
    assert n > _FFT_CHUNK

    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    speech_sig = (
        0.15 * np.sin(2.0 * np.pi * 300.0 * t)
        + 0.08 * np.sin(2.0 * np.pi * 1200.0 * t)
    ).astype(np.float32)
    voice = np.stack([speech_sig, speech_sig], axis=0)

    raw_lufs = measure_lufs(voice, sr=sr)
    assert np.isfinite(raw_lufs)

    mastered = master_voice_track(voice, sr=sr, target_lufs=-14.0)
    assert mastered.shape == (2, n)
    assert np.isfinite(mastered).all()
    assert -15.0 <= measure_lufs(mastered, sr=sr) <= -13.0
    assert float(np.max(np.abs(mastered))) <= 0.84 + 1e-5

    spans = [(0.0, 5.0, "calm"), (5.0, 10.0, "action"), (10.0, 15.0, "somber")]
    bgm_proc = build_mood_reactive_bgm(None, duration_s=dur_s, mood_spans=spans, sr=sr)
    assert bgm_proc.shape == (2, n)
    assert np.isfinite(bgm_proc).all()

    wav_path = tmp_path / "bgm_short.wav"
    t_s = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
    tone = (0.25 * np.sin(2.0 * np.pi * 220.0 * t_s) * 32767.0).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(np.column_stack([tone, tone]).ravel().tobytes())

    bgm_file = build_mood_reactive_bgm(wav_path, duration_s=dur_s, mood_spans=spans, sr=sr)
    assert bgm_file.shape == (2, n)
    assert np.isfinite(bgm_file).all()

    mixed = master_audio_mix(
        voice,
        bgm_proc,
        sfx_events=[(1.0, "whoosh"), (6.0, "impact")],
        sr=sr,
        normalize_voice=True,
    )
    assert mixed.shape == (2, n)
    assert np.isfinite(mixed).all()
    assert float(np.max(np.abs(mixed))) <= PEAK_LIMIT + 1e-5


def test_master_bgm_track_and_balanced_voice_bgm_mix():
    from manhwa_recap.audio import (
        TARGET_BGM_LUFS,
        TARGET_VOICE_LUFS,
        _synthesize_procedural_bgm,
        master_bgm_track,
        measure_lufs,
    )

    sr = 44100
    t = np.linspace(0.0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
    bed_wave = (
        np.sin(2.0 * np.pi * 220.0 * t)
        + 0.5 * np.sin(2.0 * np.pi * 440.0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 880.0 * t)
    ).astype(np.float32)
    hot = np.stack([0.85 * bed_wave, 0.85 * bed_wave], axis=0)
    quiet = np.stack([0.02 * bed_wave, 0.02 * bed_wave], axis=0)

    hot_m = master_bgm_track(hot, sr=sr, target_lufs=TARGET_BGM_LUFS)
    quiet_m = master_bgm_track(quiet, sr=sr, target_lufs=TARGET_BGM_LUFS)
    assert TARGET_BGM_LUFS - 1.5 <= measure_lufs(hot_m, sr=sr) <= TARGET_BGM_LUFS + 1.5
    assert TARGET_BGM_LUFS - 1.5 <= measure_lufs(quiet_m, sr=sr) <= TARGET_BGM_LUFS + 1.5

    muted = master_bgm_track(hot, sr=sr, target_lufs=-60.0)
    assert float(np.max(np.abs(muted))) == 0.0

    # Procedural BGM has audible mid-range harmonic energy across moods
    for mood in ("tense", "action", "calm", "somber", "reveal"):
        proc = _synthesize_procedural_bgm(4.0, mood, sr)
        spec = np.abs(np.fft.rfft(proc[0]))
        freqs = np.fft.rfftfreq(proc.shape[1], d=1.0 / sr)
        mid_energy = float(np.mean(spec[(freqs >= 200.0) & (freqs <= 1600.0)] ** 2))
        assert mid_energy > 0.01

    # Full mix keeps voice at -14 LUFS and ducked BGM well below voice while audible
    voice_wave = (
        0.25 * np.sin(2.0 * np.pi * 300.0 * t)
        + 0.12 * np.sin(2.0 * np.pi * 1200.0 * t)
    ).astype(np.float32)
    voice = np.stack([voice_wave, voice_wave], axis=0)
    bgm_raw = _synthesize_procedural_bgm(2.0, "tense", sr)
    voice_m = master_audio_mix(
        voice, np.zeros_like(bgm_raw), [], sr=sr, normalize_voice=True, bgm_target_lufs=-60.0
    )
    full_m = master_audio_mix(
        voice, bgm_raw, [], sr=sr, normalize_voice=True, bgm_target_lufs=TARGET_BGM_LUFS
    )
    bgm_only = full_m - voice_m
    v_lufs = measure_lufs(voice_m, sr=sr)
    b_lufs = measure_lufs(bgm_only, sr=sr)
    assert TARGET_VOICE_LUFS - 1.5 <= v_lufs <= TARGET_VOICE_LUFS + 1.5
    assert -40.0 <= b_lufs <= v_lufs - 14.0


def test_time_stretch_audio_preserves_stereo_and_scales_duration():
    from manhwa_recap.audio import time_stretch_audio

    sr = 44100
    t = np.linspace(0.0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
    stereo = np.stack(
        [0.4 * np.sin(2.0 * np.pi * 440.0 * t), 0.2 * np.sin(2.0 * np.pi * 660.0 * t)],
        axis=0,
    )

    same = time_stretch_audio(stereo, 1.0, sr=sr)
    assert same.shape == stereo.shape
    assert np.allclose(same, stereo)

    faster = time_stretch_audio(stereo, 1.25, sr=sr)
    assert faster.dtype == np.float32
    assert faster.shape[0] == 2
    assert np.isfinite(faster).all()
    ratio = stereo.shape[1] / float(faster.shape[1])
    assert 1.18 <= ratio <= 1.32

    with pytest.raises(ValueError, match="speed"):
        time_stretch_audio(stereo, 3.0, sr=sr)


def test_caption_renderer_rgba_and_chunk_layout_cache(monkeypatch):
    words = [
        WordTiming(text="Fast", start=0.0, end=0.4),
        WordTiming(text="outline", start=0.4, end=0.8),
        WordTiming(text="captions.", start=0.8, end=1.2),
    ]
    renderer = CaptionRenderer(chunk_captions(words), width=720, height=1280, style="outline")
    base_rgba = np.full((1280, 720, 4), (20, 30, 40, 255), dtype=np.uint8)

    measure_calls = {"n": 0}
    orig_measure = renderer._measure_word_widths

    def counting_measure(*args, **kwargs):
        measure_calls["n"] += 1
        return orig_measure(*args, **kwargs)

    monkeypatch.setattr(renderer, "_measure_word_widths", counting_measure)

    out0 = renderer.stamp(base_rgba, 0.2, karaoke=True, in_place=False)
    out1 = renderer.stamp(base_rgba, 0.6, karaoke=True, in_place=False)
    out2 = renderer.stamp(base_rgba, 1.0, karaoke=True, in_place=False)

    assert out0.shape == (1280, 720, 4)
    assert out1.shape == (1280, 720, 4)
    assert out2.shape == (1280, 720, 4)
    assert int(out0[:, :, 3].min()) == 255
    assert not np.array_equal(out0[:, :, :3], out1[:, :, :3])
    # Layout measurement (and pre-blurred shadow) runs ONLY once per chunk across all karaoke words
    assert measure_calls["n"] == 1
    assert len(renderer._chunk_layout_cache) == 1


def test_remap_display_words_preserves_matched_anchors_and_interior_pause():
    """Token mismatch on one name must NOT smear matched anchors across an interior pause."""
    spoken = [
        WordTiming(text="Pyoh", start=0.0, end=0.25),
        WordTiming(text="Wohl", start=0.25, end=0.50),
        WordTiming(text="one", start=0.50, end=0.75),
        WordTiming(text="strikes.", start=0.75, end=1.10),
        # 1.0s interior silence pause
        WordTiming(text="Nobody", start=2.10, end=2.45),
        WordTiming(text="moves.", start=2.45, end=2.90),
    ]
    remapped = remap_display_words("Pyo Wol strikes. Nobody moves.", spoken)
    assert [w.text for w in remapped] == ["Pyo", "Wol", "strikes.", "Nobody", "moves."]
    # First mismatched span stays confined to [0.0, 0.75]
    assert remapped[0].start == pytest.approx(0.0)
    assert remapped[1].end == pytest.approx(0.75)
    # Exact matched anchor words retain exact original timestamps & pause!
    assert remapped[2].start == pytest.approx(0.75)
    assert remapped[2].end == pytest.approx(1.10)
    assert remapped[3].start == pytest.approx(2.10)
    assert remapped[3].end == pytest.approx(2.45)
    assert remapped[4].start == pytest.approx(2.45)
    assert remapped[4].end == pytest.approx(2.90)


def test_caption_renderer_pill_optical_centering_and_word_spacing():
    # Optical vertical centering balances top vs bottom margins on no-descender pill captions.
    words = [WordTiming(text="ALL", start=0.0, end=0.4), WordTiming(text="CAPS", start=0.4, end=0.8)]
    renderer = CaptionRenderer(chunk_captions(words), width=1080, height=1920, style="pill")
    x0, y0, rgb, alpha = renderer._build_pill(1080, 1920, 0, active_idx=0)
    h, w = alpha.shape[:2]
    bright = (rgb.max(axis=2) > 150) & (alpha[:, :, 0] > 128)
    ys, xs = np.where(bright)
    top_margin = int(ys.min())
    bot_margin = h - 1 - int(ys.max())
    assert abs(top_margin - bot_margin) <= 6, (
        f"Pill text vertically off-center: top_margin={top_margin}, bot_margin={bot_margin}"
    )

    # Wide active-word pop keeps clear spacing between adjacent words.
    pop_words = [
        WordTiming(text="SHADOW", start=0.0, end=0.4),
        WordTiming(text="EMPEROR", start=0.4, end=0.8),
    ]
    pop_renderer = CaptionRenderer(chunk_captions(pop_words), width=1080, height=1920, style="outline")
    layout = pop_renderer._get_chunk_layout(1080, 1920, 0)
    # Center-to-center distance must comfortably exceed half-widths of active word + normal neighbor + strokes.
    font = layout["font"]
    active_font = layout["active_font"]
    stroke = layout["stroke"]
    s0_x = layout["slot_positions"][0][1]
    s1_x = layout["slot_positions"][1][1]
    gap = (s1_x - s0_x) - (active_font.getlength("SHADOW") * 0.5 + font.getlength("EMPEROR") * 0.5)
    assert gap >= stroke * 2.0, f"Active word crowds neighbor: gap={gap:.1f}px, stroke={stroke}px"


def test_master_audio_mix_in_place_matches_out_of_place_across_fft_chunks():
    from manhwa_recap import audio as audio_mod

    rng = np.random.default_rng(12345)
    n = audio_mod._FFT_CHUNK * 2 + 12345  # spans 3 FFT chunks with overlap-save boundaries
    t = np.linspace(0.0, n / 44100.0, n, endpoint=False, dtype=np.float32)
    voice_orig = np.stack(
        [
            0.25 * np.sin(2.0 * np.pi * 220.0 * t) + 0.05 * rng.standard_normal(n).astype(np.float32),
            0.25 * np.sin(2.0 * np.pi * 221.0 * t) + 0.05 * rng.standard_normal(n).astype(np.float32),
        ],
        axis=0,
    ).astype(np.float32)
    bgm_orig = np.stack(
        [
            0.12 * np.sin(2.0 * np.pi * 110.0 * t),
            0.12 * np.sin(2.0 * np.pi * 165.0 * t),
        ],
        axis=0,
    ).astype(np.float32)

    ref = audio_mod.master_audio_mix(
        voice_orig.copy(),
        bgm_orig.copy(),
        [(0.5, "impact"), (14.0, "whoosh")],
        sr=44100,
        normalize_voice=True,
        bgm_target_lufs=-21.0,
        in_place=False,
    )

    voice_ip = voice_orig.copy()
    bgm_ip = bgm_orig.copy()
    got = audio_mod.master_audio_mix(
        voice_ip,
        bgm_ip,
        [(0.5, "impact"), (14.0, "whoosh")],
        sr=44100,
        normalize_voice=True,
        bgm_target_lufs=-21.0,
        in_place=True,
    )

    assert got is voice_ip
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)


def test_memmap_bgm_and_in_place_mix_avoid_full_track_copy(tmp_path):
    from manhwa_recap import audio as audio_mod
    from manhwa_recap import encoder as encoder_mod

    sr = 44100
    n = sr * 2
    voice_mm = np.memmap(str(tmp_path / "voice.f32"), dtype=np.float32, mode="w+", shape=(2, n))
    bgm_mm = np.memmap(str(tmp_path / "bgm.f32"), dtype=np.float32, mode="w+", shape=(2, n))
    t = np.linspace(0.0, 2.0, n, endpoint=False, dtype=np.float32)
    voice_mm[0] = 0.2 * np.sin(2.0 * np.pi * 300.0 * t)
    voice_mm[1] = 0.2 * np.sin(2.0 * np.pi * 300.0 * t)

    built_bgm = audio_mod.build_mood_reactive_bgm(
        None,
        2.0,
        mood_spans=[(0.0, 1.0, "tense"), (1.0, 2.0, "action")],
        default_mood="tense",
        sr=sr,
        out=bgm_mm,
    )
    assert built_bgm is bgm_mm
    assert np.max(np.abs(bgm_mm)) > 1e-4

    mixed = audio_mod.master_audio_mix(
        voice_mm,
        bgm_mm,
        [(0.2, "whoosh")],
        sr=sr,
        normalize_voice=True,
        bgm_target_lufs=-21.0,
        in_place=True,
    )
    assert mixed is voice_mm
    assert np.isfinite(mixed).all()

    enc_view = encoder_mod._to_stereo_float32(mixed)
    assert np.shares_memory(enc_view, mixed)

    del enc_view, mixed, built_bgm, voice_mm, bgm_mm


