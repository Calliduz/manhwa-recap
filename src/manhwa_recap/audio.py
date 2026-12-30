"""Procedural SFX synthesis, seamless BGM looping, and sidechain-ducked audio mastering."""

from __future__ import annotations

from fractions import Fraction
import os
from pathlib import Path

import av
import numpy as np

from manhwa_recap.config import SFX_DIR

TARGET_VOICE_LUFS = -14.0
TARGET_BGM_LUFS = -21.0
PEAK_LIMIT = 0.89  # ~ -1 dBFS ceiling
_LIMIT_THRESHOLD = 0.72
_DUCK_AMOUNT = 0.65  # 65% sidechain attenuation when narrator speaks
_SFX_GAIN = 0.30
_SFX_GAIN_BY_CUE: dict[str, float] = {
    "whoosh": 0.28,
    "impact": 0.34,
    "slash": 0.30,
}
_TRANSITION_SFX: frozenset[str] = frozenset({"whoosh"})
_SUPPORTED_SFX: frozenset[str] = frozenset(_SFX_GAIN_BY_CUE.keys())
_SFX_AUDIO_EXTS: frozenset[str] = frozenset({".wav", ".mp3", ".ogg", ".flac", ".m4a"})
_FFT_CHUNK = 524_288  # ~11.9s @ 44.1 kHz
_FFT_PAD = 16_384     # ~0.37s overlap-save guard band
_BGM_TILE_S = 20.0

_MOOD_ENERGY: dict[str, float] = {
    "action": 1.14,
    "reveal": 1.08,
    "vow": 1.02,
    "tense": 1.00,
    "title": 1.00,
    "calm": 0.84,
    "somber": 0.78,
}

_MOOD_CHORDS: dict[str, tuple[float, ...]] = {
    "tense": (110.0, 164.81, 220.0, 261.63),     # Am minor tension pad (A2-E3-A3-C4)
    "action": (130.81, 196.0, 261.63, 311.13),   # Cm driving power voicing (C3-G3-C4-Eb4)
    "somber": (116.54, 174.61, 220.0, 277.18),   # Bbm melancholic warm pad
    "calm": (146.83, 220.0, 293.66, 329.63),     # Dsus2 open warm bed
    "reveal": (123.47, 185.0, 246.94, 311.13),   # B mysterious lift
    "vow": (138.59, 207.65, 277.18, 329.63),     # C#m resolute pad
    "title": (110.0, 220.0, 261.63, 329.63),     # Am cinematic wide chord
}

_MOOD_ARP: dict[str, tuple[float, ...]] = {
    "tense": (440.0, 523.25, 493.88, 392.0, 440.0, 329.63, 392.0, 349.23),
    "action": (523.25, 622.25, 783.99, 622.25, 587.33, 622.25, 523.25, 392.0),
    "somber": (440.0, 349.23, 392.0, 349.23, 293.66, 349.23, 329.63, 293.66),
    "calm": (587.33, 440.0, 659.25, 587.33, 440.0, 329.63, 440.0, 493.88),
    "reveal": (493.88, 622.25, 739.99, 622.25, 554.37, 493.88, 622.25, 493.88),
    "vow": (554.37, 659.25, 830.61, 659.25, 554.37, 493.88, 554.37, 415.3),
    "title": (440.0, 523.25, 659.25, 523.25, 493.88, 659.25, 523.25, 440.0),
}

_MOOD_BPM: dict[str, float] = {
    "action": 96.0,
    "tense": 78.0,
    "vow": 78.0,
    "reveal": 66.0,
    "title": 66.0,
    "calm": 60.0,
    "somber": 60.0,
}


def _fft_chunked_filter_in_place(buf: np.ndarray, filter_fn) -> None:
    """Apply overlap-save FFT filtering directly in place using ~4.4 MB temporary RAM."""
    n = buf.shape[-1]
    if n == 0:
        return
    if n <= _FFT_CHUNK:
        buf[...] = filter_fn(buf)
        return

    left_pad = np.empty((buf.shape[0], 0), dtype=np.float32) if buf.ndim == 2 else np.empty((0,), dtype=np.float32)
    for start in range(0, n, _FFT_CHUNK):
        end = min(n, start + _FFT_CHUNK)
        right_end = min(n, end + _FFT_PAD)
        tail = buf[..., start:right_end]
        if left_pad.shape[-1] > 0:
            window = np.concatenate([left_pad, tail], axis=-1)
        else:
            window = tail.astype(np.float32, copy=True)
        pad_len = left_pad.shape[-1]
        next_left = buf[..., max(0, end - _FFT_PAD) : end].copy()
        filtered = filter_fn(window)
        buf[..., start:end] = filtered[..., pad_len : pad_len + (end - start)]
        left_pad = next_left


def _fft_bandpass(
    signal: np.ndarray,
    sr: int,
    low_hz: float | None = None,
    high_hz: float | None = None,
    *,
    in_place: bool = False,
) -> np.ndarray:
    """Apply a smooth FFT frequency-domain low/high/band-pass filter (pure NumPy, chunked)."""
    n = signal.shape[-1]
    if n == 0:
        return signal if (in_place and signal.dtype == np.float32) else signal.astype(np.float32, copy=True)

    def _filter_slice(buf: np.ndarray) -> np.ndarray:
        m = buf.shape[-1]
        freqs = np.fft.rfftfreq(m, d=1.0 / sr)
        mask = np.ones_like(freqs, dtype=np.float32)
        if low_hz is not None and low_hz > 0.0:
            width = max(10.0, low_hz * 0.25)
            mask *= 0.5 * (1.0 + np.tanh((freqs - low_hz) / width))
        if high_hz is not None and high_hz > 0.0:
            width = max(10.0, high_hz * 0.25)
            mask *= 0.5 * (1.0 - np.tanh((freqs - high_hz) / width))
        spectrum = np.fft.rfft(buf, axis=-1)
        return np.fft.irfft(spectrum * mask, n=m, axis=-1).astype(np.float32)

    if in_place and signal.dtype == np.float32 and signal.flags.writeable:
        _fft_chunked_filter_in_place(signal, _filter_slice)
        return signal

    if n <= _FFT_CHUNK:
        return _filter_slice(signal)

    out = np.empty(signal.shape, dtype=np.float32)
    for start in range(0, n, _FFT_CHUNK):
        end = min(n, start + _FFT_CHUNK)
        w0 = max(0, start - _FFT_PAD)
        w1 = min(n, end + _FFT_PAD)
        filtered = _filter_slice(signal[..., w0:w1])
        off = start - w0
        out[..., start:end] = filtered[..., off : off + (end - start)]
    return out


def _peak_normalize(stereo: np.ndarray, target: float = 0.85) -> np.ndarray:
    peak = float(np.max(np.abs(stereo))) if stereo.size else 0.0
    if peak <= 1e-8:
        return stereo.astype(np.float32, copy=False)
    return (stereo * (target / peak)).astype(np.float32)


def _apply_fades(stereo: np.ndarray, fade_in_samples: int, fade_out_samples: int) -> np.ndarray:
    n = stereo.shape[1]
    if n == 0:
        return stereo
    fi = max(0, min(fade_in_samples, n // 2))
    fo = max(0, min(fade_out_samples, n // 2))
    if fi > 0:
        stereo[:, :fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)
    if fo > 0:
        stereo[:, -fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)
    return stereo


def synthesize_sfx(cue: str, sr: int = 44100) -> np.ndarray:
    """Synthesize a crisp stereo procedural SFX cue in float32 ``(2, n_samples)``."""
    cue_key = cue.strip().lower()
    if sr <= 0:
        raise ValueError(f"Sample rate must be positive, got {sr}")

    if cue_key == "impact":
        dur = 0.55
        n = max(1, int(round(dur * sr)))
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        rng = np.random.default_rng(101)

        # Sub-bass pitch drop: 145 Hz -> 36 Hz
        freq = 36.0 + (145.0 - 36.0) * np.exp(-t / 0.075)
        phase = 2.0 * np.pi * np.cumsum(freq) / sr
        sub = np.sin(phase) * np.exp(-t / 0.19)
        body = 0.45 * np.sin(2.0 * phase) * np.exp(-t / 0.09)

        noise = rng.standard_normal(n).astype(np.float32)
        punch = _fft_bandpass(noise, sr, low_hz=90.0, high_hz=1200.0) * np.exp(-t / 0.05)
        crack = _fft_bandpass(noise, sr, low_hz=1200.0, high_hz=4500.0) * np.exp(-t / 0.012)

        left = sub + body + 0.65 * punch + 0.35 * crack
        right = sub + body + 0.65 * np.roll(punch, 7) + 0.35 * np.roll(crack, 5)
        stereo = np.stack([left, right], axis=0).astype(np.float32)
        return _peak_normalize(_apply_fades(stereo, int(0.002 * sr), int(0.06 * sr)), 0.85)

    if cue_key == "whoosh":
        dur = 0.32
        n = max(1, int(round(dur * sr)))
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        u = t / dur
        rng = np.random.default_rng(202)

        noise_l = rng.standard_normal(n).astype(np.float32)
        noise_r = rng.standard_normal(n).astype(np.float32)
        low_band_l = _fft_bandpass(noise_l, sr, low_hz=160.0, high_hz=900.0)
        high_band_l = _fft_bandpass(noise_l, sr, low_hz=700.0, high_hz=3800.0)
        low_band_r = _fft_bandpass(noise_r, sr, low_hz=160.0, high_hz=900.0)
        high_band_r = _fft_bandpass(noise_r, sr, low_hz=700.0, high_hz=3800.0)

        sweep = np.sin(np.pi * u).astype(np.float32) ** 1.4
        env = np.sin(np.pi * u).astype(np.float32) ** 1.8
        pan_l = np.cos(0.5 * np.pi * u).astype(np.float32) * 0.7 + 0.3
        pan_r = np.sin(0.5 * np.pi * u).astype(np.float32) * 0.7 + 0.3

        left = ((1.0 - sweep) * low_band_l + sweep * high_band_l) * env * pan_l
        right = ((1.0 - sweep) * low_band_r + sweep * high_band_r) * env * pan_r
        stereo = np.stack([left, right], axis=0).astype(np.float32)
        return _peak_normalize(_apply_fades(stereo, int(0.015 * sr), int(0.04 * sr)), 0.80)

    if cue_key == "slash":
        dur = 0.32
        n = max(1, int(round(dur * sr)))
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        rng = np.random.default_rng(303)

        # Crisp metallic downward FM sweep + bright air hiss
        f_sweep = 4600.0 * np.exp(-t / 0.055) + 420.0
        phase = 2.0 * np.pi * np.cumsum(f_sweep) / sr
        ring = np.sin(phase) * np.exp(-t / 0.075)
        harmonic = 0.45 * np.sin(phase * 1.97 + 0.4) * np.exp(-t / 0.055)

        noise = rng.standard_normal(n).astype(np.float32)
        shimmer = _fft_bandpass(noise, sr, low_hz=2200.0, high_hz=9500.0) * np.exp(-t / 0.045)
        snap = _fft_bandpass(noise, sr, low_hz=900.0, high_hz=4200.0) * np.exp(-t / 0.01)

        left = 0.65 * ring + 0.55 * harmonic + 0.8 * shimmer + 0.5 * snap
        right = 0.65 * np.roll(ring, 11) + 0.55 * harmonic + 0.8 * np.roll(shimmer, 19) + 0.5 * snap
        stereo = np.stack([left, right], axis=0).astype(np.float32)
        return _peak_normalize(_apply_fades(stereo, int(0.002 * sr), int(0.04 * sr)), 0.82)

    raise ValueError(f"Unknown SFX cue: {cue!r}")


def filter_sfx_events(
    sfx_events: list[tuple[float, str]],
    *,
    mode: str = "recap",
    important_cooldown_s: float = 6.0,
    transition_cooldown_s: float = 0.8,
) -> list[tuple[float, str]]:
    """Drop removed/unknown cues and throttle non-transition SFX to important beats only."""
    ordered = sorted(
        ((float(t_s), str(cue).strip().lower()) for t_s, cue in sfx_events),
        key=lambda item: item[0],
    )
    is_recap = mode.strip().lower() != "cinematic"
    filtered: list[tuple[float, str]] = []
    last_transition_t: float | None = None
    last_important_t: float | None = None

    for time_s, cue_key in ordered:
        if cue_key not in _SUPPORTED_SFX:
            continue
        if is_recap and cue_key == "slash":
            continue
        if cue_key in _TRANSITION_SFX:
            if last_transition_t is None or (time_s - last_transition_t) >= transition_cooldown_s:
                filtered.append((time_s, cue_key))
                last_transition_t = time_s
        else:
            if last_important_t is None or (time_s - last_important_t) >= important_cooldown_s:
                filtered.append((time_s, cue_key))
                last_important_t = time_s

    return filtered


def _decode_audio_stereo(bgm_path: Path, sr: int) -> np.ndarray:
    """Decode any audio file supported by PyAV into float32 stereo ``(2, n_samples)``."""
    path = Path(bgm_path)
    if not path.exists():
        raise FileNotFoundError(f"BGM file not found: {path}")

    resampler = av.audio.resampler.AudioResampler(format="fltp", layout="stereo", rate=sr)
    chunks: list[np.ndarray] = []

    with av.open(str(path)) as container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            raise ValueError(f"No audio stream found in BGM file: {path}")
        stream = audio_streams[0]
        for frame in container.decode(stream):
            for resampled in resampler.resample(frame):
                arr = resampled.to_ndarray()
                if arr.ndim == 1:
                    arr = np.stack([arr, arr], axis=0)
                chunks.append(arr.astype(np.float32, copy=False))
        for resampled in resampler.resample(None):
            arr = resampled.to_ndarray()
            if arr.ndim == 1:
                arr = np.stack([arr, arr], axis=0)
            chunks.append(arr.astype(np.float32, copy=False))

    if not chunks:
        raise ValueError(f"BGM file decoded to zero audio samples: {path}")
    return np.concatenate(chunks, axis=1).astype(np.float32, copy=False)


def _loop_with_crossfade(
    clip: np.ndarray,
    target_samples: int,
    sr: int,
    *,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Trim or smoothly loop a stereo clip to exactly ``target_samples`` using equal-power crossfade."""
    clip_len = clip.shape[1]
    buf = (
        out
        if (out is not None and out.shape == (2, max(0, target_samples)) and out.dtype == np.float32)
        else np.zeros((2, max(0, target_samples)), dtype=np.float32)
    )
    if target_samples <= 0 or clip_len == 0:
        if out is not None and target_samples > 0:
            buf[...] = 0.0
        return buf

    if clip_len >= target_samples:
        buf[...] = clip[:, :target_samples]
        return _apply_fades(buf, int(0.02 * sr), int(0.2 * sr))

    xfade = min(int(1.5 * sr), clip_len // 4)
    if xfade <= 1:
        pos = 0
        while pos < target_samples:
            take = min(clip_len, target_samples - pos)
            buf[:, pos : pos + take] = clip[:, :take]
            pos += take
        return _apply_fades(buf, int(0.02 * sr), int(0.2 * sr))

    step = clip_len - xfade
    theta = np.linspace(0.0, 0.5 * np.pi, xfade, dtype=np.float32)
    fade_in = np.sin(theta)
    fade_out = np.cos(theta)

    written = min(clip_len, target_samples)
    buf[:, :written] = clip[:, :written]
    pos = written

    while pos < target_samples:
        ov_start = pos - xfade
        ov_len = min(xfade, target_samples - ov_start)
        if ov_len > 0:
            buf[:, ov_start : ov_start + ov_len] = (
                buf[:, ov_start : ov_start + ov_len] * fade_out[:ov_len]
                + clip[:, :ov_len] * fade_in[:ov_len]
            )
        rem_start = xfade
        rem_end = min(clip_len, rem_start + (target_samples - pos))
        copy_len = rem_end - rem_start
        if copy_len > 0:
            buf[:, pos : pos + copy_len] = clip[:, rem_start:rem_end]
            pos += copy_len
        else:
            pos += step

    return _apply_fades(buf, int(0.02 * sr), int(0.2 * sr))


def _synthesize_procedural_bgm_raw(duration_s: float, mood: str, sr: int) -> np.ndarray:
    """Generate a single finite musical stereo ambient bed with warm pads and motif."""
    n = max(0, int(round(duration_s * sr)))
    if n == 0:
        return np.zeros((2, 0), dtype=np.float32)

    mood_key = mood.strip().lower()
    chord = _MOOD_CHORDS.get(mood_key, _MOOD_CHORDS["tense"])
    arp = _MOOD_ARP.get(mood_key, _MOOD_ARP["tense"])
    bpm = _MOOD_BPM.get(mood_key, 72.0)
    t = np.linspace(0.0, duration_s, n, endpoint=False, dtype=np.float32)

    # Warm stereo chorus pad with gentle slow harmonic movement across the tile.
    left = np.zeros(n, dtype=np.float32)
    right = np.zeros(n, dtype=np.float32)
    for idx, base_hz in enumerate(chord):
        amp = 0.34 / (idx + 1.0)
        detune = 1.0 + 0.0028 * (idx + 1)
        lfo = 0.70 + 0.30 * np.sin(2.0 * np.pi * (0.10 + 0.035 * idx) * t + idx * 1.1)
        # Fundamental + warm soft second harmonic for laptop/phone speaker translation.
        fund_l = np.sin(2.0 * np.pi * base_hz * t + idx * 0.4)
        fund_r = np.sin(2.0 * np.pi * (base_hz * detune) * t + idx * 1.3)
        harm_l = 0.28 * np.sin(4.0 * np.pi * base_hz * t + idx * 0.7)
        harm_r = 0.28 * np.sin(4.0 * np.pi * (base_hz * detune) * t + idx * 1.7)
        left += amp * lfo * (fund_l + harm_l)
        right += amp * lfo * (fund_r + harm_r)

    # Soft musical arpeggio / plucked-bell motif (260-1320 Hz band, subtle behind voice).
    step_s = 60.0 / bpm
    n_steps = max(1, int(duration_s / step_s))
    note_dur_s = min(1.8, step_s * 1.9)
    note_len = max(1, int(round(note_dur_s * sr)))
    for s_idx in range(n_steps):
        start_i = int(round(s_idx * step_s * sr))
        if start_i >= n:
            break
        end_i = min(n, start_i + note_len)
        seg_n = end_i - start_i
        if seg_n <= 8:
            continue
        freq = arp[s_idx % len(arp)]
        lt = np.linspace(0.0, seg_n / float(sr), seg_n, endpoint=False, dtype=np.float32)
        env = (1.0 - np.exp(-lt / 0.018)) * np.exp(-lt / 0.55)
        vel = 0.14 if (s_idx % 4 == 0) else 0.095
        tone = vel * env * (
            np.sin(2.0 * np.pi * freq * lt)
            + 0.30 * np.sin(4.0 * np.pi * freq * lt) * np.exp(-lt / 0.25)
        )
        pan_r = 0.42 + 0.16 * float(np.sin(s_idx * 1.3))
        pan_l = 1.0 - pan_r
        left[start_i:end_i] += tone * pan_l * 1.6
        right[start_i:end_i] += tone * pan_r * 1.6

    # Subtle muted low-end rhythmic pulse for tension/action momentum.
    if mood_key in {"action", "tense"}:
        pulse_hz = chord[0] * 0.5
        beat_step_s = 60.0 / bpm if mood_key == "action" else 120.0 / bpm
        pulse_len = min(n, max(1, int(round(0.32 * sr))))
        pulse_amp = 0.20 if mood_key == "action" else 0.13
        p_idx = 0
        while True:
            start_i = int(round(p_idx * beat_step_s * sr))
            if start_i >= n:
                break
            end_i = min(n, start_i + pulse_len)
            seg_n = end_i - start_i
            if seg_n > 4:
                lt = np.linspace(0.0, seg_n / float(sr), seg_n, endpoint=False, dtype=np.float32)
                p_env = (1.0 - np.exp(-lt / 0.012)) * np.exp(-lt / 0.11)
                pulse = pulse_amp * p_env * np.sin(2.0 * np.pi * pulse_hz * lt)
                left[start_i:end_i] += pulse
                right[start_i:end_i] += pulse
            p_idx += 1

    # Soft filtered atmosphere texture for tension/action/reveal moods.
    if mood_key in {"tense", "action", "reveal"}:
        rng = np.random.default_rng(707)
        air_l = _fft_bandpass(rng.standard_normal(n).astype(np.float32), sr, low_hz=180.0, high_hz=900.0)
        air_r = _fft_bandpass(rng.standard_normal(n).astype(np.float32), sr, low_hz=180.0, high_hz=900.0)
        left += 0.06 * air_l
        right += 0.06 * air_r

    stereo = np.stack([left, right], axis=0).astype(np.float32)
    stereo = _fft_bandpass(stereo, sr, low_hz=45.0, high_hz=2400.0)
    return _peak_normalize(stereo, 0.35)


def _make_seamless_mood_tile(mood: str, tile_dur_s: float, sr: int) -> np.ndarray:
    """Create a click-free modulo-loopable procedural mood tile via equal-power wrap crossfade."""
    target_n = max(1, int(round(tile_dur_s * sr)))
    xfade = min(int(1.5 * sr), target_n // 4)
    if xfade <= 1:
        return _synthesize_procedural_bgm_raw(tile_dur_s, mood, sr)
    raw = _synthesize_procedural_bgm_raw((target_n + xfade) / float(sr), mood, sr)
    if raw.shape[1] < target_n + xfade:
        return raw[:, :target_n].copy()
    tile = raw[:, :target_n].copy()
    theta = np.linspace(0.0, 0.5 * np.pi, xfade, dtype=np.float32)
    fade_in = np.sin(theta)
    fade_out = np.cos(theta)
    tail = raw[:, target_n : target_n + xfade]
    # Blend tail into the beginning so tile[:, -1] connects seamlessly into tile[:, 0].
    tile[:, :xfade] = tile[:, :xfade] * fade_in + tail * fade_out
    return tile


def _write_tiled(dst: np.ndarray, tile: np.ndarray, start_idx: int, end_idx: int) -> None:
    """Fill ``dst[:, start_idx:end_idx]`` with a seamless modulo-indexed loop of ``tile``."""
    t_len = tile.shape[1]
    if t_len == 0 or end_idx <= start_idx:
        return
    pos = start_idx
    while pos < end_idx:
        t_off = pos % t_len
        take = min(end_idx - pos, t_len - t_off)
        dst[:, pos : pos + take] = tile[:, t_off : t_off + take]
        pos += take


def _read_tiled(tile: np.ndarray, start_idx: int, end_idx: int) -> np.ndarray:
    buf = np.empty((2, max(0, end_idx - start_idx)), dtype=np.float32)
    if buf.shape[1] == 0:
        return buf
    t_len = tile.shape[1]
    pos = start_idx
    out_off = 0
    while pos < end_idx:
        t_off = pos % t_len
        take = min(end_idx - pos, t_len - t_off)
        buf[:, out_off : out_off + take] = tile[:, t_off : t_off + take]
        pos += take
        out_off += take
    return buf


def _synthesize_procedural_bgm(
    duration_s: float,
    mood: str,
    sr: int,
    *,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Generate a subtle, stereo ambient bed matched to the scene mood (tiled for long tracks)."""
    n = max(0, int(round(duration_s * sr)))
    if n == 0:
        return np.zeros((2, 0), dtype=np.float32)

    buf = out if (out is not None and out.shape == (2, n) and out.dtype == np.float32) else None
    if duration_s > 24.0:
        tile = _make_seamless_mood_tile(mood, _BGM_TILE_S, sr)
        target = buf if buf is not None else np.empty((2, n), dtype=np.float32)
        _write_tiled(target, tile, 0, n)
        return _apply_fades(target, int(0.08 * sr), int(0.25 * sr))

    stereo = _synthesize_procedural_bgm_raw(duration_s, mood, sr)
    if buf is not None:
        buf[...] = stereo
        return _apply_fades(buf, int(0.08 * sr), int(0.25 * sr))
    return _apply_fades(stereo, int(0.08 * sr), int(0.25 * sr))


def load_and_loop_bgm(
    bgm_path: Path | None,
    duration_s: float,
    mood: str = "tense",
    sr: int = 44100,
    *,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Load and seamlessly loop a BGM file, or synthesize a procedural ambient bed."""
    target_samples = max(0, int(round(duration_s * sr)))
    if target_samples == 0:
        return np.zeros((2, 0), dtype=np.float32)

    if bgm_path is None:
        return _synthesize_procedural_bgm(duration_s, mood, sr, out=out)

    decoded = _decode_audio_stereo(Path(bgm_path), sr)
    return _loop_with_crossfade(decoded, target_samples, sr, out=out)


def _normalize_mood_spans(
    mood_spans: list[tuple[float, float, str]] | None,
    duration_s: float,
    default_mood: str,
) -> list[tuple[float, float, str]]:
    dur = max(0.0, float(duration_s))
    if dur <= 0.0:
        return []
    fallback = default_mood.strip().lower() or "tense"
    if not mood_spans:
        return [(0.0, dur, fallback)]

    cleaned: list[tuple[float, float, str]] = []
    for raw_s, raw_e, raw_mood in sorted(mood_spans, key=lambda x: float(x[0])):
        s = max(0.0, min(dur, float(raw_s)))
        e = max(s, min(dur, float(raw_e)))
        if e - s <= 1e-4:
            continue
        m = str(raw_mood).strip().lower() or fallback
        if cleaned and cleaned[-1][2] == m and s <= cleaned[-1][1] + 0.05:
            cleaned[-1] = (cleaned[-1][0], max(cleaned[-1][1], e), m)
        else:
            if cleaned and s > cleaned[-1][1] + 1e-4:
                cleaned[-1] = (cleaned[-1][0], s, cleaned[-1][2])
            cleaned.append((s, e, m))

    if not cleaned:
        return [(0.0, dur, fallback)]
    if cleaned[0][0] > 0.0:
        cleaned[0] = (0.0, cleaned[0][1], cleaned[0][2])
    if cleaned[-1][1] < dur:
        cleaned[-1] = (cleaned[-1][0], dur, cleaned[-1][2])
    return cleaned


def build_mood_reactive_bgm(
    bgm_path: Path | None,
    duration_s: float,
    mood_spans: list[tuple[float, float, str]] | None = None,
    default_mood: str = "tense",
    sr: int = 44100,
    *,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Build a BGM track that dynamically shifts mood beds or energy across beat spans."""
    target_samples = max(0, int(round(duration_s * sr)))
    if target_samples == 0:
        return np.zeros((2, 0), dtype=np.float32)

    spans = _normalize_mood_spans(mood_spans, duration_s, default_mood)
    if not spans:
        return load_and_loop_bgm(bgm_path, duration_s, mood=default_mood, sr=sr, out=out)

    if bgm_path is not None:
        base = load_and_loop_bgm(bgm_path, duration_s, mood=default_mood, sr=sr, out=out)
        if len(spans) == 1:
            return base
        hop = max(1, int(round(0.005 * sr)))
        n_hops = (target_samples + hop - 1) // hop
        hop_gains = np.ones(n_hops, dtype=np.float32)
        for s_s, e_s, mood in spans:
            h0 = max(0, min(n_hops, int(round((s_s * sr) / float(hop)))))
            h1 = max(h0, min(n_hops, int(round((e_s * sr) / float(hop)))))
            hop_gains[h0:h1] = _MOOD_ENERGY.get(mood, 1.0)
        # Smooth energy transitions over ~0.6s at hop resolution (tiny memory footprint).
        win = max(1, min(n_hops, int(round(0.6 * sr / float(hop)))))
        if win > 1:
            pad_l = win // 2
            pad_r = win - 1 - pad_l
            padded = np.pad(hop_gains.astype(np.float64), (pad_l, pad_r), mode="edge")
            csum = np.concatenate(([0.0], np.cumsum(padded)))
            hop_gains = ((csum[win:] - csum[:-win]) / float(win)).astype(np.float32)
        centers = (np.arange(n_hops, dtype=np.float64) + 0.5) * hop
        for start in range(0, target_samples, _FFT_CHUNK):
            end = min(target_samples, start + _FFT_CHUNK)
            local_g = np.interp(np.arange(start, end, dtype=np.float64), centers, hop_gains).astype(np.float32)
            base[:, start:end] *= local_g[np.newaxis, :]
            np.clip(base[:, start:end], -0.95, 0.95, out=base[:, start:end])
        return base

    unique_moods = {m for _, _, m in spans}
    if len(unique_moods) == 1:
        return _synthesize_procedural_bgm(duration_s, spans[0][2], sr, out=out)

    # Synthesize ONE seamless 20s tile per unique mood and stitch into a single output buffer.
    tile_dur = min(duration_s, _BGM_TILE_S)
    tiles: dict[str, np.ndarray] = {
        m: _make_seamless_mood_tile(m, tile_dur, sr)
        for m in unique_moods
    }
    span_idx: list[tuple[int, int, str]] = []
    for s_s, e_s, mood in spans:
        i0 = max(0, min(target_samples, int(round(s_s * sr))))
        i1 = max(i0, min(target_samples, int(round(e_s * sr))))
        if i1 > i0:
            span_idx.append((i0, i1, mood))

    buf = (
        out
        if (out is not None and out.shape == (2, target_samples) and out.dtype == np.float32)
        else np.zeros((2, target_samples), dtype=np.float32)
    )
    if out is not None:
        buf[...] = 0.0
    for i0, i1, mood in span_idx:
        _write_tiled(buf, tiles[mood], i0, i1)

    # Smooth equal-power crossfade across each span boundary.
    xfade_half_target = max(1, int(round(0.4 * sr)))
    for k in range(1, len(span_idx)):
        prev_i0, prev_i1, prev_mood = span_idx[k - 1]
        cur_i0, cur_i1, cur_mood = span_idx[k]
        if prev_mood == cur_mood:
            continue
        mid = cur_i0
        half = min(xfade_half_target, (prev_i1 - prev_i0) // 2, (cur_i1 - cur_i0) // 2)
        if half <= 1:
            continue
        b0 = max(0, mid - half)
        b1 = min(target_samples, mid + half)
        length = b1 - b0
        if length <= 1:
            continue
        theta = np.linspace(0.0, 0.5 * np.pi, length, dtype=np.float32)
        fade_out = np.cos(theta)
        fade_in = np.sin(theta)
        seg_prev = _read_tiled(tiles[prev_mood], b0, b1)
        seg_cur = _read_tiled(tiles[cur_mood], b0, b1)
        buf[:, b0:b1] = seg_prev * fade_out[np.newaxis, :] + seg_cur * fade_in[np.newaxis, :]

    return _apply_fades(buf, int(0.08 * sr), int(0.25 * sr))


def _to_stereo_float32(audio: np.ndarray) -> np.ndarray:
    arr = np.asanyarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return np.stack([arr, arr], axis=0)
    if arr.ndim == 2:
        if arr.shape[0] == 2:
            return arr
        if arr.shape[0] == 1:
            return np.repeat(arr, 2, axis=0)
        if arr.shape[1] == 2:
            return arr.T
        if arr.shape[1] == 1:
            return np.repeat(arr.T, 2, axis=0)
    raise ValueError(f"Expected mono or stereo audio array, got shape {arr.shape}")


def _compute_sidechain_hops(voice_stereo: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
    """Compute 5ms hop-level sidechain ducking gain without full-track float64 temporaries."""
    n = voice_stereo.shape[1]
    hop = max(1, int(round(0.005 * sr)))
    if n == 0:
        return np.ones(0, dtype=np.float32), hop

    n_hops = (n + hop - 1) // hop
    hop_env = np.empty(n_hops, dtype=np.float32)
    hops_per_chunk = max(1, _FFT_CHUNK // hop)

    for h0 in range(0, n_hops, hops_per_chunk):
        h1 = min(n_hops, h0 + hops_per_chunk)
        s0 = h0 * hop
        s1 = min(n, h1 * hop)
        chunk_energy = np.max(np.abs(voice_stereo[:, s0:s1]), axis=0)
        pad_len = (h1 - h0) * hop - chunk_energy.shape[0]
        if pad_len > 0:
            chunk_energy = np.pad(chunk_energy, (0, pad_len), mode="constant")
        hop_env[h0:h1] = chunk_energy.reshape(h1 - h0, hop).mean(axis=1)

    noise_floor = 0.015
    full_speech = 0.06
    raw_active = np.clip((hop_env - noise_floor) / (full_speech - noise_floor), 0.0, 1.0)

    hop_s = hop / float(sr)
    alpha_att = float(1.0 - np.exp(-hop_s / 0.025))  # 25ms fast attack
    alpha_rel = float(1.0 - np.exp(-hop_s / 0.180))  # ~180ms smooth release

    smooth = np.empty(n_hops, dtype=np.float32)
    state = 0.0
    for i, target in enumerate(raw_active):
        coeff = alpha_att if target > state else alpha_rel
        state += coeff * (float(target) - state)
        smooth[i] = state

    return (1.0 - _DUCK_AMOUNT * smooth).astype(np.float32), hop


def _compute_sidechain_gain(voice_stereo: np.ndarray, sr: int) -> np.ndarray:
    """Compute a smooth ~180ms-release envelope applying 65% ducking while voice is active."""
    n = voice_stereo.shape[1]
    if n == 0:
        return np.ones(0, dtype=np.float32)
    hop_gains, hop = _compute_sidechain_hops(voice_stereo, sr)
    centers = (np.arange(hop_gains.shape[0], dtype=np.float64) + 0.5) * hop
    out = np.empty(n, dtype=np.float32)
    for start in range(0, n, _FFT_CHUNK):
        end = min(n, start + _FFT_CHUNK)
        out[start:end] = np.interp(
            np.arange(start, end, dtype=np.float64),
            centers,
            hop_gains,
        ).astype(np.float32)
    return out


def _soft_limit(
    mix: np.ndarray,
    threshold: float = _LIMIT_THRESHOLD,
    ceiling: float = PEAK_LIMIT,
    *,
    in_place: bool = False,
) -> np.ndarray:
    """Transparent linear pass below threshold, smooth tanh soft-knee limiting to ceiling (chunked)."""
    out = mix if (in_place and mix.dtype == np.float32) else np.empty(mix.shape, dtype=np.float32)
    n = mix.shape[-1]
    headroom = max(1e-6, ceiling - threshold)
    for start in range(0, n, _FFT_CHUNK):
        end = min(n, start + _FFT_CHUNK)
        x = mix[..., start:end]
        abs_x = np.abs(x)
        over = np.maximum(0.0, abs_x - threshold)
        limited_mag = np.where(
            abs_x <= threshold,
            abs_x,
            threshold + headroom * np.tanh(over / headroom),
        )
        limited = np.sign(x) * limited_mag
        out[..., start:end] = np.clip(limited, -ceiling, ceiling).astype(np.float32)
    return out


def _k_weight_response(m: int, sr: int) -> np.ndarray:
    freqs = np.fft.rfftfreq(m, d=1.0 / float(sr))
    z_inv = np.exp(-2j * np.pi * freqs / float(sr))
    z_inv2 = z_inv * z_inv

    # Stage 1: +4 dB high-shelf pre-filter (RBJ coefficients for arbitrary sample rate).
    f0_s = 1681.974450955533
    q_s = 0.7071752369554196
    db_gain = 3.999843853973347
    amp = 10.0 ** (db_gain / 40.0)
    w0 = 2.0 * np.pi * f0_s / float(sr)
    cos_w = np.cos(w0)
    sin_w = np.sin(w0)
    alpha = sin_w / (2.0 * q_s)
    two_sqrt_a_alpha = 2.0 * np.sqrt(amp) * alpha

    b0 = amp * ((amp + 1.0) + (amp - 1.0) * cos_w + two_sqrt_a_alpha)
    b1 = -2.0 * amp * ((amp - 1.0) + (amp + 1.0) * cos_w)
    b2 = amp * ((amp + 1.0) + (amp - 1.0) * cos_w - two_sqrt_a_alpha)
    a0 = (amp + 1.0) - (amp - 1.0) * cos_w + two_sqrt_a_alpha
    a1 = 2.0 * ((amp - 1.0) - (amp + 1.0) * cos_w)
    a2 = (amp + 1.0) - (amp - 1.0) * cos_w - two_sqrt_a_alpha
    h_shelf = (b0 + b1 * z_inv + b2 * z_inv2) / (a0 + a1 * z_inv + a2 * z_inv2)

    # Stage 2: 38 Hz RLB high-pass biquad.
    f0_h = 38.13547087602444
    q_h = 0.5003270373238773
    w0_h = 2.0 * np.pi * f0_h / float(sr)
    cos_wh = np.cos(w0_h)
    alpha_h = np.sin(w0_h) / (2.0 * q_h)

    hb0 = (1.0 + cos_wh) * 0.5
    hb1 = -(1.0 + cos_wh)
    hb2 = (1.0 + cos_wh) * 0.5
    ha0 = 1.0 + alpha_h
    ha1 = -2.0 * cos_wh
    ha2 = 1.0 - alpha_h
    h_rlb = (hb0 + hb1 * z_inv + hb2 * z_inv2) / (ha0 + ha1 * z_inv + ha2 * z_inv2)
    return h_shelf * h_rlb


def _k_weight_stereo(audio: np.ndarray, sr: int) -> np.ndarray:
    """Apply ITU-R BS.1770-4 K-weighting (high-shelf pre-filter + RLB high-pass) via chunked FFT."""
    n = audio.shape[-1]
    if n == 0 or sr <= 0:
        return audio.astype(np.float32, copy=True)

    def _filter_slice(buf: np.ndarray) -> np.ndarray:
        m = buf.shape[-1]
        h_total = _k_weight_response(m, sr)
        spec = np.fft.rfft(buf.astype(np.float64), axis=-1)
        return np.fft.irfft(spec * h_total, n=m, axis=-1).astype(np.float32)

    if n <= _FFT_CHUNK:
        return _filter_slice(audio)

    out = np.empty(audio.shape, dtype=np.float32)
    for start in range(0, n, _FFT_CHUNK):
        end = min(n, start + _FFT_CHUNK)
        w0 = max(0, start - _FFT_PAD)
        w1 = min(n, end + _FFT_PAD)
        filtered = _filter_slice(audio[..., w0:w1])
        off = start - w0
        out[..., start:end] = filtered[..., off : off + (end - start)]
    return out


def measure_lufs(audio_stereo: np.ndarray, sr: int = 44100) -> float:
    """Measure ITU-R BS.1770-4 integrated loudness in LUFS (streaming, returns -inf for silence)."""
    audio = _to_stereo_float32(audio_stereo)
    n = audio.shape[1]
    if n == 0 or sr <= 0:
        return float("-inf")
    # Chunked peak silence check
    has_signal = False
    for start in range(0, n, _FFT_CHUNK):
        if float(np.max(np.abs(audio[:, start : min(n, start + _FFT_CHUNK)]))) >= 1e-6:
            has_signal = True
            break
    if not has_signal:
        return float("-inf")

    block_len = max(1, int(round(0.400 * sr)))
    hop_len = max(1, int(round(0.100 * sr)))

    if n <= _FFT_CHUNK:
        weighted = _k_weight_stereo(audio, sr)
        power_sum = np.sum(weighted.astype(np.float64) ** 2, axis=0)
        if n < block_len:
            mean_z = float(np.mean(power_sum))
            return float("-inf") if mean_z <= 1e-12 else float(-0.691 + 10.0 * np.log10(mean_z))
        csum = np.concatenate(([0.0], np.cumsum(power_sum)))
        starts = np.arange(0, n - block_len + 1, hop_len)
        z_blocks = (csum[starts + block_len] - csum[starts]) / float(block_len)
    else:
        # Streaming 100ms sub-blocks -> 4-sub-block (400ms) BS.1770-4 gating blocks (< 1 MB state).
        n_sub = n // hop_len
        sub_means = np.empty(n_sub, dtype=np.float64)
        chunk_hops = max(4, _FFT_CHUNK // hop_len)
        for h0 in range(0, n_sub, chunk_hops):
            h1 = min(n_sub, h0 + chunk_hops)
            s0 = h0 * hop_len
            s1 = h1 * hop_len
            w0 = max(0, s0 - _FFT_PAD)
            w1 = min(n, s1 + _FFT_PAD)
            h_resp = _k_weight_response(w1 - w0, sr)
            spec = np.fft.rfft(audio[:, w0:w1].astype(np.float64), axis=-1)
            weighted = np.fft.irfft(spec * h_resp, n=w1 - w0, axis=-1)
            off = s0 - w0
            interior = weighted[:, off : off + (s1 - s0)]
            pwr = np.sum(interior * interior, axis=0)
            sub_means[h0:h1] = pwr.reshape(h1 - h0, hop_len).mean(axis=1)
        if n_sub < 4:
            mean_z = float(np.mean(sub_means)) if n_sub > 0 else 0.0
            return float("-inf") if mean_z <= 1e-12 else float(-0.691 + 10.0 * np.log10(mean_z))
        z_blocks = (
            sub_means[0:-3] + sub_means[1:-2] + sub_means[2:-1] + sub_means[3:]
        ) * 0.25

    valid_abs = z_blocks[z_blocks > 0.0]
    if valid_abs.size == 0:
        return float("-inf")
    l_blocks = -0.691 + 10.0 * np.log10(valid_abs)
    abs_mask = l_blocks > -70.0
    if not np.any(abs_mask):
        return float("-inf")

    z_abs = valid_abs[abs_mask]
    gamma_r = -0.691 + 10.0 * np.log10(float(np.mean(z_abs))) - 10.0
    rel_mask = (-0.691 + 10.0 * np.log10(z_abs)) > gamma_r
    z_rel = z_abs[rel_mask] if np.any(rel_mask) else z_abs
    mean_rel = float(np.mean(z_rel))
    return float("-inf") if mean_rel <= 1e-12 else float(-0.691 + 10.0 * np.log10(mean_rel))


def master_voice_track(
    voice_stereo: np.ndarray,
    sr: int = 44100,
    target_lufs: float = TARGET_VOICE_LUFS,
    *,
    in_place: bool = False,
) -> np.ndarray:
    """Apply 80 Hz rumble cut, gentle vocal compression, and -14 LUFS loudness normalization."""
    voice = _to_stereo_float32(voice_stereo)
    n = voice.shape[1]
    if n == 0:
        return voice
    has_signal = False
    for start in range(0, n, _FFT_CHUNK):
        if float(np.max(np.abs(voice[:, start : min(n, start + _FFT_CHUNK)]))) >= 1e-4:
            has_signal = True
            break
    if not has_signal:
        return voice

    # Step A: Chunked high-pass rumble cut at 80 Hz (in-place avoids duplicating multi-GB arrays).
    hp = _fft_bandpass(voice, sr, low_hz=80.0, in_place=in_place)

    # Step B: Chunked RMS vocal compressor (-18 dBFS threshold, 2.8:1 ratio, smooth knee).
    hop = max(1, int(round(0.005 * sr)))
    n_hops = (n + hop - 1) // hop
    hop_rms = np.empty(n_hops, dtype=np.float64)
    hops_per_chunk = max(1, _FFT_CHUNK // hop)
    for h0 in range(0, n_hops, hops_per_chunk):
        h1 = min(n_hops, h0 + hops_per_chunk)
        s0 = h0 * hop
        s1 = min(n, h1 * hop)
        mono_sq = np.mean(hp[:, s0:s1].astype(np.float64) ** 2, axis=0)
        pad_len = (h1 - h0) * hop - mono_sq.shape[0]
        if pad_len > 0:
            mono_sq = np.pad(mono_sq, (0, pad_len), mode="constant")
        hop_rms[h0:h1] = np.sqrt(mono_sq.reshape(h1 - h0, hop).mean(axis=1))

    hop_s = hop / float(sr)
    alpha_att = float(1.0 - np.exp(-hop_s / 0.012))
    alpha_rel = float(1.0 - np.exp(-hop_s / 0.120))
    env = np.empty(n_hops, dtype=np.float64)
    state = 0.0
    for i, val in enumerate(hop_rms):
        coeff = alpha_att if val > state else alpha_rel
        state += coeff * (float(val) - state)
        env[i] = state

    env_db = 20.0 * np.log10(np.maximum(env, 1e-8))
    thresh_db = -18.0
    ratio = 2.8
    knee_db = 4.0
    over_db = env_db - thresh_db
    # Smooth soft-knee gain reduction in dB.
    gain_red_db = np.where(
        over_db <= -knee_db * 0.5,
        0.0,
        np.where(
            over_db >= knee_db * 0.5,
            over_db * (1.0 / ratio - 1.0),
            ((over_db + knee_db * 0.5) ** 2 / (2.0 * knee_db)) * (1.0 / ratio - 1.0),
        ),
    )
    hop_gain = 10.0 ** (gain_red_db / 20.0)
    centers = (np.arange(n_hops, dtype=np.float64) + 0.5) * hop
    for start in range(0, n, _FFT_CHUNK):
        end = min(n, start + _FFT_CHUNK)
        local_gain = np.interp(
            np.arange(start, end, dtype=np.float64),
            centers,
            hop_gain,
        ).astype(np.float32)
        hp[:, start:end] *= local_gain[np.newaxis, :]

    # Step C: Integrated loudness normalization + soft peak ceiling at -1.5 dBFS (chunked in-place).
    measured = measure_lufs(hp, sr=sr)
    scalar = np.float32(10.0 ** (float(np.clip(target_lufs - measured, -12.0, 16.0)) / 20.0)) if np.isfinite(measured) else np.float32(1.0)
    for start in range(0, n, _FFT_CHUNK):
        end = min(n, start + _FFT_CHUNK)
        if np.isfinite(measured):
            hp[:, start:end] *= scalar
        np.nan_to_num(hp[:, start:end], copy=False, nan=0.0, posinf=0.84, neginf=-0.84)
    return _soft_limit(hp, threshold=0.68, ceiling=0.84, in_place=True)


def load_sfx_variants(
    cue: str,
    sr: int = 44100,
    sfx_dir: Path | None = None,
) -> list[np.ndarray]:
    """Load custom sampled SFX variants for ``cue`` with procedural fallback."""
    cue_key = cue.strip().lower()
    if cue_key not in _SUPPORTED_SFX:
        return []

    if sfx_dir is not None:
        base_dir = Path(sfx_dir).expanduser()
    else:
        env_dir = os.environ.get("MANHWA_RECAP_SFX_DIR", "").strip()
        base_dir = Path(env_dir).expanduser() if env_dir else SFX_DIR

    candidates: list[Path] = []
    if base_dir.is_dir():
        for entry in sorted(base_dir.iterdir(), key=lambda p: p.name.lower()):
            if not entry.is_file() or entry.suffix.lower() not in _SFX_AUDIO_EXTS:
                continue
            stem_low = entry.stem.lower()
            if (
                stem_low == cue_key
                or stem_low.startswith(f"{cue_key}_")
                or stem_low.startswith(f"{cue_key}-")
            ):
                candidates.append(entry)
        cue_subdir = base_dir / cue_key
        if cue_subdir.is_dir():
            for entry in sorted(cue_subdir.iterdir(), key=lambda p: p.name.lower()):
                if entry.is_file() and entry.suffix.lower() in _SFX_AUDIO_EXTS:
                    candidates.append(entry)

    loaded: list[np.ndarray] = []
    for path in candidates:
        try:
            clip = _decode_audio_stereo(path, sr)
            clip = _apply_fades(clip.copy(), int(0.002 * sr), int(0.015 * sr))
            loaded.append(_peak_normalize(clip, 0.85))
        except Exception:
            continue

    if loaded:
        return loaded
    return [synthesize_sfx(cue_key, sr=sr)]


def master_bgm_track(
    bgm_stereo: np.ndarray,
    sr: int = 44100,
    target_lufs: float = TARGET_BGM_LUFS,
    *,
    vocal_carve: bool = True,
    in_place: bool = False,
) -> np.ndarray:
    """Apply optional vocal-clarity EQ pocket, LUFS loudness normalization, and soft ceiling to BGM."""
    bgm = _to_stereo_float32(bgm_stereo)
    n = bgm.shape[1]
    if n == 0 or target_lufs <= -60.0:
        if in_place and n > 0 and bgm.flags.writeable:
            for start in range(0, n, _FFT_CHUNK):
                bgm[:, start : min(n, start + _FFT_CHUNK)] = 0.0
            return bgm
        return np.zeros((2, n), dtype=np.float32)

    has_signal = False
    for start in range(0, n, _FFT_CHUNK):
        if float(np.max(np.abs(bgm[:, start : min(n, start + _FFT_CHUNK)]))) >= 1e-6:
            has_signal = True
            break
    if not has_signal:
        if in_place and bgm.flags.writeable:
            return bgm
        return np.zeros((2, n), dtype=np.float32)

    if vocal_carve:
        # Subtle -3.5 dB Gaussian dip around 1800 Hz (width ~900 Hz) so voiceover stays crisp.
        dip_gain = float(10.0 ** (-3.5 / 20.0))
        center_hz = 1800.0
        sigma_hz = 900.0

        def _carve_slice(buf: np.ndarray) -> np.ndarray:
            m = buf.shape[-1]
            freqs = np.fft.rfftfreq(m, d=1.0 / float(sr))
            bell = np.exp(-0.5 * ((freqs - center_hz) / sigma_hz) ** 2).astype(np.float32)
            mask = 1.0 - (1.0 - dip_gain) * bell
            spec = np.fft.rfft(buf, axis=-1)
            return np.fft.irfft(spec * mask, n=m, axis=-1).astype(np.float32)

        if in_place and bgm.dtype == np.float32 and bgm.flags.writeable:
            _fft_chunked_filter_in_place(bgm, _carve_slice)
            out = bgm
        elif n <= _FFT_CHUNK:
            out = _carve_slice(bgm)
        else:
            out = np.empty(bgm.shape, dtype=np.float32)
            for start in range(0, n, _FFT_CHUNK):
                end = min(n, start + _FFT_CHUNK)
                w0 = max(0, start - _FFT_PAD)
                w1 = min(n, end + _FFT_PAD)
                filtered = _carve_slice(bgm[:, w0:w1])
                off = start - w0
                out[:, start:end] = filtered[:, off : off + (end - start)]
    else:
        out = bgm if (in_place and bgm.dtype == np.float32 and bgm.flags.writeable) else bgm.astype(np.float32, copy=True)

    measured = measure_lufs(out, sr=sr)
    if not np.isfinite(measured):
        if in_place and out.flags.writeable:
            for start in range(0, n, _FFT_CHUNK):
                out[:, start : min(n, start + _FFT_CHUNK)] = 0.0
            return out
        return np.zeros((2, n), dtype=np.float32)

    gain_db = float(np.clip(target_lufs - measured, -36.0, 18.0))
    scalar = np.float32(10.0 ** (gain_db / 20.0))
    for start in range(0, n, _FFT_CHUNK):
        end = min(n, start + _FFT_CHUNK)
        out[:, start:end] *= scalar
        np.nan_to_num(out[:, start:end], copy=False, nan=0.0, posinf=0.65, neginf=-0.65)
    return _soft_limit(out, threshold=0.50, ceiling=0.65, in_place=True)


def master_audio_mix(
    voice_stereo: np.ndarray,
    bgm_stereo: np.ndarray,
    sfx_events: list[tuple[float, str]],
    sr: int = 44100,
    *,
    sfx_dir: Path | None = None,
    normalize_voice: bool = False,
    bgm_target_lufs: float | None = None,
    in_place: bool = False,
) -> np.ndarray:
    """Combine voice, sidechain-ducked BGM, and timed SFX with a -1 dBFS soft peak limiter."""
    voice = _to_stereo_float32(voice_stereo)
    bgm = _to_stereo_float32(bgm_stereo)

    n_samples = voice.shape[1] if voice.shape[1] > 0 else bgm.shape[1]
    if n_samples == 0:
        return np.zeros((2, 0), dtype=np.float32)

    if voice.shape[1] < n_samples:
        voice = np.pad(voice, ((0, 0), (0, n_samples - voice.shape[1])), mode="constant")
    elif voice.shape[1] > n_samples:
        voice = voice[:, :n_samples]

    can_voice_in_place = bool(in_place and voice.dtype == np.float32 and voice.flags.writeable)
    if normalize_voice:
        voice = master_voice_track(
            voice, sr=sr, target_lufs=TARGET_VOICE_LUFS, in_place=can_voice_in_place
        )

    if bgm.shape[1] < n_samples:
        bgm = np.pad(bgm, ((0, 0), (0, n_samples - bgm.shape[1])), mode="constant")
    elif bgm.shape[1] > n_samples:
        bgm = bgm[:, :n_samples]

    can_bgm_in_place = bool(in_place and bgm.dtype == np.float32 and bgm.flags.writeable)
    if bgm_target_lufs is not None:
        bgm = master_bgm_track(
            bgm, sr=sr, target_lufs=bgm_target_lufs, in_place=can_bgm_in_place
        )

    duck_hops, duck_hop = _compute_sidechain_hops(voice, sr)
    duck_centers = (np.arange(duck_hops.shape[0], dtype=np.float64) + 0.5) * duck_hop
    mix = voice if can_voice_in_place else voice.astype(np.float32, copy=True)
    for start in range(0, n_samples, _FFT_CHUNK):
        end = min(n_samples, start + _FFT_CHUNK)
        duck_chunk = np.interp(
            np.arange(start, end, dtype=np.float64),
            duck_centers,
            duck_hops,
        ).astype(np.float32)
        mix[:, start:end] += bgm[:, start:end] * duck_chunk[np.newaxis, :]

    sfx_variants_cache: dict[str, list[np.ndarray]] = {}
    cue_counts: dict[str, int] = {}
    for time_s, cue in sfx_events:
        cue_key = str(cue).strip().lower()
        if cue_key not in _SUPPORTED_SFX:
            continue
        start_idx = int(round(float(time_s) * sr))
        if start_idx >= n_samples:
            continue
        variants = sfx_variants_cache.get(cue_key)
        if variants is None:
            gain = _SFX_GAIN_BY_CUE.get(cue_key, _SFX_GAIN)
            variants = [clip * gain for clip in load_sfx_variants(cue_key, sr=sr, sfx_dir=sfx_dir)]
            sfx_variants_cache[cue_key] = variants
        if not variants:
            continue
        idx = cue_counts.get(cue_key, 0) % len(variants)
        cue_counts[cue_key] = cue_counts.get(cue_key, 0) + 1
        sfx = variants[idx]

        sfx_len = sfx.shape[1]
        end_idx = start_idx + sfx_len
        if end_idx <= 0:
            continue
        src_start = max(0, -start_idx)
        dst_start = max(0, start_idx)
        dst_end = min(n_samples, end_idx)
        src_end = src_start + (dst_end - dst_start)
        mix[:, dst_start:dst_end] += sfx[:, src_start:src_end]

    for start in range(0, n_samples, _FFT_CHUNK):
        end = min(n_samples, start + _FFT_CHUNK)
        np.nan_to_num(mix[:, start:end], copy=False, nan=0.0, posinf=PEAK_LIMIT, neginf=-PEAK_LIMIT)
    return _soft_limit(mix, threshold=_LIMIT_THRESHOLD, ceiling=PEAK_LIMIT, in_place=True)


def time_stretch_audio(
    audio_stereo: np.ndarray,
    speed: float,
    sr: int = 44100,
) -> np.ndarray:
    """Pitch-preserving time stretch via PyAV/FFmpeg ``atempo`` filter."""
    if not (0.5 <= speed <= 2.0):
        raise ValueError(f"speed must be between 0.5 and 2.0, got {speed}")
    stereo = _to_stereo_float32(audio_stereo)
    n = stereo.shape[1]
    if n == 0 or abs(speed - 1.0) <= 1e-3:
        return np.ascontiguousarray(stereo, dtype=np.float32).copy()

    graph = av.filter.Graph()
    abuf = graph.add_abuffer(
        format="fltp",
        sample_rate=sr,
        layout="stereo",
        time_base=Fraction(1, sr),
    )
    tempo = graph.add("atempo", f"{speed:.4f}")
    afmt = graph.add("aformat", "sample_fmts=fltp:channel_layouts=stereo")
    sink = graph.add("abuffersink")
    abuf.link_to(tempo)
    tempo.link_to(afmt)
    afmt.link_to(sink)
    graph.configure()

    out_chunks: list[np.ndarray] = []

    def _drain() -> None:
        while True:
            try:
                pulled = sink.pull()
            except (BlockingIOError, EOFError, av.error.FFmpegError):
                break
            arr = pulled.to_ndarray()
            if arr.ndim == 1:
                arr = np.stack([arr, arr], axis=0)
            elif arr.shape[0] == 1:
                arr = np.repeat(arr, 2, axis=0)
            elif arr.shape[0] > 2:
                arr = arr[:2, :]
            out_chunks.append(arr.astype(np.float32, copy=False))

    chunk_size = 4096
    for offset in range(0, n, chunk_size):
        chunk = np.ascontiguousarray(stereo[:, offset : min(n, offset + chunk_size)], dtype=np.float32)
        frame = av.AudioFrame.from_ndarray(chunk, format="fltp", layout="stereo")
        frame.sample_rate = sr
        frame.pts = offset
        abuf.push(frame)
        _drain()

    abuf.push(None)
    _drain()

    if not out_chunks:
        return np.zeros((2, 0), dtype=np.float32)
    return np.ascontiguousarray(np.concatenate(out_chunks, axis=1), dtype=np.float32)
