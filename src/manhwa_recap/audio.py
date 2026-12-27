"""Procedural SFX synthesis, seamless BGM looping, and sidechain-ducked audio mastering."""

from __future__ import annotations

from pathlib import Path

import av
import numpy as np

PEAK_LIMIT = 0.89  # ~ -1 dBFS ceiling
_LIMIT_THRESHOLD = 0.72
_DUCK_AMOUNT = 0.65  # 65% sidechain attenuation when narrator speaks
_SFX_GAIN = 0.55

_MOOD_CHORDS: dict[str, tuple[float, ...]] = {
    "tense": (55.0, 82.41, 103.83, 130.81),     # A1 minor-tension drone
    "action": (65.41, 98.0, 130.81, 155.56),    # C2 driving dark fifths
    "somber": (58.27, 87.31, 110.0, 138.59),    # Bb1 minor melancholic
    "calm": (73.42, 110.0, 146.83, 164.81),     # D2 open warm sus2
    "reveal": (61.74, 92.5, 123.47, 155.56),    # B1 mysterious lift
    "vow": (69.3, 103.83, 138.59, 174.61),      # C#2 resolute
    "title": (55.0, 110.0, 130.81, 164.81),     # A1 cinematic wide chord
}


def _fft_bandpass(
    signal: np.ndarray,
    sr: int,
    low_hz: float | None = None,
    high_hz: float | None = None,
) -> np.ndarray:
    """Apply a smooth FFT frequency-domain low/high/band-pass filter (pure NumPy)."""
    n = signal.shape[-1]
    if n == 0:
        return signal.astype(np.float32, copy=True)

    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    mask = np.ones_like(freqs, dtype=np.float32)

    if low_hz is not None and low_hz > 0.0:
        width = max(10.0, low_hz * 0.25)
        mask *= 0.5 * (1.0 + np.tanh((freqs - low_hz) / width))
    if high_hz is not None and high_hz > 0.0:
        width = max(10.0, high_hz * 0.25)
        mask *= 0.5 * (1.0 - np.tanh((freqs - high_hz) / width))

    spectrum = np.fft.rfft(signal, axis=-1)
    filtered = np.fft.irfft(spectrum * mask, n=n, axis=-1)
    return filtered.astype(np.float32)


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
        dur = 0.45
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

    if cue_key == "riser":
        dur = 1.4
        n = max(1, int(round(dur * sr)))
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        u = t / dur
        rng = np.random.default_rng(404)

        f1 = 110.0 * (2.0 ** (2.5 * u))
        f2 = 165.0 * (2.0 ** (2.4 * u))
        p1 = 2.0 * np.pi * np.cumsum(f1) / sr
        p2 = 2.0 * np.pi * np.cumsum(f2) / sr
        tonal = (0.55 * np.sin(p1) + 0.35 * np.sin(p2)) * (u ** 1.6)

        noise = rng.standard_normal(n).astype(np.float32)
        low_air = _fft_bandpass(noise, sr, low_hz=180.0, high_hz=1400.0)
        hi_air = _fft_bandpass(noise, sr, low_hz=1400.0, high_hz=6800.0)
        air = ((1.0 - u) * low_air + u * hi_air) * (u ** 1.8) * 0.8

        left = tonal + air
        right = 0.55 * np.sin(p1 + 0.35) * (u ** 1.6) + 0.35 * np.sin(p2 - 0.25) * (u ** 1.6) + np.roll(air, 13)
        stereo = np.stack([left, right], axis=0).astype(np.float32)
        return _peak_normalize(_apply_fades(stereo, int(0.04 * sr), int(0.03 * sr)), 0.80)

    raise ValueError(f"Unknown SFX cue: {cue!r}")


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


def _loop_with_crossfade(clip: np.ndarray, target_samples: int, sr: int) -> np.ndarray:
    """Trim or smoothly loop a stereo clip to exactly ``target_samples`` using equal-power crossfade."""
    clip_len = clip.shape[1]
    if target_samples <= 0 or clip_len == 0:
        return np.zeros((2, max(0, target_samples)), dtype=np.float32)

    if clip_len >= target_samples:
        out = clip[:, :target_samples].copy()
        return _apply_fades(out, int(0.02 * sr), int(0.2 * sr))

    xfade = min(int(1.5 * sr), clip_len // 4)
    if xfade <= 1:
        repeats = (target_samples + clip_len - 1) // clip_len
        out = np.tile(clip, (1, repeats))[:, :target_samples].copy()
        return _apply_fades(out, int(0.02 * sr), int(0.2 * sr))

    step = clip_len - xfade
    theta = np.linspace(0.0, 0.5 * np.pi, xfade, dtype=np.float32)
    fade_in = np.sin(theta)
    fade_out = np.cos(theta)

    out = np.zeros((2, target_samples), dtype=np.float32)
    written = min(clip_len, target_samples)
    out[:, :written] = clip[:, :written]
    pos = written

    while pos < target_samples:
        ov_start = pos - xfade
        ov_len = min(xfade, target_samples - ov_start)
        if ov_len > 0:
            out[:, ov_start : ov_start + ov_len] = (
                out[:, ov_start : ov_start + ov_len] * fade_out[:ov_len]
                + clip[:, :ov_len] * fade_in[:ov_len]
            )
        rem_start = xfade
        rem_end = min(clip_len, rem_start + (target_samples - pos))
        copy_len = rem_end - rem_start
        if copy_len > 0:
            out[:, pos : pos + copy_len] = clip[:, rem_start:rem_end]
            pos += copy_len
        else:
            pos += step

    return _apply_fades(out, int(0.02 * sr), int(0.2 * sr))


def _synthesize_procedural_bgm(duration_s: float, mood: str, sr: int) -> np.ndarray:
    """Generate a subtle, stereo ambient bed matched to the scene mood."""
    n = max(0, int(round(duration_s * sr)))
    if n == 0:
        return np.zeros((2, 0), dtype=np.float32)

    chord = _MOOD_CHORDS.get(mood.strip().lower(), _MOOD_CHORDS["tense"])
    t = np.linspace(0.0, duration_s, n, endpoint=False, dtype=np.float32)

    left = np.zeros(n, dtype=np.float32)
    right = np.zeros(n, dtype=np.float32)
    for idx, base_hz in enumerate(chord):
        amp = 0.45 / (idx + 1.0)
        detune = 1.0 + 0.0022 * (idx + 1)
        lfo = 0.72 + 0.28 * np.sin(2.0 * np.pi * (0.09 + 0.03 * idx) * t + idx * 1.1)
        left += amp * lfo * np.sin(2.0 * np.pi * base_hz * t + idx * 0.4)
        right += amp * lfo * np.sin(2.0 * np.pi * (base_hz * detune) * t + idx * 1.3)

    # Add soft filtered atmosphere texture for tension/action moods
    if mood.strip().lower() in {"tense", "action", "reveal"}:
        rng = np.random.default_rng(707)
        air_l = _fft_bandpass(rng.standard_normal(n).astype(np.float32), sr, low_hz=120.0, high_hz=620.0)
        air_r = _fft_bandpass(rng.standard_normal(n).astype(np.float32), sr, low_hz=120.0, high_hz=620.0)
        left += 0.10 * air_l
        right += 0.10 * air_r

    stereo = np.stack([left, right], axis=0).astype(np.float32)
    stereo = _fft_bandpass(stereo, sr, low_hz=35.0, high_hz=1800.0)
    stereo = _peak_normalize(stereo, 0.28)
    return _apply_fades(stereo, int(0.08 * sr), int(0.25 * sr))


def load_and_loop_bgm(
    bgm_path: Path | None,
    duration_s: float,
    mood: str = "tense",
    sr: int = 44100,
) -> np.ndarray:
    """Load and seamlessly loop a BGM file, or synthesize a procedural ambient bed."""
    target_samples = max(0, int(round(duration_s * sr)))
    if target_samples == 0:
        return np.zeros((2, 0), dtype=np.float32)

    if bgm_path is None:
        return _synthesize_procedural_bgm(duration_s, mood, sr)

    decoded = _decode_audio_stereo(Path(bgm_path), sr)
    return _loop_with_crossfade(decoded, target_samples, sr)


def _to_stereo_float32(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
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


def _compute_sidechain_gain(voice_stereo: np.ndarray, sr: int) -> np.ndarray:
    """Compute a smooth ~180ms-release envelope applying 65% ducking while voice is active."""
    n = voice_stereo.shape[1]
    if n == 0:
        return np.ones(0, dtype=np.float32)

    hop = max(1, int(round(0.005 * sr)))  # 5ms envelope frames
    n_hops = (n + hop - 1) // hop
    pad_len = n_hops * hop - n

    energy = np.max(np.abs(voice_stereo), axis=0)
    if pad_len > 0:
        energy = np.pad(energy, (0, pad_len), mode="constant")
    hop_env = energy.reshape(n_hops, hop).mean(axis=1)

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

    centers = (np.arange(n_hops, dtype=np.float64) + 0.5) * hop
    sample_idx = np.arange(n, dtype=np.float64)
    active_per_sample = np.interp(sample_idx, centers, smooth).astype(np.float32)
    return (1.0 - _DUCK_AMOUNT * active_per_sample).astype(np.float32)


def _soft_limit(mix: np.ndarray, threshold: float = _LIMIT_THRESHOLD, ceiling: float = PEAK_LIMIT) -> np.ndarray:
    """Transparent linear pass below threshold, smooth tanh soft-knee limiting to ceiling."""
    abs_x = np.abs(mix)
    headroom = max(1e-6, ceiling - threshold)
    over = np.maximum(0.0, abs_x - threshold)
    limited_mag = np.where(
        abs_x <= threshold,
        abs_x,
        threshold + headroom * np.tanh(over / headroom),
    )
    out = np.sign(mix) * limited_mag
    return np.clip(out, -ceiling, ceiling).astype(np.float32)


def master_audio_mix(
    voice_stereo: np.ndarray,
    bgm_stereo: np.ndarray,
    sfx_events: list[tuple[float, str]],
    sr: int = 44100,
) -> np.ndarray:
    """Combine voice, sidechain-ducked BGM, and timed SFX with a -1 dBFS soft peak limiter."""
    voice = _to_stereo_float32(voice_stereo)
    bgm = _to_stereo_float32(bgm_stereo)

    n_samples = voice.shape[1] if voice.shape[1] > 0 else bgm.shape[1]
    if n_samples == 0:
        return np.zeros((2, 0), dtype=np.float32)

    if voice.shape[1] < n_samples:
        voice = np.pad(voice, ((0, 0), (0, n_samples - voice.shape[1])), mode="constant")
    else:
        voice = voice[:, :n_samples]

    if bgm.shape[1] < n_samples:
        bgm = np.pad(bgm, ((0, 0), (0, n_samples - bgm.shape[1])), mode="constant")
    else:
        bgm = bgm[:, :n_samples]

    duck_gain = _compute_sidechain_gain(voice, sr)
    mix = voice + bgm * duck_gain[np.newaxis, :]

    sfx_cache: dict[str, np.ndarray] = {}
    for time_s, cue in sfx_events:
        start_idx = int(round(float(time_s) * sr))
        if start_idx >= n_samples:
            continue
        sfx = sfx_cache.get(cue)
        if sfx is None:
            sfx = synthesize_sfx(cue, sr=sr) * _SFX_GAIN
            sfx_cache[cue] = sfx
        sfx_len = sfx.shape[1]
        end_idx = start_idx + sfx_len
        if end_idx <= 0:
            continue
        src_start = max(0, -start_idx)
        dst_start = max(0, start_idx)
        dst_end = min(n_samples, end_idx)
        src_end = src_start + (dst_end - dst_start)
        mix[:, dst_start:dst_end] += sfx[:, src_start:src_end]

    mix = np.nan_to_num(mix, nan=0.0, posinf=PEAK_LIMIT, neginf=-PEAK_LIMIT)
    return _soft_limit(mix, threshold=_LIMIT_THRESHOLD, ceiling=PEAK_LIMIT)
