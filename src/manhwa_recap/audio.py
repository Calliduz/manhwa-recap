"""Procedural SFX synthesis, seamless BGM looping, and sidechain-ducked audio mastering."""

from __future__ import annotations

import os
from pathlib import Path

import av
import numpy as np

from manhwa_recap.config import SFX_DIR

TARGET_VOICE_LUFS = -14.0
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
) -> np.ndarray:
    """Build a BGM track that dynamically shifts mood beds or energy across beat spans."""
    target_samples = max(0, int(round(duration_s * sr)))
    if target_samples == 0:
        return np.zeros((2, 0), dtype=np.float32)

    spans = _normalize_mood_spans(mood_spans, duration_s, default_mood)
    if not spans:
        return load_and_loop_bgm(bgm_path, duration_s, mood=default_mood, sr=sr)

    if bgm_path is not None:
        base = load_and_loop_bgm(bgm_path, duration_s, mood=default_mood, sr=sr)
        if len(spans) == 1:
            return base
        gains = np.ones(target_samples, dtype=np.float32)
        for s_s, e_s, mood in spans:
            i0 = max(0, min(target_samples, int(round(s_s * sr))))
            i1 = max(i0, min(target_samples, int(round(e_s * sr))))
            gains[i0:i1] = _MOOD_ENERGY.get(mood, 1.0)
        # Smooth energy transitions over ~0.6s using a moving average window.
        win = max(1, min(target_samples, int(round(0.6 * sr))))
        if win > 1:
            # Fast prefix-sum moving average with edge padding.
            pad_l = win // 2
            pad_r = win - 1 - pad_l
            padded = np.pad(gains.astype(np.float64), (pad_l, pad_r), mode="edge")
            csum = np.concatenate(([0.0], np.cumsum(padded)))
            gains = ((csum[win:] - csum[:-win]) / float(win)).astype(np.float32)
        return np.clip(base * gains[np.newaxis, :], -0.95, 0.95).astype(np.float32)

    unique_moods = {m for _, _, m in spans}
    if len(unique_moods) == 1:
        return _synthesize_procedural_bgm(duration_s, spans[0][2], sr)

    # Synthesize each distinct mood bed once and blend across span boundaries with raised-cosine ramps.
    beds: dict[str, np.ndarray] = {
        m: _synthesize_procedural_bgm(duration_s, m, sr)
        for m in unique_moods
    }
    weights: dict[str, np.ndarray] = {
        m: np.zeros(target_samples, dtype=np.float32)
        for m in unique_moods
    }
    xfade_half = max(1, int(round(0.4 * sr)))
    for s_s, e_s, mood in spans:
        i0 = max(0, min(target_samples, int(round(s_s * sr))))
        i1 = max(i0, min(target_samples, int(round(e_s * sr))))
        weights[mood][i0:i1] = 1.0

    # Smooth hard step masks with a ~0.8s raised-cosine-like window and normalize equal-power.
    win = max(1, min(target_samples, xfade_half * 2))
    out = np.zeros((2, target_samples), dtype=np.float32)
    weight_sq_sum = np.zeros(target_samples, dtype=np.float32)
    smoothed_weights: dict[str, np.ndarray] = {}
    for m, w in weights.items():
        if win > 1:
            pad_l = win // 2
            pad_r = win - 1 - pad_l
            padded = np.pad(w.astype(np.float64), (pad_l, pad_r), mode="edge")
            csum = np.concatenate(([0.0], np.cumsum(padded)))
            sm = np.clip((csum[win:] - csum[:-win]) / float(win), 0.0, 1.0).astype(np.float32)
        else:
            sm = w
        sm_ep = np.sin(0.5 * np.pi * sm).astype(np.float32)
        smoothed_weights[m] = sm_ep
        weight_sq_sum += sm_ep * sm_ep

    norm = np.sqrt(np.maximum(weight_sq_sum, 1e-6))
    for m, sm_ep in smoothed_weights.items():
        out += beds[m] * (sm_ep / norm)[np.newaxis, :]
    return _apply_fades(out, int(0.08 * sr), int(0.25 * sr))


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


def _k_weight_stereo(audio: np.ndarray, sr: int) -> np.ndarray:
    """Apply ITU-R BS.1770-4 K-weighting (high-shelf pre-filter + RLB high-pass) via FFT."""
    n = audio.shape[-1]
    if n == 0 or sr <= 0:
        return audio.astype(np.float32, copy=True)

    freqs = np.fft.rfftfreq(n, d=1.0 / float(sr))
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

    h_total = h_shelf * h_rlb
    spec = np.fft.rfft(audio.astype(np.float64), axis=-1)
    return np.fft.irfft(spec * h_total, n=n, axis=-1).astype(np.float32)


def measure_lufs(audio_stereo: np.ndarray, sr: int = 44100) -> float:
    """Measure ITU-R BS.1770-4 integrated loudness in LUFS (returns -inf for silence)."""
    audio = _to_stereo_float32(audio_stereo)
    n = audio.shape[1]
    if n == 0 or sr <= 0:
        return float("-inf")
    if float(np.max(np.abs(audio))) < 1e-6:
        return float("-inf")

    weighted = _k_weight_stereo(audio, sr)
    power_sum = np.sum(weighted.astype(np.float64) ** 2, axis=0)

    block_len = max(1, int(round(0.400 * sr)))
    hop_len = max(1, int(round(0.100 * sr)))
    if n < block_len:
        mean_z = float(np.mean(power_sum))
        return float("-inf") if mean_z <= 1e-12 else float(-0.691 + 10.0 * np.log10(mean_z))

    # Fast prefix-sum block means over 400ms windows at 100ms hop.
    csum = np.concatenate(([0.0], np.cumsum(power_sum)))
    starts = np.arange(0, n - block_len + 1, hop_len)
    z_blocks = (csum[starts + block_len] - csum[starts]) / float(block_len)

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
) -> np.ndarray:
    """Apply 80 Hz rumble cut, gentle vocal compression, and -14 LUFS loudness normalization."""
    voice = _to_stereo_float32(voice_stereo)
    n = voice.shape[1]
    if n == 0 or float(np.max(np.abs(voice))) < 1e-4:
        return voice

    # Step A: High-pass rumble cut at 80 Hz.
    hp = _fft_bandpass(voice, sr, low_hz=80.0)

    # Step B: Gentle RMS vocal compressor (-18 dBFS threshold, 2.8:1 ratio, smooth knee).
    hop = max(1, int(round(0.005 * sr)))
    n_hops = (n + hop - 1) // hop
    pad_len = n_hops * hop - n
    mono_sq = np.mean(hp.astype(np.float64) ** 2, axis=0)
    if pad_len > 0:
        mono_sq = np.pad(mono_sq, (0, pad_len), mode="constant")
    hop_rms = np.sqrt(mono_sq.reshape(n_hops, hop).mean(axis=1))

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
    gain_curve = np.interp(np.arange(n, dtype=np.float64), centers, hop_gain).astype(np.float32)
    comp = (hp * gain_curve[np.newaxis, :]).astype(np.float32)

    # Step C: Integrated loudness normalization + soft peak ceiling at -1.5 dBFS.
    measured = measure_lufs(comp, sr=sr)
    if np.isfinite(measured):
        gain_db = float(np.clip(target_lufs - measured, -12.0, 16.0))
        normed = comp * float(10.0 ** (gain_db / 20.0))
    else:
        normed = comp

    normed = np.nan_to_num(normed, nan=0.0, posinf=0.84, neginf=-0.84)
    return _soft_limit(normed, threshold=0.68, ceiling=0.84)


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


def master_audio_mix(
    voice_stereo: np.ndarray,
    bgm_stereo: np.ndarray,
    sfx_events: list[tuple[float, str]],
    sr: int = 44100,
    *,
    sfx_dir: Path | None = None,
    normalize_voice: bool = False,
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

    if normalize_voice:
        voice = master_voice_track(voice, sr=sr, target_lufs=TARGET_VOICE_LUFS)

    if bgm.shape[1] < n_samples:
        bgm = np.pad(bgm, ((0, 0), (0, n_samples - bgm.shape[1])), mode="constant")
    else:
        bgm = bgm[:, :n_samples]

    duck_gain = _compute_sidechain_gain(voice, sr)
    mix = voice + bgm * duck_gain[np.newaxis, :]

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

    mix = np.nan_to_num(mix, nan=0.0, posinf=PEAK_LIMIT, neginf=-PEAK_LIMIT)
    return _soft_limit(mix, threshold=_LIMIT_THRESHOLD, ceiling=PEAK_LIMIT)
