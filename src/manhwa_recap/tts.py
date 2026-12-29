"""Stage 3: Pluggable TTS providers with disk caching and PyAV stereo 44.1 kHz decoding."""

from __future__ import annotations

import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import threading
from typing import Any, Callable
import wave

import av
import httpx
import numpy as np

from manhwa_recap.config import MODELS_DIR
from manhwa_recap.director import apply_pronunciations, strip_tone_tags
from manhwa_recap.models import BeatSheet, WordTiming

SAMPLE_RATE = 44100
_SILENCE_THRESHOLD = 0.004
_TRIM_EDGE_PAD_S = 0.08
_REQUEST_TIMEOUT_S = 60.0

_TAG_SPLIT_RE = re.compile(r"(\[[a-zA-Z0-9_\s-]+\])")

_DEFAULT_VOICES: dict[str, str] = {
    "edge": "en-US-AndrewMultilingualNeural",
    "elevenlabs": "21m00Tcm4TlvDq8ikWAM",
    "fish": "default",
    "kokoro": "af_heart",
}

_FALLBACK_EDGE_VOICES: list[str] = [
    "en-US-AndrewMultilingualNeural",
    "en-US-AriaNeural",
    "en-US-BrianMultilingualNeural",
    "en-US-ChristopherNeural",
    "en-US-EmmaMultilingualNeural",
    "en-US-GuyNeural",
    "en-US-JennyNeural",
]

_ELEVENLABS_VOICES: list[str] = [
    "21m00Tcm4TlvDq8ikWAM",
    "pNInz6obpgDQGcFmaJgB",
    "ErXwobaYiN019PkySvjV",
    "EXAVITQu4vr4xnSDxMaL",
]

DEFAULT_ELEVENLABS_MODEL = "eleven_multilingual_v2"
ELEVENLABS_CREDIT_MULTIPLIER: dict[str, float] = {
    "eleven_multilingual_v2": 1.0,
    "eleven_flash_v2_5": 0.5,
    "eleven_turbo_v2_5": 0.5,
}

_FISH_VOICES: list[str] = ["default"]

_KOKORO_VOICES: list[str] = [
    "af_heart",
    "af_bella",
    "af_nicole",
    "af_sarah",
    "af_sky",
    "am_adam",
    "am_michael",
    "bf_emma",
    "bm_george",
]


@dataclass
class SynthesizedBeat:
    """Synthesized and decoded audio payload for a single narrated beat."""

    beat_id: str
    audio_path: Path
    pcm: np.ndarray  # shape (2, N), float32 @ SAMPLE_RATE
    duration_s: float
    words: list[WordTiming]


def _normalize_stereo_chunk(arr: np.ndarray) -> np.ndarray:
    """Ensure a decoded PyAV audio frame array has shape (2, n_samples) float32."""
    data = np.asarray(arr, dtype=np.float32)
    if data.ndim == 1:
        return np.stack([data, data], axis=0)
    if data.shape[0] == 1:
        return np.repeat(data, 2, axis=0)
    if data.shape[0] > 2:
        return data[:2, :]
    return data


def _decode_with_trim_offset(
    path: Path,
    trim_silence: bool = True,
) -> tuple[np.ndarray, float, float]:
    """Decode audio via PyAV to stereo 44.1 kHz float32, returning (pcm, duration_s, trim_lead_s)."""
    chunks: list[np.ndarray] = []
    resampler = av.AudioResampler(format="fltp", layout="stereo", rate=SAMPLE_RATE)

    with av.open(str(path)) as container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            return np.zeros((2, 0), dtype=np.float32), 0.0, 0.0
        stream = audio_streams[0]
        for frame in container.decode(stream):
            for resampled in resampler.resample(frame):
                chunks.append(_normalize_stereo_chunk(resampled.to_ndarray()))
        for resampled in resampler.resample(None):
            chunks.append(_normalize_stereo_chunk(resampled.to_ndarray()))

    if not chunks:
        return np.zeros((2, 0), dtype=np.float32), 0.0, 0.0

    pcm = np.ascontiguousarray(np.concatenate(chunks, axis=1), dtype=np.float32)
    trim_lead_s = 0.0

    if trim_silence and pcm.shape[1] > 0:
        env = np.max(np.abs(pcm), axis=0)
        active = np.flatnonzero(env >= _SILENCE_THRESHOLD)
        if active.size > 0:
            pad = int(round(_TRIM_EDGE_PAD_S * SAMPLE_RATE))
            start = max(0, int(active[0]) - pad)
            end = min(pcm.shape[1], int(active[-1]) + 1 + pad)
            if start > 0 or end < pcm.shape[1]:
                pcm = np.ascontiguousarray(pcm[:, start:end], dtype=np.float32)
                trim_lead_s = start / float(SAMPLE_RATE)

    duration_s = float(pcm.shape[1]) / float(SAMPLE_RATE)
    return pcm, duration_s, trim_lead_s


def decode_audio_stereo_44k(path: Path, trim_silence: bool = True) -> tuple[np.ndarray, float]:
    """Decode any audio file via PyAV to stereo float32 PCM @ 44.1 kHz.

    Trims leading/trailing near-silence (``abs < 0.004``) with a ``0.08s`` pad on each edge.
    """
    pcm, duration_s, _ = _decode_with_trim_offset(Path(path), trim_silence=trim_silence)
    return pcm, duration_s


def _run_coro(coro: Any) -> Any:
    """Execute an async coroutine safely whether or not an event loop is already running."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _character_weighted_timings(
    text: str,
    duration_s: float,
    *,
    speech_start_s: float = 0.0,
    speech_end_s: float | None = None,
) -> list[WordTiming]:
    """Fallback word timestamps weighted by character count and interior punctuation pauses."""
    tokens = [tok for tok in text.split() if tok]
    if not tokens or duration_s <= 0.0:
        return []

    start_s = max(0.0, min(float(duration_s), float(speech_start_s)))
    end_s = float(duration_s) if speech_end_s is None else max(start_s, min(float(duration_s), float(speech_end_s)))
    span_s = end_s - start_s
    if span_s <= 0.0:
        return [WordTiming(text=tok, start=round(start_s, 4), end=round(start_s, 4)) for tok in tokens]

    closing_wrappers = "\"'”’)]}»"
    word_weights: list[float] = []
    pause_weights: list[float] = []
    last_idx = len(tokens) - 1

    for idx, tok in enumerate(tokens):
        core = re.sub(r"[^\w]", "", tok)
        w = float(max(1, len(core) if core else len(tok)))
        p = 0.0
        if idx < last_idx:
            tail = tok.strip().rstrip(closing_wrappers)
            if tail:
                last_ch = tail[-1]
                if last_ch in ".!?—":
                    p = 5.0
                elif last_ch in ",;:":
                    p = 2.0
        word_weights.append(w)
        pause_weights.append(p)

    total = sum(word_weights) + sum(pause_weights)
    elapsed = start_s
    timings: list[WordTiming] = []
    for idx, (tok, w, p) in enumerate(zip(tokens, word_weights, pause_weights)):
        ws = elapsed
        w_dur = (w / total) * span_s
        p_dur = (p / total) * span_s
        if idx == last_idx:
            we = end_s
        else:
            we = ws + w_dur
            elapsed = we + p_dur
        timings.append(WordTiming(text=tok, start=round(ws, 4), end=round(max(ws, we), 4)))
    return timings


def _detect_speech_bounds(pcm: np.ndarray, duration_s: float) -> tuple[float, float]:
    """Return active ``(speech_start_s, speech_end_s)`` inside decoded stereo PCM."""
    if pcm.shape[1] == 0 or duration_s <= 0.0:
        return 0.0, max(0.0, duration_s)
    env = np.max(np.abs(pcm), axis=0)
    active = np.flatnonzero(env >= _SILENCE_THRESHOLD)
    if active.size == 0:
        return 0.0, duration_s
    s_start = float(active[0]) / float(SAMPLE_RATE)
    s_end = float(active[-1] + 1) / float(SAMPLE_RATE)
    if s_end <= s_start:
        return 0.0, duration_s
    return max(0.0, min(duration_s, s_start)), max(0.0, min(duration_s, s_end))


def _shift_word_timings(
    words: list[WordTiming],
    trim_lead_s: float,
    duration_s: float,
) -> list[WordTiming]:
    """Shift raw provider word timestamps by trimmed leading silence and clamp to [0, duration_s]."""
    shifted: list[WordTiming] = []
    for w in words:
        start = max(0.0, min(duration_s, w.start - trim_lead_s))
        end = max(start, min(duration_s, w.end - trim_lead_s))
        shifted.append(WordTiming(text=w.text, start=round(start, 4), end=round(end, 4)))
    return shifted


def _parse_elevenlabs_alignment(alignment: dict[str, Any] | None) -> list[WordTiming]:
    """Group ElevenLabs character-level alignment arrays into word-level WordTiming entries."""
    if not isinstance(alignment, dict):
        return []
    chars = alignment.get("characters") or []
    starts = alignment.get("character_start_times_seconds") or []
    ends = alignment.get("character_end_times_seconds") or []
    n = min(len(chars), len(starts), len(ends))
    if n == 0:
        return []

    words: list[WordTiming] = []
    buf: list[str] = []
    w_start = 0.0
    w_end = 0.0

    for i in range(n):
        ch = str(chars[i])
        if ch.isspace():
            if buf:
                words.append(WordTiming(text="".join(buf), start=w_start, end=max(w_start, w_end)))
                buf = []
            continue
        if not buf:
            w_start = float(starts[i])
        buf.append(ch)
        w_end = float(ends[i])

    if buf:
        words.append(WordTiming(text="".join(buf), start=w_start, end=max(w_start, w_end)))
    return words


def _prepare_tts_text(
    raw_text: str,
    provider: str,
    pronunciations: dict[str, str] | None,
) -> str:
    """Prepare provider-specific TTS text, preserving ``[tag]`` cues strictly for Fish Audio."""
    if provider == "fish":
        if not pronunciations:
            return raw_text.strip()
        # Apply pronunciations only outside inline [tag] markers.
        parts = _TAG_SPLIT_RE.split(raw_text)
        out = [
            part if _TAG_SPLIT_RE.fullmatch(part) else apply_pronunciations(part, pronunciations)
            for part in parts
        ]
        return "".join(out).strip()

    cleaned = strip_tone_tags(raw_text)
    if pronunciations:
        cleaned = apply_pronunciations(cleaned, pronunciations)
    return cleaned.strip()


def _resolve_api_key(env_name: str, api_keys: dict[str, str] | None) -> str:
    value = ""
    if api_keys and env_name in api_keys:
        value = api_keys[env_name]
    else:
        value = os.environ.get(env_name, "")
    cleaned = (value or "").strip()
    if not cleaned:
        raise ValueError(
            f"{env_name} is missing or empty. Set {env_name} in your environment or .env file."
        )
    return cleaned


def _audio_ext(data: bytes, default: str = ".mp3") -> str:
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return ".wav"
    if data[:4] == b"OggS":
        return ".ogg"
    if data[:4] == b"fLaC":
        return ".flac"
    return default


def _write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def _find_cached_audio(cache_dir: Path, digest: str) -> Path | None:
    for ext in (".mp3", ".wav", ".ogg", ".flac"):
        candidate = cache_dir / f"{digest}{ext}"
        if candidate.exists() and candidate.stat().st_size > 0:
            return candidate
    return None


_EDGE_MAX_ATTEMPTS = 4
_EDGE_RETRY_BASE_DELAY_S = 1.0
_EDGE_BATCH_CONCURRENCY = 2
_EDGE_BATCH_PACE_S = 0.15


def _synthesize_edge_async_single(
    edge_tts_mod: Any,
    tts_text: str,
    voice: str,
) -> Any:
    async def _run() -> tuple[bytes, str, list[WordTiming]]:
        max_attempts = max(1, _EDGE_MAX_ATTEMPTS)
        for attempt in range(max_attempts):
            boundary = (
                "SentenceBoundary"
                if (max_attempts > 1 and attempt == max_attempts - 1)
                else "WordBoundary"
            )
            try:
                comm = edge_tts_mod.Communicate(text=tts_text, voice=voice, boundary=boundary)
                audio_parts: list[bytes] = []
                words: list[WordTiming] = []
                async for chunk in comm.stream():
                    ctype = chunk.get("type")
                    if ctype == "audio":
                        audio_parts.append(chunk["data"])
                    elif ctype == "WordBoundary":
                        offset_s = float(chunk.get("offset", 0)) / 1e7
                        dur_s = float(chunk.get("duration", 0)) / 1e7
                        word_txt = str(chunk.get("text", "")).strip()
                        if word_txt:
                            words.append(
                                WordTiming(
                                    text=word_txt,
                                    start=offset_s,
                                    end=offset_s + max(0.0, dur_s),
                                )
                            )
                audio_bytes = b"".join(audio_parts)
                if not audio_bytes:
                    raise RuntimeError("Edge TTS returned empty audio stream.")
                return audio_bytes, _audio_ext(audio_bytes, ".mp3"), words
            except (ValueError, TypeError):
                raise
            except Exception:
                if attempt + 1 >= max_attempts:
                    raise
                delay_s = _EDGE_RETRY_BASE_DELAY_S * (2 ** attempt)
                if delay_s > 0.0:
                    await asyncio.sleep(delay_s)
        raise RuntimeError("Edge TTS failed after exhausting retries.")

    return _run()


def _synthesize_edge(tts_text: str, voice: str) -> tuple[bytes, str, list[WordTiming]]:
    import edge_tts

    return _run_coro(_synthesize_edge_async_single(edge_tts, tts_text, voice))


def _synthesize_edge_batch(
    items: list[tuple[str, str]],
    voice: str,
    max_concurrency: int = _EDGE_BATCH_CONCURRENCY,
    on_item: Callable[[str, tuple[bytes, str, list[WordTiming]]], None] | None = None,
) -> dict[str, tuple[bytes, str, list[WordTiming]]]:
    import edge_tts

    async def _run_batch() -> dict[str, tuple[bytes, str, list[WordTiming]]]:
        sem = asyncio.Semaphore(max(1, max_concurrency))

        async def _one(
            idx: int,
            digest: str,
            text: str,
        ) -> tuple[str, tuple[bytes, str, list[WordTiming]]]:
            async with sem:
                if _EDGE_BATCH_PACE_S > 0.0 and idx > 0:
                    await asyncio.sleep(_EDGE_BATCH_PACE_S)
                res = await _synthesize_edge_async_single(edge_tts, text, voice)
                if on_item is not None:
                    on_item(digest, res)
                return digest, res

        pairs = await asyncio.gather(*(_one(i, d, t) for i, (d, t) in enumerate(items)))
        return dict(pairs)

    return _run_coro(_run_batch())


def _synthesize_elevenlabs(
    tts_text: str,
    voice: str,
    api_keys: dict[str, str] | None,
    model: str | None = None,
) -> tuple[bytes, str, list[WordTiming]]:
    api_key = _resolve_api_key("ELEVENLABS_API_KEY", api_keys)
    resolved_model = (model or "").strip() or DEFAULT_ELEVENLABS_MODEL
    headers = {"xi-api-key": api_key, "Content-Type": "application/json"}
    payload = {"text": tts_text, "model_id": resolved_model}
    base_url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice}"

    resp = httpx.post(
        f"{base_url}/with-timestamps",
        headers=headers,
        json=payload,
        timeout=_REQUEST_TIMEOUT_S,
    )
    if resp.status_code == 200:
        body = resp.json()
        audio_b64 = body.get("audio_base64")
        if audio_b64:
            audio_bytes = base64.b64decode(audio_b64)
            alignment = body.get("alignment") or body.get("normalized_alignment")
            words = _parse_elevenlabs_alignment(alignment)
            return audio_bytes, _audio_ext(audio_bytes, ".mp3"), words

    fallback_resp = httpx.post(
        base_url,
        headers=headers,
        json=payload,
        timeout=_REQUEST_TIMEOUT_S,
    )
    if fallback_resp.status_code != 200:
        raise RuntimeError(
            f"ElevenLabs TTS request failed with HTTP {fallback_resp.status_code}."
        )
    audio_bytes = fallback_resp.content
    return audio_bytes, _audio_ext(audio_bytes, ".mp3"), []


def _synthesize_fish(
    tts_text: str,
    voice: str,
    api_keys: dict[str, str] | None,
) -> tuple[bytes, str, list[WordTiming]]:
    api_key = _resolve_api_key("FISH_API_KEY", api_keys)
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload: dict[str, Any] = {"text": tts_text, "format": "mp3"}
    if voice and voice != "default":
        payload["reference_id"] = voice

    resp = httpx.post(
        "https://api.fish.audio/v1/tts",
        headers=headers,
        json=payload,
        timeout=_REQUEST_TIMEOUT_S,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"Fish Audio TTS request failed with HTTP {resp.status_code}.")
    audio_bytes = resp.content
    return audio_bytes, _audio_ext(audio_bytes, ".mp3"), []


_KOKORO_MODEL_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx"
)
_KOKORO_INT8_MODEL_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.int8.onnx"
)
_KOKORO_VOICES_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin"
)


def _download_file(url: str, target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    part_path = target.with_name(f"{target.name}.part")
    timeout = httpx.Timeout(connect=30.0, read=120.0, write=30.0, pool=30.0)
    try:
        with httpx.stream("GET", url, follow_redirects=True, timeout=timeout) as resp:
            resp.raise_for_status()
            with part_path.open("wb") as out:
                for chunk in resp.iter_bytes(chunk_size=65536):
                    if chunk:
                        out.write(chunk)
        os.replace(part_path, target)
    except Exception:
        part_path.unlink(missing_ok=True)
        raise
    return target


_KOKORO_CACHE_LOCK = threading.Lock()
_KOKORO_CALL_LOCK = threading.Lock()
_KOKORO_CACHE: tuple[Any, Path, Path, Any] | None = None


def _resolve_kokoro_model_spec(model: str | None = None) -> tuple[str, str, bool]:
    """Return ``(filename, download_url, use_cuda)`` for Kokoro ONNX."""
    has_cuda = False
    try:
        import onnxruntime as ort

        has_cuda = "CUDAExecutionProvider" in set(ort.get_available_providers())
    except Exception:
        has_cuda = False

    cleaned = (model or "").strip().lower()
    if cleaned in ("fp32", "kokoro-v1.0.onnx"):
        return "kokoro-v1.0.onnx", _KOKORO_MODEL_URL, has_cuda
    if cleaned in ("int8", "kokoro-v1.0.int8.onnx"):
        return "kokoro-v1.0.int8.onnx", _KOKORO_INT8_MODEL_URL, False
    if has_cuda:
        return "kokoro-v1.0.onnx", _KOKORO_MODEL_URL, True
    return "kokoro-v1.0.int8.onnx", _KOKORO_INT8_MODEL_URL, False


def _load_kokoro(model: str | None = None) -> Any:
    global _KOKORO_CACHE
    try:
        from kokoro_onnx import Kokoro
    except ImportError as exc:
        raise ImportError(
            "The optional `kokoro-onnx` package is required for Kokoro local TTS. "
            'Install it with: pip install "manhwa-recap[kokoro]"'
        ) from exc

    model_filename, model_url, use_cuda = _resolve_kokoro_model_spec(model)
    model_path = MODELS_DIR / model_filename
    voices_path = MODELS_DIR / "voices-v1.0.bin"
    with _KOKORO_CACHE_LOCK:
        if not model_path.exists():
            _download_file(model_url, model_path)
        if not voices_path.exists():
            _download_file(_KOKORO_VOICES_URL, voices_path)

        key_model = model_path.resolve()
        key_voices = voices_path.resolve()
        if (
            _KOKORO_CACHE is not None
            and _KOKORO_CACHE[0] is Kokoro
            and _KOKORO_CACHE[1] == key_model
            and _KOKORO_CACHE[2] == key_voices
        ):
            return _KOKORO_CACHE[3]

        if hasattr(Kokoro, "from_session"):
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            if use_cuda:
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            else:
                providers = ["CPUExecutionProvider"]
                # Cap CPU threads so background TTS prefetch does not starve GL/QSV threads.
                opts.intra_op_num_threads = max(1, min(2, (os.cpu_count() or 2) // 2))
                opts.inter_op_num_threads = 1
            session = ort.InferenceSession(str(model_path), sess_options=opts, providers=providers)
            instance = Kokoro.from_session(session, str(voices_path))
        else:
            instance = Kokoro(str(model_path), str(voices_path))
        _KOKORO_CACHE = (Kokoro, key_model, key_voices, instance)
        return instance


def _synthesize_kokoro(
    tts_text: str,
    voice: str,
    kokoro: Any = None,
    *,
    speed: float = 1.0,
    model: str | None = None,
) -> tuple[bytes, str, list[WordTiming]]:
    if kokoro is None:
        kokoro = _load_kokoro(model=model)
    with _KOKORO_CALL_LOCK:
        samples, sr = kokoro.create(tts_text, voice=voice, speed=float(speed), lang="en-us")
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=-1)
    pcm16 = np.clip(arr * 32767.0, -32768, 32767).astype("<i2")

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue(), ".wav", []


def list_voices(provider: str) -> list[str]:
    """Return available voice IDs for the given TTS provider."""
    prov = provider.strip().lower()
    if prov == "edge":
        try:
            import edge_tts

            voices = _run_coro(edge_tts.list_voices())
            names = [str(v["ShortName"]) for v in voices if v.get("ShortName")]
            return names or list(_FALLBACK_EDGE_VOICES)
        except Exception:
            return list(_FALLBACK_EDGE_VOICES)
    if prov == "elevenlabs":
        return list(_ELEVENLABS_VOICES)
    if prov == "fish":
        return list(_FISH_VOICES)
    if prov == "kokoro":
        return list(_KOKORO_VOICES)
    raise ValueError(f"Unsupported TTS provider: {provider!r}")


def estimate_tts_usage(
    beat_sheets: list[BeatSheet],
    pronunciations: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Estimate TTS character, word, duration, and ElevenLabs credit usage."""
    total_beats = 0
    total_chars = 0
    total_words = 0

    for sheet in beat_sheets:
        mapping = pronunciations if pronunciations is not None else sheet.pronunciations
        for beat in sheet.beats:
            total_beats += 1
            display_text = strip_tone_tags(beat.text)
            tts_text = _prepare_tts_text(beat.text, "elevenlabs", mapping)
            total_chars += len(tts_text)
            total_words += len([tok for tok in display_text.split() if tok])

    return {
        "chapters": len(beat_sheets),
        "beats": total_beats,
        "characters": total_chars,
        "words": total_words,
        "est_duration_min": round(total_words / 150.0, 2),
        "elevenlabs_credits_multilingual_v2": int(total_chars),
        "elevenlabs_credits_flash_v2_5": int(math.ceil(total_chars * 0.5)),
    }


def synthesize_chapter(
    beat_sheet: BeatSheet,
    cache_dir: Path,
    provider: str = "edge",
    voice: str | None = None,
    pronunciations: dict[str, str] | None = None,
    api_keys: dict[str, str] | None = None,
    model: str | None = None,
    speed: float = 1.0,
) -> list[SynthesizedBeat]:
    """Synthesize every beat in ``beat_sheet`` with content-addressed disk caching.

    Applies ``apply_pronunciations`` strictly to text sent to the TTS provider without
    mutating ``beat_sheet.beats[i].text`` (preserving display spelling for captions/SRT).
    """
    prov = provider.strip().lower()
    if prov not in _DEFAULT_VOICES:
        raise ValueError(f"Unsupported TTS provider: {provider!r}")

    resolved_voice = (voice or "").strip() or _DEFAULT_VOICES[prov]
    mapping = pronunciations if pronunciations is not None else beat_sheet.pronunciations
    target_dir = Path(cache_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    results: list[SynthesizedBeat] = []
    kokoro_instance: Any = None
    cleaned_model = (model or "").strip()

    # Pass 1: resolve empty beats, disk cache hits, and deduplicated pending syntheses.
    beat_plan: list[tuple[Any, str, str | None, Path | None, list[WordTiming]]] = []
    pending_by_digest: dict[str, str] = {}
    cached_by_digest: dict[str, tuple[Path, list[WordTiming]]] = {}

    for beat in beat_sheet.beats:
        display_text = strip_tone_tags(beat.text)
        tts_text = _prepare_tts_text(beat.text, prov, mapping)

        if not tts_text:
            beat_plan.append((beat, display_text, None, None, []))
            continue

        key_obj: dict[str, Any] = {
            "provider": prov,
            "voice": resolved_voice,
            "text": tts_text,
        }
        if prov == "elevenlabs" and cleaned_model and cleaned_model != DEFAULT_ELEVENLABS_MODEL:
            key_obj["model"] = cleaned_model
        if prov == "kokoro":
            if cleaned_model:
                key_obj["model"] = cleaned_model
            if abs(float(speed) - 1.0) > 1e-3:
                key_obj["speed"] = round(float(speed), 3)
        key_payload = json.dumps(key_obj, sort_keys=True, ensure_ascii=False)
        digest = hashlib.sha256(key_payload.encode("utf-8")).hexdigest()[:24]
        meta_path = target_dir / f"{digest}.json"
        cached_audio = _find_cached_audio(target_dir, digest)

        if cached_audio is not None and meta_path.exists():
            if digest not in cached_by_digest:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                raw_words = [WordTiming.model_validate(w) for w in meta.get("words", [])]
                cached_by_digest[digest] = (cached_audio, raw_words)
            audio_path, raw_words = cached_by_digest[digest]
            beat_plan.append((beat, display_text, digest, audio_path, raw_words))
        else:
            if digest not in pending_by_digest:
                pending_by_digest[digest] = tts_text
            beat_plan.append((beat, display_text, digest, None, []))

    def _persist_cached_beat(
        digest: str,
        payload: tuple[bytes, str, list[WordTiming]],
    ) -> None:
        audio_bytes, ext, raw_words = payload
        audio_path = target_dir / f"{digest}{ext}"
        meta_path = target_dir / f"{digest}.json"
        _write_atomic(audio_path, audio_bytes)
        meta_bytes = json.dumps(
            {
                "provider": prov,
                "voice": resolved_voice,
                "words": [w.model_dump() for w in raw_words],
            },
            ensure_ascii=False,
        ).encode("utf-8")
        _write_atomic(meta_path, meta_bytes)
        cached_by_digest[digest] = (audio_path, raw_words)

    # Pass 2: synthesize unique uncached digests with bounded concurrency for network providers.
    if pending_by_digest:
        pending_items = list(pending_by_digest.items())
        fetched: dict[str, tuple[bytes, str, list[WordTiming]]] = {}

        if prov == "edge":
            if len(pending_items) == 1:
                d0, t0 = pending_items[0]
                res0 = _synthesize_edge(t0, resolved_voice)
                fetched[d0] = res0
                _persist_cached_beat(d0, res0)
            else:
                fetched = _synthesize_edge_batch(
                    pending_items,
                    resolved_voice,
                    max_concurrency=_EDGE_BATCH_CONCURRENCY,
                    on_item=_persist_cached_beat,
                )
        elif prov == "elevenlabs":
            if len(pending_items) == 1:
                d0, t0 = pending_items[0]
                fetched[d0] = _synthesize_elevenlabs(
                    t0, resolved_voice, api_keys, model=cleaned_model or None
                )
            else:
                with ThreadPoolExecutor(max_workers=min(4, len(pending_items))) as pool:
                    futures = {
                        d: pool.submit(
                            _synthesize_elevenlabs,
                            t,
                            resolved_voice,
                            api_keys,
                            cleaned_model or None,
                        )
                        for d, t in pending_items
                    }
                    for d, fut in futures.items():
                        fetched[d] = fut.result()
        elif prov == "fish":
            if len(pending_items) == 1:
                d0, t0 = pending_items[0]
                fetched[d0] = _synthesize_fish(t0, resolved_voice, api_keys)
            else:
                with ThreadPoolExecutor(max_workers=min(4, len(pending_items))) as pool:
                    futures = {
                        d: pool.submit(_synthesize_fish, t, resolved_voice, api_keys)
                        for d, t in pending_items
                    }
                    for d, fut in futures.items():
                        fetched[d] = fut.result()
        else:
            for d, t in pending_items:
                if kokoro_instance is None:
                    kokoro_instance = _load_kokoro(model=cleaned_model or None)
                res_k = _synthesize_kokoro(
                    t,
                    resolved_voice,
                    kokoro=kokoro_instance,
                    speed=float(speed),
                    model=cleaned_model or None,
                )
                fetched[d] = res_k
                _persist_cached_beat(d, res_k)

        for digest, payload in fetched.items():
            if digest not in cached_by_digest:
                _persist_cached_beat(digest, payload)

    # Pass 3: decode (cached per digest within chapter) and assemble in original beat order.
    decoded_by_digest: dict[str, tuple[np.ndarray, float, float]] = {}
    for beat, display_text, digest, audio_path, raw_words in beat_plan:
        if digest is None:
            empty_path = target_dir / f"{beat.id}_empty.wav"
            results.append(
                SynthesizedBeat(
                    beat_id=beat.id,
                    audio_path=empty_path,
                    pcm=np.zeros((2, 0), dtype=np.float32),
                    duration_s=0.0,
                    words=[],
                )
            )
            continue

        if audio_path is None:
            audio_path, raw_words = cached_by_digest[digest]

        decoded = decoded_by_digest.get(digest)
        if decoded is None:
            decoded = _decode_with_trim_offset(audio_path, trim_silence=True)
            decoded_by_digest[digest] = decoded
        pcm, duration_s, trim_lead_s = decoded

        if raw_words:
            words = _shift_word_timings(raw_words, trim_lead_s, duration_s)
        else:
            sp_start, sp_end = _detect_speech_bounds(pcm, duration_s)
            words = _character_weighted_timings(
                display_text,
                duration_s,
                speech_start_s=sp_start,
                speech_end_s=sp_end,
            )

        results.append(
            SynthesizedBeat(
                beat_id=beat.id,
                audio_path=audio_path,
                pcm=pcm,
                duration_s=duration_s,
                words=words,
            )
        )

    return results


__all__ = [
    "DEFAULT_ELEVENLABS_MODEL",
    "ELEVENLABS_CREDIT_MULTIPLIER",
    "SAMPLE_RATE",
    "SynthesizedBeat",
    "decode_audio_stereo_44k",
    "estimate_tts_usage",
    "list_voices",
    "synthesize_chapter",
]
