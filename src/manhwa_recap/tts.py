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
from typing import Any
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


def _character_weighted_timings(text: str, duration_s: float) -> list[WordTiming]:
    """Fallback word timestamps distributed proportionally by character count."""
    tokens = [tok for tok in text.split() if tok]
    if not tokens or duration_s <= 0.0:
        return []

    weights = [max(1, len(tok)) for tok in tokens]
    total = float(sum(weights))
    elapsed = 0.0
    timings: list[WordTiming] = []
    for idx, (tok, w) in enumerate(zip(tokens, weights)):
        start = elapsed
        if idx == len(tokens) - 1:
            end = duration_s
        else:
            elapsed += (w / total) * duration_s
            end = elapsed
        timings.append(WordTiming(text=tok, start=round(start, 4), end=round(max(start, end), 4)))
    return timings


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


def _synthesize_edge_async_single(
    edge_tts_mod: Any,
    tts_text: str,
    voice: str,
) -> Any:
    async def _run() -> tuple[bytes, str, list[WordTiming]]:
        comm = edge_tts_mod.Communicate(text=tts_text, voice=voice, boundary="WordBoundary")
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
                        WordTiming(text=word_txt, start=offset_s, end=offset_s + max(0.0, dur_s))
                    )
        audio_bytes = b"".join(audio_parts)
        if not audio_bytes:
            raise RuntimeError("Edge TTS returned empty audio stream.")
        return audio_bytes, _audio_ext(audio_bytes, ".mp3"), words

    return _run()


def _synthesize_edge(tts_text: str, voice: str) -> tuple[bytes, str, list[WordTiming]]:
    import edge_tts

    return _run_coro(_synthesize_edge_async_single(edge_tts, tts_text, voice))


def _synthesize_edge_batch(
    items: list[tuple[str, str]],
    voice: str,
    max_concurrency: int = 4,
) -> dict[str, tuple[bytes, str, list[WordTiming]]]:
    import edge_tts

    async def _run_batch() -> dict[str, tuple[bytes, str, list[WordTiming]]]:
        sem = asyncio.Semaphore(max(1, max_concurrency))

        async def _one(digest: str, text: str) -> tuple[str, tuple[bytes, str, list[WordTiming]]]:
            async with sem:
                res = await _synthesize_edge_async_single(edge_tts, text, voice)
                return digest, res

        pairs = await asyncio.gather(*(_one(d, t) for d, t in items))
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


def _load_kokoro() -> Any:
    try:
        from kokoro_onnx import Kokoro
    except ImportError as exc:
        raise ImportError(
            "The optional `kokoro-onnx` package is required for Kokoro local TTS. "
            'Install it with: pip install "manhwa-recap[kokoro]"'
        ) from exc

    model_path = MODELS_DIR / "kokoro-v1.0.onnx"
    voices_path = MODELS_DIR / "voices-v1.0.bin"
    if not model_path.exists() or not voices_path.exists():
        raise FileNotFoundError(
            f"Kokoro model files not found in {MODELS_DIR}. "
            "Expected kokoro-v1.0.onnx and voices-v1.0.bin."
        )

    return Kokoro(str(model_path), str(voices_path))


def _synthesize_kokoro(
    tts_text: str,
    voice: str,
    kokoro: Any = None,
) -> tuple[bytes, str, list[WordTiming]]:
    if kokoro is None:
        kokoro = _load_kokoro()
    samples, sr = kokoro.create(tts_text, voice=voice, speed=1.0, lang="en-us")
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

    # Pass 2: synthesize unique uncached digests with bounded concurrency for network providers.
    if pending_by_digest:
        pending_items = list(pending_by_digest.items())
        fetched: dict[str, tuple[bytes, str, list[WordTiming]]] = {}

        if prov == "edge":
            if len(pending_items) == 1:
                d0, t0 = pending_items[0]
                fetched[d0] = _synthesize_edge(t0, resolved_voice)
            else:
                fetched = _synthesize_edge_batch(pending_items, resolved_voice, max_concurrency=4)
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
                    kokoro_instance = _load_kokoro()
                fetched[d] = _synthesize_kokoro(t, resolved_voice, kokoro=kokoro_instance)

        for digest, (audio_bytes, ext, raw_words) in fetched.items():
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
            words = _character_weighted_timings(display_text, duration_s)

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
