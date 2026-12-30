"""PyAV-based H.264 encoder (Intel QuickSync probe + libx264 fallback) and segment muxer."""

from __future__ import annotations

from fractions import Fraction
import io
import logging
import os
from pathlib import Path
import queue
import shutil
import subprocess
import threading
from typing import Any

import av
import numpy as np

logger = logging.getLogger(__name__)

# Cached per identity of probe function so production probes once per process
# while monkeypatched tests always observe the active probe function.
_NVENC_PROBE_CACHE: tuple[object, bool] | None = None
_PYAV_NVENC_CACHE: tuple[object, bool] | None = None
_FFMPEG_NVENC_CACHE: tuple[object, str | None] | None = None
_QSV_PROBE_CACHE: tuple[object, bool] | None = None


def _try_pyav_nvenc_one_frame() -> bool:
    """Attempt a tiny 1-frame in-memory h264_nvenc encode via PyAV."""
    if "h264_nvenc" not in av.codecs_available:
        return False

    buf = io.BytesIO()
    frame_rgb = np.zeros((256, 256, 3), dtype=np.uint8)
    for pix_fmt in ("nv12", "yuv420p"):
        for opts in ({"preset": "p4", "rc": "vbr", "cq": "23"}, {"preset": "fast"}):
            buf.seek(0)
            buf.truncate(0)
            try:
                with av.open(buf, mode="w", format="mp4") as container:
                    stream = container.add_stream("h264_nvenc", rate=24)
                    stream.width = 256
                    stream.height = 256
                    stream.pix_fmt = pix_fmt
                    stream.time_base = Fraction(1, 24)
                    stream.options = dict(opts)
                    vf = av.VideoFrame.from_ndarray(frame_rgb, format="rgb24")
                    vf.pts = 0
                    vf.time_base = Fraction(1, 24)
                    for pkt in stream.encode(vf):
                        container.mux(pkt)
                    for pkt in stream.encode(None):
                        container.mux(pkt)
                if buf.tell() > 0:
                    return True
            except Exception as exc:
                logger.debug(
                    "h264_nvenc probe failed with pix_fmt=%s opts=%s: %s", pix_fmt, opts, exc
                )
    return False


def _try_ffmpeg_nvenc_one_frame() -> str | None:
    """Probe system ffmpeg for h264_nvenc support, returning option style or None."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return None
    raw_frame = bytes(256 * 256 * 3)
    for style, opts in (
        ("p", ["-preset", "p4", "-rc", "vbr", "-cq", "23", "-b:v", "0"]),
        ("legacy", ["-preset", "fast"]),
    ):
        try:
            res = subprocess.run(
                [
                    ffmpeg,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "rawvideo",
                    "-vcodec",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    "256x256",
                    "-r",
                    "24",
                    "-i",
                    "pipe:0",
                    "-frames:v",
                    "1",
                    "-c:v",
                    "h264_nvenc",
                    *opts,
                    "-pix_fmt",
                    "yuv420p",
                    "-f",
                    "mp4",
                    "-movflags",
                    "frag_keyframe+empty_moov",
                    "pipe:1",
                ],
                input=raw_frame,
                capture_output=True,
                timeout=10,
                check=False,
            )
            if res.returncode == 0 and len(res.stdout) > 0:
                return style
        except Exception as exc:
            logger.debug("ffmpeg h264_nvenc probe failed with style=%s: %s", style, exc)
    return None


def _cached_pyav_nvenc_ok() -> bool:
    global _PYAV_NVENC_CACHE
    probe_fn = _try_pyav_nvenc_one_frame
    if _PYAV_NVENC_CACHE is not None and _PYAV_NVENC_CACHE[0] is probe_fn:
        return _PYAV_NVENC_CACHE[1]
    try:
        ok = bool(probe_fn())
    except Exception as exc:
        logger.debug("PyAV h264_nvenc probe raised unexpectedly: %s", exc)
        ok = False
    _PYAV_NVENC_CACHE = (probe_fn, ok)
    return ok


def _cached_ffmpeg_nvenc_style() -> str | None:
    global _FFMPEG_NVENC_CACHE
    probe_fn = _try_ffmpeg_nvenc_one_frame
    if _FFMPEG_NVENC_CACHE is not None and _FFMPEG_NVENC_CACHE[0] is probe_fn:
        return _FFMPEG_NVENC_CACHE[1]
    try:
        style = probe_fn()
    except Exception as exc:
        logger.debug("ffmpeg h264_nvenc probe raised unexpectedly: %s", exc)
        style = None
    _FFMPEG_NVENC_CACHE = (probe_fn, style)
    return style


def _try_nvenc_one_frame() -> bool:
    """Verify NVIDIA GPU h264_nvenc support via PyAV or system ffmpeg fallback."""
    return _cached_pyav_nvenc_ok() or bool(_cached_ffmpeg_nvenc_style())


def nvenc_backend() -> str:
    """Return active NVENC backend: ``'pyav'``, ``'ffmpeg'``, or ``'none'``."""
    if _cached_pyav_nvenc_ok():
        return "pyav"
    if _cached_ffmpeg_nvenc_style():
        return "ffmpeg"
    return "none"


def _try_qsv_one_frame() -> bool:
    """Attempt a tiny 1-frame in-memory h264_qsv encode to verify hardware support."""
    if "h264_qsv" not in av.codecs_available:
        return False

    buf = io.BytesIO()
    frame_rgb = np.zeros((256, 256, 3), dtype=np.uint8)
    for pix_fmt in ("nv12", "yuv420p"):
        buf.seek(0)
        buf.truncate(0)
        try:
            with av.open(buf, mode="w", format="mp4") as container:
                stream = container.add_stream("h264_qsv", rate=24)
                stream.width = 256
                stream.height = 256
                stream.pix_fmt = pix_fmt
                stream.time_base = Fraction(1, 24)
                stream.options = {"look_ahead": "0", "global_quality": "23"}
                vf = av.VideoFrame.from_ndarray(frame_rgb, format="rgb24")
                vf.pts = 0
                vf.time_base = Fraction(1, 24)
                for pkt in stream.encode(vf):
                    container.mux(pkt)
                for pkt in stream.encode(None):
                    container.mux(pkt)
            if buf.tell() > 0:
                return True
        except Exception as exc:
            logger.debug("h264_qsv probe failed with pix_fmt=%s: %s", pix_fmt, exc)
    return False


def _cached_nvenc_ok() -> bool:
    global _NVENC_PROBE_CACHE
    probe_fn = _try_nvenc_one_frame
    if _NVENC_PROBE_CACHE is not None and _NVENC_PROBE_CACHE[0] is probe_fn:
        return _NVENC_PROBE_CACHE[1]
    try:
        nvenc_ok = bool(probe_fn())
    except Exception as exc:
        logger.debug("h264_nvenc probe raised unexpectedly: %s", exc)
        nvenc_ok = False
    _NVENC_PROBE_CACHE = (probe_fn, nvenc_ok)
    return nvenc_ok


def _cached_qsv_ok() -> bool:
    global _QSV_PROBE_CACHE
    probe_fn = _try_qsv_one_frame
    if _QSV_PROBE_CACHE is not None and _QSV_PROBE_CACHE[0] is probe_fn:
        return _QSV_PROBE_CACHE[1]
    try:
        qsv_ok = bool(probe_fn())
    except Exception as exc:
        logger.debug("h264_qsv probe raised unexpectedly: %s", exc)
        qsv_ok = False
    _QSV_PROBE_CACHE = (probe_fn, qsv_ok)
    return qsv_ok


def probe_h264_encoder(preferred: str = "auto") -> str:
    """Return ``'h264_nvenc'`` / ``'h264_qsv'`` when supported and requested, else ``'libx264'``."""
    pref = (preferred or "auto").strip().lower()
    if pref in ("x264", "libx264"):
        return "libx264"
    if pref not in ("auto", "nvenc", "h264_nvenc", "qsv", "h264_qsv"):
        raise ValueError(f"Unsupported encoder preference: {preferred!r}")

    if pref in ("nvenc", "h264_nvenc"):
        if _cached_nvenc_ok():
            return "h264_nvenc"
        logger.warning("NVIDIA h264_nvenc unavailable; falling back to libx264.")
        return "libx264"

    if pref in ("qsv", "h264_qsv"):
        if _cached_qsv_ok():
            return "h264_qsv"
        logger.warning("Intel QuickSync h264_qsv unavailable; falling back to libx264.")
        return "libx264"

    # auto: prefer NVIDIA NVENC (Colab/dGPU) -> Intel QSV (iGPU) -> libx264 CPU
    if _cached_nvenc_ok():
        return "h264_nvenc"
    if _cached_qsv_ok():
        return "h264_qsv"
    return "libx264"


_ABORT_SENTINEL = object()


class StreamingVideoWriter:
    """Atomic streaming H.264 video-only MP4 writer backed exclusively by PyAV."""

    def __init__(
        self,
        path: Path | str,
        width: int,
        height: int,
        fps: int = 24,
        codec: str = "libx264",
        fast: bool = False,
        *,
        async_encode: bool = True,
        queue_size: int = 6,
    ) -> None:
        if width <= 0 or height <= 0:
            raise ValueError(f"Video dimensions must be positive, got ({width}, {height})")
        if width % 2 != 0 or height % 2 != 0:
            raise ValueError(f"H.264 requires even dimensions, got ({width}, {height})")
        if fps <= 0:
            raise ValueError(f"FPS must be positive, got {fps}")

        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._tmp_path = self.path.with_suffix(self.path.suffix + ".tmp")
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.codec = codec
        self.fast = bool(fast)
        self._async_encode = bool(async_encode)
        self._frame_index = 0
        self._closed = False
        self._aborted = False
        self._time_base = Fraction(1, self.fps)
        self._container: Any = None
        self._stream: Any = None
        self._ffmpeg_style: str | None = (
            _cached_ffmpeg_nvenc_style()
            if (self.codec == "h264_nvenc" and not _cached_pyav_nvenc_ok())
            else None
        )
        self._ffmpeg_proc: subprocess.Popen[bytes] | None = None
        self._ffmpeg_pix_fmt: str | None = None
        self._queue: queue.Queue[Any] | None = None
        self._worker: threading.Thread | None = None
        self._ready_event: threading.Event | None = None
        self._init_exc: BaseException | None = None
        self._worker_exc: BaseException | None = None

        if self._tmp_path.exists():
            self._tmp_path.unlink(missing_ok=True)

        if self._async_encode:
            self._queue = queue.Queue(maxsize=max(1, int(queue_size)))
            self._ready_event = threading.Event()
            self._worker = threading.Thread(
                target=self._worker_loop,
                name="video-encoder",
                daemon=True,
            )
            self._worker.start()
            self._ready_event.wait()
            if self._init_exc is not None:
                self._worker.join(timeout=5.0)
                raise self._init_exc
        elif self._ffmpeg_style is None:
            self._open_container()

    def _open_container(self) -> tuple[Any, Any]:
        container = av.open(str(self._tmp_path), mode="w", format="mp4")
        try:
            stream = container.add_stream(self.codec, rate=self.fps)
            stream.width = self.width
            stream.height = self.height
            stream.time_base = self._time_base
            if self.codec == "h264_nvenc":
                stream.pix_fmt = "nv12"
                stream.options = {
                    "preset": "p2" if self.fast else "p4",
                    "rc": "vbr",
                    "cq": "23" if self.fast else "19",
                    "b": "0",
                }
            elif self.codec == "h264_qsv":
                stream.pix_fmt = "nv12"
                stream.options = {
                    "preset": "veryfast" if self.fast else "fast",
                    "global_quality": "23" if self.fast else "19",
                    "look_ahead": "0",
                }
            else:
                stream.pix_fmt = "yuv420p"
                stream.options = {
                    "preset": "veryfast" if self.fast else "medium",
                    "crf": "22" if self.fast else "18",
                }
            self._container = container
            self._stream = stream
            return container, stream
        except Exception:
            try:
                container.close()
            finally:
                self._tmp_path.unlink(missing_ok=True)
            raise

    def _open_ffmpeg_proc(self, in_pix_fmt: str) -> subprocess.Popen[bytes]:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("System ffmpeg not found for h264_nvenc fallback encoding.")
        if self._ffmpeg_style == "p":
            nvenc_opts = [
                "-preset",
                "p2" if self.fast else "p4",
                "-rc",
                "vbr",
                "-cq",
                "23" if self.fast else "19",
                "-b:v",
                "0",
            ]
        else:
            nvenc_opts = ["-preset", "fast"]
        cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            in_pix_fmt,
            "-s",
            f"{self.width}x{self.height}",
            "-r",
            str(self.fps),
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "h264_nvenc",
            *nvenc_opts,
            "-pix_fmt",
            "yuv420p",
            "-f",
            "mp4",
            str(self._tmp_path),
        ]
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        self._ffmpeg_proc = proc
        self._ffmpeg_pix_fmt = in_pix_fmt
        return proc

    def _write_ffmpeg_frame(self, arr: np.ndarray) -> None:
        fmt = "rgba" if arr.shape[2] == 4 else "rgb24"
        if self._ffmpeg_proc is None:
            proc = self._open_ffmpeg_proc(fmt)
        else:
            if self._ffmpeg_pix_fmt and fmt != self._ffmpeg_pix_fmt:
                raise ValueError(
                    f"Cannot change pixel format mid-stream from {self._ffmpeg_pix_fmt} to {fmt}"
                )
            proc = self._ffmpeg_proc
        if proc.stdin is None:
            raise RuntimeError("ffmpeg stdin pipe is closed.")
        proc.stdin.write(memoryview(arr))

    def _finish_ffmpeg_proc(self, *, aborted: bool) -> None:
        proc = self._ffmpeg_proc
        self._ffmpeg_proc = None
        if proc is None:
            if aborted:
                self._tmp_path.unlink(missing_ok=True)
            return

        if proc.stdin is not None:
            try:
                proc.stdin.close()
            except Exception:
                pass

        if aborted:
            try:
                proc.terminate()
                proc.wait(timeout=5.0)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=5.0)
                except Exception:
                    pass
            if proc.stderr is not None:
                try:
                    proc.stderr.close()
                except Exception:
                    pass
            self._tmp_path.unlink(missing_ok=True)
            return

        stderr_bytes = b""
        if proc.stderr is not None:
            try:
                stderr_bytes = proc.stderr.read() or b""
            finally:
                try:
                    proc.stderr.close()
                except Exception:
                    pass
        rc = proc.wait()
        if rc != 0:
            self._tmp_path.unlink(missing_ok=True)
            msg = stderr_bytes.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"ffmpeg h264_nvenc failed (rc={rc}): {msg or 'unknown error'}")

    def _worker_loop(self) -> None:
        assert self._queue is not None
        assert self._ready_event is not None

        if self._ffmpeg_style is not None:
            self._ready_event.set()
            aborted = False
            try:
                while True:
                    item = self._queue.get()
                    if item is _ABORT_SENTINEL:
                        aborted = True
                        break
                    if item is None:
                        break
                    self._write_ffmpeg_frame(item)
            except BaseException as exc:
                self._worker_exc = exc
                aborted = True
            finally:
                try:
                    self._finish_ffmpeg_proc(aborted=aborted)
                except BaseException as exc:
                    if not aborted and self._worker_exc is None:
                        self._worker_exc = exc
                    self._tmp_path.unlink(missing_ok=True)
            return

        try:
            container, stream = self._open_container()
        except BaseException as exc:
            self._init_exc = exc
            self._worker_exc = exc
            self._ready_event.set()
            return
        self._ready_event.set()

        frame_idx = 0
        aborted = False
        try:
            while True:
                item = self._queue.get()
                if item is _ABORT_SENTINEL:
                    aborted = True
                    break
                if item is None:
                    break
                fmt = "rgba" if item.shape[2] == 4 else "rgb24"
                vf = av.VideoFrame.from_ndarray(item, format=fmt)
                vf.pts = frame_idx
                vf.time_base = self._time_base
                for pkt in stream.encode(vf):
                    container.mux(pkt)
                frame_idx += 1
            if not aborted:
                for pkt in stream.encode(None):
                    container.mux(pkt)
        except BaseException as exc:
            self._worker_exc = exc
            aborted = True
        finally:
            try:
                container.close()
            except Exception:
                pass
            if aborted:
                self._tmp_path.unlink(missing_ok=True)

    @property
    def frame_count(self) -> int:
        """Number of frames submitted to this writer."""
        return self._frame_index

    def write_frame(self, frame_rgb: np.ndarray) -> None:
        """Encode and mux a single RGB24 ``(height, width, 3)`` or RGBA ``(height, width, 4)`` uint8 frame."""
        if self._closed or self._aborted:
            raise RuntimeError("StreamingVideoWriter is already closed")
        arr = np.asarray(frame_rgb)
        if arr.ndim != 3 or arr.shape[:2] != (self.height, self.width) or arr.shape[2] not in (3, 4):
            raise ValueError(
                f"Expected frame shape {(self.height, self.width, 3)} or {(self.height, self.width, 4)}, got {arr.shape}"
            )
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        arr = np.ascontiguousarray(arr)

        if self._async_encode:
            assert self._queue is not None
            while True:
                if self._worker_exc is not None:
                    raise self._worker_exc
                try:
                    self._queue.put(arr, timeout=0.5)
                    break
                except queue.Full:
                    if self._worker is not None and not self._worker.is_alive():
                        raise self._worker_exc or RuntimeError("Encoder worker stopped unexpectedly.")
            self._frame_index += 1
            return

        if self._ffmpeg_style is not None:
            self._write_ffmpeg_frame(arr)
            self._frame_index += 1
            return

        fmt = "rgba" if arr.shape[2] == 4 else "rgb24"
        vf = av.VideoFrame.from_ndarray(arr, format=fmt)
        vf.pts = self._frame_index
        vf.time_base = self._time_base
        for pkt in self._stream.encode(vf):
            self._container.mux(pkt)
        self._frame_index += 1

    def close(self) -> Path:
        """Flush buffered frames, close the container, and atomically move into place."""
        if self._closed or self._aborted:
            return self.path
        self._closed = True
        if self._async_encode:
            assert self._queue is not None
            while True:
                if self._worker_exc is not None:
                    break
                try:
                    self._queue.put(None, timeout=0.5)
                    break
                except queue.Full:
                    if self._worker is not None and not self._worker.is_alive():
                        break
            if self._worker is not None:
                self._worker.join()
            if self._worker_exc is not None:
                self._tmp_path.unlink(missing_ok=True)
                raise self._worker_exc
            if self._tmp_path.is_file():
                os.replace(self._tmp_path, self.path)
            return self.path

        if self._ffmpeg_style is not None:
            self._finish_ffmpeg_proc(aborted=False)
            if self._tmp_path.is_file():
                os.replace(self._tmp_path, self.path)
            return self.path

        try:
            for pkt in self._stream.encode(None):
                self._container.mux(pkt)
        finally:
            self._container.close()
        if self._tmp_path.is_file():
            os.replace(self._tmp_path, self.path)
        return self.path

    def abort(self) -> None:
        """Close without committing and remove the temporary segment file."""
        if self._closed or self._aborted:
            return
        self._aborted = True
        if self._async_encode:
            assert self._queue is not None
            while True:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break
            try:
                self._queue.put(_ABORT_SENTINEL, timeout=1.0)
            except queue.Full:
                pass
            if self._worker is not None:
                self._worker.join(timeout=10.0)
            self._tmp_path.unlink(missing_ok=True)
            return

        if self._ffmpeg_style is not None:
            self._finish_ffmpeg_proc(aborted=True)
            return

        try:
            self._container.close()
        except Exception:
            pass
        self._tmp_path.unlink(missing_ok=True)

    def __enter__(self) -> "StreamingVideoWriter":
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        if exc_type is not None:
            self.abort()
        else:
            self.close()


def probe_segment_frame_count(path: Path | str) -> int:
    """Return the video frame count for a segment MP4 via stream metadata or packet count."""
    target = Path(path)
    if not target.is_file():
        return 0
    try:
        with av.open(str(target)) as container:
            if not container.streams.video:
                return 0
            stream = container.streams.video[0]
            if stream.frames and int(stream.frames) > 0:
                return int(stream.frames)
            count = 0
            for packet in container.demux(stream):
                if packet.dts is not None:
                    count += 1
            return count
    except Exception as exc:
        logger.debug("Frame count probe failed for %s: %s", target, exc)
        return 0


def verify_segment_file(path: Path | str, min_frames: int = 1) -> bool:
    """Return True iff ``path`` is a readable MP4 with a video stream decoding >= ``min_frames``."""
    target = Path(path)
    if not target.is_file():
        return False
    try:
        if target.stat().st_size <= 0:
            return False
        decoded = 0
        with av.open(str(target)) as container:
            if not container.streams.video:
                return False
            stream = container.streams.video[0]
            for frame in container.decode(stream):
                if frame.width <= 0 or frame.height <= 0:
                    return False
                decoded += 1
                if decoded >= max(1, min_frames):
                    return True
        return False
    except Exception as exc:
        logger.debug("Segment verification failed for %s: %s", target, exc)
        return False


def _to_stereo_float32(audio: np.ndarray) -> np.ndarray:
    arr = np.asanyarray(audio, dtype=np.float32)
    if arr.size == 0:
        return np.zeros((2, 0), dtype=np.float32)
    if arr.ndim == 1:
        return np.ascontiguousarray(np.stack([arr, arr], axis=0))
    if arr.ndim == 2:
        if arr.shape[0] == 2:
            return arr if arr.flags.c_contiguous else np.ascontiguousarray(arr)
        if arr.shape[0] == 1:
            return np.ascontiguousarray(np.repeat(arr, 2, axis=0))
        if arr.shape[1] == 2:
            return np.ascontiguousarray(arr.T)
    raise ValueError(f"Expected mono or stereo audio array, got shape {arr.shape}")


def _rescale_ticks(value: int, src_tb: Fraction, dst_tb: Fraction) -> int:
    ratio = src_tb / dst_tb
    return int(round(value * float(ratio)))


def concat_segments_mux_audio(
    segment_paths: list[Path],
    audio_stereo: np.ndarray,
    out_mp4: Path,
    sr: int = 44100,
    faststart: bool = True,
) -> Path:
    """Concatenate video-only H.264 segments via PyAV stream copy and mux stereo AAC audio."""
    if not segment_paths:
        raise ValueError("segment_paths must contain at least one segment")
    resolved = [Path(p) for p in segment_paths]
    for seg in resolved:
        if not verify_segment_file(seg):
            raise ValueError(f"Cannot concatenate invalid or unreadable segment: {seg}")

    target = Path(out_mp4)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = target.with_suffix(target.suffix + ".tmp")
    tmp_out.unlink(missing_ok=True)

    audio = _to_stereo_float32(audio_stereo)
    out_opts = {"movflags": "+faststart"} if faststart else {}

    try:
        with av.open(str(tmp_out), mode="w", format="mp4", options=out_opts) as out_container:
            with av.open(str(resolved[0])) as first_in:
                first_vs = first_in.streams.video[0]
                ref_codec = first_vs.codec_context.name
                ref_w = first_vs.codec_context.width
                ref_h = first_vs.codec_context.height
                out_vs = out_container.add_stream_from_template(first_vs)

            out_astream = None
            if audio.shape[1] > 0:
                out_astream = out_container.add_stream("aac", rate=int(sr))
                out_astream.bit_rate = 160_000
                out_astream.layout = "stereo"
                out_astream.format = "fltp"

            out_tb = Fraction(out_vs.time_base)
            pts_offset = 0
            last_global_dts: int | None = None

            for seg_path in resolved:
                with av.open(str(seg_path)) as in_container:
                    in_vs = in_container.streams.video[0]
                    if (
                        in_vs.codec_context.name != ref_codec
                        or in_vs.codec_context.width != ref_w
                        or in_vs.codec_context.height != ref_h
                    ):
                        raise ValueError(
                            f"Segment {seg_path} stream mismatch: got "
                            f"{in_vs.codec_context.name} {in_vs.codec_context.width}x{in_vs.codec_context.height}, "
                            f"expected {ref_codec} {ref_w}x{ref_h}"
                        )
                    in_tb = Fraction(in_vs.time_base)
                    seg_max_end = 0
                    seg_default_dur = (
                        _rescale_ticks(1, Fraction(1, int(round(float(in_vs.average_rate)))), out_tb)
                        if in_vs.average_rate
                        else 1
                    )
                    seg_packets: list[av.Packet] = []
                    seg_min_pts: int | None = None

                    for packet in in_container.demux(in_vs):
                        if packet.dts is None:
                            continue
                        seg_packets.append(packet)
                        pts_in = int(packet.pts) if packet.pts is not None else int(packet.dts)
                        pts_out = _rescale_ticks(pts_in, in_tb, out_tb)
                        if seg_min_pts is None or pts_out < seg_min_pts:
                            seg_min_pts = pts_out

                    if not seg_packets:
                        continue

                    base_shift = pts_offset - (seg_min_pts if seg_min_pts is not None else 0)
                    seg_max_end = pts_offset

                    for packet in seg_packets:
                        dts_val = _rescale_ticks(int(packet.dts), in_tb, out_tb) + base_shift
                        if packet.pts is not None:
                            pts_val = _rescale_ticks(int(packet.pts), in_tb, out_tb) + base_shift
                        else:
                            pts_val = dts_val
                        dur_val = (
                            _rescale_ticks(int(packet.duration), in_tb, out_tb)
                            if packet.duration is not None and packet.duration > 0
                            else seg_default_dur
                        )
                        if dur_val <= 0:
                            dur_val = max(1, seg_default_dur)

                        if last_global_dts is not None and dts_val <= last_global_dts:
                            dts_val = last_global_dts + 1
                        if pts_val < dts_val:
                            pts_val = dts_val

                        packet.stream = out_vs
                        packet.dts = dts_val
                        packet.pts = pts_val
                        packet.duration = dur_val
                        packet.time_base = out_tb
                        out_container.mux(packet)

                        last_global_dts = dts_val
                        end_tick = pts_val + dur_val
                        if end_tick > seg_max_end:
                            seg_max_end = end_tick

                    if in_vs.duration is not None and in_vs.duration > 0:
                        in_dur_out = pts_offset + _rescale_ticks(int(in_vs.duration), in_tb, out_tb)
                        pts_offset = max(seg_max_end, in_dur_out)
                    else:
                        pts_offset = max(pts_offset, seg_max_end)

            if out_astream is not None:
                chunk_size = 1024
                total_samples = audio.shape[1]
                for pos in range(0, total_samples, chunk_size):
                    chunk = np.ascontiguousarray(audio[:, pos : pos + chunk_size], dtype=np.float32)
                    af = av.AudioFrame.from_ndarray(chunk, format="fltp", layout="stereo")
                    af.sample_rate = int(sr)
                    af.pts = pos
                    af.time_base = Fraction(1, int(sr))
                    for pkt in out_astream.encode(af):
                        out_container.mux(pkt)
                for pkt in out_astream.encode(None):
                    out_container.mux(pkt)

        os.replace(tmp_out, target)
    except Exception:
        tmp_out.unlink(missing_ok=True)
        raise

    return target


__all__ = [
    "StreamingVideoWriter",
    "concat_segments_mux_audio",
    "probe_h264_encoder",
    "probe_segment_frame_count",
    "verify_segment_file",
]
