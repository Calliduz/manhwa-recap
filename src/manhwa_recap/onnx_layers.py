"""Stage 4: Serialized low-RAM ONNX layer extraction & content-hash disk cache."""

from __future__ import annotations

import gc
import hashlib
import json
import os
from pathlib import Path
from typing import Callable, Literal

import cv2
import httpx
import numpy as np
import onnxruntime as ort

from manhwa_recap.bubble_mask import _normalize_mask_prob, detect_bubble_mask
from manhwa_recap.config import CACHE_DIR, MODELS_DIR
from manhwa_recap.models import PanelManifest

PanelKind = Literal["card", "fg_bg", "depth_only"]

# SHA-256 hashes may be pinned here once verified in release CI.
# Empty string skips hash pinning while still enforcing verification whenever set.
MODEL_REGISTRY: dict[str, dict] = {
    "depth": {
        "filename": "depth_anything_v2_small_q.onnx",
        "url": "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model_quantized.onnx",
        "sha256": "",
        "size_mb": 26,
        "optional": False,
        "description": "Depth Anything V2 Small (quantized ONNX)",
    },
    "isnet": {
        "filename": "isnetis.onnx",
        "url": "https://huggingface.co/skytnt/anime-seg/resolve/main/isnetis.onnx",
        "sha256": "",
        "size_mb": 168,
        "optional": False,
        "description": "ISNet anime character segmentation",
    },
    "birefnet_lite": {
        "filename": "birefnet_lite.onnx",
        "url": "https://huggingface.co/onnx-community/BiRefNet_lite-ONNX/resolve/main/onnx/model.onnx",
        "sha256": "",
        "size_mb": 213,
        "optional": True,
        "description": "BiRefNet Lite high-quality segmentation (--hq-seg)",
    },
    "lama": {
        "filename": "lama_fp32.onnx",
        "url": "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx",
        "sha256": "",
        "size_mb": 198,
        "optional": False,
        "description": "LaMa FP32 background inpainting",
    },
    "comic_text_detector": {
        "filename": "comic_text_detector.onnx",
        "url": "https://github.com/zyddnys/manga-image-translator/releases/download/beta-0.3/comictextdetector.pt.onnx",
        "sha256": "",
        "size_mb": 95,
        "optional": True,
        "description": "Comic text & speech-bubble detector",
    },
}

FG_COV_MIN = 0.08
FG_COV_MAX = 0.80
DEPTH_INPUT_WIDTH = 392
DEPTH_MAX_HEIGHT = 980
INPAINT_PAD_PX = 64
LAMA_INPUT_SIZE = 512

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _read_image_bgr(path: Path) -> np.ndarray:
    """Decode an image file to 3-channel BGR (handles Unicode paths on Windows)."""
    raw = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to decode image: {path}")
    return img


def _read_image_gray(path: Path) -> np.ndarray:
    """Decode an image file to single-channel grayscale uint8."""
    raw = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Failed to decode grayscale image: {path}")
    return img


def _write_png(path: Path, img: np.ndarray) -> None:
    """Encode and write a PNG atomically (handles Unicode paths on Windows)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError(f"Failed to encode PNG: {path}")
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(buf.tobytes())
    os.replace(tmp, path)


def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def _resolve_registry_entry(key: str) -> tuple[str, dict]:
    if key in MODEL_REGISTRY:
        return key, MODEL_REGISTRY[key]
    for reg_key, entry in MODEL_REGISTRY.items():
        if entry.get("filename") == key:
            return reg_key, entry
    raise KeyError(f"Unknown ONNX model key: {key!r}")


def select_providers(device: str = "auto") -> list[str]:
    """Select ordered ONNX Runtime execution providers for the requested device."""
    dev = device.strip().lower()
    if dev not in {"auto", "cpu", "cuda", "directml", "dml"}:
        raise ValueError(f"Unsupported ONNX device: {device!r}")

    if dev == "cpu":
        return ["CPUExecutionProvider"]

    available = set(ort.get_available_providers())
    providers: list[str] = []

    if dev == "cuda":
        if "CUDAExecutionProvider" in available:
            providers.append("CUDAExecutionProvider")
    elif dev in {"directml", "dml"}:
        if "DmlExecutionProvider" in available:
            providers.append("DmlExecutionProvider")
    else:  # auto
        if "CUDAExecutionProvider" in available:
            providers.append("CUDAExecutionProvider")
        if "DmlExecutionProvider" in available:
            providers.append("DmlExecutionProvider")

    providers.append("CPUExecutionProvider")
    return providers


def classify_panel(
    bgr: np.ndarray,
    fg_cov: float,
    is_card_hint: bool = False,
) -> PanelKind:
    """Classify a panel into 'card', 'fg_bg', or 'depth_only'."""
    if is_card_hint:
        return "card"
    if FG_COV_MIN <= fg_cov <= FG_COV_MAX:
        return "fg_bg"
    return "depth_only"


def ensure_model(
    key: str,
    progress_cb: Callable[[int, int], None] | None = None,
) -> Path:
    """Ensure an ONNX model exists locally, downloading with streaming progress and SHA-256 check."""
    _, entry = _resolve_registry_entry(key)
    filename = str(entry["filename"])
    url = str(entry["url"])
    expected_sha = str(entry.get("sha256", "")).strip().lower()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    target = MODELS_DIR / filename

    if target.exists():
        if not expected_sha or _sha256_file(target).lower() == expected_sha:
            return target
        target.unlink(missing_ok=True)

    part_path = target.with_name(f"{target.name}.part")
    hasher = hashlib.sha256()
    downloaded = 0

    try:
        with httpx.stream("GET", url, follow_redirects=True, timeout=60.0) as resp:
            resp.raise_for_status()
            raw_len = resp.headers.get("content-length", "")
            total = int(raw_len) if raw_len.isdigit() else 0
            with part_path.open("wb") as out:
                for chunk in resp.iter_bytes(chunk_size=65536):
                    if not chunk:
                        continue
                    out.write(chunk)
                    hasher.update(chunk)
                    downloaded += len(chunk)
                    if progress_cb is not None:
                        progress_cb(downloaded, total)

        actual_sha = hasher.hexdigest().lower()
        if expected_sha and actual_sha != expected_sha:
            raise ValueError(
                f"SHA-256 mismatch for {filename}: expected {expected_sha}, got {actual_sha}"
            )
        os.replace(part_path, target)
    except Exception:
        part_path.unlink(missing_ok=True)
        raise

    return target


def _load_session(model_path: Path, providers: list[str]) -> ort.InferenceSession:
    """Create a low-memory ONNX Runtime session."""
    opts = ort.SessionOptions()
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    opts.intra_op_num_threads = max(1, os.cpu_count() or 2)
    return ort.InferenceSession(str(model_path), sess_options=opts, providers=providers)


def _unload_session(session) -> None:
    """Release an ONNX session reference (caller must drop its binding before gc.collect())."""
    del session


def _infer_depth(session, bgr: np.ndarray) -> np.ndarray:
    """Run Depth Anything V2 ONNX and return a uint8 0..255 depth map (bright = closer)."""
    orig_h, orig_w = bgr.shape[:2]
    in_w = DEPTH_INPUT_WIDTH
    scaled_h = orig_h * (in_w / float(max(1, orig_w)))
    in_h = int(round(scaled_h / 14.0)) * 14
    in_h = max(14, min(DEPTH_MAX_HEIGHT, in_h))

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (in_w, in_h), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255.0
    norm = (resized - _IMAGENET_MEAN) / _IMAGENET_STD
    nchw = np.transpose(norm, (2, 0, 1))[np.newaxis, ...]

    input_name = session.get_inputs()[0].name
    raw = session.run(None, {input_name: nchw})[0]
    depth_2d = np.squeeze(raw).astype(np.float32)
    depth_full = cv2.resize(depth_2d, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)

    d_min = float(depth_full.min())
    d_max = float(depth_full.max())
    if d_max - d_min < 1e-6:
        return np.zeros((orig_h, orig_w), dtype=np.uint8)
    norm_depth = (depth_full - d_min) / (d_max - d_min)
    return np.clip(np.round(norm_depth * 255.0), 0, 255).astype(np.uint8)


def _ensure_depth_polarity(depth: np.ndarray, fg_mask: np.ndarray | None) -> tuple[np.ndarray, bool]:
    """Ensure foreground pixels are brighter (closer) than background pixels."""
    if fg_mask is None or fg_mask.shape != depth.shape:
        return depth, False
    fg_bool = fg_mask > 127
    bg_bool = ~fg_bool
    if int(np.count_nonzero(fg_bool)) < 16 or int(np.count_nonzero(bg_bool)) < 16:
        return depth, False
    fg_mean = float(depth[fg_bool].mean())
    bg_mean = float(depth[bg_bool].mean())
    if fg_mean < bg_mean:
        return (255 - depth).astype(np.uint8), True
    return depth, False


def _infer_seg(session, bgr: np.ndarray, size: int = 1024, hq_seg: bool = False) -> np.ndarray:
    """Run letterboxed ISNet / BiRefNet segmentation and return a uint8 0..255 alpha mask."""
    orig_h, orig_w = bgr.shape[:2]
    scale = min(size / float(orig_w), size / float(orig_h))
    rw = max(1, min(size, int(round(orig_w * scale))))
    rh = max(1, min(size, int(round(orig_h * scale))))
    pad_x = (size - rw) // 2
    pad_y = (size - rh) // 2

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(rgb, (rw, rh), interpolation=interp)

    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    canvas[pad_y : pad_y + rh, pad_x : pad_x + rw] = resized

    img_f = canvas.astype(np.float32) / 255.0
    if hq_seg:
        img_f = (img_f - _IMAGENET_MEAN) / _IMAGENET_STD
    else:
        img_f = img_f - 0.5
    nchw = np.transpose(img_f, (2, 0, 1))[np.newaxis, ...]

    input_name = session.get_inputs()[0].name
    raw = session.run(None, {input_name: nchw})[0]
    mask_2d = _normalize_mask_prob(np.squeeze(raw))

    mh, mw = mask_2d.shape[:2]
    if (mh, mw) != (size, size):
        mask_2d = cv2.resize(mask_2d, (size, size), interpolation=cv2.INTER_LINEAR)

    unpadded = mask_2d[pad_y : pad_y + rh, pad_x : pad_x + rw]
    full_alpha = cv2.resize(unpadded, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    return np.clip(np.round(full_alpha * 255.0), 0, 255).astype(np.uint8)


def _run_lama_crop(session, crop_bgr: np.ndarray, crop_mask: np.ndarray) -> np.ndarray:
    """Run LaMa ONNX on a cropped BGR image and uint8 mask (255 = inpaint hole)."""
    ch, cw = crop_bgr.shape[:2]
    size = LAMA_INPUT_SIZE
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    img_in = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    mask_in = cv2.resize(crop_mask, (size, size), interpolation=cv2.INTER_NEAREST)
    mask_in = (mask_in > 127).astype(np.float32)

    img_nchw = np.transpose(img_in, (2, 0, 1))[np.newaxis, ...]
    mask_nchw = mask_in[np.newaxis, np.newaxis, ...]

    inputs = session.get_inputs()
    img_name = inputs[0].name
    mask_name = inputs[1].name if len(inputs) > 1 else "mask"

    out = session.run(None, {img_name: img_nchw, mask_name: mask_nchw})[0]
    out_arr = np.squeeze(out).astype(np.float32)
    if out_arr.ndim == 3 and out_arr.shape[0] == 3:
        out_arr = np.transpose(out_arr, (1, 2, 0))
    if float(out_arr.max()) <= 1.5:
        out_arr = out_arr * 255.0
    out_rgb = np.clip(np.round(out_arr), 0, 255).astype(np.uint8)
    out_bgr = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)
    return cv2.resize(out_bgr, (cw, ch), interpolation=cv2.INTER_CUBIC)


def _inpaint_background(
    bgr: np.ndarray,
    fg_mask: np.ndarray,
    bubble_mask: np.ndarray,
    lama_session=None,
    fast_inpaint: bool = False,
) -> np.ndarray:
    """Inpaint the foreground hole on a padded crop while excluding speech bubbles."""
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    hole = cv2.dilate((fg_mask > 127).astype(np.uint8) * 255, dilate_kernel, iterations=1)
    # Never erase speech bubbles or dialogue text.
    hole[bubble_mask > 0] = 0

    ys, xs = np.nonzero(hole > 0)
    if ys.size == 0:
        return bgr.copy()

    h, w = bgr.shape[:2]
    y0 = max(0, int(ys.min()) - INPAINT_PAD_PX)
    y1 = min(h, int(ys.max()) + 1 + INPAINT_PAD_PX)
    x0 = max(0, int(xs.min()) - INPAINT_PAD_PX)
    x1 = min(w, int(xs.max()) + 1 + INPAINT_PAD_PX)

    crop_bgr = bgr[y0:y1, x0:x1]
    crop_mask = hole[y0:y1, x0:x1]

    if fast_inpaint or lama_session is None:
        inpainted_crop = cv2.inpaint(crop_bgr, crop_mask, inpaintRadius=5, flags=cv2.INPAINT_NS)
    else:
        inpainted_crop = _run_lama_crop(lama_session, crop_bgr, crop_mask)

    result = bgr.copy()
    mask_bool = crop_mask > 0
    result_view = result[y0:y1, x0:x1]
    result_view[mask_bool] = inpainted_crop[mask_bool]
    return result


def _load_cached_entry(
    panel_cache: Path,
    panel_id: str,
    panel_path: str,
    content_hash: str,
    hq_seg: bool,
    fast_inpaint: bool,
) -> dict | None:
    meta_path = panel_cache / "meta.json"
    if not meta_path.exists():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    kind = meta.get("kind")
    if kind not in {"fg_bg", "depth_only"}:
        return None

    if meta.get("hq_seg") != hq_seg:
        return None
    if kind == "fg_bg" and meta.get("fast_inpaint") != fast_inpaint:
        return None

    depth_path = panel_cache / "depth.png"
    fg_mask_path = panel_cache / "fg_mask.png"
    bubble_mask_path = panel_cache / "bubble_mask.png"
    bg_path = panel_cache / "bg.png"

    if not (depth_path.exists() and fg_mask_path.exists() and bubble_mask_path.exists()):
        return None
    if kind == "fg_bg" and not bg_path.exists():
        return None

    return {
        "panel_id": panel_id,
        "content_hash": content_hash,
        "kind": kind,
        "fg_cov": float(meta.get("fg_cov", 0.0)),
        "cache_dir": str(panel_cache),
        "panel_path": panel_path,
        "depth_path": str(depth_path),
        "fg_mask_path": str(fg_mask_path),
        "bubble_mask_path": str(bubble_mask_path),
        "bg_path": str(bg_path) if kind == "fg_bg" else None,
        "depth_flipped": bool(meta.get("depth_flipped", False)),
    }


def _emit_progress(
    progress_cb: Callable[[str, int, int], None] | None,
    stage: str,
    current: int,
    total: int,
) -> None:
    if progress_cb is not None:
        progress_cb(stage, current, total)


def prepare_chapter_layers(
    manifest: PanelManifest,
    cache_dir: Path,
    card_ids: set[str] | None = None,
    fast_inpaint: bool = False,
    hq_seg: bool = False,
    device: str = "auto",
    progress_cb: Callable[[str, int, int], None] | None = None,
) -> dict[str, dict]:
    """Prepare depth, segmentation, bubble protection, and inpainted BG layers sequentially.

    Runs strictly one ONNX session at a time (unload + gc.collect between passes) to keep
    peak RAM below 3.5 GB. Reuses content-hash cached entries when available.
    """
    base_cache = Path(cache_dir) if cache_dir is not None else CACHE_DIR
    base_cache.mkdir(parents=True, exist_ok=True)
    providers = select_providers(device)
    card_set = set(card_ids or ()) | {p.id for p in manifest.panels if p.is_card}

    results: dict[str, dict] = {}
    work_items: list[dict] = []
    work_by_hash: dict[str, dict] = {}
    card_entries: list[tuple[str, str, Path]] = []

    for panel in manifest.panels:
        panel_path = Path(panel.path)
        content_hash = panel.content_hash or _sha256_file(panel_path)
        panel_cache = base_cache / content_hash
        panel_cache.mkdir(parents=True, exist_ok=True)

        if panel.id in card_set:
            card_entries.append((panel.id, content_hash, panel_path))
            results[panel.id] = {
                "panel_id": panel.id,
                "content_hash": content_hash,
                "kind": "card",
                "fg_cov": 0.0,
                "cache_dir": str(panel_cache),
                "panel_path": str(panel_path),
                "depth_path": None,
                "fg_mask_path": None,
                "bubble_mask_path": None,
                "bg_path": None,
                "depth_flipped": False,
            }
            continue

        cached = _load_cached_entry(
            panel_cache,
            panel.id,
            str(panel_path),
            content_hash,
            hq_seg=hq_seg,
            fast_inpaint=fast_inpaint,
        )
        if cached is not None:
            results[panel.id] = cached
            continue

        existing_work = work_by_hash.get(content_hash)
        if existing_work is not None:
            existing_work["panels"].append((panel, panel_path))
            continue

        item = {
            "panel": panel,
            "panels": [(panel, panel_path)],
            "path": panel_path,
            "hash": content_hash,
            "cache": panel_cache,
            "kind": "depth_only",
            "fg_cov": 0.0,
            "depth_flipped": False,
        }
        work_by_hash[content_hash] = item
        work_items.append(item)

    # Persist card metadata only for hashes not shared with any non-card panel.
    non_card_hashes = {
        (p.content_hash or _sha256_file(Path(p.path)))
        for p in manifest.panels
        if p.id not in card_set
    }
    for _, content_hash, _ in card_entries:
        if content_hash not in non_card_hashes:
            panel_cache = base_cache / content_hash
            meta = {
                "kind": "card",
                "fg_cov": 0.0,
                "depth_flipped": False,
                "hq_seg": hq_seg,
                "fast_inpaint": fast_inpaint,
                "content_hash": content_hash,
            }
            (panel_cache / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if not work_items:
        return results

    total = len(work_items)

    # Pass 1: Depth estimation (load -> run all -> drop strong refs -> gc.collect).
    depth_model_path = ensure_model("depth")
    depth_sess = _load_session(depth_model_path, providers)
    try:
        for idx, item in enumerate(work_items, start=1):
            bgr = _read_image_bgr(item["path"])
            depth = _infer_depth(depth_sess, bgr)
            _write_png(item["cache"] / "depth.png", depth)
            _emit_progress(progress_cb, "depth", idx, total)
    finally:
        if depth_sess is not None:
            _tmp = depth_sess
            depth_sess = None
            _unload_session(_tmp)
            del _tmp
        gc.collect()

    # Pass 2: Segmentation & depth polarity verification (load -> run all -> unload).
    seg_key = "birefnet_lite" if hq_seg else "isnet"
    seg_model_path = ensure_model(seg_key)
    seg_sess = _load_session(seg_model_path, providers)
    try:
        for idx, item in enumerate(work_items, start=1):
            bgr = _read_image_bgr(item["path"])
            if hq_seg:
                try:
                    fg_mask = _infer_seg(seg_sess, bgr, hq_seg=True)
                except TypeError:
                    fg_mask = _infer_seg(seg_sess, bgr)
            else:
                fg_mask = _infer_seg(seg_sess, bgr)
            fg_cov = float((fg_mask > 127).mean())
            kind = classify_panel(bgr, fg_cov=fg_cov, is_card_hint=False)
            _write_png(item["cache"] / "fg_mask.png", fg_mask)

            depth_path = item["cache"] / "depth.png"
            depth = _read_image_gray(depth_path)
            fixed_depth, flipped = _ensure_depth_polarity(depth, fg_mask)
            if flipped:
                _write_png(depth_path, fixed_depth)

            item["fg_cov"] = fg_cov
            item["kind"] = kind
            item["depth_flipped"] = flipped
            _emit_progress(progress_cb, "segment", idx, total)
    finally:
        if seg_sess is not None:
            _tmp = seg_sess
            seg_sess = None
            _unload_session(_tmp)
            del _tmp
        gc.collect()

    # Pass 3: Flat speech-bubble protection mask (optional ONNX if present locally, else heuristic).
    bubble_model_path = MODELS_DIR / MODEL_REGISTRY["comic_text_detector"]["filename"]
    bubble_sess = _load_session(bubble_model_path, providers) if bubble_model_path.exists() else None
    try:
        for idx, item in enumerate(work_items, start=1):
            bgr = _read_image_bgr(item["path"])
            bubble_mask = detect_bubble_mask(bgr, onnx_session=bubble_sess)
            _write_png(item["cache"] / "bubble_mask.png", bubble_mask)
            _emit_progress(progress_cb, "bubble", idx, total)
    finally:
        if bubble_sess is not None:
            _tmp = bubble_sess
            bubble_sess = None
            _unload_session(_tmp)
            del _tmp
            gc.collect()

    # Pass 4: Background inpainting for fg_bg panels only (excluding bubble_mask).
    fg_bg_items = [item for item in work_items if item["kind"] == "fg_bg"]
    lama_sess = None
    try:
        if fg_bg_items and not fast_inpaint:
            lama_model_path = ensure_model("lama")
            lama_sess = _load_session(lama_model_path, providers)

        for idx, item in enumerate(fg_bg_items, start=1):
            bgr = _read_image_bgr(item["path"])
            fg_mask = _read_image_gray(item["cache"] / "fg_mask.png")
            bubble_mask = _read_image_gray(item["cache"] / "bubble_mask.png")
            bg_img = _inpaint_background(
                bgr,
                fg_mask,
                bubble_mask,
                lama_session=lama_sess,
                fast_inpaint=fast_inpaint,
            )
            _write_png(item["cache"] / "bg.png", bg_img)
            _emit_progress(progress_cb, "inpaint", idx, len(fg_bg_items))
    finally:
        if lama_sess is not None:
            _tmp = lama_sess
            lama_sess = None
            _unload_session(_tmp)
            del _tmp
            gc.collect()

    # Write per-panel metadata and build return map (including deduplicated aliases).
    for item in work_items:
        panel = item["panel"]
        panel_cache: Path = item["cache"]
        kind: PanelKind = item["kind"]
        meta = {
            "kind": kind,
            "fg_cov": item["fg_cov"],
            "depth_flipped": item["depth_flipped"],
            "hq_seg": hq_seg,
            "fast_inpaint": fast_inpaint,
            "width": panel.width,
            "height": panel.height,
            "content_hash": item["hash"],
        }
        (panel_cache / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        for p_info, p_path in item["panels"]:
            results[p_info.id] = {
                "panel_id": p_info.id,
                "content_hash": item["hash"],
                "kind": kind,
                "fg_cov": item["fg_cov"],
                "cache_dir": str(panel_cache),
                "panel_path": str(p_path),
                "depth_path": str(panel_cache / "depth.png"),
                "fg_mask_path": str(panel_cache / "fg_mask.png"),
                "bubble_mask_path": str(panel_cache / "bubble_mask.png"),
                "bg_path": str(panel_cache / "bg.png") if kind == "fg_bg" else None,
                "depth_flipped": item["depth_flipped"],
            }

    return results


__all__ = [
    "MODEL_REGISTRY",
    "classify_panel",
    "ensure_model",
    "prepare_chapter_layers",
    "select_providers",
]
