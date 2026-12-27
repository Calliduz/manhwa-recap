from __future__ import annotations

import hashlib
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

from manhwa_recap.bubble_mask import _normalize_mask_prob, detect_bubble_mask
from manhwa_recap.models import PanelInfo, PanelManifest
from manhwa_recap.onnx_layers import (
    MODEL_REGISTRY,
    _infer_seg,
    classify_panel,
    ensure_model,
    prepare_chapter_layers,
    select_providers,
)


def _draw_panel_with_bubble_and_subject(path: Path) -> np.ndarray:
    img = np.full((400, 300, 3), (40, 45, 65), dtype=np.uint8)
    # Central foreground subject rectangle
    cv2.rectangle(img, (90, 180), (210, 360), (140, 110, 180), -1)
    # White speech bubble with crisp dark outline and text
    cv2.ellipse(img, (150, 90), (105, 45), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(img, (150, 90), (105, 45), 0, 0, 360, (10, 10, 10), 3)
    cv2.putText(img, "WATCH OUT!", (72, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (10, 10, 10), 2)
    cv2.imwrite(str(path), img)
    return img


def test_bubble_mask_protects_white_oval_with_text():
    img = np.full((600, 500, 3), (45, 50, 70), dtype=np.uint8)
    cv2.ellipse(img, (250, 140), (140, 65), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(img, (250, 140), (140, 65), 0, 0, 360, (10, 10, 10), 4)
    cv2.putText(img, "FIND HIM!", (160, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (10, 10, 10), 3)
    mask = detect_bubble_mask(img)
    assert mask.shape == (600, 500)
    assert mask.dtype == np.uint8
    assert set(np.unique(mask)).issubset({0, 255})
    assert mask[140, 250] == 255  # bubble interior protected
    assert mask[480, 250] == 0  # dark art background unprotected


def test_bubble_mask_ignores_dark_art_and_plain_empty_oval():
    img = np.full((400, 400, 3), (40, 40, 60), dtype=np.uint8)
    # Empty bright oval with no dark text strokes should not be flagged
    cv2.ellipse(img, (200, 200), (100, 60), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(img, (200, 200), (100, 60), 0, 0, 360, (10, 10, 10), 3)
    mask = detect_bubble_mask(img)
    assert mask.shape == (400, 400)
    assert mask.dtype == np.uint8
    assert int(mask.sum()) == 0


def test_bubble_mask_uses_onnx_session_when_provided():
    img = np.full((200, 160, 3), (30, 30, 40), dtype=np.uint8)

    class _FakeInput:
        name = "input"
        shape = [1, 3, 64, 64]

    class _FakeBubbleSession:
        def __init__(self):
            self.called = False

        def get_inputs(self):
            return [_FakeInput()]

        def run(self, outputs, feeds):
            self.called = True
            seg = np.zeros((1, 1, 64, 64), dtype=np.float32)
            seg[0, 0, 16:40, 12:52] = 0.9
            blks = np.zeros((1, 0, 6), dtype=np.float32)
            lines = np.zeros((1, 1, 64, 64), dtype=np.float32)
            return [blks, seg, lines]

    sess = _FakeBubbleSession()
    mask = detect_bubble_mask(img, onnx_session=sess)
    assert sess.called is True
    assert mask.shape == (200, 160)
    assert mask.dtype == np.uint8
    assert set(np.unique(mask)).issubset({0, 255})
    assert mask[85, 80] == 255
    assert mask[190, 10] == 0


def test_classify_panel_rules():
    art = np.random.default_rng(1).integers(0, 255, (400, 400, 3), dtype=np.uint8)
    assert classify_panel(art, fg_cov=0.0, is_card_hint=True) == "card"
    assert classify_panel(art, fg_cov=0.35) == "fg_bg"
    assert classify_panel(art, fg_cov=0.02) == "depth_only"
    assert classify_panel(art, fg_cov=0.92) == "depth_only"


def test_select_providers_cpu_override():
    assert select_providers("cpu") == ["CPUExecutionProvider"]


def test_select_providers_auto_and_gpu_preferences(monkeypatch):
    monkeypatch.setattr(
        "manhwa_recap.onnx_layers.ort.get_available_providers",
        lambda: ["CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"],
    )
    assert select_providers("auto") == [
        "CUDAExecutionProvider",
        "DmlExecutionProvider",
        "CPUExecutionProvider",
    ]
    assert select_providers("directml") == ["DmlExecutionProvider", "CPUExecutionProvider"]
    assert select_providers("cuda") == ["CUDAExecutionProvider", "CPUExecutionProvider"]

    monkeypatch.setattr(
        "manhwa_recap.onnx_layers.ort.get_available_providers",
        lambda: ["CPUExecutionProvider"],
    )
    assert select_providers("cuda") == ["CPUExecutionProvider"]
    assert select_providers("directml") == ["CPUExecutionProvider"]

    with pytest.raises(ValueError):
        select_providers("tpu")


def test_model_registry_contains_required_onnx_files():
    filenames = {entry["filename"] for entry in MODEL_REGISTRY.values()}
    assert "depth_anything_v2_small_q.onnx" in filenames
    assert "isnetis.onnx" in filenames
    assert "birefnet_lite.onnx" in filenames
    assert "lama_fp32.onnx" in filenames
    assert "comic_text_detector.onnx" in filenames


def test_ensure_model_downloads_verifies_sha256_and_reuses_cache(tmp_path: Path, monkeypatch):
    payload = b"fake-onnx-model-bytes-for-unit-test"
    digest = hashlib.sha256(payload).hexdigest()

    monkeypatch.setattr("manhwa_recap.onnx_layers.MODELS_DIR", tmp_path)
    monkeypatch.setitem(
        MODEL_REGISTRY,
        "test_model",
        {
            "filename": "test_model.onnx",
            "url": "https://example.invalid/test_model.onnx",
            "sha256": digest,
            "size_mb": 0.01,
            "optional": False,
        },
    )

    class _FakeResponse:
        headers = {"content-length": str(len(payload))}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def raise_for_status(self):
            return None

        def iter_bytes(self, chunk_size=65536):
            yield payload[:10]
            yield payload[10:]

    calls = {"count": 0}

    def _fake_stream(method, url, **kwargs):
        calls["count"] += 1
        return _FakeResponse()

    monkeypatch.setattr("manhwa_recap.onnx_layers.httpx.stream", _fake_stream)

    progress_events = []
    out_path = ensure_model("test_model", progress_cb=lambda done, total: progress_events.append((done, total)))
    assert out_path == tmp_path / "test_model.onnx"
    assert out_path.read_bytes() == payload
    assert calls["count"] == 1
    assert progress_events[-1] == (len(payload), len(payload))
    assert not (tmp_path / "test_model.onnx.part").exists()

    # Second call reuses verified cached file without downloading
    out_path_2 = ensure_model("test_model")
    assert out_path_2 == out_path
    assert calls["count"] == 1


def test_ensure_model_sha256_mismatch_raises_and_cleans_part(tmp_path: Path, monkeypatch):
    payload = b"corrupted-bytes"
    monkeypatch.setattr("manhwa_recap.onnx_layers.MODELS_DIR", tmp_path)
    monkeypatch.setitem(
        MODEL_REGISTRY,
        "bad_model",
        {
            "filename": "bad_model.onnx",
            "url": "https://example.invalid/bad_model.onnx",
            "sha256": "0" * 64,
            "size_mb": 0.01,
            "optional": False,
        },
    )

    class _FakeResponse:
        headers = {"content-length": str(len(payload))}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def raise_for_status(self):
            return None

        def iter_bytes(self, chunk_size=65536):
            yield payload

    monkeypatch.setattr("manhwa_recap.onnx_layers.httpx.stream", lambda *a, **k: _FakeResponse())

    with pytest.raises(ValueError, match="SHA-256"):
        ensure_model("bad_model")
    assert not (tmp_path / "bad_model.onnx").exists()
    assert not (tmp_path / "bad_model.onnx.part").exists()


def test_prepare_chapter_layers_sequential_unload_depth_flip_and_bubble_exclusion(tmp_path: Path, monkeypatch):
    p_fg = tmp_path / "p_fg.png"
    p_depth = tmp_path / "p_depth.png"
    p_card = tmp_path / "p_card.png"

    _draw_panel_with_bubble_and_subject(p_fg)
    cv2.imwrite(str(p_depth), np.full((400, 300, 3), 90, dtype=np.uint8))
    cv2.imwrite(str(p_card), np.full((400, 300, 3), 20, dtype=np.uint8))

    manifest = PanelManifest(
        chapter_id="ch01",
        panels=[
            PanelInfo(id="001_01", path=str(p_fg), width=300, height=400, content_hash="h_fg"),
            PanelInfo(id="001_02", path=str(p_depth), width=300, height=400, content_hash="h_depth"),
            PanelInfo(id="001_03", path=str(p_card), width=300, height=400, is_card=True, content_hash="h_card"),
        ],
    )

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    monkeypatch.setattr("manhwa_recap.onnx_layers.MODELS_DIR", models_dir)
    for name in ("depth_anything_v2_small_q.onnx", "isnetis.onnx", "lama_fp32.onnx"):
        (models_dir / name).write_bytes(b"stub")

    lifecycle: list[str] = []
    active_sessions: list[str] = []
    max_concurrent = 0
    seen_lama_masks: list[np.ndarray] = []

    class _FakeSess:
        def __init__(self, tag: str):
            self.tag = tag

        def get_inputs(self):
            m = MagicMock()
            m.name = "image"
            m.shape = [1, 3, 512, 512]
            return [m]

    def _fake_load(path: Path, providers: list[str]):
        nonlocal max_concurrent
        tag = path.name
        lifecycle.append(f"load:{tag}")
        active_sessions.append(tag)
        max_concurrent = max(max_concurrent, len(active_sessions))
        return _FakeSess(tag)

    def _fake_unload(sess):
        if sess is not None:
            lifecycle.append(f"unload:{sess.tag}")
            active_sessions.remove(sess.tag)

    def _fake_depth(sess, bgr: np.ndarray) -> np.ndarray:
        # Intentionally INVERTED polarity: foreground region darker (30) than background (220)
        d = np.full(bgr.shape[:2], 220, dtype=np.uint8)
        d[180:360, 90:210] = 30
        return d

    def _fake_seg(sess, bgr: np.ndarray, size: int = 1024) -> np.ndarray:
        m = np.zeros(bgr.shape[:2], dtype=np.uint8)
        mean_val = float(bgr.mean())
        if mean_val < 95 and abs(mean_val - 90.0) < 2.0:
            # p_depth panel -> tiny foreground (< 8%) => depth_only
            m[10:20, 10:20] = 255
        else:
            # p_fg panel -> ~18% foreground + intentionally overlaps speech bubble region
            m[180:360, 90:210] = 255
            m[75:110, 120:180] = 255
        return m

    def _fake_lama_inpaint(sess, bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
        seen_lama_masks.append(mask.copy())
        out = bgr.copy()
        out[mask > 0] = (12, 34, 56)
        return out

    monkeypatch.setattr("manhwa_recap.onnx_layers._load_session", _fake_load)
    monkeypatch.setattr("manhwa_recap.onnx_layers._unload_session", _fake_unload)
    monkeypatch.setattr("manhwa_recap.onnx_layers._infer_depth", _fake_depth)
    monkeypatch.setattr("manhwa_recap.onnx_layers._infer_seg", _fake_seg)
    monkeypatch.setattr("manhwa_recap.onnx_layers._run_lama_crop", _fake_lama_inpaint)

    cache_dir = tmp_path / "cache"
    results = prepare_chapter_layers(manifest, cache_dir, fast_inpaint=False, hq_seg=False, device="cpu")

    # Strictly sequential: max 1 active session at any moment
    assert max_concurrent == 1
    assert lifecycle == [
        "load:depth_anything_v2_small_q.onnx",
        "unload:depth_anything_v2_small_q.onnx",
        "load:isnetis.onnx",
        "unload:isnetis.onnx",
        "load:lama_fp32.onnx",
        "unload:lama_fp32.onnx",
    ]

    assert results["001_01"]["kind"] == "fg_bg"
    assert results["001_02"]["kind"] == "depth_only"
    assert results["001_03"]["kind"] == "card"
    assert results["001_03"]["depth_path"] is None

    # Inverted depth must have been flipped so foreground mean > background mean
    depth_fg = cv2.imread(results["001_01"]["depth_path"], cv2.IMREAD_GRAYSCALE)
    fg_mask = cv2.imread(results["001_01"]["fg_mask_path"], cv2.IMREAD_GRAYSCALE)
    assert float(depth_fg[fg_mask > 127].mean()) > float(depth_fg[fg_mask <= 127].mean())
    assert results["001_01"]["depth_flipped"] is True

    # Bubble mask must protect speech bubble and exclude it from LaMa inpainting
    orig_fg = cv2.imread(str(p_fg), cv2.IMREAD_COLOR)
    bg_fg = cv2.imread(results["001_01"]["bg_path"], cv2.IMREAD_COLOR)
    bubble = cv2.imread(results["001_01"]["bubble_mask_path"], cv2.IMREAD_GRAYSCALE)
    assert bubble[90, 150] == 255
    assert len(seen_lama_masks) == 1
    # LaMa runs on a padded crop smaller than the full panel
    assert seen_lama_masks[0].shape[0] < orig_fg.shape[0]
    # Bubble pixels must remain byte-identical (never overwritten by LaMa)
    assert np.array_equal(bg_fg[bubble > 0], orig_fg[bubble > 0])
    # Non-bubble foreground subject pixels were inpainted by LaMa
    assert tuple(bg_fg[260, 150]) == (12, 34, 56)

    # Background PNG exists for fg_bg and is None for depth_only
    assert results["001_01"]["bg_path"] is not None
    assert Path(results["001_01"]["bg_path"]).exists()
    assert results["001_02"]["bg_path"] is None

    # Second run reuses disk cache without loading any ONNX session
    lifecycle.clear()
    cached = prepare_chapter_layers(manifest, cache_dir, fast_inpaint=False, hq_seg=False, device="cpu")
    assert lifecycle == []
    assert cached["001_01"]["kind"] == "fg_bg"
    assert cached["001_02"]["kind"] == "depth_only"
    assert cached["001_03"]["kind"] == "card"


def test_prepare_chapter_layers_fast_inpaint_skips_lama(tmp_path: Path, monkeypatch):
    p_fg = tmp_path / "p_fg.png"
    _draw_panel_with_bubble_and_subject(p_fg)

    manifest = PanelManifest(
        chapter_id="ch02",
        panels=[PanelInfo(id="001_01", path=str(p_fg), width=300, height=400, content_hash="h_fast")],
    )
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    monkeypatch.setattr("manhwa_recap.onnx_layers.MODELS_DIR", models_dir)
    for name in ("depth_anything_v2_small_q.onnx", "isnetis.onnx"):
        (models_dir / name).write_bytes(b"stub")

    loaded: list[str] = []

    class _FakeSess:
        def __init__(self, tag: str):
            self.tag = tag

    monkeypatch.setattr(
        "manhwa_recap.onnx_layers._load_session",
        lambda path, providers: (loaded.append(path.name) or _FakeSess(path.name)),
    )
    monkeypatch.setattr("manhwa_recap.onnx_layers._unload_session", lambda sess: None)
    monkeypatch.setattr(
        "manhwa_recap.onnx_layers._infer_depth",
        lambda sess, bgr: np.full(bgr.shape[:2], 128, dtype=np.uint8),
    )

    def _fake_seg(sess, bgr: np.ndarray, size: int = 1024) -> np.ndarray:
        m = np.zeros(bgr.shape[:2], dtype=np.uint8)
        m[180:360, 90:210] = 255
        return m

    monkeypatch.setattr("manhwa_recap.onnx_layers._infer_seg", _fake_seg)

    results = prepare_chapter_layers(manifest, tmp_path / "cache", fast_inpaint=True, device="cpu")
    assert "lama_fp32.onnx" not in loaded
    assert results["001_01"]["kind"] == "fg_bg"
    assert results["001_01"]["bg_path"] is not None
    assert Path(results["001_01"]["bg_path"]).exists()


def test_mask_normalization_handles_undershoot_255_and_logits():
    # Tiny float32 undershoot (-1e-7) must stay ~0.0, NOT jump to sigmoid(0) = 0.5
    undershoot = np.array([[-1e-7, 0.0], [0.5, 1.00001]], dtype=np.float32)
    norm_u = _normalize_mask_prob(undershoot)
    assert float(norm_u[0, 0]) == 0.0
    assert float(norm_u[0, 1]) == 0.0
    assert abs(float(norm_u[1, 0]) - 0.5) < 1e-6
    assert float(norm_u[1, 1]) == 1.0

    # Float32 [0, 255] mask must scale linearly by /255, NOT sigmoid
    range_255 = np.array([[0.0, 63.75], [127.5, 255.0]], dtype=np.float32)
    norm_255 = _normalize_mask_prob(range_255)
    assert np.allclose(norm_255, np.array([[0.0, 0.25], [0.5, 1.0]], dtype=np.float32), atol=1e-4)

    # Real negative logit range (min < -0.05) applies sigmoid
    logits = np.array([[-4.0, 0.0], [4.0, 10.0]], dtype=np.float32)
    norm_log = _normalize_mask_prob(logits)
    assert float(norm_log[0, 0]) < 0.05
    assert abs(float(norm_log[0, 1]) - 0.5) < 1e-5
    assert float(norm_log[1, 0]) > 0.95


def test_bubble_and_seg_handle_float32_undershoot_and_255_outputs():
    img = np.full((120, 100, 3), (40, 40, 50), dtype=np.uint8)

    class _FakeInput:
        name = "input"
        shape = [1, 3, 64, 64]

    class _UndershootSegSess:
        def get_inputs(self):
            return [_FakeInput()]

        def run(self, outputs, feeds):
            out = np.full((1, 1, 64, 64), -1e-7, dtype=np.float32)
            out[0, 0, 20:40, 20:40] = 0.95
            return [out]

    class _Range255SegSess:
        def get_inputs(self):
            return [_FakeInput()]

        def run(self, outputs, feeds):
            out = np.zeros((1, 1, 64, 64), dtype=np.float32)
            out[0, 0, 20:40, 20:40] = 255.0
            return [out]

    b_under = detect_bubble_mask(img, onnx_session=_UndershootSegSess())
    assert b_under[5, 5] == 0
    assert b_under[55, 45] == 255

    s_under = _infer_seg(_UndershootSegSess(), img, size=64)
    assert s_under[5, 5] == 0
    assert s_under[55, 45] >= 240

    s_255 = _infer_seg(_Range255SegSess(), img, size=64)
    assert s_255[5, 5] == 0
    assert s_255[55, 45] == 255


def test_prepare_chapter_layers_gc_collects_cyclic_session_before_next_load(tmp_path: Path, monkeypatch):
    import weakref

    p1 = tmp_path / "p1.png"
    _draw_panel_with_bubble_and_subject(p1)
    manifest = PanelManifest(
        chapter_id="ch_gc",
        panels=[PanelInfo(id="001_01", path=str(p1), width=300, height=400, content_hash="h_gc")],
    )
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    monkeypatch.setattr("manhwa_recap.onnx_layers.MODELS_DIR", models_dir)
    for name in ("depth_anything_v2_small_q.onnx", "isnetis.onnx", "lama_fp32.onnx"):
        (models_dir / name).write_bytes(b"stub")

    refs: list[tuple[str, weakref.ReferenceType]] = []

    class _CyclicSess:
        def __init__(self, tag: str):
            self.tag = tag
            self._cycle = self  # forces GC (not just refcount) to reclaim

    def _fake_load(path: Path, providers: list[str]):
        # Every previously created session must already be reclaimed before loading next
        for prev_tag, prev_ref in refs:
            assert prev_ref() is None, f"Session {prev_tag} was still alive when loading {path.name}"
        sess = _CyclicSess(path.name)
        refs.append((path.name, weakref.ref(sess)))
        return sess

    monkeypatch.setattr("manhwa_recap.onnx_layers._load_session", _fake_load)
    monkeypatch.setattr(
        "manhwa_recap.onnx_layers._infer_depth",
        lambda sess, bgr: np.full(bgr.shape[:2], 128, dtype=np.uint8),
    )

    def _fake_seg(sess, bgr: np.ndarray, size: int = 1024) -> np.ndarray:
        m = np.zeros(bgr.shape[:2], dtype=np.uint8)
        m[180:360, 90:210] = 255
        return m

    monkeypatch.setattr("manhwa_recap.onnx_layers._infer_seg", _fake_seg)
    monkeypatch.setattr(
        "manhwa_recap.onnx_layers._run_lama_crop",
        lambda sess, bgr, mask: bgr.copy(),
    )

    prepare_chapter_layers(manifest, tmp_path / "cache", fast_inpaint=False, device="cpu")
    assert len(refs) == 3
    for tag, ref in refs:
        assert ref() is None, f"Session {tag} leaked after prepare_chapter_layers returned"


def test_prepare_chapter_layers_deduplicates_duplicate_content_hash(tmp_path: Path, monkeypatch):
    import json

    p1 = tmp_path / "p1.png"
    p2 = tmp_path / "p2.png"
    _draw_panel_with_bubble_and_subject(p1)
    _draw_panel_with_bubble_and_subject(p2)
    manifest = PanelManifest(
        chapter_id="ch_dup",
        panels=[
            PanelInfo(id="001_01", path=str(p1), width=300, height=400, content_hash="dup_hash"),
            PanelInfo(id="001_02", path=str(p2), width=300, height=400, content_hash="dup_hash"),
            PanelInfo(id="001_03", path=str(p1), width=300, height=400, is_card=True, content_hash="dup_hash"),
        ],
    )
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    monkeypatch.setattr("manhwa_recap.onnx_layers.MODELS_DIR", models_dir)
    for name in ("depth_anything_v2_small_q.onnx", "isnetis.onnx"):
        (models_dir / name).write_bytes(b"stub")

    calls = {"depth": 0, "seg": 0}

    class _FakeSess:
        pass

    monkeypatch.setattr("manhwa_recap.onnx_layers._load_session", lambda path, providers: _FakeSess())

    def _fake_depth(sess, bgr: np.ndarray) -> np.ndarray:
        calls["depth"] += 1
        return np.full(bgr.shape[:2], 128, dtype=np.uint8)

    def _fake_seg(sess, bgr: np.ndarray, size: int = 1024) -> np.ndarray:
        calls["seg"] += 1
        m = np.zeros(bgr.shape[:2], dtype=np.uint8)
        m[180:360, 90:210] = 255
        return m

    monkeypatch.setattr("manhwa_recap.onnx_layers._infer_depth", _fake_depth)
    monkeypatch.setattr("manhwa_recap.onnx_layers._infer_seg", _fake_seg)

    cache_dir = tmp_path / "cache"
    results = prepare_chapter_layers(manifest, cache_dir, fast_inpaint=True, device="cpu")
    assert calls["depth"] == 1
    assert calls["seg"] == 1
    assert results["001_01"]["kind"] == "fg_bg"
    assert results["001_02"]["kind"] == "fg_bg"
    assert results["001_03"]["kind"] == "card"
    assert results["001_01"]["depth_path"] == results["001_02"]["depth_path"]
    assert results["001_01"]["panel_path"] == str(p1)
    assert results["001_02"]["panel_path"] == str(p2)
    meta = json.loads((cache_dir / "dup_hash" / "meta.json").read_text(encoding="utf-8"))
    assert meta["kind"] == "fg_bg"
