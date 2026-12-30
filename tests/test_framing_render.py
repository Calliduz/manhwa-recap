"""Tests for zero-mosaic 9:16 framing, WCAG VFX, ModernGL renderer, and CPU fallback."""

from __future__ import annotations

import numpy as np
import pytest

from manhwa_recap.framing import (
    DEEP_INK_BGR,
    DEEP_INK_RGB,
    HAIRLINE_RGB,
    build_stacked_strip,
    capped_pan_travel,
    classify_framing,
    group_stacked_short_panels,
)
from manhwa_recap.models import TimelineSegment
from manhwa_recap.renderer_gl import _try_init_moderngl, create_renderer
from manhwa_recap.vfx import ImpactCooldown, apply_vfx


def _seg(beat_id: str, panel_id: str, width: int, height: int, is_card: bool = False) -> TimelineSegment:
    return TimelineSegment(
        beat_id=beat_id,
        panel_id=panel_id,
        start_frame=0,
        n_frames=48,
        width=width,
        height=height,
        is_card=is_card,
    )


def test_zero_mosaic_framing_thresholds():
    assert classify_framing(800, 1800) == "tall_pan"       # h/w = 2.25 >= 1.80
    assert classify_framing(800, 1440) == "tall_pan"       # h/w = 1.80 boundary
    assert classify_framing(800, 1200) == "near_fill"      # h/w = 1.50 in [1.38, 1.80)
    assert classify_framing(800, 1104) == "near_fill"      # h/w = 1.38 boundary
    assert classify_framing(800, 600) == "short_wide"      # h/w = 0.75 < 1.38
    assert classify_framing(800, 400, is_card=True) == "card"


def test_group_stacked_short_panels_same_beat_only():
    segs = [
        _seg("b01", "p01", 800, 500),   # short_wide b01
        _seg("b01", "p02", 800, 600),   # short_wide b01 -> stacks with p01
        _seg("b01", "p03", 800, 1800),  # tall_pan breaks run
        _seg("b01", "p04", 800, 500),   # short_wide b01 (alone)
        _seg("b02", "p05", 800, 500),   # short_wide b02 (different beat, does not stack with p04)
        _seg("b02", "p06", 800, 500),   # short_wide b02 -> stacks with p05
        _seg("b02", "p07", 800, 500, is_card=True),  # card never stacks
    ]
    groups = group_stacked_short_panels(segs)
    assert [[s.panel_id for s in g] for g in groups] == [
        ["p01", "p02"],
        ["p03"],
        ["p04"],
        ["p05", "p06"],
        ["p07"],
    ]
    assert group_stacked_short_panels([]) == []

    # Dynamic sub-cuts of the same short_wide panel must NOT stack together
    subcuts = [
        _seg("b01", "p01", 800, 500),
        _seg("b01", "p01", 800, 500),
        _seg("b01", "p02", 800, 500),
    ]
    assert [[s.panel_id for s in g] for g in group_stacked_short_panels(subcuts)] == [
        ["p01"],
        ["p01", "p02"],
    ]


def test_pan_speed_capped_at_380px_per_sec_at_1080w():
    y0, y1 = capped_pan_travel(panel_h=4000, view_h=1920, dur_s=2.0, out_w=1080)
    assert (y1 - y0) / 2.0 <= 380.5
    assert y0 >= 0.0 and y1 <= 4000 - 1920
    # Scaled proportionally at 720w (380 * 720 / 1080 = 253.33 px/s)
    y0_720, y1_720 = capped_pan_travel(panel_h=3000, view_h=1280, dur_s=2.0, out_w=720)
    assert (y1_720 - y0_720) / 2.0 <= (380.0 * 720.0 / 1080.0) + 0.5
    # Short panel with no travel returns (0.0, 0.0)
    assert capped_pan_travel(panel_h=1200, view_h=1920, dur_s=3.0, out_w=1080) == (0.0, 0.0)


def test_stacked_strip_uses_solid_deep_ink_gutter():
    a = np.full((300, 400, 3), 200, dtype=np.uint8)
    b = np.full((300, 400, 3), 180, dtype=np.uint8)
    st = build_stacked_strip([a, b], out_w=1080, gutter_px=18)
    assert st.shape[1] == 1080
    # Middle gutter row is crisp solid #09090d (BGR: 13, 9, 9)
    mid_y = int(round(300 * (1080 / 400))) + 9
    assert tuple(st[mid_y, 540]) == DEEP_INK_BGR == (13, 9, 9)
    assert st.dtype == np.uint8


def test_wcag_impact_flash_cooldown():
    guard = ImpactCooldown(cooldown_s=10.0)
    assert guard.can_flash(1.0) is True
    guard.record_flash(1.0)
    assert guard.can_flash(5.0) is False
    assert guard.can_flash(11.1) is True


def test_apply_vfx_all_modes_and_wcag_duration():
    base = np.full((320, 180, 3), 80, dtype=np.uint8)
    guard = ImpactCooldown(cooldown_s=10.0)

    # none returns unmodified pixel values
    out_none = apply_vfx(base, "none", local_t=0.5, global_t=0.5, u=0.5, impact_guard=guard)
    assert np.array_equal(out_none, base)

    for name in ("mist", "warm_dust", "gold_dust", "dark_embers", "crimson_eye", "action", "ink"):
        out = apply_vfx(base, name, local_t=0.4, global_t=2.0, u=0.5, impact_guard=guard)
        assert out.shape == base.shape and out.dtype == np.uint8
        assert not np.array_equal(out, base), f"VFX {name} should modify frame"

    # action_flash triggers brief flash <= 110ms then enforces 10s cooldown
    f_start = apply_vfx(base, "action_flash", local_t=0.01, global_t=1.0, u=0.01, impact_guard=guard)
    f_mid = apply_vfx(base, "action_flash", local_t=0.05, global_t=1.04, u=0.05, impact_guard=guard)
    f_after = apply_vfx(base, "action_flash", local_t=0.25, global_t=1.24, u=0.25, impact_guard=guard)
    f_blocked = apply_vfx(base, "action_flash", local_t=0.01, global_t=5.0, u=0.01, impact_guard=guard)
    assert f_start.mean() > base.mean() + 10.0
    assert f_mid.mean() > base.mean() + 5.0
    # After 110ms, flash has ended (only speed lines remain, much dimmer than peak flash)
    assert f_start.mean() > f_after.mean() + 10.0
    # During cooldown at t=5.0, no flash fires even with local_t=0.01
    assert f_blocked.mean() < f_start.mean() - 10.0
    assert guard.can_flash(5.0) is False
    assert guard.can_flash(11.1) is True


def test_renderer_auto_fallback_to_cpu(monkeypatch):
    monkeypatch.setattr("manhwa_recap.renderer_gl._try_init_moderngl", lambda *a, **k: None)
    r = create_renderer(360, 640, mode="recap", backend="auto")
    assert r.backend_name == "cpu"
    img = np.full((640, 360, 3), 100, dtype=np.uint8)
    out = r.render_panel_frame(img, framing="tall_pan", u=0.5, local_t=0.5, global_t=0.5)
    assert out.shape == (640, 360, 3) and out.dtype == np.uint8
    r.close()


def test_renderer_gl_explicit_raises_when_unavailable(monkeypatch):
    monkeypatch.setattr("manhwa_recap.renderer_gl._try_init_moderngl", lambda *a, **k: None)
    with pytest.raises(RuntimeError, match="ModernGL"):
        create_renderer(360, 640, mode="recap", backend="gl")


def test_renderer_auto_fallback_on_init_exception(monkeypatch):
    released = {"done": False}

    class _FakeCtx:
        def release(self):
            released["done"] = True

    monkeypatch.setattr("manhwa_recap.renderer_gl._try_init_moderngl", lambda *a, **k: _FakeCtx())
    monkeypatch.setattr(
        "manhwa_recap.renderer_gl.GLRenderer",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("shader compile failed")),
    )
    r = create_renderer(180, 320, mode="cinematic", backend="auto")
    assert r.backend_name == "cpu"
    assert released["done"] is True
    r.close()


def test_cpu_short_wide_deep_ink_and_hairline_no_mosaic():
    r = create_renderer(360, 640, mode="recap", backend="cpu")
    # Bright solid panel so we can verify letterbox bars stay solid #09090d (not blurred panel color!)
    img = np.full((240, 400, 3), (220, 40, 40), dtype=np.uint8)
    out = r.render_panel_frame(img, framing="short_wide", u=0.5, local_t=0.5, global_t=0.5)
    assert out.shape == (640, 360, 3)
    # Top letterbox area must be deep-ink dark (never bright red mosaic blur)
    assert tuple(out[20, 180]) == DEEP_INK_RGB or (out[20, 180, 0] < 20 and out[20, 180, 1] < 20 and out[20, 180, 2] < 20)
    # Panel center retains crisp red RGB
    assert out[320, 180, 0] > 180 and out[320, 180, 2] < 80
    # Hairline border exists just outside the panel edge
    col = out[:, 180, :]
    is_hairline = np.all(col == np.array(HAIRLINE_RGB, dtype=np.uint8), axis=1)
    assert np.any(is_hairline)
    r.close()


def test_cpu_near_fill_covers_full_frame_with_low_trim():
    r = create_renderer(360, 640, mode="recap", backend="cpu")
    # h/w = 1.50, bright green interior
    img = np.full((600, 400, 3), (30, 200, 60), dtype=np.uint8)
    # Paint distinctive left/right 12% margin strips blue so we can verify <= 12% trim per side
    margin = int(400 * 0.12)
    img[:, :margin] = (20, 60, 230)
    img[:, -margin:] = (20, 60, 230)
    out = r.render_panel_frame(img, framing="near_fill", camera="gentle_in", u=0.0, local_t=0.0, global_t=0.0)
    assert out.shape == (640, 360, 3)
    # Top and bottom edges must be filled with artwork (green), zero dark letterbox bars
    assert out[5, 180, 1] > 140
    assert out[634, 180, 1] > 140
    # Blue margins are still partially visible -> trimmed <= 12% per side
    assert out[320, 2, 2] > 140
    assert out[320, 357, 2] > 140
    r.close()


def test_cpu_input_is_bgr_conversion():
    r = create_renderer(180, 320, mode="recap", backend="cpu")
    # Pure red in BGR is (0, 0, 255)
    bgr = np.zeros((320, 180, 3), dtype=np.uint8)
    bgr[:, :] = (0, 0, 255)
    out = r.render_panel_frame(bgr, framing="tall_pan", u=0.5, input_is_bgr=True)
    # Output must be RGB24 so red channel dominates
    assert out[160, 90, 0] > 180 and out[160, 90, 2] < 40
    r.close()


def test_cpu_cinematic_bubble_mask_stays_unwarped():
    r = create_renderer(180, 320, mode="cinematic", backend="cpu")
    panel = np.full((320, 180, 3), (40, 60, 180), dtype=np.uint8)
    # Crisp bright speech bubble with black horizontal bar inside (mimicking text stroke)
    panel[100:180, 40:140] = (250, 250, 250)
    panel[138:142, 60:120] = (10, 10, 10)
    # Strong depth gradient so parallax shifts background/non-bubble pixels heavily
    depth = np.tile(np.linspace(0, 255, 180, dtype=np.uint8), (320, 1))
    bubble_mask = np.zeros((320, 180), dtype=np.uint8)
    bubble_mask[100:180, 40:140] = 255
    # Shifted inpainted bg makes any leak inside bubble obvious
    bg = np.full((320, 180, 3), (200, 30, 30), dtype=np.uint8)

    out = r.render_panel_frame(
        panel,
        framing="tall_pan",
        camera="drift_right",
        u=1.0,
        local_t=1.0,
        global_t=1.0,
        depth_map=depth,
        bg_inpaint=bg,
        bubble_mask=bubble_mask,
    )
    assert out.shape == (320, 180, 3)
    # Bubble interior stays crisp white (unwarped original), not shifted red bg
    assert out[120, 90, 0] > 210 and out[120, 90, 1] > 210 and out[120, 90, 2] > 210
    # Dark text stroke stays crisp dark
    assert out[140, 90, 0] < 50 and out[140, 90, 1] < 50 and out[140, 90, 2] < 50
    r.close()


def test_moderngl_renderer_smoke_if_available():
    ctx = _try_init_moderngl(180, 320)
    if ctx is None:
        pytest.skip("No headless OpenGL context available in this environment")
    ctx.release()

    for mode in ("recap", "cinematic"):
        r = create_renderer(180, 320, mode=mode, backend="gl")
        assert r.backend_name == "gl"
        panel = np.full((320, 180, 3), (50, 90, 200), dtype=np.uint8)
        # Distinct top band (green) vs bottom band (yellow) to verify upright GL orientation.
        panel[:40, :] = (20, 220, 40)
        panel[280:, :] = (230, 220, 30)
        panel[100:180, 40:140] = (250, 250, 250)
        panel[138:142, 60:120] = (10, 10, 10)
        depth = np.tile(np.linspace(0, 255, 180, dtype=np.uint8), (320, 1))
        bubble_mask = np.zeros((320, 180), dtype=np.uint8)
        bubble_mask[100:180, 40:140] = 255
        bg = np.full((320, 180, 3), (200, 30, 30), dtype=np.uint8)
        fg = np.zeros((320, 180, 4), dtype=np.uint8)
        fg[200:270, 60:120] = (30, 200, 80, 255)

        out = r.render_panel_frame(
            panel,
            framing="tall_pan",
            camera="drift_right",
            u=0.8,
            local_t=0.8,
            global_t=1.2,
            depth_map=depth if mode == "cinematic" else None,
            fg_rgba=fg if mode == "cinematic" else None,
            bg_inpaint=bg if mode == "cinematic" else None,
            bubble_mask=bubble_mask if mode == "cinematic" else None,
        )
        assert out.shape == (320, 180, 3) and out.dtype == np.uint8
        if mode == "recap":
            # Upright orientation: green top, yellow bottom.
            assert out[10, 90, 1] > 160 and out[10, 90, 0] < 80
            assert out[310, 90, 0] > 160 and out[310, 90, 1] > 160 and out[310, 90, 2] < 80
        else:
            # Bubble stays crisp white unwarped over shifted red bg
            assert out[120, 90, 0] > 200 and out[120, 90, 1] > 200 and out[120, 90, 2] > 200
            assert out[140, 90, 0] < 60
        r.close()


def test_moderngl_short_wide_odd_width_and_cpu_parity():
    ctx = _try_init_moderngl(180, 320)
    if ctx is None:
        pytest.skip("No headless OpenGL context available in this environment")
    ctx.release()

    # Non-multiple-of-4 panel width verifies GL_UNPACK_ALIGNMENT=1 and deep-ink letterbox parity.
    panel = np.full((151, 233, 3), (210, 60, 40), dtype=np.uint8)
    with create_renderer(180, 320, mode="recap", backend="gl") as r_gl, create_renderer(
        180, 320, mode="recap", backend="cpu"
    ) as r_cpu:
        out_gl = r_gl.render_panel_frame(panel, framing="short_wide", u=0.5)
        out_cpu = r_cpu.render_panel_frame(panel, framing="short_wide", u=0.5)
        assert out_gl.shape == out_cpu.shape == (320, 180, 3)
        # Letterbox rows match deep ink on both backends (allow 1-LSB float rounding diff).
        assert np.all(np.abs(out_gl[10, 90].astype(np.int16) - out_cpu[10, 90].astype(np.int16)) <= 1)
        assert np.all(out_gl[10, 90] <= np.array(DEEP_INK_RGB, dtype=np.uint8))
        assert float(np.abs(out_gl.astype(np.int16) - out_cpu.astype(np.int16)).mean()) < 4.0


def test_cpu_cinematic_parallax_clamps_edges_without_seam():
    # Uniform bright art + high foreground depth at borders under drift_right must stay bright at edges.
    panel = np.full((320, 180, 3), (180, 190, 200), dtype=np.uint8)
    depth = np.full((320, 180), 255, dtype=np.uint8)
    with create_renderer(180, 320, mode="cinematic", backend="cpu") as r:
        out = r.render_panel_frame(
            panel,
            framing="tall_pan",
            camera="drift_right",
            u=1.0,
            depth_map=depth,
        )
    # Left/right edge columns must contain clamped bright art, never a #09090d seam.
    assert out[160, 0, 0] > 120
    assert out[160, 179, 0] > 120


def test_cpu_cinematic_uses_bg_inpaint_without_depth_and_handles_hw1_masks():
    panel = np.full((320, 180, 3), (40, 60, 200), dtype=np.uint8)
    bg = np.full((320, 180, 3), (220, 40, 40), dtype=np.uint8)
    # (H, W, 1) bubble mask verifies single-channel 3D mask squeezing without cv2.error.
    bmask = np.zeros((320, 180, 1), dtype=np.uint8)
    bmask[100:160, 60:120, 0] = 255

    with create_renderer(180, 320, mode="cinematic", backend="cpu") as r:
        out = r.render_panel_frame(
            panel,
            framing="tall_pan",
            camera="gentle_in",
            u=0.0,
            depth_map=None,
            bg_inpaint=bg,
            bubble_mask=bmask,
        )
    # Outside bubble uses bg_inpaint (red), inside bubble preserves original panel (blue).
    assert out[40, 90, 0] > 160 and out[40, 90, 2] < 80
    assert out[130, 90, 2] > 140 and out[130, 90, 0] < 80


def test_short_wide_drift_keeps_hairline_border_visible():
    panel = np.full((240, 400, 3), (200, 180, 160), dtype=np.uint8)
    with create_renderer(360, 640, mode="recap", backend="cpu") as r:
        for cam in ("drift_left", "drift_right"):
            for u in (0.0, 1.0):
                out = r.render_panel_frame(panel, framing="short_wide", camera=cam, u=u)
                row = out[320, :, :]
                # Hairline pixels must remain visible on both left and right halves.
                left_half = np.all(row[:40, :] == np.array(HAIRLINE_RGB, dtype=np.uint8), axis=1)
                right_half = np.all(row[-40:, :] == np.array(HAIRLINE_RGB, dtype=np.uint8), axis=1)
                assert np.any(left_half), f"Missing left hairline for {cam} u={u}"
                assert np.any(right_half), f"Missing right hairline for {cam} u={u}"


def test_gl_renderer_caches_textures_across_same_panel_and_clears():
    ctx = _try_init_moderngl(180, 320)
    if ctx is None:
        pytest.skip("No headless OpenGL context available in this environment")
    ctx.release()

    panel1 = np.full((320, 180, 3), (40, 120, 210), dtype=np.uint8)
    panel2 = np.full((320, 180, 3), (210, 80, 40), dtype=np.uint8)

    with create_renderer(180, 320, mode="recap", backend="gl") as r_gl, create_renderer(
        180, 320, mode="recap", backend="cpu"
    ) as r_cpu:
        orig_make = r_gl._make_texture
        uploads = {"count": 0}

        def counting_make(arr, components):
            uploads["count"] += 1
            return orig_make(arr, components)

        r_gl._make_texture = counting_make

        for i in range(5):
            out_gl = r_gl.render_panel_frame(panel1, framing="tall_pan", u=i / 4.0)
        assert uploads["count"] == 1

        out_cpu = r_cpu.render_panel_frame(panel1, framing="tall_pan", u=1.0)
        assert float(np.abs(out_gl.astype(np.int16) - out_cpu.astype(np.int16)).mean()) < 4.0

        # Switching panel triggers a single new upload and releases the old texture
        r_gl.render_panel_frame(panel2, framing="tall_pan", u=0.0)
        assert uploads["count"] == 2
        r_gl.clear_cache()
        assert r_gl._tex_cache == {}


def test_estimate_subject_focus_saliency_and_fg_mask():
    from manhwa_recap.framing import estimate_subject_focus

    # Dark canvas with a detailed bright subject positioned clearly on the right half
    panel = np.full((400, 400, 3), 18, dtype=np.uint8)
    panel[100:260, 270:360] = (230, 210, 90)
    panel[130:220, 290:340] = (30, 40, 240)
    sx, sy = estimate_subject_focus(panel)
    assert sx > 0.56
    assert 0.18 <= sy <= 0.75

    # Foreground mask biases vertically toward upper half (face region)
    fg_mask = np.zeros((400, 400), dtype=np.uint8)
    fg_mask[40:320, 80:160] = 255
    mx, my = estimate_subject_focus(panel, fg_mask=fg_mask)
    assert mx < 0.40
    assert my < 0.42

    # Flat/blank panel falls back cleanly to neutral center
    assert estimate_subject_focus(np.full((200, 200, 3), 50, dtype=np.uint8)) == (0.5, 0.45)


def test_gl_cas_sharpening_enhances_edge_without_flat_hallucination():
    ctx = _try_init_moderngl(360, 640)
    if ctx is None:
        pytest.skip("No headless OpenGL context available in this environment")
    ctx.release()

    # Soft mid-contrast edge panel upscaled onto 360x640
    panel = np.full((200, 120, 3), 110, dtype=np.uint8)
    panel[:, 58:62] = 145
    panel[:, 62:] = 175

    with create_renderer(360, 640, mode="recap", backend="gl") as r_on, create_renderer(
        360, 640, mode="recap", backend="gl"
    ) as r_off:
        r_off.sharpen = False
        out_on = r_on.render_panel_frame(panel, framing="tall_pan", u=0.5)
        out_off = r_off.render_panel_frame(panel, framing="tall_pan", u=0.5)

    # Flat interior far from edge remains unchanged (no ringing/halos or noise gain)
    assert float(np.abs(out_on[320, 20].astype(np.int16) - out_off[320, 20].astype(np.int16)).max()) <= 1
    # Horizontal gradient energy near the edge is equal or sharper with CAS enabled
    grad_on = float(np.abs(np.diff(out_on[320, 150:210, 0].astype(np.float32))).max())
    grad_off = float(np.abs(np.diff(out_off[320, 150:210, 0].astype(np.float32))).max())
    assert grad_on >= grad_off


def test_try_init_moderngl_falls_back_to_egl(monkeypatch):
    import sys
    import types

    attempts: list[dict] = []

    class _FakeCtx:
        pass

    fake_ctx = _FakeCtx()

    def fake_create_standalone_context(**kwargs):
        attempts.append(dict(kwargs))
        if kwargs.get("backend") != "egl":
            raise RuntimeError("No X11 display")
        return fake_ctx

    fake_moderngl = types.ModuleType("moderngl")
    fake_moderngl.create_standalone_context = fake_create_standalone_context  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "moderngl", fake_moderngl)

    ctx = _try_init_moderngl(360, 640)
    assert ctx is fake_ctx
    assert attempts[0] == {"require": 330}
    assert attempts[1] == {}
    assert attempts[2] == {"require": 330, "backend": "egl"}


def test_try_init_moderngl_skips_software_llvmpipe_on_linux(monkeypatch):
    import sys
    import types

    attempts: list[dict] = []
    released: list[str] = []

    class _FakeCtx:
        def __init__(self, renderer: str):
            self.info = {"GL_RENDERER": renderer}

        def release(self):
            released.append(self.info["GL_RENDERER"])

    t4_ctx = _FakeCtx("Tesla T4/PCIe/SSE2")

    def fake_create_standalone_context(**kwargs):
        attempts.append(dict(kwargs))
        if kwargs.get("backend") == "egl" and kwargs.get("device_index") == 0:
            return _FakeCtx("llvmpipe (LLVM 20.1.2, 256 bits)")
        if kwargs.get("backend") == "egl" and kwargs.get("device_index") == 1:
            return t4_ctx
        raise RuntimeError("No display")

    fake_moderngl = types.ModuleType("moderngl")
    fake_moderngl.create_standalone_context = fake_create_standalone_context  # type: ignore[attr-defined]
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setitem(sys.modules, "moderngl", fake_moderngl)

    ctx = _try_init_moderngl(1080, 1920)
    assert ctx is t4_ctx
    assert attempts[0] == {"require": 330, "backend": "egl", "device_index": 0}
    assert attempts[1] == {"require": 330, "backend": "egl", "device_index": 1}
    assert released == ["llvmpipe (LLVM 20.1.2, 256 bits)"]

    # When only software llvmpipe is available, return None so auto picks CPURenderer
    def only_llvmpipe(**kwargs):
        return _FakeCtx("llvmpipe (LLVM 20.1.2, 256 bits)")

    fake_moderngl.create_standalone_context = only_llvmpipe  # type: ignore[attr-defined]
    released.clear()
    assert _try_init_moderngl(1080, 1920, allow_software=False) is None
    assert len(released) >= 1
    from manhwa_recap.renderer_cpu import CPURenderer

    assert isinstance(create_renderer(180, 320, mode="recap", backend="auto"), CPURenderer)


def test_gl_renderer_return_rgba_matches_rgb_and_allocates_fresh_buffers():
    ctx = _try_init_moderngl(180, 320)
    if ctx is None:
        pytest.skip("No headless OpenGL context available in this environment")
    ctx.release()

    panel = np.full((320, 180, 3), (45, 135, 220), dtype=np.uint8)
    with create_renderer(180, 320, mode="recap", backend="gl") as r_gl:
        out_rgb = r_gl.render_panel_frame(panel, framing="tall_pan", u=0.25, return_rgba=False)
        out_rgba_1 = r_gl.render_panel_frame(panel, framing="tall_pan", u=0.25, return_rgba=True)
        out_rgba_2 = r_gl.render_panel_frame(panel, framing="tall_pan", u=0.75, return_rgba=True)
        assert out_rgb.shape == (320, 180, 3) and out_rgb.dtype == np.uint8
        assert out_rgba_1.shape == (320, 180, 4) and out_rgba_1.dtype == np.uint8
        assert np.array_equal(out_rgba_1[:, :, :3], out_rgb)
        assert out_rgba_1 is not out_rgba_2
        assert out_rgba_1.flags.c_contiguous is True
