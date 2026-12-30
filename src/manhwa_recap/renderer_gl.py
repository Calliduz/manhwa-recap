"""Headless ModernGL 3.3 shader renderer with automatic OpenCV CPU fallback."""

from __future__ import annotations

from dataclasses import replace
import logging
import sys
from typing import Any

import numpy as np

from manhwa_recap.framing import (
    HAIRLINE_RGB,
    classify_framing,
    compute_frame_placement,
    edge_median_rgb,
)
from manhwa_recap.renderer_cpu import (
    CPURenderer,
    _ensure_gray_uint8,
    _ensure_rgb_uint8,
    _ensure_rgba_uint8,
)
from manhwa_recap.vfx import ImpactCooldown, apply_vfx

logger = logging.getLogger(__name__)

_VERT_SHADER = """
#version 330
in vec2 in_pos;
void main() {
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

_FRAG_RECAP = """
#version 330
uniform sampler2D u_panel;
uniform vec2 u_out_size;
uniform vec2 u_img_size;
uniform float u_scale;
uniform vec2 u_src_center;
uniform vec2 u_out_center;
uniform vec3 u_bg_color;
uniform vec3 u_hairline_color;
uniform int u_draw_hairline;
uniform float u_vignette;
uniform float u_sharpness;

out vec4 f_color;

vec3 sample_cas(sampler2D tex, vec2 uv, vec2 tex_size, float strength) {
    vec3 c = texture(tex, uv).rgb;
    if (strength <= 0.001) {
        return c;
    }
    vec2 step_uv = 1.0 / max(tex_size, vec2(1.0));
    vec3 n = texture(tex, clamp(uv + vec2(0.0, -step_uv.y), 0.0, 1.0)).rgb;
    vec3 s = texture(tex, clamp(uv + vec2(0.0,  step_uv.y), 0.0, 1.0)).rgb;
    vec3 w = texture(tex, clamp(uv + vec2(-step_uv.x, 0.0), 0.0, 1.0)).rgb;
    vec3 e = texture(tex, clamp(uv + vec2( step_uv.x, 0.0), 0.0, 1.0)).rgb;

    vec3 mn = min(c, min(min(n, s), min(w, e)));
    vec3 mx = max(c, max(max(n, s), max(w, e)));
    vec3 amp = sqrt(clamp(min(mn, 1.0 - mx) / max(mx, vec3(1e-4)), 0.0, 1.0));
    float peak = -1.0 / mix(8.0, 5.0, clamp(strength, 0.0, 1.0));
    vec3 weight = amp * peak;
    vec3 out_col = (c + (n + s + w + e) * weight) / max(1.0 + 4.0 * weight, vec3(1e-4));
    return clamp(out_col, 0.0, 1.0);
}

void main() {
    // fbo.read() returns gl_FragCoord.y=0.5 as row 0; upload puts row 0 at v=0.
    vec2 px = gl_FragCoord.xy;
    vec2 scaled = u_img_size * u_scale;
    vec2 uv = (px - u_out_center) / scaled + u_src_center;

    bool inside = (uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0);
    vec3 col = inside ? sample_cas(u_panel, uv, u_img_size, u_sharpness) : u_bg_color;

    vec2 n = (px / u_out_size) * 2.0 - 1.0;
    float r2 = dot(n, n);
    float vign = clamp(1.0 - u_vignette * clamp((r2 - 0.35) / 1.65, 0.0, 1.0), 0.55, 1.0);
    col *= vign;

    if (u_draw_hairline == 1) {
        vec2 rect_half = scaled * 0.5;
        vec2 rect_center = u_out_center + (vec2(0.5) - u_src_center) * scaled;
        vec2 bmin = rect_center - rect_half;
        vec2 bmax = rect_center + rect_half;
        bool in_outer = (px.x >= bmin.x - 1.0 && px.x <= bmax.x + 1.0 && px.y >= bmin.y - 1.0 && px.y <= bmax.y + 1.0);
        if (!inside && in_outer) {
            col = u_hairline_color;
        }
    }

    f_color = vec4(col, 1.0);
}
"""

_FRAG_CINEMATIC = """
#version 330
uniform sampler2D u_panel;
uniform sampler2D u_bg;
uniform sampler2D u_depth;
uniform sampler2D u_fg;
uniform sampler2D u_bubble_mask;

uniform vec2 u_out_size;
uniform vec2 u_img_size;
uniform float u_scale;
uniform vec2 u_src_center;
uniform vec2 u_out_center;
uniform vec3 u_bg_color;
uniform vec3 u_hairline_color;
uniform int u_draw_hairline;
uniform float u_vignette;
uniform float u_sharpness;
uniform vec2 u_parallax_norm;
uniform float u_global_t;

uniform int u_has_depth;
uniform int u_has_fg;
uniform int u_has_bubble;

out vec4 f_color;

vec3 sample_cas(sampler2D tex, vec2 uv, vec2 tex_size, float strength) {
    vec3 c = texture(tex, uv).rgb;
    if (strength <= 0.001) {
        return c;
    }
    vec2 step_uv = 1.0 / max(tex_size, vec2(1.0));
    vec3 n = texture(tex, clamp(uv + vec2(0.0, -step_uv.y), 0.0, 1.0)).rgb;
    vec3 s = texture(tex, clamp(uv + vec2(0.0,  step_uv.y), 0.0, 1.0)).rgb;
    vec3 w = texture(tex, clamp(uv + vec2(-step_uv.x, 0.0), 0.0, 1.0)).rgb;
    vec3 e = texture(tex, clamp(uv + vec2( step_uv.x, 0.0), 0.0, 1.0)).rgb;

    vec3 mn = min(c, min(min(n, s), min(w, e)));
    vec3 mx = max(c, max(max(n, s), max(w, e)));
    vec3 amp = sqrt(clamp(min(mn, 1.0 - mx) / max(mx, vec3(1e-4)), 0.0, 1.0));
    float peak = -1.0 / mix(8.0, 5.0, clamp(strength, 0.0, 1.0));
    vec3 weight = amp * peak;
    vec3 out_col = (c + (n + s + w + e) * weight) / max(1.0 + 4.0 * weight, vec3(1e-4));
    return clamp(out_col, 0.0, 1.0);
}

void main() {
    // fbo.read() returns gl_FragCoord.y=0.5 as row 0; upload puts row 0 at v=0.
    vec2 px = gl_FragCoord.xy;
    vec2 scaled = u_img_size * u_scale;
    vec2 base_uv = (px - u_out_center) / scaled + u_src_center;
    bool inside = (base_uv.x >= 0.0 && base_uv.x <= 1.0 && base_uv.y >= 0.0 && base_uv.y <= 1.0);

    vec3 col = u_bg_color;
    if (inside) {
        if (u_has_depth == 1) {
            // 4-tap iterative depth parallax occlusion
            vec2 uv = base_uv;
            for (int i = 0; i < 4; i++) {
                float d = texture(u_depth, clamp(uv, 0.0, 1.0)).r - 0.5;
                uv = base_uv - u_parallax_norm * d;
            }
            col = sample_cas(u_bg, clamp(uv, 0.0, 1.0), u_img_size, u_sharpness);
        } else {
            col = sample_cas(u_bg, base_uv, u_img_size, u_sharpness);
        }

        if (u_has_fg == 1) {
            float breath = 1.0 + 0.006 * sin(6.2831853 * 0.35 * u_global_t);
            vec2 fg_uv = (base_uv - 0.5) / breath + 0.5 - u_parallax_norm * 1.4;
            fg_uv.x += 0.0022 * sin(fg_uv.y * 26.0 + u_global_t * 2.6);
            if (fg_uv.x >= 0.0 && fg_uv.x <= 1.0 && fg_uv.y >= 0.0 && fg_uv.y <= 1.0) {
                vec4 fg = texture(u_fg, fg_uv);
                col = mix(col, fg.rgb, fg.a);
            }
        }
    }

    vec2 n = (px / u_out_size) * 2.0 - 1.0;
    float r2 = dot(n, n);
    float vign = clamp(1.0 - u_vignette * clamp((r2 - 0.35) / 1.65, 0.0, 1.0), 0.55, 1.0);
    col *= vign;

    // Flat speech-bubble protector: unwarped 2D overlay of original panel pixels.
    if (inside && u_has_bubble == 1) {
        float bm = texture(u_bubble_mask, base_uv).r;
        if (bm > 0.001) {
            vec3 orig = sample_cas(u_panel, base_uv, u_img_size, u_sharpness);
            col = mix(col, orig, bm);
        }
    }

    if (u_draw_hairline == 1) {
        vec2 rect_half = scaled * 0.5;
        vec2 rect_center = u_out_center + (vec2(0.5) - u_src_center) * scaled;
        vec2 bmin = rect_center - rect_half;
        vec2 bmax = rect_center + rect_half;
        bool in_outer = (px.x >= bmin.x - 1.0 && px.x <= bmax.x + 1.0 && px.y >= bmin.y - 1.0 && px.y <= bmax.y + 1.0);
        if (!inside && in_outer) {
            col = u_hairline_color;
        }
    }

    f_color = vec4(col, 1.0);
}
"""


_SOFTWARE_GL_MARKERS: tuple[str, ...] = (
    "llvmpipe",
    "softpipe",
    "swrast",
    "swiftshader",
    "microsoft basic render",
)


def _is_software_gl_renderer(ctx: Any) -> bool:
    """Return True when a ModernGL context is backed by a CPU software rasterizer."""
    info = getattr(ctx, "info", None)
    if not isinstance(info, dict):
        return False
    renderer = str(info.get("GL_RENDERER", "")).lower()
    return any(marker in renderer for marker in _SOFTWARE_GL_MARKERS)


def _try_init_moderngl(
    width: int,
    height: int,
    *,
    allow_software: bool = False,
) -> Any | None:
    """Attempt to initialize a headless ModernGL standalone OpenGL context."""
    _ = (width, height)
    try:
        import moderngl  # type: ignore[import-untyped]
    except Exception as exc:
        logger.debug("ModernGL import unavailable: %s", exc)
        return None

    if sys.platform.startswith("linux"):
        candidates: tuple[dict[str, Any], ...] = (
            {"require": 330, "backend": "egl", "device_index": 0},
            {"require": 330, "backend": "egl", "device_index": 1},
            {"require": 330, "backend": "egl"},
            {"backend": "egl", "device_index": 0},
            {"backend": "egl"},
            {"require": 330},
            {},
        )
    else:
        candidates = (
            {"require": 330},
            {},
            {"require": 330, "backend": "egl"},
            {"backend": "egl"},
        )

    software_fallback: Any | None = None
    for kwargs in candidates:
        try:
            ctx = moderngl.create_standalone_context(**kwargs)
        except Exception as exc:
            logger.debug("ModernGL context init failed with %s: %s", kwargs, exc)
            continue

        if _is_software_gl_renderer(ctx):
            info = getattr(ctx, "info", {})
            logger.debug(
                "Skipping software ModernGL renderer (%s) for %s",
                info.get("GL_RENDERER", "unknown") if isinstance(info, dict) else "unknown",
                kwargs,
            )
            if allow_software and software_fallback is None:
                software_fallback = ctx
            else:
                try:
                    ctx.release()
                except Exception:
                    pass
            continue

        if software_fallback is not None:
            try:
                software_fallback.release()
            except Exception:
                pass
        return ctx

    return software_fallback if allow_software else None


class GLRenderer:
    """Headless ModernGL renderer supporting fast recap and 2.5D cinematic shaders."""

    backend_name: str = "gl"

    def __init__(self, width: int, height: int, mode: str, ctx: Any, *, sharpen: bool = True) -> None:
        if width <= 0 or height <= 0:
            raise ValueError(f"Output dimensions must be positive, got ({width}, {height})")
        if mode not in ("recap", "cinematic"):
            raise ValueError(f"Unsupported render mode: {mode!r}")

        self.width = int(width)
        self.height = int(height)
        self.mode = mode
        self.sharpen = bool(sharpen)
        self._ctx = ctx
        self._closed = False

        verts = np.array([-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0], dtype=np.float32)
        self._vbo = ctx.buffer(verts.tobytes())
        frag_src = _FRAG_CINEMATIC if mode == "cinematic" else _FRAG_RECAP
        self._prog = ctx.program(vertex_shader=_VERT_SHADER, fragment_shader=frag_src)
        self._vao = ctx.simple_vertex_array(self._prog, self._vbo, "in_pos")
        self._fbo_tex = ctx.texture((self.width, self.height), components=4)
        self._fbo = ctx.framebuffer(color_attachments=[self._fbo_tex])
        self._read_buf = np.empty((self.height, self.width, 4), dtype=np.uint8)

        # 1x1 dummy textures bound to unused samplers in cinematic mode.
        self._dummy_rgba = self._make_texture(np.zeros((1, 1, 4), dtype=np.uint8), components=4)
        self._dummy_gray = self._make_texture(np.zeros((1, 1), dtype=np.uint8), components=1)
        # Single-slot per-layer cache: slot -> (source_arr, input_is_bgr, shape, gl_tex, card_bg_rgb)
        self._tex_cache: dict[
            str,
            tuple[np.ndarray, bool, tuple[int, ...], Any, tuple[int, int, int] | None],
        ] = {}

    def _release_slot(self, slot: str) -> None:
        cached = self._tex_cache.pop(slot, None)
        if cached is not None:
            try:
                cached[3].release()
            except Exception:
                pass

    def clear_cache(self) -> None:
        """Release all cached per-panel OpenGL textures."""
        for slot in list(self._tex_cache.keys()):
            self._release_slot(slot)

    def _get_cached_texture(
        self,
        slot: str,
        arr: np.ndarray,
        *,
        components: int,
        input_is_bgr: bool,
        compute_card_bg: bool = False,
    ) -> tuple[Any, int, int, tuple[int, int, int] | None]:
        cached = self._tex_cache.get(slot)
        if (
            cached is not None
            and cached[0] is arr
            and cached[1] == input_is_bgr
            and cached[2] == arr.shape
        ):
            tex = cached[3]
            card_bg = cached[4]
            if compute_card_bg and card_bg is None and components == 3:
                converted = _ensure_rgb_uint8(arr, input_is_bgr=input_is_bgr)
                card_bg = edge_median_rgb(converted)
                self._tex_cache[slot] = (arr, input_is_bgr, arr.shape, tex, card_bg)
            return tex, int(arr.shape[0]), int(arr.shape[1]), card_bg

        self._release_slot(slot)
        if components == 4:
            converted = _ensure_rgba_uint8(arr, input_is_bgr=input_is_bgr)
        elif components == 1:
            converted = _ensure_gray_uint8(arr)
        else:
            converted = _ensure_rgb_uint8(arr, input_is_bgr=input_is_bgr)

        card_bg = edge_median_rgb(converted) if (compute_card_bg and components == 3) else None
        tex = self._make_texture(converted, components=components)
        self._tex_cache[slot] = (arr, input_is_bgr, arr.shape, tex, card_bg)
        return tex, int(converted.shape[0]), int(converted.shape[1]), card_bg

    def _make_texture(self, arr: np.ndarray, components: int) -> Any:
        h, w = arr.shape[:2]
        tex = self._ctx.texture(
            (w, h),
            components=components,
            data=np.ascontiguousarray(arr).tobytes(),
            alignment=1,
        )
        tex.filter = (self._ctx.LINEAR, self._ctx.LINEAR)
        tex.repeat_x = False
        tex.repeat_y = False
        return tex

    def render_panel_frame(
        self,
        panel_img: np.ndarray,
        framing: str | None = None,
        camera: str = "gentle_in",
        u: float = 0.0,
        local_t: float = 0.0,
        global_t: float = 0.0,
        dur_s: float = 0.0,
        vfx: str = "none",
        depth_map: np.ndarray | None = None,
        fg_rgba: np.ndarray | None = None,
        bg_inpaint: np.ndarray | None = None,
        bubble_mask: np.ndarray | None = None,
        impact_guard: ImpactCooldown | None = None,
        is_card: bool = False,
        input_is_bgr: bool = False,
        subject_x: float = 0.5,
        subject_y: float = 0.45,
        return_rgba: bool = False,
    ) -> np.ndarray:
        """Render one RGB24 ``(height, width, 3)`` (or RGBA ``(height, width, 4)``) uint8 frame via ModernGL."""
        if self._closed:
            raise RuntimeError("GLRenderer is closed")

        raw_h, raw_w = panel_img.shape[:2]
        kind = classify_framing(raw_w, raw_h, is_card=is_card) if framing is None else framing
        panel_tex, img_h, img_w, card_bg_rgb = self._get_cached_texture(
            "panel",
            panel_img,
            components=3,
            input_is_bgr=input_is_bgr,
            compute_card_bg=(kind == "card"),
        )
        placement = compute_frame_placement(
            img_w=img_w,
            img_h=img_h,
            out_w=self.width,
            out_h=self.height,
            framing=kind,  # type: ignore[arg-type]
            camera=camera,
            u=u,
            dur_s=dur_s,
            img_rgb=None,
            subject_x=subject_x,
            subject_y=subject_y,
        )
        if kind == "card" and card_bg_rgb is not None:
            placement = replace(placement, bg_rgb=card_bg_rgb)

        panel_tex.use(location=0)

        prog = self._prog
        prog["u_panel"].value = 0
        prog["u_out_size"].value = (float(self.width), float(self.height))
        prog["u_img_size"].value = (float(img_w), float(img_h))
        prog["u_scale"].value = float(placement.scale)
        prog["u_src_center"].value = (float(placement.src_cx_norm), float(placement.src_cy_norm))
        prog["u_out_center"].value = (float(placement.out_cx), float(placement.out_cy))
        prog["u_bg_color"].value = tuple(c / 255.0 for c in placement.bg_rgb)
        prog["u_hairline_color"].value = tuple(c / 255.0 for c in HAIRLINE_RGB)
        prog["u_draw_hairline"].value = 1 if placement.draw_hairline else 0
        prog["u_vignette"].value = 0.14 if self.mode == "recap" else 0.22
        if not self.sharpen or placement.scale < 0.85:
            sharpness = 0.0
        elif placement.scale > 1.05:
            sharpness = min(0.65, 0.25 + (placement.scale - 1.0) * 0.65)
        else:
            sharpness = 0.18
        prog["u_sharpness"].value = float(sharpness)

        if self.mode == "cinematic":
            if bg_inpaint is not None:
                bg_tex, _, _, _ = self._get_cached_texture(
                    "bg",
                    bg_inpaint,
                    components=3,
                    input_is_bgr=input_is_bgr,
                )
            else:
                self._release_slot("bg")
                bg_tex = panel_tex
            bg_tex.use(location=1)
            prog["u_bg"].value = 1

            if depth_map is not None:
                d_tex, _, _, _ = self._get_cached_texture(
                    "depth",
                    depth_map,
                    components=1,
                    input_is_bgr=False,
                )
                d_tex.use(location=2)
                prog["u_has_depth"].value = 1
            else:
                self._release_slot("depth")
                self._dummy_gray.use(location=2)
                prog["u_has_depth"].value = 0
            prog["u_depth"].value = 2

            if fg_rgba is not None:
                fg_tex, _, _, _ = self._get_cached_texture(
                    "fg",
                    fg_rgba,
                    components=4,
                    input_is_bgr=input_is_bgr,
                )
                fg_tex.use(location=3)
                prog["u_has_fg"].value = 1
            else:
                self._release_slot("fg")
                self._dummy_rgba.use(location=3)
                prog["u_has_fg"].value = 0
            prog["u_fg"].value = 3

            if bubble_mask is not None:
                bm_tex, _, _, _ = self._get_cached_texture(
                    "bubble",
                    bubble_mask,
                    components=1,
                    input_is_bgr=False,
                )
                bm_tex.use(location=4)
                prog["u_has_bubble"].value = 1
            else:
                self._release_slot("bubble")
                self._dummy_gray.use(location=4)
                prog["u_has_bubble"].value = 0
            prog["u_bubble_mask"].value = 4

            px_norm = placement.parallax_px[0] / max(img_w * placement.scale, 1.0)
            py_norm = placement.parallax_px[1] / max(img_h * placement.scale, 1.0)
            prog["u_parallax_norm"].value = (float(px_norm), float(py_norm))
            prog["u_global_t"].value = float(global_t)

        self._fbo.use()
        self._ctx.viewport = (0, 0, self.width, self.height)
        self._vao.render(mode=self._ctx.TRIANGLE_STRIP)

        needs_vfx = bool(self.mode == "cinematic" and vfx and vfx != "none")
        if return_rgba and not needs_vfx:
            out_rgba = np.empty((self.height, self.width, 4), dtype=np.uint8)
            if hasattr(self._fbo, "read_into"):
                self._fbo.read_into(out_rgba, components=4, alignment=4)
            else:
                raw = self._fbo.read(components=4, alignment=4)
                out_rgba[:] = np.frombuffer(raw, dtype=np.uint8).reshape((self.height, self.width, 4))
            return out_rgba

        if hasattr(self._fbo, "read_into"):
            self._fbo.read_into(self._read_buf, components=4, alignment=4)
        else:
            raw = self._fbo.read(components=4, alignment=4)
            self._read_buf[:] = np.frombuffer(raw, dtype=np.uint8).reshape((self.height, self.width, 4))

        out = np.ascontiguousarray(self._read_buf[:, :, :3])
        if needs_vfx:
            out = apply_vfx(out, vfx, local_t=local_t, global_t=global_t, u=u, impact_guard=impact_guard)

        return np.ascontiguousarray(out)

    def close(self) -> None:
        """Release all OpenGL resources owned by this renderer."""
        if self._closed:
            return
        self._closed = True
        self.clear_cache()
        for obj in (
            self._dummy_rgba,
            self._dummy_gray,
            self._fbo,
            self._fbo_tex,
            self._vao,
            self._prog,
            self._vbo,
            self._ctx,
        ):
            try:
                obj.release()
            except Exception:
                pass

    def __enter__(self) -> "GLRenderer":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def create_renderer(
    width: int,
    height: int,
    mode: str = "recap",
    backend: str = "auto",
) -> GLRenderer | CPURenderer:
    """Create a ModernGL renderer, falling back transparently to CPU when ``backend='auto'``."""
    if backend not in ("auto", "gl", "cpu"):
        raise ValueError(f"Unsupported backend: {backend!r}")
    if mode not in ("recap", "cinematic"):
        raise ValueError(f"Unsupported render mode: {mode!r}")

    if backend == "cpu":
        return CPURenderer(width, height, mode=mode)

    ctx = _try_init_moderngl(width, height)
    if ctx is None:
        if backend == "gl":
            raise RuntimeError("ModernGL renderer could not initialize a headless OpenGL context")
        return CPURenderer(width, height, mode=mode)

    try:
        return GLRenderer(width, height, mode=mode, ctx=ctx)
    except Exception as exc:
        try:
            ctx.release()
        except Exception:
            pass
        if backend == "gl":
            raise RuntimeError(f"ModernGL renderer initialization failed: {exc}") from exc
        logger.warning("Falling back to CPU renderer after ModernGL error: %s", exc)
        return CPURenderer(width, height, mode=mode)
