"""OpenCV CPU renderer mirroring ModernGL recap and 2.5D cinematic shaders."""

from __future__ import annotations

import math

import cv2
import numpy as np

from manhwa_recap.framing import (
    HAIRLINE_RGB,
    FramePlacement,
    classify_framing,
    compute_frame_placement,
)
from manhwa_recap.vfx import ImpactCooldown, apply_vfx


def _ensure_rgb_uint8(img: np.ndarray, input_is_bgr: bool) -> np.ndarray:
    arr = np.asarray(img)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        code = cv2.COLOR_BGRA2RGB if input_is_bgr else cv2.COLOR_RGBA2RGB
        arr = cv2.cvtColor(arr, code)
    elif arr.ndim == 3 and arr.shape[2] == 3:
        if input_is_bgr:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    else:
        raise ValueError(f"Expected 2D or 3/4-channel image, got shape {arr.shape}")
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def _ensure_rgba_uint8(img: np.ndarray, input_is_bgr: bool) -> np.ndarray:
    arr = np.asarray(img)
    if arr.ndim != 3 or arr.shape[2] != 4:
        raise ValueError(f"Expected 4-channel cutout image, got shape {arr.shape}")
    if input_is_bgr:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2RGBA)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def _ensure_gray_uint8(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img)
    if arr.ndim == 3:
        if arr.shape[2] == 1:
            arr = arr[..., 0]
        elif arr.shape[2] == 3:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        elif arr.shape[2] == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2GRAY)
        else:
            raise ValueError(f"Expected grayscale or 1/3/4-channel image, got shape {arr.shape}")
    elif arr.ndim != 2:
        raise ValueError(f"Expected 2D or 3D image, got shape {arr.shape}")
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def _build_vignette(w: int, h: int, strength: float) -> np.ndarray:
    ys = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    r2 = xs * xs + ys * ys
    mask = np.clip(1.0 - strength * np.clip((r2 - 0.35) / 1.65, 0.0, 1.0), 0.55, 1.0)
    return mask[..., None].astype(np.float32)


def _draw_hairline_border(
    canvas: np.ndarray,
    placement: FramePlacement,
    img_w: int,
    img_h: int,
) -> None:
    if not placement.draw_hairline:
        return
    h, w = canvas.shape[:2]
    half_w = img_w * placement.scale * 0.5
    half_h = img_h * placement.scale * 0.5
    x0 = int(round(placement.out_cx + (0.5 - placement.src_cx_norm) * img_w * placement.scale - half_w)) - 1
    y0 = int(round(placement.out_cy + (0.5 - placement.src_cy_norm) * img_h * placement.scale - half_h)) - 1
    x1 = int(round(placement.out_cx + (0.5 - placement.src_cx_norm) * img_w * placement.scale + half_w))
    y1 = int(round(placement.out_cy + (0.5 - placement.src_cy_norm) * img_h * placement.scale + half_h))
    x0 = max(0, min(w - 1, x0))
    y0 = max(0, min(h - 1, y0))
    x1 = max(0, min(w - 1, x1))
    y1 = max(0, min(h - 1, y1))
    cv2.rectangle(canvas, (x0, y0), (x1, y1), HAIRLINE_RGB, thickness=1, lineType=cv2.LINE_4)


class CPURenderer:
    """OpenCV CPU fallback renderer implementing zero-mosaic recap and 2.5D cinematic modes."""

    backend_name: str = "cpu"

    def __init__(self, width: int, height: int, mode: str = "recap") -> None:
        if width <= 0 or height <= 0:
            raise ValueError(f"Output dimensions must be positive, got ({width}, {height})")
        if mode not in ("recap", "cinematic"):
            raise ValueError(f"Unsupported render mode: {mode!r}")
        self.width = int(width)
        self.height = int(height)
        self.mode = mode
        self._px_x = (np.arange(self.width, dtype=np.float32) + 0.5)[None, :]
        self._px_y = (np.arange(self.height, dtype=np.float32) + 0.5)[:, None]
        self._vignette = _build_vignette(self.width, self.height, 0.14 if mode == "recap" else 0.22)
        self._panel_cache: tuple[np.ndarray, bool, tuple[int, ...], np.ndarray] | None = None

    def clear_cache(self) -> None:
        """Release the cached RGB conversion for the active panel."""
        self._panel_cache = None

    def _get_cached_panel_rgb(self, panel_img: np.ndarray, input_is_bgr: bool) -> np.ndarray:
        cached = self._panel_cache
        if (
            cached is not None
            and cached[0] is panel_img
            and cached[1] == input_is_bgr
            and cached[2] == panel_img.shape
        ):
            return cached[3]
        rgb = _ensure_rgb_uint8(panel_img, input_is_bgr=input_is_bgr)
        self._panel_cache = (panel_img, input_is_bgr, panel_img.shape, rgb)
        return rgb

    def _compute_base_uv(
        self,
        img_w: int,
        img_h: int,
        placement: FramePlacement,
    ) -> tuple[np.ndarray, np.ndarray]:
        inv_sx = 1.0 / max(img_w * placement.scale, 1e-6)
        inv_sy = 1.0 / max(img_h * placement.scale, 1e-6)
        u = (self._px_x - placement.out_cx) * inv_sx + placement.src_cx_norm
        v = (self._px_y - placement.out_cy) * inv_sy + placement.src_cy_norm
        return np.broadcast_to(u, (self.height, self.width)), np.broadcast_to(v, (self.height, self.width))

    def _sample_rgb(self, img: np.ndarray, u: np.ndarray, v: np.ndarray, bg_rgb: tuple[int, int, int]) -> np.ndarray:
        h, w = img.shape[:2]
        map_x = (u * w - 0.5).astype(np.float32)
        map_y = (v * h - 0.5).astype(np.float32)
        return cv2.remap(
            img,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=bg_rgb,
        )

    def _sample_gray(self, img: np.ndarray, u: np.ndarray, v: np.ndarray, border: float = 0.0) -> np.ndarray:
        h, w = img.shape[:2]
        map_x = (u * w - 0.5).astype(np.float32)
        map_y = (v * h - 0.5).astype(np.float32)
        return cv2.remap(
            img,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=border,
        )

    def _parallax_4tap_uv(
        self,
        depth: np.ndarray,
        base_u: np.ndarray,
        base_v: np.ndarray,
        px_norm: float,
        py_norm: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        u = base_u.copy()
        v = base_v.copy()
        for _ in range(4):
            d = self._sample_gray(depth, np.clip(u, 0.0, 1.0), np.clip(v, 0.0, 1.0)).astype(np.float32) / 255.0
            centered = d - 0.5
            u = base_u - centered * px_norm
            v = base_v - centered * py_norm
        return u, v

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
    ) -> np.ndarray:
        """Render one RGB24 ``(height, width, 3)`` uint8 frame."""
        panel_rgb = self._get_cached_panel_rgb(panel_img, input_is_bgr=input_is_bgr)
        img_h, img_w = panel_rgb.shape[:2]

        kind = classify_framing(img_w, img_h, is_card=is_card) if framing is None else framing
        placement = compute_frame_placement(
            img_w=img_w,
            img_h=img_h,
            out_w=self.width,
            out_h=self.height,
            framing=kind,  # type: ignore[arg-type]
            camera=camera,
            u=u,
            dur_s=dur_s,
            img_rgb=panel_rgb if kind == "card" else None,
            subject_x=subject_x,
            subject_y=subject_y,
        )

        base_u, base_v = self._compute_base_uv(img_w, img_h, placement)
        inside_rect = (base_u >= 0.0) & (base_u <= 1.0) & (base_v >= 0.0) & (base_v <= 1.0)

        bg_src = (
            _ensure_rgb_uint8(bg_inpaint, input_is_bgr=input_is_bgr)
            if self.mode == "cinematic" and bg_inpaint is not None
            else panel_rgb
        )
        if self.mode == "cinematic" and depth_map is not None:
            depth_u8 = _ensure_gray_uint8(depth_map)
            px_norm = placement.parallax_px[0] / max(img_w * placement.scale, 1.0)
            py_norm = placement.parallax_px[1] / max(img_h * placement.scale, 1.0)
            wu, wv = self._parallax_4tap_uv(depth_u8, base_u, base_v, px_norm, py_norm)
            # Clamp parallax UVs like GLRenderer so full-bleed edges never show a dark seam.
            out = self._sample_rgb(bg_src, np.clip(wu, 0.0, 1.0), np.clip(wv, 0.0, 1.0), placement.bg_rgb)
            # Keep outside of rigid panel rect clean solid bg_rgb (never bleed edge parallax).
            if not np.all(inside_rect):
                out[~inside_rect] = placement.bg_rgb
        else:
            out = self._sample_rgb(bg_src, base_u, base_v, placement.bg_rgb)

        # Cinematic FG cutout breathing + localized edge wind-wave.
        if self.mode == "cinematic" and fg_rgba is not None:
            fg = _ensure_rgba_uint8(fg_rgba, input_is_bgr=input_is_bgr)
            breath = 1.0 + 0.006 * math.sin(2.0 * math.pi * 0.35 * global_t)
            fg_px_norm = (placement.parallax_px[0] * 1.4) / max(img_w * placement.scale, 1.0)
            fg_py_norm = (placement.parallax_px[1] * 1.4) / max(img_h * placement.scale, 1.0)
            fg_u = (base_u - 0.5) / breath + 0.5 - fg_px_norm
            fg_v = (base_v - 0.5) / breath + 0.5 - fg_py_norm
            wave = 0.0022 * np.sin(fg_v * 26.0 + global_t * 2.6)
            fg_u_w = fg_u + wave
            fh, fw = fg.shape[:2]
            fg_sampled = cv2.remap(
                fg,
                (fg_u_w * fw - 0.5).astype(np.float32),
                (fg_v * fh - 0.5).astype(np.float32),
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0, 0),
            )
            alpha = (fg_sampled[..., 3:4].astype(np.float32) / 255.0) * inside_rect[..., None]
            blended = out.astype(np.float32) * (1.0 - alpha) + fg_sampled[..., :3].astype(np.float32) * alpha
            out = np.clip(blended, 0, 255).astype(np.uint8)

        # Gentle vignette on art before unwarped bubble overlay and hairline border.
        out = np.clip(out.astype(np.float32) * self._vignette, 0, 255).astype(np.uint8)

        # Flat speech-bubble protector: unwarped 2D overlay of original panel pixels!
        if self.mode == "cinematic" and bubble_mask is not None:
            bmask = _ensure_gray_uint8(bubble_mask)
            b_sampled = self._sample_gray(bmask, base_u, base_v, border=0.0).astype(np.float32) / 255.0
            b_alpha = (b_sampled * inside_rect)[..., None]
            if np.any(b_alpha > 0.0):
                orig_2d = self._sample_rgb(panel_rgb, base_u, base_v, placement.bg_rgb)
                merged = out.astype(np.float32) * (1.0 - b_alpha) + orig_2d.astype(np.float32) * b_alpha
                out = np.clip(merged, 0, 255).astype(np.uint8)

        _draw_hairline_border(out, placement, img_w, img_h)

        if self.mode == "cinematic" and vfx and vfx != "none":
            out = apply_vfx(out, vfx, local_t=local_t, global_t=global_t, u=u, impact_guard=impact_guard)

        return np.ascontiguousarray(out)

    def close(self) -> None:
        """Release cached panel references."""
        self.clear_cache()
        return None

    def __enter__(self) -> "CPURenderer":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
