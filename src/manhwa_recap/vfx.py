"""Mood VFX overlays and WCAG 2.3.1-safe impact flash cooldown guard."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

MAX_FLASH_DURATION_S: float = 0.11


@dataclass
class ImpactCooldown:
    """Enforces WCAG 2.3.1 flash pacing: <= 110ms per flash, >= cooldown_s apart."""

    cooldown_s: float = 10.0
    _last_flash_t: float | None = field(default=None, init=False, repr=False)

    def can_flash(self, time_s: float) -> bool:
        """Return True if a new impact flash is permitted at ``time_s``."""
        if self._last_flash_t is None:
            return True
        return (float(time_s) - self._last_flash_t) >= self.cooldown_s

    def record_flash(self, time_s: float) -> None:
        """Record that an impact flash fired at ``time_s``."""
        self._last_flash_t = float(time_s)

    def flash_envelope(self, local_t: float, global_t: float) -> float:
        """Return ``[0.0, 1.0]`` flash intensity obeying duration and cooldown limits."""
        g_t = float(global_t)
        l_t = float(local_t)
        if l_t < 0.0 or l_t > MAX_FLASH_DURATION_S:
            return 0.0

        # Continue an already-started flash within its single <=110ms window.
        if self._last_flash_t is not None:
            elapsed = g_t - self._last_flash_t
            if 0.0 <= elapsed <= MAX_FLASH_DURATION_S:
                return max(0.0, 1.0 - elapsed / MAX_FLASH_DURATION_S)
            if not self.can_flash(g_t):
                return 0.0

        self.record_flash(g_t)
        return max(0.0, 1.0 - l_t / MAX_FLASH_DURATION_S)


_GRID_CACHE: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
_PARTICLE_CACHE: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}


def _get_grids(h: int, w: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    key = (h, w)
    cached = _GRID_CACHE.get(key)
    if cached is not None:
        return cached
    if len(_GRID_CACHE) >= 4:
        _GRID_CACHE.clear()
    ys = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    r = np.sqrt(xs * xs + ys * ys).astype(np.float32)
    theta = np.arctan2(ys, xs).astype(np.float32)
    # Broadcast full grids only once per resolution.
    y_norm = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    entry = (y_norm, r, theta, xs + 0.0 * ys)
    _GRID_CACHE[key] = entry
    return entry


def _get_particles(kind: str, count: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    key = f"{kind}:{count}:{seed}"
    cached = _PARTICLE_CACHE.get(key)
    if cached is not None:
        return cached
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(0.0, 1.0, size=count).astype(np.float32)
    y0 = rng.uniform(0.0, 1.0, size=count).astype(np.float32)
    speed = rng.uniform(0.06, 0.22, size=count).astype(np.float32)
    phase = rng.uniform(0.0, 2.0 * np.pi, size=count).astype(np.float32)
    entry = (x0, y0, speed, phase)
    _PARTICLE_CACHE[key] = entry
    return entry


def _draw_particles(
    out: np.ndarray,
    kind: str,
    color_rgb: tuple[int, int, int],
    global_t: float,
    count: int = 38,
    rise: bool = False,
) -> None:
    h, w = out.shape[:2]
    seed = sum(ord(c) for c in kind) * 97 + count
    x0, y0, speed, phase = _get_particles(kind, count, seed)
    overlay = np.zeros_like(out, dtype=np.uint8)
    radius_base = max(1, int(round(min(h, w) / 260.0)))

    for i in range(count):
        drift_x = 0.025 * np.sin(global_t * (0.7 + speed[i] * 2.0) + phase[i])
        px = int(((x0[i] + drift_x) % 1.0) * (w - 1))
        if rise:
            py = int(((y0[i] - global_t * speed[i] * 1.4) % 1.0) * (h - 1))
        else:
            py = int(((y0[i] + global_t * speed[i] * 0.45) % 1.0) * (h - 1))
        rad = radius_base + (i % 2)
        twinkle = 0.45 + 0.55 * (0.5 + 0.5 * np.sin(global_t * 2.8 + phase[i]))
        col = tuple(int(c * twinkle) for c in color_rgb)
        cv2.circle(overlay, (px, py), rad, col, -1, lineType=cv2.LINE_AA)

    cv2.add(out, overlay, dst=out)


def _apply_speed_lines(out: np.ndarray, global_t: float, strength: float = 0.32) -> np.ndarray:
    h, w = out.shape[:2]
    _, r, theta, _ = _get_grids(h, w)
    # Sharp radial anime speed lines concentrated toward outer frame perimeter.
    ang = np.sin(theta * 34.0 + global_t * 14.0) * 0.5 + 0.5
    ang2 = np.sin(theta * 19.0 - global_t * 9.0) * 0.5 + 0.5
    spokes = np.clip((ang * ang2 - 0.58) / 0.42, 0.0, 1.0)
    radial_mask = np.clip((r - 0.38) / 0.62, 0.0, 1.0) ** 1.6
    line_alpha = (spokes * radial_mask * strength)[..., None]

    f = out.astype(np.float32)
    f = f + (255.0 - f) * line_alpha
    return np.clip(f, 0, 255).astype(np.uint8)


def apply_vfx(
    frame: np.ndarray,
    vfx_name: str,
    local_t: float,
    global_t: float,
    u: float,
    impact_guard: ImpactCooldown | None = None,
) -> np.ndarray:
    """Apply mood VFX to an RGB24 ``(H, W, 3)`` uint8 frame without mosaic blur."""
    name = (vfx_name or "none").strip().lower()
    if name == "none":
        return frame

    out = frame.copy()
    h, w = out.shape[:2]
    y_norm, r, _, x_norm = _get_grids(h, w)

    if name == "mist":
        # Smooth drifting fog ribbons heavier near the lower half.
        wave_x = np.linspace(0.0, 2.0 * np.pi, w, dtype=np.float32)[None, :]
        wave_y = np.linspace(0.0, 2.0 * np.pi, h, dtype=np.float32)[:, None]
        fog = (
            0.55
            + 0.25 * np.sin(wave_x * 1.4 + global_t * 0.55)
            + 0.20 * np.cos(wave_y * 1.8 - global_t * 0.35 + wave_x * 0.6)
        )
        vert = np.clip((y_norm - 0.20) / 0.80, 0.0, 1.0) ** 1.3
        alpha = np.clip(fog * vert * 0.28, 0.0, 0.36)[..., None]
        tint = np.array([198.0, 208.0, 224.0], dtype=np.float32)
        f = out.astype(np.float32) * (1.0 - alpha) + tint * alpha
        return np.clip(f, 0, 255).astype(np.uint8)

    if name == "warm_dust":
        _draw_particles(out, "warm_dust", (245, 196, 130), global_t, count=36, rise=False)
        return out

    if name == "gold_dust":
        _draw_particles(out, "gold_dust", (255, 222, 112), global_t, count=46, rise=True)
        return out

    if name == "dark_embers":
        # Subtle warm dark-red base glow + rising ember sparks.
        glow = np.clip((y_norm - 0.45) / 0.55, 0.0, 1.0) ** 1.8 * 0.22
        f = out.astype(np.float32)
        f[..., 0] = np.clip(f[..., 0] + glow * 115.0, 0, 255)
        f[..., 1] = np.clip(f[..., 1] + glow * 26.0, 0, 255)
        f[..., 2] = np.clip(f[..., 2] * (1.0 - glow * 0.35), 0, 255)
        out = f.astype(np.uint8)
        _draw_particles(out, "dark_embers", (255, 110, 38), global_t, count=42, rise=True)
        return out

    if name == "crimson_eye":
        pulse = 0.55 + 0.45 * float(np.sin(global_t * 3.2))
        edge = np.clip((r - 0.30) / 0.85, 0.0, 1.0) ** 1.6 * (0.30 * pulse)
        f = out.astype(np.float32)
        f[..., 0] = f[..., 0] * (1.0 - edge) + 215.0 * edge
        f[..., 1] = f[..., 1] * (1.0 - edge * 0.72)
        f[..., 2] = f[..., 2] * (1.0 - edge * 0.65)
        return np.clip(f, 0, 255).astype(np.uint8)

    if name == "action":
        return _apply_speed_lines(out, global_t, strength=0.34)

    if name == "action_flash":
        out = _apply_speed_lines(out, global_t, strength=0.38)
        if impact_guard is not None:
            env = impact_guard.flash_envelope(local_t=local_t, global_t=global_t)
            if env > 0.0:
                flash_strength = env * 0.55
                f = out.astype(np.float32)
                f = f + (255.0 - f) * flash_strength
                out = np.clip(f, 0, 255).astype(np.uint8)
        return out

    if name == "ink":
        # Sumi-e dark ink corner vignette + subtle diagonal brush streak texture.
        vign = np.clip((r - 0.45) / 0.85, 0.0, 1.0) ** 1.5 * 0.42
        streak = (np.sin((x_norm * 14.0 + y_norm * 22.0) + u * 2.0) * 0.5 + 0.5) * 0.06
        dark = np.clip(vign + streak * vign, 0.0, 0.52)[..., None]
        f = out.astype(np.float32) * (1.0 - dark)
        return np.clip(f, 0, 255).astype(np.uint8)

    return out
