"""Punctuation-aware captions, display-word remapping, SRT export, and pill rendering."""

from __future__ import annotations

from bisect import bisect_right
from collections import OrderedDict
from pathlib import Path
import re

from typing import Literal

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from manhwa_recap.config import FONTS_DIR
from manhwa_recap.models import CaptionChunk, WordTiming

_HARD_PUNCT = frozenset({".", "!", "?", "—"})
_SOFT_PUNCT = frozenset({",", ";", ":"})
_CLOSING_WRAPPERS = "\"'”’)]}»"
_WORD_CHAR_RE = re.compile(r"[^\w]")

_FONT_CANDIDATES = (
    "Montserrat-ExtraBold.ttf",
    "Poppins-ExtraBold.ttf",
    "seguibl.ttf",
    "C:/Windows/Fonts/seguibl.ttf",
    "ariblk.ttf",
    "C:/Windows/Fonts/ariblk.ttf",
    "segoeuib.ttf",
    "C:/Windows/Fonts/segoeuib.ttf",
    "arialbd.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "DejaVuSans-Bold.ttf",
    "LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
)


def _ends_with_punct(text: str, punct_set: frozenset[str]) -> bool:
    """Return True if text ends with any punctuation in punct_set (ignoring closing quotes/brackets)."""
    stripped = text.strip().rstrip(_CLOSING_WRAPPERS)
    if not stripped:
        return False
    return stripped[-1] in punct_set


def remap_display_words(display_text: str, spoken_words: list[WordTiming]) -> list[WordTiming]:
    """Map display tokens onto spoken word timings, handling token count mismatches cleanly.

    When pronunciation overrides change the token count between the display script and
    the aligned spoken transcript, display tokens are distributed proportionally across
    the exact outer ``[start, end]`` span of ``spoken_words`` without drifting.
    """
    tokens = [tok for tok in display_text.split() if tok]
    if not tokens or not spoken_words:
        return []

    if len(tokens) == len(spoken_words):
        return [
            WordTiming(
                text=tok,
                start=float(w.start),
                end=max(float(w.start), float(w.end)),
            )
            for tok, w in zip(tokens, spoken_words)
        ]

    span_start = float(min(w.start for w in spoken_words))
    span_end = float(max(w.end for w in spoken_words))
    total_dur = max(0.0, span_end - span_start)

    if total_dur <= 0.0:
        return [WordTiming(text=tok, start=span_start, end=span_start) for tok in tokens]

    weights = [max(1, len(_WORD_CHAR_RE.sub("", tok))) for tok in tokens]
    total_weight = float(sum(weights))

    remapped: list[WordTiming] = []
    cum_weight = 0.0
    prev_end = span_start
    last_idx = len(tokens) - 1

    for idx, (tok, weight) in enumerate(zip(tokens, weights)):
        start = span_start if idx == 0 else prev_end
        cum_weight += weight
        if idx == last_idx:
            end = span_end
        else:
            end = span_start + total_dur * (cum_weight / total_weight)
            end = max(start, min(span_end, end))
        remapped.append(WordTiming(text=tok, start=start, end=end))
        prev_end = end

    return remapped


def _find_last_soft_break(buf: list[WordTiming]) -> int | None:
    for idx in range(len(buf) - 1, -1, -1):
        if _ends_with_punct(buf[idx].text, _SOFT_PUNCT):
            return idx
    return None


def _make_chunk(words: list[WordTiming]) -> CaptionChunk:
    return CaptionChunk(
        text=" ".join(w.text for w in words),
        start=float(words[0].start),
        end=max(float(words[0].start), float(words[-1].end)),
        words=list(words),
    )


def chunk_captions(
    words: list[WordTiming],
    max_words: int = 6,
    max_chars: int = 28,
) -> list[CaptionChunk]:
    """Group word timings into punctuation-aware caption chunks.

    Breaks immediately after sentence-ending punctuation (``.``, ``!``, ``?``, ``—``)
    and prefers breaking after clause punctuation (``,``, ``;``, ``:``) when adding
    another word would exceed ``max_words`` or ``max_chars``.
    """
    if not words:
        return []

    max_words = max(1, int(max_words))
    max_chars = max(1, int(max_chars))

    cleaned = [
        WordTiming(text=w.text.strip(), start=float(w.start), end=max(float(w.start), float(w.end)))
        for w in words
        if w.text and w.text.strip()
    ]
    if not cleaned:
        return []

    chunks: list[CaptionChunk] = []
    buf: list[WordTiming] = []
    buf_chars = 0

    def _recalc_chars(items: list[WordTiming]) -> int:
        if not items:
            return 0
        return sum(len(w.text) for w in items) + (len(items) - 1)

    for word in cleaned:
        word_len = len(word.text)
        projected_chars = word_len if not buf else buf_chars + 1 + word_len

        while buf and (len(buf) + 1 > max_words or projected_chars > max_chars):
            soft_idx = _find_last_soft_break(buf)
            if soft_idx is not None:
                chunks.append(_make_chunk(buf[: soft_idx + 1]))
                buf = buf[soft_idx + 1 :]
                buf_chars = _recalc_chars(buf)
                projected_chars = word_len if not buf else buf_chars + 1 + word_len
            else:
                chunks.append(_make_chunk(buf))
                buf = []
                buf_chars = 0
                projected_chars = word_len

        buf.append(word)
        buf_chars = projected_chars

        if _ends_with_punct(word.text, _HARD_PUNCT):
            chunks.append(_make_chunk(buf))
            buf = []
            buf_chars = 0

    if buf:
        chunks.append(_make_chunk(buf))

    return chunks


def _format_srt_timestamp(seconds: float) -> str:
    total_ms = max(0, int(round(float(seconds) * 1000.0)))
    ms = total_ms % 1000
    total_s = total_ms // 1000
    sec = total_s % 60
    total_m = total_s // 60
    minute = total_m % 60
    hour = total_m // 60
    return f"{hour:02d}:{minute:02d}:{sec:02d},{ms:03d}"


def write_srt(chunks: list[CaptionChunk], out_path: Path) -> Path:
    """Export caption chunks to a UTF-8 SubRip (.srt) file."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        start_s = max(0.0, float(chunk.start))
        end_s = max(start_s, float(chunk.end))
        blocks.append(
            f"{idx}\n"
            f"{_format_srt_timestamp(start_s)} --> {_format_srt_timestamp(end_s)}\n"
            f"{chunk.text.strip()}"
        )

    content = "\n\n".join(blocks)
    if content:
        content += "\n"
    target.write_text(content, encoding="utf-8")
    return target


def _load_font(font_path: str | Path | None, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    size = max(8, int(size))
    candidates: list[str] = []
    if font_path is not None:
        candidates.append(str(font_path))
    if FONTS_DIR.is_dir():
        for entry in sorted(FONTS_DIR.iterdir(), key=lambda p: p.name.lower()):
            if entry.is_file() and entry.suffix.lower() in {".ttf", ".otf"}:
                candidates.append(str(entry))
    candidates.extend(_FONT_CANDIDATES)

    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue

    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


class CaptionRenderer:
    """Cached lower-third pill caption renderer with karaoke highlight and smooth fades."""

    def __init__(
        self,
        chunks: list[CaptionChunk],
        width: int = 1080,
        height: int = 1920,
        *,
        font_path: str | Path | None = None,
        font_size: int | None = None,
        style: Literal["pill", "outline"] = "pill",
        active_scale: float = 1.08,
        fade_s: float = 0.09,
        active_color: tuple[int, int, int] = (255, 224, 102),
        text_color: tuple[int, int, int] = (248, 250, 252),
        pill_color: tuple[int, int, int, int] = (10, 12, 18, 200),
    ) -> None:
        self.chunks = sorted(chunks, key=lambda c: (c.start, c.end))
        self._starts = [float(c.start) for c in self.chunks]
        self.width = int(width)
        self.height = int(height)
        self.font_path = font_path
        self.font_size = font_size
        self.style: Literal["pill", "outline"] = "outline" if style == "outline" else "pill"
        self.active_scale = max(1.0, float(active_scale))
        self.fade_s = max(0.0, float(fade_s))
        self.active_color = active_color
        self.text_color = text_color
        self.pill_color = pill_color
        # Bounded LRU cache: (frame_w, frame_h, chunk_idx, active_word_idx) -> (x0, y0, rgb_f32, alpha_f32)
        self._max_cache_entries = 32
        self._pill_cache: OrderedDict[tuple[int, int, int, int], tuple[int, int, np.ndarray, np.ndarray]] = (
            OrderedDict()
        )
        self._font_cache: dict[int, ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}

    def _get_font(self, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        font = self._font_cache.get(size)
        if font is None:
            font = _load_font(self.font_path, size)
            self._font_cache[size] = font
        return font

    def _find_active_chunk(self, time_s: float) -> int | None:
        if not self._starts:
            return None
        idx = bisect_right(self._starts, time_s) - 1
        if idx < 0:
            return None
        chunk = self.chunks[idx]
        if chunk.start <= time_s <= chunk.end:
            return idx
        # Scan backward slightly in case an earlier chunk overlaps past the next start
        for back in range(idx - 1, -1, -1):
            prev = self.chunks[back]
            if prev.start <= time_s <= prev.end:
                return back
            if time_s - prev.start > 15.0:
                break
        return None

    def _find_active_word(self, chunk: CaptionChunk, time_s: float) -> int:
        if not chunk.words:
            return -1
        for i, word in enumerate(chunk.words):
            if word.start <= time_s < word.end:
                return i
        if time_s < chunk.words[0].start:
            return 0
        # Between words or at chunk end: hold the most recent started word
        active = 0
        for i, word in enumerate(chunk.words):
            if word.start <= time_s:
                active = i
        return active

    def _compute_fade(self, chunk: CaptionChunk, time_s: float) -> float:
        dur = max(0.0, float(chunk.end) - float(chunk.start))
        if dur <= 0.0 or self.fade_s <= 0.0:
            return 1.0
        eff_fade = min(self.fade_s, dur * 0.5)
        if eff_fade <= 1e-6:
            return 1.0
        fade_in = (time_s - chunk.start) / eff_fade
        fade_out = (chunk.end - time_s) / eff_fade
        return float(max(0.0, min(1.0, fade_in, fade_out)))

    def _measure_word_widths(
        self,
        draw: ImageDraw.ImageDraw,
        tokens: list[str],
        font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
        stroke_w: int,
    ) -> tuple[list[int], int, int]:
        widths: list[int] = []
        max_h = 0
        for tok in tokens:
            bbox = draw.textbbox((0, 0), tok, font=font, stroke_width=stroke_w)
            widths.append(max(1, bbox[2] - bbox[0]))
            max_h = max(max_h, bbox[3] - bbox[1])
        space_bbox = draw.textbbox((0, 0), " ", font=font, stroke_width=stroke_w)
        space_w = max(4, space_bbox[2] - space_bbox[0])
        return widths, space_w, max(1, max_h)

    def _wrap_tokens(
        self,
        tokens: list[str],
        widths: list[int],
        space_w: int,
        max_inner_w: int,
    ) -> list[list[int]]:
        lines: list[list[int]] = []
        current: list[int] = []
        cur_w = 0
        for i, w in enumerate(widths):
            projected = w if not current else cur_w + space_w + w
            if current and projected > max_inner_w:
                lines.append(current)
                current = [i]
                cur_w = w
            else:
                current.append(i)
                cur_w = projected
        if current:
            lines.append(current)
        return lines

    def _build_pill(
        self,
        frame_w: int,
        frame_h: int,
        chunk_idx: int,
        active_idx: int,
    ) -> tuple[int, int, np.ndarray, np.ndarray]:
        chunk = self.chunks[chunk_idx]
        tokens = [w.text for w in chunk.words] if chunk.words else chunk.text.split()
        if not tokens:
            tokens = [chunk.text]

        safe_top = int(np.ceil(0.76 * frame_h))
        safe_bottom = int(np.floor(0.86 * frame_h))
        safe_h = max(12, safe_bottom - safe_top)
        max_pill_w = max(24, int(np.floor(0.84 * frame_w)))

        base_size = self.font_size if self.font_size is not None else max(18, int(round(frame_w * 0.052)))
        min_size = max(10, int(round(frame_w * 0.02)))
        is_outline = self.style == "outline"
        pad_x = max(10, int(round(frame_w * (0.022 if is_outline else 0.032))))
        pad_y = max(6, int(round(safe_h * (0.10 if is_outline else 0.14))))
        max_inner_w = max(8, max_pill_w - 2 * pad_x)
        max_inner_h = max(8, safe_h - 2 * pad_y)

        dummy = Image.new("RGBA", (1, 1), (0, 0, 0, 0))
        dummy_draw = ImageDraw.Draw(dummy)

        chosen_size = base_size
        chosen_font = self._get_font(base_size)
        chosen_active_font = chosen_font
        chosen_stroke = max(2 if is_outline else 1, base_size // (10 if is_outline else 18))
        chosen_widths: list[int] = []
        chosen_space = 8
        chosen_line_h = base_size
        chosen_lines: list[list[int]] = [list(range(len(tokens)))]
        chosen_line_gap = max(2, base_size // 6)

        size = base_size
        while size >= min_size:
            font = self._get_font(size)
            stroke_w = max(2 if is_outline else 1, size // (10 if is_outline else 18))
            active_size = int(round(size * self.active_scale))
            active_font = self._get_font(active_size) if (active_idx >= 0 and active_size > size) else font
            widths, space_w, line_h = self._measure_word_widths(dummy_draw, tokens, font, stroke_w)
            if active_idx >= 0 and active_idx < len(tokens) and active_font is not font:
                a_bbox = dummy_draw.textbbox(
                    (0, 0),
                    tokens[active_idx],
                    font=active_font,
                    stroke_width=stroke_w,
                )
                widths[active_idx] = max(widths[active_idx], a_bbox[2] - a_bbox[0])
                line_h = max(line_h, a_bbox[3] - a_bbox[1])
            line_gap = max(2, line_h // 5)
            lines = self._wrap_tokens(tokens, widths, space_w, max_inner_w)
            widest_line = max(
                sum(widths[i] for i in line) + space_w * max(0, len(line) - 1) for line in lines
            )
            total_h = len(lines) * line_h + max(0, len(lines) - 1) * line_gap

            chosen_size = size
            chosen_font = font
            chosen_active_font = active_font
            chosen_stroke = stroke_w
            chosen_widths = widths
            chosen_space = space_w
            chosen_line_h = line_h
            chosen_lines = lines
            chosen_line_gap = line_gap

            if widest_line <= max_inner_w and total_h <= max_inner_h and len(lines) <= 2:
                break
            size -= 2

        line_widths = [
            sum(chosen_widths[i] for i in line) + chosen_space * max(0, len(line) - 1)
            for line in chosen_lines
        ]
        widest = max(line_widths)
        text_h = len(chosen_lines) * chosen_line_h + max(0, len(chosen_lines) - 1) * chosen_line_gap

        pill_w = widest + 2 * pad_x
        pill_h = text_h + 2 * pad_y

        canvas = Image.new("RGBA", (pill_w, pill_h), (0, 0, 0, 0))
        shadow_layer = Image.new("RGBA", (pill_w, pill_h), (0, 0, 0, 0)) if is_outline else None
        shadow_draw = ImageDraw.Draw(shadow_layer) if shadow_layer is not None else None
        draw = ImageDraw.Draw(canvas)
        if not is_outline:
            radius = min(max(8, int(round(frame_w * 0.022))), pill_h // 2, pill_w // 2)
            draw.rounded_rectangle(
                (0, 0, pill_w - 1, pill_h - 1),
                radius=radius,
                fill=self.pill_color,
            )

        shadow_dy = max(2, chosen_size // 12)
        y_cursor = pad_y
        for line, lw in zip(chosen_lines, line_widths):
            x_cursor = (pill_w - lw) // 2
            for pos, tok_idx in enumerate(line):
                tok = tokens[tok_idx]
                is_active = tok_idx == active_idx
                tok_font = chosen_active_font if is_active else chosen_font
                tok_bbox = draw.textbbox((0, 0), tok, font=tok_font, stroke_width=chosen_stroke)
                tok_h = max(1, tok_bbox[3] - tok_bbox[1])
                y_draw = y_cursor + (chosen_line_h - tok_h) // 2 - tok_bbox[1]
                fill_rgb = self.active_color if is_active else self.text_color
                if shadow_draw is not None:
                    shadow_draw.text(
                        (x_cursor, y_draw + shadow_dy),
                        tok,
                        font=tok_font,
                        fill=(0, 0, 0, 175),
                        stroke_width=chosen_stroke,
                        stroke_fill=(0, 0, 0, 175),
                    )
                draw.text(
                    (x_cursor, y_draw),
                    tok,
                    font=tok_font,
                    fill=(*fill_rgb, 255),
                    stroke_width=chosen_stroke,
                    stroke_fill=(0, 0, 0, 235 if is_outline else 220),
                )
                x_cursor += chosen_widths[tok_idx] + (chosen_space if pos < len(line) - 1 else 0)
            y_cursor += chosen_line_h + chosen_line_gap

        if shadow_layer is not None:
            blurred_shadow = shadow_layer.filter(
                ImageFilter.GaussianBlur(radius=max(2, chosen_size // 16))
            )
            canvas = Image.alpha_composite(blurred_shadow, canvas)

        # Guarantee strict compliance with width <= 84% and vertical safe zone 76%–86%
        if pill_w > max_pill_w or pill_h > safe_h:
            scale = min(max_pill_w / pill_w, safe_h / pill_h)
            new_w = max(1, min(max_pill_w, int(np.floor(pill_w * scale))))
            new_h = max(1, min(safe_h, int(np.floor(pill_h * scale))))
            canvas = canvas.resize((new_w, new_h), Image.Resampling.LANCZOS)
            pill_w, pill_h = new_w, new_h

        x0 = max(0, (frame_w - pill_w) // 2)
        y_center = (safe_top + safe_bottom) // 2
        y0 = max(safe_top, min(safe_bottom - pill_h, y_center - pill_h // 2))

        arr = np.asarray(canvas, dtype=np.float32)
        rgb = arr[:, :, :3]
        alpha = arr[:, :, 3:4] / 255.0
        return x0, y0, rgb, alpha

    def stamp(
        self,
        frame_rgb: np.ndarray,
        time_s: float,
        karaoke: bool = True,
        *,
        in_place: bool = False,
    ) -> np.ndarray:
        """Composite the active caption pill onto ``frame_rgb`` at ``time_s``."""
        chunk_idx = self._find_active_chunk(time_s)
        if chunk_idx is None:
            return frame_rgb

        chunk = self.chunks[chunk_idx]
        fade = self._compute_fade(chunk, time_s)
        if fade <= 1e-4:
            return frame_rgb

        active_idx = self._find_active_word(chunk, time_s) if karaoke else -1
        frame_h, frame_w = frame_rgb.shape[:2]
        cache_key = (frame_w, frame_h, chunk_idx, active_idx)

        cached = self._pill_cache.get(cache_key)
        if cached is None:
            cached = self._build_pill(frame_w, frame_h, chunk_idx, active_idx)
            self._pill_cache[cache_key] = cached
            while len(self._pill_cache) > self._max_cache_entries:
                self._pill_cache.popitem(last=False)
        else:
            self._pill_cache.move_to_end(cache_key)

        x0, y0, rgb, alpha = cached
        pill_h, pill_w = alpha.shape[:2]
        x1 = min(frame_w, x0 + pill_w)
        y1 = min(frame_h, y0 + pill_h)
        if x1 <= x0 or y1 <= y0:
            return frame_rgb

        out = frame_rgb if in_place else frame_rgb.copy()
        eff_alpha = alpha[: y1 - y0, : x1 - x0] * fade
        pill_rgb = rgb[: y1 - y0, : x1 - x0]

        roi = out[y0:y1, x0:x1, :3].astype(np.float32)
        blended = roi * (1.0 - eff_alpha) + pill_rgb * eff_alpha
        out[y0:y1, x0:x1, :3] = np.clip(blended, 0.0, 255.0).astype(np.uint8)
        return out
