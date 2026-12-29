"""Punctuation-aware captions, display-word remapping, SRT export, and pill rendering."""

from __future__ import annotations

from bisect import bisect_right
from collections import OrderedDict
from difflib import SequenceMatcher
from pathlib import Path
import re

from typing import Any, Literal

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from manhwa_recap.config import FONTS_DIR
from manhwa_recap.models import CaptionChunk, WordTiming

_HARD_PUNCT = frozenset({".", "!", "?", "—"})
_SOFT_PUNCT = frozenset({",", ";", ":"})
_CLOSING_WRAPPERS = "\"'”’)]}»"
_WORD_CHAR_RE = re.compile(r"[^\w]")
_NORM_ALIGN_RE = re.compile(r"[^a-z0-9']+")


def _norm_align_tok(token: str) -> str:
    return _NORM_ALIGN_RE.sub("", token.lower()).strip("'")


def _distribute_tokens_in_span(
    tokens: list[str],
    span_start: float,
    span_end: float,
) -> list[WordTiming]:
    total_dur = max(0.0, span_end - span_start)
    if total_dur <= 0.0:
        return [WordTiming(text=tok, start=span_start, end=span_start) for tok in tokens]

    weights = [max(1, len(_WORD_CHAR_RE.sub("", tok))) for tok in tokens]
    total_weight = float(sum(weights))
    out: list[WordTiming] = []
    cum_weight = 0.0
    prev_end = span_start
    last_idx = len(tokens) - 1
    for idx, (tok, weight) in enumerate(zip(tokens, weights)):
        start = span_start if idx == 0 else prev_end
        cum_weight += weight
        if idx == last_idx:
            end = span_end
        else:
            end = max(start, min(span_end, span_start + total_dur * (cum_weight / total_weight)))
        out.append(WordTiming(text=tok, start=start, end=end))
        prev_end = end
    return out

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


def _split_em_dash_token(token: str) -> list[str]:
    """Split interior em-dashes while keeping each ``—`` attached to the preceding word."""
    if "—" not in token:
        return [token]
    raw_parts = token.split("—")
    out: list[str] = []
    for idx, part in enumerate(raw_parts):
        if idx < len(raw_parts) - 1:
            piece = f"{part}—"
            if piece:
                out.append(piece)
        elif part:
            out.append(part)
    return out if len(out) > 1 else [token]


def _expand_em_dash_words(words: list[WordTiming]) -> list[WordTiming]:
    """Subdivide WordTiming entries containing interior em-dashes proportionally."""
    expanded: list[WordTiming] = []
    for w in words:
        pieces = _split_em_dash_token(w.text)
        if len(pieces) <= 1:
            expanded.append(w)
            continue
        start_s = float(w.start)
        end_s = max(start_s, float(w.end))
        dur_s = end_s - start_s
        if dur_s <= 0.0:
            expanded.extend(WordTiming(text=p, start=start_s, end=start_s) for p in pieces)
            continue
        weights = [max(1, len(_WORD_CHAR_RE.sub("", p))) for p in pieces]
        total_w = float(sum(weights))
        cum = 0.0
        prev_end = start_s
        last_idx = len(pieces) - 1
        for idx, (piece, wt) in enumerate(zip(pieces, weights)):
            p_start = start_s if idx == 0 else prev_end
            cum += wt
            if idx == last_idx:
                p_end = end_s
            else:
                p_end = max(p_start, min(end_s, start_s + dur_s * (cum / total_w)))
            expanded.append(WordTiming(text=piece, start=p_start, end=p_end))
            prev_end = p_end
    return expanded


def remap_display_words(display_text: str, spoken_words: list[WordTiming]) -> list[WordTiming]:
    """Map display tokens onto spoken word timings, preserving matched anchors and pauses.

    When pronunciation overrides or ASR insertions/deletions change the token count
    between the display script and the aligned spoken transcript, exact matching anchor
    words keep their original timestamps while only mismatched spans are redistributed
    proportionally across their corresponding spoken interval.
    """
    tokens: list[str] = []
    for raw_tok in display_text.split():
        if raw_tok:
            tokens.extend(_split_em_dash_token(raw_tok))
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

    norm_disp = [_norm_align_tok(tok) for tok in tokens]
    norm_spk = [_norm_align_tok(w.text) for w in spoken_words]
    matcher = SequenceMatcher(None, norm_disp, norm_spk, autojunk=False)
    opcodes = matcher.get_opcodes()

    has_anchor = any(
        tag == "equal" and any(norm_disp[k] for k in range(i1, i2))
        for tag, i1, i2, _j1, _j2 in opcodes
    )
    if not has_anchor:
        span_start = float(min(w.start for w in spoken_words))
        span_end = float(max(w.end for w in spoken_words))
        return _distribute_tokens_in_span(tokens, span_start, span_end)

    # Build aligned groups: [tag, d1, d2, s1, s2]
    groups: list[list[Any]] = []
    pending_lead_insert: tuple[int, int] | None = None

    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal":
            for off in range(i2 - i1):
                groups.append(["equal", i1 + off, i1 + off + 1, j1 + off, j1 + off + 1])
        elif tag == "replace":
            s1, s2 = j1, j2
            if pending_lead_insert is not None:
                s1 = pending_lead_insert[0]
                pending_lead_insert = None
            groups.append(["replace", i1, i2, s1, s2])
        elif tag == "insert":
            # Drop interior pure inserts so surrounding anchor timestamps remain exact.
            if not groups:
                pending_lead_insert = (j1, j2)
            elif groups[-1][0] == "replace" and j2 > j1:
                groups[-1][4] = j2
        elif tag == "delete":
            groups.append(["delete", i1, i2, -1, -1])

    # Resolve pure "delete" groups (display tokens with no spoken match).
    resolved: list[list[Any]] = []
    idx = 0
    while idx < len(groups):
        grp = groups[idx]
        if grp[0] != "delete":
            resolved.append(grp)
            idx += 1
            continue

        d1, d2 = grp[1], grp[2]
        prev_grp = resolved[-1] if resolved else None
        next_grp: list[Any] | None = None
        for look in range(idx + 1, len(groups)):
            if groups[look][0] != "delete":
                next_grp = groups[look]
                break

        # If there is a real silent gap between neighbor spoken words, place deleted tokens inside it.
        if prev_grp is not None and next_grp is not None:
            prev_end_t = float(spoken_words[prev_grp[4] - 1].end)
            next_start_t = float(spoken_words[next_grp[3]].start)
            if next_start_t - prev_end_t > 0.03:
                resolved.append(["gap", d1, d2, prev_end_t, next_start_t])
                idx += 1
                continue

        # Otherwise merge into the adjacent group (preferring a replace group over an equal anchor).
        if prev_grp is not None and next_grp is not None:
            if prev_grp[0] == "replace" and next_grp[0] != "replace":
                prev_grp[2] = d2
            elif next_grp[0] == "replace" and prev_grp[0] != "replace":
                next_grp[1] = d1
            else:
                prev_grp[2] = d2
        elif prev_grp is not None:
            prev_grp[2] = d2
        elif next_grp is not None:
            next_grp[1] = d1
        idx += 1

    # Emit WordTimings per resolved group.
    remapped: list[WordTiming] = []
    for grp in resolved:
        tag, d1, d2, s1, s2 = grp
        if tag == "gap":
            remapped.extend(_distribute_tokens_in_span(tokens[d1:d2], float(s1), float(s2)))
            continue
        d_len = d2 - d1
        s_len = s2 - s1
        if d_len <= 0 or s_len <= 0:
            continue
        if d_len == s_len:
            for tok, w in zip(tokens[d1:d2], spoken_words[s1:s2]):
                ws = float(w.start)
                we = max(ws, float(w.end))
                remapped.append(WordTiming(text=tok, start=ws, end=we))
        else:
            span_start = float(spoken_words[s1].start)
            span_end = max(span_start, float(spoken_words[s2 - 1].end))
            remapped.extend(_distribute_tokens_in_span(tokens[d1:d2], span_start, span_end))

    # Defensive monotonic clamp.
    monotonic: list[WordTiming] = []
    prev_end = 0.0
    for w in remapped:
        ws = max(prev_end, float(w.start)) if monotonic else float(w.start)
        we = max(ws, float(w.end))
        monotonic.append(WordTiming(text=w.text, start=ws, end=we))
        prev_end = we
    return monotonic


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

    cleaned = _expand_em_dash_words(
        [
            WordTiming(
                text=w.text.strip(),
                start=float(w.start),
                end=max(float(w.start), float(w.end)),
            )
            for w in words
            if w.text and w.text.strip()
        ]
    )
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
        active_scale: float = 1.06,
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
        # Bounded LRU cache: (frame_w, frame_h, chunk_idx, active_word_idx) -> (x0, y0, rgb_u8, alpha_u8)
        self._max_cache_entries = 32
        self._pill_cache: OrderedDict[tuple[int, int, int, int], tuple[int, int, np.ndarray, np.ndarray]] = (
            OrderedDict()
        )
        # Bounded LRU cache for active-word-invariant chunk layout & pre-blurred outline shadow.
        self._max_layout_entries = 16
        self._chunk_layout_cache: OrderedDict[tuple[int, int, int], dict[str, Any]] = OrderedDict()
        # Companion precomputed uint16 tables for fast exact integer alpha blending.
        self._blend_cache: dict[tuple[int, int, int, int], tuple[np.ndarray, np.ndarray]] = {}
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

    @staticmethod
    def _supports_anchor(font: ImageFont.FreeTypeFont | ImageFont.ImageFont) -> bool:
        return hasattr(font, "getmetrics") and hasattr(font, "getlength")

    def _measure_word_widths(
        self,
        draw: ImageDraw.ImageDraw,
        tokens: list[str],
        font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
        active_font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
        stroke_w: int,
        is_outline: bool,
    ) -> tuple[list[float], float, int, int, int]:
        has_anchor = self._supports_anchor(font) and self._supports_anchor(active_font)
        widths: list[float] = []
        for tok in tokens:
            if has_anchor:
                widths.append(max(1.0, float(font.getlength(tok))))
            else:
                bbox = draw.textbbox((0, 0), tok, font=font, stroke_width=stroke_w)
                widths.append(float(max(1, bbox[2] - bbox[0])))

        if has_anchor:
            raw_space = float(font.getlength(" "))
        else:
            sp_bbox = draw.textbbox((0, 0), " ", font=font, stroke_width=0)
            raw_space = float(max(4, sp_bbox[2] - sp_bbox[0]))
        font_sz = float(getattr(font, "size", 24))
        active_clear = font_sz * max(0.0, self.active_scale - 1.0) * 0.65
        space_w = max(8.0, raw_space + stroke_w * (1.25 if is_outline else 0.85) + active_clear)

        top_extent = 1
        bot_extent = 1
        sample_tokens = ["Hgy", *tokens]
        if has_anchor:
            for sample in sample_tokens:
                b = draw.textbbox((0, 0), sample, font=active_font, anchor="ls", stroke_width=stroke_w)
                top_extent = max(top_extent, int(np.ceil(-b[1])))
                bot_extent = max(bot_extent, int(np.ceil(b[3])))
        else:
            for sample in sample_tokens:
                b = draw.textbbox((0, 0), sample, font=active_font, stroke_width=stroke_w)
                top_extent = max(top_extent, int(np.ceil(b[3] - b[1])))
            bot_extent = max(2, stroke_w)

        line_h = max(1, top_extent + bot_extent)
        return widths, space_w, top_extent, bot_extent, line_h

    def _wrap_tokens(
        self,
        tokens: list[str],
        widths: list[float],
        space_w: float,
        max_inner_w: float,
    ) -> list[list[int]]:
        if not tokens:
            return []

        def _line_width(start: int, end: int) -> float:
            if end <= start:
                return 0.0
            return sum(widths[start:end]) + space_w * max(0, end - start - 1)

        total_w = _line_width(0, len(tokens))
        if len(tokens) <= 1 or total_w <= max_inner_w:
            return [list(range(len(tokens)))]

        best_split: int | None = None
        best_score = float("inf")
        for k in range(1, len(tokens)):
            w1 = _line_width(0, k)
            w2 = _line_width(k, len(tokens))
            if w1 <= max_inner_w and w2 <= max_inner_w:
                orphan_penalty = (
                    max_inner_w * 0.35
                    if len(tokens) >= 4 and (k == 1 or len(tokens) - k == 1)
                    else 0.0
                )
                punct_bonus = (
                    max_inner_w * 0.08
                    if _ends_with_punct(tokens[k - 1], _SOFT_PUNCT | _HARD_PUNCT)
                    else 0.0
                )
                score = abs(w1 - w2) + orphan_penalty - punct_bonus
                if score < best_score:
                    best_score = score
                    best_split = k

        if best_split is not None:
            return [list(range(best_split)), list(range(best_split, len(tokens)))]

        lines: list[list[int]] = []
        current: list[int] = []
        cur_w = 0.0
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

    def _get_chunk_layout(
        self,
        frame_w: int,
        frame_h: int,
        chunk_idx: int,
    ) -> dict[str, Any]:
        layout_key = (frame_w, frame_h, chunk_idx)
        cached = self._chunk_layout_cache.get(layout_key)
        if cached is not None:
            self._chunk_layout_cache.move_to_end(layout_key)
            return cached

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
        base_pad_x = max(10, int(round(frame_w * (0.018 if is_outline else 0.032))))
        base_pad_y = max(6, int(round(safe_h * (0.08 if is_outline else 0.14))))

        dummy = Image.new("RGBA", (1, 1), (0, 0, 0, 0))
        dummy_draw = ImageDraw.Draw(dummy)

        chosen_size = base_size
        chosen_font = self._get_font(base_size)
        chosen_active_font = chosen_font
        chosen_stroke = max(3, int(round(base_size * 0.115))) if is_outline else max(1, int(round(base_size * 0.05)))
        chosen_widths: list[float] = [float(base_size)] * len(tokens)
        chosen_space = float(max(6, base_size // 3))
        chosen_top_extent = base_size
        chosen_bot_extent = max(2, chosen_stroke)
        chosen_line_h = base_size
        chosen_lines: list[list[int]] = [list(range(len(tokens)))]
        chosen_line_gap = max(4, int(round(base_size * 0.16)))
        chosen_pad_x = base_pad_x
        chosen_pad_top = base_pad_y
        chosen_pad_bot = base_pad_y
        chosen_shadow_dy = max(3, base_size // 11)
        chosen_shadow_blur = max(3, base_size // 12)
        chosen_shadow_extra = max(2, base_size // 18)

        size = base_size
        while size >= min_size:
            font = self._get_font(size)
            stroke_w = max(3, int(round(size * 0.115))) if is_outline else max(1, int(round(size * 0.05)))
            active_size = int(round(size * self.active_scale))
            active_font = self._get_font(active_size) if active_size > size else font
            widths, space_w, top_extent, bot_extent, line_h = self._measure_word_widths(
                dummy_draw, tokens, font, active_font, stroke_w, is_outline
            )

            shadow_dy = max(3, size // 11) if is_outline else 0
            shadow_blur = max(3, size // 12) if is_outline else 0
            shadow_extra = max(2, size // 18) if is_outline else 0
            shadow_pad_x = shadow_blur + shadow_extra if is_outline else 0
            shadow_pad_top = max(0, shadow_blur + shadow_extra - shadow_dy) if is_outline else 0
            shadow_pad_bot = shadow_dy + shadow_blur + shadow_extra if is_outline else 0

            if self._supports_anchor(font) and self._supports_anchor(active_font):
                max_active_grow = max(
                    (max(0.0, float(active_font.getlength(tok)) - w) for tok, w in zip(tokens, widths)),
                    default=0.0,
                )
            else:
                max_active_grow = max(widths) * max(0.0, self.active_scale - 1.0)

            active_overhang = int(np.ceil(stroke_w + max_active_grow * 0.5))
            pad_x_eff = (
                max(base_pad_x, active_overhang + shadow_pad_x)
                if is_outline
                else max(base_pad_x, active_overhang + 6)
            )
            if is_outline:
                pad_top_eff = max(base_pad_y, shadow_pad_top + 2)
                pad_bot_eff = max(base_pad_y, shadow_pad_bot + 2)
            else:
                # Font-constant optical shift balances pill margins without causing cross-chunk baseline jump.
                ref_bot = int(
                    np.ceil(
                        dummy_draw.textbbox((0, 0), "Hgy", font=active_font, anchor="ls", stroke_width=stroke_w)[3]
                    )
                ) if self._supports_anchor(active_font) else bot_extent
                optical_shift = max(0, (ref_bot - stroke_w) // 2)
                pad_top_eff = base_pad_y + optical_shift
                pad_bot_eff = max(6, base_pad_y - optical_shift)

            max_inner_w = max(8.0, float(max_pill_w - 2 * pad_x_eff))
            max_inner_h = max(8, safe_h - pad_top_eff - pad_bot_eff)

            line_gap = max(4, int(round(size * 0.16)))
            lines = self._wrap_tokens(tokens, widths, space_w, max_inner_w)
            widest_line = max(
                sum(widths[i] for i in line) + space_w * max(0.0, len(line) - 1) for line in lines
            )
            total_h = len(lines) * line_h + max(0, len(lines) - 1) * line_gap

            chosen_size = size
            chosen_font = font
            chosen_active_font = active_font
            chosen_stroke = stroke_w
            chosen_widths = widths
            chosen_space = space_w
            chosen_top_extent = top_extent
            chosen_bot_extent = bot_extent
            chosen_line_h = line_h
            chosen_lines = lines
            chosen_line_gap = line_gap
            chosen_pad_x = pad_x_eff
            chosen_pad_top = pad_top_eff
            chosen_pad_bot = pad_bot_eff
            chosen_shadow_dy = shadow_dy
            chosen_shadow_blur = shadow_blur
            chosen_shadow_extra = shadow_extra

            if widest_line <= max_inner_w and total_h <= max_inner_h and len(lines) <= 2:
                break
            size -= 2

        line_widths = [
            sum(chosen_widths[i] for i in line) + chosen_space * max(0.0, len(line) - 1)
            for line in chosen_lines
        ]
        widest = max(line_widths)
        text_h = len(chosen_lines) * chosen_line_h + max(0, len(chosen_lines) - 1) * chosen_line_gap

        pill_w = max(1, int(np.ceil(widest)) + 2 * chosen_pad_x)
        pill_h = max(1, text_h + chosen_pad_top + chosen_pad_bot)
        has_anchor = self._supports_anchor(chosen_font) and self._supports_anchor(chosen_active_font)

        slot_positions: list[tuple[int, float, float, str]] = []
        y_cursor = chosen_pad_top
        for line, lw in zip(chosen_lines, line_widths):
            x_cursor = (pill_w - lw) * 0.5
            y_baseline = y_cursor + chosen_top_extent
            for pos, tok_idx in enumerate(line):
                tok = tokens[tok_idx]
                slot_center_x = x_cursor + chosen_widths[tok_idx] * 0.5
                slot_positions.append((tok_idx, slot_center_x, float(y_baseline), tok))
                x_cursor += chosen_widths[tok_idx] + (chosen_space if pos < len(line) - 1 else 0.0)
            y_cursor += chosen_line_h + chosen_line_gap

        base_bg = Image.new("RGBA", (pill_w, pill_h), (0, 0, 0, 0))
        if not is_outline:
            bg_draw = ImageDraw.Draw(base_bg)
            radius = min(max(8, int(round(frame_w * 0.022))), pill_h // 2, pill_w // 2)
            bg_draw.rounded_rectangle(
                (0, 0, pill_w - 1, pill_h - 1),
                radius=radius,
                fill=self.pill_color,
            )
        else:
            shadow_layer = Image.new("RGBA", (pill_w, pill_h), (0, 0, 0, 0))
            shadow_draw = ImageDraw.Draw(shadow_layer)
            for _tok_idx, cx, y_baseline, tok in slot_positions:
                if has_anchor:
                    shadow_draw.text(
                        (cx, y_baseline + chosen_shadow_dy),
                        tok,
                        font=chosen_font,
                        anchor="ms",
                        fill=(0, 0, 0, 215),
                        stroke_width=chosen_stroke + chosen_shadow_extra,
                        stroke_fill=(0, 0, 0, 215),
                    )
                else:
                    bbox = shadow_draw.textbbox((0, 0), tok, font=chosen_font, stroke_width=chosen_stroke)
                    tx = cx - (bbox[2] - bbox[0]) * 0.5 - bbox[0]
                    ty = y_baseline - chosen_top_extent
                    shadow_draw.text(
                        (tx, ty + chosen_shadow_dy),
                        tok,
                        font=chosen_font,
                        fill=(0, 0, 0, 215),
                        stroke_width=chosen_stroke + chosen_shadow_extra,
                        stroke_fill=(0, 0, 0, 215),
                    )
            base_bg = shadow_layer.filter(ImageFilter.GaussianBlur(radius=chosen_shadow_blur))

        layout: dict[str, Any] = {
            "safe_top": safe_top,
            "safe_bottom": safe_bottom,
            "safe_h": safe_h,
            "max_pill_w": max_pill_w,
            "is_outline": is_outline,
            "font": chosen_font,
            "active_font": chosen_active_font,
            "stroke": chosen_stroke,
            "top_extent": chosen_top_extent,
            "has_anchor": has_anchor,
            "pill_w": pill_w,
            "pill_h": pill_h,
            "slot_positions": slot_positions,
            "base_bg": base_bg,
        }
        self._chunk_layout_cache[layout_key] = layout
        while len(self._chunk_layout_cache) > self._max_layout_entries:
            self._chunk_layout_cache.popitem(last=False)
        return layout

    def _build_pill(
        self,
        frame_w: int,
        frame_h: int,
        chunk_idx: int,
        active_idx: int,
    ) -> tuple[int, int, np.ndarray, np.ndarray]:
        layout = self._get_chunk_layout(frame_w, frame_h, chunk_idx)
        safe_top: int = layout["safe_top"]
        safe_bottom: int = layout["safe_bottom"]
        safe_h: int = layout["safe_h"]
        max_pill_w: int = layout["max_pill_w"]
        is_outline: bool = layout["is_outline"]
        chosen_font = layout["font"]
        chosen_active_font = layout["active_font"]
        chosen_stroke: int = layout["stroke"]
        chosen_top_extent: int = layout["top_extent"]
        has_anchor: bool = layout["has_anchor"]
        pill_w: int = layout["pill_w"]
        pill_h: int = layout["pill_h"]
        slot_positions: list[tuple[int, float, float, str]] = layout["slot_positions"]

        canvas = layout["base_bg"].copy()
        draw = ImageDraw.Draw(canvas)

        # Draw inactive words first, active word last so its outline sits cleanly on top.
        ordered_items = [
            (tok_idx == active_idx, cx, y_baseline, tok)
            for tok_idx, cx, y_baseline, tok in slot_positions
        ]
        ordered_items.sort(key=lambda item: item[0])
        stroke_fill = (0, 0, 0, 255 if is_outline else 220)
        for is_active, cx, y_baseline, tok in ordered_items:
            tok_font = chosen_active_font if is_active else chosen_font
            fill_rgb = self.active_color if is_active else self.text_color
            if has_anchor:
                draw.text(
                    (cx, y_baseline),
                    tok,
                    font=tok_font,
                    anchor="ms",
                    fill=(*fill_rgb, 255),
                    stroke_width=chosen_stroke,
                    stroke_fill=stroke_fill,
                )
            else:
                bbox = draw.textbbox((0, 0), tok, font=tok_font, stroke_width=chosen_stroke)
                tx = cx - (bbox[2] - bbox[0]) * 0.5 - bbox[0]
                ty = y_baseline - chosen_top_extent
                draw.text(
                    (tx, ty),
                    tok,
                    font=tok_font,
                    fill=(*fill_rgb, 255),
                    stroke_width=chosen_stroke,
                    stroke_fill=stroke_fill,
                )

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

        arr = np.asarray(canvas, dtype=np.uint8)
        rgb = np.ascontiguousarray(arr[:, :, :3], dtype=np.uint8)
        alpha = np.ascontiguousarray(arr[:, :, 3:4], dtype=np.uint8)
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
            a16 = cached[3].astype(np.uint16)
            self._blend_cache[cache_key] = (
                255 - a16,
                cached[2].astype(np.uint16) * a16 + 128,
            )
            while len(self._pill_cache) > self._max_cache_entries:
                evicted_key, _ = self._pill_cache.popitem(last=False)
                self._blend_cache.pop(evicted_key, None)
        else:
            self._pill_cache.move_to_end(cache_key)

        x0, y0, rgb_u8, alpha_u8 = cached
        blend_entry = self._blend_cache.get(cache_key)
        if blend_entry is None:
            a16 = alpha_u8.astype(np.uint16)
            blend_entry = (255 - a16, rgb_u8.astype(np.uint16) * a16 + 128)
            self._blend_cache[cache_key] = blend_entry
        inv_a16, premul16 = blend_entry

        pill_h, pill_w = alpha_u8.shape[:2]
        x1 = min(frame_w, x0 + pill_w)
        y1 = min(frame_h, y0 + pill_h)
        if x1 <= x0 or y1 <= y0:
            return frame_rgb

        out = frame_rgb if in_place else frame_rgb.copy()
        h = y1 - y0
        w = x1 - x0
        roi = out[y0:y1, x0:x1, :3].astype(np.uint16)
        if fade >= 0.999:
            t = roi * inv_a16[:h, :w] + premul16[:h, :w]
        else:
            fade_u16 = int(round(fade * 256.0))
            eff_a = (alpha_u8[:h, :w].astype(np.uint16) * fade_u16 + 128) >> 8
            t = roi * (255 - eff_a) + rgb_u8[:h, :w].astype(np.uint16) * eff_a + 128
        out[y0:y1, x0:x1, :3] = ((t + (t >> 8)) >> 8).astype(np.uint8)
        return out
