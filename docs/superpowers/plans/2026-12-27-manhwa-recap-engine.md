# Manhwa Recap Studio Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `manhwa-recap`, a local drop-in 9:16 manhwa animation and 1-hour recap engine with a clean FastAPI browser studio UI, CLI, detachable source plugins, audio-first narration (including BYO audio sync via `faster-whisper`), zero-mosaic framing, `ModernGL` + `h264_qsv` hardware acceleration, and a full `cinematic` 2.5D ONNX mode.

**Architecture:** Modular Python package (`src/manhwa_recap/`) organized cleanly by pipeline stage (`sources/` → `slicer.py` → `director.py` → `tts.py`/`align.py` → `onnx_layers.py`/`bubble_mask.py` → `framing.py`/`vfx.py`/`renderer_gl.py`/`renderer_cpu.py` → `captions.py`/`audio.py` → `encoder.py`/`pipeline.py` → `cli.py`/`ui/`). Both the CLI and the local FastAPI studio UI drive the exact same streaming, checkpointed pipeline so 1-hour multi-chapter renders stay memory-bounded and resume cleanly.

**Tech Stack:** Python 3.12, Pydantic v2, OpenCV (`cv2`), Pillow, NumPy, `onnxruntime`, `moderngl`, `PyAV`, `edge-tts`, `faster-whisper`, `google-genai`, `httpx`, `fastapi`, `uvicorn`, `python-dotenv`, `pytest`.

**Spec:** [docs/superpowers/specs/2026-12-27-manhwa-animator-design.md](../specs/2026-12-27-manhwa-animator-design.md)

## Global Constraints

- **Output format:** Strictly 9:16 vertical only (`1080×1920` default, `720×1280` `--fast` draft), `24 fps`. Never auto-cut or split into parts — always one continuous MP4 of any length.
- **Language:** English-translated chapters + English narration in v1.
- **Hardware baseline:** Windows 10/11, Intel Core i3-8145U, Intel UHD Graphics 620 (OpenGL 3.3+, QuickSync `h264_qsv`), 8–16 GB RAM; auto-use CUDA/DirectML when available, never require them.
- **Zero system `ffmpeg` dependency:** All decoding, resampling, and H.264/AAC encoding run through `PyAV`.
- **Memory budget:** One panel decoded/rendered at a time (`TRANS_FRAMES = 6` cross-dissolve tail buffer). Peak RAM `< 2.5 GB` during render, `< 3.5 GB` during serialized `cinematic` ONNX prep.
- **Zero-mosaic framing:** Tall (`h/w >= 1.80`) full-width vertical pan capped at `<= 380 px/s` (at `1080w`); near-full (`1.38 <= h/w < 1.80`) gentle subject-centered fill (`1.12×–1.28×`, trimming `<= 12%` per side); consecutive short (`h/w < 1.38`) panels auto-stacked on `#09090d` (`18px` gutter at `1080w`) and scrolled smoothly; standalone wide close-ups in solid `#09090d` letterbox frame with subtle 1px hairline border; never pixelated mosaic blur.
- **Safety & platform defaults:** Impact frames `<= 110ms`, max 1 per scene, spaced `>= 10.0s` apart. Caption safe zone `y = 76%–86%`, centered inside `x = 8%–92%`. Peak audio `<= -1 dBFS` (`0.89`).
- **Source plugin boundary:** Ships only `local_folder`, `archive` (`.cbz`/`.zip`), and `opds` (Komga/Kavita/Suwayomi) + detachable plugin loader (`~/.manhwa-recap/plugins/` & entry points). Never ship pirate-site scrapers or CAPTCHA/anti-bot bypasses.
- **Security:** API keys loaded strictly from `.env`/environment, masked in UI, never hardcoded or logged.

## Review Focus

1. **Mid-panel split across consecutive downloaded strip files** — slicing must stitch non-gutter seams between `002.webp` bottom and `003.webp` top so faces/scenes aren't chopped in half. *(Pinned in Task 3: `test_cross_file_mid_panel_stitching`.)*
2. **Pronunciation override changing word token count** (e.g. `"Pyo Wol"` → `"Pyoh Wohl"` or `"MC"` → `"em see"`) — display captions and `.srt` must still show original spelling with clean timestamps rather than crashing or drifting. *(Pinned in Task 8: `test_caption_chunking_token_count_mismatch`.)*
3. **BYO voiceover skipping/ad-libbing sentences or pausing for 3+ seconds** — `faster-whisper` alignment must stay monotonic and never collapse all later beats onto the same timestamp. *(Pinned in Task 5: `test_byo_alignment_skipped_line_and_pause`.)*
4. **Intel QuickSync `h264_qsv` or headless `ModernGL` context initialization failure on Windows Intel UHD 620** — encoder and renderer must probe cleanly once and fall back transparently to `libx264` / OpenCV CPU with zero crash. *(Pinned in Task 7: `test_renderer_auto_fallback_to_cpu` and Task 9: `test_encoder_qsv_probe_fallback_to_x264`.)*
5. **Interrupted multi-chapter 1-hour render with a truncated/corrupt segment file on `--resume`** — checkpoint verifier must detect an unreadable/incomplete `chXX.mp4` segment and re-render only that chapter instead of concatenating broken video. *(Pinned in Task 9: `test_resume_rebuilds_corrupt_segment_only`.)*

---

## File Structure

```text
manhwa-recap/
├── pyproject.toml
├── .env.example
├── launch_app.bat
├── drop_chapter.bat
├── docs/superpowers/
│   ├── specs/2026-12-27-manhwa-animator-design.md
│   └── plans/2026-12-27-manhwa-recap-engine.md
├── src/manhwa_recap/
│   ├── __init__.py
│   ├── models.py           # Pydantic v2 schemas for manifests, beats, captions, config
│   ├── config.py           # Paths, .env loader, resolution/encoder presets
│   ├── sources/
│   │   ├── __init__.py     # ChapterSource protocol + plugin discovery registry
│   │   ├── local_folder.py # Single chapter & multi-chapter natural-sorted series
│   │   ├── archive.py      # .cbz / .zip importer
│   │   └── opds.py         # OPDS 1.2/2.0 feed adapter (Komga/Kavita/Suwayomi)
│   ├── slicer.py           # Cross-file stitch, gutter/sub-panel split, 4-up sheets
│   ├── director.py         # Gemini Flash client, prep-prompt, script.txt, pronunciations
│   ├── tts.py              # edge-tts, elevenlabs, fish-audio, kokoro-onnx + PyAV decode
│   ├── align.py            # faster-whisper BYO audio alignment + audio-locked frame plan
│   ├── bubble_mask.py      # comic-text-detector ONNX + contour/stroke fallback
│   ├── onnx_layers.py      # Model registry/SHA-256 + sequential depth/ISNet/LaMa cache
│   ├── framing.py          # Zero-mosaic 9:16 layout planner & auto-stack compositor
│   ├── vfx.py              # Mood particles, speed lines, glow, WCAG impact flash cooldown
│   ├── renderer_gl.py      # ModernGL headless OpenGL 3.3 shaders (recap + cinematic)
│   ├── renderer_cpu.py     # OpenCV CPU fallback renderer (recap + cinematic)
│   ├── captions.py         # Punctuation-aware chunker, token remap, Pillow renderer, SRT
│   ├── audio.py            # Procedural/user BGM loop, 65% sidechain duck, SFX, limiter
│   ├── encoder.py          # PyAV h264_qsv probe + libx264 fallback + segment concat
│   ├── pipeline.py         # Streaming single/multi-chapter orchestrator + resume checkpoints
│   ├── cli.py              # Typer/argparse CLI (ui, render, prep-prompt, sources, voices)
│   └── ui/
│       ├── __init__.py
│       ├── server.py       # FastAPI REST + SSE progress + masked .env settings
│       └── static/
│           └── index.html  # Clean single-page local studio UI
└── tests/
    ├── test_models_config.py
    ├── test_sources.py
    ├── test_slicer.py
    ├── test_director.py
    ├── test_tts_align.py
    ├── test_onnx_layers.py
    ├── test_framing_render.py
    ├── test_captions_audio.py
    ├── test_pipeline_cli.py
    └── test_ui_server.py
```

---

### Task 1: Project Scaffolding, Core Schemas & Config

**Files:**
- Create: `pyproject.toml`
- Create: `.env.example`
- Create: `src/manhwa_recap/__init__.py`
- Create: `src/manhwa_recap/models.py`
- Create: `src/manhwa_recap/config.py`
- Test: `tests/test_models_config.py`

**Interfaces:**
- Produces:
  - `models.py`: `ChapterRef`, `PanelInfo`, `PanelManifest`, `PanelOverride`, `Beat`, `BeatSheet`, `WordTiming`, `CaptionChunk`, `TimelineSegment`, `RenderConfig`
  - `config.py`: `APP_HOME` (`Path.home() / ".manhwa-recap"`), `MODELS_DIR`, `PLUGINS_DIR`, `CACHE_DIR`, `load_env_keys(env_path: Path | None = None) -> dict[str, str]`, `save_env_keys(updates: dict[str, str], env_path: Path) -> None`, `mask_secret(value: str) -> str`, `resolution_for(fast: bool) -> tuple[int, int]` (`(720, 1280)` if `fast` else `(1080, 1920)`)

- [ ] **Step 1: Create `pyproject.toml`, `.env.example`, and `src/manhwa_recap/__init__.py`**

Configure `pyproject.toml` with `src/` layout, package `manhwa-recap`, Python `>=3.11`, core dependencies (`pydantic>=2.6`, `opencv-python`, `Pillow`, `numpy`, `onnxruntime`, `av`, `edge-tts`, `python-dotenv`, `httpx`, `fastapi`, `uvicorn`, `moderngl`), optional extras (`director`: `google-genai`; `align`: `faster-whisper`; `kokoro`: `kokoro-onnx`; `dev`: `pytest`), and console script `manhwa-recap = "manhwa_recap.cli:main"`. Include `GEMINI_API_KEY`, `ELEVENLABS_API_KEY`, and `FISH_API_KEY` placeholders in `.env.example`.

- [ ] **Step 2: Write the failing test**

```python
from pathlib import Path
import pytest
from manhwa_recap.models import Beat, BeatSheet, RenderConfig
from manhwa_recap.config import load_env_keys, save_env_keys, mask_secret, resolution_for

def test_resolution_presets_strictly_9x16():
    assert resolution_for(fast=False) == (1080, 1920)
    assert resolution_for(fast=True) == (720, 1280)

def test_beatsheet_validates_mood_and_clip_override():
    bs = BeatSheet(
        series_title="Test",
        chapter_id="ch01",
        chapter_recap="Intro.",
        beats=[Beat(id="b01", panels=["001_01"], text="Hello.", mood="tense", clip_override=None)],
    )
    assert bs.beats[0].vfx == "none"
    with pytest.raises(ValueError):
        Beat(id="b02", panels=["001_02"], text="Bad.", mood="invalid_mood")

def test_env_key_roundtrip_and_masking(tmp_path: Path):
    env_file = tmp_path / ".env"
    save_env_keys({"GEMINI_API_KEY": "sk-test-1234567890"}, env_file)
    loaded = load_env_keys(env_file)
    assert loaded["GEMINI_API_KEY"] == "sk-test-1234567890"
    assert "123456" not in mask_secret(loaded["GEMINI_API_KEY"])
    assert mask_secret("").strip() == ""

def test_render_config_defaults():
    cfg = RenderConfig(source="ch01")
    assert cfg.mode == "recap"
    assert cfg.fps == 24
    assert cfg.karaoke is True
    assert cfg.captions is True
    assert cfg.split_parts is None
```

- [ ] **Step 3: Run test to verify it fails**

Run: `pytest tests/test_models_config.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'manhwa_recap'`)

- [ ] **Step 4: Implement `models.py`, `config.py`, and install editable package**

Implement Pydantic v2 models matching Stage 1–6 schema in the spec (`mood` Literal: `"tense"|"action"|"somber"|"calm"|"reveal"|"vow"|"title"`; `camera` Literal: `"pan_down"|"pan_up"|"gentle_in"|"punch_in"|"zoom_out"|"drift_left"|"drift_right"|"card_zoom"|"outro"`; `vfx` Literal: `"none"|"mist"|"warm_dust"|"gold_dust"|"dark_embers"|"crimson_eye"|"action"|"action_flash"|"ink"`; `sfx` item Literal: `"impact"|"whoosh"|"slash"|"riser"`; `RenderConfig.mode` Literal: `"recap"|"cinematic"`). Implement `config.py` helpers so `save_env_keys` updates keys in place cleanly without clobbering unrelated entries and `mask_secret` exposes at most the last 4 characters. Install editable package with `pip install -e ".[dev]"`.

- [ ] **Step 5: Run test to verify it passes**

Run: `pytest tests/test_models_config.py -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml .env.example src/manhwa_recap/__init__.py src/manhwa_recap/models.py src/manhwa_recap/config.py tests/test_models_config.py
git commit -m "feat: scaffold manhwa-recap package, schemas, and config"
```

---

### Task 2: Detachable `ChapterSource` Plugin Layer

**Files:**
- Create: `src/manhwa_recap/sources/__init__.py`
- Create: `src/manhwa_recap/sources/local_folder.py`
- Create: `src/manhwa_recap/sources/archive.py`
- Create: `src/manhwa_recap/sources/opds.py`
- Test: `tests/test_sources.py`

**Interfaces:**
- Consumes: `manhwa_recap.models.ChapterRef`, `manhwa_recap.config.PLUGINS_DIR`
- Produces:
  - `sources/__init__.py`: `ChapterSource` Protocol (`id: str`, `label: str`, `can_handle(uri: str) -> bool`, `list_chapters(uri: str) -> list[ChapterRef]`, `fetch_chapter(ref: ChapterRef, dest_dir: Path) -> Path`), `natural_sort_key(text: str) -> list[int | str]`, `SourceRegistry` (`list_sources() -> list[ChapterSource]`, `resolve(uri: str, source_id: str | None = None) -> ChapterSource`, `load_plugins(plugin_dir: Path | None = None) -> int`)

- [ ] **Step 1: Write the failing test**

```python
import zipfile
from pathlib import Path
from manhwa_recap.sources import SourceRegistry, natural_sort_key
from manhwa_recap.sources.archive import ArchiveSource
from manhwa_recap.sources.local_folder import LocalFolderSource
from manhwa_recap.sources.opds import parse_opds_feed

def test_natural_sort_order():
    items = ["ch10", "ch2", "ch1", "009.webp", "002.webp"]
    assert sorted(items, key=natural_sort_key) == ["002.webp", "009.webp", "ch1", "ch2", "ch10"]

def test_local_folder_single_and_series(tmp_path: Path):
    series = tmp_path / "series"
    for ch in ("ch10", "ch2"):
        d = series / ch
        d.mkdir(parents=True)
        (d / "001.png").write_bytes(b"img")
    src = LocalFolderSource()
    refs = src.list_chapters(str(series))
    assert [r.id for r in refs] == ["ch2", "ch10"]
    single = src.list_chapters(str(series / "ch2"))
    assert len(single) == 1 and single[0].id == "ch2"

def test_archive_cbz_extract(tmp_path: Path):
    cbz = tmp_path / "ch01.cbz"
    with zipfile.ZipFile(cbz, "w") as zf:
        zf.writestr("002.jpg", b"b")
        zf.writestr("001.jpg", b"a")
        zf.writestr("../escape.jpg", b"bad")
    src = ArchiveSource()
    refs = src.list_chapters(str(cbz))
    out = src.fetch_chapter(refs[0], tmp_path / "out")
    assert sorted(p.name for p in out.iterdir()) == ["001.jpg", "002.jpg"]

def test_opds_xml_feed_parsing():
    xml = '''<?xml version="1.0" encoding="utf-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry><id>ep-1</id><title>Chapter 1</title>
        <link rel="http://opds-spec.org/acquisition" type="application/vnd.comicbook+zip" href="/ch1.cbz"/>
      </entry>
    </feed>'''
    refs = parse_opds_feed(xml, base_url="http://localhost:25600/opds/")
    assert len(refs) == 1 and refs[0].uri == "http://localhost:25600/ch1.cbz"

def test_registry_loads_external_plugin(tmp_path: Path):
    plugin = tmp_path / "custom_src.py"
    plugin.write_text('''
from pathlib import Path
from manhwa_recap.models import ChapterRef
class DummySource:
    id = "dummy"
    label = "Dummy"
    def can_handle(self, uri: str) -> bool: return uri.startswith("dummy://")
    def list_chapters(self, uri: str): return [ChapterRef(id="d1", title="D1", uri=uri, source_id=self.id)]
    def fetch_chapter(self, ref, dest_dir: Path) -> Path: return dest_dir
def register(): return [DummySource()]
''')
    reg = SourceRegistry()
    assert reg.load_plugins(tmp_path) == 1
    assert reg.resolve("dummy://test").id == "dummy"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_sources.py -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `sources/` package**

Implement `ChapterSource` protocol and `SourceRegistry` (built-in order: `archive`, `local_folder`, `opds`, plus `entry_points(group="manhwa_recap.sources")` and `*.py` files exporting `register()` inside `plugin_dir`). Guard `ArchiveSource.fetch_chapter` against Zip Slip (`..` or absolute paths). Parse OPDS Atom XML using stdlib `xml.etree.ElementTree` and `urllib.parse.urljoin`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_sources.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/manhwa_recap/sources tests/test_sources.py
git commit -m "feat: add detachable ChapterSource plugins (local, archive, opds)"
```

---

### Task 3: Smart Panel Slicer & Cross-File Stitcher

**Files:**
- Create: `src/manhwa_recap/slicer.py`
- Test: `tests/test_slicer.py`

**Interfaces:**
- Consumes: `manhwa_recap.models.PanelInfo`, `manhwa_recap.models.PanelManifest`, `manhwa_recap.sources.natural_sort_key`
- Produces:
  - `slice_chapter(input_dir: Path, output_dir: Path, chapter_id: str, max_panel_edge: int = 1024) -> PanelManifest`
  - Writes: `<output_dir>/panels/{panel_id}.jpg`, `<output_dir>/director_panels/{panel_id}.jpg` (`<= 1024px`), `<output_dir>/sheets/sheet_XX.jpg` (`2×2` readable 4-up grids with ID + dimension badge), `<output_dir>/panel_manifest.json`.

- [ ] **Step 1: Write the failing test**

```python
import cv2
import numpy as np
from pathlib import Path
from manhwa_recap.slicer import slice_chapter

def _draw_textured_block(canvas, y0, y1, color):
    rng = np.random.default_rng(y0 + 1)
    canvas[y0:y1, :] = color
    for x in range(40, canvas.shape[1] - 40, 60):
        cv2.rectangle(canvas, (x, y0 + 20), (x + 35, y1 - 20), (int(rng.integers(20, 220)), 80, 180), 3)

def test_cross_file_mid_panel_stitching(tmp_path: Path):
    # Strip 1 ends mid-panel (textured at bottom); Strip 2 begins mid-panel (textured at top)
    in_dir = tmp_path / "ch01"
    in_dir.mkdir()
    s1 = np.full((600, 400, 3), 255, dtype=np.uint8)
    _draw_textured_block(s1, 0, 260, (40, 40, 60))    # complete top panel
    _draw_textured_block(s1, 340, 600, (90, 60, 40))  # split panel top half
    s2 = np.full((500, 400, 3), 255, dtype=np.uint8)
    _draw_textured_block(s2, 0, 260, (90, 60, 40))    # split panel bottom half
    _draw_textured_block(s2, 340, 500, (60, 90, 40))  # too short? Wait >= 220px
    cv2.imwrite(str(in_dir / "001.png"), s1)
    cv2.imwrite(str(in_dir / "002.png"), s2)

    manifest = slice_chapter(in_dir, tmp_path / "out", chapter_id="ch01")
    # Expect stitched panel (~520px tall) instead of two chopped ~260px fragments
    assert len(manifest.panels) == 2
    assert manifest.panels[1].height >= 500
    assert len(manifest.panels[1].source_files) == 2

def test_internal_sub_panel_split_and_blank_filter(tmp_path: Path):
    in_dir = tmp_path / "ch02"
    in_dir.mkdir()
    # Ultra-tall strip (h/w = 3.2 > 2.8) with crisp solid white internal divider spanning 100% width
    s = np.full((1280, 400, 3), 255, dtype=np.uint8)
    _draw_textured_block(s, 0, 580, (30, 30, 50))
    _draw_textured_block(s, 610, 1280, (50, 30, 30))
    cv2.imwrite(str(in_dir / "001.png"), s)
    # Blank strip must be skipped (edge_density < 0.45)
    cv2.imwrite(str(in_dir / "002.png"), np.full((500, 400, 3), 255, dtype=np.uint8))

    manifest = slice_chapter(in_dir, tmp_path / "out", chapter_id="ch02")
    assert len(manifest.panels) == 2
    assert (tmp_path / "out" / "sheets" / "sheet_01.jpg").exists()
    assert (tmp_path / "out" / "panel_manifest.json").exists()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_slicer.py -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `slicer.py`**

Use a sliding strip buffer so when `strip_n` bottom row has `row_std >= 6.0` and `strip_n+1` top row has `row_std >= 6.0` (and widths match), stitch vertically before emitting the panel; flush completed panels immediately to keep RAM low. Gutter rule: `row_std < 6.0`, min gutter thickness `>= 6px`, min panel height `>= 220px`. Internal sub-panel split for panels with `h/w > 2.8` and an internal band (`>= 10px` thick) where `>= 90%` of row width has low variance. Blank filter: skip panels whose Canny edge mean `< 0.45`. Save full panels, `<= 1024px` director copies, readable `2×2` contact sheets with ID+size badge, and `panel_manifest.json`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_slicer.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/manhwa_recap/slicer.py tests/test_slicer.py
git commit -m "feat: add smart panel slicer with cross-file stitching and 4-up sheets"
```

---

### Task 4: Multi-Chapter Scene Director, Glossary & Pronunciations

**Files:**
- Create: `src/manhwa_recap/director.py`
- Test: `tests/test_director.py`

**Interfaces:**
- Consumes: `manhwa_recap.models.PanelManifest`, `manhwa_recap.models.BeatSheet`, `manhwa_recap.models.Beat`
- Produces:
  - `load_pronunciations(series_dir: Path | None, extra_path: Path | None = None, beat_sheet: BeatSheet | None = None) -> dict[str, str]`
  - `apply_pronunciations(text: str, mapping: dict[str, str]) -> str`
  - `strip_tone_tags(text: str) -> str`
  - `export_readable_script(beat_sheet: BeatSheet, out_path: Path) -> Path`
  - `validate_beat_sheet(beat_sheet: BeatSheet, manifest: PanelManifest) -> list[str]`
  - `export_director_prompt(manifest: PanelManifest, out_dir: Path, series_context: str = "", prev_recap: str = "") -> Path`
  - `direct_with_gemini(manifest: PanelManifest, api_key: str, model: str = "gemini-2.5-flash", series_context: str = "", prev_recap: str = "", batch_size: int = 40) -> BeatSheet`

- [ ] **Step 1: Write the failing test**

```python
from pathlib import Path
from manhwa_recap.models import Beat, BeatSheet, PanelInfo, PanelManifest
from manhwa_recap.director import (
    apply_pronunciations,
    strip_tone_tags,
    validate_beat_sheet,
    export_readable_script,
)

def test_pronunciations_word_boundary_and_case_insensitive():
    text = "Pyo Wol fights pyo wol's shadow. Myopic stays untouched."
    out = apply_pronunciations(text, {"Pyo Wol": "Pyoh Wohl", "Pyo": "Pyoh"})
    assert "Pyoh Wohl fights Pyoh Wohl's shadow." in out
    assert "Myopic" in out

def test_strip_tone_tags_keeps_spoken_words():
    assert strip_tone_tags("[whispering] Stay still. [pause] Now strike!") == "Stay still. Now strike!"

def test_validate_beatsheet_catches_missing_and_out_of_order_panels():
    manifest = PanelManifest(
        chapter_id="ch01",
        panels=[
            PanelInfo(id="001_01", path="a.jpg", width=800, height=1000, source_files=["001.webp"]),
            PanelInfo(id="001_02", path="b.jpg", width=800, height=1000, source_files=["001.webp"]),
            PanelInfo(id="001_03", path="c.jpg", width=800, height=1000, source_files=["001.webp"]),
        ],
    )
    bs_bad = BeatSheet(
        series_title="S", chapter_id="ch01", chapter_recap="",
        beats=[Beat(id="b01", panels=["001_02", "001_01"], text="Hi.", mood="calm")],
    )
    errs = validate_beat_sheet(bs_bad, manifest)
    assert any("missing" in e.lower() for e in errs)
    assert any("order" in e.lower() for e in errs)

def test_export_readable_script_strips_tags(tmp_path: Path):
    bs = BeatSheet(
        series_title="Reaper", chapter_id="ch01", chapter_recap="Done.",
        beats=[Beat(id="b01", panels=["001_01"], text="[intense] They found him.", mood="tense")],
    )
    p = export_readable_script(bs, tmp_path / "script.txt")
    content = p.read_text(encoding="utf-8")
    assert "[intense]" not in content and "They found him." in content
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_director.py -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `director.py`**

Implement word-boundary regex replacement sorting longest keys first (`apply_pronunciations`), bracket tag stripper (`\[[a-zA-Z0-9_\s-]+\]`), strict reading-order/coverage validator (`validate_beat_sheet`), clean script exporter (`export_readable_script`), `prep-prompt` writer (`director_prompt.txt` referencing `sheets/sheet_XX.jpg`), and `direct_with_gemini` using `google-genai` sending labeled individual `director_panels/` images in batches of `<= 40` with rolling `chapter_recap` and `series_context.md`, retrying once on validation errors. Raise a clear actionable error when `GEMINI_API_KEY` is missing.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_director.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/manhwa_recap/director.py tests/test_director.py
git commit -m "feat: add multi-chapter scene director, glossary, and pronunciation map"
```

---

### Task 5: Pluggable TTS Providers & BYO Audio Alignment

**Files:**
- Create: `src/manhwa_recap/tts.py`
- Create: `src/manhwa_recap/align.py`
- Test: `tests/test_tts_align.py`

**Interfaces:**
- Consumes: `manhwa_recap.models.BeatSheet`, `manhwa_recap.models.PanelManifest`, `manhwa_recap.models.WordTiming`, `manhwa_recap.models.TimelineSegment`, `manhwa_recap.director.apply_pronunciations`, `manhwa_recap.director.strip_tone_tags`
- Produces:
  - `tts.py`: `SynthesizedBeat` dataclass (`beat_id: str`, `audio_path: Path`, `pcm: np.ndarray` shape `(2, N)` float32 @ `44100`, `duration_s: float`, `words: list[WordTiming]`), `synthesize_chapter(beat_sheet: BeatSheet, cache_dir: Path, provider: str = "edge", voice: str | None = None, pronunciations: dict[str, str] | None = None, api_keys: dict[str, str] | None = None) -> list[SynthesizedBeat]`, `list_voices(provider: str) -> list[str]`, `decode_audio_stereo_44k(path: Path, trim_silence: bool = True) -> tuple[np.ndarray, float]`
  - `align.py`: `align_byo_audio(audio_path: Path, beat_sheet: BeatSheet, model_size: str = "base.en", transcribed_words: list[WordTiming] | None = None) -> list[tuple[str, float, float, list[WordTiming]]]`, `build_timeline(beat_sheet: BeatSheet, manifest: PanelManifest, beat_durations: list[tuple[str, float, float]], fps: int = 24, trans_frames: int = 6, min_panel_frames: int = 24) -> list[TimelineSegment]`

- [ ] **Step 1: Write the failing test**

```python
import numpy as np
from manhwa_recap.models import Beat, BeatSheet, PanelInfo, PanelManifest, WordTiming
from manhwa_recap.align import align_byo_audio, build_timeline

def test_byo_alignment_skipped_line_and_pause(tmp_path):
    # User ad-libbed/skipped middle beat b02 and paused 4 seconds before b03
    bs = BeatSheet(
        series_title="S", chapter_id="ch01", chapter_recap="",
        beats=[
            Beat(id="b01", panels=["p1"], text="A deadly manhunt begins.", mood="tense"),
            Beat(id="b02", panels=["p2"], text="Shadows sweep the valley.", mood="tense"),
            Beat(id="b03", panels=["p3"], text="Pyo Wol hides silently.", mood="reveal"),
        ],
    )
    fake_words = [
        WordTiming(text="A", start=0.2, end=0.35),
        WordTiming(text="deadly", start=0.35, end=0.7),
        WordTiming(text="manhunt", start=0.7, end=1.1),
        WordTiming(text="begins", start=1.1, end=1.5),
        # 4.0s pause; b02 skipped entirely
        WordTiming(text="Pyo", start=5.5, end=5.8),
        WordTiming(text="Wol", start=5.8, end=6.1),
        WordTiming(text="hides", start=6.1, end=6.5),
        WordTiming(text="silently", start=6.5, end=7.0),
    ]
    aligned = align_byo_audio(tmp_path / "dummy.wav", bs, transcribed_words=fake_words)
    assert len(aligned) == 3
    starts = [a[1] for a in aligned]
    ends = [a[2] for a in aligned]
    # Strictly monotonic and b03 locks accurately to 5.5s
    assert starts[0] <= ends[0] <= starts[1] <= ends[1] <= starts[2] < ends[2]
    assert abs(starts[2] - 5.5) < 0.25

def test_build_timeline_zero_drift_one_hour_scale():
    panels = [PanelInfo(id=f"p{i}", path=f"{i}.jpg", width=800, height=1800 if i % 2 == 0 else 800, source_files=["001.webp"]) for i in range(600)]
    manifest = PanelManifest(chapter_id="arc", panels=panels)
    beats = [Beat(id=f"b{i}", panels=[f"p{2*i}", f"p{2*i+1}"], text="Line.", mood="calm") for i in range(300)]
    bs = BeatSheet(series_title="Arc", chapter_id="arc", chapter_recap="", beats=beats)
    durs = [(f"b{i}", i * 12.0, 12.0) for i in range(300)]  # 3600s = 1 hour
    segs = build_timeline(bs, manifest, durs, fps=24, trans_frames=6, min_panel_frames=24)
    total_end_s = (segs[-1].start_frame + segs[-1].n_frames) / 24.0
    assert abs(total_end_s - 3600.0) <= 0.10
    assert all(s.n_frames >= 24 for s in segs)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_tts_align.py -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `tts.py` and `align.py`**

In `tts.py`: implement cached synthesis for `edge` (`edge-tts`, `boundary="WordBoundary"` with character-weighted fallback, strips `[tag]` hints), `elevenlabs` (REST API with timestamps endpoint fallback), `fish` (REST API keeping `[tag]` cues), and `kokoro` (optional `kokoro-onnx`). Always apply `apply_pronunciations` strictly to the text sent to TTS. Decode all audio via `PyAV` `AudioResampler(format="fltp", layout="stereo", rate=44100)` trimming near-silence (`abs < 0.004`) with `0.08s` edge pad.
In `align.py`: run local `faster-whisper` (`word_timestamps=True`) when `transcribed_words is None`; perform monotonic sliding-window token matching (`difflib.SequenceMatcher`) so skipped/ad-libbed beats interpolate smoothly between neighboring matched anchors without collapsing timestamps. Build `TimelineSegment`s proportionally (`card`: `0.75×`, tall `h/w >= 1.80`: `1.45×`, standard: `1.0×`), accounting precisely for `trans_frames = 6` overlap.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_tts_align.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/manhwa_recap/tts.py src/manhwa_recap/align.py tests/test_tts_align.py
git commit -m "feat: add pluggable TTS providers, faster-whisper BYO alignment, and zero-drift timeline"
```

---

### Task 6: Serialized ONNX Layer Prep & Flat Speech-Bubble Protector

**Files:**
- Create: `src/manhwa_recap/bubble_mask.py`
- Create: `src/manhwa_recap/onnx_layers.py`
- Test: `tests/test_onnx_layers.py`

**Interfaces:**
- Consumes: `manhwa_recap.models.PanelManifest`, `manhwa_recap.config.MODELS_DIR`, `manhwa_recap.config.CACHE_DIR`
- Produces:
  - `bubble_mask.py`: `detect_bubble_mask(bgr: np.ndarray, onnx_session=None) -> np.ndarray` (uint8 `0/255` mask of flat-protected speech bubbles & text)
  - `onnx_layers.py`: `MODEL_REGISTRY: dict[str, dict]`, `select_providers(device: str = "auto") -> list[str]`, `classify_panel(bgr: np.ndarray, fg_cov: float, is_card_hint: bool = False) -> Literal["card", "fg_bg", "depth_only"]`, `ensure_model(key: str, progress_cb=None) -> Path`, `prepare_chapter_layers(manifest: PanelManifest, cache_dir: Path, card_ids: set[str] | None = None, fast_inpaint: bool = False, hq_seg: bool = False, device: str = "auto", progress_cb=None) -> dict[str, dict]`

- [ ] **Step 1: Write the failing test**

```python
import cv2
import numpy as np
from manhwa_recap.bubble_mask import detect_bubble_mask
from manhwa_recap.onnx_layers import classify_panel, select_providers

def test_bubble_mask_protects_white_oval_with_text():
    img = np.full((600, 500, 3), (45, 50, 70), dtype=np.uint8)
    cv2.ellipse(img, (250, 140), (140, 65), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(img, (250, 140), (140, 65), 0, 0, 360, (10, 10, 10), 4)
    cv2.putText(img, "FIND HIM!", (160, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (10, 10, 10), 3)
    mask = detect_bubble_mask(img)
    assert mask.shape == (600, 500)
    assert mask[140, 250] == 255  # bubble interior protected
    assert mask[480, 250] == 0    # dark art background unprotected

def test_classify_panel_rules():
    art = np.random.default_rng(1).integers(0, 255, (400, 400, 3), dtype=np.uint8)
    assert classify_panel(art, fg_cov=0.0, is_card_hint=True) == "card"
    assert classify_panel(art, fg_cov=0.35) == "fg_bg"
    assert classify_panel(art, fg_cov=0.02) == "depth_only"
    assert classify_panel(art, fg_cov=0.92) == "depth_only"

def test_select_providers_cpu_override():
    assert select_providers("cpu") == ["CPUExecutionProvider"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_onnx_layers.py -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `bubble_mask.py` and `onnx_layers.py`**

In `bubble_mask.py`: use `comic-text-detector` ONNX when present, otherwise bright-enclosed contour + dark-text-stroke interior heuristic (always returning `0/255` `uint8` mask).
In `onnx_layers.py`: register `depth_anything_v2_small_q.onnx`, `isnetis.onnx`, optional `birefnet_lite.onnx`, `lama_fp32.onnx`, and optional `comic_text_detector.onnx` with SHA-256 verification and streaming download progress. Run **strictly sequentially** (Pass 1: Depth → `del sess; gc.collect()` → Pass 2: Seg → unload → Pass 3: Bubble mask → unload → Pass 4: LaMa on padded crop around `fg_bg` hole excluding `bubble_mask`, with `--fast-inpaint` OpenCV `INPAINT_NS` fallback) so peak RAM stays `< 3.5 GB`. Verify depth polarity (`fg_mean > bg_mean`, flipping `255 - depth` if inverted). Cache per content hash in `cache_dir`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_onnx_layers.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/manhwa_recap/bubble_mask.py src/manhwa_recap/onnx_layers.py tests/test_onnx_layers.py
git commit -m "feat: add sequential ONNX layer cache and flat speech-bubble protector"
```

---

### Task 7: Zero-Mosaic 9:16 Framing, `ModernGL` Renderer, CPU Fallback & VFX

**Files:**
- Create: `src/manhwa_recap/framing.py`
- Create: `src/manhwa_recap/vfx.py`
- Create: `src/manhwa_recap/renderer_gl.py`
- Create: `src/manhwa_recap/renderer_cpu.py`
- Test: `tests/test_framing_render.py`

**Interfaces:**
- Consumes: `manhwa_recap.models.TimelineSegment`
- Produces:
  - `framing.py`: `classify_framing(width: int, height: int, is_card: bool = False) -> Literal["card", "tall_pan", "near_fill", "short_wide"]`, `group_stacked_short_panels(segments: list[TimelineSegment]) -> list[list[TimelineSegment]]`, `capped_pan_travel(panel_h: int, view_h: int, dur_s: float, out_w: int = 1080) -> tuple[float, float]`, `build_stacked_strip(images: list[np.ndarray], out_w: int, gutter_px: int = 18) -> np.ndarray`
  - `vfx.py`: `ImpactCooldown` (`can_flash(time_s: float) -> bool`, `record_flash(time_s: float) -> None`, `cooldown_s: float = 10.0`), `apply_vfx(frame: np.ndarray, vfx_name: str, local_t: float, global_t: float, u: float, impact_guard: ImpactCooldown) -> np.ndarray`
  - `renderer_gl.py` / `renderer_cpu.py`: `create_renderer(width: int, height: int, mode: str, backend: str = "auto") -> Renderer` exposing `render_panel_frame(...) -> np.ndarray` (RGB24 `(H, W, 3)` uint8) and `close() -> None`

- [ ] **Step 1: Write the failing test**

```python
import numpy as np
from manhwa_recap.framing import classify_framing, capped_pan_travel, build_stacked_strip
from manhwa_recap.vfx import ImpactCooldown
from manhwa_recap.renderer_gl import create_renderer

def test_zero_mosaic_framing_thresholds():
    assert classify_framing(800, 1800) == "tall_pan"       # h/w = 2.25 >= 1.80
    assert classify_framing(800, 1200) == "near_fill"      # h/w = 1.50 in [1.38, 1.80)
    assert classify_framing(800, 600) == "short_wide"      # h/w = 0.75 < 1.38
    assert classify_framing(800, 400, is_card=True) == "card"

def test_pan_speed_capped_at_380px_per_sec_at_1080w():
    y0, y1 = capped_pan_travel(panel_h=4000, view_h=1920, dur_s=2.0, out_w=1080)
    assert (y1 - y0) / 2.0 <= 380.5

def test_stacked_strip_uses_solid_deep_ink_gutter():
    a = np.full((300, 400, 3), 200, dtype=np.uint8)
    b = np.full((300, 400, 3), 180, dtype=np.uint8)
    st = build_stacked_strip([a, b], out_w=1080, gutter_px=18)
    assert st.shape[1] == 1080
    # Middle gutter row is crisp solid #09090d (BGR: 13, 9, 9)
    mid_y = int(round(300 * (1080 / 400))) + 9
    assert tuple(st[mid_y, 540]) == (13, 9, 9)

def test_wcag_impact_flash_cooldown():
    guard = ImpactCooldown(cooldown_s=10.0)
    assert guard.can_flash(1.0) is True
    guard.record_flash(1.0)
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_framing_render.py -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `framing.py`, `vfx.py`, `renderer_gl.py`, and `renderer_cpu.py`**

Implement zero-mosaic framing exactly as specified: NO downscaled pixelated blur anywhere! Tall panels pan full width capped at `380 px/s` at `1080w` (scaled proportionally at `720w`). `near_fill` scales gently (`1.12×–1.28×` max, trimming `<= 12%` per side) centered on subject. Consecutive `short_wide` panels inside a beat auto-stack onto a solid `#09090d` gutter (`18px` at `1080w`); standalone `short_wide` panels frame crisply on solid `#09090d` with a subtle 1px hairline border (`#2a2a36`) and gentle dark vignette. `ModernGL` implements fast `recap` shader + `cinematic` 4-tap depth parallax occlusion, FG cutout breathing/wind-wave, and **unwarped 2D `bubble_mask` overlay pass**. OpenCV CPU renderer mirrors both paths identically when GL fails or `--renderer cpu` is passed.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_framing_render.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/manhwa_recap/framing.py src/manhwa_recap/vfx.py src/manhwa_recap/renderer_gl.py src/manhwa_recap/renderer_cpu.py tests/test_framing_render.py
git commit -m "feat: add zero-mosaic 9:16 framing, ModernGL shaders, CPU fallback, and WCAG VFX"
```

---

### Task 8: Punctuation-Aware Captions, `.srt` Export & Sidechain Audio Mastering

**Files:**
- Create: `src/manhwa_recap/captions.py`
- Create: `src/manhwa_recap/audio.py`
- Test: `tests/test_captions_audio.py`

**Interfaces:**
- Consumes: `manhwa_recap.models.WordTiming`, `manhwa_recap.models.CaptionChunk`
- Produces:
  - `captions.py`: `remap_display_words(display_text: str, spoken_words: list[WordTiming]) -> list[WordTiming]`, `chunk_captions(words: list[WordTiming], max_words: int = 6, max_chars: int = 28) -> list[CaptionChunk]`, `write_srt(chunks: list[CaptionChunk], out_path: Path) -> Path`, `CaptionRenderer` (`stamp(frame_rgb: np.ndarray, time_s: float, karaoke: bool = True) -> np.ndarray`)
  - `audio.py`: `synthesize_sfx(cue: str, sr: int = 44100) -> np.ndarray`, `load_and_loop_bgm(bgm_path: Path | None, duration_s: float, mood: str = "tense", sr: int = 44100) -> np.ndarray`, `master_audio_mix(voice_stereo: np.ndarray, bgm_stereo: np.ndarray, sfx_events: list[tuple[float, str]], sr: int = 44100) -> np.ndarray`

- [ ] **Step 1: Write the failing test**

```python
import numpy as np
from pathlib import Path
from manhwa_recap.models import WordTiming
from manhwa_recap.captions import remap_display_words, chunk_captions, write_srt
from manhwa_recap.audio import master_audio_mix

def test_caption_chunking_breaks_on_sentence_punctuation():
    words = [
        WordTiming(text="He", start=0.0, end=0.2),
        WordTiming(text="runs.", start=0.2, end=0.5),
        WordTiming(text="In", start=0.6, end=0.8),
        WordTiming(text="silence.", start=0.8, end=1.2),
    ]
    chunks = chunk_captions(words, max_words=6, max_chars=28)
    assert [c.text for c in chunks] == ["He runs.", "In silence."]

def test_caption_chunking_token_count_mismatch():
    # Display "Pyo Wol strikes." (3 tokens) vs spoken "Pyo-Wol strikes" or extra split tokens (4 tokens)
    spoken = [
        WordTiming(text="em", start=0.0, end=0.2),
        WordTiming(text="see", start=0.2, end=0.45),
        WordTiming(text="Pyoh", start=0.5, end=0.75),
        WordTiming(text="Wohl", start=0.75, end=1.0),
    ]
    remapped = remap_display_words("MC Pyo", spoken)
    assert [w.text for w in remapped] == ["MC", "Pyo"]
    assert abs(remapped[0].start - 0.0) < 1e-3 and abs(remapped[-1].end - 1.0) < 1e-3

def test_write_srt_format(tmp_path: Path):
    chunks = chunk_captions([WordTiming(text="Hello", start=1.25, end=1.75), WordTiming(text="world.", start=1.75, end=2.4)])
    p = write_srt(chunks, tmp_path / "out.srt")
    txt = p.read_text(encoding="utf-8")
    assert "00:00:01,250 --> 00:00:02,400" in txt and "Hello world." in txt

def test_master_audio_ducks_bgm_and_limits_peak():
    sr = 44100
    voice = np.zeros((2, sr * 2), dtype=np.float32)
    voice[:, sr:] = 0.5  # speaking in second half only
    bgm = np.full((2, sr * 2), 0.3, dtype=np.float32)
    mix = master_audio_mix(voice, bgm, sfx_events=[(1.2, "impact")], sr=sr)
    assert mix.shape == (2, sr * 2)
    assert float(np.max(np.abs(mix))) <= 0.90  # <= -1 dBFS limiter
    # Check ducking happened on bgm-only mix via comparing residual
    duck_only = master_audio_mix(np.zeros_like(voice), bgm, sfx_events=[], sr=sr)
    assert float(np.abs(duck_only[:, sr + 20000]).mean()) > 0.1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_captions_audio.py -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `captions.py` and `audio.py`**

`remap_display_words` maps display tokens proportionally across the total spoken span when token counts differ (keeping exact start/end bounds). `chunk_captions` breaks immediately at `.`, `!`, `?`, `—` and prefers breaking at `,`, `;`, `:`, respecting `max_words=6` and `max_chars=28`. `CaptionRenderer` caches pill bitmaps centered in the lower-third safe zone (`y = 76%–86%`, width `<= 84%`), supporting active-word highlight tint and `90ms` fade. `audio.py` builds procedural BGM or loops `--bgm` smoothly with crossfade, applies smooth `~180ms` envelope `65%` sidechain ducking while voice is active, adds crisp procedural `impact`/`whoosh`/`slash`/`riser`, and soft-limits peak to `0.89` (`-1 dBFS`).

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_captions_audio.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/manhwa_recap/captions.py src/manhwa_recap/audio.py tests/test_captions_audio.py
git commit -m "feat: add punctuation-aware captions, SRT export, and sidechain audio mastering"
```

---

### Task 9: QSV/x264 `PyAV` Encoder, Checkpointed Multi-Chapter Pipeline & CLI

**Files:**
- Create: `src/manhwa_recap/encoder.py`
- Create: `src/manhwa_recap/pipeline.py`
- Create: `src/manhwa_recap/cli.py`
- Create: `drop_chapter.bat`
- Test: `tests/test_pipeline_cli.py`

**Interfaces:**
- Consumes: Tasks 1–8 modules
- Produces:
  - `encoder.py`: `probe_h264_encoder(preferred: str = "auto") -> str` (`"h264_qsv"` or `"libx264"`), `verify_segment_file(path: Path) -> bool`, `concat_segments_mux_audio(segment_paths: list[Path], audio_stereo: np.ndarray, out_mp4: Path, sr: int = 44100, faststart: bool = True) -> Path`, `StreamingVideoWriter`
  - `pipeline.py`: `ProgressEvent` dataclass, `run_pipeline(cfg: RenderConfig, progress_cb=None, cancel_event=None) -> Path`
  - `cli.py`: `main()` supporting `ui`, `render`, `prep-prompt`, `sources`, `voices`

- [ ] **Step 1: Write the failing test**

```python
import cv2
import numpy as np
from pathlib import Path
from manhwa_recap.encoder import probe_h264_encoder, verify_segment_file, StreamingVideoWriter
from manhwa_recap.models import Beat, BeatSheet, RenderConfig
from manhwa_recap.pipeline import run_pipeline

def test_encoder_qsv_probe_fallback_to_x264(monkeypatch):
    monkeypatch.setattr("manhwa_recap.encoder._try_qsv_one_frame", lambda: False)
    assert probe_h264_encoder("auto") == "libx264"
    assert probe_h264_encoder("x264") == "libx264"

def test_resume_rebuilds_corrupt_segment_only(tmp_path: Path):
    good = tmp_path / "ch01.mp4"
    w = StreamingVideoWriter(good, 360, 640, fps=24, codec="libx264", fast=True)
    for _ in range(12):
        w.write_frame(np.full((640, 360, 3), 50, dtype=np.uint8))
    w.close()
    assert verify_segment_file(good) is True

    bad = tmp_path / "ch02.mp4"
    bad.write_bytes(b"truncated-not-an-mp4")
    assert verify_segment_file(bad) is False

def test_end_to_end_recap_smoke_render(tmp_path: Path, monkeypatch):
    # Minimal 2-panel synthetic chapter rendered with fake TTS & zero network
    ch = tmp_path / "ch01"
    ch.mkdir()
    img = np.full((900, 400, 3), 40, dtype=np.uint8)
    cv2.rectangle(img, (40, 40), (360, 860), (200, 120, 60), 6)
    cv2.imwrite(str(ch / "001.png"), img)
    script = tmp_path / "beats.json"
    bs = BeatSheet(
        series_title="Smoke", chapter_id="ch01", chapter_recap="",
        beats=[Beat(id="b01", panels=["001_01"], text="Smoke test line.", mood="calm")],
    )
    script.write_text(bs.model_dump_json(), encoding="utf-8")

    out_mp4 = tmp_path / "out.mp4"
    cfg = RenderConfig(source=str(ch), output=str(out_mp4), mode="recap", fast=True, script_path=str(script), encoder="x264", renderer="cpu")
    from manhwa_recap.tts import SynthesizedBeat
    monkeypatch.setattr(
        "manhwa_recap.pipeline.synthesize_chapter",
        lambda *a, **k: [SynthesizedBeat("b01", tmp_path / "a.wav", np.zeros((2, 44100), dtype=np.float32), 1.0, [])],
    )
    result = run_pipeline(cfg)
    assert result.exists() and verify_segment_file(result)
    assert result.with_suffix(".srt").exists()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_pipeline_cli.py -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `encoder.py`, `pipeline.py`, `cli.py`, and `drop_chapter.bat`**

`probe_h264_encoder` runs a tiny 1-frame `PyAV` sanity encode when `preferred in ("auto", "qsv")`, caching the result and falling back cleanly to `libx264`. `verify_segment_file` opens with `av.open`, checks video stream exists and at least 1 frame decodes cleanly. `pipeline.py` orchestrates Stages 0–6 sequentially per chapter, saving atomic checkpoint segments (`work/segments/chXX.mp4` + `.meta.json`), honoring `cancel_event`, resuming intact segments on `--resume`, and concatenating all segments with unified mastered audio into one continuous MP4 + `.srt`. `cli.py` exposes `ui`, `render`, `prep-prompt`, `sources`, and `voices` flags matching the spec verbatim. `drop_chapter.bat` runs `manhwa-recap render "%~1"` with a friendly pause on exit.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_pipeline_cli.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/manhwa_recap/encoder.py src/manhwa_recap/pipeline.py src/manhwa_recap/cli.py drop_chapter.bat tests/test_pipeline_cli.py
git commit -m "feat: add QSV/x264 PyAV encoder, checkpointed pipeline, and CLI"
```

---

### Task 10: Clean Local Studio App UI & Final Integration Check

**Files:**
- Create: `src/manhwa_recap/ui/__init__.py`
- Create: `src/manhwa_recap/ui/server.py`
- Create: `src/manhwa_recap/ui/static/index.html`
- Create: `launch_app.bat`
- Test: `tests/test_ui_server.py`

**Interfaces:**
- Consumes: `manhwa_recap.pipeline.run_pipeline`, `manhwa_recap.sources.SourceRegistry`, `manhwa_recap.config.load_env_keys`, `manhwa_recap.config.save_env_keys`, `manhwa_recap.config.mask_secret`, `manhwa_recap.tts.list_voices`
- Produces:
  - `ui/server.py`: `create_app() -> FastAPI` (routes: `GET /`, `GET /api/sources`, `GET /api/voices/{provider}`, `GET /api/settings`, `POST /api/settings`, `POST /api/upload`, `POST /api/render`, `GET /api/jobs/{job_id}/events` SSE, `POST /api/jobs/{job_id}/cancel`, `GET /api/jobs/{job_id}/video`, `POST /api/open-folder`), `launch_ui(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None`

- [ ] **Step 1: Write the failing test**

```python
from fastapi.testclient import TestClient
from manhwa_recap.ui.server import create_app

def test_ui_index_and_sources_endpoints():
    client = TestClient(create_app())
    r = client.get("/")
    assert r.status_code == 200 and "Manhwa Recap Studio" in r.text
    s = client.get("/api/sources")
    assert s.status_code == 200
    ids = [item["id"] for item in s.json()["sources"]]
    assert {"local_folder", "archive", "opds"}.issubset(set(ids))

def test_settings_never_return_plaintext_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("MANHWA_RECAP_ENV_PATH", str(tmp_path / ".env"))
    client = TestClient(create_app())
    res = client.post("/api/settings", json={"GEMINI_API_KEY": "AIzaSySecretKey9999"})
    assert res.status_code == 200
    got = client.get("/api/settings").json()
    assert "SecretKey" not in str(got)
    assert got["GEMINI_API_KEY"]["configured"] is True
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_ui_server.py -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `ui/server.py`, `ui/static/index.html`, and `launch_app.bat`**

Read `modern-web-guidance`, `impeccable/reference/craft-floor.md`, and `emil-design-eng` before authoring `index.html`. Build a crisp, focused dark-first studio UI (no NLE bloat, zero external CDN dependencies beyond system fonts, responsive layout, `prefers-reduced-motion`, explicit `transform`/`background-color`/`border-color` transitions, `:active { transform: scale(0.97); }`, hover gated behind `@media (hover: hover) and (pointer: fine)`):
- Source selector (local folder, multi-chapter series, `.cbz`/`.zip`, OPDS, installed plugins)
- Mode toggle (`Recap — Fast 1-Hour` vs `Cinematic 2.5D`)
- Quality (`1080×1920` vs `720×1280 Fast`), Encoder (`Auto QSV / x264`), Captions & Active-word highlight toggles
- Script & Voiceover section (Auto-generate via Gemini / Export `script.txt` / Upload `beats.json` / TTS provider selector / **Drag-and-drop BYO voiceover MP3/WAV** / Pronunciation dictionary editor / BGM picker)
- Collapsible Settings drawer saving masked API keys locally to `.env`
- Live SSE progress bar (stage, chapter/panel `X/Y`, elapsed & ETA, Cancel button) + inline `<video>` preview + "Open Output Folder" button.
- Create `launch_app.bat` running `manhwa-recap ui`.

- [ ] **Step 4: Run full test suite & verify pass**

Run: `pytest -v`
Expected: All tests across all 10 test modules PASS.

- [ ] **Step 5: Commit**

```bash
git add src/manhwa_recap/ui launch_app.bat tests/test_ui_server.py
git commit -m "feat: add local FastAPI studio app UI and Windows launcher"
```

---

## Self-Review Summary

- **Spec coverage:** Every stage (0–6), locked decision (9:16 only, never auto-cut, `recap` + `cinematic`, zero-mosaic framing, flat bubble protection, BYO `faster-whisper` sync, ElevenLabs/Fish/Kokoro/Edge, `h264_qsv` + `ModernGL` + CPU fallback, checkpointed `--resume`, detachable `ChapterSource` plugins, local FastAPI studio UI + CLI + `.bat` launchers) maps to a dedicated task.
- **Type & interface consistency:** Shared Pydantic models live in Task 1 (`models.py`), `ChapterSource`/`SourceRegistry` in Task 2, `SynthesizedBeat`/`build_timeline` in Task 5, `create_renderer` in Task 7, `CaptionRenderer`/`master_audio_mix` in Task 8, `run_pipeline` in Task 9, and `create_app` in Task 10.
- **Review Focus pinned:** All 5 failure modes have explicit unit tests in Tasks 3, 5, 7, 8, and 9.
