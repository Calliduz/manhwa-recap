# Local 9:16 Manhwa Animation & Recap Studio — Design Spec

**Date:** 2026-12-27
**Status:** Approved (updated with zero-mosaic 9:16 framing)
**Project path:** `C:\Users\Juztyne\Desktop\Repositories\manhwa-recap`

---

## 1. Intent and Why

Turn any local manhwa/webtoon chapter — or an entire multi-chapter series arc for **1-hour+ recap videos** — into a smooth, polished, narrated **9:16 vertical MP4** locally, with **no Blender**, **no local video-generation GPU**, and **\$0 to ~\$0.03 per chapter** (plus optional ElevenLabs or Bring-Your-Own voiceover).

Validated across two spikes on the user's real *Reaper of the Drifting Moon* chapter (`002.webp`–`006.webp`, 31 story panels) running locally on an **Intel Core i3-8145U / Intel UHD Graphics 620**:
- CPU ONNX depth (`depth_anything_v2_small_q.onnx`) + anime character segmentation (`isnetis.onnx`) processed all 31 panels in ~2 minutes.
- A full audio-locked, narrated 9:16 MP4 (`720×1280`, 24 fps, 93.58s, 13.65 MB) with `edge-tts`, word-synced captions, sidechain-ducked ambiance, and SFX rendered cleanly via OpenCV + `PyAV` in ~6m 49s.
- Adding a fast **`recap` mode** (skipping heavy per-panel AI cutouts/inpainting) paired with **`ModernGL` GPU shaders** and **Intel QuickSync (`h264_qsv`, confirmed available in `PyAV 19.0.2`)** makes **1-hour+ multi-chapter recaps** genuinely practical on modest laptops.

---

## 2. Locked-In Product Decisions

- **Format:** Strictly **9:16 vertical only** (`1080×1920` default, `720×1280` `--fast` draft), `24 fps`. Never auto-cut or split into parts — always outputs **one continuous MP4 of any length** (single chapter or 1-hour+ multi-chapter recap).
- **Language:** English-translated chapters + English narration in v1.
- **Two Render Modes:**
  1. **`recap` (Fast 1-Hour Multi-Chapter Story Mode):** Smooth GPU-accelerated vertical webtoon pans, gentle dolly zooms, clean cross-dissolves, synced captions, voiceover, and ducked BGM — **no heavy per-panel ONNX cutouts, no `LaMa` inpainting, and no flashy VFX**. Built specifically to render 10–60+ minute recaps fast with zero warped speech bubbles.
  2. **`cinematic` (Full 2.5D FX Mode):** Full Depth Anything V2 + ISNet cutout + `LaMa` background inpainting + **flat-protected speech bubbles** (detected via lightweight bubble/text mask and composited crisp/unwarped in 2D over the moving 2.5D art) + mood VFX, brief impact flashes, and SFX.
- **Voiceover & Script Flexibility:** Script-first workflow with free `edge-tts` default, optional **ElevenLabs API**, `fish-audio`, offline `kokoro-onnx`, **and Bring-Your-Own audio import** (`MP3`/`WAV`) auto-synced to panels via local **`faster-whisper`**.
- **Interface:** Clean **local browser studio UI** (`manhwa-recap ui` / `launch_app.bat`) backed by a full scriptable **CLI** (`manhwa-recap render ...`).
- **Detachable Source Layer:** Built-in local folder, multi-chapter series folder, `.cbz`/`.zip`, and OPDS/self-hosted comic-server adapters (Komga / Kavita / Suwayomi), plus a clean detachable `ChapterSource` plugin interface so authorized custom sources can be snapped in without modifying core code.

---

## 3. Goals, Non-Goals, and Anti-Goals

### Goals
- **One-stop local studio:** Open the app, pick a chapter or multi-chapter series (or import via a source plugin), choose `Recap` or `Cinematic 2.5D`, export/edit script or import your own voiceover, hit Render, and get one polished 9:16 MP4 + `.srt` captions sidecar.
- **1-hour recap reliability:** Stream, render, and encode **one panel at a time** with incremental checkpoint caching so even a 25-chapter (~800 panel) 1-hour render stays under strict RAM limits and resumes cleanly if interrupted.
- **Accurate, faithful narration:** Multi-chapter Director keeps plot and character continuity across chapters via rolling recaps + optional `series_context.md`.
- **Zero-mosaic, sharp 9:16 framing:** Fill the 9:16 viewport crisply using tall vertical pans, gentle full-frame fill (`1.38 <= h/w < 1.80`), auto-stacked scrolling for consecutive short panels, and clean solid deep-ink letterbox framing (`#09090d`) for standalone wide close-ups — **never pixelated mosaic-blurred bars**.
- **Crisp, readable captions:** Punctuation-aware 3–6 word chunks (never crossing sentence boundaries), safe lower-third zone clear of Shorts/TikTok/Reels overlays, active-word highlight option, and `.srt` export.
- **Per-series pronunciation dictionary:** Fix manhwa name pronunciations for TTS without changing caption spelling (e.g., speak `"Pyoh Wohl"`, display `"Pyo Wol"`).

### Non-Goals (v1)
- No Blender, 3D modeling, or character rigging.
- No local video diffusion models (Wan/LTX/etc.) — target hardware has no discrete GPU.
- No full NLE multitrack timeline editor inside the UI (focused studio controls only).
- No 16:9 landscape export mode (9:16 only).
- No multi-column manga/Western comic 2D grid page parsing (vertical webtoon/manhwa strips only).
- No built-in scraping of copyrighted/pirate scanlation sites and no CAPTCHA, Cloudflare, or anti-bot bypass.
- No non-English narration/OCR in v1.
- No automated mid-panel logo/watermark erasure beyond skip-lists and clean edge crops.

### Anti-Goals (failures even if code runs)
- **Mosaic-blurred top/bottom bars** or pixelated downscaled filler bands around panels.
- **Over-cropping close-ups or wide panels** (chopping eyes/faces to fill 9:16).
- **Warped speech-bubble text** during 2.5D parallax moves in `cinematic` mode.
- **Hallucinated narration** contradicting the panels on screen.
- **Audio-video drift** over a 1-hour continuous timeline.
- **Visible background smear halos** behind moving foreground cutouts in `cinematic` mode.
- **OOM crashes or lost progress** mid-way through a multi-chapter render.
- **Seizure-unsafe flashing edits** in `cinematic` mode.

---

## 4. Constraints

- **Hardware baseline:** Windows 10/11, dual-core CPU (`i3-8145U`), integrated GPU (`Intel UHD Graphics 620`, OpenGL 3.3+, QuickSync `h264_qsv`), 8–16 GB RAM. Auto-use CUDA/DirectML when available; never require them.
- **Zero system `ffmpeg` dependency:** All decoding, resampling, and H.264/AAC encoding run through **`PyAV`**'s bundled FFmpeg libraries.
- **Streaming memory budget:** One panel decoded/rendered at a time (plus `TRANS_FRAMES = 6` tail buffer for cross-dissolves). Peak RAM target: `< 2.5 GB` during `recap`/render, `< 3.5 GB` during serialized `cinematic` ONNX prep.
- **Checkpointed long renders:** For multi-chapter runs, persist per-chapter rendered intermediate segments (`work/segments/chXX.mp4`) and concatenate seamlessly via `PyAV` stream copy/mux so a crash or cancel at Chapter 22 resumes without redoing Chapters 1–21.
- **Safety & platform defaults:**
  - WCAG 2.3.1 flash-safe impact frames in `cinematic` mode: `<= 110ms`, max 1 per scene, spaced `>= 10.0s` apart.
  - Caption safe zone: `y = 76%–86%`, centered inside `x = 8%–92%`, clear of mobile Shorts/Reels/TikTok UI chrome.
- **Cost target:** **\$0/chapter** on default free stack (Google AI Studio free tier + `edge-tts`); **~\$0.015–\$0.03/chapter** on paid Gemini Flash; optional paid TTS (`ElevenLabs` / `Fish Audio`) only when configured by user.

---

## 5. Approaches Considered

| Approach | Summary | Trade-offs | Decision |
| :--- | :--- | :--- | :--- |
| **1. Dual-Mode Local Engine (`recap` + `cinematic` 2.5D) + Local Studio UI** | Fast GPU `ModernGL` + `h264_qsv` `recap` mode for 1-hour multi-chapter stories, plus full ONNX depth/cutout/LaMa/flat-bubble `cinematic` mode for hype chapters. Local FastAPI browser UI + CLI + detachable `ChapterSource` plugins. | Characters stay in drawn poses (no invented limbs), **but** 100% faithful art, zero face drift, handles both 1-hour recaps and 90s 2.5D edits on an i3 laptop at \$0–\$0.03/ch. | **Picked** |
| **2. Full Cloud AI Video Generation (Kling / Veo / Wan APIs)** | Send panels to Image-to-Video APIs for full-motion sakuga. | Closest to *Northern Blade* full-motion edits, **but** \$6–\$20+/chapter (hundreds per 1-hour video), face drift on dialogue, heavy manual retries. | Rejected |
| **3. Hybrid 2.5D + Selective Cloud AI Climax Clips** | 2.5D engine + 5–10 cloud video clips per chapter. | Great ceiling for fight scenes, **but** adds billing, style-mismatch blending, and retry queues. | Deferred to v2 (`clip_override` hook reserved in `beats.json`) |

---

## 6. Architecture and Pipeline Stages

```text
[0] Detachable ChapterSource Plugin Layer
    (Local Folder / Series Arc | .cbz/.zip | OPDS/Komga/Kavita/Suwayomi | Custom plugins/)
        │
        ▼
[1] Ingestion & Smart Panel Slicer ──► panels/ + 4-up sheets + panel_manifest.json
    (cross-file stitch + internal sub-panel split + blank filter)
        │
        ▼
[2] Multi-Chapter Director & Script ─► beats.json + script.txt (rolling recap + glossary)
    (Gemini Flash API | --script manual | --export-prompt)
        │
        ▼
[3] Audio-First Voice & Alignment ───► audio.wav + word timestamps + locked frame plan
    (edge-tts | elevenlabs | fish-audio | kokoro-onnx | BYO MP3/WAV + faster-whisper)
        │
        ├── recap mode ──────────────────────────────────────────────┐
        │                                                            │
        ▼ (cinematic mode only)                                      ▼
[4] Serialized ONNX Layer Cache ─────► [5] 9:16 2.5D Compositor & Captions (ModernGL / CPU)
    (Depth V2 + ISNet + LaMa +             (zero-mosaic framing, protected flat bubbles,
     flat bubble/text protector)            auto-stack scroll / deep-ink frame, captions + .srt)
        │                                                            │
        └──────────────────────────────┬─────────────────────────────┘
                                       ▼
[6] Audio Mastering, QSV/x264 Encode & Chapter Join ──► <output>_9x16.mp4 + .srt
    (voice + sidechain-ducked BGM + SFX + resume checkpoints)
```

### Stage 0 — Detachable Source Plugin System (`sources/`)
- Clean Python protocol `ChapterSource`:
  - `id: str`, `label: str`
  - `list_chapters(uri: str) -> list[ChapterRef]`
  - `fetch_chapter(ref: ChapterRef, dest_dir: Path) -> Path`
- **Built-in default sources:**
  1. **`local_folder`:** Single chapter folder or multi-chapter series folder (`ch01/`, `ch02/`, …, natural-sorted).
  2. **`archive`:** `.cbz` / `.zip` chapter archives (single or folder of archives).
  3. **`opds`:** Standard OPDS 1.2/2.0 feed adapter for self-hosted/authorized libraries (e.g., Komga, Kavita, Suwayomi).
- **Plugin discovery:** Auto-loads optional third-party modules placed in `~/.manhwa-recap/plugins/` (or installed entry points `manhwa_recap.sources`) with zero changes to core pipeline code. The core engine never ships copyrighted-site scrapers or anti-bot/CAPTCHA bypasses.

### Stage 1 — Ingestion & Smart Panel Slicer
- Reads `.webp`, `.png`, `.jpg`, `.jpeg` sorted naturally (`002.webp` < `010.webp`).
- **Cross-file strip stitching:** Sliding seam buffer checks whether strip `N`'s bottom edge and strip `N+1`'s top edge are non-gutter; if so, stitches seamlessly before slicing so downloaded mid-panel cuts never chop a face. Preserves source lineage in `panel_manifest.json`.
- Splits across solid/low-variance horizontal gutters (`row_std < 6.0`, thickness `>= 6px`, min panel height `>= 220px`).
- **Internal sub-panel splitting:** Splits ultra-tall strips (`h/w > 2.8`) containing an internal near-uniform horizontal divider spanning `>= 90%` width so separate scenes get distinct pacing.
- Drops blank/empty strips (`edge_density < 0.45`) and border slivers.
- Outputs readable **individual compressed panel images (`<= 1024px` long edge)** for Gemini Flash API calls, plus **readable 4-up (`2×2`) contact sheets** for `prep-prompt` web-chat usage and UI thumbnails.

### Stage 2 — Multi-Chapter Director & Script (`beats.json` + `script.txt`)
- **Strict Beat-Sheet Schema (`beats.json`):**
  - `series_title`, `chapter_id`, `chapter_recap` (2–3 sentence rolling summary passed to the next chapter in multi-chapter runs for seamless continuity!)
  - `skip_panels`: list of `panel_id`s to exclude (promo banners, credits, blank transition cards)
  - `pronunciations`: optional map `display_term -> spoken_phonetic` merged with `<series>/pronunciations.json`
  - `beats`: ordered list of:
    - `id`, `panels` (ordered `panel_id`s; every non-skipped panel appears once)
    - `text` (faithful 1–2 sentence English narration; optional `[tag]` cues kept only for `fish-audio` / `elevenlabs`, stripped from `edge`/`kokoro` and all captions/`.srt`)
    - `mood` (`"tense"|"action"|"somber"|"calm"|"reveal"|"vow"|"title"`)
    - `camera` (optional beat default: `"pan_down"|"pan_up"|"gentle_in"|"punch_in"|"zoom_out"|"drift_left"|"drift_right"|"card_zoom"|"outro"`)
    - `vfx` (used in `cinematic` mode; ignored in `recap` mode)
    - `sfx` (optional list of `"impact"|"whoosh"|"slash"|"riser"`)
    - `panel_overrides`: optional `{ "<panel_id>": { "camera", "vfx", "sfx" } }` for precise panel-level cues inside multi-panel beats
    - `clip_override`: reserved optional MP4 path for future v2 Hybrid AI video clips
- **Readable Script Export (`script.txt`):** Always generated alongside `beats.json` so the user can paste it directly into ElevenLabs web, read it into a microphone, or tweak lines before importing audio back.
- **Director Backends:**
  1. **`gemini` (default when `GEMINI_API_KEY` is set):** Sends readable individual panel images in batches (`<= 40` panels/call), carrying `chapter_recap` across chapters + optional `<series>/series_context.md` glossary for accurate recurring character naming. Validates panel coverage and order (retries once on schema/coverage mismatch).
  2. **`manual` (`--script beats.json`):** Loads a user-edited or external `beats.json` directly.
  3. **`prep-prompt`:** Exports 4-up readable sheets + ready-to-copy `director_prompt.txt` for zero-API web chats.
- **Pronunciation overrides:** Loads `<series>/pronunciations.json` automatically; applies case-insensitive word-boundary substitutions **only** to TTS text — captions/`.srt` always keep the original display spelling.

### Stage 3 — Audio-First Voiceover & BYO Audio Sync
- **Mode A — Built-in TTS Synthesis (`--tts`):**
  - **`edge` (default, \$0):** `edge-tts` (`en-US-ChristopherNeural`, `rate="+5%"`, `pitch="-2Hz"`), `boundary="WordBoundary"` exact word timestamps (character-weighted fallback). Cached per `(provider, voice, rate, pitch, spoken_text_hash)`.
  - **`elevenlabs` (optional API):** Calls ElevenLabs REST API (`ELEVENLABS_API_KEY`, configurable `voice_id` & `model_id`) requesting timestamps endpoint when available; cleanly handles quota/auth errors without losing cached beats.
  - **`fish` (optional API):** Fish Audio REST API (`FISH_API_KEY`) preserving inline acting tags (`[whispering]`, `[intense]`, `[pause]`).
  - **`kokoro` (optional offline CPU):** Local `kokoro-onnx` (~82M) synthesis with zero internet needed.
- **Mode B — Bring-Your-Own Voiceover Import (`--audio <file.mp3/.wav>` or UI upload):**
  - Lets the user export `script.txt`, generate higher-quality audio anywhere (e.g., ElevenLabs web UI, studio mic, any voice clone), import the MP3/WAV, and click Render.
  - **Local `faster-whisper` alignment:** Transcribes word-level timestamps locally on CPU (`base.en` default, `small` optional), then aligns each beat's script text against the transcribed words via monotonic sliding-window fuzzy matching (`difflib`/token normalization) to produce exact beat start/end times and word-level caption timestamps — handling skipped/ad-libbed lines and long pauses gracefully without stalling or drifting.
  - Works on both single-chapter audio and full multi-chapter narration tracks.
- **Audio Normalization & Authoritative Frame Plan:**
  - Decodes all audio via `PyAV` `AudioResampler(format="fltp", layout="stereo", rate=44100)`.
  - Trims tiny leading/trailing silence (`0.08s` pad) on synthesized beats; allocates visible frames proportionally to panel type (`card`: `0.75×`, tall `h/w >= 1.80`: `1.45×`, standard: `1.0×`), min `24` frames (`1.0s`)/panel, accounting exactly for `TRANS_FRAMES = 6` (`0.25s`) cross-dissolve overlaps so **1-hour videos stay locked with zero drift**.

### Stage 4 — Serialized ONNX Layer Cache (`cinematic` mode only)
*Skipped entirely in `recap` mode for maximum 1-hour speed.*
- **Models auto-downloaded to `~/.manhwa-recap/models/`** with progress bar & SHA-256 verification:
  - `depth_anything_v2_small_q.onnx` (~26 MB; input `width=392`, `height=round_to_14(...)`, capped at `980px`).
  - `isnetis.onnx` (~168 MB; `1024×1024` letterboxed). Optional `--hq-seg` (`BiRefNet_lite`, ~213 MB).
  - `lama_fp32.onnx` (~198 MB; padded crop/tile inpainting behind cutouts; `--fast-inpaint` falls back to OpenCV `INPAINT_NS`).
  - **Flat speech-bubble protector:** Lightweight `comic-text-detector` ONNX (with bright-oval contour + dark-text-stroke heuristic fallback) generates a binary `bubble_mask.png` per panel so **speech bubbles and dialogue text are excluded from `LaMa`/depth warping and composited razor-sharp & unwarped in 2D** on top of the 2.5D animated scene!
- **Sequential Low-RAM Execution:** Pass 1 (Depth → unload) → Pass 2 (ISNet → unload) → Pass 3 (Bubble mask → unload) → Pass 4 (LaMa on `fg_bg` panels only → unload), keeping peak RAM `< 3.5 GB`.
- **3-Way Panel Classification:** `card` (edge-color fill, no ONNX), `fg_bg` (`0.08 <= fg_cov <= 0.80`), `depth_only` (macro close-ups / full crowds).
- **Content-hash disk cache (`cache/<chapter_hash>/`)**: Re-renders reuse all computed layers immediately.

### Stage 5 — Zero-Mosaic 9:16 Compositor, VFX & Captions
- **Output Resolutions:** Default `1080×1920` @ `24 fps`; `--fast` draft `720×1280` @ `24 fps`.
- **Zero-Mosaic Framing Rules (shared by `recap` and `cinematic` — replaces the mosaic-blurred preview bars!):**
  - **Tall vertical panels (`h/w >= 1.80`):** Fit full width (`W`), pan smoothly top-to-bottom or bottom-to-top with zero empty gap. Cap vertical pan velocity to `<= 380 px/s` (at `1080w`, scaled at `720w`) so ultra-tall strips stay readable.
  - **Near-full-height panels (`1.38 <= h/w < 1.80`, e.g., `006_03`, `005_04`):** Gentle subject-centered full-frame fill (`1.12×–1.28×` max, trimming `<= 12%` off left/right edges while keeping faces/eyes centered and intact) — fills **100% of the 9:16 screen crisply with ZERO blurred bars**.
  - **Short/wide panels (`h/w < 1.38`, e.g., `002_01`, `002_04`, `002_05`):** Never generate pixelated mosaic-blurred bands!
    - **Consecutive short panels inside a beat:** Auto-stack vertically onto a clean crisp dark/native webtoon gutter (`#09090d`, `18px` gutter at `1080w`) and scroll smoothly from top panel to bottom panel so the full 9:16 canvas stays sharp real artwork.
    - **Standalone dramatic wide/close-up panels (e.g., `002_05` eyes):** Crisp **deep-ink cinematic letterbox frame** (`#09090d` solid charcoal-ink backdrop + subtle 1px hairline border + soft dark edge vignette — zero mosaic blur).
  - **Typographic/narration/title cards:** Seamless edge-matched median background color across the entire `W×H` canvas with kinetic ease-out zoom.
- **Render Backend:**
  - **Primary — `ModernGL` (headless OpenGL 3.3 on Intel UHD 620 / any GPU):**
    - In `recap` mode: blazing-fast GPU bicubic pan/zoom + stacked-strip scrolling + subtle vignette + cross-dissolve.
    - In `cinematic` mode: adds 4-step iterative depth parallax occlusion shader, FG cutout shift + breathing + localized edge wind-wave, **unwarped 2D `bubble_mask` overlay pass**, bloom, particles, speed lines, damped spring trauma shake, and WCAG-safe impact frames (`<= 110ms`, `>= 10.0s` cooldown).
  - **Automatic Fallback — OpenCV CPU renderer (`--renderer cpu`):** Used transparently if headless OpenGL fails to initialize.
- **Punctuation-Aware Captions + `.srt` Sidecar:**
  - 3–6 word chunks (`<= 28 chars`/line) that **always break on `.`, `!`, `?`, `—`** and prefer breaking on `,`, `;`, `:`.
  - Properly maps display text even when TTS spoke a phonetic override from `pronunciations.json` that changes word token count.
  - Rounded dark pill + bold outlined font inside the safe lower-third zone (`y = 76%–86%`, `x = 8%–92%`), smooth `90ms` fades, **active-word highlight on by default** (`--no-karaoke` disables), plus matching `<output>.srt` sidecar (`--no-captions` exports clean video). Skips caption on visual `title` outro card.

### Stage 6 — Audio Mastering, Hardware Encode & Checkpointed Joining
- **Audio Mix:** Narrator (`44.1 kHz` stereo float32) + procedural mood-adaptive BGM (or `--bgm <file>`, seamlessly looped) with smooth ~65% sidechain ducking whenever the narrator speaks + synced SFX hits (`impact`, `whoosh`, `slash`, `riser`, subtle in `recap` or full in `cinematic`) + soft limiter / peak normalize (`<= -1 dBFS`, `peak <= 0.89`) + master fade-in (`0.9s`) / fade-out (`1.8s`).
- **Hardware-Accelerated Encoding (`PyAV`):**
  - Probe **Intel QuickSync (`h264_qsv`)** at startup with a tiny 1-frame sanity encode; if supported, use `h264_qsv` for **5×–10× faster 1-hour encoding**.
  - Automatic fallback to `libx264` (`preset="medium"` or `"veryfast"` in `--fast`, `crf=20`/`22`, `yuv420p`) if QSV init fails or `--encoder x264` is passed.
  - Audio: `aac`, `160 kbps`, `44100 Hz` stereo; container `movflags="+faststart"`.
- **Checkpointed Multi-Chapter Join:** Multi-chapter projects render & save each chapter's video segment (`work/segments/chXX.mp4`) independently with an atomic `.done` manifest (verifying integrity via `PyAV` header/frame check before skipping on `--resume`), then concat/mux into one continuous final MP4 with unified mastered audio.

### Local App UI & CLI
- **Local Studio App (`manhwa-recap ui` / `launch_app.bat`):**
  - Lightweight **FastAPI** server + clean single-page web UI opening automatically at `http://127.0.0.1:<port>` (no Electron bloat, tiny RAM footprint).
  - Source panel, Render settings (`Recap` vs `Cinematic 2.5D`, `1080×1920` vs `720×1280 Fast`, Encoder, Captions/Highlight), Script & Voiceover (Auto-generate / Export / Edit / BYO MP3/WAV upload / TTS selector / `pronunciations.json` editor / BGM picker), Settings drawer (masked API keys saved locally to `.env`), Live SSE progress + Cancel/Resume + inline video preview + Open Output Folder.
  - *UI implementation follows `modern-web-guidance`, `impeccable`, and `emil-design-eng` motion/accessibility rules.*
- **Full CLI (`manhwa-recap`):**
  - `manhwa-recap ui`, `manhwa-recap render <source> [options]`, `manhwa-recap prep-prompt <source>`, `manhwa-recap sources`, `manhwa-recap voices`.
- **Windows Launchers:** `launch_app.bat` (opens studio UI) and `drop_chapter.bat` (drag-and-drop folder onto icon).

---

## 7. Explicit Calls Made (Reviewable by User)

- **Zero-mosaic framing fix:** Near-full-height panels (`1.38 <= h/w < 1.80`) fill 9:16 cleanly with `<= 12%` edge trim; consecutive short panels auto-stack vertically and scroll smoothly; standalone wide close-ups sit in a solid `#09090d` deep-ink letterbox frame with subtle hairline border — completely eliminating pixelated mosaic-blurred bars.
- **FastAPI + local browser UI (`launch_app.bat` / `manhwa-recap ui`)** sharing the exact same backend pipeline as the CLI.
- **Local `faster-whisper` forced alignment** for Bring-Your-Own voiceover MP3/WAV sync.
- **Intel QuickSync (`h264_qsv`) auto-probe with `libx264` fallback** + **`ModernGL` GPU shaders with OpenCV CPU fallback**.
- **Active-word caption highlight enabled by default** (`--no-karaoke` disables) + automatic `.srt` sidecar output.
- **Flat speech-bubble protection** (`comic-text-detector` ONNX with contour+stroke heuristic fallback) in `cinematic` mode.
- **Multi-chapter rolling recap + `<series>/pronunciations.json` & `series_context.md`**.
- **Detachable `ChapterSource` plugin architecture** shipping with `local_folder`, `archive` (`.cbz`/`.zip`), and `opds` defaults — no pirate-site scraping or anti-bot bypass.
- **`clip_override` hook reserved in `beats.json`** for future v2 Hybrid AI video clips.

---

## 8. What's Left to the Builder

- Exact GLSL shader uniforms and standalone OpenGL 3.3 context creation on Windows Intel UHD 620.
- Exact `lama_fp32.onnx` and `comic-text-detector` ONNX download URLs + SHA-256 hashes + benchmark of LaMa CPU speed on the i3-8145U baseline.
- Exact `google-genai` Gemini Flash model ID and `ElevenLabs` / `Fish Audio` REST endpoint wrappers with retry/backoff.
- Exact procedural SFX synthesis waveforms (`impact`, `whoosh`, `slash`, `riser`).
