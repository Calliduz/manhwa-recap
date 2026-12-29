# Manhwa Recap Studio

Local 9:16 vertical manhwa animation and multi-chapter recap engine with a 3-pane desktop studio UI. No external cloud database or mandatory API keys required.

## Windows Easy Install (No Python or FFmpeg Required)

1. Download **`ManhwaRecapStudio-Setup-0.1.0-win64.exe`** and run it.
   - Installs per-user under `%LOCALAPPDATA%\Programs\Manhwa Recap Studio` (no admin prompt).
   - Creates Start Menu and Desktop shortcuts automatically.
   - All video/audio codecs (PyAV/FFmpeg libraries) are bundled inside the app.
2. **Portable alternative:** Download **`ManhwaRecapStudio-0.1.0-win64-portable.zip`**, unzip anywhere, and double-click `ManhwaRecapStudio.exe`.

> **Note:** First-time use of **Cinematic 2.5D** depth models or **BYO voiceover alignment** (Whisper) downloads model weights automatically into `~/.manhwa-recap/models` (~150 MB–500 MB). API keys entered in **API Keys** are stored locally in `~/.manhwa-recap/.env`.

## Quick Workflow (4 Steps)

1. **Chapters:** Drop one or more `.cbz`/`.zip` chapter archives, or click **Browse Folder** to pick a series directory.
2. **Script:** Use **Recap Prompt** (free, no API key) to generate contact sheets and paste JSON from any AI chat, upload an existing `beats.json`, or use **Gemini API**.
3. **Voice & Music:** Use **Auto TTS** (free Edge TTS built in) or drop your own MP3/WAV/M4A voiceover files (multiple parts are auto-sorted and joined seamlessly). Optionally attach custom BGM.
4. **Export:** Choose **Recap** or **Cinematic 2.5D**, **1080×1920** or **720×1280**, caption style (**Outlined** or **Dark Pill Box** with live 9:16 preview and Shorts/TikTok safe zones), and click **Add to Queue**.

Finished `.mp4` and `.srt` files export to `Videos\Manhwa Recap Studio` by default (accessible via **Outputs** in the top bar).

### Keyboard Shortcuts

- `1`–`4`: Switch workflow step
- `Ctrl+Z` / `Ctrl+Shift+Z` (`Ctrl+Y`): Undo / Redo composer changes
- `Ctrl+Enter`: Add to render queue
- `?`: Open shortcuts dialog
- `Esc`: Close active modal or drawer

## Developer / macOS / Linux Install

Requires **Python 3.11+**.

```bash
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -e ".[studio]"
manhwa-recap ui
```

Run tests:

```bash
pytest -q
```

## Building the Windows Consumer Distribution

Install build dependencies once:

```powershell
pip install ".[build]"
winget install -e --id JRSoftware.InnoSetup
```

Then run the release build script:

```powershell
.\packaging\build_windows.ps1
```

Outputs generated under `dist/`:
- `dist\ManhwaRecapStudio\ManhwaRecapStudio.exe` (standalone app folder)
- `dist\ManhwaRecapStudio-0.1.0-win64-portable.zip` (zero-install archive)
- `dist\ManhwaRecapStudio-Setup-0.1.0-win64.exe` (per-user Windows installer)

## Google Colab (T4 GPU)

For very large batches (50+ chapters) or faster **Cinematic 2.5D** renders, you can run the exact same codebase on a Google Colab **T4 GPU** using [colab_render.ipynb](colab_render.ipynb).

- Your local Windows app, CLI, and `launch_app.bat` remain completely unchanged.
- Hardware backends are auto-detected at runtime: headless Linux `EGL` OpenGL fallback, `h264_nvenc` → `h264_qsv` → `libx264` encoder probing, and `CUDAExecutionProvider` (Colab) vs INT8 CPU (local) for Kokoro TTS.
- Point `WORK_DIR` in the notebook at a Google Drive folder with `RESUME = True` so session disconnects keep all completed chapters.
- Optionally set `CUSTOM_FONT_PATH` to a `.ttf` font (e.g., `Montserrat-ExtraBold.ttf`) since Linux Colab does not ship Windows system fonts.
