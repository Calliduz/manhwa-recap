# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller 6 --onedir spec for Manhwa Recap Studio (Windows consumer distribution)."""

from __future__ import annotations

from pathlib import Path
import importlib.util

from PyInstaller.utils.hooks import collect_all, collect_dynamic_libs, collect_submodules

REPO_ROOT = Path(SPECPATH).resolve().parent
SRC_ROOT = REPO_ROOT / "src"
STATIC_DIR = SRC_ROOT / "manhwa_recap" / "ui" / "static"
ICON_PATH = STATIC_DIR / "studio.ico"

datas = [
    (str(STATIC_DIR), "manhwa_recap/ui/static"),
]
binaries = []
hiddenimports = []

# Required runtime packages with dynamic libraries, metadata, or plugin imports
_REQUIRED_COLLECT_ALL = (
    "av",
    "cv2",
    "onnxruntime",
    "moderngl",
    "glcontext",
    "edge_tts",
    "uvicorn",
    "fastapi",
    "pydantic",
)

# Optional extras bundled automatically when present in the build environment
_OPTIONAL_COLLECT_ALL = (
    "faster_whisper",
    "ctranslate2",
    "tokenizers",
    "google.genai",
    "kokoro_onnx",
)

def _safe_collect(pkg: str, *, required: bool) -> None:
    if importlib.util.find_spec(pkg.split(".")[0]) is None:
        if required:
            raise RuntimeError(f"Required build package missing: {pkg}")
        return
    try:
        d, b, h = collect_all(pkg)
        datas.extend(d)
        binaries.extend(b)
        hiddenimports.extend(h)
    except Exception:
        if required:
            raise
        # Fallback for namespace packages (e.g. google.genai)
        try:
            hiddenimports.extend(collect_submodules(pkg))
        except Exception:
            pass
        try:
            binaries.extend(collect_dynamic_libs(pkg))
        except Exception:
            pass

for _pkg in _REQUIRED_COLLECT_ALL:
    _safe_collect(_pkg, required=True)

for _pkg in _OPTIONAL_COLLECT_ALL:
    _safe_collect(_pkg, required=False)

hiddenimports.extend(collect_submodules("manhwa_recap"))
hiddenimports.extend([
    "tkinter",
    "tkinter.filedialog",
    "uvicorn.logging",
    "uvicorn.loops",
    "uvicorn.loops.auto",
    "uvicorn.protocols",
    "uvicorn.protocols.http",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.websockets",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan",
    "uvicorn.lifespan.on",
])

# Deduplicate hiddenimports while preserving order
hiddenimports = list(dict.fromkeys(hiddenimports))

excludes = [
    "pytest",
    "_pytest",
    "IPython",
    "matplotlib",
    "scipy",
    "pandas",
    "torch",
    "tensorflow",
    "notebook",
    "jupyter",
]

a = Analysis(
    [str(SRC_ROOT / "manhwa_recap" / "desktop_entry.py")],
    pathex=[str(SRC_ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="ManhwaRecapStudio",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    icon=str(ICON_PATH) if ICON_PATH.is_file() else None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="ManhwaRecapStudio",
)
