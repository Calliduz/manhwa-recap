"""Standalone desktop launcher, icon generator, and Windows shortcut helper."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request
import webbrowser

from manhwa_recap.config import APP_HOME

def is_frozen() -> bool:
    """Return True when running inside a PyInstaller / frozen standalone executable."""
    return bool(getattr(sys, "frozen", False))


def static_dir() -> Path:
    """Resolve the Studio static assets directory for both source and frozen builds."""
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        cand = Path(meipass) / "manhwa_recap" / "ui" / "static"
        if cand.is_dir():
            return cand
    return Path(__file__).resolve().parent / "static"


STUDIO_ICON_PATH: Path = static_dir() / "studio.ico"
_ICON_SIZES: list[tuple[int, int]] = [
    (16, 16),
    (32, 32),
    (48, 48),
    (64, 64),
    (128, 128),
    (256, 256),
]


def ensure_studio_icon(dest: Path | None = None, *, overwrite: bool = False) -> Path:
    """Generate the multi-resolution Manhwa Recap Studio ``.ico`` file if missing."""
    target = Path(dest) if dest is not None else STUDIO_ICON_PATH
    if target.is_file() and not overwrite:
        return target

    from PIL import Image, ImageDraw

    target.parent.mkdir(parents=True, exist_ok=True)
    size = 512  # Draw at 2x and downsample for crisp edges
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Outer dark rounded squircle with subtle amber rim
    pad = 24
    draw.rounded_rectangle(
        [pad, pad, size - pad, size - pad],
        radius=108,
        fill=(20, 23, 31, 255),
        outline=(240, 140, 66, 210),
        width=16,
    )

    # Inner subtle 9:16 phone/panel frame
    frame_w = 216
    frame_h = 336
    fx0 = (size - frame_w) // 2
    fy0 = (size - frame_h) // 2
    draw.rounded_rectangle(
        [fx0, fy0, fx0 + frame_w, fy0 + frame_h],
        radius=34,
        fill=(29, 34, 46, 255),
        outline=(240, 140, 66, 160),
        width=10,
    )

    # Play triangle centered optically inside the 9:16 frame
    cx = size // 2 + 12
    cy = size // 2
    draw.polygon(
        [
            (cx - 56, cy - 66),
            (cx - 56, cy + 66),
            (cx + 66, cy),
        ],
        fill=(240, 140, 66, 255),
    )

    icon_img = img.resize((256, 256), Image.Resampling.LANCZOS)
    icon_img.save(target, format="ICO", sizes=_ICON_SIZES)
    return target


def is_studio_running(port: int = 8765, timeout: float = 0.6) -> bool:
    """Return True iff a Manhwa Recap Studio server is listening on ``127.0.0.1:port``."""
    url = f"http://127.0.0.1:{port}/api/health"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            if resp.status != 200:
                return False
            data = json.loads(resp.read().decode("utf-8"))
            return data.get("app") == "manhwa-recap-studio"
    except Exception:
        return False


def find_chromium_app_browser() -> Path | None:
    """Locate a Chromium-based browser on Windows that supports frameless ``--app=`` mode."""
    if sys.platform != "win32":
        return None
    local_app = os.environ.get("LOCALAPPDATA", "")
    candidates = [
        Path(r"C:\Program Files\BraveSoftware\Brave-Browser\Application\brave.exe"),
        Path(r"C:\Program Files (x86)\BraveSoftware\Brave-Browser\Application\brave.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
    ]
    if local_app:
        candidates.extend(
            [
                Path(local_app) / "BraveSoftware" / "Brave-Browser" / "Application" / "brave.exe",
                Path(local_app) / "Google" / "Chrome" / "Application" / "chrome.exe",
            ]
        )
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def open_studio_window(url: str) -> None:
    """Open ``url`` in a standalone app window when available, else the default browser."""
    browser = find_chromium_app_browser()
    if browser is not None:
        flags = 0
        if sys.platform == "win32":
            flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(
                subprocess, "CREATE_NO_WINDOW", 0
            )
        subprocess.Popen(
            [str(browser), f"--app={url}", "--new-window"],
            shell=False,
            creationflags=flags,
            close_fds=True,
        )
        return
    webbrowser.open(url)


def _pythonw_executable() -> Path:
    exe = Path(sys.executable)
    if sys.platform == "win32":
        pw = exe.with_name("pythonw.exe")
        if pw.is_file():
            return pw
    return exe


def server_command(port: int = 8765) -> list[str]:
    """Build the subprocess command to start the local Studio server silently."""
    if is_frozen():
        return [str(Path(sys.executable)), "--server", "--port", str(int(port))]
    return [
        str(_pythonw_executable()),
        "-m",
        "manhwa_recap.cli",
        "ui",
        "--no-browser",
        "--port",
        str(int(port)),
    ]


def launch_desktop_app(port: int = 8765, timeout_s: float = 15.0) -> None:
    """Start the local server silently (if not running) and open a standalone app window."""
    url = f"http://127.0.0.1:{port}"
    ensure_studio_icon()
    if is_studio_running(port):
        open_studio_window(url)
        return

    APP_HOME.mkdir(parents=True, exist_ok=True)
    log_path = APP_HOME / "studio.log"
    flags = 0
    if sys.platform == "win32":
        flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(
            subprocess, "CREATE_NO_WINDOW", 0
        )

    with open(log_path, "ab") as log_fh:
        subprocess.Popen(
            server_command(port),
            stdin=subprocess.DEVNULL,
            stdout=log_fh,
            stderr=log_fh,
            shell=False,
            creationflags=flags,
            close_fds=True,
        )

    deadline = time.monotonic() + max(1.0, timeout_s)
    while time.monotonic() < deadline:
        if is_studio_running(port, timeout=0.4):
            open_studio_window(url)
            return
        time.sleep(0.15)

    # Fallback: still try opening in case startup took slightly longer.
    open_studio_window(url)


def create_desktop_shortcut(shortcut_dir: Path | None = None, port: int = 8765) -> Path:
    """Create a Windows Desktop ``.lnk`` shortcut pointing to the silent desktop launcher."""
    if sys.platform != "win32":
        raise RuntimeError("Desktop shortcut creation is supported on Windows only.")

    icon_path = ensure_studio_icon()
    target_dir = Path(shortcut_dir) if shortcut_dir is not None else (Path.home() / "Desktop")
    target_dir.mkdir(parents=True, exist_ok=True)
    lnk_path = (target_dir / "Manhwa Recap Studio.lnk").resolve()
    if is_frozen():
        target_exe = Path(sys.executable).resolve()
        sc_args = f"--port {int(port)}" if int(port) != 8765 else ""
        work_dir = target_exe.parent
    else:
        target_exe = _pythonw_executable()
        sc_args = f"-m manhwa_recap.ui.launcher --port {int(port)}"
        work_dir = Path.cwd().resolve()

    def _ps_quote(val: str) -> str:
        return "'" + val.replace("'", "''") + "'"

    ps_script = (
        "$ws = New-Object -ComObject WScript.Shell; "
        f"$sc = $ws.CreateShortcut({_ps_quote(str(lnk_path))}); "
        f"$sc.TargetPath = {_ps_quote(str(target_exe))}; "
        f"$sc.Arguments = {_ps_quote(sc_args)}; "
        f"$sc.WorkingDirectory = {_ps_quote(str(work_dir))}; "
        f"$sc.IconLocation = {_ps_quote(str(icon_path))}; "
        "$sc.Description = 'Manhwa Recap Studio'; "
        "$sc.Save()"
    )
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_script],
        capture_output=True,
        text=True,
        shell=False,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to create Desktop shortcut: {proc.stderr.strip() or proc.stdout.strip()}")
    return lnk_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Manhwa Recap Studio desktop launcher.")
    parser.add_argument("--port", type=int, default=8765, help="Local UI port (default: 8765).")
    parser.add_argument(
        "--install-shortcut",
        action="store_true",
        help="Generate the studio icon and create a Windows Desktop shortcut.",
    )
    args = parser.parse_args(argv)
    if args.install_shortcut:
        lnk = create_desktop_shortcut(port=args.port)
        print(f"Created shortcut: {lnk}")
        return 0
    launch_desktop_app(port=args.port)
    return 0


__all__ = [
    "STUDIO_ICON_PATH",
    "create_desktop_shortcut",
    "ensure_studio_icon",
    "find_chromium_app_browser",
    "is_frozen",
    "is_studio_running",
    "launch_desktop_app",
    "open_studio_window",
    "server_command",
    "static_dir",
]


if __name__ == "__main__":
    raise SystemExit(main())
