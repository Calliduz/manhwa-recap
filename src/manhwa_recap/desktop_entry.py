"""Standalone desktop executable entry point for PyInstaller builds."""

from __future__ import annotations

import argparse
import multiprocessing
import sys

from manhwa_recap.config import APP_HOME


def _ensure_streams_for_windowless_mode() -> None:
    """Redirect missing stdout/stderr handles in console-less Windows builds."""
    if sys.stdout is not None and sys.stderr is not None:
        return
    APP_HOME.mkdir(parents=True, exist_ok=True)
    log_path = APP_HOME / "studio.log"
    log_fh = open(log_path, "a", encoding="utf-8", buffering=1)
    if sys.stdout is None:
        sys.stdout = log_fh
    if sys.stderr is None:
        sys.stderr = log_fh


def main(argv: list[str] | None = None) -> int:
    """Dispatch frozen executable modes: desktop launcher, server, folder picker, or CLI."""
    multiprocessing.freeze_support()
    args = list(sys.argv[1:] if argv is None else argv)

    if args and args[0] == "--pick-folder":
        from manhwa_recap.ui.server import run_folder_picker_dialog

        title = args[1] if len(args) > 1 else "Select Folder"
        initial_dir = args[2] if len(args) > 2 else ""
        chosen = run_folder_picker_dialog(title, initial_dir)
        if chosen:
            print(chosen, flush=True)
        return 0

    _ensure_streams_for_windowless_mode()

    if args and args[0] == "--cli":
        from manhwa_recap.cli import main as cli_main

        return cli_main(args[1:])

    parser = argparse.ArgumentParser(description="Manhwa Recap Studio")
    parser.add_argument("--server", action="store_true", help="Run the local loopback server.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8765, help="Local UI port (default: 8765).")
    parsed = parser.parse_args(args)

    if parsed.server:
        from manhwa_recap.ui.server import launch_ui

        launch_ui(host=parsed.host, port=parsed.port, open_browser=False)
        return 0

    from manhwa_recap.ui.launcher import launch_desktop_app

    launch_desktop_app(port=parsed.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
