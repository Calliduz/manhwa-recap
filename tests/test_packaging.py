"""Packaging and frozen-executable safety tests."""

from __future__ import annotations

from pathlib import Path
import sys
import tomllib

from manhwa_recap import config, desktop_entry
from manhwa_recap.ui import launcher, server


def test_pyproject_includes_ui_static_package_data():
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    pkg_data = data.get("tool", {}).get("setuptools", {}).get("package-data", {})
    assert "manhwa_recap.ui" in pkg_data
    assert "static/*" in pkg_data["manhwa_recap.ui"]


def test_frozen_env_path_uses_app_home(monkeypatch):
    monkeypatch.delenv(config.ENV_PATH_VAR, raising=False)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert config._resolve_env_path(None) == config.APP_HOME / ".env"


def test_frozen_server_command_and_static_dir(monkeypatch, tmp_path):
    static_target = tmp_path / "manhwa_recap" / "ui" / "static"
    static_target.mkdir(parents=True)

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)

    assert launcher.is_frozen() is True
    assert launcher.static_dir() == static_target
    assert launcher.server_command(9002) == [
        str(Path(sys.executable)),
        "--server",
        "--port",
        "9002",
    ]


def test_frozen_pick_folder_uses_self_flag(monkeypatch):
    captured = {}

    class _FakeProc:
        returncode = 0
        stdout = "C:\\Manhwa\\Picked\n"
        stderr = ""

    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        return _FakeProc()

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(server.subprocess, "run", fake_run)

    chosen = server._pick_folder_native("Pick Series", None)
    assert chosen == "C:\\Manhwa\\Picked"
    assert captured["cmd"][:3] == [sys.executable, "--pick-folder", "Pick Series"]


def test_desktop_entry_pick_folder_dispatches_cleanly(monkeypatch, capsys):
    seen = {}

    def fake_dialog(title, initial_dir=""):
        seen["args"] = (title, initial_dir)
        return "C:\\Selected\\Folder"

    monkeypatch.setattr(server, "run_folder_picker_dialog", fake_dialog)
    rc = desktop_entry.main(["--pick-folder", "Test Title", "C:\\Start"])
    assert rc == 0
    assert seen["args"] == ("Test Title", "C:\\Start")
    assert capsys.readouterr().out.strip() == "C:\\Selected\\Folder"
