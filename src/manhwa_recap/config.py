"""Application paths, environment key persistence, and resolution presets."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sys
from typing import Any

from dotenv import dotenv_values

APP_HOME: Path = Path.home() / ".manhwa-recap"
MODELS_DIR: Path = APP_HOME / "models"
PLUGINS_DIR: Path = APP_HOME / "plugins"
CACHE_DIR: Path = APP_HOME / "cache"
SFX_DIR: Path = APP_HOME / "sfx"
FONTS_DIR: Path = APP_HOME / "fonts"
PROFILES_PATH: Path = APP_HOME / "profiles.json"
JOBS_PATH: Path = APP_HOME / "jobs.json"
DEFAULT_OUTPUT_DIR: Path = Path.home() / "Videos" / "Manhwa Recap Studio"

ENV_PATH_VAR = "MANHWA_RECAP_ENV_PATH"
PROFILES_PATH_VAR = "MANHWA_RECAP_PROFILES_PATH"
JOBS_PATH_VAR = "MANHWA_RECAP_JOBS_PATH"
OUTPUT_DIR_VAR = "MANHWA_RECAP_OUTPUT_DIR"

_ENV_KEY_RE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=")


def _resolve_env_path(env_path: Path | None) -> Path:
    if env_path is not None:
        return Path(env_path)
    override = os.environ.get(ENV_PATH_VAR, "").strip()
    if override:
        return Path(override)
    if getattr(sys, "frozen", False):
        return APP_HOME / ".env"
    return Path.cwd() / ".env"


def _format_env_value(value: str) -> str:
    if value == "":
        return ""
    if any(ch in value for ch in (' ', '\t', '#', '"', "'", '\n', '\r')):
        escaped = value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
        return f'"{escaped}"'
    return value


def load_env_keys(env_path: Path | None = None) -> dict[str, str]:
    """Load key/value pairs from the configured .env file without mutating os.environ."""
    target = _resolve_env_path(env_path)
    if not target.exists():
        return {}
    raw = dotenv_values(target, encoding="utf-8")
    return {k: v for k, v in raw.items() if v is not None}


def save_env_keys(updates: dict[str, str], env_path: Path | None = None) -> None:
    """Update .env keys in place while preserving unrelated lines and comments."""
    target = _resolve_env_path(env_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    existing_lines: list[str] = []
    if target.exists():
        existing_lines = target.read_text(encoding="utf-8").splitlines()

    remaining = dict(updates)
    new_lines: list[str] = []

    for line in existing_lines:
        match = _ENV_KEY_RE.match(line)
        if match and match.group(1) in remaining:
            key = match.group(1)
            new_lines.append(f"{key}={_format_env_value(remaining.pop(key))}")
        else:
            new_lines.append(line)

    for key, value in remaining.items():
        new_lines.append(f"{key}={_format_env_value(value)}")

    content = "\n".join(new_lines)
    if content:
        content += "\n"
    target.write_text(content, encoding="utf-8")


def mask_secret(value: str) -> str:
    """Mask an API key/secret, exposing at most the last 4 characters."""
    cleaned = value.strip()
    if not cleaned:
        return ""
    if len(cleaned) <= 4:
        return "*" * len(cleaned)
    mask_len = max(4, min(8, len(cleaned) - 4))
    return f"{'*' * mask_len}{cleaned[-4:]}"


def resolution_for(fast: bool) -> tuple[int, int]:
    """Return the strictly 9:16 (width, height) output preset."""
    return (720, 1280) if fast else (1080, 1920)


def default_output_dir() -> Path:
    """Return the default folder for exported MP4/SRT files, creating it if needed."""
    override = os.environ.get(OUTPUT_DIR_VAR, "").strip()
    target = Path(override).expanduser() if override else DEFAULT_OUTPUT_DIR
    target.mkdir(parents=True, exist_ok=True)
    return target.resolve()


def _resolve_profiles_path(path: Path | None = None) -> Path:
    if path is not None:
        return Path(path)
    override = os.environ.get(PROFILES_PATH_VAR, "").strip()
    if override:
        return Path(override)
    return PROFILES_PATH


def _write_profiles_atomic(target: Path, data: dict[str, dict[str, Any]]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    ordered = {k: data[k] for k in sorted(data.keys(), key=lambda s: s.lower())}
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(ordered, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, target)


def load_series_profiles(path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load saved per-series UI/render profiles keyed by profile name."""
    target = _resolve_profiles_path(path)
    if not target.is_file():
        return {}
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(raw, dict):
        return {}
    return {
        str(name): dict(payload)
        for name, payload in raw.items()
        if str(name).strip() and isinstance(payload, dict)
    }


def save_series_profile(
    name: str,
    profile: dict[str, Any],
    path: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Persist or overwrite a named series profile atomically."""
    cleaned = name.strip()
    if not cleaned:
        raise ValueError("Profile name cannot be empty.")
    target = _resolve_profiles_path(path)
    profiles = load_series_profiles(target)
    entry = dict(profile)
    entry["name"] = cleaned
    profiles[cleaned] = entry
    _write_profiles_atomic(target, profiles)
    return profiles


def delete_series_profile(
    name: str,
    path: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Remove a saved series profile by name (raises KeyError if absent)."""
    cleaned = name.strip()
    target = _resolve_profiles_path(path)
    profiles = load_series_profiles(target)
    if cleaned not in profiles:
        raise KeyError(f"Profile not found: {cleaned!r}")
    del profiles[cleaned]
    _write_profiles_atomic(target, profiles)
    return profiles
