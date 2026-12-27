"""Detachable ChapterSource protocol and plugin registry."""

from __future__ import annotations

from collections.abc import Iterable
from importlib.metadata import entry_points
import importlib.util
import logging
from pathlib import Path
import re
from typing import Protocol, runtime_checkable

from manhwa_recap.config import PLUGINS_DIR
from manhwa_recap.models import ChapterRef

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS: frozenset[str] = frozenset({".webp", ".png", ".jpg", ".jpeg"})
ENTRY_POINT_GROUP = "manhwa_recap.sources"

_NATURAL_SPLIT_RE = re.compile(r"(\d+)")


def natural_sort_key(text: str) -> list[int | str]:
    """Return a type-safe natural-sort key (e.g. 'ch2' < 'ch10', '002.webp' < '009.webp')."""
    return [int(part) if part.isdigit() else part.lower() for part in _NATURAL_SPLIT_RE.split(text)]


@runtime_checkable
class ChapterSource(Protocol):
    """Protocol implemented by built-in and third-party chapter sources."""

    id: str
    label: str

    def can_handle(self, uri: str) -> bool: ...

    def list_chapters(self, uri: str) -> list[ChapterRef]: ...

    def fetch_chapter(self, ref: ChapterRef, dest_dir: Path) -> Path: ...


def _normalize_sources(obj: object) -> list[ChapterSource]:
    if obj is None:
        return []
    if isinstance(obj, ChapterSource):
        return [obj]
    if isinstance(obj, Iterable) and not isinstance(obj, (str, bytes)):
        return [item for item in obj if isinstance(item, ChapterSource)]
    return []


class SourceRegistry:
    """Registry holding built-in and dynamically loaded ChapterSource plugins."""

    def __init__(self, include_builtins: bool = True) -> None:
        self._sources: list[ChapterSource] = []
        self._by_id: dict[str, ChapterSource] = {}
        if include_builtins:
            from manhwa_recap.sources.archive import ArchiveSource
            from manhwa_recap.sources.local_folder import LocalFolderSource
            from manhwa_recap.sources.opds import OpdsSource

            for source in (ArchiveSource(), LocalFolderSource(), OpdsSource()):
                self.register(source)

    def register(self, source: ChapterSource) -> None:
        """Register a source instance, replacing any existing source with the same id."""
        if source.id in self._by_id:
            idx = next(i for i, existing in enumerate(self._sources) if existing.id == source.id)
            self._sources[idx] = source
        else:
            self._sources.append(source)
        self._by_id[source.id] = source

    def list_sources(self) -> list[ChapterSource]:
        """Return registered sources in resolution order."""
        return list(self._sources)

    def resolve(self, uri: str, source_id: str | None = None) -> ChapterSource:
        """Resolve the ChapterSource for a URI or explicit source_id."""
        if source_id is not None:
            if source_id not in self._by_id:
                raise ValueError(f"Unknown chapter source: {source_id!r}")
            return self._by_id[source_id]
        for source in self._sources:
            if source.can_handle(uri):
                return source
        raise ValueError(f"No chapter source can handle URI: {uri!r}")

    def load_plugins(self, plugin_dir: Path | None = None) -> int:
        """Load plugins from entry points and *.py modules exporting register()."""
        loaded = 0

        for ep in entry_points(group=ENTRY_POINT_GROUP):
            try:
                loaded_obj = ep.load()
                result = loaded_obj() if callable(loaded_obj) else loaded_obj
                for source in _normalize_sources(result):
                    self.register(source)
                    loaded += 1
            except Exception as exc:  # pragma: no cover - defensive plugin isolation
                logger.warning("Failed to load source entry point %r: %s", ep.name, exc)

        target_dir = PLUGINS_DIR if plugin_dir is None else Path(plugin_dir)
        if not target_dir.is_dir():
            return loaded

        for path in sorted(target_dir.glob("*.py")):
            if path.name.startswith("_"):
                continue
            try:
                spec = importlib.util.spec_from_file_location(
                    f"manhwa_recap_plugin_{path.stem}", path
                )
                if spec is None or spec.loader is None:
                    continue
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                register_fn = getattr(module, "register", None)
                if not callable(register_fn):
                    continue
                for source in _normalize_sources(register_fn()):
                    self.register(source)
                    loaded += 1
            except Exception as exc:  # pragma: no cover - defensive plugin isolation
                logger.warning("Failed to load source plugin %s: %s", path, exc)

        return loaded


__all__ = [
    "ChapterSource",
    "ENTRY_POINT_GROUP",
    "IMAGE_EXTENSIONS",
    "SourceRegistry",
    "natural_sort_key",
]
