"""Built-in ChapterSource for local chapter folders and series directories."""

from __future__ import annotations

from pathlib import Path

from manhwa_recap.models import ChapterRef
from manhwa_recap.sources import IMAGE_EXTENSIONS, natural_sort_key


def _has_images(directory: Path) -> bool:
    return any(
        child.is_file() and child.suffix.lower() in IMAGE_EXTENSIONS
        for child in directory.iterdir()
    )


class LocalFolderSource:
    """Reads a single image folder or a multi-chapter series folder from disk."""

    id = "local_folder"
    label = "Local Folder"

    def can_handle(self, uri: str) -> bool:
        if "://" in uri:
            return False
        return Path(uri).expanduser().is_dir()

    def list_chapters(self, uri: str) -> list[ChapterRef]:
        root = Path(uri).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"Folder not found: {root}")

        chapter_dirs = sorted(
            (child for child in root.iterdir() if child.is_dir() and _has_images(child)),
            key=lambda p: natural_sort_key(p.name),
        )
        if chapter_dirs:
            return [
                ChapterRef(
                    id=ch_dir.name,
                    title=ch_dir.name,
                    uri=str(ch_dir),
                    source_id=self.id,
                )
                for ch_dir in chapter_dirs
            ]

        if _has_images(root):
            return [
                ChapterRef(
                    id=root.name,
                    title=root.name,
                    uri=str(root),
                    source_id=self.id,
                )
            ]

        return []

    def fetch_chapter(self, ref: ChapterRef, dest_dir: Path) -> Path:
        src_path = Path(ref.uri).expanduser().resolve()
        if not src_path.is_dir():
            raise FileNotFoundError(f"Chapter folder not found: {src_path}")
        return src_path
