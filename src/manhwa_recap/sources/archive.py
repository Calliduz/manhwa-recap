"""Built-in ChapterSource for .cbz and .zip comic archives with Zip Slip protection."""

from __future__ import annotations

from pathlib import Path, PurePosixPath, PureWindowsPath
import shutil
import zipfile

from manhwa_recap.models import ChapterRef
from manhwa_recap.sources import IMAGE_EXTENSIONS, natural_sort_key

ARCHIVE_EXTENSIONS: frozenset[str] = frozenset({".cbz", ".zip"})


def _safe_archive_target(member_name: str, dest_root: Path) -> Path | None:
    """Resolve an archive member path inside dest_root, or return None if unsafe."""
    normalized = member_name.replace("\\", "/")
    posix_path = PurePosixPath(normalized)
    win_path = PureWindowsPath(member_name)

    if posix_path.is_absolute() or win_path.is_absolute() or bool(win_path.drive):
        return None
    if ".." in posix_path.parts:
        return None

    rel_parts = [part for part in posix_path.parts if part not in ("", ".")]
    if not rel_parts or rel_parts[0] == "__MACOSX":
        return None

    target = dest_root.joinpath(*rel_parts).resolve()
    if target == dest_root or not target.is_relative_to(dest_root):
        return None
    return target


class ArchiveSource:
    """Reads a single .cbz/.zip file or a directory of comic archives."""

    id = "archive"
    label = "Archive (.cbz/.zip)"

    def can_handle(self, uri: str) -> bool:
        if "://" in uri:
            return False
        path = Path(uri).expanduser()
        if path.is_file():
            return path.suffix.lower() in ARCHIVE_EXTENSIONS
        if path.is_dir():
            return any(
                child.is_file() and child.suffix.lower() in ARCHIVE_EXTENSIONS
                for child in path.iterdir()
            )
        return False

    def list_chapters(self, uri: str) -> list[ChapterRef]:
        path = Path(uri).expanduser().resolve()
        if path.is_file() and path.suffix.lower() in ARCHIVE_EXTENSIONS:
            return [
                ChapterRef(
                    id=path.stem,
                    title=path.stem,
                    uri=str(path),
                    source_id=self.id,
                )
            ]
        if path.is_dir():
            archives = sorted(
                (
                    child
                    for child in path.iterdir()
                    if child.is_file() and child.suffix.lower() in ARCHIVE_EXTENSIONS
                ),
                key=lambda p: natural_sort_key(p.name),
            )
            return [
                ChapterRef(
                    id=archive.stem,
                    title=archive.stem,
                    uri=str(archive),
                    source_id=self.id,
                )
                for archive in archives
            ]
        raise FileNotFoundError(f"Archive path not found: {path}")

    def fetch_chapter(self, ref: ChapterRef, dest_dir: Path) -> Path:
        archive_path = Path(ref.uri).expanduser().resolve()
        if not archive_path.is_file():
            raise FileNotFoundError(f"Archive not found: {archive_path}")

        dest_root = dest_dir.expanduser().resolve()
        dest_root.mkdir(parents=True, exist_ok=True)

        with zipfile.ZipFile(archive_path, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                target = _safe_archive_target(info.filename, dest_root)
                if target is None or target.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src_stream, target.open("wb") as dst_stream:
                    shutil.copyfileobj(src_stream, dst_stream)

        return dest_root
