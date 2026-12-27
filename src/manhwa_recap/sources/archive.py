"""Built-in ChapterSource for .cbz and .zip comic archives with Zip Slip protection."""

from __future__ import annotations

import io
from pathlib import Path, PurePosixPath, PureWindowsPath
import shutil
import zipfile

from manhwa_recap.models import ChapterRef
from manhwa_recap.sources import IMAGE_EXTENSIONS, natural_sort_key

ARCHIVE_EXTENSIONS: frozenset[str] = frozenset({".cbz", ".zip"})


def _safe_rel_parts(member_name: str) -> list[str] | None:
    """Validate an archive member path and return safe relative parts, or None if unsafe."""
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
    return rel_parts


def _safe_archive_target(member_name: str, dest_root: Path) -> Path | None:
    """Resolve an archive member path inside dest_root, or return None if unsafe."""
    rel_parts = _safe_rel_parts(member_name)
    if rel_parts is None:
        return None

    target = dest_root.joinpath(*rel_parts).resolve()
    if target == dest_root or not target.is_relative_to(dest_root):
        return None
    return target


def _extract_zip_images(
    zf: zipfile.ZipFile,
    dest_root: Path,
    *,
    subpath_prefix: str | None = None,
) -> None:
    """Extract only safe image files from an open ZipFile into dest_root."""
    for info in zf.infolist():
        if info.is_dir():
            continue
        rel_parts = _safe_rel_parts(info.filename)
        if rel_parts is None:
            continue
        if subpath_prefix is not None:
            if rel_parts[0] != subpath_prefix or len(rel_parts) < 2:
                continue
            rel_parts = rel_parts[1:]
        target = dest_root.joinpath(*rel_parts).resolve()
        if target == dest_root or not target.is_relative_to(dest_root):
            continue
        if target.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(info, "r") as src_stream, target.open("wb") as dst_stream:
            shutil.copyfileobj(src_stream, dst_stream)


class ArchiveSource:
    """Reads a single .cbz/.zip file, nested series archive, or directory of comic archives."""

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
            try:
                with zipfile.ZipFile(path, "r") as zf:
                    nested_archives: list[zipfile.ZipInfo] = []
                    image_entries: list[tuple[list[str], zipfile.ZipInfo]] = []
                    for info in zf.infolist():
                        if info.is_dir():
                            continue
                        rel_parts = _safe_rel_parts(info.filename)
                        if rel_parts is None:
                            continue
                        suffix = PurePosixPath(rel_parts[-1]).suffix.lower()
                        if suffix in ARCHIVE_EXTENSIONS:
                            nested_archives.append(info)
                        elif suffix in IMAGE_EXTENSIONS:
                            image_entries.append((rel_parts, info))
            except zipfile.BadZipFile as exc:
                raise ValueError(f"Invalid or corrupted archive: {path}") from exc

            # Case A: Series pack containing nested .cbz/.zip chapters
            if nested_archives and not image_entries:
                nested_archives.sort(key=lambda info: natural_sort_key(info.filename))
                refs: list[ChapterRef] = []
                seen_ids: dict[str, int] = {}
                for info in nested_archives:
                    stem = PurePosixPath(info.filename.replace("\\", "/")).stem
                    count = seen_ids.get(stem, 0) + 1
                    seen_ids[stem] = count
                    ch_id = stem if count == 1 else f"{stem}_{count}"
                    refs.append(
                        ChapterRef(
                            id=ch_id,
                            title=stem,
                            uri=str(path),
                            source_id=self.id,
                            extra={"nested_member": info.filename},
                        )
                    )
                return refs

            # Case B: Multi-chapter folder pack inside one .zip (no root-level images, >=2 top folders)
            if image_entries and all(len(rp) >= 2 for rp, _ in image_entries):
                top_dirs = sorted(
                    {rp[0] for rp, _ in image_entries},
                    key=natural_sort_key,
                )
                if len(top_dirs) >= 2:
                    return [
                        ChapterRef(
                            id=folder,
                            title=folder,
                            uri=str(path),
                            source_id=self.id,
                            extra={"subpath": folder},
                        )
                        for folder in top_dirs
                    ]

            # Case C: Standard single-chapter archive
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

        nested_member = ref.extra.get("nested_member")
        subpath = ref.extra.get("subpath")

        if nested_member:
            if _safe_rel_parts(nested_member) is None:
                raise ValueError(f"Unsafe nested archive member path: {nested_member!r}")
            with zipfile.ZipFile(archive_path, "r") as outer_zf:
                raw_bytes = outer_zf.read(nested_member)
            with zipfile.ZipFile(io.BytesIO(raw_bytes), "r") as inner_zf:
                _extract_zip_images(inner_zf, dest_root)
        elif subpath:
            with zipfile.ZipFile(archive_path, "r") as zf:
                _extract_zip_images(zf, dest_root, subpath_prefix=subpath)
        else:
            with zipfile.ZipFile(archive_path, "r") as zf:
                _extract_zip_images(zf, dest_root)

        return dest_root
