"""Built-in ChapterSource for OPDS Atom XML feeds (Komga / Kavita / Suwayomi)."""

from __future__ import annotations

from pathlib import Path
import tempfile
from urllib.parse import urljoin, urlparse
import xml.etree.ElementTree as ET

import httpx

from manhwa_recap.models import ChapterRef
from manhwa_recap.sources.archive import ArchiveSource

OPDS_ACQUISITION_PREFIX = "http://opds-spec.org/acquisition"


def _local_tag(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def _child_text(entry: ET.Element, name: str) -> str:
    for child in entry:
        if _local_tag(child.tag) == name and child.text:
            return child.text.strip()
    return ""


def _is_acquisition_link(link: ET.Element) -> bool:
    rel = link.attrib.get("rel", "").strip()
    return rel.startswith(OPDS_ACQUISITION_PREFIX) or rel == "acquisition"


def parse_opds_feed(xml_text: str, base_url: str = "") -> list[ChapterRef]:
    """Parse an OPDS Atom XML feed and return ChapterRef entries for acquisition links."""
    root = ET.fromstring(xml_text)
    refs: list[ChapterRef] = []

    for index, element in enumerate(root, start=1):
        if _local_tag(element.tag) != "entry":
            continue

        acquisition_link: ET.Element | None = None
        for child in element:
            if _local_tag(child.tag) == "link" and _is_acquisition_link(child):
                if child.attrib.get("href", "").strip():
                    acquisition_link = child
                    break

        if acquisition_link is None:
            continue

        href = acquisition_link.attrib["href"].strip()
        resolved_uri = urljoin(base_url, href) if base_url else href
        entry_id = _child_text(element, "id") or f"entry-{index}"
        title = _child_text(element, "title") or entry_id
        extra: dict[str, str] = {}
        mime_type = acquisition_link.attrib.get("type", "").strip()
        if mime_type:
            extra["mime_type"] = mime_type

        refs.append(
            ChapterRef(
                id=entry_id,
                title=title,
                uri=resolved_uri,
                source_id="opds",
                extra=extra,
            )
        )

    return refs


class OpdsSource:
    """Fetches chapter lists and .cbz/.zip downloads from an authorized OPDS server."""

    id = "opds"
    label = "OPDS Feed (Komga / Kavita / Suwayomi)"

    def __init__(
        self,
        timeout: float = 30.0,
        headers: dict[str, str] | None = None,
    ) -> None:
        self._timeout = timeout
        self._headers = dict(headers) if headers else {}

    def can_handle(self, uri: str) -> bool:
        parsed = urlparse(uri)
        return parsed.scheme in ("http", "https") and bool(parsed.netloc)

    def list_chapters(self, uri: str) -> list[ChapterRef]:
        response = httpx.get(
            uri,
            timeout=self._timeout,
            headers=self._headers,
            follow_redirects=True,
        )
        response.raise_for_status()
        return parse_opds_feed(response.text, base_url=str(response.url))

    def fetch_chapter(self, ref: ChapterRef, dest_dir: Path) -> Path:
        dest_root = dest_dir.expanduser().resolve()
        dest_root.mkdir(parents=True, exist_ok=True)

        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".cbz", delete=False) as tmp_file:
                tmp_path = Path(tmp_file.name)
                with httpx.stream(
                    "GET",
                    ref.uri,
                    timeout=self._timeout,
                    headers=self._headers,
                    follow_redirects=True,
                ) as response:
                    response.raise_for_status()
                    for chunk in response.iter_bytes():
                        tmp_file.write(chunk)

            archive_ref = ChapterRef(
                id=ref.id,
                title=ref.title,
                uri=str(tmp_path),
                source_id="archive",
            )
            return ArchiveSource().fetch_chapter(archive_ref, dest_root)
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink()
