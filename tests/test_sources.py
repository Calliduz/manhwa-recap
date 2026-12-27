import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from manhwa_recap.models import ChapterRef
from manhwa_recap.sources import SourceRegistry, natural_sort_key
from manhwa_recap.sources.archive import ArchiveSource
from manhwa_recap.sources.local_folder import LocalFolderSource
from manhwa_recap.sources.opds import OpdsSource, parse_opds_feed


def test_natural_sort_order():
    items = ["ch10", "ch2", "ch1", "009.webp", "002.webp"]
    assert sorted(items, key=natural_sort_key) == [
        "002.webp",
        "009.webp",
        "ch1",
        "ch2",
        "ch10",
    ]


def test_local_folder_single_and_series(tmp_path: Path):
    series = tmp_path / "series"
    for ch in ("ch10", "ch2"):
        d = series / ch
        d.mkdir(parents=True)
        (d / "001.png").write_bytes(b"img")
    src = LocalFolderSource()
    refs = src.list_chapters(str(series))
    assert [r.id for r in refs] == ["ch2", "ch10"]
    single = src.list_chapters(str(series / "ch2"))
    assert len(single) == 1 and single[0].id == "ch2"
    assert src.fetch_chapter(single[0], tmp_path / "dest") == (series / "ch2").resolve()


def test_local_folder_can_handle_and_missing(tmp_path: Path):
    src = LocalFolderSource()
    assert src.can_handle(str(tmp_path)) is True
    assert src.can_handle("http://localhost:25600/opds/") is False
    assert src.can_handle("https://example.com/feed") is False
    with pytest.raises(FileNotFoundError):
        src.list_chapters(str(tmp_path / "nonexistent"))


def test_archive_cbz_extract(tmp_path: Path):
    cbz = tmp_path / "ch01.cbz"
    with zipfile.ZipFile(cbz, "w") as zf:
        zf.writestr("002.jpg", b"b")
        zf.writestr("001.jpg", b"a")
        zf.writestr("../escape.jpg", b"bad")
    src = ArchiveSource()
    refs = src.list_chapters(str(cbz))
    out = src.fetch_chapter(refs[0], tmp_path / "out")
    assert sorted(p.name for p in out.iterdir()) == ["001.jpg", "002.jpg"]
    assert not (tmp_path / "escape.jpg").exists()


def test_archive_zip_slip_variants_and_folder_discovery(tmp_path: Path):
    archive_dir = tmp_path / "arcs"
    archive_dir.mkdir()
    ch10 = archive_dir / "ch10.zip"
    ch2 = archive_dir / "ch2.cbz"
    with zipfile.ZipFile(ch10, "w") as zf:
        zf.writestr("001.webp", b"ok")
    with zipfile.ZipFile(ch2, "w") as zf:
        zf.writestr("001.png", b"ok")
        zf.writestr("/abs/evil.jpg", b"bad")
        zf.writestr("..\\win_escape.jpg", b"bad")
        zf.writestr("sub/../../escape2.jpg", b"bad")
        zf.writestr("C:/drive_evil.jpg", b"bad")
        zf.writestr("C:\\drive_evil2.jpg", b"bad")
        zf.writestr("__MACOSX/._001.png", b"junk")
        zf.writestr("ComicInfo.xml", b"<xml/>")

    src = ArchiveSource()
    assert src.can_handle(str(ch2)) is True
    assert src.can_handle(str(archive_dir)) is True
    assert src.can_handle("https://example.com/ch1.cbz") is False

    refs = src.list_chapters(str(archive_dir))
    assert [r.id for r in refs] == ["ch2", "ch10"]

    out = src.fetch_chapter(refs[0], tmp_path / "extracted")
    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()) == [
        "001.png"
    ]
    assert not (tmp_path / "win_escape.jpg").exists()
    assert not (tmp_path / "escape2.jpg").exists()


def test_opds_xml_feed_parsing():
    xml = """<?xml version="1.0" encoding="utf-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry><id>ep-1</id><title>Chapter 1</title>
        <link rel="http://opds-spec.org/acquisition" type="application/vnd.comicbook+zip" href="/ch1.cbz"/>
      </entry>
    </feed>"""
    refs = parse_opds_feed(xml, base_url="http://localhost:25600/opds/")
    assert len(refs) == 1 and refs[0].uri == "http://localhost:25600/ch1.cbz"
    assert refs[0].source_id == "opds"
    assert refs[0].id == "ep-1"
    assert refs[0].title == "Chapter 1"


def test_opds_xml_ignores_non_acquisition_and_handles_open_access():
    xml = """<?xml version="1.0" encoding="utf-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>nav-1</id>
        <title>Series Folder</title>
        <link rel="subsection" type="application/atom+xml" href="series/1"/>
      </entry>
      <entry>
        <id>ep-2</id>
        <title>Chapter 2</title>
        <link rel="image/jpeg" href="/thumb.jpg"/>
        <link rel="http://opds-spec.org/acquisition/open-access" type="application/vnd.comicbook+zip" href="files/ch2.cbz"/>
      </entry>
    </feed>"""
    refs = parse_opds_feed(xml, base_url="http://localhost:25600/opds/series/")
    assert len(refs) == 1
    assert refs[0].id == "ep-2"
    assert refs[0].uri == "http://localhost:25600/opds/series/files/ch2.cbz"


def test_opds_source_can_handle_and_fetch_chapter(tmp_path: Path):
    src = OpdsSource()
    assert src.can_handle("http://localhost:25600/opds/v1.2/catalog") is True
    assert src.can_handle("https://kavita.example/api/opds") is True
    assert src.can_handle(str(tmp_path)) is False

    cbz_bytes_path = tmp_path / "sample.cbz"
    with zipfile.ZipFile(cbz_bytes_path, "w") as zf:
        zf.writestr("001.jpg", b"page1")
    cbz_bytes = cbz_bytes_path.read_bytes()

    ref = ChapterRef(
        id="ep-1",
        title="Chapter 1",
        uri="http://localhost:25600/ch1.cbz",
        source_id="opds",
    )

    mock_response = MagicMock()
    mock_response.raise_for_status = MagicMock()
    mock_response.iter_bytes = MagicMock(return_value=[cbz_bytes])
    mock_ctx = MagicMock()
    mock_ctx.__enter__ = MagicMock(return_value=mock_response)
    mock_ctx.__exit__ = MagicMock(return_value=False)

    with patch("manhwa_recap.sources.opds.httpx.stream", return_value=mock_ctx):
        out = src.fetch_chapter(ref, tmp_path / "opds_out")

    assert sorted(p.name for p in out.iterdir()) == ["001.jpg"]


def test_registry_builtin_order_and_resolution(tmp_path: Path):
    cbz = tmp_path / "ch01.cbz"
    with zipfile.ZipFile(cbz, "w") as zf:
        zf.writestr("001.png", b"x")

    reg = SourceRegistry()
    assert [s.id for s in reg.list_sources()] == ["archive", "local_folder", "opds"]
    assert reg.resolve(str(cbz)).id == "archive"
    assert reg.resolve(str(tmp_path)).id == "archive"  # folder containing .cbz prefers archive
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    (img_dir / "001.png").write_bytes(b"x")
    assert reg.resolve(str(img_dir)).id == "local_folder"
    assert reg.resolve("http://localhost:25600/opds/").id == "opds"
    assert reg.resolve("anything", source_id="local_folder").id == "local_folder"

    with pytest.raises(ValueError):
        reg.resolve("unknown://foo")
    with pytest.raises(ValueError):
        reg.resolve("http://localhost:25600/opds/", source_id="missing")


def test_registry_loads_external_plugin(tmp_path: Path):
    plugin = tmp_path / "custom_src.py"
    plugin.write_text(
        '''
from pathlib import Path
from manhwa_recap.models import ChapterRef
class DummySource:
    id = "dummy"
    label = "Dummy"
    def can_handle(self, uri: str) -> bool: return uri.startswith("dummy://")
    def list_chapters(self, uri: str): return [ChapterRef(id="d1", title="D1", uri=uri, source_id=self.id)]
    def fetch_chapter(self, ref, dest_dir: Path) -> Path: return dest_dir
def register(): return [DummySource()]
''',
        encoding="utf-8",
    )
    reg = SourceRegistry()
    assert reg.load_plugins(tmp_path) == 1
    assert reg.resolve("dummy://test").id == "dummy"


def test_registry_loads_entry_point_plugin(tmp_path: Path):
    class EpSource:
        id = "ep_dummy"
        label = "EP Dummy"

        def can_handle(self, uri: str) -> bool:
            return uri.startswith("ep://")

        def list_chapters(self, uri: str):
            return [ChapterRef(id="e1", title="E1", uri=uri, source_id=self.id)]

        def fetch_chapter(self, ref: ChapterRef, dest_dir: Path) -> Path:
            return dest_dir

    fake_ep = MagicMock()
    fake_ep.name = "ep_dummy"
    fake_ep.load = MagicMock(return_value=lambda: [EpSource()])

    with patch("manhwa_recap.sources.entry_points", return_value=[fake_ep]):
        reg = SourceRegistry()
        assert reg.load_plugins(tmp_path) == 1
        assert reg.resolve("ep://series").id == "ep_dummy"


def test_archive_nested_cbz_series_pack(tmp_path: Path):
    import io

    def _make_cbz_bytes(entries: dict[str, bytes]) -> bytes:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as inner:
            for name, data in entries.items():
                inner.writestr(name, data)
        return buf.getvalue()

    series_zip = tmp_path / "SeriesPack.zip"
    with zipfile.ZipFile(series_zip, "w") as outer:
        outer.writestr("Chapter 10_def.cbz", _make_cbz_bytes({"001.jpg": b"c10"}))
        outer.writestr("Chapter 2_abc.cbz", _make_cbz_bytes({"001.png": b"c2"}))
        outer.writestr(
            "Chapter 1_xyz.cbz",
            _make_cbz_bytes(
                {
                    "002.webp": b"p2",
                    "001.webp": b"p1",
                    "../evil_inner.jpg": b"bad",
                }
            ),
        )
        outer.writestr("__MACOSX/._Chapter 1_xyz.cbz", b"junk")

    src = ArchiveSource()
    refs = src.list_chapters(str(series_zip))
    assert [r.id for r in refs] == ["Chapter 1_xyz", "Chapter 2_abc", "Chapter 10_def"]
    assert refs[0].extra["nested_member"] == "Chapter 1_xyz.cbz"

    out = src.fetch_chapter(refs[0], tmp_path / "ch1_out")
    assert sorted(p.name for p in out.iterdir()) == ["001.webp", "002.webp"]
    assert not (tmp_path / "evil_inner.jpg").exists()


def test_archive_multi_subfolder_series_zip(tmp_path: Path):
    series_zip = tmp_path / "FoldersPack.zip"
    with zipfile.ZipFile(series_zip, "w") as zf:
        zf.writestr("ch10/001.jpg", b"c10")
        zf.writestr("ch2/002.jpg", b"c2b")
        zf.writestr("ch2/001.jpg", b"c2a")

    src = ArchiveSource()
    refs = src.list_chapters(str(series_zip))
    assert [r.id for r in refs] == ["ch2", "ch10"]
    assert refs[0].extra["subpath"] == "ch2"

    out = src.fetch_chapter(refs[0], tmp_path / "ch2_out")
    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()) == [
        "001.jpg",
        "002.jpg",
    ]
