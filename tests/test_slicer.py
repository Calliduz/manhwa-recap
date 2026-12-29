import cv2
import numpy as np
from pathlib import Path

from manhwa_recap.models import PanelManifest
from manhwa_recap.slicer import slice_chapter


def _draw_textured_block(canvas, y0, y1, color):
    rng = np.random.default_rng(y0 + 1)
    canvas[y0:y1, :] = color
    for x in range(40, canvas.shape[1] - 40, 60):
        cv2.rectangle(canvas, (x, y0 + 20), (x + 35, y1 - 20), (int(rng.integers(20, 220)), 80, 180), 3)


def test_cross_file_mid_panel_stitching(tmp_path: Path):
    # Strip 1 ends mid-panel (textured at bottom); Strip 2 begins mid-panel (textured at top)
    in_dir = tmp_path / "ch01"
    in_dir.mkdir()
    s1 = np.full((600, 400, 3), 255, dtype=np.uint8)
    _draw_textured_block(s1, 0, 260, (40, 40, 60))    # complete top panel
    _draw_textured_block(s1, 340, 600, (90, 60, 40))  # split panel top half
    s2 = np.full((500, 400, 3), 255, dtype=np.uint8)
    _draw_textured_block(s2, 0, 260, (90, 60, 40))    # split panel bottom half
    _draw_textured_block(s2, 340, 500, (60, 90, 40))  # < 220px min panel height -> skipped
    cv2.imwrite(str(in_dir / "001.png"), s1)
    cv2.imwrite(str(in_dir / "002.png"), s2)

    manifest = slice_chapter(in_dir, tmp_path / "out", chapter_id="ch01")
    # Expect stitched panel (~520px tall) instead of two chopped ~260px fragments
    assert len(manifest.panels) == 2
    assert manifest.panels[0].id == "001_01"
    assert manifest.panels[0].source_files == ["001.png"]
    assert manifest.panels[1].id == "001_02"
    assert manifest.panels[1].height >= 500
    assert manifest.panels[1].source_files == ["001.png", "002.png"]


def test_internal_sub_panel_split_and_blank_filter(tmp_path: Path):
    in_dir = tmp_path / "ch02"
    in_dir.mkdir()
    # Ultra-tall strip (h/w = 3.2 > 2.8) with crisp solid white internal divider spanning 100% width
    s = np.full((1280, 400, 3), 255, dtype=np.uint8)
    _draw_textured_block(s, 0, 580, (30, 30, 50))
    _draw_textured_block(s, 610, 1280, (50, 30, 30))
    cv2.imwrite(str(in_dir / "001.png"), s)
    # Blank strip must be skipped (edge_density < 0.45)
    cv2.imwrite(str(in_dir / "002.png"), np.full((500, 400, 3), 255, dtype=np.uint8))

    manifest = slice_chapter(in_dir, tmp_path / "out", chapter_id="ch02")
    assert len(manifest.panels) == 2
    assert (tmp_path / "out" / "sheets" / "sheet_01.jpg").exists()
    assert (tmp_path / "out" / "panel_manifest.json").exists()


def test_internal_sub_panel_split_with_non_gutter_divider(tmp_path: Path):
    in_dir = tmp_path / "ch03"
    in_dir.mkdir()
    # Ultra-tall panel (h/w = 3.2 > 2.8) with mid-gray internal band (not white/black gutter)
    # and a thin vertical border covering < 10% width so only internal sub-panel split catches it.
    s = np.full((1280, 400, 3), 128, dtype=np.uint8)
    _draw_textured_block(s, 0, 620, (40, 50, 70))
    _draw_textured_block(s, 636, 1280, (70, 45, 40))
    cv2.rectangle(s, (10, 620), (16, 636), (20, 20, 20), -1)  # 7px / 400px < 10% width
    cv2.imwrite(str(in_dir / "001.png"), s)

    manifest = slice_chapter(in_dir, tmp_path / "out", chapter_id="ch03")
    assert len(manifest.panels) == 2
    assert manifest.panels[0].id == "001_01"
    assert manifest.panels[1].id == "001_02"
    assert manifest.panels[0].height >= 220
    assert manifest.panels[1].height >= 220


def test_cross_file_split_gutter_across_seam(tmp_path: Path):
    in_dir = tmp_path / "ch04"
    in_dir.mkdir()
    s1 = np.full((303, 400, 3), 255, dtype=np.uint8)
    _draw_textured_block(s1, 0, 300, (40, 40, 70))  # 3px white tail at bottom
    s2 = np.full((304, 400, 3), 255, dtype=np.uint8)
    _draw_textured_block(s2, 4, 304, (70, 40, 40))  # 4px white head at top (total 7px >= 6px)
    cv2.imwrite(str(in_dir / "001.png"), s1)
    cv2.imwrite(str(in_dir / "002.png"), s2)

    manifest = slice_chapter(in_dir, tmp_path / "out", chapter_id="ch04")
    assert len(manifest.panels) == 2
    assert manifest.panels[0].source_files == ["001.png"]
    assert manifest.panels[1].source_files == ["002.png"]


def test_director_downscale_manifest_and_sheets_pagination(tmp_path: Path):
    in_dir = tmp_path / "ch05"
    in_dir.mkdir()
    for idx in range(1, 6):
        s = np.full((300, 1200, 3), 255, dtype=np.uint8)
        _draw_textured_block(s, 0, 300, (30 + idx * 15, 50, 70))
        cv2.imwrite(str(in_dir / f"{idx}.png"), s)
        # Put a blank strip between each so they don't stitch
        cv2.imwrite(str(in_dir / f"{idx}b.png"), np.full((40, 1200, 3), 255, dtype=np.uint8))

    out_dir = tmp_path / "out"
    manifest = slice_chapter(in_dir, out_dir, chapter_id="ch05", max_panel_edge=1024)
    assert len(manifest.panels) == 5
    assert len(manifest.sheets) == 2
    assert (out_dir / "sheets" / "sheet_01.jpg").exists()
    assert (out_dir / "sheets" / "sheet_02.jpg").exists()

    first = manifest.panels[0]
    assert first.width == 1200
    assert first.height == 300
    assert first.content_hash
    full_img = cv2.imread(first.path)
    dir_img = cv2.imread(first.director_path)
    assert full_img is not None and full_img.shape[:2] == (300, 1200)
    assert dir_img is not None and max(dir_img.shape[:2]) <= 1024

    reloaded = PanelManifest.model_validate_json((out_dir / "panel_manifest.json").read_text(encoding="utf-8"))
    assert reloaded == manifest


def test_three_strip_stitching_and_width_mismatch_flush(tmp_path: Path):
    in_dir = tmp_path / "ch06"
    in_dir.mkdir()
    s1 = np.full((240, 400, 3), 255, dtype=np.uint8)
    _draw_textured_block(s1, 0, 240, (50, 60, 80))
    s2 = np.full((240, 400, 3), 255, dtype=np.uint8)
    _draw_textured_block(s2, 0, 240, (50, 60, 80))
    s3 = np.full((240, 400, 3), 255, dtype=np.uint8)
    _draw_textured_block(s3, 0, 240, (50, 60, 80))
    s4 = np.full((300, 500, 3), 255, dtype=np.uint8)  # mismatched width triggers flush
    _draw_textured_block(s4, 0, 300, (80, 50, 60))
    cv2.imwrite(str(in_dir / "001.png"), s1)
    cv2.imwrite(str(in_dir / "002.png"), s2)
    cv2.imwrite(str(in_dir / "003.png"), s3)
    cv2.imwrite(str(in_dir / "004.png"), s4)

    manifest = slice_chapter(in_dir, tmp_path / "out", chapter_id="ch06")
    assert len(manifest.panels) == 2
    assert manifest.panels[0].id == "001_01"
    assert manifest.panels[0].height == 720
    assert manifest.panels[0].source_files == ["001.png", "002.png", "003.png"]
    assert manifest.panels[1].id == "004_01"
    assert manifest.panels[1].width == 500


def test_natural_sort_order_and_empty_dir(tmp_path: Path):
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    out_empty = tmp_path / "out_empty"
    empty_manifest = slice_chapter(empty_dir, out_empty, chapter_id="empty")
    assert empty_manifest.chapter_id == "empty"
    assert empty_manifest.panels == []
    assert empty_manifest.sheets == []
    assert (out_empty / "panel_manifest.json").exists()

    ch_dir = tmp_path / "nat"
    ch_dir.mkdir()
    s2 = np.full((300, 400, 3), 255, dtype=np.uint8)
    _draw_textured_block(s2, 0, 260, (40, 60, 80))
    s10 = np.full((300, 400, 3), 255, dtype=np.uint8)
    _draw_textured_block(s10, 0, 260, (80, 60, 40))
    cv2.imwrite(str(ch_dir / "10.png"), s10)
    cv2.imwrite(str(ch_dir / "2.png"), s2)

    manifest = slice_chapter(ch_dir, tmp_path / "out_nat", chapter_id="nat")
    assert [p.id for p in manifest.panels] == ["2_01", "10_01"]


def test_flat_non_blank_panel_filtered_by_canny_edge_density(tmp_path: Path):
    in_dir = tmp_path / "ch_flat"
    in_dir.mkdir()
    # Solid mid-gray strip is not white/black gutter, so it reaches the Canny blank filter
    flat = np.full((300, 400, 3), 120, dtype=np.uint8)
    cv2.imwrite(str(in_dir / "001.png"), flat)

    manifest = slice_chapter(in_dir, tmp_path / "out_flat", chapter_id="ch_flat")
    assert manifest.panels == []


def test_adaptive_contact_sheets_keep_tall_and_ultratall_panels_readable(tmp_path: Path):
    # 4 tall panels (800x1500) should paginate into 2 readable sheets (2 panels per sheet)
    tall_dir = tmp_path / "ch_tall"
    tall_dir.mkdir()
    for idx in range(1, 5):
        img = np.full((1500, 800, 3), 255, dtype=np.uint8)
        _draw_textured_block(img, 0, 1500, (35 + idx * 18, 55, 75))
        cv2.imwrite(str(tall_dir / f"{idx:02d}.png"), img)
        cv2.imwrite(str(tall_dir / f"{idx:02d}b.png"), np.full((30, 800, 3), 255, dtype=np.uint8))

    out_tall = tmp_path / "out_tall"
    m_tall = slice_chapter(tall_dir, out_tall, chapter_id="ch_tall")
    assert len(m_tall.panels) == 4
    assert len(m_tall.sheets) == 2
    s1 = cv2.imread(m_tall.sheets[0])
    assert s1 is not None and s1.shape[1] >= 1600

    # 1 ultra-tall continuous panel (800x3400 without any flat divider) splits into wide tiles
    ut_dir = tmp_path / "ch_ut"
    ut_dir.mkdir()
    ut = np.full((3400, 800, 3), 42, dtype=np.uint8)
    rng = np.random.default_rng(77)
    for y in range(0, 3400, 60):
        col = (int(rng.integers(60, 220)), int(rng.integers(40, 200)), int(rng.integers(50, 230)))
        cv2.rectangle(ut, (20, y), (780, min(3399, y + 60)), col, 4)
    # Draw diagonal lines across full height so no horizontal row is uniform/flat
    for x in range(-3400, 800, 90):
        cv2.line(ut, (x, 0), (x + 3400, 3400), (180, 140, 210), 6)
    cv2.imwrite(str(ut_dir / "001.png"), ut)

    out_ut = tmp_path / "out_ut"
    m_ut = slice_chapter(ut_dir, out_ut, chapter_id="ch_ut")
    assert len(m_ut.panels) == 1
    assert len(m_ut.sheets) == 2
    s_ut = cv2.imread(m_ut.sheets[0])
    assert s_ut is not None and s_ut.shape[1] >= 1600


def test_slice_chapter_skip_director_assets_keeps_identical_panels(tmp_path: Path):
    in_dir = tmp_path / "ch_fast"
    in_dir.mkdir()
    img = np.full((600, 400, 3), 255, dtype=np.uint8)
    _draw_textured_block(img, 0, 600, (50, 90, 130))
    cv2.imwrite(str(in_dir / "001.png"), img)

    full_out = tmp_path / "out_full"
    fast_out = tmp_path / "out_fast"
    m_full = slice_chapter(in_dir, full_out, chapter_id="ch_fast", build_director_assets=True)
    m_fast = slice_chapter(in_dir, fast_out, chapter_id="ch_fast", build_director_assets=False)

    assert len(m_fast.panels) == len(m_full.panels) == 1
    assert m_fast.panels[0].id == m_full.panels[0].id
    assert m_fast.panels[0].width == m_full.panels[0].width
    assert m_fast.panels[0].height == m_full.panels[0].height
    assert m_fast.panels[0].content_hash == m_full.panels[0].content_hash
    assert m_fast.panels[0].director_path == ""
    assert m_fast.sheets == []
    assert not (fast_out / "director_panels").exists()
    assert not (fast_out / "sheets").exists()


def test_is_bubble_only_panel_flags_text_and_bubbles_but_keeps_art(tmp_path: Path):
    from manhwa_recap.slicer import _is_bubble_only_panel

    # 1. White speech bubble with black outline & text on white gutter
    b_white = np.full((600, 600, 3), 255, dtype=np.uint8)
    cv2.ellipse(b_white, (300, 300), (170, 110), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(b_white, (300, 300), (170, 110), 0, 0, 360, (20, 20, 20), 4)
    cv2.putText(b_white, "WAIT!", (220, 315), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (15, 15, 15), 4, cv2.LINE_AA)
    assert _is_bubble_only_panel(b_white) is True

    # 2. White speech bubble on black gutter
    b_black = np.zeros((600, 600, 3), dtype=np.uint8)
    cv2.ellipse(b_black, (300, 300), (180, 110), 0, 0, 360, (252, 252, 252), -1)
    cv2.putText(b_black, "NO!", (240, 315), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (15, 15, 15), 4, cv2.LINE_AA)
    assert _is_bubble_only_panel(b_black) is True

    # 3. Floating dark text on white gutter
    floating = np.full((420, 600, 3), 255, dtype=np.uint8)
    cv2.putText(floating, "THREE DAYS LATER", (80, 220), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (20, 20, 20), 4, cv2.LINE_AA)
    assert _is_bubble_only_panel(floating) is True

    # 4. Flat single-color rectangular narration box on white gutter
    narr = np.full((460, 640, 3), 255, dtype=np.uint8)
    cv2.rectangle(narr, (100, 130), (540, 330), (30, 30, 34), -1)
    cv2.putText(narr, "He never returned.", (145, 240), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (240, 240, 240), 2, cv2.LINE_AA)
    assert _is_bubble_only_panel(narr) is True

    # 5. Real colored textured art panel must NOT be flagged
    art = np.full((600, 600, 3), 255, dtype=np.uint8)
    _draw_textured_block(art, 20, 580, (30, 30, 50))
    assert _is_bubble_only_panel(art) is False

    # End-to-end slice marks bubble-only panel in manifest
    in_dir = tmp_path / "ch_bubbles"
    in_dir.mkdir()
    cv2.imwrite(str(in_dir / "001.png"), art)
    cv2.imwrite(str(in_dir / "002.png"), np.full((40, 600, 3), 255, dtype=np.uint8))
    cv2.imwrite(str(in_dir / "003.png"), b_white)
    manifest = slice_chapter(in_dir, tmp_path / "out_bubbles", chapter_id="ch_bubbles")
    assert len(manifest.panels) == 2
    assert manifest.panels[0].is_bubble_only is False
    assert manifest.panels[1].is_bubble_only is True

