"""Tests for Stage 2: Scene director, glossary, and pronunciation overrides."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import types
from typing import Any

import pytest

from manhwa_recap.director import (
    apply_pronunciations,
    direct_with_gemini,
    export_director_prompt,
    export_readable_script,
    load_pronunciations,
    strip_tone_tags,
    validate_beat_sheet,
)
from manhwa_recap.models import Beat, BeatSheet, PanelInfo, PanelManifest, PanelOverride


def _make_manifest(ids: list[str], tmp_path: Path | None = None) -> PanelManifest:
    panels: list[PanelInfo] = []
    for pid in ids:
        if tmp_path is not None:
            full = tmp_path / f"{pid}.jpg"
            full.write_bytes(b"\xff\xd8\xff\xd9")
            director = tmp_path / "director_panels" / f"{pid}.jpg"
            director.parent.mkdir(parents=True, exist_ok=True)
            director.write_bytes(b"\xff\xd8\xff\xe0")
            panels.append(
                PanelInfo(
                    id=pid,
                    path=str(full),
                    director_path=str(director),
                    width=800,
                    height=1000,
                    source_files=["001.webp"],
                )
            )
        else:
            panels.append(
                PanelInfo(
                    id=pid,
                    path=f"{pid}.jpg",
                    width=800,
                    height=1000,
                    source_files=["001.webp"],
                )
            )
    return PanelManifest(
        chapter_id="ch01",
        panels=panels,
        sheets=["/work/sheets/sheet_01.jpg", "/work/sheets/sheet_02.jpg"],
    )


def test_pronunciations_word_boundary_and_case_insensitive():
    text = "Pyo Wol fights pyo wol's shadow. Myopic stays untouched."
    out = apply_pronunciations(text, {"Pyo Wol": "Pyoh Wohl", "Pyo": "Pyoh"})
    assert "Pyoh Wohl fights Pyoh Wohl's shadow." in out
    assert "Myopic" in out


def test_pronunciations_single_pass_no_chain_and_punctuation():
    assert apply_pronunciations("Hello world", {}) == "Hello world"
    # Single-pass replacement prevents chained mutation
    assert apply_pronunciations("Alpha meets Beta.", {"Alpha": "Alpha Beta", "Beta": "Gamma"}) == (
        "Alpha Beta meets Gamma."
    )
    # Non-word trailing character key works cleanly
    assert apply_pronunciations("Dr. Kim arrived.", {"Dr.": "Doctor"}) == "Doctor Kim arrived."


def test_load_pronunciations_merge_precedence(tmp_path: Path):
    series_dir = tmp_path / "series"
    series_dir.mkdir()
    (series_dir / "pronunciations.json").write_text(
        json.dumps({"Pyo Wol": "Pyo-1", "Hao": "How"}),
        encoding="utf-8",
    )
    extra = tmp_path / "extra.json"
    extra.write_text(
        json.dumps({"Pyo Wol": "Pyoh Wohl", "Jianghu": "Jahng-hoo"}),
        encoding="utf-8",
    )
    bs = BeatSheet(
        series_title="Reaper",
        chapter_id="ch01",
        pronunciations={"Hao": "Hao-override", "Dan": "Dahn"},
    )

    merged = load_pronunciations(series_dir, extra_path=extra, beat_sheet=bs)
    assert merged == {
        "Pyo Wol": "Pyoh Wohl",
        "Hao": "Hao-override",
        "Jianghu": "Jahng-hoo",
        "Dan": "Dahn",
    }

    # Missing files and None inputs are tolerated cleanly
    assert load_pronunciations(tmp_path / "missing_series") == {}
    assert load_pronunciations(None) == {}


def test_strip_tone_tags_keeps_spoken_words():
    assert strip_tone_tags("[whispering] Stay still. [pause] Now strike!") == "Stay still. Now strike!"
    assert strip_tone_tags("[low-voice] Wait [beat_1], listen [intense].") == "Wait, listen."
    assert strip_tone_tags("  [dramatic pause]  ") == ""


def test_validate_beatsheet_catches_missing_and_out_of_order_panels():
    manifest = PanelManifest(
        chapter_id="ch01",
        panels=[
            PanelInfo(id="001_01", path="a.jpg", width=800, height=1000, source_files=["001.webp"]),
            PanelInfo(id="001_02", path="b.jpg", width=800, height=1000, source_files=["001.webp"]),
            PanelInfo(id="001_03", path="c.jpg", width=800, height=1000, source_files=["001.webp"]),
        ],
    )
    bs_bad = BeatSheet(
        series_title="S",
        chapter_id="ch01",
        chapter_recap="",
        beats=[Beat(id="b01", panels=["001_02", "001_01"], text="Hi.", mood="calm")],
    )
    errs = validate_beat_sheet(bs_bad, manifest)
    assert any("missing" in e.lower() for e in errs)
    assert any("order" in e.lower() for e in errs)


def test_validate_beatsheet_valid_and_edge_errors():
    manifest = _make_manifest(["001_01", "001_02", "001_03"])
    bs_ok = BeatSheet(
        series_title="Reaper",
        chapter_id="ch01",
        skip_panels=["001_02"],
        beats=[
            Beat(
                id="b01",
                panels=["001_01", "001_03"],
                text="He stepped forward.",
                mood="tense",
                panel_overrides={"001_03": PanelOverride(camera="punch_in")},
            )
        ],
    )
    assert validate_beat_sheet(bs_ok, manifest) == []

    bs_dupes = BeatSheet(
        series_title="Reaper",
        chapter_id="ch01",
        skip_panels=["001_03", "999_99"],
        beats=[
            Beat(id="b01", panels=["001_01", "001_01", "888_88"], text="A", mood="calm"),
            Beat(id="b02", panels=["001_03"], text="B", mood="calm"),
        ],
    )
    errs = validate_beat_sheet(bs_dupes, manifest)
    assert any("unknown" in e.lower() and "888_88" in e for e in errs)
    assert any("unknown" in e.lower() and "999_99" in e for e in errs)
    assert any("duplicate" in e.lower() and "001_01" in e for e in errs)
    assert any("001_03" in e and "skip" in e.lower() for e in errs)
    assert any("missing" in e.lower() and "001_02" in e for e in errs)


def test_export_readable_script_strips_tags(tmp_path: Path):
    bs = BeatSheet(
        series_title="Reaper",
        chapter_id="ch01",
        chapter_recap="Done.",
        beats=[Beat(id="b01", panels=["001_01"], text="[intense] They found him.", mood="tense")],
    )
    p = export_readable_script(bs, tmp_path / "script.txt")
    content = p.read_text(encoding="utf-8")
    assert "[intense]" not in content and "They found him." in content


def test_export_director_prompt_includes_sheets_schema_and_context(tmp_path: Path):
    manifest = _make_manifest(["001_01", "001_02"])
    prompt_path = export_director_prompt(
        manifest,
        tmp_path / "prompt_out",
        series_context="Pyo Wol is an assassin of the Wudang arc.",
        prev_recap="Last chapter he escaped the cave.",
    )
    assert prompt_path == tmp_path / "prompt_out" / "director_prompt.txt"
    content = prompt_path.read_text(encoding="utf-8")
    assert "sheets/sheet_01.jpg" in content
    assert "sheets/sheet_02.jpg" in content
    expected_sheets_dir = str((tmp_path / "prompt_out" / "sheets").resolve())
    assert f"Contact sheets folder (local path): {expected_sheets_dir}" in content
    assert str((tmp_path / "prompt_out" / "sheets" / "sheet_01.jpg").resolve()) in content
    assert str((tmp_path / "prompt_out" / "sheets" / "sheet_02.jpg").resolve()) in content
    assert "001_01" in content and "001_02" in content
    assert "Pyo Wol is an assassin" in content
    assert "Last chapter he escaped the cave." in content
    for key in ("series_title", "chapter_id", "chapter_recap", "skip_panels", "pronunciations", "beats"):
        assert key in content
    assert "riser" not in content.lower()
    assert "sparingly" in content.lower()
    assert "whoosh" in content.lower()
    assert "3-second" in content.lower()
    assert "cliffhanger" in content.lower()


def test_direct_with_gemini_requires_api_key(tmp_path: Path):
    manifest = _make_manifest(["001_01"], tmp_path)
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        direct_with_gemini(manifest, api_key="   ")


def test_direct_with_gemini_missing_package_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    manifest = _make_manifest(["001_01"], tmp_path)
    monkeypatch.setitem(sys.modules, "google", types.ModuleType("google"))
    monkeypatch.setitem(sys.modules, "google.genai", None)
    with pytest.raises(ImportError, match="google-genai"):
        direct_with_gemini(manifest, api_key="test-key-not-real")


def _install_fake_genai(monkeypatch: pytest.MonkeyPatch, responses: list[str]) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    idx = {"i": 0}

    class FakePart:
        @staticmethod
        def from_bytes(*, data: bytes, mime_type: str) -> dict[str, Any]:
            return {"bytes": data, "mime_type": mime_type}

        @staticmethod
        def from_text(*, text: str) -> dict[str, Any]:
            return {"text": text}

    class FakeConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class FakeModels:
        def generate_content(self, *, model: str, contents: Any, config: Any) -> Any:
            calls.append({"model": model, "contents": contents, "config": config})
            text = responses[idx["i"]]
            idx["i"] += 1
            return types.SimpleNamespace(text=text)

    class FakeClient:
        def __init__(self, *, api_key: str) -> None:
            self.api_key = api_key
            self.models = FakeModels()

    google_mod = types.ModuleType("google")
    genai_mod = types.ModuleType("google.genai")
    types_mod = types.ModuleType("google.genai.types")
    types_mod.Part = FakePart  # type: ignore[attr-defined]
    types_mod.GenerateContentConfig = FakeConfig  # type: ignore[attr-defined]
    genai_mod.Client = FakeClient  # type: ignore[attr-defined]
    genai_mod.types = types_mod  # type: ignore[attr-defined]
    google_mod.genai = genai_mod  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "google", google_mod)
    monkeypatch.setitem(sys.modules, "google.genai", genai_mod)
    monkeypatch.setitem(sys.modules, "google.genai.types", types_mod)
    return calls


def test_direct_with_gemini_batches_recap_and_retries_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    manifest = _make_manifest(["001_01", "001_02", "001_03"], tmp_path)

    # Batch 1 attempt 1: invalid (missing 001_02)
    b1_bad = json.dumps({
        "series_title": "Reaper",
        "chapter_id": "ch01",
        "chapter_recap": "Bad recap.",
        "beats": [{"id": "b01", "panels": ["001_01"], "text": "Start.", "mood": "calm"}],
    })
    # Batch 1 attempt 2: valid
    b1_good = json.dumps({
        "series_title": "Reaper",
        "chapter_id": "ch01",
        "chapter_recap": "He wakes in darkness.",
        "pronunciations": {"Pyo Wol": "Pyoh Wohl"},
        "beats": [
            {"id": "b01", "panels": ["001_01", "001_02"], "text": "He wakes.", "mood": "tense"}
        ],
    })
    # Batch 2 attempt 1: valid (reuses beat id b01 to verify renumbering)
    b2_good = json.dumps({
        "series_title": "Reaper",
        "chapter_id": "ch01",
        "chapter_recap": "He wakes and draws his dagger.",
        "beats": [{"id": "b01", "panels": ["001_03"], "text": "He draws.", "mood": "action"}],
    })

    calls = _install_fake_genai(monkeypatch, [b1_bad, b1_good, b2_good])
    result = direct_with_gemini(
        manifest,
        api_key="dummy-key",
        model="gemini-2.5-flash",
        series_context="Dark murim tale.",
        prev_recap="Previously trapped.",
        batch_size=2,
    )

    assert len(calls) == 3
    # Verify retry received validation error feedback
    retry_contents = json.dumps(calls[1]["contents"], default=str)
    assert "missing" in retry_contents.lower() and "001_02" in retry_contents
    # Verify batch 2 received rolling recap from batch 1
    b2_contents = json.dumps(calls[2]["contents"], default=str)
    assert "He wakes in darkness." in b2_contents
    assert "Dark murim tale." in b2_contents
    # Verify director_path bytes (\xff\xd8\xff\xe0) were used rather than full path bytes
    b1_image_bytes = [
        item["bytes"]
        for item in calls[0]["contents"]
        if isinstance(item, dict) and "bytes" in item
    ]
    assert b1_image_bytes == [b"\xff\xd8\xff\xe0", b"\xff\xd8\xff\xe0"]

    assert result.series_title == "Reaper"
    assert result.chapter_recap == "He wakes and draws his dagger."
    assert result.pronunciations == {"Pyo Wol": "Pyoh Wohl"}
    assert [b.id for b in result.beats] == ["b01", "b02"]
    assert validate_beat_sheet(result, manifest) == []


def test_direct_with_gemini_raises_after_failed_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    manifest = _make_manifest(["001_01", "001_02"], tmp_path)
    bad = json.dumps({
        "series_title": "Reaper",
        "chapter_id": "ch01",
        "beats": [{"id": "b01", "panels": ["001_02", "001_01"], "text": "Wrong.", "mood": "calm"}],
    })
    calls = _install_fake_genai(monkeypatch, [bad, bad])
    with pytest.raises(ValueError, match="validation"):
        direct_with_gemini(manifest, api_key="dummy-key", batch_size=10)
    assert len(calls) == 2


def test_build_readable_script_and_combined_director_prompt(tmp_path: Path):
    from manhwa_recap.director import build_readable_script, export_combined_director_prompt

    bs1 = BeatSheet(
        series_title="Test",
        chapter_id="ch01",
        beats=[Beat(id="b01", panels=["001_01"], text="[whispering] Pyo rises.", mood="tense")],
    )
    bs2 = BeatSheet(
        series_title="Test",
        chapter_id="ch02",
        beats=[Beat(id="b01", panels=["002_01"], text="[pause] Dawn breaks.", mood="calm")],
    )
    script = build_readable_script([bs1, bs2], pronunciations={"Pyo": "Pyoh"})
    assert script == "Pyoh rises.\n\nDawn breaks.\n"
    assert "[whispering]" not in script
    assert "[pause]" not in script

    m1 = _make_manifest(["001_01"], tmp_path)
    m2 = _make_manifest(["002_01"], tmp_path)
    m1.chapter_id = "ch01"
    m2.chapter_id = "ch02"
    m1.sheets = [str(tmp_path / "sheet_01.jpg")]
    m2.sheets = [str(tmp_path / "sheet_01.jpg")]

    out_path = export_combined_director_prompt([("ch01", m1), ("ch02", m2)], tmp_path, series_context="Murim")
    assert out_path.name == "combined_director_prompt.txt"
    text = out_path.read_text(encoding="utf-8")
    assert "JSON array" in text
    assert "ch01/sheets/sheet_01.jpg" in text
    assert "ch02/sheets/sheet_01.jpg" in text
    ch1_sheets_dir = (tmp_path / "ch01" / "sheets").resolve()
    ch2_sheets_dir = (tmp_path / "ch02" / "sheets").resolve()
    assert f"Contact sheets folder (local path): {ch1_sheets_dir}" in text
    assert f"Contact sheets folder (local path): {ch2_sheets_dir}" in text
    assert str((ch1_sheets_dir / "sheet_01.jpg").resolve()) in text
    assert str((ch2_sheets_dir / "sheet_01.jpg").resolve()) in text
    assert "### Chapter 1: ch01" in text
    assert "### Chapter 2: ch02" in text
    assert "001_01" in text and "002_01" in text
    assert "riser" not in text.lower()
    assert "sparingly" in text.lower()
    assert "cliffhanger" in text.lower()

    # Flat batch sheets directory mode
    batch_dir = tmp_path / "batch_01"
    batch_sheets = batch_dir / "sheets"
    flat_out = export_combined_director_prompt(
        [("ch01", m1), ("ch02", m2)],
        batch_dir,
        flat_sheet_names={"ch01": ["01_ch01_sheet_01.jpg"], "ch02": ["02_ch02_sheet_01.jpg"]},
        sheets_dir=batch_sheets,
    )
    flat_text = flat_out.read_text(encoding="utf-8")
    assert f"Contact sheets folder (local path): {batch_sheets.resolve()}" in flat_text
    assert str((batch_sheets / "01_ch01_sheet_01.jpg").resolve()) in flat_text
    assert str((batch_sheets / "02_ch02_sheet_01.jpg").resolve()) in flat_text


def test_validate_beatsheet_allows_opening_hook_flash_forward():
    manifest = _make_manifest(["001_01", "001_02", "001_03"])
    bs_hook = BeatSheet(
        series_title="Reaper",
        chapter_id="ch01",
        beats=[
            Beat(id="b01", panels=["001_03"], text="One blade ended them all.", mood="action", is_hook=True),
            Beat(id="b02", panels=["001_01"], text="Hours earlier.", mood="calm"),
            Beat(id="b03", panels=["001_02"], text="They laughed at him.", mood="tense"),
            Beat(id="b04", panels=["001_03"], text="Then he struck.", mood="action"),
        ],
    )
    assert validate_beat_sheet(bs_hook, manifest) == []

    # Without is_hook=True, flashing forward to 001_03 fails duplicate + order checks
    bs_no_hook = bs_hook.model_copy(
        update={
            "beats": [
                bs_hook.beats[0].model_copy(update={"is_hook": False}),
                *bs_hook.beats[1:],
            ]
        }
    )
    errs = validate_beat_sheet(bs_no_hook, manifest)
    assert any("duplicate" in e.lower() or "order" in e.lower() for e in errs)


def test_director_prompt_tags_bubble_only_and_enforces_pacing_rules(tmp_path: Path):
    manifest = _make_manifest(["001_01", "001_02"])
    manifest.panels[1] = manifest.panels[1].model_copy(update={"is_bubble_only": True})
    prompt_path = export_director_prompt(manifest, tmp_path / "p_bubble")
    text = prompt_path.read_text(encoding="utf-8")
    assert "001_02 (800x1000) [bubble-only: put in skip_panels]" in text
    assert "is_hook" in text
    assert "1-3 seconds" in text
    assert "no single-bubble" in text.lower()
    assert "cliffhanger" in text.lower()
    assert "3-second" in text.lower()
    assert "riser" not in text.lower()
