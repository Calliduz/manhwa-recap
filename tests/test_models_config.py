from pathlib import Path
import pytest
from manhwa_recap.models import (
    Beat,
    BeatSheet,
    CaptionChunk,
    ChapterRef,
    PanelInfo,
    PanelManifest,
    PanelOverride,
    RenderConfig,
    TimelineSegment,
    WordTiming,
)
from manhwa_recap.config import load_env_keys, save_env_keys, mask_secret, resolution_for


def test_resolution_presets_strictly_9x16():
    assert resolution_for(fast=False) == (1080, 1920)
    assert resolution_for(fast=True) == (720, 1280)


def test_beatsheet_validates_mood_and_clip_override():
    bs = BeatSheet(
        series_title="Test",
        chapter_id="ch01",
        chapter_recap="Intro.",
        beats=[Beat(id="b01", panels=["001_01"], text="Hello.", mood="tense", clip_override=None)],
    )
    assert bs.beats[0].vfx == "none"
    with pytest.raises(ValueError):
        Beat(id="b02", panels=["001_02"], text="Bad.", mood="invalid_mood")


def test_env_key_roundtrip_and_masking(tmp_path: Path):
    env_file = tmp_path / ".env"
    save_env_keys({"GEMINI_API_KEY": "sk-test-1234567890"}, env_file)
    loaded = load_env_keys(env_file)
    assert loaded["GEMINI_API_KEY"] == "sk-test-1234567890"
    assert "123456" not in mask_secret(loaded["GEMINI_API_KEY"])
    assert mask_secret("").strip() == ""


def test_render_config_defaults():
    cfg = RenderConfig(source="ch01")
    assert cfg.mode == "recap"
    assert cfg.fps == 24
    assert cfg.karaoke is True
    assert cfg.captions is True
    assert cfg.split_parts is None


def test_env_key_honors_env_path_override_and_preserves_unrelated_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    env_file = tmp_path / "custom.env"
    env_file.write_text("# comment\nUNRELATED_KEY=keep-me\nGEMINI_API_KEY=old\n", encoding="utf-8")
    monkeypatch.setenv("MANHWA_RECAP_ENV_PATH", str(env_file))

    save_env_keys({"GEMINI_API_KEY": "new-secret-9876", "FISH_API_KEY": "fish-12345678"})
    loaded = load_env_keys()
    assert loaded["UNRELATED_KEY"] == "keep-me"
    assert loaded["GEMINI_API_KEY"] == "new-secret-9876"
    assert loaded["FISH_API_KEY"] == "fish-12345678"

    raw_text = env_file.read_text(encoding="utf-8")
    assert "# comment" in raw_text
    assert raw_text.count("GEMINI_API_KEY=") == 1

    assert mask_secret("abcd") == "****"
    masked_short = mask_secret("ab")
    assert "ab" not in masked_short
    masked_long = mask_secret("sk-test-1234567890")
    assert masked_long.endswith("7890")
    assert "123456" not in masked_long


def test_downstream_models_and_literal_validation():
    ref = ChapterRef(id="ch01", title="Chapter 1", uri="/tmp/ch01", source_id="local_folder")
    assert ref.source_id == "local_folder"

    panel = PanelInfo(id="001_01", path="a.jpg", width=800, height=1200, source_files=["001.webp"])
    manifest = PanelManifest(chapter_id="ch01", panels=[panel])
    assert manifest.panels[0].id == "001_01"

    ov = PanelOverride(camera="punch_in", vfx="crimson_eye", sfx=["impact"])
    assert ov.camera == "punch_in"
    ov_legacy = PanelOverride(sfx=["riser", "impact"])
    assert ov_legacy.sfx == ["impact"]
    beat_legacy = Beat(id="b_leg", panels=["001_01"], text="Hi", mood="calm", sfx=["riser", "whoosh"])
    assert beat_legacy.sfx == ["whoosh"]
    with pytest.raises(ValueError):
        PanelOverride(camera="spin_wildly")
    with pytest.raises(ValueError):
        PanelOverride(vfx="rainbow_sparkles")
    with pytest.raises(ValueError):
        PanelOverride(sfx=["explosion"])

    wt = WordTiming(text="Hello", start=0.0, end=0.5)
    chunk = CaptionChunk(text="Hello", start=0.0, end=0.5, words=[wt])
    assert chunk.words[0].text == "Hello"

    seg = TimelineSegment(
        beat_id="b01",
        panel_id="001_01",
        start_frame=0,
        n_frames=24,
        mood="tense",
        camera="pan_down",
        vfx="none",
        sfx=[],
    )
    assert seg.is_card is False
    assert seg.panel_path == ""
    assert seg.width == 0
    assert seg.height == 0

    with pytest.raises(ValueError):
        RenderConfig(source="ch01", mode="invalid")
    assert RenderConfig(source="ch01").caption_style == "outline"
    assert RenderConfig(source="ch01", caption_style="pill").caption_style == "pill"
    with pytest.raises(ValueError):
        RenderConfig(source="ch01", caption_style="neon_box")


def test_series_profiles_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from manhwa_recap.config import (
        delete_series_profile,
        load_series_profiles,
        save_series_profile,
    )

    profiles_file = tmp_path / "profiles.json"
    monkeypatch.setenv("MANHWA_RECAP_PROFILES_PATH", str(profiles_file))
    assert load_series_profiles() == {}

    save_series_profile(
        "Solo Leveling",
        {"pronunciations": {"Sung Jin-Woo": "Sung Jin Woo"}, "caption_style": "outline"},
    )
    loaded = load_series_profiles()
    assert "Solo Leveling" in loaded
    assert loaded["Solo Leveling"]["pronunciations"] == {"Sung Jin-Woo": "Sung Jin Woo"}

    delete_series_profile("Solo Leveling")
    assert load_series_profiles() == {}
    with pytest.raises(KeyError):
        delete_series_profile("Solo Leveling")
