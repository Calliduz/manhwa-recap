"""Core Pydantic v2 schemas shared across pipeline stages."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

Mood = Literal["tense", "action", "somber", "calm", "reveal", "vow", "title"]
CameraMove = Literal[
    "pan_down",
    "pan_up",
    "gentle_in",
    "punch_in",
    "zoom_out",
    "drift_left",
    "drift_right",
    "card_zoom",
    "outro",
]
VfxName = Literal[
    "none",
    "mist",
    "warm_dust",
    "gold_dust",
    "dark_embers",
    "crimson_eye",
    "action",
    "action_flash",
    "ink",
]
SfxCue = Literal["impact", "whoosh", "slash"]
RenderMode = Literal["recap", "cinematic"]
CaptionStyle = Literal["outline", "pill"]


def _drop_removed_sfx(value: Any) -> Any:
    if isinstance(value, list):
        return [
            item
            for item in value
            if not (isinstance(item, str) and item.strip().lower() == "riser")
        ]
    return value


class ChapterRef(BaseModel):
    """Reference to a single chapter discovered by a ChapterSource plugin."""

    id: str
    title: str
    uri: str
    source_id: str
    extra: dict[str, str] = Field(default_factory=dict)


class PanelInfo(BaseModel):
    """Metadata for one sliced panel produced by Stage 1."""

    id: str
    path: str
    width: int
    height: int
    source_files: list[str] = Field(default_factory=list)
    director_path: str = ""
    is_card: bool = False
    is_bubble_only: bool = False
    content_hash: str = ""


class PanelManifest(BaseModel):
    """Output manifest of Stage 1 slicing for a chapter."""

    chapter_id: str
    panels: list[PanelInfo] = Field(default_factory=list)
    sheets: list[str] = Field(default_factory=list)


class PanelOverride(BaseModel):
    """Optional per-panel cue override inside a multi-panel beat."""

    camera: CameraMove | None = None
    vfx: VfxName | None = None
    sfx: list[SfxCue] | None = None

    @field_validator("sfx", mode="before")
    @classmethod
    def _strip_removed_sfx(cls, value: Any) -> Any:
        return _drop_removed_sfx(value)


class Beat(BaseModel):
    """Single narrated story beat mapping one or more panels to cues."""

    id: str
    panels: list[str]
    text: str
    mood: Mood
    is_hook: bool = False
    camera: CameraMove | None = None
    vfx: VfxName = "none"
    sfx: list[SfxCue] = Field(default_factory=list)
    panel_overrides: dict[str, PanelOverride] = Field(default_factory=dict)
    clip_override: str | None = None

    @field_validator("sfx", mode="before")
    @classmethod
    def _strip_removed_sfx(cls, value: Any) -> Any:
        return _drop_removed_sfx(value)


class BeatSheet(BaseModel):
    """Directed narration script and visual plan for a chapter."""

    series_title: str
    chapter_id: str
    chapter_recap: str = ""
    skip_panels: list[str] = Field(default_factory=list)
    pronunciations: dict[str, str] = Field(default_factory=dict)
    beats: list[Beat] = Field(default_factory=list)


class WordTiming(BaseModel):
    """Single word timestamp in seconds."""

    text: str
    start: float
    end: float


class CaptionChunk(BaseModel):
    """Punctuation-aware caption group rendered on screen and exported to SRT."""

    text: str
    start: float
    end: float
    words: list[WordTiming] = Field(default_factory=list)


class TimelineSegment(BaseModel):
    """Frame-locked render segment for a single panel or card."""

    beat_id: str
    panel_id: str
    start_frame: int
    n_frames: int
    mood: Mood = "calm"
    camera: CameraMove = "gentle_in"
    vfx: VfxName = "none"
    sfx: list[SfxCue] = Field(default_factory=list)
    is_card: bool = False
    panel_path: str = ""
    width: int = 0
    height: int = 0

    @field_validator("sfx", mode="before")
    @classmethod
    def _strip_removed_sfx(cls, value: Any) -> Any:
        return _drop_removed_sfx(value)


class RenderConfig(BaseModel):
    """Top-level configuration for CLI and UI pipeline runs."""

    source: str
    source_id: str | None = None
    output: str | None = None
    work_dir: str | None = None
    mode: RenderMode = "recap"
    fast: bool = False
    fps: int = 24
    script_path: str | None = None
    audio_path: str | None = None
    bgm_path: str | None = None
    bgm_volume_db: float = -21.0
    voice_speed: float = Field(default=1.0, ge=0.75, le=1.50)
    max_panel_s: float = Field(default=3.0, ge=0.0, le=10.0)
    pronunciations_path: str | None = None
    tts_provider: Literal["edge", "elevenlabs", "fish", "kokoro"] = "edge"
    tts_voice: str | None = None
    tts_model: str | None = None
    chapter_start: int | None = None
    chapter_end: int | None = None
    whisper_model: str = "base.en"
    encoder: Literal["auto", "nvenc", "qsv", "x264"] = "auto"
    renderer: Literal["auto", "gl", "cpu"] = "auto"
    device: Literal["auto", "cuda", "directml", "cpu"] = "auto"
    captions: bool = True
    caption_style: CaptionStyle = "outline"
    karaoke: bool = True
    fast_inpaint: bool = False
    hq_seg: bool = False
    resume: bool = False
    clean_work: bool = False
    skip_storage_check: bool = False
    split_parts: int | None = None
