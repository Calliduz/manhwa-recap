"""Command-line interface for manhwa-recap."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from manhwa_recap.director import export_director_prompt
from manhwa_recap.models import RenderConfig
from manhwa_recap.pipeline import PipelineCancelledError, ProgressEvent, run_pipeline
from manhwa_recap.slicer import slice_chapter
from manhwa_recap.sources import SourceRegistry
from manhwa_recap.tts import list_voices


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="manhwa-recap",
        description="Local 9:16 manhwa animation and multi-chapter recap engine.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ui
    p_ui = sub.add_parser("ui", help="Launch the local FastAPI browser studio UI.")
    p_ui.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    p_ui.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765).")
    p_ui.add_argument("--no-browser", action="store_true", help="Do not open a browser tab automatically.")
    p_ui.add_argument(
        "--app",
        action="store_true",
        help="Launch silently in standalone desktop app mode.",
    )
    p_ui.add_argument(
        "--install-shortcut",
        dest="install_shortcut",
        action="store_true",
        help="Create a Desktop shortcut for Manhwa Recap Studio.",
    )

    # render
    p_render = sub.add_parser("render", help="Render a chapter or series into a 9:16 MP4.")
    p_render.add_argument("source", help="Local folder, series folder, .cbz/.zip, or OPDS URI.")
    p_render.add_argument("-o", "--output", default=None, help="Output MP4 file path.")
    p_render.add_argument("--source-id", default=None, help="Explicit ChapterSource plugin id.")
    p_render.add_argument("--work-dir", default=None, help="Directory for cache and resume checkpoints.")
    p_render.add_argument(
        "--mode",
        choices=("recap", "cinematic"),
        default="recap",
        help="Render mode: fast 'recap' or 2.5D 'cinematic' (default: recap).",
    )
    p_render.add_argument("--fast", action="store_true", help="720x1280 draft preset.")
    p_render.add_argument("--fps", type=int, default=24, help="Output frames per second (default: 24).")
    p_render.add_argument("--script", dest="script_path", default=None, help="Path to beats.json or folder of chapter scripts.")
    p_render.add_argument("--audio", dest="audio_path", default=None, help="Bring-your-own narration MP3/WAV.")
    p_render.add_argument("--bgm", dest="bgm_path", default=None, help="Optional custom BGM track.")
    p_render.add_argument(
        "--bgm-db",
        dest="bgm_volume_db",
        type=float,
        default=-21.0,
        help="Target BGM loudness in dB/LUFS before voice ducking (default: -21.0; <= -60 mutes).",
    )
    p_render.add_argument(
        "--voice-speed",
        dest="voice_speed",
        type=float,
        default=1.0,
        help="Pitch-preserving voiceover speed multiplier (0.75-1.50; default: 1.0).",
    )
    p_render.add_argument(
        "--max-panel-s",
        dest="max_panel_s",
        type=float,
        default=3.0,
        help="Max seconds per panel before dynamic re-framing (0 disables; default: 3.0).",
    )
    p_render.add_argument(
        "--pronunciations",
        dest="pronunciations_path",
        default=None,
        help="Optional JSON dictionary mapping display names to TTS phonetics.",
    )
    p_render.add_argument(
        "--tts",
        dest="tts_provider",
        choices=("edge", "elevenlabs", "fish", "kokoro"),
        default="edge",
        help="TTS provider (default: edge).",
    )
    p_render.add_argument("--voice", dest="tts_voice", default=None, help="TTS voice ID.")
    p_render.add_argument("--tts-model", dest="tts_model", default=None, help="Optional TTS model ID (e.g. eleven_flash_v2_5).")
    p_render.add_argument("--chapter-start", dest="chapter_start", type=int, default=None, help="First chapter to include (1-indexed).")
    p_render.add_argument("--chapter-end", dest="chapter_end", type=int, default=None, help="Last chapter to include (1-indexed).")
    p_render.add_argument("--whisper-model", default="base.en", help="faster-whisper model for BYO audio.")
    p_render.add_argument(
        "--encoder",
        choices=("auto", "nvenc", "qsv", "x264"),
        default="auto",
        help="H.264 encoder preference (default: auto).",
    )
    p_render.add_argument(
        "--renderer",
        choices=("auto", "gl", "cpu"),
        default="auto",
        help="Frame renderer backend (default: auto).",
    )
    p_render.add_argument(
        "--device",
        choices=("auto", "cuda", "directml", "cpu"),
        default="auto",
        help="ONNX execution device preference (default: auto).",
    )
    p_render.add_argument("--no-captions", action="store_true", help="Disable burned-in captions and .srt.")
    p_render.add_argument(
        "--caption-style",
        choices=("outline", "pill"),
        default="outline",
        help="Burned-in caption style: clean 'outline' or boxed 'pill' (default: outline).",
    )
    p_render.add_argument("--no-karaoke", action="store_true", help="Disable active-word caption highlight.")
    p_render.add_argument("--fast-inpaint", action="store_true", help="Use fast OpenCV inpainting instead of LaMa.")
    p_render.add_argument("--hq-seg", action="store_true", help="Use BiRefNet_lite segmentation.")
    p_render.add_argument("--resume", action="store_true", help="Resume from verified checkpoint segments.")
    p_render.add_argument(
        "--clean-work",
        dest="clean_work",
        action="store_true",
        help="Remove temporary .work directory after final MP4 is verified.",
    )
    p_render.add_argument(
        "--skip-storage-check",
        dest="skip_storage_check",
        action="store_true",
        help="Skip pre-flight and pre-mux disk space checks.",
    )

    # prep-prompt
    p_prep = sub.add_parser(
        "prep-prompt",
        help="Slice panels, build adaptive contact sheets, and export director_prompt.txt.",
    )
    p_prep.add_argument("source", help="Chapter folder, series folder, .cbz/.zip, or OPDS URI.")
    p_prep.add_argument("--source-id", default=None, help="Explicit ChapterSource plugin id.")
    p_prep.add_argument("--out-dir", default=None, help="Output directory for sheets and prompt.")
    p_prep.add_argument("--chapter-start", dest="chapter_start", type=int, default=None, help="First chapter to include (1-indexed).")
    p_prep.add_argument("--chapter-end", dest="chapter_end", type=int, default=None, help="Last chapter to include (1-indexed).")
    p_prep.add_argument(
        "--compact-sheets",
        dest="compact_sheets",
        action="store_true",
        help="Pack denser VLM-friendly contact sheets (~50%% fewer vision tokens).",
    )

    # direct-local
    p_local = sub.add_parser(
        "direct-local",
        help="Generate checkpointed BeatSheet JSON with a free local Vision LLM (Qwen2.5-VL 4-bit).",
    )
    p_local.add_argument("source", help="Chapter folder, series folder, .cbz/.zip, or OPDS URI.")
    p_local.add_argument("-o", "--output", required=True, help="Output beats JSON path.")
    p_local.add_argument("--source-id", default=None, help="Explicit ChapterSource plugin id.")
    p_local.add_argument("--series-title", dest="series_title", default="", help="Series title for generated BeatSheets.")
    p_local.add_argument("--work-dir", dest="work_dir", default=None, help="Directory for sliced panels and compact sheets.")
    p_local.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct", help="Hugging Face VLM model ID.")
    p_local.add_argument("--batch-size", dest="batch_size", type=int, default=12, help="Panels per VLM call (default: 12).")
    p_local.add_argument("--chapter-start", dest="chapter_start", type=int, default=None, help="First chapter to include (1-indexed).")
    p_local.add_argument("--chapter-end", dest="chapter_end", type=int, default=None, help="Last chapter to include (1-indexed).")
    p_local.add_argument("--no-resume", dest="resume", action="store_false", default=True, help="Regenerate chapters even if already in output JSON.")

    # sources
    sub.add_parser("sources", help="List available built-in and plugin chapter sources.")

    # voices
    p_voices = sub.add_parser("voices", help="List available voices for a TTS provider.")
    p_voices.add_argument(
        "--provider",
        choices=("edge", "elevenlabs", "fish", "kokoro"),
        default="edge",
        help="TTS provider (default: edge).",
    )

    return parser


def _print_progress(event: ProgressEvent) -> None:
    prefix = f"[{event.stage}]"
    if event.chapter_id:
        prefix += f" ({event.chapter_id})"
    print(f"{prefix} {event.message}", flush=True)


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``manhwa-recap`` CLI."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "ui":
            # Lazy import because Task 10 provides manhwa_recap.ui.server.
            if getattr(args, "install_shortcut", False):
                from manhwa_recap.ui.launcher import create_desktop_shortcut

                lnk = create_desktop_shortcut(port=args.port)
                print(f"Created shortcut: {lnk}")
                return 0
            if getattr(args, "app", False):
                from manhwa_recap.ui.launcher import launch_desktop_app

                launch_desktop_app(port=args.port)
                return 0

            from manhwa_recap.ui.server import launch_ui

            launch_ui(host=args.host, port=args.port, open_browser=not args.no_browser)
            return 0

        if args.command == "sources":
            reg = SourceRegistry()
            reg.load_plugins()
            for src in reg.list_sources():
                print(f"{src.id}\t{src.label}")
            return 0

        if args.command == "voices":
            for voice_id in list_voices(args.provider):
                print(voice_id)
            return 0

        if args.command == "prep-prompt":
            reg = SourceRegistry()
            reg.load_plugins()
            source = reg.resolve(args.source, source_id=args.source_id)
            chapters = source.list_chapters(args.source)
            if not chapters:
                print(f"Error: no chapters found for {args.source}", file=sys.stderr)
                return 1
            if args.chapter_start is not None or args.chapter_end is not None:
                start_idx = max(1, int(args.chapter_start or 1)) - 1
                end_idx = min(len(chapters), int(args.chapter_end or len(chapters)))
                chapters = chapters[start_idx:end_idx]
                if not chapters:
                    print(
                        f"Error: chapter range {args.chapter_start or 1}-{args.chapter_end or 'end'} matched 0 chapters",
                        file=sys.stderr,
                    )
                    return 1
            base_out = (
                Path(args.out_dir).expanduser().resolve()
                if args.out_dir
                else Path.cwd() / "prep_prompt_out"
            )
            src_path = Path(args.source).expanduser()
            ctx_text = ""
            if src_path.is_dir() and (src_path / "series_context.md").is_file():
                ctx_text = (src_path / "series_context.md").read_text(encoding="utf-8")
            for ch in chapters:
                ch_dir = source.fetch_chapter(ch, base_out / "raw" / ch.id)
                sliced_dir = base_out / ch.id
                manifest = slice_chapter(
                    ch_dir,
                    sliced_dir,
                    chapter_id=ch.id,
                    compact_sheets=args.compact_sheets,
                )
                prompt_path = export_director_prompt(
                    manifest,
                    sliced_dir,
                    series_context=ctx_text,
                    sheets_dir=sliced_dir / "sheets",
                )
                print(f"{ch.id}: {prompt_path}")
            return 0

        if args.command == "direct-local":
            from manhwa_recap.director_local import run_direct_local

            out_json = run_direct_local(
                source=args.source,
                output_json=Path(args.output),
                source_id=args.source_id,
                series_title=args.series_title,
                work_dir=Path(args.work_dir) if args.work_dir else None,
                model_id=args.model,
                batch_size=args.batch_size,
                chapter_start=args.chapter_start,
                chapter_end=args.chapter_end,
                resume=args.resume,
            )
            print(f"Done: {out_json}")
            return 0

        if args.command == "render":
            if args.pronunciations_path is not None:
                pron_path = Path(args.pronunciations_path).expanduser()
                if not pron_path.is_file():
                    print(
                        f"Error: --pronunciations file not found: {pron_path}",
                        file=sys.stderr,
                    )
                    return 2

            cfg = RenderConfig(
                source=args.source,
                source_id=args.source_id,
                output=args.output,
                work_dir=args.work_dir,
                mode=args.mode,
                fast=args.fast,
                fps=args.fps,
                script_path=args.script_path,
                audio_path=args.audio_path,
                bgm_path=args.bgm_path,
                bgm_volume_db=args.bgm_volume_db,
                voice_speed=args.voice_speed,
                max_panel_s=args.max_panel_s,
                pronunciations_path=args.pronunciations_path,
                tts_provider=args.tts_provider,
                tts_voice=args.tts_voice,
                tts_model=args.tts_model,
                chapter_start=args.chapter_start,
                chapter_end=args.chapter_end,
                whisper_model=args.whisper_model,
                encoder=args.encoder,
                renderer=args.renderer,
                device=args.device,
                captions=not args.no_captions,
                caption_style=args.caption_style,
                karaoke=not args.no_karaoke,
                fast_inpaint=args.fast_inpaint,
                hq_seg=args.hq_seg,
                resume=args.resume,
                clean_work=args.clean_work,
                skip_storage_check=args.skip_storage_check,
            )
            out_path = run_pipeline(cfg, progress_cb=_print_progress)
            print(f"Done: {out_path}")
            return 0

        parser.error(f"Unknown command: {args.command}")
        return 2
    except PipelineCancelledError:
        print("Render cancelled.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"Error: {exc or type(exc).__name__}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
