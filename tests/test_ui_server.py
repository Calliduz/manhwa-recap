"""Tests for Task 10: Local FastAPI Studio UI server, SSE job streaming, and security."""

from __future__ import annotations

import json
from pathlib import Path
import re
import threading
import time

from fastapi.testclient import TestClient
import pytest

from manhwa_recap.pipeline import PipelineCancelledError, ProgressEvent
from manhwa_recap.ui.server import create_app, launch_ui


@pytest.fixture(autouse=True)
def _isolate_jobs_path(tmp_path, monkeypatch):
    monkeypatch.setenv("MANHWA_RECAP_JOBS_PATH", str(tmp_path / "jobs.json"))


def test_ui_index_and_sources_endpoints():
    client = TestClient(create_app())
    r = client.get("/")
    assert r.status_code == 200
    css = client.get("/static/studio.css")
    assert css.status_code == 200
    js = client.get("/static/studio.js")
    assert js.status_code == 200

    assert "Manhwa Recap Studio" in r.text
    # No external CDN stylesheets or scripts
    assert not re.search(r'<(?:script|link)[^>]+(?:src|href)=["\']https?://', r.text, re.I)

    combined = r.text + "\n" + css.text + "\n" + js.text
    # Required accessibility & motion craft details
    assert "<dialog" in r.text
    assert "prefers-reduced-motion" in combined
    assert "scale(0.97)" in combined
    assert "@media (hover: hover) and (pointer: fine)" in combined
    # Queue, bulk queuing, and auto-clear UX controls
    assert "queue-panel" in combined
    assert "Bulk queue" in combined
    assert "clear-composer-btn" in combined
    assert "toast-region" in combined
    assert re.search(r'name="script_mode"\s+value="prompt"\s+checked', r.text)
    assert "profile-select" in combined
    assert 'name="caption_style"' in r.text
    assert 'name="bulk_mode"' in r.text
    assert "chapters-per-prompt" in combined
    assert "vo-chunk-select" in combined
    assert "byo-parts-wrap" in combined
    assert "retryJob" in combined
    assert "opt-clean-work" in combined
    assert "clear-cache-btn" in combined
    assert "pick-source-folder-btn" in combined
    assert "pick-output-folder-btn" in combined
    assert "open-outputs-btn" in combined
    assert "quit-studio-btn" in combined
    assert "readiness-bar" in combined
    assert 'name="voice_mode"' in r.text
    assert "stage-caption-box" in combined
    assert "stage-safe-zones" in combined
    assert re.search(r'id="byo-file-input"[^>]*\bmultiple\b', r.text)

    # Automated DOM-ID integrity check: every el("...") in studio.js must exist in index.html
    html_ids = set(re.findall(r'\bid="([^"]+)"', r.text))
    js_els = set(re.findall(r'\bel\("([^"]+)"\)', js.text))
    missing_ids = sorted(js_els - html_ids)
    assert not missing_ids, f"studio.js references missing HTML IDs: {missing_ids}"

    s = client.get("/api/sources")
    assert s.status_code == 200
    ids = [item["id"] for item in s.json()["sources"]]
    assert {"local_folder", "archive", "opds"}.issubset(set(ids))


def test_voices_endpoint_and_validation(monkeypatch):
    monkeypatch.setattr(
        "manhwa_recap.ui.server.list_voices",
        lambda prov: ["en-US-AndrewMultilingualNeural", "en-US-AriaNeural"] if prov == "edge" else [],
    )
    client = TestClient(create_app())

    ok = client.get("/api/voices/edge")
    assert ok.status_code == 200
    assert ok.json()["provider"] == "edge"
    assert "en-US-AriaNeural" in ok.json()["voices"]

    bad = client.get("/api/voices/unknown_provider")
    assert bad.status_code == 400


def test_settings_never_return_plaintext_secrets(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    monkeypatch.setenv("MANHWA_RECAP_ENV_PATH", str(env_file))
    client = TestClient(create_app())

    initial = client.get("/api/settings").json()
    assert initial["GEMINI_API_KEY"]["configured"] is False
    assert initial["GEMINI_API_KEY"]["masked"] == ""

    res = client.post("/api/settings", json={"GEMINI_API_KEY": "AIzaSySecretKey9999"})
    assert res.status_code == 200
    assert "SecretKey" not in res.text
    assert "AIzaSySecretKey9999" not in res.text

    got = client.get("/api/settings").json()
    assert "SecretKey" not in str(got)
    assert got["GEMINI_API_KEY"]["configured"] is True
    assert got["GEMINI_API_KEY"]["masked"].endswith("9999")
    assert "*" in got["GEMINI_API_KEY"]["masked"]

    # Clearing removes configured state without leaking
    cleared = client.post("/api/settings", json={"GEMINI_API_KEY": ""})
    assert cleared.status_code == 200
    assert cleared.json()["GEMINI_API_KEY"]["configured"] is False


def test_upload_validation_and_storage(tmp_path, monkeypatch):
    upload_dir = tmp_path / "uploads"
    monkeypatch.setenv("MANHWA_RECAP_UPLOAD_DIR", str(upload_dir))
    client = TestClient(create_app())

    # Valid multipart upload (audio)
    res = client.post(
        "/api/upload?kind=audio",
        files={"file": ("voiceover.mp3", b"ID3fake-audio-bytes", "audio/mpeg")},
    )
    assert res.status_code == 200
    body = res.json()
    saved = Path(body["path"])
    assert saved.exists()
    assert saved.resolve().parent == upload_dir.resolve()
    assert saved.read_bytes() == b"ID3fake-audio-bytes"
    assert saved.suffix == ".mp3"

    # Valid raw binary upload (script)
    raw = client.post(
        "/api/upload?kind=script&filename=beats.json",
        content=b'{"series_title":"Demo","chapter_id":"ch1","beats":[]}',
        headers={"Content-Type": "application/json"},
    )
    assert raw.status_code == 200
    assert Path(raw.json()["path"]).suffix == ".json"

    # Disallowed extension
    bad_ext = client.post(
        "/api/upload?kind=audio",
        files={"file": ("malware.exe", b"MZ", "application/octet-stream")},
    )
    assert bad_ext.status_code == 400

    # Wrong extension for category
    wrong_kind = client.post(
        "/api/upload?kind=audio",
        files={"file": ("beats.json", b"{}", "application/json")},
    )
    assert wrong_kind.status_code == 400

    # Path traversal rejected
    traversal = client.post(
        "/api/upload?kind=audio",
        files={"file": ("../../escape.mp3", b"nope", "audio/mpeg")},
    )
    assert traversal.status_code == 400

    traversal_win = client.post(
        "/api/upload?kind=audio&filename=..%5C..%5Cevil.wav",
        content=b"nope",
    )
    assert traversal_win.status_code == 400


def _parse_sse_events(raw_text: str) -> list[dict]:
    events: list[dict] = []
    for block in raw_text.split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
    return events


def test_render_sse_and_video_endpoint(tmp_path, monkeypatch):
    out_mp4 = tmp_path / "rendered_demo.mp4"
    seen_cfg = {}

    def fake_pipeline(cfg, progress_cb=None, cancel_event=None):
        seen_cfg["cfg"] = cfg
        if progress_cb:
            progress_cb(
                ProgressEvent(
                    stage="slice",
                    message="Sliced 1/2",
                    current=1,
                    total=2,
                    chapter_id="ch01",
                    elapsed_s=0.5,
                )
            )
            progress_cb(
                ProgressEvent(
                    stage="render",
                    message="Rendered 2/2",
                    current=2,
                    total=2,
                    chapter_id="ch01",
                    elapsed_s=1.0,
                    eta_s=0.0,
                )
            )
        out_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42FAKEVIDEO")
        return out_mp4

    monkeypatch.setattr("manhwa_recap.ui.server.run_pipeline", fake_pipeline)
    client = TestClient(create_app())

    res = client.post(
        "/api/render",
        json={
            "source": str(tmp_path),
            "mode": "cinematic",
            "fast": True,
            "captions": True,
            "karaoke": False,
            "pronunciations": {"Sung Jin-Woo": "Sung Jin Woo"},
        },
    )
    assert res.status_code == 202
    job_id = res.json()["job_id"]

    with client.stream("GET", f"/api/jobs/{job_id}/events") as stream:
        assert stream.status_code == 200
        assert "text/event-stream" in stream.headers["content-type"]
        raw = "".join(stream.iter_text())

    events = _parse_sse_events(raw)
    assert any(e["stage"] == "slice" and e["current"] == 1 and e["eta_s"] is not None for e in events)
    assert events[-1]["status"] == "done"
    assert events[-1]["output_path"] == str(out_mp4)

    # Pronunciations editor wrote a valid JSON file passed to RenderConfig
    pron_path = seen_cfg["cfg"].pronunciations_path
    assert pron_path is not None
    assert json.loads(Path(pron_path).read_text(encoding="utf-8")) == {"Sung Jin-Woo": "Sung Jin Woo"}

    vid = client.get(f"/api/jobs/{job_id}/video")
    assert vid.status_code == 200
    assert vid.headers["content-type"].startswith("video/mp4")
    assert vid.content.endswith(b"FAKEVIDEO")

    assert client.get("/api/jobs/nonexistent/video").status_code == 404
    assert client.get("/api/jobs/nonexistent/events").status_code == 404


def test_cancel_running_job(tmp_path, monkeypatch):
    started = threading.Event()

    def slow_pipeline(cfg, progress_cb=None, cancel_event=None):
        started.set()
        for _ in range(100):
            if cancel_event is not None and cancel_event.is_set():
                raise PipelineCancelledError("Render cancelled by user.")
            time.sleep(0.02)
        return tmp_path / "never.mp4"

    monkeypatch.setattr("manhwa_recap.ui.server.run_pipeline", slow_pipeline)
    client = TestClient(create_app())

    res = client.post("/api/render", json={"source": str(tmp_path)})
    assert res.status_code == 202
    job_id = res.json()["job_id"]
    assert started.wait(timeout=3.0)

    cancel = client.post(f"/api/jobs/{job_id}/cancel")
    assert cancel.status_code == 200

    with client.stream("GET", f"/api/jobs/{job_id}/events") as stream:
        events = _parse_sse_events("".join(stream.iter_text()))

    assert events[-1]["status"] == "cancelled"
    assert client.post("/api/jobs/missing/cancel").status_code == 404


def test_inspect_and_prep_prompt_and_save_script_endpoints(tmp_path, monkeypatch):
    import io
    import zipfile
    import cv2
    import numpy as np

    upload_dir = tmp_path / "uploads"
    prep_dir = tmp_path / "prep"
    monkeypatch.setenv("MANHWA_RECAP_UPLOAD_DIR", str(upload_dir))
    monkeypatch.setenv("MANHWA_RECAP_PREP_DIR", str(prep_dir))

    # Build a synthetic panel PNG inside a nested series .zip
    panel = np.full((600, 360, 3), 50, dtype=np.uint8)
    cv2.rectangle(panel, (30, 30), (330, 570), (200, 120, 40), 6)
    panel[:20, :] = 0
    panel[-20:, :] = 0
    ok, png_buf = cv2.imencode(".png", panel)
    assert ok

    def _make_cbz(name: str) -> bytes:
        b = io.BytesIO()
        with zipfile.ZipFile(b, "w") as iz:
            iz.writestr(name, png_buf.tobytes())
        return b.getvalue()

    series_zip = tmp_path / "TestSeries.zip"
    with zipfile.ZipFile(series_zip, "w") as oz:
        oz.writestr("Chapter 2.cbz", _make_cbz("001.png"))
        oz.writestr("Chapter 1.cbz", _make_cbz("001.png"))

    client = TestClient(create_app())

    ins = client.post("/api/inspect", json={"source": str(series_zip)})
    assert ins.status_code == 200
    ins_body = ins.json()
    assert ins_body["source_id"] == "archive"
    assert ins_body["chapter_count"] == 2
    assert [c["id"] for c in ins_body["chapters"]] == ["Chapter 1", "Chapter 2"]

    prep = client.post(
        "/api/prep-prompt",
        json={"source": str(series_zip), "chapter_start": 1, "chapter_end": 2},
    )
    assert prep.status_code == 200
    prep_body = prep.json()
    assert len(prep_body["chapters"]) == 2
    assert Path(prep_body["combined_prompt_path"]).is_file()
    assert "JSON array" in prep_body["combined_prompt_text"]
    assert "Chapter 1" in prep_body["combined_prompt_text"]
    assert "Chapter 2" in prep_body["combined_prompt_text"]
    ch_res = prep_body["chapters"][0]
    assert ch_res["chapter_id"] == "Chapter 1"
    assert ch_res["panel_count"] >= 1
    assert ch_res["sheet_count"] >= 1
    assert Path(ch_res["prompt_path"]).is_file()
    assert Path(ch_res["sheets_dir"]).is_dir()
    assert str(Path(ch_res["sheets_dir"]).resolve()) in ch_res["prompt_text"]
    assert str(Path(ch_res["sheets_dir"]).resolve()) in prep_body["combined_prompt_text"]
    assert "BeatSheet" in ch_res["prompt_text"]

    # Save pasted JSON with markdown code fence + pronunciation estimate
    raw_fenced = (
        "```json\n"
        + json.dumps(
            {
                "series_title": "Test",
                "chapter_id": "Chapter 1",
                "beats": [
                    {
                        "id": "b01",
                        "panels": ["001_01"],
                        "text": "[whispering] Hello Pyo.",
                        "mood": "calm",
                    }
                ],
            }
        )
        + "\n```"
    )
    saved = client.post(
        "/api/save-script",
        json={"raw_json": raw_fenced, "pronunciations": {"Pyo": "Pyoh"}},
    )
    assert saved.status_code == 200
    saved_body = saved.json()
    assert Path(saved_body["path"]).is_file()
    assert saved_body["chapter_ids"] == ["Chapter 1"]
    assert saved_body["estimate"]["characters"] == 11  # "Hello Pyoh."
    assert saved_body["estimate"]["elevenlabs_credits_multilingual_v2"] == 11
    assert saved_body["estimate"]["elevenlabs_credits_flash_v2_5"] == 6
    assert saved_body["readable_script"].strip() == "Hello Pyoh."

    est = client.post(
        "/api/estimate-script",
        json={"script_path": saved_body["path"], "pronunciations": {"Pyo": "Pyoh"}},
    )
    assert est.status_code == 200
    assert est.json()["estimate"]["characters"] == 11
    assert est.json()["readable_script"].strip() == "Hello Pyoh."

    # Invalid JSON rejected cleanly with 400
    bad = client.post("/api/save-script", json={"raw_json": "{not valid json"})
    assert bad.status_code == 400


def test_open_folder_security_and_behavior(tmp_path, monkeypatch):
    opened: list[Path] = []
    monkeypatch.setattr("manhwa_recap.ui.server._open_directory", lambda p: opened.append(p))
    out_file = tmp_path / "out.mp4"
    out_file.write_bytes(b"mp4")

    client = TestClient(create_app())

    # Valid path (file opens its parent directory)
    ok = client.post("/api/open-folder", json={"path": str(out_file)})
    assert ok.status_code == 200
    assert opened == [tmp_path.resolve()]

    # Path traversal rejected
    bad = client.post("/api/open-folder", json={"path": str(tmp_path) + "/../secret"})
    assert bad.status_code == 400

    # Non-existent path returns 404
    missing = client.post("/api/open-folder", json={"path": str(tmp_path / "does_not_exist")})
    assert missing.status_code == 404


def test_launch_ui_enforces_loopback_only(monkeypatch):
    called = {}
    monkeypatch.setattr("uvicorn.run", lambda app, host, port, **kw: called.update(host=host, port=port))

    with pytest.raises(ValueError, match="127.0.0.1"):
        launch_ui(host="0.0.0.0", port=8765, open_browser=False)

    launch_ui(host="127.0.0.1", port=9001, open_browser=False)
    assert called == {"host": "127.0.0.1", "port": 9001}


def test_launch_app_bat_exists():
    bat = Path(__file__).resolve().parents[1] / "launch_app.bat"
    assert bat.is_file()
    content = bat.read_text(encoding="utf-8")
    assert "manhwa-recap ui" in content


def test_sequential_fifo_queue_and_job_management(tmp_path, monkeypatch):
    gate = threading.Event()
    order: list[str] = []
    running_count = {"cur": 0, "max": 0}
    lock = threading.Lock()

    def fake_pipeline(cfg, progress_cb=None, cancel_event=None):
        with lock:
            running_count["cur"] += 1
            running_count["max"] = max(running_count["max"], running_count["cur"])
            order.append(f"start:{cfg.output}")
        if "job1" in str(cfg.output):
            gate.wait(timeout=3.0)
        if cancel_event is not None and cancel_event.is_set():
            with lock:
                running_count["cur"] -= 1
            raise PipelineCancelledError("Cancelled.")
        out = Path(cfg.output)
        out.write_bytes(b"mp4")
        with lock:
            order.append(f"end:{cfg.output}")
            running_count["cur"] -= 1
        return out

    monkeypatch.setattr("manhwa_recap.ui.server.run_pipeline", fake_pipeline)
    client = TestClient(create_app())

    r1 = client.post("/api/render", json={"source": str(tmp_path), "output": str(tmp_path / "job1.mp4")})
    r2 = client.post("/api/render", json={"source": str(tmp_path), "output": str(tmp_path / "job2.mp4")})
    r3 = client.post("/api/render", json={"source": str(tmp_path), "output": str(tmp_path / "job3.mp4")})
    assert r1.status_code == 202 and r2.status_code == 202 and r3.status_code == 202
    j1, j2, j3 = r1.json()["job_id"], r2.json()["job_id"], r3.json()["job_id"]

    # Wait briefly until j1 starts running
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        listing = client.get("/api/jobs").json()
        if listing["running_count"] == 1:
            break
        time.sleep(0.02)

    listing = client.get("/api/jobs").json()
    assert listing["running_count"] == 1
    assert listing["queued_count"] == 2
    assert listing["active_job_id"] == j1

    # Cannot delete a running job
    assert client.delete(f"/api/jobs/{j1}").status_code == 409

    # Cancelling queued job j3 marks it cancelled immediately
    c3 = client.post(f"/api/jobs/{j3}/cancel")
    assert c3.status_code == 200
    assert c3.json()["status"] == "cancelled"

    # Let j1 finish -> j2 runs next strictly after j1 ends
    gate.set()
    with client.stream("GET", f"/api/jobs/{j2}/events") as stream:
        events = _parse_sse_events("".join(stream.iter_text()))
    assert events[-1]["status"] == "done"

    assert running_count["max"] == 1
    assert order == [
        f"start:{tmp_path / 'job1.mp4'}",
        f"end:{tmp_path / 'job1.mp4'}",
        f"start:{tmp_path / 'job2.mp4'}",
        f"end:{tmp_path / 'job2.mp4'}",
    ]

    # Clear finished removes all completed/cancelled jobs
    cleared = client.post("/api/jobs/clear-finished")
    assert cleared.status_code == 200
    assert cleared.json()["removed"] == 3
    assert client.get("/api/jobs").json()["jobs"] == []


def test_bulk_render_endpoint_base_and_items_modes(tmp_path, monkeypatch):
    import io
    import zipfile

    def fake_pipeline(cfg, progress_cb=None, cancel_event=None):
        out = Path(cfg.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"mp4")
        return out

    monkeypatch.setattr("manhwa_recap.ui.server.run_pipeline", fake_pipeline)

    def _make_cbz(name: str) -> bytes:
        b = io.BytesIO()
        with zipfile.ZipFile(b, "w") as iz:
            iz.writestr(name, b"img")
        return b.getvalue()

    series_zip = tmp_path / "BulkSeries.zip"
    with zipfile.ZipFile(series_zip, "w") as oz:
        oz.writestr("Chapter 1.cbz", _make_cbz("001.png"))
        oz.writestr("Chapter 2.cbz", _make_cbz("001.png"))
        oz.writestr("Chapter 3.cbz", _make_cbz("001.png"))

    out_dir = tmp_path / "out"
    client = TestClient(create_app())

    # Base mode: splits 3-chapter archive into 3 distinct queued jobs
    res_base = client.post(
        "/api/render/bulk",
        json={
            "base": {"source": str(series_zip), "mode": "recap", "fast": True},
            "chapters_per_job": 1,
            "output_dir": str(out_dir),
        },
    )
    assert res_base.status_code == 202
    jobs_base = res_base.json()["jobs"]
    assert len(jobs_base) == 3

    last_id = jobs_base[-1]["job_id"]
    with client.stream("GET", f"/api/jobs/{last_id}/events") as stream:
        ev = _parse_sse_events("".join(stream.iter_text()))
    assert ev[-1]["status"] == "done"

    outputs = sorted(p.name for p in out_dir.glob("*.mp4"))
    assert len(outputs) == 3

    # Items mode: queues explicit list of archives with unique output paths
    res_items = client.post(
        "/api/render/bulk",
        json={
            "items": [
                {"source": str(series_zip), "label": "Pack A"},
                {"source": str(series_zip), "label": "Pack B"},
            ],
            "output_dir": str(tmp_path / "out_items"),
        },
    )
    assert res_items.status_code == 202
    jobs_items = res_items.json()["jobs"]
    assert [j["label"] for j in jobs_items] == ["Pack A", "Pack B"]
    with client.stream("GET", f"/api/jobs/{jobs_items[-1]['job_id']}/events") as stream:
        ev2 = _parse_sse_events("".join(stream.iter_text()))
    assert ev2[-1]["status"] == "done"
    assert len(list((tmp_path / "out_items").glob("*.mp4"))) == 2


def test_prep_prompt_multiple_sources_list(tmp_path, monkeypatch):
    import zipfile
    import cv2
    import numpy as np

    prep_dir = tmp_path / "prep_multi"
    monkeypatch.setenv("MANHWA_RECAP_PREP_DIR", str(prep_dir))

    panel = np.full((600, 360, 3), 50, dtype=np.uint8)
    cv2.rectangle(panel, (30, 30), (330, 570), (200, 120, 40), 6)
    panel[:20, :] = 0
    panel[-20:, :] = 0
    ok, png_buf = cv2.imencode(".png", panel)
    assert ok

    cbz1 = tmp_path / "Chapter_5.cbz"
    cbz2 = tmp_path / "Chapter_6.cbz"
    for p in (cbz1, cbz2):
        with zipfile.ZipFile(p, "w") as zf:
            zf.writestr("001.png", png_buf.tobytes())

    client = TestClient(create_app())
    res = client.post(
        "/api/prep-prompt",
        json={"sources": [str(cbz1), str(cbz2)], "source_id": "archive"},
    )
    assert res.status_code == 200
    body = res.json()
    assert len(body["chapters"]) == 2
    assert [c["chapter_id"] for c in body["chapters"]] == ["Chapter_5", "Chapter_6"]
    assert "Chapter_5" in body["combined_prompt_text"]
    assert "Chapter_6" in body["combined_prompt_text"]
    assert "JSON array" in body["combined_prompt_text"]


def test_series_profiles_endpoints(tmp_path, monkeypatch):
    monkeypatch.setenv("MANHWA_RECAP_PROFILES_PATH", str(tmp_path / "profiles.json"))
    client = TestClient(create_app())

    assert client.get("/api/profiles").json()["profiles"] == []

    saved = client.post(
        "/api/profiles",
        json={
            "name": "Reaper",
            "mode": "recap",
            "caption_style": "outline",
            "pronunciations": {"Pyo Wol": "Pyoh Wohl"},
            "tts_provider": "edge",
        },
    )
    assert saved.status_code == 200
    assert saved.json()["profile"]["name"] == "Reaper"
    assert saved.json()["profile"]["pronunciations"] == {"Pyo Wol": "Pyoh Wohl"}

    got = client.get("/api/profiles").json()["profiles"]
    assert len(got) == 1 and got[0]["name"] == "Reaper"

    deleted = client.delete("/api/profiles/Reaper")
    assert deleted.status_code == 200
    assert deleted.json()["profiles"] == []
    assert client.delete("/api/profiles/Reaper").status_code == 404


def test_combined_multi_archive_render_and_bulk_per_item_audio(tmp_path, monkeypatch):
    import zipfile

    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    monkeypatch.setenv("MANHWA_RECAP_UPLOAD_DIR", str(upload_dir))

    seen_cfgs = []

    def fake_pipeline(cfg, progress_cb=None, cancel_event=None):
        seen_cfgs.append(cfg)
        out = Path(cfg.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"mp4")
        return out

    monkeypatch.setattr("manhwa_recap.ui.server.run_pipeline", fake_pipeline)

    cbz1 = upload_dir / "ch1.cbz"
    cbz2 = upload_dir / "ch2.cbz"
    for p in (cbz1, cbz2):
        with zipfile.ZipFile(p, "w") as zf:
            zf.writestr("001.png", b"img")
    aud1 = upload_dir / "ch1.mp3"
    aud1.write_bytes(b"audio1")

    client = TestClient(create_app())

    # Combined single video from 2 staged archives
    res_comb = client.post(
        "/api/render",
        json={
            "sources": [str(cbz1), str(cbz2)],
            "source_id": "archive",
            "caption_style": "pill",
            "label": "TwoChPack",
        },
    )
    assert res_comb.status_code == 202
    with client.stream("GET", f"/api/jobs/{res_comb.json()['job_id']}/events") as stream:
        ev = _parse_sse_events("".join(stream.iter_text()))
    assert ev[-1]["status"] == "done"
    comb_cfg = seen_cfgs[0]
    assert comb_cfg.source_id == "archive"
    assert comb_cfg.caption_style == "pill"
    assert Path(comb_cfg.source).is_dir()
    assert len(list(Path(comb_cfg.source).glob("*.cbz"))) == 2

    # Bulk queue passing per-item audio_path
    res_bulk = client.post(
        "/api/render/bulk",
        json={
            "items": [
                {"source": str(cbz1), "audio_path": str(aud1), "label": "Ch1"},
                {"source": str(cbz2), "audio_path": None, "label": "Ch2"},
            ],
            "output_dir": str(tmp_path / "bulk_out"),
        },
    )
    assert res_bulk.status_code == 202
    last_id = res_bulk.json()["jobs"][-1]["job_id"]
    with client.stream("GET", f"/api/jobs/{last_id}/events") as stream:
        ev2 = _parse_sse_events("".join(stream.iter_text()))
    assert ev2[-1]["status"] == "done"
    assert seen_cfgs[1].audio_path == str(aud1)
    assert seen_cfgs[2].audio_path is None


def test_chunked_prep_prompt_batches(tmp_path, monkeypatch):
    import io
    import zipfile
    import cv2
    import numpy as np

    prep_dir = tmp_path / "prep_batches"
    monkeypatch.setenv("MANHWA_RECAP_PREP_DIR", str(prep_dir))

    panel = np.full((600, 360, 3), 50, dtype=np.uint8)
    cv2.rectangle(panel, (30, 30), (330, 570), (200, 120, 40), 6)
    panel[:20, :] = 0
    panel[-20:, :] = 0
    ok, png_buf = cv2.imencode(".png", panel)
    assert ok

    def _make_cbz() -> bytes:
        b = io.BytesIO()
        with zipfile.ZipFile(b, "w") as iz:
            iz.writestr("001.png", png_buf.tobytes())
        return b.getvalue()

    series_zip = tmp_path / "FiveChapters.zip"
    with zipfile.ZipFile(series_zip, "w") as oz:
        for i in range(1, 6):
            oz.writestr(f"Chapter {i}.cbz", _make_cbz())

    client = TestClient(create_app())
    res = client.post(
        "/api/prep-prompt",
        json={"source": str(series_zip), "chapters_per_prompt": 2},
    )
    assert res.status_code == 200
    body = res.json()
    assert len(body["chapters"]) == 5
    assert "JSON array" in body["combined_prompt_text"]
    assert Path(body["combined_prompt_path"]).is_file()

    batches = body["batches"]
    assert len(batches) == 3
    assert [len(b["chapter_ids"]) for b in batches] == [2, 2, 1]
    assert batches[0]["chapter_ids"] == ["Chapter 1", "Chapter 2"]
    assert batches[1]["chapter_ids"] == ["Chapter 3", "Chapter 4"]
    assert batches[2]["chapter_ids"] == ["Chapter 5"]
    assert "Batch 1 of 3" in batches[0]["prompt_text"]
    assert "Batch 2 of 3" in batches[1]["prompt_text"]
    assert "Continue seamlessly" in batches[1]["prompt_text"]
    assert "Batch 3 of 3" in batches[2]["prompt_text"]
    assert "Continue seamlessly" in batches[2]["prompt_text"]

    for b in batches:
        sheets_dir = Path(b["sheets_dir"])
        assert sheets_dir.is_dir()
        assert len(list(sheets_dir.glob("*.jpg"))) == b["sheet_count"]
        assert Path(b["prompt_path"]).is_file()


def test_save_script_append_dedupe_and_vo_chunks(tmp_path, monkeypatch):
    upload_dir = tmp_path / "uploads"
    monkeypatch.setenv("MANHWA_RECAP_UPLOAD_DIR", str(upload_dir))
    client = TestClient(create_app())

    def _sheet(ch_id: str, text: str) -> dict:
        return {
            "series_title": "Saga",
            "chapter_id": ch_id,
            "beats": [
                {
                    "id": "b01",
                    "panels": ["001_01"],
                    "text": text,
                    "mood": "calm",
                }
            ],
        }

    # Initial batch of 2 chapters
    r1 = client.post(
        "/api/save-script",
        json={
            "raw_json": json.dumps([_sheet("Ch 1", "First beat."), _sheet("Ch 2", "Second beat.")]),
            "vo_chapters_per_chunk": 2,
        },
    )
    assert r1.status_code == 200
    b1 = r1.json()
    p1 = Path(b1["path"])
    assert p1.is_file()
    p1_before = p1.read_text(encoding="utf-8")
    assert b1["chapter_ids"] == ["Ch 1", "Ch 2"]
    assert len(b1["vo_chunks"]) == 1

    # Append 1 replacement (case-insensitive) + 2 new chapters
    r2 = client.post(
        "/api/save-script",
        json={
            "raw_json": json.dumps([
                _sheet("ch 2", "Second beat revised."),
                _sheet("Ch 3", "Third beat."),
                _sheet("Ch 4", "Fourth beat."),
            ]),
            "mode": "append",
            "existing_script_path": str(p1),
            "vo_chapters_per_chunk": 2,
        },
    )
    assert r2.status_code == 200
    b2 = r2.json()
    assert Path(b2["path"]) != p1
    assert p1.read_text(encoding="utf-8") == p1_before  # Old file untouched
    assert b2["chapter_ids"] == ["Ch 1", "ch 2", "Ch 3", "Ch 4"]
    assert b2["added_count"] == 2
    assert b2["replaced_count"] == 1
    assert "Second beat revised." in b2["readable_script"]
    assert len(b2["vo_chunks"]) == 2
    assert b2["vo_chunks"][0]["chapter_ids"] == ["Ch 1", "ch 2"]
    assert b2["vo_chunks"][1]["chapter_ids"] == ["Ch 3", "Ch 4"]


def test_join_audio_endpoint_and_security(tmp_path, monkeypatch):
    import wave
    import numpy as np

    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    monkeypatch.setenv("MANHWA_RECAP_UPLOAD_DIR", str(upload_dir))

    def _write_tone_wav(dest: Path, dur_s: float, freq: float, sr: int = 44100) -> None:
        t = np.linspace(0.0, dur_s, int(round(dur_s * sr)), endpoint=False)
        sig = (0.25 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
        stereo = np.stack([sig, sig], axis=1)
        i16 = np.round(stereo * 32767.0).astype("<i2")
        with wave.open(str(dest), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(i16.tobytes())

    p1 = upload_dir / "part1.wav"
    p2 = upload_dir / "part2.wav"
    _write_tone_wav(p1, 0.5, 440.0)
    _write_tone_wav(p2, 0.7, 550.0)

    outside = tmp_path / "outside.wav"
    _write_tone_wav(outside, 0.3, 330.0)

    client = TestClient(create_app())

    ok = client.post(
        "/api/join-audio",
        json={"audio_paths": [str(p1), str(p2)], "gap_s": 0.25},
    )
    assert ok.status_code == 200
    body = ok.json()
    assert body["part_count"] == 2
    joined_path = Path(body["path"])
    assert joined_path.is_file()
    assert joined_path.resolve().parent == upload_dir.resolve()
    with wave.open(str(joined_path), "rb") as wf:
        assert wf.getnchannels() == 2
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 44100
        actual_dur = wf.getnframes() / float(wf.getframerate())
    # 0.5 + 0.25 + 0.7 = 1.45s (allowing small trim pad variance)
    assert 1.3 <= actual_dur <= 1.65

    # Reject paths outside upload dir and traversal
    assert client.post("/api/join-audio", json={"audio_paths": [str(outside)]}).status_code == 400
    assert (
        client.post(
            "/api/join-audio",
            json={"audio_paths": [str(upload_dir / ".." / "outside.wav")]},
        ).status_code
        == 400
    )


def test_load_beat_sheet_matches_prefixed_combined_chapter_id(tmp_path):
    from manhwa_recap.pipeline import _load_beat_sheet_from_script_path

    script_file = tmp_path / "beats.json"
    script_file.write_text(
        json.dumps(
            [
                {
                    "series_title": "Test",
                    "chapter_id": "Chapter 7",
                    "beats": [{"id": "b01", "panels": ["001_01"], "text": "Seven.", "mood": "calm"}],
                },
                {
                    "series_title": "Test",
                    "chapter_id": "Chapter 6",
                    "beats": [{"id": "b01", "panels": ["001_01"], "text": "Six.", "mood": "calm"}],
                },
            ]
        ),
        encoding="utf-8",
    )

    # Batch dir prefix + upload UUID prefix, reversed array order
    bs = _load_beat_sheet_from_script_path(
        str(script_file),
        "001_abc123def456_Chapter_6",
        total_chapters=2,
        chapter_index=0,
    )
    assert bs is not None
    assert bs.chapter_id == "Chapter 6"
    assert bs.beats[0].text == "Six."


def test_retry_failed_job_preserves_config_and_enables_resume(tmp_path, monkeypatch):
    seen_cfgs = []
    out_mp4 = tmp_path / "retry_demo.mp4"
    script_file = tmp_path / "beats.json"
    audio_file = tmp_path / "vo.wav"
    script_file.write_text("[]", encoding="utf-8")
    audio_file.write_bytes(b"wav")

    def fake_pipeline(cfg, progress_cb=None, cancel_event=None):
        seen_cfgs.append(cfg)
        if len(seen_cfgs) == 1:
            raise RuntimeError("boom")
        out_mp4.write_bytes(b"mp4")
        return out_mp4

    monkeypatch.setattr("manhwa_recap.ui.server.run_pipeline", fake_pipeline)
    client = TestClient(create_app())

    res = client.post(
        "/api/render",
        json={
            "source": str(tmp_path),
            "script_path": str(script_file),
            "audio_path": str(audio_file),
            "output": str(out_mp4),
            "resume": False,
        },
    )
    assert res.status_code == 202
    job_id = res.json()["job_id"]

    with client.stream("GET", f"/api/jobs/{job_id}/events") as stream:
        events = _parse_sse_events("".join(stream.iter_text()))
    assert events[-1]["status"] == "error"

    jobs = client.get("/api/jobs").json()["jobs"]
    failed_job = next(j for j in jobs if j["job_id"] == job_id)
    assert failed_job["can_retry"] is True

    retried = client.post(f"/api/jobs/{job_id}/retry")
    assert retried.status_code == 202
    new_job_id = retried.json()["job_id"]
    assert new_job_id != job_id

    with client.stream("GET", f"/api/jobs/{new_job_id}/events") as stream:
        events2 = _parse_sse_events("".join(stream.iter_text()))
    assert events2[-1]["status"] == "done"

    assert len(seen_cfgs) == 2
    assert seen_cfgs[0].resume is False
    assert seen_cfgs[1].resume is True
    assert seen_cfgs[1].source == seen_cfgs[0].source
    assert seen_cfgs[1].script_path == seen_cfgs[0].script_path
    assert seen_cfgs[1].audio_path == seen_cfgs[0].audio_path
    assert seen_cfgs[1].output == seen_cfgs[0].output

    assert client.post("/api/jobs/nonexistent/retry").status_code == 404


def test_cache_stats_and_clear_preserves_outputs_and_blocks_active_jobs(tmp_path, monkeypatch):
    upload_dir = tmp_path / "uploads"
    prep_dir = tmp_path / "prep"
    upload_dir.mkdir()
    prep_dir.mkdir()
    monkeypatch.setenv("MANHWA_RECAP_UPLOAD_DIR", str(upload_dir))
    monkeypatch.setenv("MANHWA_RECAP_PREP_DIR", str(prep_dir))
    monkeypatch.setenv("MANHWA_RECAP_PROFILES_PATH", str(tmp_path / "profiles.json"))

    # Reclaimable temp items
    cbz = upload_dir / "temp_ch1.cbz"
    cbz.write_bytes(b"z" * 1024)
    work_dir = upload_dir / ".temp_9x16_work"
    work_dir.mkdir()
    (work_dir / "seg.mp4").write_bytes(b"s" * 2048)
    prep_sub = prep_dir / "prep_abc"
    prep_sub.mkdir()
    (prep_sub / "sheet_01.jpg").write_bytes(b"j" * 512)

    # Preserved finished outputs and profile BGM
    final_mp4 = upload_dir / "finished.mp4"
    final_mp4.write_bytes(b"mp4")
    final_srt = upload_dir / "finished.srt"
    final_srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nHi\n", encoding="utf-8")
    profile_bgm = upload_dir / "series_bgm.mp3"
    profile_bgm.write_bytes(b"bgm")

    gate = threading.Event()
    started = threading.Event()

    def slow_pipeline(cfg, progress_cb=None, cancel_event=None):
        started.set()
        gate.wait(timeout=3.0)
        return final_mp4

    monkeypatch.setattr("manhwa_recap.ui.server.run_pipeline", slow_pipeline)
    client = TestClient(create_app())

    # Save profile referencing profile_bgm
    assert client.post(
        "/api/profiles",
        json={"name": "TestSeries", "bgm_path": str(profile_bgm)},
    ).status_code == 200

    stats = client.get("/api/cache/stats").json()
    assert stats["reclaimable_bytes"] == 1024 + 2048 + 512
    assert stats["item_count"] == 3
    assert stats["preserved_output_count"] == 2

    # Active render blocks cache clearing with 409
    r = client.post("/api/render", json={"source": str(tmp_path), "output": str(final_mp4)})
    assert r.status_code == 202
    assert started.wait(timeout=3.0)
    assert client.post("/api/cache/clear").status_code == 409

    # Finish job -> clear succeeds, preserves outputs & profile BGM
    gate.set()
    with client.stream("GET", f"/api/jobs/{r.json()['job_id']}/events") as stream:
        events = _parse_sse_events("".join(stream.iter_text()))
    assert events[-1]["status"] == "done"

    cleared = client.post("/api/cache/clear")
    assert cleared.status_code == 200
    body = cleared.json()
    assert body["removed_items"] == 3
    assert body["freed_bytes"] == 1024 + 2048 + 512
    assert body["reclaimable_bytes"] == 0
    assert body["preserved_outputs"] == 2

    assert not cbz.exists()
    assert not work_dir.exists()
    assert not prep_sub.exists()
    assert final_mp4.is_file()
    assert final_srt.is_file()
    assert profile_bgm.is_file()


def test_desktop_polish_endpoints_and_default_outputs(tmp_path, monkeypatch):
    from manhwa_recap.ui.launcher import ensure_studio_icon

    out_dir = tmp_path / "Videos" / "Manhwa Recap Studio"
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    monkeypatch.setenv("MANHWA_RECAP_OUTPUT_DIR", str(out_dir))
    monkeypatch.setenv("MANHWA_RECAP_UPLOAD_DIR", str(upload_dir))

    # Icon generator creates a valid multi-size .ico
    ico = ensure_studio_icon(tmp_path / "test_studio.ico", overwrite=True)
    assert ico.is_file() and ico.stat().st_size > 100

    opened = []
    shutdown_called = []
    monkeypatch.setattr("manhwa_recap.ui.server._open_directory", lambda p: opened.append(p))
    monkeypatch.setattr("manhwa_recap.ui.server._schedule_server_shutdown", lambda: shutdown_called.append(True))
    monkeypatch.setattr(
        "manhwa_recap.ui.server._pick_folder_native",
        lambda title, initial_dir: str(tmp_path / "picked") if "Manhwa" in title else None,
    )

    seen_cfgs = []

    def fake_pipeline(cfg, progress_cb=None, cancel_event=None):
        seen_cfgs.append(cfg)
        Path(cfg.output).parent.mkdir(parents=True, exist_ok=True)
        Path(cfg.output).write_bytes(b"mp4")
        return Path(cfg.output)

    monkeypatch.setattr("manhwa_recap.ui.server.run_pipeline", fake_pipeline)
    client = TestClient(create_app())

    # Health & favicon
    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["app"] == "manhwa-recap-studio"
    assert Path(h.json()["default_output_dir"]).resolve() == out_dir.resolve()
    assert client.get("/favicon.ico").status_code == 200

    # Open default outputs folder
    assert client.post("/api/open-outputs").status_code == 200
    assert opened[-1].resolve() == out_dir.resolve()

    # Folder picker (selection + cancel)
    picked = client.post("/api/pick-folder", json={"title": "Select Manhwa Folder"})
    assert picked.status_code == 200
    assert picked.json() == {"path": str(tmp_path / "picked"), "cancelled": False}
    cancelled = client.post("/api/pick-folder", json={"title": "Select Export Folder"})
    assert cancelled.status_code == 200
    assert cancelled.json() == {"path": None, "cancelled": True}

    # Uploaded archive defaults output into default_output_dir with UUID prefix stripped
    cbz = upload_dir / "abcdef012345_Chapter_1.cbz"
    cbz.write_bytes(b"zip")
    r = client.post("/api/render", json={"source": str(cbz), "source_id": "archive"})
    assert r.status_code == 202
    with client.stream("GET", f"/api/jobs/{r.json()['job_id']}/events") as stream:
        events = _parse_sse_events("".join(stream.iter_text()))
    assert events[-1]["status"] == "done"
    out_p = Path(seen_cfgs[0].output)
    assert out_p.parent.resolve() == out_dir.resolve()
    assert out_p.name == "Chapter_1_9x16.mp4"

    # Picking a folder as output resolves to <folder>/<clean_stem>_9x16.mp4
    picked_out = tmp_path / "picked_exports"
    picked_out.mkdir()
    r_dir = client.post(
        "/api/render",
        json={"source": str(cbz), "source_id": "archive", "output": str(picked_out)},
    )
    assert r_dir.status_code == 202
    with client.stream("GET", f"/api/jobs/{r_dir.json()['job_id']}/events") as stream:
        events_dir = _parse_sse_events("".join(stream.iter_text()))
    assert events_dir[-1]["status"] == "done"
    out_dir_p = Path(seen_cfgs[1].output)
    assert out_dir_p.parent.resolve() == picked_out.resolve()
    assert out_dir_p.name == "Chapter_1_9x16.mp4"

    # Combined multi-archive + folder output uses label stem (not batch_<id>) and carries bgm_volume_db
    cbz2 = upload_dir / "abcdef654321_Chapter_2.cbz"
    cbz2.write_bytes(b"zip")
    r_comb = client.post(
        "/api/render",
        json={
            "sources": [str(cbz), str(cbz2)],
            "label": "My Series Ch 1-2",
            "output": str(picked_out),
            "bgm_volume_db": -26.0,
            "voice_speed": 1.15,
            "max_panel_s": 2.5,
        },
    )
    assert r_comb.status_code == 202
    with client.stream("GET", f"/api/jobs/{r_comb.json()['job_id']}/events") as stream:
        events_comb = _parse_sse_events("".join(stream.iter_text()))
    assert events_comb[-1]["status"] == "done"
    comb_out_p = Path(seen_cfgs[2].output)
    assert comb_out_p.parent.resolve() == picked_out.resolve()
    assert comb_out_p.name == "My_Series_Ch_1-2_9x16.mp4"
    assert "batch_" not in comb_out_p.name
    assert seen_cfgs[2].bgm_volume_db == pytest.approx(-26.0)
    assert seen_cfgs[2].voice_speed == pytest.approx(1.15)
    assert seen_cfgs[2].max_panel_s == pytest.approx(2.5)

    # /api/save-script exposes ai_studio_style_prompt and hook metadata
    ss = client.post(
        "/api/save-script",
        json={
            "raw_json": json.dumps(
                {
                    "series_title": "Demo",
                    "chapter_id": "ch01",
                    "beats": [{"id": "b01", "panels": ["001_01"], "text": "[intense] Strike!", "mood": "action", "is_hook": True}],
                }
            )
        },
    )
    assert ss.status_code == 200
    ss_body = ss.json()
    assert "1.15x" in ss_body.get("ai_studio_style_prompt", "")
    assert ss_body.get("has_hook") is True
    assert ss_body.get("hook_preview") == "Strike!"

    # _compute_eta_s prefers overall progress and returns None before warmup
    from manhwa_recap.ui.server import _compute_eta_s

    assert _compute_eta_s(ProgressEvent(stage="render", message="x", current=1, total=2, progress=0.01), 1.0) is None
    assert _compute_eta_s(ProgressEvent(stage="render", message="x", current=1, total=2, progress=0.44), 100.0) == pytest.approx(127.3, abs=0.2)
    assert _compute_eta_s(ProgressEvent(stage="done", message="x", current=1, total=1, progress=1.0), 50.0) == 0.0

    # Profile persistence accepts bgm_volume_db and voice_speed
    prof_res = client.post(
        "/api/profiles",
        json={"name": "BGM Test Profile", "bgm_volume_db": -27.5, "voice_speed": 1.2},
    )
    assert prof_res.status_code == 200
    saved = [p for p in prof_res.json()["profiles"] if p["name"] == "BGM Test Profile"]
    assert saved and saved[0]["bgm_volume_db"] == pytest.approx(-27.5)
    assert saved[0]["voice_speed"] == pytest.approx(1.2)

    # Shutdown succeeds when idle
    sd = client.post("/api/shutdown", json={"force": False})
    assert sd.status_code == 200
    assert sd.json()["status"] == "shutting_down"
    assert shutdown_called == [True]


def test_jobs_persist_and_recover_interrupted_across_restart(tmp_path, monkeypatch):
    jobs_file = tmp_path / "jobs.json"
    monkeypatch.setenv("MANHWA_RECAP_JOBS_PATH", str(jobs_file))

    out_mp4 = tmp_path / "out.mp4"
    seen_cfgs = []

    def _fake_pipeline(cfg, progress_cb=None, cancel_event=None):
        seen_cfgs.append(cfg)
        out_mp4.write_bytes(b"mp4")
        return out_mp4

    monkeypatch.setattr("manhwa_recap.ui.server.run_pipeline", _fake_pipeline)

    client1 = TestClient(create_app())
    r = client1.post(
        "/api/render",
        json={"source": str(tmp_path), "label": "Saved Done Job", "output": str(out_mp4)},
    )
    assert r.status_code == 202
    done_id = r.json()["job_id"]
    with client1.stream("GET", f"/api/jobs/{done_id}/events") as stream:
        events = _parse_sse_events("".join(stream.iter_text()))
    assert events[-1]["status"] == "done"
    assert jobs_file.is_file()

    # Simulate an app crash/close mid-run by injecting an active job into jobs.json
    saved = json.loads(jobs_file.read_text(encoding="utf-8"))
    saved["jobs"].append(
        {
            "job_id": "crash1234567",
            "label": "Chapter 1 + 49 more",
            "source": str(tmp_path),
            "mode": "recap",
            "fast": False,
            "status": "running",
            "stage": "audio",
            "message": "Preparing voiceover for Chapter 10",
            "current": 10,
            "total": 50,
            "chapter_id": "010_Chapter_10",
            "chapter_index": 10,
            "chapter_total": 50,
            "progress": 0.2,
            "elapsed_s": 120.0,
            "eta_s": 480.0,
            "output_path": str(out_mp4),
            "error": None,
            "created_at": time.time(),
            "finished_at": None,
            "done": False,
            "request_config": {
                "source": str(tmp_path),
                "output": str(out_mp4),
                "work_dir": str(tmp_path / ".work"),
                "tts_provider": "kokoro",
                "tts_voice": "af_heart",
                "voice_speed": 1.15,
                "resume": False,
            },
        }
    )
    jobs_file.write_text(json.dumps(saved), encoding="utf-8")

    # Restart app: finished job stays done; interrupted job appears as retryable cancelled
    client2 = TestClient(create_app())
    jobs_list = client2.get("/api/jobs").json()["jobs"]
    by_id = {j["job_id"]: j for j in jobs_list}
    assert by_id[done_id]["status"] == "done"
    assert by_id[done_id]["output_path"] == str(out_mp4.resolve())

    crashed = by_id["crash1234567"]
    assert crashed["done"] is True
    assert crashed["status"] == "cancelled"
    assert crashed["stage"] == "interrupted"
    assert crashed["can_retry"] is True
    assert "10/50" in crashed["message"]
    assert crashed["progress"] == pytest.approx(0.2)

    # Clicking Retry resumes with resume=True and preserved work_dir/voice settings
    ret = client2.post("/api/jobs/crash1234567/retry")
    assert ret.status_code == 202
    retry_id = ret.json()["job_id"]
    with client2.stream("GET", f"/api/jobs/{retry_id}/events") as stream:
        retry_events = _parse_sse_events("".join(stream.iter_text()))
    assert retry_events[-1]["status"] == "done"
    assert seen_cfgs[-1].resume is True
    assert seen_cfgs[-1].work_dir == str(tmp_path / ".work")
    assert seen_cfgs[-1].tts_provider == "kokoro"
    assert seen_cfgs[-1].tts_voice == "af_heart"

    # Deleting removes it from persisted file too
    del_res = client2.delete("/api/jobs/crash1234567")
    assert del_res.status_code == 200
    after_ids = [j["job_id"] for j in json.loads(jobs_file.read_text(encoding="utf-8"))["jobs"]]
    assert "crash1234567" not in after_ids

    # Corrupt jobs.json does not break startup
    jobs_file.write_text("{not valid json", encoding="utf-8")
    client3 = TestClient(create_app())
    assert client3.get("/api/jobs").json()["jobs"] == []


def test_estimate_storage_and_507_preflight_gates(tmp_path, monkeypatch):
    from collections import namedtuple
    from manhwa_recap.models import ChapterRef

    _Usage = namedtuple("usage", ["total", "used", "free"])
    upload_dir = tmp_path / "uploads"
    prep_dir = tmp_path / "prep"
    upload_dir.mkdir()
    prep_dir.mkdir()
    monkeypatch.setenv("MANHWA_RECAP_UPLOAD_DIR", str(upload_dir))
    monkeypatch.setenv("MANHWA_RECAP_PREP_DIR", str(prep_dir))

    # Create a tiny dummy cache item so reclaimable_cache_bytes is > 0
    (upload_dir / "temp_blob.bin").write_bytes(b"x" * 2048)

    class _FakeSource:
        def list_chapters(self, uri):
            return [
                ChapterRef(id="ch1", title="Chapter 1", source_id="local_folder", uri=uri),
                ChapterRef(id="ch2", title="Chapter 2", source_id="local_folder", uri=uri),
            ]

        def fetch_chapter(self, ch, dest):
            raise AssertionError("fetch_chapter should not be called when 507 fires")

    class _FakeRegistry:
        def load_plugins(self):
            return None

        def resolve(self, uri, source_id=None):
            return _FakeSource()

    monkeypatch.setattr("manhwa_recap.ui.server.SourceRegistry", _FakeRegistry)
    monkeypatch.setattr(
        "manhwa_recap.storage.shutil.disk_usage",
        lambda _: _Usage(100 * 1024**3, 99 * 1024**3, 50 * 1024**3),
    )

    out_mp4 = tmp_path / "out.mp4"
    monkeypatch.setattr(
        "manhwa_recap.ui.server.run_pipeline",
        lambda cfg, progress_cb=None, cancel_event=None: (out_mp4.write_bytes(b"ok"), out_mp4)[1],
    )

    client = TestClient(create_app())

    # 1. Estimate storage (read-only) for single render
    est_single = client.post(
        "/api/estimate-storage",
        json={"render": {"source": str(tmp_path), "output": str(out_mp4)}},
    )
    assert est_single.status_code == 200
    body = est_single.json()
    assert body["action"] == "render"
    assert body["total_chapters"] == 2
    assert body["sufficient"] is True
    assert body["reclaimable_cache_bytes"] >= 2048
    # Read-only guarantee: no batch_* or pron_*.json written
    assert not list(upload_dir.glob("batch_*"))
    assert not list(upload_dir.glob("pron_*.json"))

    # 2. Estimate storage for bulk render & prep_prompt
    est_bulk = client.post(
        "/api/estimate-storage",
        json={
            "bulk": {
                "base": {"source": str(tmp_path), "output": str(tmp_path / "out_dir")},
                "chapters_per_job": 1,
            }
        },
    )
    assert est_bulk.status_code == 200
    assert est_bulk.json()["action"] == "bulk"

    est_prep = client.post(
        "/api/estimate-storage",
        json={"prep_prompt": {"source": str(tmp_path)}},
    )
    assert est_prep.status_code == 200
    assert est_prep.json()["action"] == "prep_prompt"

    # 3. Low disk space -> HTTP 507 on render, bulk, prep-prompt, and retry
    monkeypatch.setattr(
        "manhwa_recap.storage.shutil.disk_usage",
        lambda _: _Usage(100 * 1024**3, 99 * 1024**3, 10 * 1024**2),
    )
    r_render = client.post(
        "/api/render",
        json={"source": str(tmp_path), "output": str(out_mp4), "pronunciations": {"A": "B"}},
    )
    assert r_render.status_code == 507
    assert r_render.json()["code"] == "insufficient_storage"
    assert r_render.json()["storage"]["sufficient"] is False
    assert "detail" in r_render.json()
    # Must NOT have created pron_*.json or queued a job
    assert not list(upload_dir.glob("pron_*.json"))
    assert client.get("/api/jobs").json()["jobs"] == []

    r_bulk = client.post(
        "/api/render/bulk",
        json={"base": {"source": str(tmp_path), "output": str(tmp_path / "bulk_out")}, "chapters_per_job": 1},
    )
    assert r_bulk.status_code == 507
    assert r_bulk.json()["code"] == "insufficient_storage"
    assert not (tmp_path / "bulk_out").exists()

    r_prep = client.post("/api/prep-prompt", json={"source": str(tmp_path)})
    assert r_prep.status_code == 507
    assert r_prep.json()["code"] == "insufficient_storage"
    assert not list(prep_dir.glob("prep_*"))

    # 4. Retry gate: inject a finished job, verify /retry returns 507 when low space
    monkeypatch.setattr(
        "manhwa_recap.storage.shutil.disk_usage",
        lambda _: _Usage(100 * 1024**3, 50 * 1024**3, 50 * 1024**3),
    )
    queued = client.post(
        "/api/render",
        json={"source": str(tmp_path), "output": str(out_mp4)},
    )
    assert queued.status_code == 202
    jid = queued.json()["job_id"]
    with client.stream("GET", f"/api/jobs/{jid}/events") as stream:
        events = _parse_sse_events("".join(stream.iter_text()))
    assert events[-1]["status"] == "done"

    est_retry = client.post("/api/estimate-storage", json={"job_id": jid})
    assert est_retry.status_code == 200
    assert est_retry.json()["total_chapters"] == 2

    monkeypatch.setattr(
        "manhwa_recap.storage.shutil.disk_usage",
        lambda _: _Usage(100 * 1024**3, 99 * 1024**3, 10 * 1024**2),
    )
    r_retry = client.post(f"/api/jobs/{jid}/retry")
    assert r_retry.status_code == 507
    assert r_retry.json()["code"] == "insufficient_storage"

    # 5. skip_storage_check=True bypasses the gate
    r_skip = client.post(
        "/api/render",
        json={"source": str(tmp_path), "output": str(out_mp4), "skip_storage_check": True},
    )
    assert r_skip.status_code == 202
    skip_id = r_skip.json()["job_id"]
    with client.stream("GET", f"/api/jobs/{skip_id}/events") as stream:
        skip_events = _parse_sse_events("".join(stream.iter_text()))
    assert skip_events[-1]["status"] == "done"





