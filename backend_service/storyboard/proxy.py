"""Light preview copies of big or hard-to-play clips (the Editor, D0224).

A phone clip can be a gigabyte, and a ``.mov`` may hold HEVC or ProRes that the app's web view cannot decode; the
preview player loads whole files, so such a clip gets a small H.264 + AAC copy (short side at most 540 pixels) under
``cache/proxies/``, named by the clip's sha256. The copy keeps the clip's length and timing, so the player shows the
same second of it; the export always reads the original. Copies are made one at a time on a background thread with
the same ffmpeg the export uses, as list-form commands; a clip that needs none (a small H.264 MP4) plays as it is.
"""

from __future__ import annotations

import os
import queue
import re
import subprocess
import threading
from pathlib import Path
from typing import Any

from backend_service.storyboard import ffmpeg_bin
from backend_service.storyboard.media import MediaError, check_there, inside, make_dir
from backend_service.storyboard.models import Project

PROXY_DIR = "cache/proxies"
PROXY_VERSION = 1  # bump to make every copy again
SHORT_SIDE = 540
BIG_BYTES = 200 * 1024 * 1024
LONG_SECONDS = 60.0
MAX_PLAIN_SIDE = 1920
PLAIN_SUFFIXES = (".mp4", ".m4v")  # other containers (.mov, .webm, .mkv) always get a copy
PROXY_NAME_RE = re.compile(r"^[0-9a-f]{32}-v\d+\.mp4$")
_VIDEO_CODEC = re.compile(r"^\s*Stream #\d+:\d+.*?: Video: (\w+)", re.MULTILINE)

_lock = threading.Lock()
_needed: dict[str, bool] = {}  # sha256 -> needs a copy (probed once per run)
_state: dict[str, str] = {}  # proxy path -> "pending" | "running" | "failed"
_jobs: "queue.Queue[tuple[Path, Path]]" = queue.Queue()
_worker: threading.Thread | None = None


def proxy_name(digest: str) -> str:
    return f"{digest[:32]}-v{PROXY_VERSION}.mp4"


def needs_proxy(path: Path, size: int, probe_text: str) -> bool:
    """Whether a clip needs a preview copy, from its file name, size and what ``ffmpeg -i`` printed about it."""
    if path.suffix.lower() not in PLAIN_SUFFIXES or size > BIG_BYTES:
        return True
    codec = _VIDEO_CODEC.search(probe_text)
    if codec is None or codec.group(1).lower() != "h264":
        return True
    try:
        info = ffmpeg_bin.parse_probe(probe_text)
    except ValueError:
        return True
    return info["duration"] > LONG_SECONDS or max(info["width"] or 0, info["height"] or 0) > MAX_PLAIN_SIDE


def _probe_text(path: Path) -> str:
    result = subprocess.run([ffmpeg_bin.ffmpeg_exe(), "-hide_banner", "-nostdin", "-protocol_whitelist",
                             ffmpeg_bin.PROTOCOLS, "-i", str(path)],
                            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
    return result.stderr


def proxy_args(src: Path, out: Path) -> list[str]:
    """The ffmpeg arguments (after the executable) for one preview copy."""
    side = SHORT_SIDE
    scale = (f"scale=w='if(gte(iw,ih),-2,min({side},iw))':h='if(gte(iw,ih),min({side},ih),-2)',"
             "format=yuv420p,setsar=1")
    return ["-nostdin", "-y", "-hide_banner", "-loglevel", "error", "-protocol_whitelist", ffmpeg_bin.PROTOCOLS,
            "-i", str(src), "-map", "0:v:0", "-map", "0:a:0?", "-vf", scale,
            *ffmpeg_bin.h264_args(True, width=960, height=side, fps=30),
            "-c:a", "aac", "-b:a", "128k", "-ac", "2", "-ar", "48000", "-map_metadata", "-1",
            "-movflags", "+faststart", "-f", "mp4", str(out)]


def _make(src: Path, out: Path) -> None:
    tmp = out.with_name(f".{out.stem}.part.mp4")
    folder = out.parents[PROXY_DIR.count("/") + 1]
    try:
        check_there(folder)  # deleted while it waited its turn
        result = subprocess.run([ffmpeg_bin.ffmpeg_exe(), *proxy_args(src, tmp)], capture_output=True, timeout=4 * 3600)
        if result.returncode != 0 or not tmp.is_file() or tmp.stat().st_size == 0:
            raise RuntimeError("ffmpeg failed")
        check_there(folder)
        os.replace(tmp, out)
        state = None
    except (OSError, ValueError, subprocess.SubprocessError, RuntimeError):
        state = "failed"
    finally:
        tmp.unlink(missing_ok=True)
    with _lock:
        if state:
            _state[str(out)] = state
        else:
            _state.pop(str(out), None)


def _run_jobs() -> None:
    while True:
        src, out = _jobs.get()
        with _lock:
            _state[str(out)] = "running"
        _make(src, out)
        _jobs.task_done()


def _queue(src: Path, out: Path) -> None:
    global _worker
    with _lock:
        if _state.get(str(out)) in ("pending", "running", "failed"):
            return
        _state[str(out)] = "pending"
        if _worker is None or not _worker.is_alive():
            _worker = threading.Thread(target=_run_jobs, name="storyboard-proxies", daemon=True)
            _worker.start()
    _jobs.put((src, out))


def _clip_needs(digest: str, src: Path) -> bool:
    with _lock:
        known = _needed.get(digest)
    if known is None:
        known = needs_proxy(src, src.stat().st_size, _probe_text(src))
        with _lock:
            _needed[digest] = known
    return known


def proxies(project: Project, folder: Path, make: bool = True) -> dict[str, dict[str, Any]]:
    """Each clip of the project's shots' active takes (project-relative path) -> ``{"state", "proxy"}``: ``none`` plays the clip
    itself, ``ready`` plays ``proxy``, ``pending`` / ``running`` while the copy is made, ``failed`` when it could not be.
    With ``make`` the missing copies are queued. Raises ``FfmpegMissing`` when there is no ffmpeg."""
    out: dict[str, dict[str, Any]] = {}
    target = folder / PROXY_DIR
    for shot in project.shots:
        take = shot.active()
        digest = take.hashes.get("clip") if take is not None else None
        if take is None or not take.clip or not digest or take.clip in out:
            continue
        try:
            src = inside(folder, take.clip)
        except MediaError:
            continue
        if not _clip_needs(digest, src):
            out[take.clip] = {"state": "none", "proxy": None}
            continue
        path = target / proxy_name(digest)
        if path.is_file():
            out[take.clip] = {"state": "ready", "proxy": f"{PROXY_DIR}/{path.name}"}
            continue
        if make:
            make_dir(folder, PROXY_DIR)
            _queue(src, path)
        with _lock:
            state = _state.get(str(path), "pending" if make else "none")
        out[take.clip] = {"state": state, "proxy": None}
    return out
