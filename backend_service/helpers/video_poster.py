"""Poster frames for saved clips: one small JPEG per clip, for gallery cards and the Video Studio strip.

A card used to fetch the whole clip (often tens of MB) only to show its first frame. The poster is that
frame scaled to at most ``POSTER_WIDTH`` pixels wide, made by ffmpeg on first use and kept under the
outputs folder's ``.cache/posters/``. Its name comes from the clip's path, size and modification time, so
a replaced clip gets a new one and nothing a caller sends ends up in a file name.
"""

from __future__ import annotations

import hashlib
import subprocess
import threading
from pathlib import Path

POSTER_WIDTH = 480
_TIMEOUT_SECONDS = 20
# A gallery asks for a page of posters at once; two ffmpeg runs at a time keeps the machine quiet.
_SLOTS = threading.Semaphore(2)


def poster_cache_dir(video_outputs_dir: Path) -> Path:
    return video_outputs_dir / ".cache" / "posters"


def clip_inside_outputs(video_path: str, video_outputs_dir: Path) -> Path | None:
    """The clip as a resolved path, or None unless it is a file inside the outputs folder.

    ``videoPath`` comes from a sidecar JSON, which is user data: a path pointing elsewhere is refused
    rather than handed to ffmpeg.
    """
    if not video_path:
        return None
    try:
        real = Path(video_path).resolve()
        root = video_outputs_dir.resolve()
    except OSError:
        return None
    if not real.is_relative_to(root) or not real.is_file():
        return None
    return real


def poster_path(real: Path, video_outputs_dir: Path) -> Path | None:
    """Where the poster of ``real`` lives (made or not); None when the clip cannot be read."""
    try:
        stat = real.stat()
    except OSError:
        return None
    key = hashlib.sha256(f"{real}|{stat.st_size}|{stat.st_mtime_ns}|{POSTER_WIDTH}".encode()).hexdigest()[:32]
    return poster_cache_dir(video_outputs_dir) / f"{key}.jpg"


def make_poster(real: Path, video_outputs_dir: Path, ffmpeg: str | None) -> Path | None:
    """The poster of ``real``, made on first use. None when there is no ffmpeg or it cannot read the clip."""
    out = poster_path(real, video_outputs_dir)
    if out is None:
        return None
    if out.is_file():
        return out
    if not ffmpeg:
        return None
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part")
    command = [
        ffmpeg, "-nostdin", "-v", "error", "-y",
        "-i", str(real),
        "-frames:v", "1",
        "-vf", f"scale=min({POSTER_WIDTH}\\,iw):-2",
        "-q:v", "4",
        "-f", "mjpeg", str(tmp),
    ]
    with _SLOTS:
        if out.is_file():  # another request made it while this one waited
            return out
        try:
            done = subprocess.run(command, capture_output=True, timeout=_TIMEOUT_SECONDS, check=False)
            if done.returncode != 0 or not tmp.is_file() or tmp.stat().st_size == 0:
                tmp.unlink(missing_ok=True)
                return None
            tmp.replace(out)
        except (OSError, subprocess.TimeoutExpired):
            tmp.unlink(missing_ok=True)
            return None
    return out


def forget_poster(real: Path, video_outputs_dir: Path) -> None:
    """Remove the poster of a clip that is about to be deleted. Call before the clip goes."""
    out = poster_path(real, video_outputs_dir)
    if out is not None:
        try:
            out.unlink(missing_ok=True)
        except OSError:
            pass
