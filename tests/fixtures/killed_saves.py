"""Lets every kind of save of the app end as a killed one does, then clears what they left, as a start of the app does.

Run in a process of its own with a home of its own: nothing here says where a file is saved, the app's own code does.
Prints the folders that something was left in, and those where it still is.
"""
import json
import os
import time
from contextlib import suppress
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from backend_service.app import DATA_LOCATION, LIBRARY_CACHE_PATH
from backend_service import licence_gate, music_env, music_library, music_runtime, sdcpp_release, voice_library, voice_runtime
from backend_service.ffmpeg_fetch import install as ffmpeg_install
from backend_service.helpers import (
    audio_metadata, hf_stats, hub_selection, model_move, persistence, secret_store, settings, workspaces,
)
from backend_service.mcp_bridge import access, jobs
from backend_service.routes.html_challenges import _helpers as challenges
from backend_service.routes.setup import tensorfold_native
from backend_service.skills import store as skills
from backend_service.storyboard import captions, ffmpeg_bin, otio_export, peaks, render_adapter
from backend_service.storyboard.store import default_store
from backend_service.video_upscale import addon, jobs as upscale_jobs, pipeline, quality_addon
from tests.music_fakes import make_flac


def folder(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_everything(home: Path) -> None:
    data = DATA_LOCATION.data_dir
    settings._save_data_location(data)
    secret_store.save_split({"huggingFaceToken": "word"}, DATA_LOCATION.settings_path)
    persistence._save_chat_sessions([], DATA_LOCATION.chat_sessions_path)
    persistence._save_benchmark_runs([], DATA_LOCATION.benchmarks_path)
    persistence._save_library_cache([], {}, LIBRARY_CACHE_PATH)
    workspaces.WorkspaceRegistry(DATA_LOCATION.workspaces_path, DATA_LOCATION.workspaces_dir).create(title="One")
    licence_gate._write({})
    access._write({})
    hf_stats.refresh_stats(["a/b"], fetch=lambda _repo: {"likes": 1})
    jobs.JobStore._write(jobs.Job("job-1", "image", "word", None))
    challenges._write_manifest(folder(challenges._challenge_dir("one")), {"prompt": "word", "slots": []})

    voice_runtime.write_json_atomic(voice_runtime._settings_path(), {})
    voice_library._write({"id": "1_00000000"})
    music_runtime.write_json_atomic(music_runtime._settings_path(), {})
    music_library._write({"id": "1_00000000"})
    music_env._write_mirror_manifest({})
    song = folder(music_env.tmp_dir() / "job") / "a.flac"
    make_flac(song)
    audio_metadata.embed_flac_tags(song, None, "", title="word")
    skills._write_meta(folder(skills.skills_dir() / "one"), {})

    pipeline.Manifest(upscale_jobs.work_root() / "one" / "manifest.json", {}).save()
    row = {"file": "a.pth", "url": "https://example.invalid/a.pth", "sizeBytes": 0, "sha256": None}
    answer = mock.MagicMock()
    answer.__enter__.return_value.read.return_value = b""
    addon._download_file(row, lambda _url, timeout: answer)
    quality_addon._remember_verified("word")
    quality_addon._write_marker({})
    ffmpeg_install._write_atomic(folder(ffmpeg_bin.managed_dir()) / "current", "9")
    sdcpp_release.write_record(folder(sdcpp_release.install_root()) / "b1", "metal")
    tensorfold_native.record_install(version="1", binary=tensorfold_native.native.install_root() / "bin", platform="p",
                                     sha256=None, source="s")

    film = folder(default_store().root / "p_1")
    (film / "project.json").touch()
    project = SimpleNamespace(name="Film", id="p_1")
    captions.write_srt(project, film, [])
    with mock.patch.object(otio_export, "build_otio", return_value=({}, [])):
        otio_export.write_otio(project, film)
    with mock.patch.object(peaks, "compute_peaks", return_value={"peaks": [], "durationS": 0}):
        peaks.peaks_for(film, film / "project.json", 64)
    render_adapter._atomic_json(render_adapter.manifest_path(folder(film / "cache" / "render"), True), {})

    # The folders of the user's models.
    hub_selection.write("a/b", {})
    model_move.write_json_atomic(home / "Models" / "a" / "note.json", {})
    model_move.write_json_atomic(data / "models" / "a" / "note.json", {})


def main() -> None:
    home = Path.home()
    with mock.patch("os.replace"):  # the last step of a save, which a killed one does not reach
        save_everything(home)
    left = list(home.rglob("*.tmp"))
    for path in left:
        with suppress(FileNotFoundError):  # the app's own scan of the models has just saved its list
            os.utime(path, (time.time() - 2 * 24 * 60 * 60,) * 2)
    DATA_LOCATION.remove_leftovers()
    print(json.dumps([sorted({path.relative_to(home).parent.as_posix() for path in paths})
                      for paths in (left, filter(Path.exists, left))]))


if __name__ == "__main__":
    main()
