"""Phase 11 check: a title names the file and the FLAC tags, and a chosen folder gets the copy (B1522).

No model run. The stand-in track is a small FLAC written here, saved through the library code in a temporary
music folder (never the live library), so file name, title tag, the copy in the chosen folder and the folder
checks are real. The live backend is asked only that its music settings carry ``outputDirectory`` and refuse a
relative folder without remembering it.

Called from ``phase_11`` as ``check(call)`` where ``call(method, path, payload)`` returns ``(status, json)``
against ``/api/music``.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Any, Callable


def _stand_in_flac(path: Path) -> Path:
    streaminfo = bytes(34)  # a valid-length STREAMINFO block; the writer keeps it and the audio bytes as they are
    path.write_bytes(b"fLaC" + bytes([0x80]) + len(streaminfo).to_bytes(3, "big") + streaminfo + b"\x00" * 64)
    return path


def check(call: Callable[..., tuple[int, Any]]) -> tuple[str, str, dict[str, Any]]:
    root = str(Path(__file__).resolve().parents[2])
    if root not in sys.path:
        sys.path.insert(0, root)
    code, settings = call("GET", "/settings")
    if code != 200 or "outputDirectory" not in (settings or {}):
        return "fail", f"music settings HTTP {code} without outputDirectory: {settings}", {}
    before = settings["outputDirectory"]
    code, _ = call("POST", "/settings", {"outputDirectory": "relative/folder"})
    code_root, _ = call("POST", "/settings", {"outputDirectory": "/"})
    _, after = call("GET", "/settings")
    if code != 400 or code_root != 400 or (after or {}).get("outputDirectory") != before:
        return "fail", f"a bad folder was accepted or remembered: HTTP {code}/{code_root}, {before!r} -> {after}", {}

    from backend_service import music_env, music_library
    from backend_service.helpers.audio_metadata import embed_flac_tags, read_flac_tags

    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        original = music_env.MUSIC_DATA_DIR
        music_env.MUSIC_DATA_DIR = base / "music"
        try:
            audio = _stand_in_flac(base / "made.flac")
            title = "E2E: Night/Drive"
            if not embed_flac_tags(audio, None, "e2e", title):
                return "fail", "the stand-in FLAC could not be tagged", {}
            folder = base / "chosen" / "songs"
            item = music_library.create({"caption": "e2e", "title": title, "exportDir": str(folder)}, audio)
            copy = Path(item.get("exportPath") or "")
            if copy.name != "E2E_ Night_Drive.flac" or copy.parent != folder.resolve() or not copy.is_file():
                return "fail", f"the copy is not named by the title in the chosen folder: {item}", {}
            if read_flac_tags(copy).get("TITLE") != title:
                return "fail", f"the copy's TITLE tag is {read_flac_tags(copy)}", {}
            library_file = music_library.audio_path(item["id"])
            if library_file is None or library_file.parent != music_library.library_dir():
                return "fail", "the library file is gone", {}
            if music_library.get(item["id"]).get("exportPath") != item["exportPath"]:
                return "fail", "the item does not remember its copy", {}
        finally:
            music_env.MUSIC_DATA_DIR = original
    return "pass", "", {"fileName": copy.name}
