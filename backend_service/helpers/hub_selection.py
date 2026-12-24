"""Which quant of a GGUF repository the person picked, kept with the repo in the model cache.

The note sits in ``models--owner--name/chaosengine-selection.json``, so it survives a restart, moves with the
cache and goes when the repo is deleted. Pause, resume and retry read it to fetch the same files again, the loader
reads it to run the picked quant rather than the largest, and the library scan reads it to see an unfinished one.
"""
from __future__ import annotations

import fnmatch
import glob
import json
import shutil
from pathlib import Path
from typing import Any

from backend_service.helpers.atomic_file import write_atomic
from backend_service.helpers.hf_cache_paths import _hf_repo_cache_dir, holds_its_own, removable_repo_dir

NOTE_NAME = "chaosengine-selection.json"
# What was here before a download that is not finished. It is written for every download and goes last of all.
BEFORE_NAME = "chaosengine-before.json"
_WEIGHTS = (".gguf", ".safetensors", ".bin", ".pt", ".pth", ".npz")
# What the Hub library fetches per file without Xet, which the app's downloads switch off (its MAX_HTTP_DOWNLOAD_SIZE).
_MAX_FILE_BYTES = 50 * 1000 ** 3


class SelectionError(ValueError):
    """A download that must not start: the message is shown to the person as it is."""


def patterns_for(selection: dict[str, Any]) -> list[str]:
    """``snapshot_download`` allow patterns that match exactly these files."""
    return [glob.escape(name) for name in selection["files"]]


def _new_selection(repo: str, files: list[dict[str, Any]], model_file: str) -> dict[str, Any] | None:
    from backend_service.helpers.hub_quants import group_quants, selection_files

    selection = selection_files(repo, files, model_file)
    if selection is None:
        return None
    previous = read(repo)
    if previous is not None and previous["file"] == model_file and isinstance(previous.get("before"), list):
        # The same pick again (Resume from the size picker): what it already fetched is not "from before".
        selection["before"] = previous["before"]
        return selection
    parts = next(quant["parts"] for quant in group_quants(files) if quant["file"] == model_file)
    # What the repo folder held before this pick: deleting the pick must leave it alone, the same size too if it was whole.
    present = present_files(_hf_repo_cache_dir(repo))
    selection["before"] = sorted(present if present.issuperset(parts) else present - set(parts))
    return selection


def plan(repo: str, model_file: str | None = None) -> dict[str, Any] | None:
    """The files a text GGUF download fetches, or None when the usual rules decide. Raises ``SelectionError`` when one
    of the files to fetch is too large to be downloaded: the Hub library says so only when it gets to that file."""
    from backend_service.helpers.huggingface import _hub_repo_files
    from backend_service.helpers.text_gguf import text_repo_allow_patterns

    selection = _plan(repo, model_file)
    payload = _hub_repo_files(repo)
    files = payload.get("allFiles") or payload.get("files") or []
    patterns = patterns_for(selection) if selection is not None else text_repo_allow_patterns(repo, files) or ["*"]
    present = present_files(_hf_repo_cache_dir(repo))
    for entry in files:
        path, size = str(entry.get("path") or ""), int(entry.get("sizeBytes") or 0)
        if size > _MAX_FILE_BYTES and path not in present and any(fnmatch.fnmatch(path, pattern) for pattern in patterns):
            raise SelectionError(
                f"This model has a file of {size / 1000 ** 3:.1f} GB and the app can download files of up to 50 GB, "
                "so choose a smaller size or a repository that splits the model into parts."
            )
    return selection


def _plan(repo: str, model_file: str | None) -> dict[str, Any] | None:
    """A picked ``model_file`` is checked against the repo's file list. Without one: the saved pick (resume, retry,
    after a restart), else, for a repo with several quants and no catalogue pin, one default quant, so that no
    download ever fetches every quant of a repo.
    """
    from backend_service.helpers.hub_quants import default_quant, group_quants
    from backend_service.helpers.hub_search import _OTHER_TASKS
    from backend_service.helpers.huggingface import _hub_repo_files
    from backend_service.helpers.text_gguf import text_repo_allow_patterns

    if model_file:
        payload = _hub_repo_files(repo)
        files = payload.get("allFiles") or []
        if not files:
            raise SelectionError(
                "The file list of this repository could not be read. Check the connection and try again."
            )
        selection = _new_selection(repo, files, model_file)
        if selection is None:
            raise SelectionError("That is not a complete model file of this repository.")
        return selection

    note = read(repo)
    pinned = text_repo_allow_patterns(repo) is not None
    if note is not None:
        # A pinned catalogue row keeps its own file once the picked one is complete.
        if pinned and not missing_files(_hf_repo_cache_dir(repo), note):
            return None
        return note
    if pinned:
        return None
    payload = _hub_repo_files(repo)
    files = payload.get("allFiles") or []
    if not files and payload.get("warning") and "gguf" in repo.lower():
        raise SelectionError(
            "The file list of this repository could not be read, so the download did not start: "
            "without it every quant would be fetched. Try again in a moment."
        )
    quants = group_quants(files)
    if len(quants) < 2 or str(payload.get("pipelineTag") or "") in _OTHER_TASKS:
        return None
    chosen = default_quant(quants)
    if chosen is None:
        raise SelectionError(
            "This repository holds several sizes and none is a complete set of files, so nothing was downloaded."
        )
    return _new_selection(repo, files, chosen["file"])


def repo_dir_of(path: Path) -> Path | None:
    """The ``models--*`` folder ``path`` is in (or is), else None."""
    for candidate in (path, *path.parents):
        if candidate.name.startswith("models--"):
            return candidate
    return None


def read_note(repo_dir: Path) -> dict[str, Any] | None:
    try:
        data = json.loads((repo_dir / NOTE_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("files"), list) or not isinstance(data.get("file"), str):
        return None
    # The note is a file on disk: never follow a name that leaves the snapshot.
    names = [name for name in [data["file"], *data["files"]] if isinstance(name, str)]
    if any(name.startswith(("/", "\\")) or ".." in Path(name).parts for name in names):
        return None
    return data


def read(repo: str) -> dict[str, Any] | None:
    return read_note(_hf_repo_cache_dir(repo))


def write(repo: str, selection: dict[str, Any]) -> None:
    repo_dir = _hf_repo_cache_dir(repo)
    repo_dir.mkdir(parents=True, exist_ok=True)
    write_atomic(repo_dir / NOTE_NAME, json.dumps(selection, indent=2))


def forget(repo: str) -> None:
    try:
        (_hf_repo_cache_dir(repo) / NOTE_NAME).unlink()
    except OSError:
        pass


def read_before(repo_dir: Path) -> dict[str, Any] | None:
    try:
        data = json.loads((repo_dir / BEFORE_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def write_before(repo_dir: Path, had: dict[str, Any]) -> bool:
    """Keep ``had`` with the repo. False while there is no folder yet: one with only this in it would be listed as a
    broken model."""
    if not repo_dir.is_dir():
        return False
    write_atomic(repo_dir / BEFORE_NAME, json.dumps(had, indent=2))
    return True


def forget_before(repo_dir: Path) -> None:
    (repo_dir / BEFORE_NAME).unlink(missing_ok=True)


def present_files(repo_dir: Path) -> set[str]:
    """Repo-relative names of the finished files in any snapshot (a link whose blob is missing is not one)."""
    found: set[str] = set()
    try:
        snapshots = [entry for entry in (repo_dir / "snapshots").iterdir() if entry.is_dir()]
    except OSError:
        return found
    for snapshot in snapshots:
        for path in snapshot.rglob("*"):
            if path.is_file():
                found.add(path.relative_to(snapshot).as_posix())
    return found


def missing_files(repo_dir: Path, selection: dict[str, Any]) -> list[str]:
    present = present_files(repo_dir)
    return [name for name in selection["files"] if name not in present]


def weights_in(repo_dir: Path) -> list[str]:
    return [name for name in present_files(repo_dir) if name.lower().endswith(_WEIGHTS)]


def only_helpers(repo_dir: Path) -> bool:
    """Whether every weights file here belongs beside a model (a drafter, a projector) and none is one."""
    from backend_service.helpers.hub_quants import is_model_file

    files = weights_in(repo_dir)
    return bool(files) and all(name.lower().endswith(".gguf") and not is_model_file(name) for name in files)


def never_started(repo_dir: Path, model_file: str) -> bool:
    """Whether a picked download left nothing here, and the repo holds another model that was there before it."""
    from backend_service.helpers.hub_quants import is_model_file

    note, present = read_note(repo_dir), present_files(repo_dir)
    return (note is None or note["file"] != model_file) and model_file not in present and any(map(is_model_file, present))


def preferred_model_file(directory: Path, model_files: list[Path]) -> Path | None:
    """The picked quant's first part among ``model_files``, when it is on disk."""
    repo_dir = repo_dir_of(directory)
    note = read_note(repo_dir) if repo_dir is not None else None
    if note is None:
        return None
    wanted = note["file"]
    for path in model_files:
        if path.as_posix().endswith(f"/{wanted}"):
            return path
    return None


def discard_selection_files(repo_dir: Path) -> bool:
    """Remove only what the picked download added, when the repo holds another model that was there before.

    True when it did that, False when the whole repo is this download and may be deleted.
    """
    from backend_service.helpers.hub_quants import is_model_file

    note = read_note(repo_dir)
    if note is None:
        return False
    kept = {name for name in note.get("before") or [] if isinstance(name, str)} & present_files(repo_dir)
    if not any(is_model_file(name) for name in kept):
        return False
    _remove_files(repo_dir, [name for name in note["files"] if name not in kept])
    remove_partials(repo_dir)
    (repo_dir / NOTE_NAME).unlink(missing_ok=True)
    forget_before(repo_dir)
    return True


def others_in(repo_dir: Path, model_file: str) -> tuple[bool, bool]:
    """What the repo holds besides ``model_file``: (another finished model, one that was begun and is not finished)."""
    from backend_service.helpers.hub_quants import is_model_file

    note, present = read_note(repo_dir), present_files(repo_dir)
    return (
        any(is_model_file(name) for name in present if name != model_file),
        note is not None and note["file"] != model_file and note["file"] not in present,
    )


def discard_model_file(repo: str, model_file: str, *, partials: bool) -> bool:
    """Remove one model of a repo that keeps another: its file and its note, and with ``partials`` the unfinished
    data, which has no name on it: the caller knows that it is this model's. True when the file was there."""
    repo_dir = _hf_repo_cache_dir(repo)
    note = read_note(repo_dir)
    removed = _remove_files(repo_dir, [model_file])
    if partials:
        remove_partials(repo_dir)
    if note is not None and note["file"] == model_file:
        forget(repo)
    if read_note(repo_dir) is None and not any(others_in(repo_dir, model_file)) and not any((repo_dir / "blobs").glob("*.incomplete")):
        shutil.rmtree(removable_repo_dir(repo_dir), ignore_errors=True)  # only a README is left: the other model's download never began
    return removed


def revision(repo_dir: Path) -> str | None:
    """The version (a folder in ``snapshots``) that the repo is opened at."""
    try:
        return (repo_dir / "refs" / "main").read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def versions(repo_dir: Path) -> set[str]:
    try:
        return {entry.name for entry in (repo_dir / "snapshots").iterdir() if entry.is_dir()}
    except OSError:
        return set()


def finished_in_newer(repo_dir: Path, note: dict[str, Any], known: list[str]) -> bool:
    """Whether the picked size lies whole in a version that is not in ``known`` (its projector may be missing)."""
    from backend_service.helpers.hub_quants import is_model_file

    parts = [name for name in note["files"] if is_model_file(name)]
    return bool(parts) and any(
        all((repo_dir / "snapshots" / version / name).is_file() for name in parts) for version in versions(repo_dir) - set(known)
    )


def put_back(repo_dir: Path, before: str | None, known: list[str]) -> bool:
    """Open the version ``before`` again and remove every version that is not in ``known``: a download began them.
    False when it began none, or there is nothing older to go back to."""
    # By the names that are there: the others come from files on disk, and "../.." is no version.
    there, opened = versions(repo_dir), revision(repo_dir)
    older, newer = there & set(known), there - set(known)
    if not older or not newer and opened in (None, *older):
        return False
    if before in older:
        write_atomic(repo_dir / "refs" / "main", before)
    elif opened not in older:  # none was named before
        (repo_dir / "refs" / "main").unlink(missing_ok=True)
    for version in newer:
        folder = repo_dir / "snapshots" / version
        if holds_its_own(repo_dir, folder):
            names = [path.relative_to(folder).as_posix() for path in folder.rglob("*") if not path.is_dir()]
            _remove_files(repo_dir, names, only=version)
            shutil.rmtree(folder, ignore_errors=True)
    return True


def _remove_files(repo_dir: Path, names: list[str], *, only: str | None = None) -> bool:
    """Remove these files from every snapshot (or ``only`` that one), and their blobs when no other file uses them.
    True when one was there."""
    try:
        snapshots = [entry for entry in (repo_dir / "snapshots").iterdir() if entry.is_dir()]
    except OSError:
        snapshots = []
    doomed: list[Path] = []
    removed = False
    for snapshot in snapshots:
        for name in names if only in (None, snapshot.name) else ():
            path = snapshot / name
            if (path.is_symlink() or path.is_file()) and holds_its_own(repo_dir, path.parent):
                removed = True
                if path.is_symlink():
                    doomed.append(path.resolve())
                path.unlink(missing_ok=True)
    still_used = {
        path.resolve() for snapshot in snapshots for path in snapshot.rglob("*") if path.is_symlink()
    }
    for blob in doomed:
        if blob not in still_used and blob.parent == (repo_dir / "blobs").resolve():
            blob.unlink(missing_ok=True)
    return removed


def remove_partials(repo_dir: Path) -> None:
    if not holds_its_own(repo_dir, repo_dir / "blobs"):
        return
    for partial in (repo_dir / "blobs").glob("*.incomplete"):
        partial.unlink(missing_ok=True)
