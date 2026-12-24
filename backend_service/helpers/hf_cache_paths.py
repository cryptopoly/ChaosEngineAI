"""Hugging Face cache filesystem helpers.

Resolve the platform's HF cache root, build per-repo cache directories
matching the ``models--owner--name`` layout, sum the on-disk download
size, and pick the active snapshot directory (``refs/main`` revision
when available, falling back to the most-recent snapshot).

Extracted from ``backend_service/helpers/huggingface.py`` as part of
the v0.8.0 refactor. Re-exported from ``helpers.huggingface`` so
existing ``from backend_service.helpers.huggingface import _hf_repo_snapshot_dir``
imports keep working.
"""

from __future__ import annotations

import fnmatch
import os
import time
from pathlib import Path
from typing import Any, Iterable


def hub_dir_for_home(hf_home: Path) -> Path:
    """The hub directory for a chosen cache folder.

    Huggingface_hub appends ``hub`` to ``HF_HOME``. A folder the user picked
    that already holds ``models--*`` repos (and has no ``hub`` folder) is the
    hub itself, so use it as is instead of looking in an empty ``hub``.
    """
    hub = hf_home / "hub"
    try:
        if hub.is_dir():
            return hub
        if hf_home.is_dir() and any(p.name.startswith("models--") for p in hf_home.iterdir()):
            return hf_home
    except OSError:
        pass
    return hub


def _hf_hub_cache_root() -> Path:
    explicit = os.environ.get("HUGGINGFACE_HUB_CACHE") or os.environ.get("HF_HUB_CACHE")
    if explicit:
        return Path(os.path.expanduser(explicit)).expanduser()
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return hub_dir_for_home(Path(os.path.expanduser(hf_home)).expanduser())
    # Use huggingface_hub's own cache constant when available -- it handles
    # platform differences (Windows uses LOCALAPPDATA or userprofile).
    try:
        from huggingface_hub import constants as _hf_constants
        return Path(_hf_constants.HF_HUB_CACHE)
    except Exception:
        pass
    return Path.home() / ".cache" / "huggingface" / "hub"


_DEFAULT_HF_CACHE_ENTRY = "~/.cache/huggingface/hub"


def model_directory_root(directory: dict) -> Path:
    """The folder a library directory entry scans.

    The built-in ``hf-cache`` entry stores the literal default path, but the
    desktop shell moves the cache with ``HF_HUB_CACHE`` / ``HF_HOME``
    (``hfCachePath``). Follow that for the untouched built-in entry, so a moved
    cache is listed; an entry the user pointed elsewhere stays as written.
    """
    raw_path = str(directory.get("path") or "").strip()
    if directory.get("id") == "hf-cache" and raw_path == _DEFAULT_HF_CACHE_ENTRY:
        return _hf_hub_cache_root()
    return Path(os.path.expanduser(raw_path)).expanduser()


def model_directory_roots(directories: Iterable[Any] | None, *, enabled_only: bool = True) -> list[tuple[dict[str, Any], Path]]:
    """The folders of the ``modelDirectories`` setting, each with the real folder it stands for.

    Whatever lists, reads, measures or deletes models takes its folders from here: the raw path of the built-in entry
    is not where a moved cache is (MS-01). An entry without a full path names no folder.
    """
    roots = []
    for directory in directories or []:
        if not isinstance(directory, dict) or (enabled_only and not directory.get("enabled", True)):
            continue
        root = model_directory_root(directory)
        if str(directory.get("path") or "").strip() and root.is_absolute():
            roots.append((directory, root))
    return roots


# The enabled library folders, for this process and the workers it starts (they inherit the environment).
_EXTRA_HUB_DIRS_ENV = "CHAOSENGINE_EXTRA_HUB_DIRS"
_WEIGHT_SUFFIXES = frozenset({
    ".safetensors", ".gguf", ".gguf_file", ".bin", ".pt", ".pth", ".ckpt", ".onnx", ".npz", ".task",
})


def publish_model_directories(directories: Iterable[dict[str, Any]] | None) -> None:
    """Make the enabled library folders known to the model lookup below. Call it whenever they change."""
    paths: list[str] = []
    for directory in directories or []:
        raw = str(directory.get("path") or "").strip()
        if not raw or not directory.get("enabled", True) or directory.get("id") == "hf-cache" and raw == _DEFAULT_HF_CACHE_ENTRY:
            continue
        path = os.path.expanduser(raw)
        if os.path.isabs(path) and path not in paths:
            paths.append(path)
    if paths:
        os.environ[_EXTRA_HUB_DIRS_ENV] = os.pathsep.join(paths)
    else:
        os.environ.pop(_EXTRA_HUB_DIRS_ENV, None)


def extra_hub_roots() -> list[Path]:
    """Folders besides the main cache that may hold ``models--*`` repos: each library folder and its ``hub``."""
    roots: list[Path] = []
    for raw in os.environ.get(_EXTRA_HUB_DIRS_ENV, "").split(os.pathsep):
        if raw:
            roots += [Path(raw), Path(raw) / "hub"]
    return roots


def _has_files(repo_dir: Path, *, weights: bool) -> bool:
    """True when a snapshot of ``repo_dir`` holds a file that is really there (a weight file with ``weights``)."""
    try:
        for entry in (repo_dir / "snapshots").rglob("*"):
            if (not weights or entry.suffix.lower() in _WEIGHT_SUFFIXES) and entry.is_file():
                return True
    except OSError:
        pass
    return False


def _hf_repo_cache_dir(repo_id: str) -> Path:
    """The folder that holds ``repo_id``: in the main cache, or in a library folder the user added.

    The library lists models from every enabled folder, so the engines must open them there too. The main cache
    wins when it has weights; a few config files fetched into it do not hide a full copy elsewhere. A repo that is
    nowhere yet belongs in the main cache.
    """
    name = f"models--{repo_id.replace('/', '--')}"
    main = _hf_hub_cache_root() / name
    extras: list[Path] = []
    for root in extra_hub_roots():
        try:
            if (root / name / "snapshots").is_dir():
                extras.append(root / name)
        except OSError:
            continue
    if not extras or _has_files(main, weights=True):
        return main
    for weights in (True, False):
        if not weights and _has_files(main, weights=False):
            return main
        for candidate in extras:
            if _has_files(candidate, weights=weights):
                return candidate
    return main


def removable_repo_dir(repo_dir: Path) -> Path:
    """``repo_dir`` resolved, once it is proved to be one repo's own folder, inside a model folder of this app.

    Everything that removes a repo asks here first. ``ValueError`` for a link (what it leads to is not ours to delete),
    for a model folder itself, and for any other place.
    """
    real = repo_dir.resolve()
    roots = {os.path.normcase(root.resolve()) for root in [_hf_hub_cache_root(), *extra_hub_roots()]}
    is_link = os.path.normcase(real) != os.path.normcase(repo_dir.parent.resolve() / repo_dir.name)
    inside = any(os.path.normcase(parent) in roots for parent in real.parents)
    if is_link or not inside or not real.name.startswith("models--"):
        raise ValueError(
            f"{repo_dir} {'is a link to another folder' if is_link else 'is not a folder of one model'}, so the app does "
            "not delete it. Delete it in your file manager."
        )
    return real


def hub_cache_kwargs(repo_id: str, filename: str | None = None) -> dict[str, str]:
    """``cache_dir`` for a huggingface_hub or diffusers call by repo id; empty when the main cache is the one.

    With ``filename``, a folder that has that file wins (two folders can hold different sizes of one GGUF repo).
    """
    main = _hf_hub_cache_root()
    if filename:
        name = f"models--{repo_id.replace('/', '--')}"
        for root in [main, *extra_hub_roots()]:
            try:
                found = any(path.is_file() for path in (root / name / "snapshots").glob(f"*/{filename}"))
            except (OSError, ValueError):
                continue
            if found:
                return {} if root == main else {"cache_dir": str(root)}
    root = _hf_repo_cache_dir(repo_id).parent
    return {} if root == main else {"cache_dir": str(root)}


def _hf_repo_downloaded_bytes(repo_id: str, allow_patterns: list[str] | None = None) -> int:
    """Bytes of ``repo_id`` in the cache.

    With ``allow_patterns`` (a download that fetches only some files), count
    just the snapshot files those patterns select plus in-progress blobs, so a
    repo that also holds other quants does not show more than its own total.
    """
    from backend_service.helpers.discovery import _path_size_bytes

    cache_dir = _hf_repo_cache_dir(repo_id)
    if allow_patterns:
        from backend_service.helpers.huggingface import _kept_hub_files

        return _matching_cache_bytes(cache_dir, allow_patterns, _kept_hub_files(repo_id))
    try:
        if not cache_dir.exists():
            return 0
    except OSError:
        return 0
    try:
        every, live = _incomplete_sizes(cache_dir)
        return max(0, _path_size_bytes(cache_dir) - every + live)
    except OSError:
        return 0


def _incomplete_sizes(
    cache_dir: Path, files: Iterable[dict[str, Any]] = (), allow_patterns: list[str] | None = None,
) -> tuple[int, int]:
    """(all ``.incomplete`` bytes, bytes of the largest ``.incomplete`` part per blob).

    A download that was stopped and restarted leaves older partial files for the same blob next to the new
    one; only the largest is the live copy, so the progress bar must not add the stale ones.

    ``files`` is the repo's list on the Hub. The parts of a file in it that ``allow_patterns`` leave out are not live:
    an earlier download began it, this one does not go on with it. A part that the list does not name counts, because
    a download of a pinned version can have files that the list, which is of the newest one, does not.
    """
    every = 0
    largest: dict[str, int] = {}
    try:
        for blob in (cache_dir / "blobs").glob("*.incomplete"):
            try:
                size = blob.stat().st_size
            except OSError:
                continue
            key = blob.name.split(".", 1)[0]
            if os.path.lexists(cache_dir / "blobs" / key):
                # The blob finished (or links to the shared store): this partial is a dead leftover.
                continue
            every += size
            largest[key] = max(largest.get(key, 0), size)
    except OSError:
        pass
    if allow_patterns and largest:
        names: dict[str, list[str]] = {}
        for entry in files:
            if entry.get("blob") in largest:
                names.setdefault(entry["blob"], []).append(entry["path"])
        for key, paths in names.items():
            if not any(fnmatch.fnmatch(path, pattern) for path in paths for pattern in allow_patterns):
                del largest[key]
    return every, sum(largest.values())


def holds_its_own(repo_dir: Path, folder: Path) -> bool:
    """Whether ``folder`` really lies in ``repo_dir``: a link in it may lead to files that are not the repo's."""
    return folder.resolve().is_relative_to(repo_dir.resolve())


PARTIAL_QUIET_SECONDS = 60.0


def prune_stale_partials(cache_dir: Path) -> int:
    """Delete ``.incomplete`` files nothing can resume; return the bytes freed.

    Call it only while no download of this repo runs. A partial whose blob already finished is dead; of
    several partials for one blob only the largest is kept, because the resuming download takes the largest
    (FU-275). A partial written to in the last minute is left alone: another download may still hold it
    open, and POSIX lets an open file be unlinked (FU-495).
    """
    if not holds_its_own(cache_dir, cache_dir / "blobs"):
        return 0
    groups: dict[str, list[tuple[int, Path]]] = {}
    cutoff = time.time() - PARTIAL_QUIET_SECONDS
    try:
        for blob in (cache_dir / "blobs").glob("*.incomplete"):
            try:
                info = blob.stat()
            except OSError:
                continue
            groups.setdefault(blob.name.split(".", 1)[0], []).append((info.st_size, blob, info.st_mtime))
    except OSError:
        return 0
    freed = 0
    for key, parts in groups.items():
        parts.sort(key=lambda item: item[0], reverse=True)
        doomed = parts if os.path.lexists(cache_dir / "blobs" / key) else parts[1:]
        for size, path, mtime in doomed:
            if mtime > cutoff:
                continue
            try:
                path.unlink()
                freed += size
            except OSError:
                continue
    return freed


def _matching_cache_bytes(cache_dir: Path, allow_patterns: list[str], files: Iterable[dict[str, Any]] = ()) -> int:
    seen: set[str] = set()
    total = 0
    snapshots = cache_dir / "snapshots"
    try:
        for entry in snapshots.rglob("*"):
            relative = entry.relative_to(snapshots).as_posix().split("/", 1)
            name = relative[1] if len(relative) > 1 else relative[0]
            if not any(fnmatch.fnmatch(name, pattern) for pattern in allow_patterns):
                continue
            try:
                real = entry.resolve()
                if not real.is_file() or str(real) in seen:
                    continue
                seen.add(str(real))
                total += real.stat().st_size
            except OSError:
                continue
    except OSError:
        return total
    return total + _incomplete_sizes(cache_dir, files, allow_patterns)[1]


def _hf_repo_snapshot_dir(repo_id: str) -> Path | None:
    cache_dir = _hf_repo_cache_dir(repo_id)
    snapshots_dir = cache_dir / "snapshots"
    ref_path = cache_dir / "refs" / "main"
    try:
        if ref_path.exists():
            revision = ref_path.read_text(encoding="utf-8").strip()
            if revision:
                candidate = snapshots_dir / revision
                if candidate.exists():
                    return candidate
    except OSError:
        pass

    try:
        snapshots = sorted(
            [candidate for candidate in snapshots_dir.iterdir() if candidate.is_dir()],
            key=lambda candidate: candidate.stat().st_mtime,
            reverse=True,
        )
    except OSError:
        return None
    return snapshots[0] if snapshots else None
