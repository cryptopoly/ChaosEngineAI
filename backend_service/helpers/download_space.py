"""Whether what a download still has to fetch fits on the disk that gets it: chat, pictures, clips, music and voices."""

from __future__ import annotations

import fnmatch
import shutil
from pathlib import Path

from backend_service.helpers.hub_selection import SelectionError, present_files

GIB = 1024 ** 3
SPARE_BYTES = GIB


def _missing_bytes(repo: str, patterns: list[str] | None) -> int | None:
    """Size of the files ``patterns`` pick (all without) that are not here yet; None without a file list."""
    from backend_service.helpers.hf_cache_paths import _hf_repo_cache_dir, _incomplete_sizes
    from backend_service.helpers.huggingface import _hub_repo_files

    try:
        files = _hub_repo_files(repo).get("allFiles")
    except RuntimeError:  # gated, or gone: the download itself says so
        files = None
    if not files:
        return None
    cache_dir = _hf_repo_cache_dir(repo)
    present = present_files(cache_dir)
    wanted = sum(
        int(entry.get("sizeBytes") or 0) for entry in files
        if entry["path"] not in present
        and (patterns is None or any(fnmatch.fnmatch(entry["path"], pattern) for pattern in patterns))
    )
    return max(0, wanted - _incomplete_sizes(cache_dir)[1])


def bytes_to_fetch(repo: str, patterns: list[str] | None, total_gb: float | None) -> int:
    """What this download adds to the disk, with the files it brings from other repos. ``total_gb`` (GiB, the size of
    the progress bar) stands in when the file list cannot be read."""
    from backend_service.helpers.companions import companion_downloads
    from backend_service.helpers.huggingface import _hf_repo_downloaded_bytes

    companions = companion_downloads(repo)
    own = _missing_bytes(repo, patterns)
    if own is None:
        here = sum(_hf_repo_downloaded_bytes(name, wanted) for name, wanted in [(repo, patterns), *companions])
        return max(0, int((total_gb or 0) * GIB) - here)
    return own + sum(_missing_bytes(name, wanted) or 0 for name, wanted in companions)


def free_space(repo: str) -> tuple[int | None, Path]:
    """Free bytes on the disk that ``repo`` is downloaded to (None when it cannot be read), and the folder there."""
    from backend_service.helpers.hf_cache_paths import _hf_repo_cache_dir

    folder = _hf_repo_cache_dir(repo)
    while not folder.exists() and folder != folder.parent:
        folder = folder.parent
    try:
        return shutil.disk_usage(folder).free, folder
    except OSError:
        return None, folder


def check(repo: str, needed: int) -> None:
    """Refuse (``SelectionError``) ``needed`` bytes that the disk of ``repo``'s folder cannot hold."""
    free, folder = free_space(repo)
    if free is not None and needed > 0 and needed + SPARE_BYTES > free:
        raise SelectionError(
            f"Not enough free disk space: this download needs {max(needed / GIB, 0.1):.1f} GB and {free / GIB:.1f} GB is "
            f"free on the disk that holds {folder}. The app always leaves 1 GB free."
        )


def check_download(repo: str, patterns: list[str] | None, total_gb: float | None) -> None:
    """The check every model download passes once its size is known."""
    try:
        check(repo, bytes_to_fetch(repo, patterns, total_gb))
    except SelectionError:
        # The download leaves out weight files that no index uses (38 GB on LTX-2.3 distilled): count without them.
        try:
            from backend_service.helpers.shard_index import pruned_allow_patterns

            pruned = pruned_allow_patterns(repo, patterns)
        except Exception:  # noqa: BLE001 - as the download itself: the patterns stay as they are
            pruned = None
        if pruned is None:
            raise
        check(repo, bytes_to_fetch(repo, pruned[0], total_gb))
