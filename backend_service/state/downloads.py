"""Hugging Face download lifecycle for ``ChaosEngineState``.

Six helpers + one inner thread worker lifted out of
``state/__init__.py`` covering the full download flow:

* ``start_download`` — preflight repo size, install a tracking entry
  in ``state._downloads``, and spawn a background thread that runs
  ``snapshot_download`` while a sibling progress thread polls the
  filesystem to update bytes-downloaded → progress percent.
* ``download_status`` — list current download entries (UI poll).
* ``cancel_download`` — flip the cancel flag, terminate the live
  process, refresh the byte count, mark the entry ``cancelled``.
* ``delete_download`` — cancel + unload from runtimes + ``rmtree``
  the repo cache dir + clear bookkeeping.
* ``delete_model_file`` — the same for one model's file of a repo
  that holds the files of several; the others stay.
* ``loaded_model_matches_repo_cache`` — predicate used by
  ``unload_repo_from_runtimes`` to decide whether the active or warm
  model should be evicted before deleting the cache.
* ``unload_repo_from_runtimes`` — purge the repo from the LLM
  runtime, image runtime, video runtime, and the warm engine pool.

All take the ``ChaosEngineState`` instance as the first argument so
the class methods stay 1-3 line wrappers. The ``_download_worker``
inner thread is closed over ``(state, repo, allow_patterns,
download_token, validation_error_fn)`` instead of ``self``.

Extracted as part of the v0.8.0 Phase 1a-10 refactor.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from contextlib import nullcontext, suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from fastapi import HTTPException

from backend_service.helpers import download_retry, download_space, hub_selection, model_move
from backend_service.helpers.formatting import _bytes_to_gb
from backend_service.helpers.hf_cache_paths import _hf_hub_cache_root, extra_hub_roots, removable_repo_dir
from backend_service.helpers.huggingface import (
    _HF_REPO_PATTERN,
    _hf_repo_cache_dir,
    _known_repo_size_gb,
)
from backend_service.helpers.images import (
    _friendly_image_download_error,
    _image_download_validation_error,
    _image_repo_allow_patterns,
)
from backend_service.helpers.image_validation import _nunchaku_variant_for_pack
from backend_service.helpers.video import (
    _video_download_validation_error,
    _video_repo_allow_patterns,
)
from backend_service.helpers.music import (
    music_download_validation_error,
    music_repo_allow_patterns,
    music_repo_revision,
)
from backend_service.helpers.stop_on_cancel import KILL_AFTER_S, stop_process
from backend_service.hf_resume_script import CONNECTION_LOST_EXIT
from backend_service.state._helpers import _read_text_tail, _spawn_snapshot_download


if TYPE_CHECKING:
    from backend_service.state import ChaosEngineState


def _counted_companions(repo: str) -> list[tuple[str, list[str]]]:
    """The companion repos the progress bar counts: a music row's, and a text row's pinned drafter.

    An image or video row that pins its files sizes the bar with the catalog's download size instead,
    so its companions are left out here.
    """
    from backend_service.helpers.companions import companion_downloads

    if _video_repo_allow_patterns(repo) or _image_repo_allow_patterns(repo):
        return []
    return companion_downloads(repo)


def _companion_downloaded_bytes(repo: str) -> int:
    from backend_service.helpers.huggingface import _hf_repo_downloaded_bytes

    return sum(_hf_repo_downloaded_bytes(c_repo, c_patterns) for c_repo, c_patterns in _counted_companions(repo))


def report_end(state: ChaosEngineState, record: dict[str, Any]) -> None:
    """A download that is done or failed, for the activity feed: a long one ends while the person is on another page."""
    name = " · ".join(str(part) for part in (record["repo"], record.get("label")) if part)
    if record["state"] == "completed":
        state.add_activity("Download finished", name, title_key="activity.download.finished")
    else:
        state.add_activity("Download failed", f"{name}: {record['error']}", title_key="activity.download.failed")


def start_download(
    state: ChaosEngineState,
    repo: str,
    allow_patterns: list[str] | None = None,
    validation_error_fn: Callable[[str], str | None] | None = None,
    model_file: str | None = None,
) -> dict[str, Any]:
    """Start (or resume) a repo download. ``model_file`` names one quant of a GGUF repo by its first part: only
    its parts, one projector and the matching drafters are fetched (``hub_selection``)."""
    if not _HF_REPO_PATTERN.match(repo):
        raise HTTPException(
            status_code=400,
            detail="Invalid repo format. Expected 'owner/model-name'.",
        )
    # D-76: weights of a territory-limited model download only after the user's confirmation, whichever route asks.
    from backend_service import licence_gate

    try:
        licence_gate.require_repo(repo)
    except licence_gate.LicenceGateError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from None
    # The repo is taken before the slow Hub lookup, so a second request meanwhile starts no second download (BC-08).
    download_token = uuid.uuid4().hex
    with state._lock:
        previous = state._downloads.get(repo)
        if previous is not None and previous.get("state") == "downloading":
            if model_file and previous.get("file") != model_file:
                raise HTTPException(
                    status_code=409,
                    detail="Another download from this repository is running. Pause it before picking a different file.",
                )
            return previous
        moving = model_move.blocks_downloads()
        if moving:
            raise HTTPException(status_code=409, detail=moving)
        state._downloads[repo] = {
            "repo": repo,
            "progress": 0.0,
            "downloadedGb": 0.0,
            "totalGb": None,
            **(previous or {}),
            # Of a paused or failed download, what it said; a finished one is a model by now, so look again.
            "hadModel": previous.get("hadModel") if previous and previous.get("state") != "completed" else None,
            "state": "downloading",
            "error": None,
            **({"file": model_file} if model_file else {}),
        }
        state._download_cancel[repo] = False
        state._download_tokens[repo] = download_token
    try:
        return _start_reserved(state, repo, download_token, allow_patterns, validation_error_fn, model_file)
    except BaseException:
        with state._lock:
            if state._download_tokens.get(repo) == download_token:
                state._download_tokens.pop(repo, None)
                state._download_cancel.pop(repo, None)
                if previous is None:
                    state._downloads.pop(repo, None)
                else:
                    state._downloads[repo] = previous
        raise


def _start_reserved(
    state: ChaosEngineState,
    repo: str,
    download_token: str,
    allow_patterns: list[str] | None,
    validation_error_fn: Callable[[str], str | None] | None,
    model_file: str | None,
) -> dict[str, Any]:
    """Size the download and start its worker. ``download_token`` holds the repo; a pause, a delete or a newer
    start meanwhile takes it back, and then nothing starts."""
    from backend_service.helpers.huggingface import (
        _friendly_hf_download_error,
        _hf_repo_downloaded_bytes,
        _hf_repo_preflight_size_gb,
        _hub_repo_files,
    )
    from backend_service.helpers.companions import companion_downloads
    from backend_service.helpers.text_gguf import matched_size_bytes, text_repo_allow_patterns

    def _stopped() -> bool:
        with state._lock:
            return state._download_cancel.get(repo, False) or state._download_tokens.get(repo) != download_token

    def _stopped_record() -> dict[str, Any]:
        """The record after a pause, a delete or a newer start took this download's place."""
        with state._lock:
            if state._download_tokens.get(repo) == download_token:
                state._download_tokens.pop(repo, None)
                state._download_cancel.pop(repo, None)
            return state._downloads.get(repo) or {
                "repo": repo, "state": "cancelled", "progress": 0.0, "downloadedGb": downloaded_gb,
                "totalGb": total_gb, "error": None,
            }

    # A video or image row that pins its files (LTX-2.5: 71 GB of a 162 GB repo, FLUX.2 Dev: 112.8 of 177.6 GB)
    # sizes the bar with the catalog's download size, never the cached Hub total of the whole repo. Catalog GB
    # are decimal, the bar counts GiB.
    pinned_catalog_gb: float | None = None
    nunchaku_variant = None if allow_patterns else _nunchaku_variant_for_pack(repo)
    if nunchaku_variant is not None or (
        not allow_patterns and (_video_repo_allow_patterns(repo) or _image_repo_allow_patterns(repo))
    ):
        # A Nunchaku pack's catalog size covers the pack and the base-repo parts it brings as a companion.
        catalog_gb = (
            nunchaku_variant.get("sizeGb") if nunchaku_variant is not None
            else _known_repo_size_gb(repo, catalog_only=True)
        )
        if isinstance(catalog_gb, (int, float)) and catalog_gb > 0:
            pinned_catalog_gb = round(float(catalog_gb) * 1e9 / 1024 ** 3, 2)

    total_gb = pinned_catalog_gb or _known_repo_size_gb(repo)
    # Nothing downloads this repo now: drop partials no download can resume (FU-275), so the bar and the disk
    # carry only the one partial per file that the next run continues from.
    from backend_service.helpers.hf_cache_paths import _hf_repo_cache_dir, prune_stale_partials

    for stale_repo in [repo, *(c_repo for c_repo, _ in _counted_companions(repo))]:
        prune_stale_partials(_hf_repo_cache_dir(stale_repo))
    downloaded_gb = _bytes_to_gb(_hf_repo_downloaded_bytes(repo))
    # Where it writes. A copy that turns up in another model folder meanwhile (a drive that is connected later) is not
    # this download's, and nor is a model that was complete here before: deleting the download leaves both.
    folder = str(_hf_repo_cache_dir(repo))
    had = _had_before(Path(folder))
    pick = hub_selection.read_note(Path(folder))
    if model_file and pick and pick["file"] != model_file and (
        hub_selection.finished_in_newer(Path(folder), pick, had["hadVersions"] if had["hadModel"] else [])
    ):  # the size that was picked before is a model by now, which this download finds here
        hub_selection.forget_before(Path(folder))
        had = _had_before(Path(folder))

    def _failed(friendly_error: str) -> dict[str, Any]:
        failed_status = {
            "repo": repo,
            "state": "failed",
            "progress": 0.0,
            "downloadedGb": downloaded_gb,
            "totalGb": total_gb,
            "error": friendly_error,
            "folder": folder,
            **had,
            **({"file": model_file} if model_file else {}),
        }
        with state._lock:
            if _stopped():
                return _stopped_record()
            state._downloads[repo] = failed_status
            state._download_cancel.pop(repo, None)
            state._download_processes.pop(repo, None)
            state._download_tokens.pop(repo, None)
        state.add_log("library", "error", f"Download preflight failed for {repo}: {friendly_error}")
        report_end(state, failed_status)
        return failed_status

    try:
        preflight_total_gb = _hf_repo_preflight_size_gb(repo)
    except Exception as exc:
        return _failed(_friendly_image_download_error(repo, _friendly_hf_download_error(repo, str(exc))))
    # A text GGUF repo downloads one quant, never all of them: the picked one, the saved pick, or a default.
    selection: dict[str, Any] | None = None
    if model_file or not (
        allow_patterns
        or _video_repo_allow_patterns(repo)
        or _image_repo_allow_patterns(repo)
        or music_repo_allow_patterns(repo)
    ):
        try:
            selection = hub_selection.plan(repo, model_file)
            if selection is not None:
                allow_patterns = hub_selection.patterns_for(selection)
        except hub_selection.SelectionError as exc:
            return _failed(str(exc))
        except RuntimeError as exc:
            return _failed(_friendly_hf_download_error(repo, str(exc)))
    if isinstance(preflight_total_gb, (int, float)) and preflight_total_gb > 0:
        total_gb = float(preflight_total_gb)
    # A pinned text GGUF fetches one quant, not the whole repo — size the
    # progress bar against what will actually land on disk.
    text_patterns = None if allow_patterns else text_repo_allow_patterns(repo)
    if text_patterns:
        listing = _hub_repo_files(repo)
        hub_files = listing.get("files") or []
        # Re-derive with the file list so spec-dec sidecars are included.
        text_patterns = text_repo_allow_patterns(repo, hub_files) or text_patterns
        # ``files`` is the top level only; a pin may name a file in a folder.
        pinned_bytes = matched_size_bytes(listing.get("allFiles") or hub_files, text_patterns)
        if pinned_bytes > 0:
            total_gb = _bytes_to_gb(pinned_bytes)
    # A music or sound row fetches only its listed files, not the whole repo (the Stable Audio repo is
    # 6 GB, the files it needs about 1.6 GB, so the bar sat near 26 % when the download was done).
    music_patterns = None if allow_patterns else music_repo_allow_patterns(repo)
    if music_patterns:
        from backend_service.helpers.text_gguf import matched_size_bytes

        # The patterns name folders (``dit/*``), so sum the recursive listing: the top-level one holds only
        # LICENSE and README, which made the ACE Music total read 0.0 GB and the bar jump to 99 %.
        listing = _hub_repo_files(repo)
        music_bytes = matched_size_bytes(listing.get("allFiles") or listing.get("files") or [], music_patterns)
        if music_bytes > 0:
            total_gb = _bytes_to_gb(music_bytes)
        elif any("/" in pattern for pattern in music_patterns):
            # The listing could not be read: the row's own size beats the whole-repo total of other precisions.
            catalog_gb = _known_repo_size_gb(repo, catalog_only=True)
            total_gb = round(float(catalog_gb) * 1e9 / 1024 ** 3, 2) if catalog_gb else None
    # A caller that names its files (GPU dictation rows skip the .nemo archive and pictures) sizes the bar with
    # those files, not the whole repo.
    if selection is not None:
        total_gb, pinned_catalog_gb = _bytes_to_gb(selection["bytes"]), None
    elif allow_patterns and not pinned_catalog_gb:
        try:
            listing = _hub_repo_files(repo)
            named_bytes = matched_size_bytes(listing.get("allFiles") or listing.get("files") or [], allow_patterns)
        except Exception:
            named_bytes = 0
        if named_bytes > 0:
            total_gb = _bytes_to_gb(named_bytes)

    # The files this download fetches: progress counts only those, not other
    # quants of the repo that an earlier download left in the cache.
    scope_patterns = (
        allow_patterns
        or _video_repo_allow_patterns(repo)
        or _image_repo_allow_patterns(repo)
        or music_repo_allow_patterns(repo)
        or text_patterns
    )
    # The preflight counts every file of the repo; a pinned row keeps the catalog size (above). The Hub file
    # preview lists only the top level, so it cannot be summed against the patterns the way text and music rows are.
    if pinned_catalog_gb:
        total_gb = pinned_catalog_gb
    # Companion repos (Stable Audio's T5 text encoder, a GGUF's pinned DFlash drafter) are fetched after the
    # model itself, so the bar counts them too: otherwise it read "16.52 of 16.52 GB" with 1.9 GB still to come.
    companion_total_bytes = 0
    for companion_repo, companion_patterns in [] if nunchaku_variant is not None else _counted_companions(repo):
        try:
            companion_total_bytes += matched_size_bytes(_hub_repo_files(companion_repo).get("files") or [], companion_patterns)
        except Exception:
            companion_total_bytes = 0
            break
    if companion_total_bytes > 0 and isinstance(total_gb, (int, float)) and total_gb > 0:
        total_gb = float(total_gb) + _bytes_to_gb(companion_total_bytes)

    try:
        download_space.check_download(repo, scope_patterns, total_gb)
    except hub_selection.SelectionError as exc:
        return _failed(str(exc))

    def _scoped_downloaded_bytes() -> int:
        return _hf_repo_downloaded_bytes(repo, scope_patterns) + _companion_downloaded_bytes(repo)

    downloaded_gb = _bytes_to_gb(_scoped_downloaded_bytes())
    initial_progress = 0.0
    if isinstance(total_gb, (int, float)) and total_gb > 0 and downloaded_gb > 0:
        initial_progress = min(0.99, downloaded_gb / float(total_gb))
    elif downloaded_gb > 0:
        initial_progress = 0.01
    record = {
        "repo": repo,
        "state": "downloading",
        "progress": initial_progress,
        "downloadedGb": downloaded_gb,
        "totalGb": total_gb,
        "error": None,
        "folder": folder,
        **had,
        **({"file": selection["file"], "label": selection["label"]} if selection is not None else {}),
    }
    with state._lock:
        if _stopped():
            return _stopped_record()
        try:
            if selection is not None:
                hub_selection.write(repo, selection)
            hub_selection.write_before(Path(folder), had)  # a restart forgets the record
        except OSError as exc:
            return _failed(f"The app cannot write to {folder}: {exc.strerror or exc}")
        state._downloads[repo] = record
    state.add_log(
        "library",
        "info",
        f"{'Resuming' if downloaded_gb > 0 else 'Starting'} download: {repo}",
    )

    def _download_worker():
        stop_progress = threading.Event()
        process: subprocess.Popen[str] | None = None
        process_log_path: str | None = None
        noted = hub_selection.read_before(Path(folder)) is not None

        def _progress_worker() -> None:
            previous_bytes = 0
            while not stop_progress.wait(1.0):
                downloaded_bytes = _scoped_downloaded_bytes()
                arriving, previous_bytes = downloaded_bytes > previous_bytes, downloaded_bytes
                downloaded_gb_local = _bytes_to_gb(downloaded_bytes)
                with state._lock:
                    current = state._downloads.get(repo)
                    if (
                        current is None
                        or current.get("state") != "downloading"
                        or state._download_tokens.get(repo) != download_token
                    ):
                        return
                    current["downloadedGb"] = downloaded_gb_local
                    if arriving:
                        current.pop("retrying", None)
                    total = current.get("totalGb")
                    if isinstance(total, (int, float)) and total > 0:
                        current["progress"] = min(0.99, downloaded_gb_local / float(total))
                    elif downloaded_gb_local > 0:
                        current["progress"] = max(float(current.get("progress") or 0.0), 0.01)

        def _fetch(fetch_repo: str, patterns: list[str] | None, revision: str | None = None) -> int | None:
            """Fetch one repo and try again while the connection is lost. Its exit code, or None once stopped."""
            nonlocal process
            tries = download_retry.Tries()
            while True:
                if _stopped():
                    return None
                # A log of its own for each try: its end is the reason the row shows.
                with open(process_log_path, "w", encoding="utf-8", errors="replace") as process_log:
                    process = _spawn_snapshot_download(
                        fetch_repo, env, process_log, allow_patterns=patterns, revision=revision,
                    )
                    with state._lock:
                        if state._download_tokens.get(repo) == download_token:
                            state._download_processes[repo] = process
                    while process.poll() is None and not _stopped():
                        _note_before()
                        time.sleep(0.5)
                if process.poll() == 0 and fetch_repo == repo:
                    _is_whole()
                else:
                    _note_before()
                if _stopped():
                    stop_process(process, wait_s=KILL_AFTER_S)
                    return None
                if process.returncode != CONNECTION_LOST_EXIT:
                    return process.returncode
                with state._lock:
                    current = state._downloads.get(repo)
                    if current is not None and state._download_tokens.get(repo) == download_token:
                        current["retrying"] = True
                state.add_log("library", "warning", f"Connection lost while downloading {fetch_repo}; trying again.")
                if not tries.wait(_hf_repo_downloaded_bytes(fetch_repo, patterns), _stopped):
                    return None if _stopped() else CONNECTION_LOST_EXIT

        def _note_before() -> None:
            """For a first download, as soon as its folder is there."""
            nonlocal noted
            with state._lock, suppress(OSError):
                if not noted and state._download_tokens.get(repo) == download_token:
                    noted = hub_selection.write_before(Path(folder), had)

        def _is_whole() -> None:
            """The model itself is here: what was before it matters no more."""
            nonlocal noted
            with state._lock, suppress(OSError):
                if state._download_tokens.get(repo) == download_token:
                    noted = True
                    hub_selection.forget_before(Path(folder))
                    state._downloads.get(repo, {})["modelWhole"] = True  # what may come now are files of other repos

        def _mark_paused() -> None:
            downloaded_gb_local = _bytes_to_gb(_scoped_downloaded_bytes())
            with state._lock:
                current = state._downloads.get(repo)
                if current is None or state._download_tokens.get(repo) != download_token:
                    return
                current["state"] = "cancelled"
                current["error"] = None
                current.pop("retrying", None)
                current["downloadedGb"] = downloaded_gb_local
                total = current.get("totalGb")
                if isinstance(total, (int, float)) and total > 0:
                    current["progress"] = min(0.99, downloaded_gb_local / float(total))
                elif downloaded_gb_local > 0:
                    current["progress"] = max(float(current.get("progress") or 0.0), 0.01)

        monitor = threading.Thread(target=_progress_worker, daemon=True)
        monitor.start()
        try:
            with state._lock:
                if state._download_tokens.get(repo) != download_token:
                    return
            env = os.environ.copy()
            env.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
            env.setdefault("PYTHONUNBUFFERED", "1")
            # Force the standard Hub download path for app-managed downloads.
            # Xet-backed transfers can keep most activity outside the per-repo
            # cache tree we use for progress tracking, which makes large repos
            # look permanently stuck at 0-1% in the UI.
            env["HF_HUB_DISABLE_XET"] = "1"
            env["CHAOSENGINE_DOWNLOAD_OF"] = repo
            temp_log = tempfile.NamedTemporaryFile(
                prefix="chaosengine-download-",
                suffix=".log",
                delete=False,
            )
            process_log_path = temp_log.name
            temp_log.close()
            # Diffusers repos (image + video) get a component-folder
            # allowlist so we skip legacy single-file checkpoints the
            # pipelines never load; pinned text GGUFs fetch one quant.
            # Each helper returns None for repos outside its catalog,
            # so only one ever applies.
            effective_allow_patterns = allow_patterns or (
                _video_repo_allow_patterns(repo)
                or _image_repo_allow_patterns(repo)
                or music_repo_allow_patterns(repo)
                or text_patterns
            )
            # Leave out stale shard sets no index file uses (38 GB on
            # LTX-2.3 distilled). Any failure keeps the patterns as they are.
            try:
                from backend_service.helpers.shard_index import pruned_allow_patterns

                pruned = pruned_allow_patterns(repo, effective_allow_patterns)
            except Exception:
                pruned = None
            if pruned is not None:
                effective_allow_patterns, kept_bytes, skipped_bytes = pruned
                with state._lock:
                    current = state._downloads.get(repo)
                    if current is not None and state._download_tokens.get(repo) == download_token:
                        current["totalGb"] = _bytes_to_gb(kept_bytes)
                state.add_log(
                    "library", "info",
                    f"Skipping {_bytes_to_gb(skipped_bytes):.1f} GB of weight shards no index uses in {repo}.",
                )
            # Music repos (third branch after image and video), the GPU dictation repos and text rows that set
            # ``revision`` are pinned to a revision.
            from backend_service.helpers.text_gguf import pinned_revision
            from backend_service.voice_runtime import stt_repo_revision

            returncode = _fetch(
                repo, effective_allow_patterns,
                music_repo_revision(repo) or stt_repo_revision(repo) or pinned_revision(repo),
            )
            if returncode is None:
                _mark_paused()
                return
            if returncode == CONNECTION_LOST_EXIT:
                raise RuntimeError(download_retry.LOST)
            if returncode != 0:
                raise RuntimeError(
                    _read_text_tail(process_log_path) or f"snapshot_download exited with status {returncode}"
                )

            # Files other repos publish for this model (the Nemotron 3.5 Bolt
            # DFlash drafter, Iris-3B's text encoder) ride along, so the first
            # launch works offline.
            for companion_repo, companion_patterns in companion_downloads(repo):
                state.add_log("library", "info", f"Fetching {companion_repo} for {repo}")
                returncode = _fetch(companion_repo, companion_patterns)
                if returncode is None:
                    # Paused with these files still to come: "completed" here would never fetch them (BC-21).
                    _mark_paused()
                    return
                if returncode != 0:
                    # The model itself is complete; a missing companion costs the speed-up
                    # or a download on first use.
                    state.add_log(
                        "library", "warning",
                        f"Could not fetch {companion_repo}: {_read_text_tail(process_log_path)}",
                    )

            # Image catalog validation first; fall through to video so
            # a successful video download isn't flagged for missing image
            # shape. Each validator returns None for repos outside its
            # catalog.
            video_validation_error = (
                validation_error_fn(repo)
                if validation_error_fn is not None
                else _video_download_validation_error(repo)
            )
            validation_error = (
                _image_download_validation_error(repo)
                or video_validation_error
                or music_download_validation_error(repo)
            )
            if validation_error:
                with state._lock:
                    if state._download_tokens.get(repo) != download_token:
                        return
                    state._downloads[repo]["state"] = "failed"
                    state._downloads[repo]["error"] = validation_error
                    state.add_log("library", "error", validation_error)
                    report_end(state, state._downloads[repo])
                return
            # A pinned ``*.gguf_file`` (FU-540) gets its ``.gguf`` link now, so the library lists it at once.
            if text_patterns or selection is not None:
                from backend_service.helpers.hf_cache_paths import _hf_repo_snapshot_dir
                from backend_service.helpers.text_gguf import ensure_gguf_aliases

                snapshot_dir = _hf_repo_snapshot_dir(repo)
                if snapshot_dir is not None:
                    ensure_gguf_aliases(snapshot_dir)
            downloaded_gb_local = _bytes_to_gb(_scoped_downloaded_bytes())
            with state._lock:
                if state._download_tokens.get(repo) != download_token:
                    return
                state._downloads[repo]["state"] = "completed"
                state._downloads[repo]["progress"] = 1.0
                state._downloads[repo].pop("retrying", None)
                state._downloads[repo]["downloadedGb"] = downloaded_gb_local
                if downloaded_gb_local > 0:
                    current_total = state._downloads[repo].get("totalGb")
                    if not isinstance(current_total, (int, float)) or current_total <= 0:
                        state._downloads[repo]["totalGb"] = downloaded_gb_local
                    else:
                        state._downloads[repo]["totalGb"] = max(
                            float(current_total), downloaded_gb_local
                        )
                state._library_cache = None
                state.add_log("library", "info", f"Download completed: {repo}")
                report_end(state, state._downloads[repo])
        except Exception as exc:
            with state._lock:
                if state._download_tokens.get(repo) != download_token:
                    return
                state._downloads[repo]["state"] = "failed"
                friendly_error = _friendly_image_download_error(
                    repo,
                    _friendly_hf_download_error(repo, str(exc)),
                )
                state._downloads[repo]["error"] = friendly_error
                state._downloads[repo].pop("retrying", None)
                state.add_log(
                    "library", "error", f"Download failed for {repo}: {friendly_error}"
                )
                report_end(state, state._downloads[repo])
        finally:
            stop_progress.set()
            monitor.join(timeout=1.0)
            with state._lock:
                if process is not None and state._download_processes.get(repo) is process:
                    state._download_processes.pop(repo, None)
                if (
                    state._download_tokens.get(repo) == download_token
                    and state._downloads.get(repo, {}).get("state") != "downloading"
                ):
                    state._download_tokens.pop(repo, None)
                    state._download_cancel.pop(repo, None)
            if process_log_path:
                try:
                    os.unlink(process_log_path)
                except OSError:
                    pass

    t = threading.Thread(target=_download_worker, daemon=True)
    t.start()
    return record


def _paused_before(repo_dir: Path) -> dict[str, Any] | None:
    """The record of a picked size that was not finished when the app last ended, from the note beside its files."""
    from backend_service.helpers.huggingface import _hf_repo_downloaded_bytes

    note = hub_selection.read_note(repo_dir)
    repo = repo_dir.name.removeprefix("models--").replace("--", "/", 1)
    if (
        note is None
        or not _HF_REPO_PATTERN.match(repo)
        or _hf_repo_cache_dir(repo) != repo_dir
        or not any((repo_dir / "blobs").glob("*.incomplete"))
        or not hub_selection.missing_files(repo_dir, note)
    ):
        return None
    downloaded_gb = _bytes_to_gb(_hf_repo_downloaded_bytes(repo, hub_selection.patterns_for(note)))
    size = note.get("bytes")
    total_gb = _bytes_to_gb(size) if isinstance(size, int) and size > 0 else None
    return {
        "repo": repo,
        "state": "cancelled",
        "progress": min(0.99, downloaded_gb / total_gb) if total_gb else 0.0,
        "downloadedGb": downloaded_gb,
        "totalGb": total_gb,
        "error": None,
        "folder": str(repo_dir),
        "file": note["file"],
        **(_said_before(hub_selection.read_before(repo_dir)) or {}),
        **({"label": note["label"]} if isinstance(note.get("label"), str) else {}),
    }


def _read_paused(state: ChaosEngineState) -> None:
    """Once per run: a download that was paused, or cut off with the app, is listed again with its size and total."""
    if state._paused_downloads_read:
        return
    state._paused_downloads_read = True
    for root in dict.fromkeys([_hf_hub_cache_root(), *extra_hub_roots()]):
        for note in root.glob(f"models--*/{hub_selection.NOTE_NAME}"):
            try:
                record = _paused_before(note.parent)
            except OSError:
                continue
            if record is not None:
                with state._lock:
                    state._downloads.setdefault(record["repo"], record)


def download_status(state: ChaosEngineState) -> list[dict[str, Any]]:
    _read_paused(state)
    return list(state._downloads.values())


def loaded_model_matches_repo_cache(
    loaded: Any, repo: str, repo_cache_dir: Path
) -> bool:
    if loaded is None:
        return False
    if repo in {
        getattr(loaded, "ref", None),
        getattr(loaded, "runtimeTarget", None),
    }:
        return True
    path_value = getattr(loaded, "path", None)
    if not path_value:
        return False
    try:
        resolved = Path(str(path_value)).expanduser().resolve(strict=False)
    except (OSError, RuntimeError, TypeError, ValueError):
        return False
    try:
        return resolved == repo_cache_dir or resolved.is_relative_to(repo_cache_dir)
    except AttributeError:
        return False


def unload_repo_from_runtimes(
    state: ChaosEngineState, repo: str, repo_cache_dir: Path
) -> None:
    try:
        loaded = getattr(state.runtime, "loaded_model", None)
        if loaded_model_matches_repo_cache(loaded, repo, repo_cache_dir):
            state.runtime.unload_model()
    except Exception:
        pass

    try:
        state.image_runtime.unload(repo)
    except Exception:
        pass

    try:
        state.video_runtime.unload(repo)
    except Exception:
        pass

    # Music: stop the worker (it may hold the weights) and drop the checkpoints mirror of this repo.
    try:
        from backend_service.helpers.music import find_music_variant

        variant = find_music_variant(repo)
        if variant is not None:
            from backend_service import music_env, music_runtime

            try:
                music_runtime.unload()
            except music_runtime.MusicBusy:
                pass  # a running job keeps the weights it loaded; the mirror is dropped all the same
            music_env.remove_checkpoints(variant)
    except Exception:
        pass

    warm_pool = getattr(state.runtime, "_warm_pool", None)
    if not isinstance(warm_pool, dict):
        return
    pool_lock = getattr(state.runtime, "_pool_lock", None)
    pool_context = (
        pool_lock
        if hasattr(pool_lock, "__enter__") and hasattr(pool_lock, "__exit__")
        else nullcontext()
    )
    with pool_context:
        stale_keys = [
            key
            for key, (_engine, info) in warm_pool.items()
            if loaded_model_matches_repo_cache(info, repo, repo_cache_dir)
        ]
        for key in stale_keys:
            engine, _info = warm_pool.pop(key)
            try:
                engine.unload_model()
            except Exception:
                pass


def _ended_well(process: subprocess.Popen[str] | None) -> bool:
    """Whether the model is whole although its download was not seen to end: that is looked at twice a second."""
    return process is not None and process.poll() == 0


def cancel_download(state: ChaosEngineState, repo: str) -> dict[str, Any]:
    from backend_service.helpers.huggingface import _hf_repo_downloaded_bytes

    with state._lock:
        current = state._downloads.get(repo)
        if current is None:
            return {"repo": repo, "state": "not_found"}
        if current.get("state") == "completed":
            return current
        state._download_cancel[repo] = True
        process = state._download_processes.get(repo)

    stop_process(process, wait_s=KILL_AFTER_S)

    from backend_service.helpers.text_gguf import text_repo_allow_patterns

    note = hub_selection.read(repo)
    scope_patterns = (
        (hub_selection.patterns_for(note) if note else None)
        or _video_repo_allow_patterns(repo)
        or _image_repo_allow_patterns(repo)
        or music_repo_allow_patterns(repo)
        or text_repo_allow_patterns(repo)
    )
    downloaded_gb = _bytes_to_gb(_hf_repo_downloaded_bytes(repo, scope_patterns) + _companion_downloaded_bytes(repo))
    with state._lock:
        current = state._downloads.get(repo)
        if current is None:
            return {"repo": repo, "state": "not_found"}
        current["state"] = "cancelled"
        current["error"] = None
        current.pop("retrying", None)
        said, folder = _said_before(current), current.get("folder")
        if _ended_well(process):
            for word in said or ():
                current.pop(word, None)
        elif said and folder and not current.get("modelWhole"):  # its worker may not have come to it yet
            with suppress(OSError):
                hub_selection.write_before(Path(folder), said)
        current["downloadedGb"] = downloaded_gb
        total = current.get("totalGb")
        if isinstance(total, (int, float)) and total > 0:
            current["progress"] = min(0.99, downloaded_gb / float(total))
        elif downloaded_gb > 0:
            current["progress"] = max(float(current.get("progress") or 0.0), 0.01)
        state.add_log("library", "info", f"Download paused: {repo}")
        return current
    return {"repo": repo, "state": "not_found"}


def stop_downloads(state: ChaosEngineState) -> None:
    """The backend ends: end its download processes too, or they write on without anyone who can stop them (MS-09).
    It runs in a signal handler as well, so it waits for no lock."""
    for repo in list(state._download_tokens):
        state._download_cancel[repo] = True
    running = list(state._download_processes.values())
    voice = sys.modules.get("backend_service.voice_clone")
    if voice is not None:
        running += voice.stop_downloads()
    for process in running:
        if process.poll() is None:
            with suppress(OSError):
                process.terminate()
    for process in running:
        stop_process(process, wait_s=2.0, after_kill_s=1.0)


def _removable_dir(repo: str, path: str | Path | None = None) -> Path:
    """The folder of ``repo`` that may be deleted: the one the app loads it from, or the copy at ``path``."""
    try:
        found = removable_repo_dir(Path(path) if path else _hf_repo_cache_dir(repo))
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None
    if found.name.lower() != f"models--{repo.replace('/', '--')}".lower():
        raise HTTPException(status_code=409, detail=f"{path} is not a folder of {repo}, so the app does not delete it.")
    return found


def _is_complete(repo_dir: Path) -> bool:
    """Whether a complete model lies in ``repo_dir``, by the library's own check."""
    from backend_service.helpers.discovery import _detect_broken_library_item

    return repo_dir.is_dir() and not _detect_broken_library_item(repo_dir, "", "HF cache")[0]


def _said_before(kept: dict[str, Any] | None) -> dict[str, Any] | None:
    """What a record or a note says of the folder before its download began, None when it says nothing."""
    if not kept or not isinstance(kept.get("hadModel"), bool) or not isinstance(kept.get("hadVersions"), list):
        return None
    before = kept.get("hadRevision")
    return {
        "hadModel": kept["hadModel"], "hadRevision": before if isinstance(before, str) else None,
        "hadVersions": [name for name in kept["hadVersions"] if isinstance(name, str)],
    }


def _had_before(repo_dir: Path) -> dict[str, Any]:
    """Whether ``repo_dir`` held a complete model, which versions, and which of them was opened, before a download that
    begins now or goes on. What lies there half written can look complete, so what was noted then counts."""
    said = _said_before(hub_selection.read_before(repo_dir))
    if said:
        return said
    had = _is_complete(repo_dir) and not hub_selection.only_helpers(repo_dir)
    return {
        "hadModel": had, "hadRevision": hub_selection.revision(repo_dir) if had else None,
        "hadVersions": sorted(hub_selection.versions(repo_dir)),
    }


def _drop_unfinished(repo_dir: Path, had: dict[str, Any]) -> None:
    """Remove what a download that did not finish added to a complete model, and open the version from before it."""
    note = hub_selection.read_note(repo_dir)
    if hub_selection.put_back(repo_dir, had["hadRevision"], had["hadVersions"]):
        hub_selection.remove_partials(repo_dir)
        if note and hub_selection.missing_files(repo_dir, note):  # now, without the newer version
            (repo_dir / hub_selection.NOTE_NAME).unlink(missing_ok=True)
    elif not (note and hub_selection.missing_files(repo_dir, note) and hub_selection.discard_selection_files(repo_dir)):
        hub_selection.remove_partials(repo_dir)
    hub_selection.forget_before(repo_dir)


def _unfinished_copy(repo: str, complete: Path) -> Path | None:
    """Another copy of ``repo`` than ``complete`` in a model folder that is not complete, if there is one. A complete
    model over which a download began is none."""
    copies = [root / f"models--{repo.replace('/', '--')}" for root in [_hf_hub_cache_root(), *extra_hub_roots()]]
    return next((
        copy for copy in copies
        if copy.is_dir() and copy.resolve() != complete and not _is_complete(copy) and not _had_before(copy)["hadModel"]
    ), None)


def delete_download(
    state: ChaosEngineState, repo: str, path: str | None = None, *, keep_complete: bool = False,
) -> dict[str, Any]:
    """Delete what is here of ``repo`` and forget its download.

    A repo can lie in several model folders. ``path`` names the copy that goes; without it that is the folder an
    unfinished download writes to, else the one the app loads, so the complete one. ``keep_complete`` is for a button
    that ends a download and deletes no model (Cancel download, Delete download): a model that was complete before a
    download that did not finish stays as it was, and a copy that is not complete goes in its place.
    """
    if not _HF_REPO_PATTERN.match(repo):
        raise HTTPException(
            status_code=400,
            detail="Invalid repo format. Expected 'owner/model-name'.",
        )

    with state._lock:
        record = state._downloads.get(repo)
        # Not finished, with the folder it writes to and whether a complete model lay there before it.
        begun = None if record is None or record.get("state") == "completed" else dict(record)
    here = _hf_repo_cache_dir(repo)
    began_in = Path(begun.get("folder") or here) if begun else None
    if keep_complete and began_in is None:
        began_in = Path(path or here)  # it ended meanwhile, or the app did: only the files say whether it is finished
    repo_cache_dir = _removable_dir(repo, path or began_in)
    with state._lock:
        current = state._downloads.get(repo)
        process = state._download_processes.get(repo)
        if current is not None:
            state._download_cancel[repo] = True

    stop_process(process, wait_s=KILL_AFTER_S)

    said = None if _ended_well(process) else _said_before(begun)
    had = (said or _had_before(began_in)) if keep_complete and began_in else {}
    complete = began_in.resolve() if had.get("hadModel") else None  # before this download began to write into it
    unfinished = _unfinished_copy(repo, complete) if complete and not path else None
    if unfinished is not None:
        repo_cache_dir = _removable_dir(repo, unfinished)
    keep_complete = complete == repo_cache_dir
    in_use = repo_cache_dir == _hf_repo_cache_dir(repo).resolve()
    note = hub_selection.read_note(repo_cache_dir)
    with state._lock:
        removed_local_data = False
        try:
            if complete:
                _drop_unfinished(complete, had)
                removed_local_data = True
                keep_complete = keep_complete and bool(hub_selection.weights_in(complete))  # its model was deleted since
            # An unfinished pick beside a model that was already there: remove only what the pick added.
            only_pick = not keep_complete and bool(note and hub_selection.missing_files(repo_cache_dir, note)) and (
                hub_selection.discard_selection_files(repo_cache_dir)
            )
            # One that failed before it wrote anything (no connection, a full disk): nothing but its record goes.
            failed = str(current.get("file") or "") if current and current.get("state") == "failed" else ""
            only_record = keep_complete or bool(failed) and not only_pick and hub_selection.never_started(repo_cache_dir, failed)
            if only_record:
                hub_selection.forget_before(repo_cache_dir)
            elif only_pick:
                removed_local_data = True
            elif in_use:
                unload_repo_from_runtimes(state, repo, repo_cache_dir)
            if not (only_pick or only_record) and repo_cache_dir.exists():
                import shutil as _shutil

                _shutil.rmtree(repo_cache_dir)
                removed_local_data = True
        except OSError as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Failed to delete cached download for {repo}: {exc}",
            ) from exc

        removed_status = repo in state._downloads
        state._downloads.pop(repo, None)
        state._download_cancel.pop(repo, None)
        state._download_processes.pop(repo, None)
        state._download_tokens.pop(repo, None)
        state._library_cache = None

        if removed_local_data or removed_status:
            action = "download data" if removed_local_data else "download record"
            state.add_log("library", "info", f"Deleted {action}: {repo}")
            return {"repo": repo, "state": "deleted"}

        return {"repo": repo, "state": "not_found"}


def delete_model_file(state: ChaosEngineState, repo: str, model_file: str, *, keep_complete: bool = False) -> dict[str, Any]:
    """Delete one model of a repo that holds the files of several (FLUX 3 Klein, 8-bit and 4-bit): its file, its
    unfinished data and its download. The others stay, a running download of one too. With none left the repo goes.
    ``keep_complete`` as for ``delete_download``: a file that is here whole stays.
    Nothing is unloaded for it: such a file is read by a program that ends with each picture (stable-diffusion.cpp)."""

    def _own(record: dict[str, Any] | None) -> bool:
        # A download that names no file shows on every row of the repo, so it is this row's as well.
        return record is not None and record.get("file") in (None, model_file)

    repo_cache_dir = _removable_dir(repo)
    process = None
    with state._lock:
        current = state._downloads.get(repo)
        began_in = current.get("folder") if _own(current) and current.get("state") != "completed" else None
    if began_in and Path(began_in) != _hf_repo_cache_dir(repo):
        return delete_download(state, repo, keep_complete=keep_complete)  # it is in another folder than the models
    with state._lock:
        finished, unfinished = hub_selection.others_in(repo_cache_dir, model_file)
        unfinished = unfinished or bool(current and not _own(current) and current.get("state") != "completed")
        if _own(current) and (finished or unfinished):
            state._download_cancel[repo] = True
            process = state._download_processes.get(repo)
    if not (finished or unfinished):
        return delete_download(state, repo, keep_complete=keep_complete)
    if process is not None:
        stop_process(process, wait_s=KILL_AFTER_S)

    begun = current if _own(current) and current.get("state") != "completed" else None
    had = (_said_before(begun) or _had_before(repo_cache_dir)) if keep_complete and not unfinished else None
    stays = keep_complete and model_file in hub_selection.present_files(repo_cache_dir)
    with state._lock:
        try:
            if had and had["hadModel"]:
                _drop_unfinished(repo_cache_dir, had)
            elif not unfinished:
                hub_selection.forget_before(repo_cache_dir)
            removed = not stays and hub_selection.discard_model_file(repo, model_file, partials=not unfinished)
        except OSError as exc:
            raise HTTPException(status_code=500, detail=f"Failed to delete {model_file} of {repo}: {exc}") from exc
        own = _own(state._downloads.get(repo))
        if own:
            for held in (state._downloads, state._download_cancel, state._download_processes, state._download_tokens):
                held.pop(repo, None)
        state._library_cache = None
        if not (removed or own):
            return {"repo": repo, "state": "not_found"}
        state.add_log("library", "info", f"Deleted {model_file} of {repo}")
        return {"repo": repo, "state": "deleted"}
