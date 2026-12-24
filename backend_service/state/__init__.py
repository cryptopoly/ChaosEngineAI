from __future__ import annotations

import logging
import os
import subprocess
import threading
import time
from collections import deque
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING, Any, Callable

from starlette.responses import StreamingResponse

from backend_service.catalog import CATALOG
from backend_service.inference import RuntimeController
from backend_service.state import benchmarks as _benchmarks
from backend_service.state import documents as _docs
from backend_service.state import downloads as _downloads
from backend_service.state import generation as _generation
from backend_service.state import lifecycle as _lifecycle
from backend_service.state import metrics as _metrics
from backend_service.state import openai_compat as _openai
from backend_service.state.page_answer import PageAnswers
from backend_service.state import payloads as _payloads
from backend_service.state import sessions as _sessions
from backend_service.state.turns import give_message_ids as _give_message_ids
from backend_service.state import settings_state as _settings
from backend_service.state._helpers import (
    _CATALOG_REF_ALIASES,
    _build_history_with_reasoning,
    _build_sampler_overrides,
    _compose_chat_system_prompt,
    _spawn_snapshot_download,
)
from backend_service.state.logs import LogManager, _time_label
from backend_service.model_events import ModelEventLog

if TYPE_CHECKING:
    from backend_service.image_runtime import ImageRuntimeManager
    from backend_service.video_runtime import VideoRuntimeManager
from backend_service.models import (
    LoadModelRequest,
    ConvertModelRequest,
    UpdateSessionRequest,
    GenerateRequest,
    OpenAIChatCompletionRequest,
    OpenAIEmbeddingsRequest,
    BenchmarkRunRequest,
    UpdateSettingsRequest,
)
from backend_service.helpers.system import (
    _best_fit_recommendation,
)
from backend_service.helpers.discovery import (
    _discover_local_models,
)
from backend_service.helpers.hf_cache_paths import publish_model_directories
from backend_service.helpers.persistence import (
    _library_cache_fingerprint,
    _load_library_cache,
    _save_library_cache,
    is_busy,
)
from backend_service.helpers.hf_cache_paths import _hf_hub_cache_root, model_directory_root
from backend_service.model_resolution import (
    infer_hf_repo_from_local_path,
    looks_like_repo_id,
    names_a_location,
    path_names_repo,
)
from backend_service.helpers.formatting import (
    _context_label,
)

_routing_log = logging.getLogger(__name__)


def _folder_reachable(path: str) -> bool:
    """Whether a model folder can be opened now: not when it is missing, or on a drive that is unplugged."""
    try:
        with os.scandir(path):
            return True
    except OSError:
        return False


def _path_key(path: str) -> tuple[Path, ...]:
    """The request path as written (made absolute) and with its links followed."""
    try:
        written = Path(os.path.normpath(os.path.abspath(os.path.expanduser(path))))
        return (written, written.resolve())
    except (OSError, RuntimeError, ValueError):
        return ()


def _path_within(wanted: tuple[Path, ...], entry_path: str | None) -> bool:
    """True when the request path is the library entry's path or a file or folder inside it."""
    if not entry_path:
        return False
    root = Path(entry_path)
    return any(candidate == root or root in candidate.parents for candidate in wanted)


class ChaosEngineState:
    def __init__(
        self,
        *,
        system_snapshot_provider=None,
        library_provider=None,
        server_port: int | None = None,
        settings_path: Path | None = None,
        benchmarks_path: Path | None = None,
        chat_sessions_path: Path | None = None,
        library_cache_path: Path | None = None,
        background_capability_probe: bool = False,
    ) -> None:
        # Defer imports of module-level constants to avoid circular imports
        from backend_service.app import (
            _build_system_snapshot,
            _load_settings,
            _load_chat_sessions,
            _load_benchmark_runs,
            DEFAULT_PORT,
            SETTINGS_PATH,
            BENCHMARKS_PATH,
            CHAT_SESSIONS_PATH,
            LIBRARY_CACHE_PATH,
        )

        self._lock = RLock()
        self._system_snapshot_provider = system_snapshot_provider or _build_system_snapshot
        self._library_provider = library_provider
        self.server_port = server_port if server_port is not None else DEFAULT_PORT
        self._settings_path = settings_path if settings_path is not None else SETTINGS_PATH
        self._benchmarks_path = benchmarks_path if benchmarks_path is not None else BENCHMARKS_PATH
        self._library_cache_path = library_cache_path if library_cache_path is not None else LIBRARY_CACHE_PATH
        self.settings = _load_settings(self._settings_path)
        publish_model_directories(self.settings["modelDirectories"])
        self._library_cache: tuple[float, list[dict[str, Any]]] | None = None
        self._library_scan_started: bool = False
        self._library_scan_done: threading.Event = threading.Event()
        self._library_scan_generation: int = 0
        self._library_scan_threads: list[threading.Thread] = []
        self._library_fingerprint: dict[str, float] = {}
        if library_provider is None:
            cached_payload = _load_library_cache(self._library_cache_path)
            if cached_payload is not None:
                fingerprint = _library_cache_fingerprint(self.settings["modelDirectories"])
                stored_fingerprint = cached_payload.get("fingerprint") or {}
                self._library_fingerprint = {str(k): float(v) for k, v in stored_fingerprint.items()}
                items = cached_payload.get("items") or []
                self._library_cache = (float(cached_payload.get("scannedAt") or time.time()), items)
                if self._library_fingerprint == fingerprint:
                    self._library_scan_done.set()
        else:
            self._library_scan_done.set()
        self.runtime = RuntimeController(background_probe=background_capability_probe)
        self._image_runtime: "ImageRuntimeManager | None" = None
        self._video_runtime: "VideoRuntimeManager | None" = None
        self._chat_sessions_path = chat_sessions_path if chat_sessions_path is not None else CHAT_SESSIONS_PATH
        loaded_sessions = _load_chat_sessions(self._chat_sessions_path)
        _give_message_ids(loaded_sessions, just_read=True)
        self.chat_sessions = loaded_sessions
        if self._normalize_auto_generated_session_titles():
            self._persist_sessions()
        self.benchmark_runs = _load_benchmark_runs(self._benchmarks_path)
        self._log_manager = LogManager()
        # One event per step of a model's life, for the Server page's Activity view (D-88).
        self.model_events = ModelEventLog(Path(self._settings_path).parent / "logs" / "model-events.jsonl")
        self.runtime.events = self.model_events
        self.requests_served = 0
        self.active_requests = 0
        # What was asked of the last conversion and how it ended, for a window opened while it runs (MS-15).
        self.conversion_job: dict[str, Any] | None = None
        self._loading_state: dict[str, Any] | None = None
        self._downloads: dict[str, dict[str, Any]] = {}
        self._paused_downloads_read = False  # those of an earlier run, see ``downloads.download_status``
        self._download_cancel: dict[str, bool] = {}
        # Cancellation flags for in-flight chat generations, keyed by session id.
        # Set to True via request_cancel_chat(); the streaming loop in
        # generate_stream() checks this flag between events and breaks early.
        # Cleared at the start of each new generation so a stale flag from a
        # prior turn never aborts a fresh request.
        self._chat_cancel: dict[str, bool] = {}
        self._page_answers = PageAnswers()
        self._download_processes: dict[str, subprocess.Popen[str]] = {}
        self._download_tokens: dict[str, str] = {}
        self._bootstrap(in_background=background_capability_probe)

    @property
    def image_runtime(self) -> "ImageRuntimeManager":
        if self._image_runtime is None:
            with self._lock:
                if self._image_runtime is None:
                    from backend_service.image_runtime import ImageRuntimeManager
                    self._image_runtime = ImageRuntimeManager()
        return self._image_runtime

    @image_runtime.setter
    def image_runtime(self, value: "ImageRuntimeManager | None") -> None:
        self._image_runtime = value

    @property
    def video_runtime(self) -> "VideoRuntimeManager":
        if self._video_runtime is None:
            with self._lock:
                if self._video_runtime is None:
                    from backend_service.video_runtime import VideoRuntimeManager
                    self._video_runtime = VideoRuntimeManager()
        return self._video_runtime

    @video_runtime.setter
    def video_runtime(self, value: "VideoRuntimeManager | None") -> None:
        self._video_runtime = value

    def _launch_preferences(self) -> dict[str, Any]:
        return dict(self.settings["launchPreferences"])

    def _library(self, *, force: bool = False) -> list[dict[str, Any]]:
        if self._library_provider is not None:
            return self._library_provider()
        if force:
            with self._lock:
                self._library_scan_generation += 1
                generation = self._library_scan_generation
                directories_snapshot = [dict(item) for item in self.settings["modelDirectories"]]
            fingerprint = _library_cache_fingerprint(directories_snapshot)
            library = _discover_local_models(directories_snapshot)
            away = self._entries_of_away_folders(directories_snapshot, library)
            with self._lock:
                # A newer scan started meanwhile: that one says when it is done.
                if generation == self._library_scan_generation:
                    self._library_cache = (time.time(), library + away)
                    self._library_fingerprint = fingerprint
                    self._persist_library_cache(library + away, fingerprint)
                    self._library_scan_done.set()
                    self._library_scan_started = False
            return library
        if self._library_cache is not None:
            return self._filter_vanished_library_entries(self._library_cache[1])
        if self._library_scan_started:
            return []
        return self._library(force=True)

    def _filter_vanished_library_entries(
        self, entries: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        # Stat-only existence check per request so entries deleted on disk
        # disappear from /api/workspace + load lookups without waiting for
        # the next full rescan. Cheap: library is capped at 500 entries,
        # ~sub-millisecond on local disks. Kicks a background rescan if
        # anything was pruned so the persisted cache catches up. Entries of a
        # folder that is away as a whole (an unplugged drive) are left out
        # too but stay in the cache, so they are back when the folder is.
        kept: list[dict[str, Any]] = []
        pruned = 0
        reachable: dict[str, bool] = {}
        for entry in entries:
            path = entry.get("path")
            if path and not os.path.exists(path):
                root = str(entry.get("directoryPath") or "")
                if root not in reachable:
                    reachable[root] = not root or _folder_reachable(root)
                pruned += reachable[root]
                continue
            kept.append(entry)
        if pruned:
            self._kick_library_scan(force=True)
        return kept

    def _entries_of_away_folders(
        self, directories: list[dict[str, Any]], library: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """What the last scan found in the enabled folders that cannot be opened now and this one (``library``) did
        not, for the next cache. A folder can refuse its list and still give its files: those stay listed."""
        roots = {str(model_directory_root(item)) for item in directories if item.get("enabled", True)}
        away = {root for root in roots if not _folder_reachable(root)}
        if not away:
            return []
        if self._library_cache is not None:
            cached = self._library_cache[1]
        else:  # dropped when the folders change; the file still holds the last scan
            cached = (_load_library_cache(self._library_cache_path) or {}).get("items") or []
        found = {e.get("path") for e in library}
        return [e for e in cached if e.get("directoryPath") in away and e.get("path") not in found]

    def rescan_library(self) -> bool:
        """Look through the model folders again in the background; the list found last is served meanwhile. False
        when a scan runs already. ``libraryStatus`` reads "scanning" until the scan ends, whoever started it."""
        if self._library_provider is not None:
            return False
        with self._lock:
            self._library_scan_done.clear()
            if self._library_scan_started:
                return False
            self._kick_library_scan()
        return True

    def _persist_library_cache(
        self,
        library: list[dict[str, Any]],
        fingerprint: dict[str, float],
    ) -> None:
        try:
            _save_library_cache(library, fingerprint, self._library_cache_path)
        except OSError as exc:
            self.add_log("library", "warn", f"Failed to persist library cache: {exc}")

    def _kick_library_scan(self, *, force: bool = False) -> None:
        if self._library_provider is not None:
            return
        with self._lock:
            if self._library_scan_started and not force:
                return
            self._library_scan_started = True
            self._library_scan_generation += 1
            generation = self._library_scan_generation
            directories_snapshot = [dict(item) for item in self.settings["modelDirectories"]]
            if self._library_cache is None:
                self._library_scan_done.clear()
        thread = threading.Thread(
            target=self._scan_library_into_cache,
            args=(directories_snapshot, generation),
            name="chaosengine-library-scan",
            daemon=True,
        )
        thread.start()
        with self._lock:
            self._library_scan_threads = [
                t for t in self._library_scan_threads if t.is_alive()
            ]
            self._library_scan_threads.append(thread)

    def shutdown(self, timeout: float = 5.0) -> None:
        with self._lock:
            threads = list(self._library_scan_threads)
        for t in threads:
            if t.is_alive():
                t.join(timeout=timeout)

    def _scan_library_into_cache(
        self,
        directories_snapshot: list[dict[str, Any]],
        generation: int,
    ) -> None:
        try:
            fingerprint = _library_cache_fingerprint(directories_snapshot)
            library = _discover_local_models(directories_snapshot)
            away = self._entries_of_away_folders(directories_snapshot, library)
        except Exception as exc:
            self.add_log("library", "error", f"Library scan failed: {exc}")
            with self._lock:
                if generation == self._library_scan_generation:
                    self._library_scan_started = False
                    self._library_scan_done.set()
            return
        with self._lock:
            if generation != self._library_scan_generation:
                return
            self._library_cache = (time.time(), library + away)
            self._library_fingerprint = fingerprint
            self._library_scan_started = False
            self._persist_library_cache(library + away, fingerprint)
            self._library_scan_done.set()
        self.add_log("library", "info", f"Discovered {len(library)} local model entries.")
        self.add_activity(
            "Library scan completed",
            f"{len(library)} local entries found across configured model directories.",
            title_key="activity.libraryScan.title",
            detail_key="activity.libraryScan.detail",
            payload={"count": len(library)},
        )

    def _settings_payload(self, library: list[dict[str, Any]]) -> dict[str, Any]:
        payload = _settings.settings_payload(self, library)
        # Models found in a folder that cannot be opened now: not listed, so the folder says how many (SC-9).
        cached = (self._library_cache or (0.0, []))[1]
        for folder in payload["modelDirectories"]:
            root = str(model_directory_root(folder))
            held = [item for item in cached if item.get("directoryPath") == root] if folder.get("enabled", True) else []
            away = bool(held) and not _folder_reachable(root)
            folder["awayModelCount"] = sum(not os.path.exists(str(item.get("path") or "")) for item in held) if away else 0
        payload["modelFolderMissing"] = self.missing_model_folder()
        return payload

    def missing_model_folder(self) -> str | None:
        """The model folder chosen in Settings when this process uses it and it cannot be opened: a drive that is not
        connected, or its empty mount point where models were found before (MS-04). Without models but with other files
        it is there: the person deleted the models themselves."""
        chosen = str(self.settings.get("hfCachePath") or "").strip()
        hub = _hf_hub_cache_root()
        if not chosen or Path(os.path.expanduser(chosen)) not in (hub, hub.parent):
            return None
        cached = (self._library_cache or (0.0, []))[1]
        held = any(item.get("directoryPath") in (str(hub), str(hub.parent)) for item in cached)
        try:
            names = os.listdir(os.path.expanduser(chosen))
        except OSError:
            return chosen
        if not held or _folder_reachable(str(hub)):
            return None
        return chosen if os.path.lexists(hub) or all(name.startswith(".") for name in names) else None

    def _system_snapshot(self) -> dict[str, Any]:
        try:
            return self._system_snapshot_provider(capabilities=self.runtime.capabilities)
        except TypeError:
            return self._system_snapshot_provider()

    def _bootstrap(self, *, in_background: bool) -> None:
        from backend_service.app import app_version

        self.add_log("chaosengine", "info", f"ChaosEngine v{app_version} detected.")
        self._announce_backend_readiness_when_known(None if in_background else self._system_snapshot())
        self._kick_library_scan()

    def _announce_backend_readiness_when_known(self, system: dict[str, Any] | None) -> None:
        """Log the backend's mode, the hardware profile and the "Backend readiness" activity.

        Without ``system``, as the app starts, a short daemon thread takes the snapshot: that runs several helper
        programs for about a second, and nothing should wait for it (PF-13). It waits for the MLX probe first, since
        a snapshot from before its end says MLX is missing on a Mac that has it.
        """

        def announce(snapshot: dict[str, Any]) -> None:
            self.add_log("chaosengine", "info", f"Workspace booted in {snapshot['backendLabel']} mode.")
            # The hardware class the fit verdicts are judged on ("NVIDIA GPU, 24 GB VRAM"). It used to name a
            # size-class target ("Recommended target: 14B GGUF") beside the Dashboard's best-fit row (FU-456).
            try:
                from backend_service.helpers.hardware_class import hardware_class

                profile = hardware_class(snapshot).label
            except Exception:
                profile = _best_fit_recommendation(snapshot)["title"]
            self.add_activity(
                "Hardware profile refreshed",
                profile,
                title_key="activity.hardwareProfile.title",
            )
            # SHELL-17: one plain line. "Chat engines ready", or only what is missing. MLX exists only on Apple
            # Silicon, so a PC is never told about it (FU-454).
            missing: list[str] = []
            if snapshot.get("platform") == "Darwin":
                if not snapshot.get("mlxAvailable"):
                    missing.append("MLX")
                elif not snapshot.get("mlxLmAvailable"):
                    missing.append("mlx-lm")
                elif not snapshot.get("mlxUsable"):
                    missing.append("MLX (installed but not usable)")
            if not snapshot.get("ggufAvailable"):
                missing.append("llama.cpp (GGUF)")
            if not missing:
                self.add_activity(
                    "Backend readiness",
                    "Chat engines ready",
                    title_key="activity.backendReadiness.title",
                    detail_key="activity.backendReadiness.ready",
                )
                return
            self.add_activity(
                "Backend readiness",
                f"Not ready: {', '.join(missing)}",
                title_key="activity.backendReadiness.title",
                detail_key="activity.backendReadiness.missing",
                payload={"missing": ", ".join(missing)},
            )

        if system is not None:
            announce(system)
            return

        import threading
        import time

        def wait_then_announce() -> None:
            deadline = time.monotonic() + 120.0
            while time.monotonic() < deadline and getattr(getattr(self.runtime, "capabilities", None), "probing", False):
                time.sleep(1.0)
            try:
                announce(self._system_snapshot())
            except Exception:
                pass

        threading.Thread(target=wait_then_announce, name="backend-readiness", daemon=True).start()

    @staticmethod
    def _time_label() -> str:
        return _time_label()

    @property
    def logs(self) -> deque[dict[str, Any]]:
        return self._log_manager.logs

    @property
    def activity(self) -> deque[dict[str, Any]]:
        return self._log_manager.activity

    def add_log(self, source: str, level: str, message: str) -> None:
        self._log_manager.add_log(source, level, message)

    def subscribe_logs(self):
        return self._log_manager.subscribe()

    def unsubscribe_logs(self, q) -> None:
        self._log_manager.unsubscribe(q)

    def add_activity(
        self,
        title: str,
        detail: str,
        *,
        title_key: str | None = None,
        detail_key: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> None:
        self._log_manager.add_activity(
            title,
            detail,
            title_key=title_key,
            detail_key=detail_key,
            payload=payload,
        )

    # Cache + profile + metrics helpers — pure delegations to ``state.metrics``.
    # The methods stay on the class so internal call sites that go through
    # ``self._cache_label(...)`` etc. don't need to be touched.

    def _cache_label(self, *, cache_strategy: str, bits: int, fp16_layers: int) -> str:
        return _metrics.cache_label(cache_strategy=cache_strategy, bits=bits, fp16_layers=fp16_layers)

    def _loaded_model_metrics_fields(self) -> dict[str, Any]:
        return _metrics.loaded_model_metrics_fields(self.runtime)

    def _requested_runtime_metrics_fields(
        self,
        *,
        cache_strategy: str,
        cache_bits: int,
        fp16_layers: int,
        fit_model_in_memory: bool,
        speculative_decoding: bool,
        tree_budget: int,
    ) -> dict[str, Any]:
        return _metrics.requested_runtime_metrics_fields(
            cache_strategy=cache_strategy,
            cache_bits=cache_bits,
            fp16_layers=fp16_layers,
            fit_model_in_memory=fit_model_in_memory,
            speculative_decoding=speculative_decoding,
            tree_budget=tree_budget,
        )

    def _result_runtime_metrics_fields(self, result: Any | None) -> dict[str, Any]:
        return _metrics.result_runtime_metrics_fields(result)

    def _assistant_metrics_payload(
        self,
        result: Any,
        *,
        requested_runtime: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return _metrics.assistant_metrics_payload(self.runtime, result, requested_runtime=requested_runtime)

    def _stream_assistant_metrics_payload(
        self,
        *,
        final_chunk: Any,
        tok_s: float,
        response_seconds: float,
        requested_runtime: dict[str, Any] | None = None,
        ttft_seconds: float | None = None,
    ) -> dict[str, Any]:
        return _metrics.stream_assistant_metrics_payload(
            self.runtime,
            final_chunk=final_chunk,
            tok_s=tok_s,
            response_seconds=response_seconds,
            requested_runtime=requested_runtime,
            ttft_seconds=ttft_seconds,
        )

    def _should_reload_for_profile(
        self,
        *,
        model_ref: str | None,
        cache_bits: int,
        fp16_layers: int,
        fused_attention: bool,
        cache_strategy: str,
        fit_model_in_memory: bool,
        context_tokens: int,
        speculative_decoding: bool,
        tree_budget: int,
    ) -> bool:
        return _metrics.should_reload_for_profile(
            self.runtime,
            model_ref=model_ref,
            cache_bits=cache_bits,
            fp16_layers=fp16_layers,
            fused_attention=fused_attention,
            cache_strategy=cache_strategy,
            fit_model_in_memory=fit_model_in_memory,
            context_tokens=context_tokens,
            speculative_decoding=speculative_decoding,
            tree_budget=tree_budget,
        )

    def _cache_profile_change_reasons(
        self,
        *,
        cache_bits: int,
        fp16_layers: int,
        fused_attention: bool,
        cache_strategy: str,
    ) -> list[str]:
        return _metrics.cache_profile_change_reasons(
            self.runtime.loaded_model,
            cache_bits=cache_bits,
            fp16_layers=fp16_layers,
            fused_attention=fused_attention,
            cache_strategy=cache_strategy,
        )

    def _runtime_profile_change_reasons(
        self,
        *,
        cache_bits: int,
        fp16_layers: int,
        fused_attention: bool,
        cache_strategy: str,
        fit_model_in_memory: bool,
        context_tokens: int,
        speculative_decoding: bool,
        tree_budget: int,
    ) -> list[str]:
        return _metrics.runtime_profile_change_reasons(
            self.runtime.loaded_model,
            cache_bits=cache_bits,
            fp16_layers=fp16_layers,
            fused_attention=fused_attention,
            cache_strategy=cache_strategy,
            fit_model_in_memory=fit_model_in_memory,
            context_tokens=context_tokens,
            speculative_decoding=speculative_decoding,
            tree_budget=tree_budget,
        )

    def _find_catalog_entry(self, model_ref: str) -> dict[str, Any] | None:
        canonical_ref = _CATALOG_REF_ALIASES.get(model_ref, model_ref)
        for entry in CATALOG:
            if (
                entry["id"] == canonical_ref
                or entry["name"] == canonical_ref
                or entry["repo"] == canonical_ref
                or entry["link"] == canonical_ref
                or entry["id"] == model_ref
                or entry["name"] == model_ref
                or entry["repo"] == model_ref
                or entry["link"] == model_ref
            ):
                return entry
        return None

    def _find_library_entry(self, path: str | None, model_ref: str | None) -> dict[str, Any] | None:
        if path is None and model_ref is None:
            return None
        if (
            self._library_provider is None
            and self._library_cache is None
            and not self._library_scan_done.is_set()
        ):
            self._library_scan_done.wait(timeout=10.0)
        # Two-pass: prefer a non-broken match over a broken one with the
        # same name. A stale HF-cache stub (e.g. left behind after a
        # cancelled download) shouldn't shadow a healthy on-disk copy
        # under a different ``modelDirectories`` root.
        broken_fallback: dict[str, Any] | None = None
        # A path names the model: only the entry at (or holding) that path
        # matches it, never another entry that shares the request's name (L-16).
        # A path that is not on disk names nothing, so the name still finds the entry.
        by_path = bool(path) and names_a_location(path)
        wanted = _path_key(path) if by_path else ()
        for entry in self._library():
            matches = (
                (path and entry["path"] == path)
                or _path_within(wanted, entry.get("path"))
                or (not by_path and bool(model_ref) and entry["name"] == model_ref)
            )
            if not matches:
                continue
            if entry.get("broken"):
                if broken_fallback is None:
                    broken_fallback = entry
                continue
            return entry
        return broken_fallback

    def _repo_hint_for_path(self, hint: str | None, path: str) -> str | None:
        """``hint`` when the model at ``path`` is that repo (or catalogue row), else ``None``."""
        from backend_service.app import _hf_repo_from_link

        cleaned = str(hint or "").strip()
        if not cleaned:
            return None
        row = self._find_catalog_entry(cleaned)
        repos = [cleaned] if looks_like_repo_id(cleaned) else []
        if row is not None:
            repos += [r for r in (str(row.get("repo") or "").strip(), _hf_repo_from_link(row.get("link"))) if r]
        pinned = str(row.get("ggufFile") or "").strip() or None if row is not None else None
        for repo in repos:
            if path_names_repo(path, repo, pinned_file=pinned):
                return repo
        return None

    def _model_location(self, *, model_ref: str | None, path: str | None) -> str | None:
        """Where the requested model is on disk: the request's path, else its library entry's."""
        cleaned = str(path or "").strip()
        if names_a_location(cleaned):
            return cleaned
        entry = self._find_library_entry(None, model_ref) if model_ref else None
        return str(entry.get("path") or "").strip() or None if entry is not None else None

    def _resolve_canonical_repo(
        self,
        *,
        model_ref: str | None,
        path: str | None,
        canonical_repo: str | None,
    ) -> str | None:
        """The repo the model is, from where it lives; a client hint only when it agrees (L-16).

        A Hugging Face cache path is its own repo. A path elsewhere keeps the
        hint (or the catalogue row ``model_ref`` names) only when the folder
        or pinned file names it exactly. With nothing on disk, a catalogue
        row's own repo wins over a hint that disagrees.
        """
        from backend_service.app import _hf_repo_from_link

        cleaned = str(canonical_repo or "").strip() or None
        location = self._model_location(model_ref=model_ref, path=path)
        if location is not None:
            derived = infer_hf_repo_from_local_path(location)
            if derived is not None:
                if cleaned is not None and cleaned.lower() != derived.lower():
                    _routing_log.debug("Ignoring canonicalRepo %r: the model at %s is %s.", cleaned, location, derived)
                return derived
            for hint in (cleaned, model_ref):
                agreed = self._repo_hint_for_path(hint, location)
                if agreed is not None:
                    return agreed
            if cleaned is not None:
                _routing_log.debug("Ignoring canonicalRepo %r: %s does not name it.", cleaned, location)
            return None
        catalog_entry = self._find_catalog_entry(model_ref) if model_ref else None
        if catalog_entry is not None:
            row_repo = (
                _hf_repo_from_link(catalog_entry.get("link"))
                or str(catalog_entry.get("repo") or "").strip()
                or None
            )
            if cleaned is not None and row_repo is not None and cleaned.lower() not in {
                row_repo.lower(), str(catalog_entry.get("repo") or "").lower(), str(catalog_entry.get("id") or "").lower(),
            }:
                _routing_log.debug("Ignoring canonicalRepo %r: model %r is %s.", cleaned, model_ref, row_repo)
                return row_repo
            return cleaned or row_repo
        if cleaned is not None and str(path or "").strip():
            # A path was named but is not on disk: it says nothing, so neither may a hint.
            _routing_log.debug("Ignoring canonicalRepo %r: %s is not on disk.", cleaned, path)
            return None
        return cleaned

    def _resolve_model_target(
        self,
        *,
        model_ref: str | None,
        path: str | None,
        backend: str,
    ) -> tuple[str | None, str]:
        from backend_service.app import _hf_repo_from_link
        from backend_service.inference._utils import _looks_like_gguf

        if model_ref in _CATALOG_REF_ALIASES:
            model_ref = _CATALOG_REF_ALIASES[model_ref]
        resolved_backend = backend
        runtime_target = path
        # A .gguf file loads on llama.cpp whatever folder it sits in. A folder
        # is judged by its files below, never by "gguf" in its name.
        explicit_gguf_path = bool(
            path and path.lower().endswith(".gguf") and not Path(path).expanduser().is_dir()
        )
        catalog_entry = self._find_catalog_entry(model_ref) if model_ref else None
        library_entry = self._find_library_entry(path, model_ref)

        if explicit_gguf_path:
            runtime_target = path
            if backend == "auto":
                resolved_backend = "llama.cpp"
            return runtime_target, resolved_backend

        if catalog_entry is not None:
            if path and (Path(path).expanduser() / "config.json").is_file():
                # A model directory already on disk loads from there. Handing
                # the worker the catalog repo id instead would download the
                # whole model again whenever the Hugging Face cache lacks it.
                runtime_target = path
            elif library_entry is not None and library_entry.get("format") == "GGUF" and library_entry.get("path"):
                # A downloaded GGUF loads from its folder, so the catalog's
                # pinned quant and any drafter sidecar next to it are used;
                # a bare repo id leaves the quant choice to llama-server.
                runtime_target = library_entry["path"]
            elif (library_entry is not None and library_entry.get("path")
                  and (Path(library_entry["path"]).expanduser() / "config.json").is_file()):
                # Named without a path, but the library has it in a plain folder.
                runtime_target = library_entry["path"]
            else:
                runtime_target = _hf_repo_from_link(catalog_entry.get("link")) or runtime_target or model_ref
            if backend == "auto":
                resolved_backend = "llama.cpp" if catalog_entry.get("format") == "GGUF" else "mlx"
        elif library_entry is not None:
            lib_format = library_entry.get("format", "")
            lib_path = library_entry.get("path", "")
            lib_source_kind = library_entry.get("sourceKind", "")
            # The library scan read the files; only an entry it could not
            # classify is read again here.
            if lib_format in {"GGUF", "MLX", "Transformers"}:
                is_gguf = lib_format == "GGUF"
            else:
                is_gguf = _looks_like_gguf(lib_path)
            if backend == "auto":
                resolved_backend = "llama.cpp" if is_gguf else "mlx"
            if lib_source_kind == "HF cache":
                runtime_target = library_entry["path"] if is_gguf else library_entry["name"]
            else:
                runtime_target = runtime_target or library_entry["path"]
        elif path and path.lower().endswith(".gguf") and backend == "auto":
            resolved_backend = "llama.cpp"

        # Last-resort GGUF detection: a local path by its files, a repo id by
        # its Hugging Face cache copy (by its name only with nothing on disk).
        if resolved_backend in {"auto", "mlx"}:
            if any(_looks_like_gguf(value) for value in (runtime_target, path, model_ref) if value):
                resolved_backend = "llama.cpp"

        return runtime_target or model_ref, resolved_backend

    def _promote_session(self, session: dict[str, Any]) -> None:
        _sessions.promote_session(self, session)

    def _persist_sessions(self) -> None:
        _sessions.persist_sessions(self)

    def _auto_session_title(self, prompt: str | None, *, exclude_session_id: str | None = None) -> str:
        return _sessions.auto_session_title(self, prompt, exclude_session_id=exclude_session_id)

    def _normalize_auto_generated_session_titles(self) -> bool:
        return _sessions.normalize_auto_generated_session_titles(self)

    def _ensure_session(self, session_id: str | None = None, title: str | None = None) -> dict[str, Any]:
        if is_busy(self._chat_sessions_path):  # locked at start: a turn begins with what it holds, once it opens
            self._persist_sessions()
        return _sessions.ensure_session(self, session_id=session_id, title=title)

    def create_session(self, title: str | None = None) -> dict[str, Any]:
        return _sessions.create_session(self, title)

    def chat_session(self, session_id: str) -> dict[str, Any]:
        return _sessions.chat_session(self, session_id)

    def search_chats(self, words: str) -> list[str]:
        return _sessions.search_chats(self, words)

    def add_message_variant(
        self,
        session_id: str,
        message_index: int,
        model_ref: str,
        model_name: str,
        canonical_repo: str | None,
        source: str,
        path: str | None,
        backend: str,
        max_tokens: int,
        temperature: float,
        message_id: str | None = None,
    ) -> dict[str, Any]:
        return _sessions.add_message_variant(
            self,
            session_id,
            message_index,
            model_ref,
            model_name,
            canonical_repo,
            source,
            path,
            backend,
            max_tokens,
            temperature,
            message_id,
        )

    def delve_message(
        self,
        session_id: str,
        message_index: int,
        max_tokens: int = 1024,
        temperature: float = 0.5,
        message_id: str | None = None,
    ) -> dict[str, Any]:
        return _sessions.delve_message(self, session_id, message_index, max_tokens, temperature, message_id)

    def fork_session(
        self,
        source_session_id: str,
        fork_at_message_index: int,
        title: str | None = None,
        message_id: str | None = None,
    ) -> dict[str, Any]:
        return _sessions.fork_session(self, source_session_id, fork_at_message_index, title, message_id)

    def update_session(self, session_id: str, request: UpdateSessionRequest) -> dict[str, Any]:
        return _sessions.update_session(self, session_id, request)

    def update_settings(self, request: UpdateSettingsRequest) -> dict[str, Any]:
        return _settings.update_settings(self, request)

    def _conversion_details(
        self,
        *,
        request: ConvertModelRequest,
        conversion: dict[str, Any],
    ) -> dict[str, Any]:
        from backend_service.app import compute_cache_preview

        library_entry = self._find_library_entry(request.path, request.modelRef)
        catalog_entry = self._find_catalog_entry(request.modelRef or conversion.get("hfRepo") or "")
        params_b = float(catalog_entry.get("paramsB")) if catalog_entry and catalog_entry.get("paramsB") is not None else None
        launch_preferences = self._launch_preferences()

        preview = (
            compute_cache_preview(
                bits=launch_preferences["cacheBits"],
                fp16_layers=launch_preferences["fp16Layers"],
                context_tokens=launch_preferences["contextTokens"],
                params_b=params_b,
                system_stats=self._system_snapshot(),
            )
            if params_b is not None
            else None
        )

        gguf_metadata = conversion.get("ggufMetadata") or {}
        context_length = gguf_metadata.get("contextLength")
        context_window = (
            _context_label(int(context_length))
            if context_length
            else (catalog_entry.get("contextWindow") if catalog_entry is not None else None)
        )

        return {
            **conversion,
            "sourceFormat": library_entry.get("format") if library_entry is not None else (catalog_entry.get("format") if catalog_entry is not None else None),
            "sourceSizeGb": conversion.get("sourceSizeGb") or (library_entry.get("sizeGb") if library_entry is not None else None),
            "paramsB": params_b,
            "contextWindow": context_window,
            "architecture": gguf_metadata.get("architecture") or gguf_metadata.get("name"),
            "estimatedTokS": preview["estimatedTokS"] if preview is not None else None,
            "baselineCacheGb": preview["baselineCacheGb"] if preview is not None else None,
            "optimizedCacheGb": preview["optimizedCacheGb"] if preview is not None else None,
            # No "compressionRatio" / "qualityPercent" here any more: those were the KV-cache preview's
            # numbers for the launch settings, shown as if the conversion had measured them. The measured
            # values are "diskRatio", "bitsPerWeight" and "quality" from the conversion itself.
        }

    def run_benchmark(self, request: BenchmarkRunRequest) -> dict[str, Any]:
        return _benchmarks.run_benchmark(self, request)

    def delete_benchmark_run(self, run_id: str) -> bool:
        return _benchmarks.delete_benchmark_run(self, run_id)

    def load_model(
        self,
        request: LoadModelRequest,
        *,
        keep_warm_previous: bool = True,
    ) -> dict[str, Any]:
        return _lifecycle.load_model(self, request, keep_warm_previous=keep_warm_previous)

    def unload_model(self, ref: str | None = None, reason: str = "user") -> dict[str, Any]:
        return _lifecycle.unload_model(self, ref, reason)

    def convert_model(self, request: ConvertModelRequest) -> dict[str, Any]:
        return _lifecycle.convert_model(self, request)

    def reveal_model_path(self, path: str) -> dict[str, Any]:
        return _lifecycle.reveal_model_path(self, path)

    def delete_model_path(self, path: str) -> dict[str, Any]:
        return _lifecycle.delete_model_path(self, path)

    def list_documents(self, session_id: str) -> list[dict[str, Any]]:
        return _docs.list_session_documents(self, session_id)

    def upload_document(self, session_id: str, original_name: str, raw_bytes: bytes) -> dict[str, Any]:
        return _docs.upload_session_document(self, session_id, original_name, raw_bytes)

    def delete_document(self, session_id: str, doc_id: str) -> dict[str, Any]:
        return _docs.delete_session_document(self, session_id, doc_id)

    # -- Phase 3.7: workspace knowledge stack helpers --------------------

    def upload_workspace_document(
        self,
        workspace_id: str,
        filename: str,
        data: bytes,
    ) -> dict[str, Any]:
        return _docs.upload_workspace_document(self, workspace_id, filename, data)

    def delete_workspace_document(self, workspace_id: str, doc_id: str) -> dict[str, Any]:
        return _docs.delete_workspace_document(self, workspace_id, doc_id)

    def delete_session(self, session_id: str) -> dict[str, Any]:
        return _sessions.delete_session(self, session_id)

    def _retrieve_session_context(self, session_id: str, prompt: str, top_k: int = 5,
                                  most_tokens: int | None = None) -> tuple[str, list[dict[str, Any]]]:
        return _docs.retrieve_session_context(self, session_id, prompt, top_k, most_tokens)

    def generate(self, request: GenerateRequest) -> dict[str, Any]:
        return _generation.generate(self, request)

    def generate_stream(self, request: GenerateRequest, app_request: Any = None, *,
                        keep_going: dict[str, Any] | None = None, background: bool = False):
        return _generation.generate_stream(self, request, app_request=app_request, keep_going=keep_going,
                                           background=background)

    def start_download(
        self,
        repo: str,
        allow_patterns: list[str] | None = None,
        validation_error_fn: Callable[[str], str | None] | None = None,
        model_file: str | None = None,
    ) -> dict[str, Any]:
        return _downloads.start_download(self, repo, allow_patterns, validation_error_fn, model_file)

    def download_status(self) -> list[dict[str, Any]]:
        return _downloads.download_status(self)

    def request_cancel_chat(self, session_id: str) -> dict[str, Any]:
        """Mark a chat generation for cancellation.

        The streaming loop in generate_stream() checks this flag between
        events and breaks early, persisting whatever output has accumulated
        so far. Returns metadata about whether the session is currently
        generating so the UI can decide whether to show a "stop" toast.
        """
        with self._lock:
            self._chat_cancel[session_id] = True
            session = next(
                (s for s in self.chat_sessions if s.get("id") == session_id),
                None,
            )
            return {
                "sessionId": session_id,
                "cancelled": True,
                "wasActive": session is not None,
            }

    def is_chat_cancel_requested(self, session_id: str) -> bool:
        with self._lock:
            return bool(self._chat_cancel.get(session_id, False))

    def clear_chat_cancel(self, session_id: str) -> None:
        with self._lock:
            self._chat_cancel.pop(session_id, None)

    def cancel_download(self, repo: str) -> dict[str, Any]:
        return _downloads.cancel_download(self, repo)

    def delete_download(self, repo: str, path: str | None = None, *, keep_complete: bool = False) -> dict[str, Any]:
        return _downloads.delete_download(self, repo, path, keep_complete=keep_complete)

    def delete_model_file(self, repo: str, model_file: str, *, keep_complete: bool = False) -> dict[str, Any]:
        return _downloads.delete_model_file(self, repo, model_file, keep_complete=keep_complete)

    def server_status(self) -> dict[str, Any]:
        return _payloads.server_status(self)

    def workspace(self) -> dict[str, Any]:
        return _payloads.workspace(self)

    def page_workspace(self, known: str) -> dict[str, Any]:
        """``workspace`` for the app's own window, which has ``known`` already."""
        return self._page_answers.trim(_payloads.workspace(self), known)

    def openai_models(self) -> dict[str, Any]:
        return _openai.openai_models(self)

    def openai_embeddings(self, request: OpenAIEmbeddingsRequest) -> dict[str, Any]:
        return _openai.openai_embeddings(self, request)

    def openai_chat_completion(
        self, request: OpenAIChatCompletionRequest
    ) -> dict[str, Any] | StreamingResponse:
        return _openai.openai_chat_completion(self, request)
