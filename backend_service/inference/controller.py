"""``RuntimeController`` — the cross-engine LLM orchestrator.

Owns the warm pool of inference engines, chooses which engine handles a
given request, manages capability probes, tracks orphaned subprocess
children, runs model load/unload/convert flows, and surfaces a status
payload the routes layer hands back to the UI.

Extracted from ``backend_service/inference/__init__.py`` as part of the
v0.8.0 Phase 1b-8 refactor. Re-exported from ``backend_service.inference``
so existing call sites (``from backend_service.inference import
RuntimeController``) keep working without churn.
"""

from __future__ import annotations

from functools import lru_cache

import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from threading import Event, Lock, RLock, Thread, get_ident
from collections.abc import Callable, Iterator
from contextlib import suppress
from typing import Any

import psutil

from backend_service.reasoning_split import (
    ThinkingStreamResult,
    ThinkingTokenFilter,
    strip_thinking_tokens as _strip_thinking_tokens,
)
from backend_service.helpers.addon_python import python_gone_reason
from backend_service.helpers.text_gguf import shared_table_for
from backend_service.helpers.request_guards import (
    SCHEMA_FALLBACK_NOTE,
    empty_reply_note,
    guard_chat_request,
    merge_notes,
    schema_fallback_prompt,
    strip_json_fence,
)
from backend_service.model_resolution import resolve_dflash_target_ref
from backend_service import model_event_hooks as _events
from backend_service.helpers.chat_room import uses_chat_model
from backend_service.helpers.stop_on_cancel import children_of

from backend_service.inference import capabilities as _checks
from backend_service.inference._constants import (
    CAPABILITY_CACHE_TTL_SECONDS,
    DEFAULT_LLAMA_TIMEOUT_SECONDS,
    DEFAULT_MLX_TIMEOUT_SECONDS,
    MLX_LOAD_TIMEOUT_SECONDS,
    WORKSPACE_ROOT,
)
from backend_service.inference._ended_engine import forget_ended_engine, has_ended
from backend_service.inference.base import (
    BackendCapabilities,
    BaseInferenceEngine,
    GenerationResult,
    LoadedModelInfo,
    RepeatedLineGuard,
    StreamChunk,
)
from backend_service.inference._utils import (
    _append_runtime_note,
    _find_open_port,
    _http_json,
    _is_local_target,
    _looks_like_gguf,
    _normalize_message_content,
    _now_label,
    _read_text_tail,
    _resolve_gguf_path,
)
from backend_service.inference.binaries import (
    _CHAOSENGINE_BIN_DIR,
    _LLAMA_FALLBACK_DIRS,
    _json_subprocess,
    _resolve_llama_cli,
    _resolve_llama_server,
    _resolve_llama_server_turbo,
    _resolve_mlx_python,
    _which_with_fallbacks,
    llama_install_hint,
)
from backend_service.inference.capabilities import (
    _MTPLX_VENV,
    _TENSORFOLD_VENV,
    _capability_cache,
    _capability_lock,
    _initial_backend_capabilities,
    _probe_native_backends,
    get_backend_capabilities,
)
from backend_service.inference.conversion import (
    _MLX_LM_SUPPORTED_CACHE,
    _bytes_to_gb,
    _conversion_source_name,
    _default_conversion_output,
    _estimate_conversion_output_bytes,
    _free_disk_bytes,
    _mlx_lm_supported_model_types,
    _nearest_supported_arch,
    _path_size_bytes,
    _peek_hf_model_type,
    _resolve_local_model_dir,
    library_snapshot_for_repo,
    _summarise_convert_failure,
)
from backend_service.inference.conversion_progress import parse_bits_per_weight
from backend_service.inference.jsonrpc import JsonRpcProcess
from backend_service.inference.llama_cpp_engine import (
    LlamaCppEngine,
    _CACHE_TYPE_CACHE,
    _LLAMA_HELP_CACHE,
    _LLAMA_HELP_LOCK,
    _LLAMA_SAMPLER_KEYS,
    _STANDARD_CACHE_TYPES,
    _apply_llama_chat_template_fixes,
    _apply_sampler_kwargs,
    _friendly_llama_error,
    _gguf_startup_fallback_note,
    _llama_server_cache_types,
    _llama_server_help_text,
    _llama_server_supports,
    _resolve_mmproj_path,
)
from backend_service.inference.mlx_engine import MLXWorkerEngine
from backend_service.inference.mtplx_engine import MtplxEngine
from backend_service.inference.simple_engines import (
    MockInferenceEngine,
    RemoteOpenAIEngine,
)
from backend_service.inference._mtp import has_mtp_heads, has_mtp_heads_strict, is_mtplx_only
from backend_service.inference._tensorfold import TensorFoldMatch, match_model
from backend_service.inference.tensorfold_engine import TensorFoldEngine
from backend_service.inference.tensorfold_native_engine import TensorFoldNativeEngine
from backend_service.inference.splash_engine import SplashEngine


def _model_weights_bytes(path: str) -> int:
    """Bytes a model occupies when loaded, as opposed to bytes in its folder.

    A GGUF repo folder usually holds several quants (a 24B model's BF16, F16 and
    Q8_0 are 148 GB together) but one file loads, so count that file. Folders
    that also carry safetensors are sized whole: their loader reads those.
    """
    try:
        folder = Path(path)
        if folder.is_dir() and not any(folder.rglob("*.safetensors")):
            from backend_service.helpers.text_gguf import gguf_load_bytes  # noqa: PLC0415

            loaded = gguf_load_bytes(folder)
            if loaded:
                return loaded
    except OSError:
        pass
    return _path_size_bytes(path)


@lru_cache(maxsize=32)
def _cached_path_size_bytes(path: str) -> int:
    """Size of a loaded model's files. Cached: the runtime status (polled every
    few seconds) reports it, and a loaded model's files do not change."""
    return _model_weights_bytes(path)


_MLX_PROBE_RETRIES = 2
_MLX_PROBE_RETRY_DELAY_SECONDS = 3.0
_MLX_PROBE_GIVE_UP_SECONDS = 120.0


def _mlx_expected_on_this_host() -> bool:
    """True where the bundled runtime ships MLX (Apple Silicon)."""
    import platform
    import sys

    return sys.platform == "darwin" and platform.machine() == "arm64"


def _check_running() -> bool:
    """Whether another thread is checking the engines right now."""
    if not _capability_lock.acquire(blocking=False):
        return True
    _capability_lock.release()
    return False


def _kept_answer_is_old() -> bool:
    kept = _checks._capability_cache
    return kept is not None and time.time() - kept[0] >= CAPABILITY_CACHE_TTL_SECONDS


def _names_a_missing_program(found: BackendCapabilities) -> bool:
    """Whether an engine that was found has been removed since, outside the app."""
    programs = (
        found.llamaServerPath, found.llamaServerTurboPath, found.mtplxPythonPath,
        found.tensorfoldPythonPath, found.tensorfoldNativePath, found.splashPath,
    )
    return any(program and not os.path.exists(program) for program in programs)


def _triattention_runs_in_process() -> bool:
    """Whether this Python holds TriAttention beside a vLLM its patches work on (0.18 or older)."""
    from cache_compression import registry

    strategy = registry.get("triattention")
    return bool(strategy is not None and strategy.has_vllm_backend())


def _raise_if_folder_has_no_weights(target: str | None) -> None:
    """Name what a local model folder holds when it has no weights any engine reads."""
    if not target:
        return
    from backend_service.helpers.weights_format import describe_contents, weights_format

    folder = Path(os.path.expanduser(target))
    try:
        if not folder.is_dir():
            return
    except OSError:
        return
    if weights_format(folder) is None:
        raise RuntimeError(
            f"No model weights found in {target} (found: {describe_contents(folder)}). "
            "A chat model needs .safetensors (MLX or Transformers) or .gguf weights. "
            "The download may be incomplete: re-download the model or pick another folder."
        )


class RuntimeController:
    # Hard upper bound on the warm pool independently of memory accounting —
    # if psutil isn't available we still want a sane cap.
    MAX_WARM_MODELS = 2
    # Reserve this much physical memory for the OS / UI / unrelated
    # processes when deciding whether a new (or incoming) model fits. Mirrors
    # the headroom used by ``helpers/system.py::spareHeadroomGb``.
    WARM_POOL_MEMORY_HEADROOM_BYTES = 6 * 1024 * 1024 * 1024

    # The thread that loads a model and the answer it began with, see ``capabilities``.
    _load_thread: int | None = None
    _load_capabilities: BackendCapabilities | None = None

    @property
    def capabilities(self) -> BackendCapabilities:
        """What this computer can run, as the last check of the engines found it.

        A load keeps the answer it began with. Everybody else hears of a new one at once, but on a busy computer a
        check can say that MLX does not work, and that must not take the engine away from the load beside it.
        """
        return self._load_capabilities if self._load_thread == get_ident() else self._capabilities

    @capabilities.setter
    def capabilities(self, found: BackendCapabilities) -> None:
        self._capabilities = found
        if self._load_thread == get_ident():
            self._load_capabilities = found

    def __init__(self, *, background_probe: bool = False) -> None:
        self.capabilities = _initial_backend_capabilities()
        self.engine: BaseInferenceEngine = MockInferenceEngine(self.capabilities)
        self.loaded_model: LoadedModelInfo | None = None
        self.runtime_note: str | None = None
        # Warm pool: keeps previously loaded engines alive for instant switch-back
        self._warm_pool: dict[str, tuple[BaseInferenceEngine, LoadedModelInfo]] = {}
        self._pool_lock = Lock()
        # One load or unload at a time: a second request used to start while the
        # first was still loading, replace ``self.engine`` and orphan the first
        # engine's process (a 21 GB TensorFold worker kept running, starving the next model).
        self._load_lock = RLock()
        # Newest request wins: a load for another model aborts the one in flight,
        # a repeat of the same request waits for it, and unload cancels any load.
        self._latest_load_key: str | None = None
        self._inflight_load_key: str | None = None
        self._loaded_key: str | None = None
        self._load_aborted = Event()
        self._loading_progress: dict[str, Any] | None = None
        self._loading_log_tail: list[str] = []
        self._recent_orphaned_workers: list[dict[str, Any]] = []
        self._capability_probe_thread: Thread | None = None
        self._capability_probe_lock = Lock()
        self._checks_in_background = background_probe
        # Structured model events (D-88); ``ChaosEngineState`` attaches the log.
        self.events: _events.ModelEventLog | None = None
        if background_probe:
            self.start_capability_probe()

    def start_capability_probe(self, *, force: bool = False) -> None:
        with self._capability_probe_lock:
            if (
                self._capability_probe_thread is not None
                and self._capability_probe_thread.is_alive()
                and not force
            ):
                return
            thread = Thread(
                target=self._capability_probe_worker,
                kwargs={"force": force},
                name="chaosengine-capability-probe",
                daemon=True,
            )
            self._capability_probe_thread = thread
            thread.start()

    def _capability_probe_worker(self, *, force: bool = False) -> None:
        try:
            started = time.monotonic()
            capabilities = get_backend_capabilities(force=force)
            # One failed probe is kept for the whole session, and on a Mac that has
            # MLX it turned MLX off in the Dashboard and in model loading until a
            # manual refresh. Ask again before reporting that (the placeholder keeps
            # ``probing`` true meanwhile, so nothing announces the wrong answer).
            for _ in range(_MLX_PROBE_RETRIES):
                if capabilities.mlxUsable or not _mlx_expected_on_this_host():
                    break
                # A check that hangs was already tried twice; loads wait for this, so do not start over.
                if time.monotonic() - started > _MLX_PROBE_GIVE_UP_SECONDS:
                    break
                time.sleep(_MLX_PROBE_RETRY_DELAY_SECONDS)
                capabilities = get_backend_capabilities(force=True)
        except Exception as exc:
            current = self.capabilities
            if not current.probing:
                return  # a renewal: what was found before still holds
            capabilities = BackendCapabilities(
                pythonExecutable=current.pythonExecutable,
                mlxAvailable=False,
                mlxLmAvailable=False,
                mlxUsable=False,
                mlxMessage=f"Native backend detection failed: {type(exc).__name__}: {exc}",
                ggufAvailable=current.ggufAvailable,
                llamaCliPath=current.llamaCliPath,
                llamaServerPath=current.llamaServerPath,
                llamaServerTurboPath=current.llamaServerTurboPath,
                converterAvailable=False,
                vllmAvailable=False,
                vllmVersion=None,
                probing=False,
            )
        self.capabilities = capabilities
        if isinstance(self.engine, MockInferenceEngine):
            self.engine.capabilities = capabilities

    @staticmethod
    def _warm_pool_key(
        *,
        model_ref: str | None,
        runtime_target: str | None,
        path: str | None,
        cache_strategy: str,
        cache_bits: int,
        fp16_layers: int,
        fused_attention: bool,
        fit_model_in_memory: bool,
        context_tokens: int,
        speculative_decoding: bool = False,
        moe_cpu_layers: int | None = None,
        vision: bool = False,
    ) -> str:
        target = runtime_target or path or model_ref or ""
        key: dict[str, Any] = {
            "target": target,
            "cacheStrategy": cache_strategy,
            "cacheBits": cache_bits,
            "fp16Layers": fp16_layers,
            "fusedAttention": fused_attention,
            "fitModelInMemory": fit_model_in_memory,
            "contextTokens": context_tokens,
            "speculativeDecoding": speculative_decoding,
        }
        if moe_cpu_layers is not None:  # llama.cpp expert offload (FU-550); automatic keeps the old key
            key["moeCpuLayers"] = moe_cpu_layers
        if vision:  # llama.cpp vision projector; off keeps the old key
            key["vision"] = True
        return json.dumps(
            key,
            sort_keys=True,
            separators=(",", ":"),
        )

    @classmethod
    def _warm_pool_key_for_loaded(cls, info: LoadedModelInfo) -> str:
        return cls._warm_pool_key(
            model_ref=info.ref,
            runtime_target=info.runtimeTarget,
            path=info.path,
            cache_strategy=info.cacheStrategy,
            cache_bits=info.cacheBits,
            fp16_layers=info.fp16Layers,
            fused_attention=info.fusedAttention,
            fit_model_in_memory=info.fitModelInMemory,
            context_tokens=info.contextTokens,
            speculative_decoding=info.speculativeDecoding,
            moe_cpu_layers=info.requestedMoeCpuLayers,
            vision=info.vision,
        )

    @staticmethod
    def _model_identity(
        *,
        model_ref: str | None,
        runtime_target: str | None,
        path: str | None,
    ) -> str:
        return str(runtime_target or path or model_ref or "")

    @classmethod
    def _model_identity_for_loaded(cls, info: LoadedModelInfo) -> str:
        return cls._model_identity(
            model_ref=info.ref,
            runtime_target=info.runtimeTarget,
            path=info.path,
        )

    def _purge_warm_entries_for_identity(
        self,
        model_identity: str,
        *,
        keep_key: str | None = None,
    ) -> None:
        if not model_identity:
            return
        stale_keys = [
            key
            for key, (_, info) in self._warm_pool.items()
            if key != keep_key and self._model_identity_for_loaded(info) == model_identity
        ]
        for key in stale_keys:
            old_engine, _info = self._warm_pool.pop(key)
            try:
                old_engine.unload_model()
            except Exception:
                pass

    @staticmethod
    def _holds_dedicated_vram(engine: BaseInferenceEngine | None) -> bool:
        """Whether ``engine`` keeps its weights and KV cache in a discrete card's own memory.

        The warm-pool memory check reads system RAM only, so on a discrete CUDA
        host a parked llama-server or vLLM kept its VRAM and the next model got
        what was left. Apple's unified memory is system RAM and keeps parking.
        """
        if not getattr(engine, "uses_dedicated_vram", False):
            return False
        from backend_service.inference.llama_cpp_engine import _discrete_cuda_host

        return _discrete_cuda_host()

    def _free_vram_for(self, incoming_engine: BaseInferenceEngine | None) -> bool:
        """Before a load that needs the card, unload every warm model holding it; True when the active one must go too."""
        if not self._holds_dedicated_vram(incoming_engine):
            return False
        for key in [key for key, (engine, _info) in self._warm_pool.items() if self._holds_dedicated_vram(engine)]:
            old_engine, old_info = self._warm_pool.pop(key)
            try:
                old_engine.unload_model()
            except Exception:
                pass
            _events.emit_unloaded(self.events, old_info, "memory", message="Unloaded to free GPU memory.")
        return self._holds_dedicated_vram(self.engine)

    def _park_active_engine_or_unload(
        self,
        *,
        requested_identity: str,
        keep_warm_previous: bool = True,
        required_free_bytes: int = 0,
        incoming_engine: BaseInferenceEngine | None = None,
    ) -> None:
        active_holds_vram = self._free_vram_for(incoming_engine)
        if not self.loaded_model or not self.engine:
            return
        current_key = self._warm_pool_key_for_loaded(self.loaded_model)
        current_identity = self._model_identity_for_loaded(self.loaded_model)
        if current_identity == requested_identity:
            try:
                self.engine.unload_model()
            except Exception:
                pass
            _events.emit_unloaded(self.events, self.loaded_model, "swap", message="Reloading with new settings.")
            return
        self._purge_warm_entries_for_identity(current_identity, keep_key=current_key)
        if active_holds_vram:
            try:
                self.engine.unload_model()
            except Exception:
                pass
            _events.emit_unloaded(self.events, self.loaded_model, "memory", message="Unloaded to free GPU memory.")
            return
        if not keep_warm_previous:
            try:
                self.engine.unload_model()
            except Exception:
                pass
            _events.emit_unloaded(self.events, self.loaded_model, "swap")
            return
        if not self._make_room_keeping_active(required_free_bytes):
            try:
                self.engine.unload_model()
            except Exception:
                pass
            _events.emit_unloaded(self.events, self.loaded_model, "memory")
            return
        # A parked engine already under this key (a load whose request key differed from its loaded key, so the
        # warm-pool lookup missed it) would be dropped by the assignment with its server still running, neither
        # loaded nor warm (B0066). It goes properly instead.
        displaced = self._warm_pool.pop(current_key, None)
        if displaced is not None and displaced[0] is not self.engine:
            try:
                displaced[0].unload_model()
            except Exception:
                pass
            _events.emit_unloaded(self.events, displaced[1], "swap")
        self._warm_pool[current_key] = (self.engine, self.loaded_model)
        _events.emit_parked(self.events, self.loaded_model)

    def _tracked_process_pids(self) -> set[int]:
        tracked: set[int] = set()
        active_pid = self.engine.process_pid() if self.engine else None
        if active_pid:
            tracked.add(int(active_pid))
        for engine, _info in self._warm_pool.values():
            pid = engine.process_pid()
            if pid:
                tracked.add(int(pid))
        # A Setup install (a llama-server-turbo build) is no orphan: its command line can name llama-server, and
        # pruning it would also reap it, so its job would read as finished with exit code 0.
        # Looked up, not imported: without the Setup routes loaded there is no install to keep.
        installs = sys.modules.get("backend_service.routes.setup.system_install")
        if installs is not None:
            tracked.update(installs.running_pids())
        return tracked

    # How long an orphan record stays visible in status() before being
    # dropped. The UI already auto-dismisses sooner; this keeps the backend
    # from hoarding records across an entire session.
    ORPHAN_RECORD_TTL_SECONDS = 45.0
    # Ignore children younger than this — they are almost always in a
    # spawn-in-progress race or a terminate-in-progress race where psutil
    # can see the PID but our engine hasn't finished registering/releasing
    # it. Killing them a second time and reporting them as "orphans" is
    # pure noise.
    ORPHAN_DETECTION_GRACE_SECONDS = 3.0

    def prune_stale_backend_children(self, grace_seconds: float | None = None) -> None:
        grace = self.ORPHAN_DETECTION_GRACE_SECONDS if grace_seconds is None else grace_seconds
        tracked = self._tracked_process_pids()
        try:
            import psutil

            from backend_service.helpers.memory_gate import direct_child_pids

            # Only what this app started itself: a server it knows may have started its own engine, which lives on.
            children = direct_child_pids(os.getpid())
        except Exception:
            self._expire_orphan_records()
            return

        now_mono = time.monotonic()
        now_wall = time.time()
        pruned: list[dict[str, Any]] = []
        for pid in children:
            try:
                child = psutil.Process(pid)
                arguments = [part.lower() for part in child.cmdline()]
                cmdline = " ".join(arguments)
                name = (child.name() or "").lower()
                create_time = child.create_time()
            except Exception:
                continue

            # Only a server can be left behind. The app also starts these programs for a moment to ask something (the
            # MLX check, a GGUF header, --help, --version, capabilities, device-check); each of those ends by itself
            # or by its own timeout, and stopping one here turned MLX off (SC-3).
            serves = "serve" in arguments
            is_mlx_worker = "mlx_worker" in cmdline and serves
            is_llama = ("llama-server" in name or "llama-server" in cmdline) and "--port" in arguments
            is_mtplx = "mtplx" in name or "/mtplx-venv/" in cmdline or " mtplx " in f" {cmdline} " or cmdline.endswith(" mtplx")
            is_tensorfold = ("/tensorfold-venv/" in cmdline or "tensorfold-native" in cmdline) and serves
            is_splash = "/.chaosengine/splash/" in cmdline and serves
            # The Linux server only: the installer runs pip from the same environment.
            is_vllm = "vllm.entrypoints.cli.main" in cmdline
            if not (is_mlx_worker or is_llama or is_mtplx or is_tensorfold or is_splash or is_vllm):
                continue
            if child.pid in tracked:
                continue
            # Grace window: skip transient mid-spawn / mid-terminate
            # children. The previous behaviour counted these as orphans
            # every time an engine was swapped in or out, so a normal
            # model-change session produced 5-10 "orphans" purely from
            # timing races.
            if now_wall - create_time < grace:
                continue

            if is_mlx_worker:
                kind, label = "mlx_worker", "MLX worker"
            elif is_mtplx:
                kind, label = "mtplx", "MTPLX server"
            elif is_tensorfold:
                kind, label = "tensorfold", "TensorFold server"
            elif is_splash:
                kind, label = "splash", "Splash server"
            elif is_vllm:
                kind, label = "vllm", "vLLM server"
            else:
                kind, label = "llama_server", "llama-server"
            record = {
                "pid": int(child.pid),
                "kind": kind,
                "label": label,
                "action": "terminated",
                "detectedAt": _now_label(),
                # Internal monotonic stamp used for TTL; not serialized.
                "_detectedAtMono": now_mono,
            }
            try:
                child.terminate()
                child.wait(timeout=2)
            except Exception:
                try:
                    child.kill()
                    record["action"] = "killed"
                except Exception:
                    record["action"] = "kill_failed"
            pruned.append(record)

        if pruned:
            self._recent_orphaned_workers = (pruned + self._recent_orphaned_workers)[:8]

        self._expire_orphan_records()

    _OWNED_PROCESS_MARKERS = (
        "mlx_worker", "llama-server", "/mtplx-venv/", "/tensorfold-venv/", "tensorfold-native", "/.chaosengine/splash/",
        "vllm.entrypoints.cli.main", "voice_worker.py", "music_worker.py", "/music-venv/", "/.chaosengine/ace-music/",
    )

    def stop_process(self, pid: int) -> dict[str, Any]:
        """Stop one process this app started that is not serving the loaded model.

        The loaded model's process is refused (unload the model instead), a parked
        warm model is evicted properly, and anything that is not a model process
        under this backend is refused, so the button cannot touch other programs.
        """
        active = self.engine.process_pid() if self.engine else None
        if active and int(active) == pid:
            raise ValueError("That process serves the loaded model. Unload the model instead.")
        with self._pool_lock:
            warm_key = next(
                (key for key, (engine, _info) in self._warm_pool.items() if engine.process_pid() == pid),
                None,
            )
            warm = self._warm_pool.pop(warm_key) if warm_key is not None else None
        if warm is not None:
            try:
                warm[0].unload_model()
            except Exception:
                pass
            self.prune_stale_backend_children(grace_seconds=0.0)
            return {"pid": pid, "action": "unloaded", "label": warm[1].name}
        try:
            import psutil

            process = psutil.Process(pid)
            owned = process.parent() is not None and any(
                parent.pid == os.getpid() for parent in [process.parent(), *process.parents()]
            )
            cmdline = " ".join(process.cmdline()).lower()
        except Exception as exc:  # noqa: BLE001 - gone, or not ours to read
            raise ValueError("That process is no longer running.") from exc
        if not owned or not any(marker in cmdline for marker in self._OWNED_PROCESS_MARKERS):
            raise ValueError("That is not a model process started by ChaosEngineAI.")
        try:
            process.terminate()
            process.wait(timeout=3)
            action = "terminated"
        except Exception:  # noqa: BLE001
            try:
                process.kill()
                action = "killed"
            except Exception:  # noqa: BLE001
                action = "kill_failed"
        return {"pid": pid, "action": action}

    def stop_idle(self) -> dict[str, Any]:
        """Evict every parked warm model and stop every model process nothing is using."""
        before = len(self._recent_orphaned_workers)
        evicted = self.clear_warm_pool()
        self.prune_stale_backend_children(grace_seconds=0.0)
        return {"warmEvicted": evicted, "orphansStopped": max(0, len(self._recent_orphaned_workers) - before)}

    def _expire_orphan_records(self) -> None:
        if not self._recent_orphaned_workers:
            return
        cutoff = time.monotonic() - self.ORPHAN_RECORD_TTL_SECONDS
        self._recent_orphaned_workers = [
            record
            for record in self._recent_orphaned_workers
            if float(record.get("_detectedAtMono", 0.0)) >= cutoff
        ]

    def _matches_active(self, model_ref: str) -> bool:
        if self.loaded_model is None:
            return False
        candidates = {
            self.loaded_model.ref,
            self.loaded_model.runtimeTarget,
            self.loaded_model.path,
            self.loaded_model.name,
        }
        return model_ref in {c for c in candidates if c}

    def get_engine_for_request(
        self, model_ref: str | None
    ) -> tuple[BaseInferenceEngine, LoadedModelInfo]:
        """Resolve which engine should serve a request.

        - Empty/None model_ref → active engine.
        - Matches active model identifiers → active engine.
        - Matches a warm pool entry by model identifier → that warm engine (without popping).
        - Otherwise → fall back to active engine.
        Raises RuntimeError if no model is loaded at all.
        """
        if self.loaded_model is None:
            raise RuntimeError("Load a model before sending prompts.")
        if not model_ref:
            return self.engine, self.loaded_model
        if self._matches_active(model_ref):
            return self.engine, self.loaded_model
        with self._pool_lock:
            for _, (eng, info) in reversed(list(self._warm_pool.items())):
                if model_ref in {info.ref, info.runtimeTarget, info.path, info.name}:
                    return eng, info
        return self.engine, self.loaded_model

    def unload_warm_model_by_ref(self, ref: str) -> bool:
        """Pop a single entry from the warm pool and unload it. No-op if not found.

        Never touches the active model. Returns True if something was unloaded.
        """
        if not ref:
            return False
        with self._pool_lock:
            match_key: str | None = None
            for key, (_, info) in reversed(list(self._warm_pool.items())):
                if ref in {info.ref, info.runtimeTarget, info.path, info.name}:
                    match_key = key
                    break
            if match_key is None:
                return False
            entry = self._warm_pool.pop(match_key)
        engine, _info = entry
        try:
            engine.unload_model()
        except Exception:
            pass
        _events.emit_unloaded(self.events, _info, "user")
        self.prune_stale_backend_children()
        return True

    def clear_warm_pool(self) -> int:
        """Unload and forget every parked warm model."""
        with self._pool_lock:
            entries = list(self._warm_pool.values())
            self._warm_pool.clear()
        for engine, _info in entries:
            try:
                engine.unload_model()
            except Exception:
                pass
            _events.emit_unloaded(self.events, _info, "swap", message="Warm pool cleared for a large load.")
        if entries:
            self.prune_stale_backend_children()
        return len(entries)

    def refresh_capabilities(self, *, force: bool = False) -> BackendCapabilities:
        if force:
            # Clear cached help text and cache type sets so that newly
            # installed or updated binaries are re-probed.
            with _LLAMA_HELP_LOCK:
                _LLAMA_HELP_CACHE.clear()
            _CACHE_TYPE_CACHE.clear()
        self.capabilities = get_backend_capabilities(force=force)
        if isinstance(self.engine, MockInferenceEngine):
            self.engine.capabilities = self.capabilities
        return self.capabilities

    def _take_kept_answer(self) -> None:
        """What a load goes by: the last answer, however old, also while a check runs. A check takes 2 to 30 seconds,
        more on a busy computer; ``load_model`` has an old answer renewed once the load is over.

        It waits when there is no answer yet (the app has just started) and when an old one names a program that has
        gone since.
        """
        self._load_capabilities = self._capabilities
        self._load_thread = get_ident()
        old = _kept_answer_is_old()
        if self.capabilities.probing or _checks._capability_cache is None or (old and _names_a_missing_program(self.capabilities)):
            self.refresh_capabilities()
        elif not old and _capability_lock.acquire(blocking=False):  # no check runs or can begin: this only reads
            try:
                self.refresh_capabilities()
            finally:
                _capability_lock.release()

    def _checked_beside_this_load(self) -> bool:
        """Whether a check runs now, or has ended since this load took its answer."""
        if self._load_thread != get_ident():
            return False
        return _check_running() or (
            _checks._capability_cache is not None and _checks._capability_cache[1] is not self.capabilities
        )

    def _mlx_works_after_all(self) -> bool:
        """Look again when the kept answer says that MLX does not work: the check may have been stopped, or have run out
        of time on a busy computer. The answer of a check that runs already will do."""
        if self._checked_beside_this_load() and self.refresh_capabilities().mlxUsable:
            return True
        return self.refresh_capabilities(force=True).mlxUsable

    def _tensorfold_match(
        self,
        *,
        model_ref: str,
        canonical_repo: str | None,
        runtime_target: str | None,
        path: str | None,
    ) -> TensorFoldMatch | None:
        return match_model(
            canonical_repo=canonical_repo,
            model_ref=model_ref,
            runtime_target=runtime_target,
            path=path,
        )

    def _tensorfold_engine(self, match: TensorFoldMatch | None) -> BaseInferenceEngine | None:
        """The TensorFold engine that can serve ``match``, or ``None`` when none is installed.

        The 1.x native binary is preferred. The older Python install (0.6.6,
        Mac only) serves just the families the native binary does not
        (``family.native`` is False) while the installed binary does not list
        them, and only while it is still installed (D-77).
        """
        caps = self.capabilities
        needs_python = match is not None and self._tensorfold_prefers_python(match.family)
        if caps.tensorfoldNativeAvailable and not needs_python:
            return TensorFoldNativeEngine(caps)
        if caps.tensorfoldAvailable and (needs_python or not caps.tensorfoldNativeAvailable):
            return TensorFoldEngine(caps)
        return None

    def _tensorfold_prefers_python(self, family) -> bool:
        """The binary's own family list decides, once probed; ``native`` without a binary (FU-168)."""
        if family.native:
            return False
        from backend_service.inference import _tensorfold_native as native

        caps = self.capabilities
        report = native.cached_capabilities(caps.tensorfoldNativePath) if caps.tensorfoldNativeAvailable else None
        return native.prefers_python(family, report)

    def _tensorfold_unavailable_message(
        self,
        model_ref: str,
        canonical_repo: str | None,
        runtime_target: str | None,
        path: str | None,
    ) -> str:
        match = self._tensorfold_match(
            model_ref=model_ref, canonical_repo=canonical_repo, runtime_target=runtime_target, path=path
        )
        if match is not None and self.capabilities.tensorfoldNativeAvailable and self._tensorfold_prefers_python(match.family):
            return (
                f"{match.family.title} is not served by TensorFold 1.x. It needs the older Python "
                "TensorFold install (0.6.6), which is not installed."
            )
        return python_gone_reason("TensorFold", _TENSORFOLD_VENV) or (
            "TensorFold backend requested but not installed. "
            "Install it from the launch settings or the Setup tab."
        )

    def _select_tensorfold(
        self,
        *,
        hint: str,
        target: str | None,
        model_ref: str,
        canonical_repo: str | None,
        runtime_target: str | None,
        path: str | None,
        speculative_decoding: bool = False,
    ) -> BaseInferenceEngine | None:
        """The TensorFold engine when the request asks for it, or when the model needs it.

        An explicit ``tensorfold`` backend always gets the engine. Families
        no other engine we ship can load ("exclusive") always get it, and an
        uninstalled TensorFold becomes an install prompt instead of a stack
        trace. Checkpoints TensorFold is merely tested with ("tested", see
        ``TensorFoldMatch.tier``) get it when speculative decoding is asked
        for and it is installed — the same rule that picks MTPLX — and load
        on standard MLX otherwise, so the launch toggle is the A/B switch.
        """
        if hint == "tensorfold":
            if _looks_like_gguf(target):
                raise RuntimeError(
                    "TensorFold serves MLX (safetensors) checkpoints, not GGUF files. "
                    "Use the llama.cpp backend for this model."
                )
            engine = self._tensorfold_engine(
                self._tensorfold_match(
                    model_ref=model_ref,
                    canonical_repo=canonical_repo,
                    runtime_target=runtime_target,
                    path=path,
                )
            )
            if engine is None:
                raise RuntimeError(self._tensorfold_unavailable_message(model_ref, canonical_repo, runtime_target, path))
            return engine
        if hint not in {"mlx", "auto"} or _looks_like_gguf(target):
            return None
        if (
            sys.platform != "darwin"
            and self.capabilities.tensorfoldNativeAvailable
            and not self.capabilities.tensorfoldAvailable
        ):
            # CUDA host: an MLX-format checkpoint in the native registry has no
            # other engine here (MLX is Apple-only), so it goes to TensorFold 1.x.
            from backend_service.inference._tensorfold_native import match_native_model

            if match_native_model(canonical_repo, model_ref, runtime_target):
                return TensorFoldNativeEngine(self.capabilities)
        match = self._tensorfold_match(
            model_ref=model_ref,
            canonical_repo=canonical_repo,
            runtime_target=runtime_target,
            path=path,
        )
        if match is None:
            return None
        if match.tier == "exclusive" or speculative_decoding:
            if sys.platform == "darwin":
                engine = self._tensorfold_engine(match)
            else:
                engine = TensorFoldEngine(self.capabilities) if self.capabilities.tensorfoldAvailable else None
            if engine is not None:
                return engine
        if match.tier == "exclusive":
            if self.capabilities.tensorfoldNativeAvailable and self._tensorfold_prefers_python(match.family):
                # The binary is installed; what is missing is the older Python install.
                raise RuntimeError(self._tensorfold_unavailable_message(model_ref, canonical_repo, runtime_target, path))
            needs = (
                f" It needs a Mac with at least {match.family.min_memory_gb} GB of memory."
                if match.family.min_memory_gb
                else ""
            )
            gone = python_gone_reason("TensorFold", _TENSORFOLD_VENV)
            if gone:
                raise RuntimeError(f"{match.family.title} runs only on TensorFold. {gone}{needs}")
            raise RuntimeError(
                f"{match.family.title} runs only on TensorFold, which is not installed. "
                f"Install it from the launch settings or the Setup tab, then load the model again.{needs}"
            )
        return None

    def _select_splash(
        self,
        *,
        hint: str,
        target: str | None,
        model_ref: str,
        canonical_repo: str | None,
        speculative_decoding: bool,
    ) -> BaseInferenceEngine | None:
        """Splash for a GGUF of a family it serves (D0219).

        An explicit ``splash`` backend always gets it (or a readable refusal).
        Otherwise it is opt-in by installing it: a GGUF load on the llama.cpp or
        auto backend with speculative decoding on goes to Splash when it is
        installed and serves the family, the rule that picks TensorFold for MLX.
        Unticking Splash in the launch settings keeps those loads on llama.cpp
        (D0223); the app sends ``llama.cpp`` for every GGUF, so the hint alone
        cannot say that.
        """
        from backend_service.inference import _splash

        family = _splash.match_family(canonical_repo, model_ref, target)
        if hint == "splash":
            if not self.capabilities.splashAvailable:
                raise RuntimeError("Splash backend requested but not installed. Install it from the launch settings or the Setup tab.")
            if not _looks_like_gguf(target):
                raise RuntimeError("Splash in ChaosEngineAI serves GGUF files. Pick the GGUF download of this model.")
            if family is None:
                raise RuntimeError("Splash does not serve this model; it runs Qwen4-35B-A3B, Qwen3.8-27B, Qwen3.6-35B-A3B, "
                                   "Qwen3.5-122B (Ornith), Qwen3.8-Flash-Next, Flint and Inkling-2-Mini.")
            return SplashEngine(self.capabilities)
        if (
            hint in {"auto", "gguf", "llama.cpp", "llama-cpp"}
            and speculative_decoding
            and self.capabilities.splashAvailable
            and _splash.enabled()
            and family is not None
            and _looks_like_gguf(target)
            # Splash has no option for an n-gram table kept in a file of its own.
            and shared_table_for(_splash.gguf_file(target)) is None
        ):
            return SplashEngine(self.capabilities)
        return None

    def _startup_fallback_label(
        self,
        engine: BaseInferenceEngine,
        *,
        model_ref: str,
        canonical_repo: str | None,
        runtime_target: str | None,
        path: str | None,
    ) -> str | None:
        """Which engine's startup failure should fall back to standard MLX, if any.

        MTPLX can (it is an accelerator over a model MLX also loads), except
        for the packs only MTPLX reads.
        TensorFold can except for exclusive families, which standard MLX
        cannot load at all — there the error must reach the user.
        """
        if isinstance(engine, MtplxEngine):
            if is_mtplx_only(canonical_repo, model_ref, runtime_target, path):
                return None
            return "MTPLX"
        if isinstance(engine, SplashEngine) and self.capabilities.ggufAvailable:
            return "Splash"
        if isinstance(engine, TensorFoldEngine) and not isinstance(engine, SplashEngine):
            match = self._tensorfold_match(
                model_ref=model_ref,
                canonical_repo=canonical_repo,
                runtime_target=runtime_target,
                path=path,
            )
            if match is not None and match.tier == "exclusive":
                return None
            if self.capabilities.mlxUsable or (_mlx_expected_on_this_host() and self._mlx_works_after_all()):
                return "TensorFold"
        return None

    def _select_engine(
        self,
        *,
        backend: str,
        runtime_target: str | None,
        path: str | None,
        model_ref: str = "",
        canonical_repo: str | None = None,
        speculative_decoding: bool = False,
        cache_strategy: str = "native",
    ) -> BaseInferenceEngine:
        hint = (backend or "auto").lower()
        target = runtime_target or path

        if hint in {"remote", "openai", "cloud"}:
            return RemoteOpenAIEngine(self.capabilities)
        _raise_if_folder_has_no_weights(target)
        # Before TensorFold, whose family match also reads the model type: these packs are MTPLX's own format.
        if hint in {"mlx", "auto", "mtplx"} and is_mtplx_only(canonical_repo, model_ref, target):
            if not self.capabilities.mtplxAvailable:
                raise RuntimeError(python_gone_reason("MTPLX", _MTPLX_VENV) or (
                    "This model is packed for MTPLX 3 and no other engine loads it. It needs an Apple silicon Mac "
                    "with MTPLX installed or updated from the launch settings."
                ))
            return MtplxEngine(self.capabilities)
        tensorfold = self._select_tensorfold(
            hint=hint,
            target=target,
            model_ref=model_ref,
            canonical_repo=canonical_repo,
            runtime_target=runtime_target,
            path=path,
            speculative_decoding=speculative_decoding,
        )
        if tensorfold is not None:
            return tensorfold
        splash = self._select_splash(
            hint=hint, target=target, model_ref=model_ref, canonical_repo=canonical_repo,
            speculative_decoding=speculative_decoding,
        )
        if splash is not None:
            return splash
        if hint == "mlx":
            if self.capabilities.mlxUsable or self._mlx_works_after_all():
                # ``has_mtp_heads_strict`` peeks the on-disk safetensors
                # index for ``mtp_*`` tensor keys when a local path is
                # known (more reliable than the name-alias map; catches
                # new MTP repos we haven't enumerated AND rejects
                # name-collisions like FU-041 where a non-MTP variant
                # shared a canonical name with an MTP one).
                if (
                    speculative_decoding
                    and self.capabilities.mtplxAvailable
                    and has_mtp_heads_strict(canonical_repo or model_ref, path)
                ):
                    return MtplxEngine(self.capabilities)
                return MLXWorkerEngine(self.capabilities)
            reason = self.capabilities.mlxMessage or "MLX is not available in this environment"
            raise RuntimeError(
                f"MLX backend requested but unavailable: {reason}. "
                f"Use a GGUF model with llama.cpp instead, or check your Python environment."
            )
        if hint in {"gguf", "llama.cpp", "llama-cpp"}:
            if self.capabilities.ggufAvailable:
                return LlamaCppEngine(self.capabilities)
            raise RuntimeError(
                "This model requires llama-server (llama.cpp) which is not installed. "
                f"Install it: {llama_install_hint()}"
            )
        if hint == "vllm":
            # FU-056 Phase 8: prefer the WSL bridge on Windows hosts.
            # vLLM ships no native Windows wheels, so the in-process
            # ``VLLMEngine`` can't import vllm on Windows — the WSL
            # bridge engine spawns vLLM's OpenAI server inside the
            # managed venv at ``~/.chaosengine/vllm-venv`` and proxies
            # the HTTP surface.
            import sys
            if sys.platform == "win32" and self.capabilities.wslVllmAvailable:
                from backend_service.inference.vllm_wsl_engine import VllmWslEngine
                return VllmWslEngine(self.capabilities)
            # On Linux vLLM runs from its own environment, as a separate server. Two cases stay in this process: a
            # vLLM found in the backend's own Python when that environment is not installed, and TriAttention, whose
            # patches have to be applied to the vLLM they run beside.
            if self.capabilities.vllmVenvAvailable and not (
                cache_strategy == "triattention" and _triattention_runs_in_process()
            ):
                from backend_service.inference.vllm_venv_engine import VllmVenvEngine
                return VllmVenvEngine(self.capabilities)
            if self.capabilities.vllmAvailable:
                from backend_service.vllm_engine import VLLMEngine
                return VLLMEngine(self.capabilities)
            # Neither route works. Tailor the error to the platform —
            # Windows users get the WSL bridge hint, Linux users the
            # installer for vLLM's own environment.
            if sys.platform == "win32":
                raise RuntimeError(
                    "vLLM backend requested but not installed. On Windows, "
                    "install vLLM into WSL via Diagnostics → WSL2 vLLM bridge."
                )
            raise RuntimeError(
                "vLLM backend requested but not installed. "
                "Install it under Settings > Accelerators (Linux with an NVIDIA GPU)."
            )

        # Auto-detect: try to find a real backend
        if _looks_like_gguf(target):
            if self.capabilities.ggufAvailable:
                return LlamaCppEngine(self.capabilities)
            raise RuntimeError(
                "This is a GGUF model which requires llama-server. "
                f"Install it: {llama_install_hint()}"
            )
        if self.capabilities.mlxUsable or (_mlx_expected_on_this_host() and self._mlx_works_after_all()):
            return MLXWorkerEngine(self.capabilities)
        if self.capabilities.ggufAvailable:
            return LlamaCppEngine(self.capabilities)
        raise RuntimeError(
            "No inference backend is available. "
            f"Install llama.cpp ({llama_install_hint()}) for GGUF models, "
            "or ensure MLX is working for safetensors models on Apple Silicon."
        )

    @staticmethod
    def _display_name(model_ref: str, model_name: str | None = None, path: str | None = None) -> str:
        if model_name:
            return model_name
        if path:
            return Path(path).stem or model_ref
        return model_ref.split("/")[-1]

    def warm_models(self) -> list[dict[str, Any]]:
        """Return info about all models in the warm pool (including active)."""
        result = []
        if self.loaded_model:
            result.append({**self.loaded_model.to_dict(), "warm": True, "active": True})
        for ref, (_, info) in self._warm_pool.items():
            if self.loaded_model and ref == self.loaded_model.ref:
                continue
            result.append({**info.to_dict(), "warm": True, "active": False})
        return result

    @staticmethod
    def _model_resident_bytes(info: LoadedModelInfo) -> int:
        """Best-effort estimate of RAM held by a loaded model.

        For local weights we use on-disk size as a proxy — mlx-lm mmaps the
        weights so RSS tracks file size closely; for llama.cpp / GGUF the
        whole file ends up resident once warm. For catalog/no-path entries
        we fall back to 0 (no useful estimate, treat as memory-free).
        """
        path = info.path or info.runtimeTarget
        return _cached_path_size_bytes(path) if path else 0

    @staticmethod
    def _target_resident_bytes(*, path: str | None, runtime_target: str | None) -> int:
        for candidate in (path, runtime_target):
            if not candidate:
                continue
            size = _model_weights_bytes(candidate)
            if size > 0:
                return size
        return 0

    @staticmethod
    def _engine_resident_bytes(engine: BaseInferenceEngine | None) -> int:
        """Memory the engine's server and its child processes hold, which unloading gives back (0 when no process
        can be read): per process the larger of the resident set and the macOS physical footprint.

        A GGUF mapped by llama.cpp on a Mac is resident (21.8 GB of a 33.6 GB file) and its footprint small; Splash's
        engine (a child of its server) keeps its weights in Metal buffers (24 GB footprint, 1.6 GB resident). Each
        matched what unloading freed; the file size credited 33.6 GB on top of the mapped pages the free figure
        already counts, so a 64 GB Mac showed 70 GB available (B-1).
        """
        if engine is None:
            return 0
        pid_getter = getattr(engine, "process_pid", None)
        pid = pid_getter() if callable(pid_getter) else None
        if not isinstance(pid, int):
            return 0
        try:
            import psutil

            from backend_service.helpers.memory_gate import child_pids, process_footprint_bytes

            processes = [pid, *child_pids(pid)]
        except Exception:
            return 0
        total = 0
        for each in processes:
            try:
                total += max(int(psutil.Process(each).memory_info().rss), process_footprint_bytes(each))
            except Exception:
                continue
        return total

    def _held_bytes(self, engine: BaseInferenceEngine | None, info: LoadedModelInfo) -> int:
        """What unloading this model gives back: its processes' measured memory, or its weights' size on disk for an
        engine with no process to read."""
        measured = self._engine_resident_bytes(engine)
        return measured if measured > 0 else self._model_resident_bytes(info)

    @staticmethod
    def _in_use_bytes() -> int | None:
        """Memory in use now (total less the macOS-corrected available figure); None when it can't be read. Loaded
        models are part of it, so no model can give back more than this."""
        try:
            import psutil

            from backend_service.helpers.memory_gate import available_memory_gb

            memory = psutil.virtual_memory()
            return max(0, int(memory.total - available_memory_gb(memory.total, memory.available) * 1024 ** 3))
        except Exception:
            return None

    def _at_most_in_use(self, total: int) -> int:
        in_use = self._in_use_bytes()
        return total if in_use is None else min(total, in_use)

    def _memory_budget_bytes(self) -> int | None:
        """Free memory after OS headroom, in bytes; ``None`` when it can't be read.

        Models already loaded (active or warm) are part of used memory, so
        this is what a new load can still take without unloading anything.
        Uses the same macOS-corrected available figure as the memory gates.
        """
        try:
            import psutil

            from backend_service.helpers.memory_gate import available_memory_gb

            memory = psutil.virtual_memory()
            available = int(available_memory_gb(memory.total, memory.available) * 1024 ** 3)
        except Exception:
            return None
        return max(0, available - self.WARM_POOL_MEMORY_HEADROOM_BYTES)

    def reclaimable_model_bytes(self) -> int:
        """Memory held by the active and warm chat models that a new load can take back.

        Loading another model parks or unloads the active one and evicts warm
        ones as needed (see ``_make_room_keeping_active``), so for a load-time
        memory check their memory counts as available.
        """
        return self._at_most_in_use(sum(self._held_bytes(engine, info) for engine, info in self._resident_pairs()))

    def _resident_pairs(self) -> list[tuple[Any, LoadedModelInfo]]:
        """The active model and the warm ones, each engine once (B0229: an engine is never counted twice)."""
        pairs = [(self.engine, self.loaded_model)] if self.loaded_model is not None else []
        pairs += list(self._warm_pool.values())
        seen: set[int] = set()
        unique = []
        for engine, info in pairs:
            if id(engine) not in seen:
                seen.add(id(engine))
                unique.append((engine, info))
        return unique

    def reclaimable_ram_bytes(self) -> int:
        """System memory the active and warm chat models hold that a new chat load takes back. A llama.cpp server
        that measured its card memory (``card_bytes``) keeps its weights on the card, so only its resident set
        counts; the file size would credit the RAM with a model that lives in VRAM. Others count as in
        ``reclaimable_model_bytes``."""
        total = 0
        for engine, info in self._resident_pairs():
            on_card = isinstance(getattr(engine, "card_bytes", 0), int) and getattr(engine, "card_bytes", 0) > 0
            total += self._engine_resident_bytes(engine) if on_card else self._held_bytes(engine, info)
        return self._at_most_in_use(total)

    def reclaimable_card_bytes(self) -> int:
        """Card memory held by the active and warm chat models that a new load can take back, as each llama.cpp
        server measured it at start (``card_bytes``); 0 for engines that do not record it."""
        engines = [self.engine] if self.loaded_model is not None else []
        engines += [engine for engine, _info in self._warm_pool.values()]
        values = (getattr(engine, "card_bytes", 0) for engine in engines)
        return sum(value for value in values if isinstance(value, int) and value > 0)

    def _pop_oldest_warm_entry(self) -> int:
        """Unload the oldest warm model; return roughly how many bytes that frees."""
        if not self._warm_pool:
            return 0
        oldest_key = next(iter(self._warm_pool))
        old_engine, old_info = self._warm_pool.pop(oldest_key)
        freed = self._held_bytes(old_engine, old_info)
        try:
            old_engine.unload_model()
        except Exception:
            pass
        _events.emit_unloaded(self.events, old_info, "memory", message="Unloaded to make room.")
        return freed

    def _make_room_keeping_active(self, required_free_bytes: int) -> bool:
        """Evict warm models until the incoming load fits; False if the active one must go too.

        Applies the count cap first (MAX_WARM_MODELS, leaving a slot for the
        model being parked). Then, while the incoming model needs more than is
        free, unloads the oldest warm model and counts what it frees. Loaded
        models are already in used memory, so they are counted once; the old
        check compared them against free memory, which counts them twice and
        dropped warm models far too eagerly.
        """
        while len(self._warm_pool) >= self.MAX_WARM_MODELS:
            self._pop_oldest_warm_entry()
        free = self._memory_budget_bytes()
        if free is None:
            return True
        while self._warm_pool and free < required_free_bytes:
            free += self._pop_oldest_warm_entry()
        return free >= required_free_bytes

    @_events.traced_load
    def load_model(self, **kwargs: Any) -> LoadedModelInfo:
        # FU-030: the dropped ChaosEngine and RotorQuant ids load as TurboQuant, and say so, on every engine.
        if isinstance(kwargs.get("cache_strategy"), str):
            from cache_compression import registry as _strategy_registry

            kwargs["cache_strategy"] = _strategy_registry.resolve_legacy_id(kwargs["cache_strategy"])
        key = self._warm_pool_key(
            model_ref=kwargs["model_ref"],
            runtime_target=kwargs.get("runtime_target"),
            path=kwargs.get("path"),
            cache_strategy=kwargs.get("cache_strategy", "native"),
            cache_bits=kwargs.get("cache_bits", 0),
            fp16_layers=kwargs.get("fp16_layers", 0),
            fused_attention=kwargs.get("fused_attention", False),
            fit_model_in_memory=kwargs.get("fit_model_in_memory", True),
            context_tokens=kwargs.get("context_tokens", 32768),
            speculative_decoding=kwargs.get("speculative_decoding", False),
            moe_cpu_layers=kwargs.get("moe_cpu_layers"),
            vision=kwargs.get("vision", False),
        )
        self._latest_load_key = key
        waited = False
        if not self._load_lock.acquire(timeout=0.2):
            waited = True
            if self._inflight_load_key not in (None, key):
                self._abort_inflight_load()
            self._load_lock.acquire()
        try:
            if self._latest_load_key != key:
                raise RuntimeError("A newer load request replaced this one.")
            # A repeat of the request that just finished loading is already served;
            # a request that did not have to wait is a deliberate reload.
            if waited and self.loaded_model is not None and self._loaded_key == key:
                return self.loaded_model
            self._load_aborted.clear()
            self._inflight_load_key = key
            try:
                loaded = self._load_model_locked(**kwargs)
            finally:
                self._inflight_load_key = None
                self._load_thread = None
                if self._checks_in_background and _kept_answer_is_old():
                    self.start_capability_probe()
            self._loaded_key = key
            return loaded
        finally:
            self._load_lock.release()

    def cancel_load(self) -> bool:
        """End the load in flight, and any waiting behind it. False when nothing is loading."""
        if self._inflight_load_key is None:
            return False
        self._latest_load_key = None
        self._abort_inflight_load()
        return True

    def _abort_inflight_load(self) -> None:
        """Make the load in flight fail now by ending its engine's process, with all that has started. It is never taken
        away here: the load clears up after it, and only then may the next one measure the free memory."""
        self._load_aborted.set()
        process = getattr(getattr(self.engine, "worker", None) or self.engine, "process", None)
        if process is None:
            return  # not started yet: the load looks at the event
        for program in (process, *children_of(process)):
            with suppress(OSError, psutil.Error):  # already gone
                program.kill()

    def _load_model_locked(
        self,
        *,
        model_ref: str,
        model_name: str | None = None,
        canonical_repo: str | None = None,
        source: str = "catalog",
        backend: str = "auto",
        path: str | None = None,
        runtime_target: str | None = None,
        cache_strategy: str = "native",
        cache_bits: int = 0,
        fp16_layers: int = 0,
        fused_attention: bool = False,
        fit_model_in_memory: bool = True,
        context_tokens: int = 32768,
        speculative_decoding: bool = False,
        tree_budget: int = 0,
        keep_warm_previous: bool = True,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
        moe_cpu_layers: int | None = None,
        vision: bool = False,
    ) -> LoadedModelInfo:
        _events.emit_resolving(self, model_ref=model_ref, model_name=model_name, cache_strategy=cache_strategy)
        self._take_kept_answer()
        self._loading_progress = None
        self._loading_log_tail = []

        def _internal_progress(progress: dict[str, Any]) -> None:
            try:
                self._loading_progress = dict(progress)
                msg = progress.get("message")
                phase = progress.get("phase")
                if msg or phase:
                    line = f"[{phase}] {msg}" if phase and msg else str(msg or phase)
                    self._loading_log_tail.append(line)
                    if len(self._loading_log_tail) > 5:
                        self._loading_log_tail = self._loading_log_tail[-5:]
            except Exception:
                pass
            if progress_callback is not None:
                try:
                    progress_callback(progress)
                except Exception:
                    pass
        resolved_name = self._display_name(model_ref, model_name=model_name, path=path)
        requested_identity = self._model_identity(
            model_ref=model_ref,
            runtime_target=runtime_target,
            path=path,
        )
        incoming_load_bytes = self._target_resident_bytes(
            path=path,
            runtime_target=runtime_target,
        )

        # Check warm pool first — instant switch if the exact runtime profile is cached
        pool_key = self._warm_pool_key(
            model_ref=model_ref,
            runtime_target=runtime_target,
            path=path,
            cache_strategy=cache_strategy,
            cache_bits=cache_bits,
            fp16_layers=fp16_layers,
            fused_attention=fused_attention,
            fit_model_in_memory=fit_model_in_memory,
            context_tokens=context_tokens,
            speculative_decoding=speculative_decoding,
            moe_cpu_layers=moe_cpu_layers,
            vision=vision,
        )
        cached = self._warm_pool.pop(pool_key, None)
        if cached is not None and has_ended(cached[0]):
            # Its process ended by itself, before it was parked or since: nothing is loaded in it, so load anew.
            try:
                cached[0].unload_model()
            except Exception:
                pass
            _events.emit_unloaded(self.events, cached[1], "error")
            cached = None
        if cached is not None:
            cached_engine, cached_info = cached
            self._purge_warm_entries_for_identity(requested_identity)
            self._park_active_engine_or_unload(
                requested_identity=requested_identity,
                keep_warm_previous=keep_warm_previous,
                incoming_engine=cached_engine,
            )
            self.engine = cached_engine
            self.loaded_model = cached_info
            if canonical_repo is not None:
                self.loaded_model.canonicalRepo = canonical_repo
            self.runtime_note = cached_info.runtimeNote
            self.prune_stale_backend_children()
            return cached_info

        wanted: dict[str, Any] = dict(
            backend=backend,
            runtime_target=runtime_target,
            path=path,
            model_ref=model_ref,
            canonical_repo=canonical_repo,
            speculative_decoding=speculative_decoding,
            cache_strategy=cache_strategy,
        )
        try:
            selected_engine = self._select_engine(**wanted)
        except RuntimeError:
            if not self._checked_beside_this_load() and not _kept_answer_is_old():
                raise
            # The engine may have been installed since: by hand, or a moment ago in Setup.
            self.refresh_capabilities()
            selected_engine = self._select_engine(**wanted)

        if isinstance(selected_engine, TensorFoldEngine):
            # TensorFold sizes its memory budget from physical RAM and its
            # models run to 100+ GB, so nothing else may stay resident.
            keep_warm_previous = False
            self.clear_warm_pool()

        # Never keep multiple warm copies of the same logical model under
        # different runtime profiles; that just burns extra RAM.
        self._purge_warm_entries_for_identity(requested_identity)
        self._park_active_engine_or_unload(
            requested_identity=requested_identity,
            keep_warm_previous=keep_warm_previous,
            required_free_bytes=incoming_load_bytes,
            incoming_engine=selected_engine,
        )

        self.engine = selected_engine
        _events.emit_loading(
            self, engine=selected_engine, model_ref=model_ref, model_name=resolved_name,
            cache_strategy=cache_strategy, weights_bytes=incoming_load_bytes,
        )
        _load_kwargs: dict[str, Any] = dict(
            model_ref=model_ref,
            model_name=resolved_name,
            canonical_repo=canonical_repo,
            source=source,
            backend=self.engine.engine_name,
            path=path,
            runtime_target=runtime_target,
            cache_strategy=cache_strategy,
            cache_bits=cache_bits,
            fp16_layers=fp16_layers,
            fused_attention=fused_attention,
            fit_model_in_memory=fit_model_in_memory,
            context_tokens=context_tokens,
            speculative_decoding=speculative_decoding,
            tree_budget=tree_budget,
            progress_callback=_internal_progress,
        )
        if isinstance(self.engine, LlamaCppEngine):
            # Only the llama.cpp engine keeps mixture-of-experts weights in system RAM (FU-550).
            _load_kwargs["moe_cpu_layers"] = moe_cpu_layers
            # And only it loads a vision projector beside the model (--mmproj), when the Vision setting is on.
            _load_kwargs["vision"] = vision
        selected_engine.abort_event = self._load_aborted
        try:
            if self._load_aborted.is_set():  # while the last model was put away
                raise RuntimeError("Model load cancelled.")
            loaded = self.engine.load_model(**_load_kwargs)
        except RuntimeError as _startup_exc:
            if self._load_aborted.is_set():
                self.loaded_model = None
                self.runtime_note = None
                self._loading_progress = None
                self._loading_log_tail = []
                self.prune_stale_backend_children()
                raise RuntimeError("Model load cancelled.") from _startup_exc
            # An accelerator engine's startup failure → fall back to the
            # standard MLX worker (see ``_startup_fallback_label``).
            fallback_from = self._startup_fallback_label(
                self.engine,
                model_ref=model_ref,
                canonical_repo=canonical_repo,
                runtime_target=runtime_target,
                path=path,
            )
            if fallback_from is not None:
                fallback = (
                    LlamaCppEngine(self.capabilities)
                    if isinstance(self.engine, SplashEngine)
                    else MLXWorkerEngine(self.capabilities)
                )
                fallback.abort_event = self._load_aborted
                self.engine = fallback
                _load_kwargs["backend"] = fallback.engine_name
                try:
                    loaded = self.engine.load_model(**_load_kwargs)
                    loaded.runtimeNote = _append_runtime_note(
                        loaded.runtimeNote,
                        f"{fallback_from} startup failed ({_startup_exc}); using "
                        f"{'llama.cpp' if fallback_from == 'Splash' else 'standard MLX'}.",
                    )
                except Exception as fallback_exc:
                    self.loaded_model = None
                    self.runtime_note = None
                    self._loading_progress = None
                    self._loading_log_tail = []
                    self.prune_stale_backend_children()
                    if self._load_aborted.is_set():
                        raise RuntimeError("Model load cancelled.") from fallback_exc
                    raise
            else:
                self.loaded_model = None
                self.runtime_note = None
                self._loading_progress = None
                self._loading_log_tail = []
                self.prune_stale_backend_children()
                raise
        except Exception:
            self.loaded_model = None
            self.runtime_note = None
            self._loading_progress = None
            self._loading_log_tail = []
            self.prune_stale_backend_children()
            raise

        if self._load_aborted.is_set():
            # Cancelled after the engine finished starting: do not leave the unwanted model loaded.
            try:
                self.engine.unload_model()
            except Exception:  # noqa: BLE001
                pass
            self.loaded_model = None
            self.runtime_note = None
            self._loading_progress = None
            self._loading_log_tail = []
            self.prune_stale_backend_children()
            raise RuntimeError("Model load cancelled.")

        self.loaded_model = loaded
        self.runtime_note = loaded.runtimeNote
        self._loading_progress = None
        self._loading_log_tail = []
        self.prune_stale_backend_children()
        return loaded

    def update_profile(
        self,
        *,
        canonical_repo: str | None = None,
        cache_strategy: str,
        cache_bits: int,
        fp16_layers: int,
        fused_attention: bool,
    ) -> LoadedModelInfo:
        if self.loaded_model is None or self.engine is None:
            raise RuntimeError("No model is loaded.")
        if not isinstance(self.engine, MLXWorkerEngine):
            raise RuntimeError("In-place profile updates are only supported by the MLX runtime.")

        loaded = self.engine.update_profile(
            canonical_repo=canonical_repo,
            cache_strategy=cache_strategy,
            cache_bits=cache_bits,
            fp16_layers=fp16_layers,
            fused_attention=fused_attention,
        )
        self.loaded_model = loaded
        self.runtime_note = loaded.runtimeNote
        self._purge_warm_entries_for_identity(self._model_identity_for_loaded(loaded))
        self.prune_stale_backend_children()
        return loaded

    def loading_progress(self) -> tuple[dict[str, Any] | None, list[str]]:
        return self._loading_progress, list(self._loading_log_tail)

    def unload_model(self, reason: str = "user") -> None:
        """``reason`` goes to the model events log (``model_events.UNLOAD_REASONS``)."""
        self._latest_load_key = None  # queued loads give up instead of reloading
        if not self._load_lock.acquire(timeout=0.2):
            self._abort_inflight_load()
            self._load_lock.acquire()
        try:
            self.engine.unload_model()
            _events.emit_unloaded(self.events, self.loaded_model, reason)
            self.loaded_model = None
            self._loaded_key = None
            self.runtime_note = None
            self.prune_stale_backend_children()
        finally:
            self._load_lock.release()

    @uses_chat_model
    @_events.traced_generation
    def generate(
        self,
        *,
        prompt: str,
        history: list[dict[str, Any]],
        system_prompt: str | None,
        max_tokens: int,
        temperature: float,
        images: list[str] | None = None,
        tools: list[dict[str, Any]] | None = None,
        engine: BaseInferenceEngine | None = None,
        thinking_mode: str | None = None,
        samplers: dict[str, Any] | None = None,
        reasoning_effort: str | None = None,
        json_schema: dict[str, Any] | None = None,
    ) -> GenerationResult:
        if self.loaded_model is None:
            raise RuntimeError("Load a model before sending prompts.")

        target_engine = engine or self.engine
        guard = guard_chat_request(
            engine=self.loaded_model.engine,
            vision_enabled=self.loaded_model.visionEnabled,
            images=images,
            samplers=samplers,
            json_schema=json_schema,
            tools=tools,
        )
        result = target_engine.generate(
            prompt=prompt,
            history=history,
            system_prompt=system_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            images=guard.images,
            tools=guard.tools,
            thinking_mode=thinking_mode,
            samplers=guard.samplers,
            reasoning_effort=reasoning_effort,
            json_schema=guard.jsonSchema,
        )
        if result.runtimeNote is None:
            result.runtimeNote = self.runtime_note
        notes = list(guard.notes)
        if (
            guard.jsonSchema
            and not result.text.strip()
            and not result.tool_calls
            and self.loaded_model.engine == "llama.cpp"
        ):
            # A reasoning model under a JSON grammar can answer with nothing at all; ask for the
            # JSON in words instead and say so.
            retry = target_engine.generate(
                prompt=prompt,
                history=history,
                system_prompt=schema_fallback_prompt(system_prompt, guard.jsonSchema),
                max_tokens=max_tokens,
                temperature=temperature,
                images=guard.images,
                tools=guard.tools,
                thinking_mode=thinking_mode,
                samplers=guard.samplers,
                reasoning_effort=reasoning_effort,
                json_schema=None,
            )
            if retry.text.strip():
                retry.text = strip_json_fence(retry.text)
                retry.runtimeNote = merge_notes(retry.runtimeNote or self.runtime_note, [*guard.notes, SCHEMA_FALLBACK_NOTE])
                return retry
        if not result.text.strip() and not result.tool_calls:
            empty_note = empty_reply_note(
                completion_tokens=result.completionTokens,
                finish_reason=result.finishReason,
                had_reasoning=False,
                json_schema=guard.jsonSchema,
            )
            if empty_note:
                notes.append(empty_note)
        result.runtimeNote = merge_notes(result.runtimeNote, notes)
        return result

    @uses_chat_model
    @_events.traced_stream
    def stream_generate(
        self,
        *,
        prompt: str,
        history: list[dict[str, Any]],
        system_prompt: str | None,
        max_tokens: int,
        temperature: float,
        images: list[str] | None = None,
        tools: list[dict[str, Any]] | None = None,
        engine: BaseInferenceEngine | None = None,
        thinking_mode: str | None = None,
        samplers: dict[str, Any] | None = None,
        reasoning_effort: str | None = None,
        json_schema: dict[str, Any] | None = None,
    ) -> Iterator[StreamChunk]:
        if self.loaded_model is None:
            raise RuntimeError("Load a model before sending prompts.")

        target_engine = engine or self.engine
        guard = guard_chat_request(
            engine=self.loaded_model.engine,
            vision_enabled=self.loaded_model.visionEnabled,
            images=images,
            samplers=samplers,
            json_schema=json_schema,
            tools=tools,
        )
        saw_text = False
        saw_reasoning = False
        for chunk in target_engine.stream_generate(
            prompt=prompt,
            history=history,
            system_prompt=system_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            images=guard.images,
            tools=guard.tools,
            thinking_mode=thinking_mode,
            samplers=guard.samplers,
            reasoning_effort=reasoning_effort,
            json_schema=guard.jsonSchema,
        ):
            saw_text = saw_text or bool(chunk.text)
            saw_reasoning = saw_reasoning or bool(chunk.reasoning)
            if chunk.done:
                notes = list(guard.notes)
                if (
                    not saw_text
                    and guard.jsonSchema
                    and self.loaded_model.engine == "llama.cpp"
                ):
                    retry = target_engine.generate(
                        prompt=prompt,
                        history=history,
                        system_prompt=schema_fallback_prompt(system_prompt, guard.jsonSchema),
                        max_tokens=max_tokens,
                        temperature=temperature,
                        images=guard.images,
                        tools=guard.tools,
                        samplers=guard.samplers,
                        reasoning_effort=reasoning_effort,
                        json_schema=None,
                    )
                    if retry.text.strip():
                        saw_text = True
                        notes.append(SCHEMA_FALLBACK_NOTE)
                        yield StreamChunk(text=strip_json_fence(retry.text))
                        chunk.finish_reason = retry.finishReason or chunk.finish_reason
                        chunk.completion_tokens += retry.completionTokens
                        chunk.total_tokens += retry.completionTokens
                if not saw_text:
                    empty_note = empty_reply_note(
                        completion_tokens=chunk.completion_tokens,
                        finish_reason=chunk.finish_reason,
                        had_reasoning=saw_reasoning,
                        json_schema=guard.jsonSchema,
                    )
                    if empty_note:
                        notes.append(empty_note)
                chunk.runtime_note = merge_notes(chunk.runtime_note, notes)
            yield chunk

    def extract_gguf_metadata(self, path: str) -> dict[str, Any]:
        code, payload, message = _json_subprocess(
            [self.capabilities.pythonExecutable, "-m", "backend_service.mlx_worker", "gguf-metadata", path],
            timeout=15.0,
        )
        if code != 0 or payload is None:
            raise RuntimeError(message or "Failed to read GGUF metadata.")
        return payload

    def _run_converter(self, command: list[str], env: dict[str, str]) -> subprocess.CompletedProcess:
        """Run ``mlx_lm convert``, keep a handle on it so ``cancel_conversion`` can stop it, and report its progress."""
        from backend_service.inference.conversion_progress import ConverterWatch, run_watched
        from backend_service.progress import CONVERSION_PROGRESS

        process = subprocess.Popen(
            command,
            cwd=str(WORKSPACE_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            # The converter's "[INFO]" lines are the phase signal: without this they sit in its buffer until it exits.
            env={**env, "PYTHONUNBUFFERED": "1"},
        )
        self._convert_process = process
        output_dir, expected_bytes = getattr(self, "_convert_watch_target", (None, None))
        watch = ConverterWatch(CONVERSION_PROGRESS, output_dir=output_dir, expected_bytes=expected_bytes)
        try:
            stdout, stderr = run_watched(process, watch, timeout=3600)
        finally:
            self._convert_process = None
        return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)

    def _run_quality_probe(self, model_path: str, env: dict[str, str]) -> subprocess.CompletedProcess:
        """Score one model in a process of its own; ``cancel_conversion`` can stop it like the converter."""
        command = [self.capabilities.pythonExecutable, "-m", "backend_service.inference.conversion_quality", model_path]
        process = subprocess.Popen(
            command,
            cwd=str(WORKSPACE_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        self._convert_process = process
        try:
            stdout, stderr = process.communicate(timeout=900)
        except subprocess.TimeoutExpired:
            process.kill()
            stdout, stderr = process.communicate()
            return subprocess.CompletedProcess(command, -9, stdout, "The measurement ran past 15 minutes and was stopped.")
        finally:
            self._convert_process = None
        return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)

    def _measure_conversion_quality(
        self,
        *,
        source_dir: str | None,
        output_dir: str,
        env: dict[str, str],
    ) -> dict[str, Any]:
        """Perplexity of the converted model against the source on the same short sample, or why it was not measured.

        The conversion itself is finished and kept whatever happens here.
        """
        from backend_service.inference import conversion_quality as quality
        from backend_service.progress import CONVERSION_PROGRESS

        try:
            import psutil

            available: int | None = int(psutil.virtual_memory().available)
        except Exception:  # noqa: BLE001 - no reading means no measurement, never a failed conversion
            available = None
        skipped = quality.quality_plan(source_dir, output_dir, available)
        if skipped is not None:
            return skipped
        CONVERSION_PROGRESS.set_phase("measuring", "Measuring quality on a short text sample")
        measured: list[float] = []
        # The converted model first: it is the smaller one, and a failure there says the most.
        for index, (label, path) in enumerate((("converted model", output_dir), ("source", str(source_dir)))):
            CONVERSION_PROGRESS.set_step(index, 2)
            stopped = "Stopped by Cancel before the measurement finished. The converted model was kept."
            if getattr(self, "_convert_cancel_requested", False):
                return quality.quality_skipped(stopped)
            try:
                completed = self._run_quality_probe(path, env)
            except OSError as exc:
                return quality.quality_skipped(f"The measurement could not start: {exc}")
            if getattr(self, "_convert_cancel_requested", False):
                return quality.quality_skipped(stopped)
            value = quality.parse_measurement(completed.stdout or "") if completed.returncode == 0 else None
            if value is None:
                detail = _summarise_convert_failure(completed.stderr or "", "", completed.returncode or 1)
                return quality.quality_skipped(f"The {label} could not be scored: {detail[:300]}")
            measured.append(value)
        CONVERSION_PROGRESS.set_step(2, 2)
        return quality.quality_summary(source_perplexity=measured[1], converted_perplexity=measured[0])

    def cancel_conversion(self) -> bool:
        """Stop the conversion in progress, if there is one. True when one was told to stop.

        The request counts from the first pre-flight check on, not only once the
        converter process exists: a cancel that arrives early stops the run
        before the process is started.
        """
        if not getattr(self, "_convert_active", False):
            return False
        self._convert_cancel_requested = True
        from backend_service.progress import CONVERSION_PROGRESS

        CONVERSION_PROGRESS.request_cancel()
        process = getattr(self, "_convert_process", None)
        if process is not None and process.poll() is None:
            process.terminate()
        return True

    def convert_model(
        self,
        *,
        source_ref: str | None,
        source_path: str | None,
        output_path: str | None,
        hf_repo: str | None,
        quantize: bool,
        q_bits: int,
        dtype: str,
        q_group_size: int = 64,
        measure_quality: bool = False,
    ) -> dict[str, Any]:
        from backend_service.progress import CONVERSION_PROGRESS

        self._convert_cancel_requested = False
        self._convert_active = True
        self._convert_watch_target = (None, None)
        CONVERSION_PROGRESS.begin(run_label=source_path or source_ref, phase="preparing", message="Checking the source")
        try:
            return self._convert_model(
                source_ref=source_ref,
                source_path=source_path,
                output_path=output_path,
                hf_repo=hf_repo,
                quantize=quantize,
                q_bits=q_bits,
                dtype=dtype,
                q_group_size=q_group_size,
                measure_quality=measure_quality,
            )
        finally:
            self._convert_active = False
            CONVERSION_PROGRESS.finish()

    def _convert_model(
        self,
        *,
        source_ref: str | None,
        source_path: str | None,
        output_path: str | None,
        hf_repo: str | None,
        quantize: bool,
        q_bits: int,
        dtype: str,
        q_group_size: int = 64,
        measure_quality: bool = False,
    ) -> dict[str, Any]:
        self.refresh_capabilities(force=True)
        if not self.capabilities.converterAvailable:
            raise RuntimeError(self.capabilities.mlxMessage or "MLX conversion is unavailable in this environment.")

        resolved_hf_repo = hf_repo
        gguf_metadata: dict[str, Any] | None = None
        source_label = source_path or source_ref or "model"

        # --hf-path accepts either a valid `owner/name` HF repo identifier
        # OR a local directory/file path. Figure out which one to hand to
        # mlx_lm.convert based on what the caller actually gave us.
        hf_path_arg: str | None = None
        size_source: str | None = _resolve_local_model_dir(source_path) if source_path else None

        if source_path and not _looks_like_gguf(source_path) and not Path(source_path).expanduser().exists():
            raise RuntimeError(
                f"Source path not found: {source_path}. Pick the model again "
                f"from the library, or enter a Hugging Face repo instead."
            )

        if source_path and _looks_like_gguf(source_path):
            # HF cache layouts point at the repo root, not the .gguf file.
            # Resolve to the concrete .gguf before reading metadata so
            # extract_gguf_metadata never gets handed a directory.
            resolved_gguf_file = _resolve_gguf_path(source_path, source_ref) or source_path
            size_source = resolved_gguf_file  # the one weights file, not the cache folder around it
            try:
                gguf_metadata = self.extract_gguf_metadata(resolved_gguf_file)
            except Exception as exc:
                raise RuntimeError(
                    f"Could not read GGUF metadata from {resolved_gguf_file}: {exc}"
                ) from exc
            if resolved_hf_repo is None:
                resolved_hf_repo = gguf_metadata.get("baseModelRepo")
            if resolved_hf_repo is None:
                raise RuntimeError(
                    "GGUF-to-MLX conversion needs a base Hugging Face model repo. "
                    "Either pick a source that includes base-model metadata in "
                    "its GGUF header, or provide `hfRepo` explicitly in the "
                    "Conversion page."
                )
            hf_path_arg = library_snapshot_for_repo(resolved_hf_repo) or resolved_hf_repo
        elif source_path and Path(source_path).exists():
            # Local directory or file (Transformers/HF cache) — hand the
            # path directly to mlx_lm, which accepts local paths for
            # --hf-path. This avoids mis-using the library item's display
            # name as an HF repo identifier (which fails auth at the hub).
            # A Hugging Face cache folder is resolved to its snapshot.
            hf_path_arg = _resolve_local_model_dir(source_path)
            if resolved_hf_repo is None:
                resolved_hf_repo = source_ref  # purely for display / logs
        elif resolved_hf_repo is None:
            if source_ref and "/" in source_ref:
                resolved_hf_repo = source_ref
                hf_path_arg = library_snapshot_for_repo(source_ref) or source_ref
            else:
                raise RuntimeError(
                    "Conversion source is not a valid target. Provide a "
                    "`owner/name` Hugging Face repo identifier, a local "
                    "model directory, or a GGUF file."
                )
        else:
            hf_path_arg = resolved_hf_repo

        # Sanity-check the HF repo format when we're actually hitting the
        # hub. Catches the common bug of passing a bare model name (e.g.
        # "GLM-4.7-Flash-MLX-6bit") as a repo id.
        if hf_path_arg and not Path(hf_path_arg).exists() and "/" not in hf_path_arg:
            raise RuntimeError(
                f"'{hf_path_arg}' is not a valid Hugging Face repository "
                f"identifier (expected `owner/name`) and no local path "
                f"with that name exists. If this is a local model, make "
                f"sure the library entry has the correct on-disk path."
            )

        # Fail fast if the resolved HF repo is a GGUF-only mirror (e.g.
        # `mistralai/Devstral-Small-2507_gguf` or anything ending in
        # `-GGUF`). mlx_lm.convert requires `config.json` + safetensors,
        # which GGUF-only repos don't have. Without this check, mlx_lm
        # downloads the snapshot then crashes with
        # `FileNotFoundError: config.json`. Point the user at the base
        # Transformers repo instead.
        def _looks_gguf_only_repo(repo: str) -> bool:
            lowered = repo.lower()
            return lowered.endswith("_gguf") or lowered.endswith("-gguf") or "/gguf-" in lowered

        if (
            hf_path_arg
            and not Path(hf_path_arg).exists()
            and "/" in hf_path_arg
            and _looks_gguf_only_repo(hf_path_arg)
        ):
            base_hint = gguf_metadata.get("baseModelRepo") if gguf_metadata else None
            suggestion = (
                f" Try the base Transformers repo '{base_hint}' instead."
                if base_hint and not _looks_gguf_only_repo(base_hint)
                else ""
            )
            raise RuntimeError(
                f"'{hf_path_arg}' looks like a GGUF-only Hugging Face repo, "
                f"but MLX conversion needs the original Transformers checkpoint "
                f"(config.json + safetensors). GGUF repos only contain quantised "
                f"weights and cannot be re-converted to MLX.{suggestion}"
            )

        # Pre-flight architecture check. mlx_lm.convert will happily spend
        # 5+ minutes downloading 20+GB of weights before discovering the
        # model's architecture isn't supported. Catch it first by reading
        # config.json (cheap: one file, ~few KB) and matching model_type
        # against the set of supported model modules in the installed
        # mlx_lm version.
        preflight_model_type = _peek_hf_model_type(hf_path_arg, convert_env=os.environ.copy())
        if preflight_model_type:
            supported = _mlx_lm_supported_model_types(self.capabilities.pythonExecutable)
            if supported is not None and preflight_model_type not in supported:
                nearest = _nearest_supported_arch(preflight_model_type, supported)
                hint = f" The closest supported variant is '{nearest}'." if nearest else ""
                raise RuntimeError(
                    f"mlx-lm {self.capabilities.mlxLmVersion or 'installed'} does "
                    f"not support architecture '{preflight_model_type}'. Update "
                    f"mlx-lm (pip install -U mlx-lm) or pick a model with a "
                    f"supported architecture.{hint}"
                )

        # Resolve the output path to an ABSOLUTE location. A bare name like
        # "TESTCONVERSION-foo" would otherwise be relative to the backend's
        # cwd: the app's unpacked runtime, which an update removes. Bare
        # names land under ~/Models so they survive, ~ gets expanded, and
        # any explicit absolute path is left alone.
        if output_path:
            candidate = Path(output_path).expanduser()
            if not candidate.is_absolute():
                candidate = Path.home() / "Models" / output_path
            target_output = str(candidate.resolve(strict=False))
        else:
            target_output = _default_conversion_output(_conversion_source_name(source_label))

        # Free-space check before a run that loads the whole model: a full
        # disk used to end in a traceback and a half-written folder.
        needed_bytes = _estimate_conversion_output_bytes(
            hf_path_arg if hf_path_arg and Path(hf_path_arg).is_dir() else None,
            quantize=quantize,
            q_bits=q_bits,
            dtype=dtype,
        )
        free_bytes = _free_disk_bytes(target_output)
        if needed_bytes is not None and free_bytes is not None and free_bytes < needed_bytes:
            raise RuntimeError(
                f"Not enough free disk space for the converted model: about "
                f"{_bytes_to_gb(needed_bytes)} GB needed, {_bytes_to_gb(free_bytes)} GB free "
                f"for {target_output}. Free some space or choose another Output path."
            )
        output_existed = Path(target_output).exists()

        def _discard_partial_output() -> None:
            # Only a folder this run created; an existing folder is never touched.
            if not output_existed and Path(target_output).is_dir():
                import shutil
                shutil.rmtree(target_output, ignore_errors=True)

        command = [
            self.capabilities.pythonExecutable,
            "-m",
            "mlx_lm",
            "convert",
            "--hf-path",
            hf_path_arg,
            "--mlx-path",
            target_output,
        ]
        if quantize:
            command.append("--quantize")
            command.extend(["--q-bits", str(q_bits)])
            command.extend(["--q-group-size", str(q_group_size)])
        if dtype:
            command.extend(["--dtype", dtype])

        convert_env = os.environ.copy()
        for _tok_var in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
            _tok_val = os.environ.get(_tok_var)
            if _tok_val:
                convert_env[_tok_var] = _tok_val

        cancelled_message = f"Conversion cancelled. Nothing was kept at {target_output}."
        if getattr(self, "_convert_cancel_requested", False):
            raise RuntimeError(cancelled_message)
        # What the progress watcher measures: bytes in a folder this run creates (never one that was already there).
        self._convert_watch_target = (None if output_existed else target_output, needed_bytes)
        try:
            completed = self._run_converter(command, convert_env)
        except (OSError, subprocess.TimeoutExpired) as exc:
            _discard_partial_output()
            raise RuntimeError(str(exc)) from exc

        if completed.returncode != 0:
            _discard_partial_output()
            if getattr(self, "_convert_cancel_requested", False):
                raise RuntimeError(cancelled_message)
            detail = _summarise_convert_failure(completed.stderr or "", completed.stdout or "", completed.returncode)
            combined = ((completed.stderr or "") + "\n" + (completed.stdout or "")).lower()
            # Specific, low-false-positive markers only. The previous
            # version matched "token" anywhere, which triggered on every
            # tokenizer-related traceback and masked the real error.
            gated_markers = (
                "gatedrepoerror",
                "cannot access gated repo",
                "is a gated repository",
                "access to model",
                "access this repository",
                "401 client error",
                "403 client error",
                "unauthorized",
            )
            notfound_markers = (
                "repositorynotfounderror",
                "404 client error",
                "not found",
                "does not exist on",
            )
            safetensor_markers = (
                "no safetensors found",
                "no model.safetensors",
            )
            exists_markers = (
                "cannot save to the path",
                "already exists",
            )
            disk_full_markers = (
                "unable to write",
                "no space left on device",
            )
            # Without a token the Hub answers 401 for a repo that does not
            # exist, so the missing-repo error is checked before the gated one.
            if completed.returncode > 0 and (
                "repositorynotfounderror" in combined or "repository not found" in combined
            ):
                raise RuntimeError(
                    f"Hugging Face repository not found: {resolved_hf_repo}. "
                    f"Check the spelling and the owner prefix. If the repo is private "
                    f"or gated, accept its licence and set HF_TOKEN in Settings."
                )
            if completed.returncode > 0 and any(marker in combined for marker in disk_full_markers):
                raise RuntimeError(
                    f"Ran out of disk space while writing the converted model to "
                    f"{target_output}. Free some space or choose another Output path."
                )
            if completed.returncode < 0:
                raise RuntimeError(detail)
            if any(marker in combined for marker in gated_markers):
                raise RuntimeError(
                    f"This model is gated on Hugging Face. Accept the licence at "
                    f"https://huggingface.co/{resolved_hf_repo} and set HF_TOKEN in Settings, then retry."
                )
            if any(marker in combined for marker in notfound_markers):
                raise RuntimeError(
                    f"Hugging Face repository not found: {resolved_hf_repo}. "
                    f"Check the spelling / owner prefix, or provide a local path instead."
                )
            if any(marker in combined for marker in safetensor_markers):
                raise RuntimeError(
                    f"{resolved_hf_repo} has no safetensors weights available — "
                    f"mlx_lm can only convert from safetensors. Pick a different "
                    f"source (e.g. the upstream BF16 repo), not a GGUF-only or "
                    f"MLX-only mirror."
                )
            if any(marker in combined for marker in exists_markers):
                raise RuntimeError(
                    f"Output path already exists: {target_output}. Delete it "
                    f"or choose a different Output path and retry."
                )
            raise RuntimeError(detail or "mlx_lm.convert failed.")

        # Measured, not estimated: the two sizes on disk, and (when asked for) the perplexity of both models.
        source_bytes = _path_size_bytes(size_source) if size_source else 0
        output_bytes = _path_size_bytes(target_output)
        quality = (
            self._measure_conversion_quality(
                source_dir=hf_path_arg if hf_path_arg and Path(hf_path_arg).is_dir() else None,
                output_dir=target_output,
                env=convert_env,
            )
            if measure_quality
            else None
        )
        return {
            "sourceRef": source_ref,
            "sourcePath": source_path,
            "sourceLabel": _conversion_source_name(source_label),
            "hfRepo": resolved_hf_repo,
            "outputPath": target_output,
            "quantize": quantize,
            "qBits": q_bits,
            "qGroupSize": q_group_size,
            "dtype": dtype,
            "sourceSizeGb": _bytes_to_gb(source_bytes) if size_source else None,
            "outputSizeGb": _bytes_to_gb(output_bytes),
            # Source size over output size; None when either is unknown.
            "diskRatio": round(source_bytes / output_bytes, 2) if source_bytes > 0 and output_bytes > 0 else None,
            # None when the measurement was not asked for; otherwise "measured" with both perplexities,
            # or "skipped" with the reason.
            "quality": quality,
            "ggufMetadata": gguf_metadata,
            # Measured by the converter itself; None for a run without quantization.
            "bitsPerWeight": parse_bits_per_weight(completed.stdout or ""),
            "log": (completed.stdout or "").strip(),
        }

    def _load_or_unload_running(self) -> bool:
        if not self._load_lock.acquire(blocking=False):
            return True
        self._load_lock.release()
        return False

    def status(self, *, active_requests: int = 0, requests_served: int = 0) -> dict[str, Any]:
        forget_ended_engine(self)
        # A load moves engines between the warm pool and the active slot, and for a moment a worker it is about to use
        # is in neither, so this poll would stop it (SC-3). Every load and unload cleans up by itself at its end.
        if not self._load_or_unload_running():
            self.prune_stale_backend_children()
        self._expire_orphan_records()
        # Strip the internal monotonic timestamp before sending to the UI.
        public_orphans = [
            {key: value for key, value in record.items() if not key.startswith("_")}
            for record in self._recent_orphaned_workers
        ]
        return {
            "state": "loaded" if self.loaded_model is not None else "idle",
            "engine": self.engine.engine_name,
            "engineLabel": self.engine.engine_label,
            "loadedModel": self.loaded_model.to_dict() if self.loaded_model is not None else None,
            "warmModels": self.warm_models(),
            # Memory held by the active and warm chat models, so the image and
            # video estimates can count it.
            "residentModelGb": round(self.reclaimable_model_bytes() / 1024 ** 3, 1),
            "residentModelCount": len(self._resident_pairs()),
            "supportsGeneration": True,
            "serverReady": self.loaded_model is not None,
            "activeRequests": active_requests,
            "requestsServed": requests_served,
            "runtimeNote": self.runtime_note,
            "nativeBackends": self.capabilities.to_dict(),
            "recentOrphanedWorkers": public_orphans,
        }
