"""The app's own model processes: stops those that no engine uses any more, and one that the user picks.

``RuntimeController`` has a method for each of these. It holds the engines, the warm pool and the list of what was stopped.
"""

from __future__ import annotations

import os
import sys
import time
from typing import TYPE_CHECKING, Any

from backend_service.inference._utils import _now_label

if TYPE_CHECKING:
    from backend_service.inference.controller import RuntimeController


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
OWNED_PROCESS_MARKERS = (
    "mlx_worker", "llama-server", "/mtplx-venv/", "/tensorfold-venv/", "tensorfold-native", "/.chaosengine/splash/",
    "vllm.entrypoints.cli.main", "voice_worker.py", "music_worker.py", "/music-venv/", "/.chaosengine/ace-music/",
)


def tracked_process_pids(controller: RuntimeController) -> set[int]:
    tracked: set[int] = set()
    active_pid = controller.engine.process_pid() if controller.engine else None
    if active_pid:
        tracked.add(int(active_pid))
    for engine, _info in controller._warm_pool.values():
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


def prune_stale_backend_children(controller: RuntimeController, grace_seconds: float | None = None) -> None:
    grace = controller.ORPHAN_DETECTION_GRACE_SECONDS if grace_seconds is None else grace_seconds
    tracked = controller._tracked_process_pids()
    try:
        import psutil

        from backend_service.helpers.memory_gate import direct_child_pids

        # Only what this app started itself: a server it knows may have started its own engine, which lives on.
        children = direct_child_pids(os.getpid())
    except Exception:
        controller._expire_orphan_records()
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
        controller._recent_orphaned_workers = (pruned + controller._recent_orphaned_workers)[:8]

    controller._expire_orphan_records()


def stop_process(controller: RuntimeController, pid: int) -> dict[str, Any]:
    """Stop one process this app started that is not serving the loaded model.

    The loaded model's process is refused (unload the model instead), a parked
    warm model is evicted properly, and anything that is not a model process
    under this backend is refused, so the button cannot touch other programs.
    """
    active = controller.engine.process_pid() if controller.engine else None
    if active and int(active) == pid:
        raise ValueError("That process serves the loaded model. Unload the model instead.")
    with controller._pool_lock:
        warm_key = next(
            (key for key, (engine, _info) in controller._warm_pool.items() if engine.process_pid() == pid),
            None,
        )
        warm = controller._warm_pool.pop(warm_key) if warm_key is not None else None
    if warm is not None:
        try:
            warm[0].unload_model()
        except Exception:
            pass
        controller.prune_stale_backend_children(grace_seconds=0.0)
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
    if not owned or not any(marker in cmdline for marker in controller._OWNED_PROCESS_MARKERS):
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


def expire_orphan_records(controller: RuntimeController) -> None:
    if not controller._recent_orphaned_workers:
        return
    cutoff = time.monotonic() - controller.ORPHAN_RECORD_TTL_SECONDS
    controller._recent_orphaned_workers = [
        record
        for record in controller._recent_orphaned_workers
        if float(record.get("_detectedAtMono", 0.0)) >= cutoff
    ]
