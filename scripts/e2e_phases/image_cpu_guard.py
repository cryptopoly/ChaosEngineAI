"""Phase 29: a CPU-only image load that cannot fit in RAM is refused, not run until the kernel kills the backend.

Runs on every host, with or without CUDA, and needs no backend: the rule is the one ``_ensure_pipeline`` applies when
the device is the CPU (``image_runtime.device.cpu_load_refusal``).

* **maths**: a small model fits, a big one is refused with both figures in the message, an NVIDIA host with CPU torch is
  told to install CUDA torch;
* **this host**: every image snapshot in the local Hugging Face cache is sized and answered for this machine's free RAM
  (informational: it reports what a CPU run would do here and never fails on a big model).

Called from ``scripts/e2e_test_suite.py`` as ``run(cap, suite)``.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

PHASE_KEY = 29
ROOT = Path(__file__).resolve().parents[2]


def _maths() -> tuple[str, str, dict[str, Any]]:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from backend_service.image_runtime.device import cpu_load_refusal

    if cpu_load_refusal(8, 16, False) is not None:
        return "fail", "8 GB of weights on 16 GB free were refused", {}
    big = cpu_load_refusal(60, 25, False)
    if not big or "66.7 GB" not in big or "25.0 GB" not in big:
        return "fail", f"60 GB of weights on 25 GB free: {big!r}", {}
    gpu = cpu_load_refusal(60, 25, True)
    if not gpu or "Install CUDA torch" not in gpu:
        return "fail", f"NVIDIA host with CPU torch: {gpu!r}", {}
    return "pass", "fits, refused with figures, and the CUDA torch hint all behave", {}


def _this_host() -> tuple[str, str, dict[str, Any]]:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import os

    from backend_service.helpers.memory_gate import snapshot_memory_signals
    from backend_service.image_runtime import moss_image
    from backend_service.image_runtime.device import cpu_held_gb, cpu_load_refusal

    hub = Path(os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE")
               or Path.home() / ".cache" / "huggingface" / "hub")
    free_gb = snapshot_memory_signals()[0]
    rows = []
    for snap in sorted(hub.glob("models--*/snapshots/*")) if hub.is_dir() else []:
        if not (snap / "model_index.json").is_file():
            continue
        repo = snap.parent.parent.name[8:].replace("--", "/")
        size = cpu_held_gb(snap, moss_image.PRECISION if moss_image.is_moss_repo(repo) else None)
        verdict = "refused" if cpu_load_refusal(size, free_gb, False) else "fits"
        rows.append(f"{repo}: {size:.0f} GB in memory, CPU run {verdict}")
    if not rows:
        return "skip", "no image snapshots in the local cache", {}
    return "pass", f"{free_gb:.0f} GB free; " + "; ".join(rows[:12]), {}


def run(cap: Any, suite: Any):
    phase = suite.PhaseResult(phase=PHASE_KEY, name="Image CPU memory guard")
    for name, fn in [
        ("CPU load refusal maths", _maths),
        ("what a CPU run would do for each cached image model on this host", _this_host),
    ]:
        phase.checks.append(suite._check(name, fn))
    fails = [c for c in phase.checks if c.status == "fail"]
    phase.status = "fail" if fails else ("skip" if all(c.status == "skip" for c in phase.checks) else "pass")
    return phase
