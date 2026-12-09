"""Warm SeedVR2 worker: holds the 3B model and upscales one segment per ``generate`` request.

Runs from the image tool's venv (``~/.chaosengine/mflux-venv``, ``python -I``), never in the backend, and imports nothing
from ``backend_service``: the protocol loop is ``warm_worker_base.py`` and the ffmpeg decode and encode is
``quality_worker.process_segment``, both loaded by path. A ``generate`` request is ``seedvr2.worker_request``. The model
(mflux's ``SeedVR2``, MLX) takes one picture at a time, so ``SeedVR2Model`` writes each frame to a temporary PNG, runs
the one-step model with a fixed seed (the same noise on every frame keeps neighbours alike), and resizes the answer to
the exact target.
"""

from __future__ import annotations

import gc
import importlib.util
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

_HERE = Path(__file__).resolve().parent
SEED = 1


def _load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SeedVR2Model:
    """mflux's SeedVR2 3B. Needs the image tool's venv; the weights folder holds the model and its VAE."""

    def __init__(self, weights: str) -> None:
        import mlx.core as mx  # noqa: PLC0415
        from mflux.models.common.config.model_config import ModelConfig  # noqa: PLC0415
        from mflux.models.seedvr2.variants.upscale.seedvr2 import SeedVR2  # noqa: PLC0415

        self.mx = mx
        self.model = SeedVR2(quantize=None, model_path=str(weights), model_config=ModelConfig.seedvr2_3b())

    def __call__(self, frames: Any, size: tuple[int, int], padded: tuple[int, int],
                 progress: Callable[[float], None] | None = None) -> Any:
        import numpy as np  # noqa: PLC0415
        from PIL import Image  # noqa: PLC0415

        width, height = size
        count = int(frames.shape[0])
        out = np.empty((count, height, width, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory(prefix="seedvr2-") as folder:
            path = Path(folder) / "frame.png"
            for index in range(count):
                Image.fromarray(np.ascontiguousarray(frames[index])).save(path)
                made = self.model.generate_image(seed=SEED, image_path=path, resolution=min(width, height)).image
                made = made.convert("RGB")
                if made.size != (width, height):
                    made = made.resize((width, height), Image.Resampling.LANCZOS)
                out[index] = np.asarray(made, dtype=np.uint8)
                if progress is not None:
                    progress((index + 1) / count)
        return out

    def vram_peak_gb(self) -> float | None:
        try:
            return round(self.mx.get_peak_memory() / 2**30, 2)
        except Exception:  # noqa: BLE001
            return None

    def reset_peak(self) -> None:
        try:
            self.mx.reset_peak_memory()
        except Exception:  # noqa: BLE001
            pass

    def unload(self) -> None:
        self.model = None
        gc.collect()
        try:
            self.mx.clear_cache()
        except Exception:  # noqa: BLE001
            pass


class SeedVR2Engine:
    def __init__(self, model_factory: Callable[..., Any] | None = None, segment: Callable[..., Any] | None = None) -> None:
        self._factory = model_factory
        self._segment = segment
        self.model: Any = None
        self.key: str | None = None

    def loaded(self) -> dict[str, Any]:
        return {"model": "seedvr2-3b", "weights": self.key} if self.key else {}

    def unload(self) -> None:
        if self.model is not None and hasattr(self.model, "unload"):
            self.model.unload()
        self.model, self.key = None, None
        gc.collect()

    def _ensure(self, weights: str) -> bool:
        if self.model is not None and self.key == weights:
            return True
        self.unload()
        self.model = (self._factory or SeedVR2Model)(weights)
        self.key = weights
        return False

    def generate(self, request: dict[str, Any], hooks: Any) -> dict[str, Any]:
        hooks.stage("load")
        warm = self._ensure(str(request["weights"]))
        hooks.check_cancel()
        if hasattr(self.model, "reset_peak"):
            self.model.reset_peak()
        hooks.stage("upscale")
        segment = self._segment or _load("chaosengine_quality_worker", _HERE / "quality_worker.py").process_segment

        def step(done: int, total: int) -> None:
            hooks.step(done, total)

        result = segment(request, self.model, step, hooks.check_cancel)
        peak = getattr(self.model, "vram_peak_gb", None)
        return {**result, "warm": warm, "vram_peak_gb": peak() if callable(peak) else None}


def main() -> None:
    base = _load("chaosengine_warm_worker_base", _HERE.parent / "warm_worker_base.py")
    base.strip_own_dir(__file__)
    from importlib.metadata import PackageNotFoundError, version as package_version  # noqa: PLC0415

    try:
        version = f"mflux {package_version('mflux')}"
    except PackageNotFoundError:
        version = "mflux ?"
    base.serve(SeedVR2Engine, engine_version=f"seedvr2 ({version})")


if __name__ == "__main__":
    main()
