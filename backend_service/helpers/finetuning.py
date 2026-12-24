"""LoRA adapter discovery for the Fine-Tuning tab."""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

from backend_service.helpers.hf_cache_paths import _hf_hub_cache_root


# ---------------------------------------------------------------------------
# Adapter discovery
# ---------------------------------------------------------------------------

_SCAN_TTL_SECONDS = 60.0
_scan_cache: dict[tuple[str, ...], tuple[float, list[dict[str, Any]]]] = {}


def list_adapters(data_dir: Path, extra_roots: list[Path] | None = None) -> list[dict[str, Any]]:
    """Scan *data_dir*, the model folders in Settings (*extra_roots*) and common cache locations for LoRA adapter dirs.

    An adapter directory is any folder that contains an ``adapter_config.json`` file. Returns a list of
    metadata dicts. The walk takes seconds on a large model cache, so one result is kept for a minute per
    set of folders; opening the tab again in that time does not walk the disk again.
    """
    search_roots: list[Path] = [data_dir]
    hf_cache = _hf_hub_cache_root()
    mlx_cache = Path.home() / ".cache" / "mlx"
    home_models = Path.home() / "Models"
    for extra in (*(extra_roots or []), hf_cache, mlx_cache, home_models):
        if extra.is_dir() and extra not in search_roots:
            search_roots.append(extra)

    key = tuple(str(root) for root in search_roots)
    cached = _scan_cache.get(key)
    now = time.monotonic()
    if cached is not None and now - cached[0] < _SCAN_TTL_SECONDS:
        return [dict(row) for row in cached[1]]

    results: list[dict[str, Any]] = []
    seen: set[str] = set()
    for root in search_roots:
        if not root.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            if "adapter_config.json" in filenames:
                adapter_dir = Path(dirpath)
                resolved = str(adapter_dir.resolve())
                if resolved in seen:
                    continue
                seen.add(resolved)
                results.append(_read_adapter_meta(adapter_dir))
                # Don't recurse into adapter directories
                dirnames.clear()

    _scan_cache[key] = (now, results)
    return [dict(row) for row in results]


def _home_relative(text: str) -> str:
    """A path under the home folder as ``~/...``, so the API does not hand out the account name."""
    home = str(Path.home())
    if text == home or text.startswith(home + os.sep) or text.startswith(home + "/"):
        return "~" + text[len(home):]
    return text


# mlx-lm saves a numbered checkpoint every few hundred steps (``0000100_adapters.safetensors``) beside the final
# ``adapters.safetensors``; PEFT saves ``checkpoint-N`` folders. Neither is the adapter a model would load.
_CHECKPOINT_FILE = re.compile(r"^\d+_adapters\.safetensors$")


_HF_SNAPSHOT = re.compile(r"models--([^/\\]+?)--([^/\\]+)[/\\]snapshots[/\\]")


def _base_model_label(value: Any) -> str:
    """The base model as a person would name it.

    mlx-lm records the path it trained from; for a model in the Hugging Face cache that is
    ``.../models--org--name/snapshots/<40 hex>``, which the card cannot show. Give ``org/name`` instead.
    """
    text = str(value or "").strip()
    if not text:
        return "unknown"
    match = _HF_SNAPSHOT.search(text)
    return f"{match.group(1)}/{match.group(2)}" if match else _home_relative(text)


def _read_adapter_meta(adapter_dir: Path) -> dict[str, Any]:
    """Read adapter_config.json and build a summary dict."""
    config_path = adapter_dir / "adapter_config.json"
    config: dict[str, Any] = {}
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        pass

    # Size of the adapter itself: the files in its folder, without checkpoints.
    total_bytes = 0
    for f in adapter_dir.iterdir():
        if f.is_file() and not _CHECKPOINT_FILE.match(f.name):
            total_bytes += f.stat().st_size

    try:
        created = time.strftime("%Y-%m-%d %H:%M", time.localtime(config_path.stat().st_mtime))
    except OSError:
        created = ""

    lora_parameters = config.get("lora_parameters")
    mlx_rank = lora_parameters.get("rank") if isinstance(lora_parameters, dict) else None
    # The whole adapter_config.json is not sent: mlx-lm writes its training arguments there, with absolute
    # dataset and output paths.
    return {
        "name": adapter_dir.name,
        "path": _home_relative(str(adapter_dir)),
        # PEFT names the base model ``base_model_name_or_path``; mlx-lm saves its training arguments, where it is ``model``.
        "base_model": _base_model_label(config.get("base_model_name_or_path") or config.get("model")),
        "created": created,
        "lora_rank": config.get("r", config.get("lora_rank", mlx_rank)),
        "lora_alpha": config.get("lora_alpha"),
        "target_modules": config.get("target_modules", []),
        "size_bytes": total_bytes,
    }
