"""LoRA / fine-tuning utilities.

Provides adapter discovery, dataset preparation, and a configuration
dataclass for fine-tuning runs.
"""
from __future__ import annotations

import json
import os
import re
import time
import uuid
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class FineTuneConfig:
    """All parameters needed to kick off a fine-tuning run."""

    model_path: str
    dataset_path: str
    output_path: str
    learning_rate: float = 1e-5
    epochs: int = 1
    lora_rank: int = 8
    batch_size: int = 4
    lora_alpha: float = 16.0
    lora_dropout: float = 0.0
    warmup_steps: int = 0
    save_every: int = 100
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "FineTuneConfig":
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in d.items() if k in known})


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
    hf_cache = Path.home() / ".cache" / "huggingface" / "hub"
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


# ---------------------------------------------------------------------------
# Dataset preparation
# ---------------------------------------------------------------------------

def prepare_dataset(input_path: Path, output_path: Path) -> dict[str, Any]:
    """Convert a JSONL file to mlx-lm fine-tuning format.

    Expects each input line to have at least ``"prompt"`` and
    ``"completion"`` fields (or ``"instruction"`` / ``"output"``).
    Writes train/valid splits to *output_path*.

    Returns summary stats.
    """
    if not input_path.exists():
        raise FileNotFoundError(f"Input dataset not found: {input_path}")

    records: list[dict[str, Any]] = []
    with open(input_path, "r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue

            # Normalize to {"text": ...} which mlx-lm expects
            text = _record_to_text(obj)
            if text:
                records.append({"text": text})

    if not records:
        raise ValueError("No usable records found in dataset")

    # 90/10 train/valid split
    split_idx = max(1, int(len(records) * 0.9))
    train = records[:split_idx]
    valid = records[split_idx:] if split_idx < len(records) else records[-1:]

    output_path.mkdir(parents=True, exist_ok=True)

    for name, subset in [("train.jsonl", train), ("valid.jsonl", valid)]:
        with open(output_path / name, "w", encoding="utf-8") as out:
            for rec in subset:
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return {
        "total_records": len(records),
        "train_records": len(train),
        "valid_records": len(valid),
        "output_path": str(output_path),
    }


def _record_to_text(obj: dict[str, Any]) -> str | None:
    """Best-effort conversion of a single JSONL object to a text string."""
    # Already has "text"
    if "text" in obj and obj["text"]:
        return str(obj["text"])

    # prompt / completion style
    prompt = obj.get("prompt") or obj.get("instruction") or ""
    completion = obj.get("completion") or obj.get("output") or obj.get("response") or ""
    if prompt and completion:
        return f"{prompt}\n{completion}"

    # messages array (chat format)
    messages = obj.get("messages") or obj.get("conversations")
    if messages and isinstance(messages, list):
        parts = []
        for msg in messages:
            role = msg.get("role", msg.get("from", ""))
            content = msg.get("content", msg.get("value", ""))
            if role and content:
                parts.append(f"<|{role}|>\n{content}")
        if parts:
            return "\n".join(parts)

    return None
