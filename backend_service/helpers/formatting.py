"""Formatting utilities for labels, byte conversions, and context detection."""
from __future__ import annotations

import json
import re
from pathlib import Path


def _bytes_to_gb(value: int | float) -> float:
    size_gb = float(value) / (1024 ** 3)
    if 0 < size_gb < 0.01:
        return 0.01
    return round(size_gb, 2)


def _context_label(value: int | None) -> str:
    if value is None:
        return "Unknown"
    if value >= 1_000_000:
        return f"{round(value / 1_000_000, 1)}M"
    if value >= 1_000:
        return f"{round(value / 1_000)}K"
    return str(value)


_CONTEXT_LABEL_RE = re.compile(r"^\s*([\d.]+)\s*([KMkm]?)\s*$")


def _parse_context_label(label: str | None) -> int | None:
    """Parse a human-readable context window label (e.g. '128K', '1M', '262K')
    into an integer token count. Returns None on failure."""
    if label is None:
        return None
    match = _CONTEXT_LABEL_RE.match(str(label))
    if not match:
        return None
    try:
        value = float(match.group(1))
    except ValueError:
        return None
    unit = (match.group(2) or "").upper()
    if unit == "K":
        # Labels like "256K" / "262K" / "128K" / "32K" -> power-of-two style values
        # Use 1024 multiplier so "128K" -> 131072 which matches model configs.
        return int(round(value * 1024))
    if unit == "M":
        return int(round(value * 1_000_000))
    return int(round(value))


def _benchmark_label(model_name: str, *, cache_strategy: str, bits: int, fp16_layers: int, context_tokens: int) -> str:
    from cache_compression import registry as _strategy_registry
    strat = _strategy_registry.get(cache_strategy) or _strategy_registry.default()
    cache_label = strat.label(bits, fp16_layers)
    return f"{model_name} / {cache_label} / {_context_label(context_tokens)} ctx"


def _read_gguf_context_length(path: Path) -> int | None:
    """The largest ``*.context_length`` in a GGUF header (the architecture's training context), or None.

    Read through the shared header cache, so no tensor data and no tokenizer words are read.
    """
    from backend_service.helpers.gguf_header import read_gguf_header

    header = read_gguf_header(path)
    if header is None:
        return None
    best: int | None = None
    for key, value in header.metadata.items():
        if (key.endswith(".context_length") or key == "context_length") and type(value) is int and value > 0:
            best = value if best is None else max(best, value)
    return best


def _read_config_max_context(config_path: Path) -> int | None:
    """Read an HF/MLX config.json and extract the model's max context length."""
    try:
        with open(config_path, "r", encoding="utf-8") as fh:
            config = json.load(fh)
    except (OSError, ValueError):
        return None
    return config_max_context(config)


def config_max_context(config: Any) -> int | None:
    """The most tokens a model says it can read, from its config.json."""
    if not isinstance(config, dict):
        return None

    candidates = (
        "max_position_embeddings",
        "max_sequence_length",
        "max_seq_len",
        "n_positions",
        "seq_length",
        "model_max_length",
    )
    base: int | None = None
    for key in candidates:
        value = config.get(key)
        if isinstance(value, (int, float)) and value > 0:
            base = int(value)
            break

    if base is None:
        # Some models nest under text_config / llm_config
        for nested_key in ("text_config", "llm_config"):
            nested = config.get(nested_key)
            if isinstance(nested, dict):
                for key in candidates:
                    value = nested.get(key)
                    if isinstance(value, (int, float)) and value > 0:
                        base = int(value)
                        break
            if base is not None:
                break

    if base is None:
        return None

    rope_scaling = config.get("rope_scaling")
    if isinstance(rope_scaling, dict):
        factor = rope_scaling.get("factor")
        if isinstance(factor, (int, float)) and factor > 1:
            try:
                base = int(base * float(factor))
            except (TypeError, ValueError):
                pass
    return base


def _detect_model_max_context(path: Path, fmt: str) -> int | None:
    """Return the detected max context length for a discovered model, or None.

    Never raises -- returns None on any parse failure.
    """
    try:
        fmt_upper = (fmt or "").upper()
        if fmt_upper == "GGUF" or path.suffix.lower() == ".gguf":
            if path.is_file():
                return _read_gguf_context_length(path)
            main_file = _main_gguf_file(path)
            if main_file is not None:
                return _read_gguf_context_length(main_file)
            return None
        # Directory-based (MLX / Transformers / HF cache)
        search_dir = path if path.is_dir() else path.parent
        config_path = search_dir / "config.json"
        if config_path.exists():
            return _read_config_max_context(config_path)
        # HF cache layout: models--org--name/snapshots/<rev>/config.json
        snapshots = search_dir / "snapshots"
        if snapshots.is_dir():
            for snap in snapshots.iterdir():
                candidate = snap / "config.json"
                if candidate.exists():
                    result = _read_config_max_context(candidate)
                    if result is not None:
                        return result
    except Exception:
        return None
    return None


def _main_gguf_file(path: Path) -> Path | None:
    try:
        candidates = [
            candidate for candidate in path.rglob("*.gguf")
            if "mmproj" not in candidate.name.lower()
        ]
    except OSError:
        return None
    if not candidates:
        return None
    try:
        return max(candidates, key=lambda candidate: candidate.stat().st_size)
    except OSError:
        return candidates[0]
