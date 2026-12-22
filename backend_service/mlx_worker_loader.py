"""Model snapshot resolution for the MLX worker.

``resolve_local_snapshot`` turns the request target (a Hugging Face repo id
or a local path) into a folder on disk. It never downloads: the Models page
does that, with the size, progress and Cancel in view. Fetching here hid a
whole repository (42 GB for one with several checkpoints) behind a chat
message.

Extracted from ``backend_service/mlx_worker.py`` as part of the
v0.8.0 refactor.
"""

from __future__ import annotations

from pathlib import Path

from backend_service.helpers.hf_local import local_snapshot_path
from backend_service.helpers.snapshot_integrity import _incomplete_sharded_weight_reason


def resolve_local_snapshot(target: str) -> str:
    """Return a local filesystem path for ``target``.

    If ``target`` already looks local (absolute path / ``~`` expansion
    / existing directory) the path is normalised and returned as-is.
    Otherwise it is a repo id, which must be in a Hugging Face cache the app
    knows, with ``config.json`` and its weights at the top of the snapshot.
    """
    try:
        candidate = Path(target).expanduser()
        # Both: on Windows ``C:\...`` has no leading "/", and "/tmp/x" is not absolute (it has no drive).
        if candidate.is_absolute() or target.startswith(("/", "~")) or candidate.exists():
            return str(candidate)
    except Exception:
        pass

    problem = "it is not in the Hugging Face cache"
    try:
        snapshot = Path(local_snapshot_path(target))
    except Exception as exc:  # not cached, or not a repo id
        raise RuntimeError(_not_downloaded(target, problem)) from exc
    if not (snapshot / "config.json").is_file() or not any(snapshot.glob("*.safetensors")):
        problem = "its folder has no complete chat model in it (config.json and weights)"
    else:
        problem = _incomplete_sharded_weight_reason(snapshot)
    if problem:
        raise RuntimeError(_not_downloaded(target, problem))
    return str(snapshot)


def _not_downloaded(target: str, problem: str) -> str:
    return (
        f"{target} cannot be loaded: {problem.rstrip('.')}. "
        "If it is a chat model, download it on the Chat Models page, then load it again."
    )
