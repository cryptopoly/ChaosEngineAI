"""Converts a model to MLX with ``mlx_lm convert``: finds the source, refuses what cannot work before anything is loaded,
runs the converter, says what went wrong in plain words, and measures the quality of the result when asked.

``RuntimeController`` has a method for each of these. It holds the running process and whether Cancel was pressed; what a
source is and how large the result will be is worked out in ``conversion.py``.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, Any

from backend_service.inference._constants import WORKSPACE_ROOT
from backend_service.inference._utils import _looks_like_gguf, _resolve_gguf_path
from backend_service.inference.binaries import _json_subprocess
from backend_service.inference.conversion import (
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
    _summarise_convert_failure,
    library_snapshot_for_repo,
)
from backend_service.inference.conversion_progress import parse_bits_per_weight

if TYPE_CHECKING:
    from backend_service.inference.controller import RuntimeController


def extract_gguf_metadata(controller: RuntimeController, path: str) -> dict[str, Any]:
    code, payload, message = _json_subprocess(
        [controller.capabilities.pythonExecutable, "-m", "backend_service.mlx_worker", "gguf-metadata", path],
        timeout=15.0,
    )
    if code != 0 or payload is None:
        raise RuntimeError(message or "Failed to read GGUF metadata.")
    return payload


def run_converter(controller: RuntimeController, command: list[str], env: dict[str, str]) -> subprocess.CompletedProcess:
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
    controller._convert_process = process
    output_dir, expected_bytes = getattr(controller, "_convert_watch_target", (None, None))
    watch = ConverterWatch(CONVERSION_PROGRESS, output_dir=output_dir, expected_bytes=expected_bytes)
    try:
        stdout, stderr = run_watched(process, watch, timeout=3600)
    finally:
        controller._convert_process = None
    return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)


def run_quality_probe(controller: RuntimeController, model_path: str, env: dict[str, str]) -> subprocess.CompletedProcess:
    """Score one model in a process of its own; ``cancel_conversion`` can stop it like the converter."""
    command = [controller.capabilities.pythonExecutable, "-m", "backend_service.inference.conversion_quality", model_path]
    process = subprocess.Popen(
        command,
        cwd=str(WORKSPACE_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    controller._convert_process = process
    try:
        stdout, stderr = process.communicate(timeout=900)
    except subprocess.TimeoutExpired:
        process.kill()
        stdout, stderr = process.communicate()
        return subprocess.CompletedProcess(command, -9, stdout, "The measurement ran past 15 minutes and was stopped.")
    finally:
        controller._convert_process = None
    return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)


def measure_conversion_quality(
    controller: RuntimeController,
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
        if getattr(controller, "_convert_cancel_requested", False):
            return quality.quality_skipped(stopped)
        try:
            completed = controller._run_quality_probe(path, env)
        except OSError as exc:
            return quality.quality_skipped(f"The measurement could not start: {exc}")
        if getattr(controller, "_convert_cancel_requested", False):
            return quality.quality_skipped(stopped)
        value = quality.parse_measurement(completed.stdout or "") if completed.returncode == 0 else None
        if value is None:
            detail = _summarise_convert_failure(completed.stderr or "", "", completed.returncode or 1)
            return quality.quality_skipped(f"The {label} could not be scored: {detail[:300]}")
        measured.append(value)
    CONVERSION_PROGRESS.set_step(2, 2)
    return quality.quality_summary(source_perplexity=measured[1], converted_perplexity=measured[0])


def cancel_conversion(controller: RuntimeController) -> bool:
    """Stop the conversion in progress, if there is one. True when one was told to stop.

    The request counts from the first pre-flight check on, not only once the
    converter process exists: a cancel that arrives early stops the run
    before the process is started.
    """
    if not getattr(controller, "_convert_active", False):
        return False
    controller._convert_cancel_requested = True
    from backend_service.progress import CONVERSION_PROGRESS

    CONVERSION_PROGRESS.request_cancel()
    process = getattr(controller, "_convert_process", None)
    if process is not None and process.poll() is None:
        process.terminate()
    return True


def convert_model(
    controller: RuntimeController,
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

    controller._convert_cancel_requested = False
    controller._convert_active = True
    controller._convert_watch_target = (None, None)
    CONVERSION_PROGRESS.begin(run_label=source_path or source_ref, phase="preparing", message="Checking the source")
    try:
        return controller._convert_model(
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
        controller._convert_active = False
        CONVERSION_PROGRESS.finish()


def run_conversion(
    controller: RuntimeController,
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
    controller.refresh_capabilities(force=True)
    if not controller.capabilities.converterAvailable:
        raise RuntimeError(controller.capabilities.mlxMessage or "MLX conversion is unavailable in this environment.")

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
            gguf_metadata = controller.extract_gguf_metadata(resolved_gguf_file)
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
        supported = _mlx_lm_supported_model_types(controller.capabilities.pythonExecutable)
        if supported is not None and preflight_model_type not in supported:
            nearest = _nearest_supported_arch(preflight_model_type, supported)
            hint = f" The closest supported variant is '{nearest}'." if nearest else ""
            raise RuntimeError(
                f"mlx-lm {controller.capabilities.mlxLmVersion or 'installed'} does "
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
        controller.capabilities.pythonExecutable,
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
    if getattr(controller, "_convert_cancel_requested", False):
        raise RuntimeError(cancelled_message)
    # What the progress watcher measures: bytes in a folder this run creates (never one that was already there).
    controller._convert_watch_target = (None if output_existed else target_output, needed_bytes)
    try:
        completed = controller._run_converter(command, convert_env)
    except (OSError, subprocess.TimeoutExpired) as exc:
        _discard_partial_output()
        raise RuntimeError(str(exc)) from exc

    if completed.returncode != 0:
        _discard_partial_output()
        if getattr(controller, "_convert_cancel_requested", False):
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
        controller._measure_conversion_quality(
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
