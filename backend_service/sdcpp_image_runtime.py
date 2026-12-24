"""stable-diffusion.cpp image runtime (FU-008 image subset).

Wraps the staged ``sd`` binary from ``leejet/stable-diffusion.cpp`` (MIT)
as a subprocess engine for cross-platform image generation, mirroring
``SdCppVideoEngine`` and ``MfluxImageEngine``. Targets SD 1.x/2.x/XL,
FLUX.1, FLUX.2, Qwen Image, and Z-Image — the binary supports all of
these via GGUF transformer files.

Routing
-------
Apple Silicon: prefer mflux for FLUX (faster MLX-native), then sd.cpp
for non-FLUX GGUF, then diffusers MPS.

Linux/Windows + CUDA: prefer diffusers + bnb NF4 for FLUX, sd.cpp for
GGUF lanes when the user explicitly opts in.

The engine is selected when a catalog variant carries ``engine="sdcpp"``;
the manager's ``ImageRuntimeManager.generate`` checks ``config.runtime``
and dispatches accordingly.
"""

from __future__ import annotations

import math
import os
import platform
import re
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable

from backend_service.helpers.run_failure import keep_finished
from backend_service.helpers.sdcpp_progress import parse_step
from backend_service.helpers.stop_on_cancel import cancelled_without_result, stop_on_cancel
from backend_service.helpers.whole_png import is_whole_png
from backend_service.image_runtime import (
    GeneratedImage,
    ImageGenerationConfig,
    _resolve_base_seed,
)


_LAST_OUTPUT_LINES = 80
_RUNTIME_LABEL = "stable-diffusion.cpp"


def missing_binary_message() -> str:
    """That there is no ``sd`` to run, and how to get one on this machine (FU-612, D0297).

    No folder names or slashes: the Storyboard error scrubber would cut them down to a stub.
    """
    from backend_service.helpers.engine_presence import can_install

    installable, how = can_install("sdcpp")
    if not installable:
        build = "build-sdcpp.ps1" if os.name == "nt" else "build-sdcpp.sh"
        how += (f" If you have the app's source code, run the {build} script in its scripts folder, or set "
                "CHAOSENGINE_SDCPP_BIN to an existing sd program.")
    return f"stable-diffusion.cpp is not installed. {how}"


# Repos sd.cpp's image lane supports natively. The Wan 2.1/2.2 video
# repos live in ``sdcpp_video_runtime._SUPPORTED_REPOS``; this module
# stays narrow to image-side families. Catalog variants with
# ``engine="sdcpp"`` must reference one of these repos *and* pin a
# ``ggufRepo`` + ``ggufFile`` so the binary has a single transformer
# file to load.
_SUPPORTED_REPOS: frozenset[str] = frozenset({
    "black-forest-labs/FLUX.1-schnell",
    "black-forest-labs/FLUX.1-dev",
    "black-forest-labs/FLUX.2-klein-4B",
    "black-forest-labs/FLUX.2-klein-9B",
    "stabilityai/stable-diffusion-3.5-large",
    "stabilityai/stable-diffusion-xl-base-1.0",
    "stabilityai/stable-diffusion-2-1",
    "Qwen/Qwen-Image",
    "Qwen/Qwen-Image-2512",
    "leejet/Qwen-Image-2.1-GGUF",
    "unsloth/Qwen-Image-2.1-Turbo-GGUF",
    "leejet/flux-3-image-klein-GGUF",
    "leejet/Ideogram-4.6-dev-GGUF",
    "leejet/FLUX.1-schnell-gguf",
    "leejet/FLUX.1-dev-gguf",
    "Tongyi-MAI/Z-Image",
    "Tongyi-MAI/Z-Image-Turbo",
    "unsloth/MiniMax-H3-Image-GGUF",
})


# Distilled with no classifier-free guidance (MiniMax-H3-Image: six steps; Ideogram 4.6 dev: twelve). ``--cfg-scale``
# stays at 1 and no negative prompt is passed, whatever the request carries; the Studio hides both inputs.
_NO_GUIDANCE_REPOS: frozenset[str] = frozenset({
    "leejet/Ideogram-4.6-dev-GGUF",
    "unsloth/MiniMax-H3-Image-GGUF",
})


def takes_guidance(repo: str) -> bool:
    """False for a model that runs without guidance or a negative prompt on sd.cpp."""
    return repo not in _NO_GUIDANCE_REPOS


# Models whose weights (a 33B DiT and the 32B MiniMax H3 text encoder) outgrow a discrete card: sd.cpp keeps them
# in system RAM and moves each part to the GPU in turn (``--offload-to-cpu``, as docs/models/minimax_h3_image.md
# shows). Not on macOS, where memory is shared and the flag would only add copies (same rule as the H3 video row).
_OFFLOAD_REPOS: frozenset[str] = frozenset({
    "unsloth/MiniMax-H3-Image-GGUF",
})


# FLUX.1 takes its guidance as a model input (``--guidance``); the unconditional
# pass behind ``--cfg-scale`` stays off at 1. Sending the guidance slider to
# ``--cfg-scale`` instead would double the work and wreck the picture.
_DISTILLED_GUIDANCE_REPOS: frozenset[str] = frozenset({
    "leejet/FLUX.1-schnell-gguf",
    "leejet/FLUX.1-dev-gguf",
})


# Models that take reference pictures through ``-r`` (B1309). FLUX.3 Klein edits from VAE reference latents with
# increasing position indexing, the default sd.cpp picks for it (docs/guides/edit.md); upstream allows up to 10,
# the image request takes 4. Each picture is scaled to at most the output's area (1 MP cap) before encoding.
# Ideogram 4.6 dev takes one or more (docs/models/ideogram4.md), 20,480 tokens in all at one per 32x32 pixels.
_REFERENCE_IMAGE_LIMITS: dict[str, int] = {
    "leejet/Ideogram-4.6-dev-GGUF": 4,
    "leejet/flux-3-image-klein-GGUF": 4,
}


def reference_image_limit(repo: str) -> int:
    """How many reference pictures this model takes through sd.cpp: 0 when none."""
    return _REFERENCE_IMAGE_LIMITS.get(repo, 0)


# The first sd.cpp build that knows the model. An older one still draws a picture from the Ideogram 4.6 file, but a
# different one, and ignores the reference pictures of an edit without saying so (build 1213, RTX 4090, 2026-12-14).
_MIN_SD_BUILDS: dict[str, int] = {
    "leejet/Ideogram-4.6-dev-GGUF": 1218,
}
_SD_START_TIMEOUT_S = 20
_SD_ASK_AGAIN_S = 600
# File -> (ask again after, exit code, build).
_SD_BUILD_CACHE: dict[tuple[str, int, int, int], tuple[float, int | None, int | None]] = {}
_SD_START_LOCK = threading.Lock()


def _sd_version(binary: Path) -> tuple[int | None, int | None]:
    """What ``sd --version`` does: its exit code (None when it did not answer in time, 126 when the system does not start
    it) and the build it names ("version master-1243-999f489"), or None. A program is started once per file, also when
    requests come together. One that the system does not start is tried again, so making it executable is noticed; one
    that did not answer is asked again after a while, since the computer may only have been busy."""
    from backend_service.sdcpp_release import run_program

    try:
        stat = binary.stat()
        key = (str(binary), stat.st_size, int(stat.st_mtime), stat.st_mode)
        with _SD_START_LOCK:  # the others wait for the answer of the first
            if key not in _SD_BUILD_CACHE or _SD_BUILD_CACHE[key][0] < time.monotonic():
                try:
                    done = run_program(binary, "--version", _SD_START_TIMEOUT_S)
                except subprocess.TimeoutExpired:
                    _SD_BUILD_CACHE[key] = (time.monotonic() + _SD_ASK_AGAIN_S, None, None)
                else:
                    match = re.search(r"version master-(\d+)-", done.stdout + done.stderr)
                    _SD_BUILD_CACHE[key] = (math.inf, done.returncode, int(match.group(1)) if match else None)
            return _SD_BUILD_CACHE[key][1:]
    except OSError:
        return 126, None


def sd_build_number(binary: Path) -> int | None:
    """The build in ``sd --version``; None when it does not say."""
    return _sd_version(binary)[1]


def sd_starts(binary: Path) -> bool | None:
    """False when the program cannot run here: not executable, of another system, a library missing, or a crash at its
    start. None when it did not answer in time. A build too old to know ``--version`` counts as running."""
    code = _sd_version(binary)[0]
    return None if code is None else 0 <= code < 126


def outdated_binary_message(binary: Path, repo: str, model_name: str) -> str | None:
    """Why this ``sd`` is too old for the model, or None. A build that names no number is let through."""
    needed = _MIN_SD_BUILDS.get(repo)
    build = sd_build_number(binary) if needed else None
    if not needed or build is None or build >= needed:
        return None
    from backend_service import sdcpp_release
    from backend_service.helpers.engine_presence import can_install

    source, _path = sdcpp_release.resolve() or (None, None)
    if source != "bundled" and can_install("sdcpp")[0]:  # an install does not replace the one CHAOSENGINE_SDCPP_BIN names
        how = "Press Install or Update in Settings > Accelerators."
    else:
        script = "update-sdcpp.ps1" if os.name == "nt" else "update-sdcpp.sh"
        how = f"Run the {script} script in the scripts folder to update it."
    return f"{model_name} needs stable-diffusion.cpp build {needed} or newer, and this one is build {build}. {how}"


def _fetch_file(repo: str, filename: str) -> str:
    """Local path of ``filename`` from ``repo``, downloading it on first use.

    The first run of a model fetches its companion files (a T5 encoder is
    5 GB), so say so in the progress message instead of looking hung.
    """
    try:
        from huggingface_hub import hf_hub_download, try_to_load_from_cache  # type: ignore
    except ImportError as exc:
        raise RuntimeError(f"huggingface_hub is required to resolve {filename}: {exc}") from exc
    from backend_service.helpers.hf_cache_paths import hub_cache_kwargs
    from backend_service.progress import IMAGE_PROGRESS

    where = hub_cache_kwargs(repo, filename)
    if not isinstance(try_to_load_from_cache(repo, filename, **where), str):
        IMAGE_PROGRESS.set_message(f"Downloading {filename} from {repo} (first run only)")
    return hf_hub_download(repo_id=repo, filename=filename, **where)


def _is_sdcpp_image_repo(repo: str | None) -> bool:
    if not repo:
        return False
    return repo in _SUPPORTED_REPOS


def _resolve_sd_binary() -> Path | None:
    """The ``sd`` program to run (``sdcpp_release.resolve`` has the order), the same for pictures and clips."""
    from backend_service.sdcpp_release import resolve_program

    return resolve_program()


class SdCppImageEngine:
    """Subprocess wrapper around stable-diffusion.cpp for image GGUF.

    ``probe()`` reports binary presence + readiness. ``generate()``
    renders a single PNG via the staged binary, streaming ``step N/M``
    progress lines into ``IMAGE_PROGRESS`` so the desktop UI keeps a
    live denoise count. Output is read back as PNG bytes for the
    standard ``GeneratedImage`` contract.
    """

    runtime_label = _RUNTIME_LABEL

    def __init__(self) -> None:
        self._loaded_repo: str | None = None

    # ------------------------------------------------------------------
    # Probe + lifecycle
    # ------------------------------------------------------------------

    def probe(self) -> dict[str, Any]:
        binary = _resolve_sd_binary()
        if binary is None:
            return {
                "available": False,
                "reason": missing_binary_message(),
            }
        from backend_service.sdcpp_video_runtime import sd_binary_device, sd_device_name

        device = sd_binary_device(binary)
        return {
            "available": True,
            "reason": None,
            "binary": str(binary),
            "device": device,
            "deviceName": sd_device_name(device),
        }

    def preload(self, repo: str) -> dict[str, Any]:
        if not _is_sdcpp_image_repo(repo):
            raise RuntimeError(
                f"sd.cpp image lane does not support {repo}. "
                f"Supported: {sorted(_SUPPORTED_REPOS)}"
            )
        self._loaded_repo = repo
        return self.probe()

    def unload(self, repo: str | None = None) -> dict[str, Any]:
        if repo is None or repo == self._loaded_repo:
            self._loaded_repo = None
        return self.probe()

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    def generate(self, config: ImageGenerationConfig) -> list[GeneratedImage]:
        binary = _resolve_sd_binary()
        if binary is None:
            raise RuntimeError(missing_binary_message())
        if not _is_sdcpp_image_repo(config.repo):
            raise RuntimeError(
                f"sd.cpp image lane does not support {config.repo}. "
                f"Supported: {sorted(_SUPPORTED_REPOS)}"
            )
        if not config.ggufFile:
            raise RuntimeError(
                "sd.cpp image generate requires a GGUF variant. Pick a "
                "catalog entry that pins ``ggufRepo`` + ``ggufFile`` "
                "(e.g. FLUX.1 Dev · sd.cpp Q4_K)."
            )
        outdated = outdated_binary_message(binary, config.repo, config.modelName)
        if outdated:
            raise RuntimeError(outdated)

        from backend_service.progress import IMAGE_PROGRESS, PHASE_LOADING, GenerationCancelled

        base_seed = _resolve_base_seed(config.seed)
        batch = max(1, int(config.batchSize or 1))
        out_images: list[GeneratedImage] = []
        started = time.perf_counter()

        IMAGE_PROGRESS.begin(
            run_label=f"{config.modelName} · {config.width}x{config.height} · sd.cpp",
            total_steps=max(1, int(config.steps)),
            phase=PHASE_LOADING,
            message=f"Loading {config.modelName}",
        )
        try:
            # sd.cpp renders one image per invocation. Loop the batch — same
            # pattern the diffusers engine uses when it can't batch on a
            # given pipeline. Each iteration gets its own seed so the user
            # sees a real variation set rather than four copies.
            for index in range(batch):
                if out_images and IMAGE_PROGRESS.is_cancelled():
                    break  # Cancel came as the last one was saved: keep what is done, start no other
                seed = base_seed + index
                with tempfile.TemporaryDirectory(prefix="chaosengine-sdcpp-img-") as tmpdir:
                    output_path = Path(tmpdir) / f"sdcpp-{seed}.png"
                    model_path = self._resolve_gguf_path(config)
                    aux_paths = self._resolve_aux_paths(config)
                    args = self._build_cli_args(
                        binary=binary,
                        config=config,
                        model_path=model_path,
                        output_path=output_path,
                        seed=seed,
                        aux_paths=aux_paths,
                    )
                    output_bytes = self._run_subprocess(
                        args=args,
                        config=config,
                        output_path=output_path,
                    )

                elapsed = max(0.1, time.perf_counter() - started)
                out_images.append(
                    GeneratedImage(
                        seed=seed,
                        bytes=output_bytes,
                        extension="png",
                        mimeType="image/png",
                        durationSeconds=round(elapsed, 1),
                        runtimeLabel=_RUNTIME_LABEL,
                        runtimeNote=(
                            f"Generated via sd.cpp subprocess "
                            f"({Path(model_path).name})."
                        ),
                    )
                )
                # Reset the timer so the next image's durationSeconds
                # measures its own wall-time, not cumulative.
                started = time.perf_counter()
        except GenerationCancelled:
            if not out_images:
                raise  # else: the pictures finished before the cancel are kept
        except Exception as exc:
            if not out_images:
                raise
            return keep_finished(out_images, batch, exc)
        finally:
            IMAGE_PROGRESS.finish()

        return out_images

    # ------------------------------------------------------------------
    # CLI builders + subprocess plumbing
    # ------------------------------------------------------------------

    def _resolve_gguf_path(self, config: ImageGenerationConfig) -> str:
        """Materialise the GGUF transformer file from HF cache (or
        download on first use). The catalog variant pins
        ``ggufRepo`` + ``ggufFile``.
        """
        if not config.ggufFile or not config.ggufRepo:
            raise RuntimeError(
                "GGUF transformer required for sd.cpp image. Catalog variant "
                "must pin ``ggufRepo`` + ``ggufFile``."
            )
        return _fetch_file(config.ggufRepo, config.ggufFile)

    def _resolve_aux_paths(self, config: ImageGenerationConfig) -> dict[str, str]:
        """Materialise the companion files (text encoder, VAE) a model needs.

        Returns ``{cli flag: local path}`` in the catalog's order. Files come
        from the Hugging Face cache and download on first use.
        """
        resolved: dict[str, str] = {}
        for flag, source in (config.sdcppAux or {}).items():
            repo = source.get("repo")
            filename = source.get("file")
            if not repo or not filename:
                raise RuntimeError(f"sd.cpp companion file for {flag} needs a repo and a file name.")
            resolved[flag] = _fetch_file(repo, filename)
        return resolved

    @staticmethod
    def _guidance_args(config: ImageGenerationConfig) -> list[str]:
        if config.repo in _NO_GUIDANCE_REPOS:
            return ["--cfg-scale", "1"]
        if config.repo in _DISTILLED_GUIDANCE_REPOS:
            return ["--cfg-scale", "1", "--guidance", f"{config.guidance:g}"]
        return ["--cfg-scale", f"{config.guidance:g}"]

    @staticmethod
    def _reference_args(config: ImageGenerationConfig) -> list[str]:
        """``-r PATH`` per reference picture, each checked again as an input image (real file, image type, size cap).

        A model without reference support refuses rather than rendering as if no picture had been given.
        """
        refs = list(config.referenceImagePaths or [])
        if not refs:
            return []
        limit = reference_image_limit(config.repo)
        if limit == 0:
            raise RuntimeError(f"{config.modelName} cannot take a reference image on stable-diffusion.cpp.")
        if len(refs) > limit:
            raise RuntimeError(f"{config.modelName} takes {limit} reference images; got {len(refs)}.")
        from backend_service.helpers.media_input import resolve_input_image

        args: list[str] = []
        for raw in refs:
            args.extend(["-r", str(resolve_input_image(raw))])
        return args

    def _build_cli_args(
        self,
        *,
        binary: Path,
        config: ImageGenerationConfig,
        model_path: str,
        output_path: Path,
        seed: int,
        aux_paths: dict[str, str] | None = None,
    ) -> list[str]:
        """Map an ``ImageGenerationConfig`` onto sd.cpp's CLI flags.

        Mirrors the video CLI builder shape but drops video-specific
        flags (``--video-frames``, ``--fps``). Output is PNG; sd.cpp
        infers the format from the ``-o`` file extension.
        """
        args: list[str] = [
            str(binary),
            "--diffusion-model",
            model_path,
            "-p",
            config.prompt,
            "-W",
            str(config.width),
            "-H",
            str(config.height),
            "--steps",
            str(config.steps),
            *self._guidance_args(config),
            "--seed",
            str(seed),
            "-o",
            str(output_path),
            # Since 0d71f96 sd.cpp embeds its generated DGL script, with absolute local model paths, in the PNG.
            "--disable-image-metadata",
        ]
        for flag, path in (aux_paths or {}).items():
            args.extend([flag, path])
        args.extend(self._reference_args(config))
        if config.negativePrompt and takes_guidance(config.repo):
            args.extend(["--negative-prompt", config.negativePrompt])
        args.extend(config.sdcppArgs or [])
        if config.repo in _OFFLOAD_REPOS and platform.system() != "Darwin":
            args.append("--offload-to-cpu")
        return args

    def _run_subprocess(
        self,
        *,
        args: list[str],
        config: ImageGenerationConfig | None,
        output_path: Path,
        on_line: Callable[[str], None] | None = None,
    ) -> bytes:
        """Spawn ``sd``, stream stdout into ``IMAGE_PROGRESS``, read result.

        ``on_line`` reads the progress instead when a run is not one sampling loop (the upscaler counts tiles).
        """
        from backend_service.progress import (
            IMAGE_PROGRESS,
            PHASE_DECODING,
            PHASE_DIFFUSING,
            GenerationCancelled,
        )

        proc = subprocess.Popen(
            args,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )

        last_lines: list[str] = []
        try:
            stdout = proc.stdout
            if stdout is None:
                proc.wait()
                raise RuntimeError("sd.cpp subprocess produced no stdout.")
            with stop_on_cancel(proc, IMAGE_PROGRESS.is_cancelled):
                for line in stdout:
                    stripped = line.rstrip()
                    last_lines.append(stripped)
                    if len(last_lines) > _LAST_OUTPUT_LINES:
                        last_lines.pop(0)

                    parsed = None if on_line else parse_step(stripped)
                    if on_line:
                        on_line(stripped)
                    elif parsed:
                        step, total = parsed
                        if step <= 1:
                            IMAGE_PROGRESS.set_phase(PHASE_DIFFUSING, message="Diffusing")
                        IMAGE_PROGRESS.set_step(step, total=total)
                    elif ("decoding" in stripped and "latents" in stripped) or "sample completed in" in stripped:
                        # Builds before master-1204 print "decoding N latents"; since then the executor logs
                        # "sample completed in X s" when sampling ends and the VAE decode starts.
                        IMAGE_PROGRESS.set_phase(PHASE_DECODING, message="Decoding pixels")

                rc = proc.wait()
            # Stopped by the cancel while it closed after its save: the picture is kept, whatever the exit code.
            saved = IMAGE_PROGRESS.is_cancelled() and is_whole_png(output_path)
            if not saved and cancelled_without_result(IMAGE_PROGRESS.is_cancelled, rc, output_path):
                raise GenerationCancelled("Image generation cancelled by user")
        except BaseException:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            raise

        if rc != 0 and not saved:
            tail = "\n".join(last_lines[-20:])
            raise RuntimeError(
                f"sd.cpp exited with code {rc}.\n"
                f"Last output:\n{tail}"
            )

        if not output_path.exists():
            tail = "\n".join(last_lines[-10:])
            raise RuntimeError(
                f"sd.cpp completed but output file {output_path.name} is "
                f"missing. Last output:\n{tail}"
            )

        return output_path.read_bytes()
