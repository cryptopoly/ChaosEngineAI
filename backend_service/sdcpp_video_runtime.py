"""stable-diffusion.cpp video runtime (FU-008).

Wraps the staged ``sd`` binary from ``leejet/stable-diffusion.cpp`` (MIT)
as a subprocess engine, mirroring ``MlxVideoEngine`` and ``LongLiveEngine``.
Targets cross-platform GGUF video generation: Metal on Apple Silicon,
CUDA on Windows/Linux. The binary itself supports SD 1.x/2.x/XL, FLUX.1/2,
**Wan 2.1 / Wan 2.2 video**, Qwen Image, and Z-Image — this engine wires
only the video subset.

SCOPE
-----
Phase 3 lift (FU-008): ``generate()`` is wired. Builds the CLI invocation
from a ``VideoGenerationConfig``, spawns the staged ``sd`` binary, parses
``step N/M`` lines off stdout into ``VIDEO_PROGRESS``, then reads the
output mp4 back as bytes for the standard ``GeneratedVideo`` contract.

ROUTING
-------
- Apple Silicon: prefer mlx-video for LTX-2 first, then sd.cpp for
  Wan GGUF, then diffusers MPS as fallback.
- Windows/Linux + CUDA: prefer LongLive for Wan 2.1 long-clip mode,
  then sd.cpp for Wan GGUF, then diffusers + bnb NF4 for full-precision.
- Fallback: diffusers everywhere.
"""

from __future__ import annotations

import math
import os
import platform
import subprocess
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from backend_service.helpers.hf_cache_paths import hub_cache_kwargs
from backend_service.helpers.sdcpp_progress import parse_step
from backend_service.sdcpp_image_runtime import missing_binary_message
from backend_service.video_runtime import (
    GeneratedVideo,
    VideoGenerationConfig,
    VideoRuntimeStatus,
)


_LAST_OUTPUT_LINES = 80
_RUNTIME_LABEL = "stable-diffusion.cpp"


# Repos sd.cpp supports natively via GGUF. Kept narrow on the video side —
# the binary supports image families too, but those route through
# image_runtime (FU-008 image side, separate engine).
#
# Wan 2.1 GGUF (city96/Wan2.1-T2V-14B-gguf, samuelchristlie/Wan2.1-T2V-1.3B-GGUF) and Wan 2.2 GGUF
# (QuantStack/Wan2.2-T2V-A14B-GGUF) are the immediate targets — those
# unlock the Mac Metal video path that diffusers MPS cannot serve.
# MiniMax H3 (D-76): sd.cpp is its only engine in the app, so the manager routes it here (``requires_sdcpp``).
# Territory-limited; the routes refuse it before it gets this far without the user's confirmation.
_H3_REPOS: frozenset[str] = frozenset({"leejet/MiniMax-H3-GGUF"})

_SUPPORTED_REPOS: frozenset[str] = frozenset({
    "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
    "Wan-AI/Wan2.1-T2V-14B-Diffusers",
    "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
    *_H3_REPOS,
})

# MiniMax H3 shape rules from docs/minimax_h3.md at the pinned commit: sides align up to 32, frames to 17k+5
# (minimum 5), always 24 fps. Aligned here so the clip we report is the clip sd.cpp makes.
_H3_FPS = 24


def requires_sdcpp(repo: str | None) -> bool:
    """Repos with no other engine in the app (MiniMax H3); the video manager sends them straight here."""
    return bool(repo) and repo in _H3_REPOS


def h3_shape(width: int, height: int, frames: int) -> tuple[int, int, int]:
    def up(value: int, step: int) -> int:
        return max(step, -(-int(value) // step) * step)

    aligned_frames = max(5, 5 + -(-max(0, int(frames) - 5) // 17) * 17)
    return up(width, 32), up(height, 32), aligned_frames


def h3_clip_frames(seconds: float, cap: int = 257) -> int:
    """Frames that cover ``seconds`` of an H3 clip at 24 fps on the 17k+5 grid, so a shot cut to a beat is trimmed
    back rather than short; past ``cap`` the largest grid count under it."""
    _, _, frames = h3_shape(32, 32, max(5, math.ceil(seconds * _H3_FPS - 1e-6)))
    while frames > cap:
        frames -= 17
    return frames


def supported_repos() -> frozenset[str]:
    """Repo ids the sd.cpp video engine accepts."""
    return _SUPPORTED_REPOS


def _is_sdcpp_video_repo(repo: str | None) -> bool:
    if not repo:
        return False
    return repo in _SUPPORTED_REPOS


def _resolve_sd_binary() -> Path | None:
    """Resolve the staged ``sd`` binary path.

    The Tauri shell sets ``CHAOSENGINE_SDCPP_BIN`` to the staged path
    (extracted from the runtime archive on packaged builds, or resolved
    via ``resolve_sd_cpp`` in dev). Falls back to ``~/.chaosengine/bin/sd``
    so locally-built binaries work without env wiring.
    """
    env_path = os.environ.get("CHAOSENGINE_SDCPP_BIN")
    if env_path:
        candidate = Path(env_path)
        if candidate.exists():
            return candidate

    # Windows has no HOME in a normal session and names the binary ``sd.exe`` (found on the RTX 4090, 2026-11-19:
    # only CHAOSENGINE_SDCPP_BIN located a Windows build).
    home = os.environ.get("HOME") or os.environ.get("USERPROFILE")
    if home:
        for name in ("sd.exe", "sd"):
            managed = Path(home) / ".chaosengine" / "bin" / name
            if managed.exists():
                return managed

    return None


_SD_DEVICE_CACHE: dict[tuple[str, int, int], str] = {}
_SD_DEVICE_NAME_CACHE: dict[str, str | None] = {}


def sd_binary_device(binary: Path) -> str:
    """The back end the ``sd`` binary was built with: ``mps`` on a Mac (Metal build), ``cuda`` when it carries
    ggml's CUDA back end, else ``cpu``.

    Every non-Mac host used to read ``cuda``, so a CPU-only Windows build was labelled as a GPU one (RTX 4090,
    2026-11-19). A static build has the CUDA back end inside the binary; a shared build has ``ggml-cuda`` beside it.
    Read once per path, size and modification time (the CUDA build is about 100 MB).
    """
    if platform.system() == "Darwin":
        return "mps"
    try:
        stat = binary.stat()
    except OSError:
        return "cpu"
    key = (str(binary), stat.st_size, int(stat.st_mtime))
    cached = _SD_DEVICE_CACHE.get(key)
    if cached:
        return cached
    device = "cpu"
    if any((binary.parent / name).exists() for name in ("ggml-cuda.dll", "libggml-cuda.so")):
        device = "cuda"
    else:
        import mmap

        try:
            with open(binary, "rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
                if data.find(b"ggml_backend_cuda") != -1:
                    device = "cuda"
        except (OSError, ValueError):
            device = "cpu"
    _SD_DEVICE_CACHE[key] = device
    return device


def sd_device_name(device: str) -> str | None:
    """The NVIDIA GPU's name for a CUDA build (from nvidia-smi, once per process); None otherwise."""
    if device != "cuda":
        return None
    if "value" not in _SD_DEVICE_NAME_CACHE:
        try:
            from backend_service.helpers.gpu import get_gpu_metrics

            name = get_gpu_metrics().get("gpu_name")
        except Exception:
            name = None
        _SD_DEVICE_NAME_CACHE["value"] = str(name).strip() if name else None
    return _SD_DEVICE_NAME_CACHE["value"]


class SdCppVideoEngine:
    """Subprocess wrapper around stable-diffusion.cpp for video GGUF.

    Phase C scaffold — probe + routing only. ``generate()`` is staged
    behind ``NotImplementedError`` until the CLI arg builders and stdout
    progress parser land. See FU-008 in FOLLOW_UPS.md.
    """

    runtime_label = "stable-diffusion.cpp"

    def __init__(self) -> None:
        self._loaded_repo: str | None = None

    def probe(self) -> VideoRuntimeStatus:
        binary = _resolve_sd_binary()
        if binary is None:
            return VideoRuntimeStatus(
                activeEngine="sd.cpp",
                realGenerationAvailable=False,
                expectedDevice=None,
                missingDependencies=["sd"],
                message=missing_binary_message(),
            )
        device = sd_binary_device(binary)
        return VideoRuntimeStatus(
            activeEngine="sd.cpp",
            realGenerationAvailable=True,
            device=device,
            expectedDevice=device,
            message=(
                f"sd.cpp binary detected at {binary}. Wan GGUF "
                "generate path active — pass ``ggufRepo`` + "
                "``ggufFile`` on the catalog variant to route here."
            ),
            loadedModelRepo=self._loaded_repo,
        )

    def preload(self, repo: str) -> VideoRuntimeStatus:
        if not _is_sdcpp_video_repo(repo):
            raise RuntimeError(
                f"sd.cpp does not support {repo}. Supported: "
                f"{sorted(_SUPPORTED_REPOS)}"
            )
        self._loaded_repo = repo
        return self.probe()

    def unload(self, repo: str | None = None) -> VideoRuntimeStatus:
        if repo is None or repo == self._loaded_repo:
            self._loaded_repo = None
        return self.probe()

    def generate(self, config: VideoGenerationConfig) -> GeneratedVideo:
        binary = _resolve_sd_binary()
        if binary is None:
            raise RuntimeError(missing_binary_message())
        if not _is_sdcpp_video_repo(config.repo):
            raise RuntimeError(
                f"sd.cpp does not support {config.repo}. "
                f"Supported: {sorted(_SUPPORTED_REPOS)}"
            )

        if requires_sdcpp(config.repo):
            return self._generate_h3(binary, config)

        # The Wan video path needs a GGUF transformer file — sd.cpp
        # cannot consume a sharded diffusers safetensors snapshot
        # directly. The catalog variant pins ``ggufRepo`` + ``ggufFile``
        # for the GGUF lanes (e.g. city96/Wan2.1-T2V-14B-gguf).
        if not config.ggufFile:
            raise RuntimeError(
                "sd.cpp video generate requires a GGUF variant. Pick a "
                "catalog entry that pins ``ggufRepo`` + ``ggufFile`` "
                "(e.g. Wan 2.1 T2V 14B · GGUF Q4_K_M)."
            )

        seed = config.seed if config.seed is not None else int(time.time())

        with tempfile.TemporaryDirectory(prefix="chaosengine-sdcpp-") as tmpdir:
            # sd.cpp's single-file video outputs are .avi / .webm /
            # animated .webp (no native .mp4). webm is the smallest +
            # most broadly playable in the desktop's webview.
            output_path = Path(tmpdir) / f"sdcpp-{seed}.webm"
            model_path = self._resolve_gguf_path(config)
            args = self._build_cli_args(
                binary=binary,
                config=config,
                model_path=model_path,
                output_path=output_path,
                seed=seed,
            )
            output_bytes = self._run_subprocess(
                args=args,
                config=config,
                output_path=output_path,
            )

        duration = round(config.numFrames / max(1, config.fps), 3)
        return GeneratedVideo(
            seed=seed,
            bytes=output_bytes,
            extension="webm",
            mimeType="video/webm",
            durationSeconds=duration,
            frameCount=config.numFrames,
            fps=config.fps,
            width=config.width,
            height=config.height,
            runtimeLabel=_RUNTIME_LABEL,
            runtimeNote=(
                f"Generated via sd.cpp subprocess "
                f"({Path(model_path).name})."
            ),
            effectiveSteps=config.steps,
            effectiveGuidance=config.guidance,
        )

    # ------------------------------------------------------------------
    # MiniMax H3 (D-76): four separate inputs, video + stereo audio
    # ------------------------------------------------------------------

    def _generate_h3(self, binary: Path, config: VideoGenerationConfig) -> GeneratedVideo:
        width, height, frames = h3_shape(config.width, config.height, config.numFrames)
        files = self._resolve_h3_files(config)
        # Since sd.cpp 95bb623 a WebM with sound is written by FFmpeg (Opus); without one the save fails after the
        # whole render. Point sd at the app's ffmpeg (``SD_FFMPEG_PATH``) and refuse up front when there is none.
        from backend_service.storyboard.ffmpeg_bin import FfmpegMissing, find_ffmpeg

        found = find_ffmpeg(allow_path=True)
        if found is None:
            raise FfmpegMissing()
        if config.endImagePath and not config.startImagePath:
            raise RuntimeError(f"{config.modelName} needs a start frame to follow an end frame (sd.cpp FL2VA takes both).")
        seed = config.seed if config.seed is not None else int(time.time())
        aligned = replace(config, width=width, height=height, numFrames=frames, fps=_H3_FPS)
        with tempfile.TemporaryDirectory(prefix="chaosengine-sdcpp-h3-") as tmpdir:
            output_path = Path(tmpdir) / f"sdcpp-h3-{seed}.webm"
            # The start (and end) still at the clip's aligned size, covered and centre-cropped as the other engines
            # do, so sd.cpp neither stretches it nor sees a size other than the clip's.
            frames_in: dict[str, str] = {}
            for flag, source in (("--init-img", config.startImagePath), ("--end-img", config.endImagePath)):
                if source:
                    from backend_service.video_runtime.pipeline_helpers import load_start_image

                    still = Path(tmpdir) / f"h3{flag.replace('-', '_')}.png"
                    load_start_image(source, width, height).save(still, format="PNG")
                    frames_in[flag] = str(still)
            args = self._build_h3_cli_args(
                binary=binary,
                config=aligned,
                files=files,
                output_path=output_path,
                seed=seed,
                offload=platform.system() != "Darwin",
                images=frames_in,
            )
            output_bytes = self._run_subprocess(
                args=args, config=aligned, output_path=output_path, env={**os.environ, "SD_FFMPEG_PATH": found[0]}
            )
        return GeneratedVideo(
            seed=seed,
            bytes=output_bytes,
            extension="webm",
            mimeType="video/webm",
            durationSeconds=round(frames / _H3_FPS, 3),
            frameCount=frames,
            fps=_H3_FPS,
            width=width,
            height=height,
            runtimeLabel=_RUNTIME_LABEL,
            runtimeNote=(
                "MiniMax H3 via sd.cpp (territory-limited licence; not tested by the maintainers). "
                f"Sides align to 32 and frames to 17k+5: {width}x{height}, {frames} frames at 24 fps."
            ),
            effectiveSteps=config.steps,
            effectiveGuidance=1.0,
        )

    def _resolve_h3_files(self, config: VideoGenerationConfig) -> dict[str, str]:
        """Local paths for each sd.cpp input of the row. Never downloads: a missing file is an error."""
        from backend_service.helpers.video import _find_video_variant

        variant = _find_video_variant(config.modelId) or {}
        sources = variant.get("sdcppFiles") or {}
        if not sources:
            raise RuntimeError(f"{config.modelName} does not list its sd.cpp files in the catalog.")
        try:
            from huggingface_hub import hf_hub_download  # type: ignore
        except ImportError as exc:
            raise RuntimeError(f"huggingface_hub is required to find the model files: {exc}") from exc
        resolved: dict[str, str] = {}
        for flag, source in sources.items():
            try:
                resolved[flag] = hf_hub_download(
                    repo_id=source["repo"], filename=source["file"], local_files_only=True,
                    **hub_cache_kwargs(source["repo"], source["file"]),
                )
            except Exception as exc:  # noqa: BLE001 - any miss reads the same to the user
                raise RuntimeError(
                    f"{config.modelName} is missing {source['file']} from {source['repo']}. Download it from "
                    "Video > Models first."
                ) from exc
        return resolved

    def _build_h3_cli_args(
        self,
        *,
        binary: Path,
        config: VideoGenerationConfig,
        files: dict[str, str],
        output_path: Path,
        seed: int,
        offload: bool,
        images: dict[str, str] | None = None,
    ) -> list[str]:
        """The audio-video command from docs/models/minimax_h3.md at sd.cpp f5917dd ("Legacy CLI"; unchanged since 3f8527a).

        Text to audio-video by default; ``images`` adds ``--init-img`` (a start still, I2VA) and ``--end-img`` (with a
        start still, FL2VA), the doc's "First/last-frame conditioning" (also in the 682da3a build's ``--help``).

        Guidance is always 1 (the weights are CFG-distilled), so no negative prompt is passed. ``--offload-to-cpu``
        only off macOS (unified memory gains nothing from it). Width, height and frames arrive aligned.
        """
        args: list[str] = [
            str(binary),
            "-M", "vid_gen",
            "--diffusion-model", files["--diffusion-model"],
            "--vae", files["--vae"],
            "--audio-vae", files["--audio-vae"],
            "--llm", files["--llm"],
            "-p", config.prompt,
            "--cfg-scale", "1",
            "-W", str(config.width),
            "-H", str(config.height),
            "--steps", str(config.steps),
            "--seed", str(seed),
            "--diffusion-fa",
            "--rng", "cpu",
            "--fps", str(_H3_FPS),
            "--video-frames", str(config.numFrames),
            "-o", str(output_path),
        ]
        for flag in ("--init-img", "--end-img"):
            if images and images.get(flag):
                args.extend([flag, images[flag]])
        if offload:
            args.append("--offload-to-cpu")
        return args

    # ------------------------------------------------------------------
    # CLI builders + subprocess plumbing
    # ------------------------------------------------------------------

    def _resolve_gguf_path(self, config: VideoGenerationConfig) -> str:
        """Resolve the absolute on-disk path for the GGUF transformer.

        The catalog variant carries ``ggufRepo`` (HF repo) + ``ggufFile``
        (filename within the repo); the standard diffusers download
        machinery pulls them into the HF cache. Reuse that — we just
        re-resolve the file path so sd.cpp can read it directly.
        """
        if not config.ggufFile or not config.ggufRepo:
            raise RuntimeError(
                "GGUF transformer required for sd.cpp video. Catalog variant "
                "must pin ``ggufRepo`` + ``ggufFile``."
            )
        try:
            from huggingface_hub import hf_hub_download  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                f"huggingface_hub is required to resolve the GGUF path: {exc}"
            ) from exc
        return hf_hub_download(
            repo_id=config.ggufRepo,
            filename=config.ggufFile,
            **hub_cache_kwargs(config.ggufRepo, config.ggufFile),
        )

    def _build_cli_args(
        self,
        *,
        binary: Path,
        config: VideoGenerationConfig,
        model_path: str,
        output_path: Path,
        seed: int,
    ) -> list[str]:
        """Map a ``VideoGenerationConfig`` onto sd.cpp's CLI flags.

        The mapping mirrors the ``--help`` output of leejet's master tip
        as of 2026-04-29 (master-593). If a future sd.cpp release renames
        a flag (e.g. ``--video-frames`` → ``--frames``) update here. The
        binary fails fast on unknown flags so a regression surfaces as a
        clean stderr message rather than silently bad output.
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
            "--cfg-scale",
            f"{config.guidance:g}",
            "--seed",
            str(seed),
            "-o",
            str(output_path),
            "--video-frames",
            str(config.numFrames),
            "--fps",
            str(config.fps),
        ]
        if config.negativePrompt:
            args.extend(["--negative-prompt", config.negativePrompt])
        return args

    def _run_subprocess(
        self,
        *,
        args: list[str],
        config: VideoGenerationConfig,
        output_path: Path,
        env: dict[str, str] | None = None,
    ) -> bytes:
        """Spawn ``sd``, stream stdout into ``VIDEO_PROGRESS``, read result.

        Uses ``stderr=STDOUT`` so the same parser sees both info-level
        progress lines and any error chatter. Tail of the output is kept
        in ``last_lines`` so a non-zero exit can include the last few
        lines in the raised RuntimeError. Cancellation is cooperative:
        we poll ``VIDEO_PROGRESS.is_cancelled()`` per stdout line and
        terminate the child if a cancel comes in mid-run.
        """
        from backend_service.progress import VIDEO_PROGRESS, GenerationCancelled

        proc = subprocess.Popen(
            args,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
        )

        last_lines: list[str] = []
        try:
            stdout = proc.stdout
            if stdout is None:
                proc.wait()
                raise RuntimeError("sd.cpp subprocess produced no stdout.")
            for line in stdout:
                stripped = line.rstrip()
                last_lines.append(stripped)
                if len(last_lines) > _LAST_OUTPUT_LINES:
                    last_lines.pop(0)

                parsed = parse_step(stripped)
                if parsed:
                    VIDEO_PROGRESS.set_step(parsed[0], total=parsed[1])

                if VIDEO_PROGRESS.is_cancelled():
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    raise GenerationCancelled("Video generation cancelled by user")

            rc = proc.wait()
        except BaseException:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            raise

        if rc != 0:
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
