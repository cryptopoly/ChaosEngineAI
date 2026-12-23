"""Stateless pipeline helpers for ``DiffusersVideoEngine``.

Seven helpers lifted out of ``video_runtime/__init__.py``:

* ``finalize_config`` — apply per-model defaults + frame alignment +
  scheduler resolution + Phase E2 CFG
  decay note. Returns a frozen config + per-run notes.
* ``swap_scheduler`` — replace the pipeline's scheduler class with the
  one named in ``_SCHEDULER_CLASSES``.
* ``build_pipeline_kwargs`` — build the dict of kwargs the diffusers
  pipeline accepts. Per-pipeline shaping (LTX-Video frame_rate +
  decode params, HunyuanVideo negative-prompt rejection).
* ``make_step_callback`` — build the per-step callback the diffusers
  pipeline calls during sampling. Wires four concerns into one
  callback: progress reporting, cooperative cancel, Phase E2 CFG
  decay, and FU-018 part 2 preview VAE thumbnails.
* ``invoke_pipeline`` — run a diffusers video pipeline and return
  the first batch's frames; handles older-diffusers fallback for
  ``callback_on_step_end`` and ``negative_prompt`` rejection paths.
* ``encode_frames_to_mp4`` — write a list of PIL frames to mp4 bytes
  via ``diffusers.utils.export_to_video`` or the imageio fallback.
* ``pipeline_class_for_repo`` — look up the diffusers pipeline class
  for a repo via ``PIPELINE_REGISTRY``.

Extracted from ``backend_service/video_runtime/__init__.py`` as part
of the v0.8.0 Phase 1c-14 refactor.
"""

from __future__ import annotations

import importlib
import os
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any

from backend_service.progress import GenerationCancelled, VIDEO_PROGRESS
from backend_service.video_runtime.defaults import (
    _SCHEDULER_CLASSES,
    _align_wan_num_frames,
)
from backend_service.video_runtime.repos import (
    IMAGE_TO_VIDEO_REGISTRY,
    PIPELINE_REGISTRY,
    _LTX_DEFAULT_NEGATIVE_PROMPT,
    _VIDEO_PIPELINE_DEFAULTS,
)
from backend_service.video_runtime.types import VideoGenerationConfig


def finalize_config(
    config: VideoGenerationConfig,
) -> tuple[VideoGenerationConfig, list[str]]:
    """Frame alignment + scheduler resolution. Steps and guidance run as asked (M4).

    Centralised so VIDEO_PROGRESS, the cache strategy hook, and the
    pipeline invocation all see the same resolved values. Returns a
    new (frozen) config + a list of human-readable notes the caller
    publishes to the run log.
    """
    notes: list[str] = []
    steps, guidance = int(config.steps), float(config.guidance)

    aligned_frames, frame_note = _align_wan_num_frames(config.repo, config.numFrames)
    if frame_note:
        notes.append(frame_note)

    # Scheduler: explicit request > model default > leave alone.
    requested_scheduler = (config.scheduler or "").strip().lower() or None
    if requested_scheduler == "auto":
        requested_scheduler = None
    scheduler = requested_scheduler or _VIDEO_PIPELINE_DEFAULTS.get(config.repo, {}).get("scheduler")
    if scheduler and scheduler not in _SCHEDULER_CLASSES:
        notes.append(
            f"Unknown scheduler {scheduler!r} — keeping the pipeline default."
        )
        scheduler = None

    # LTX-Video: surface the auto-tuned decode params + frame_rate
    # conditioning so the user sees why output quality matches the
    # Lightricks reference even though we didn't expose new sliders.
    if config.repo == "Lightricks/LTX-Video":
        notes.append(
            f"LTX-Video auto-tuned to Lightricks reference defaults: "
            f"frame_rate={int(config.fps)} (model conditioning), "
            f"decode_timestep=0.05, decode_noise_scale=0.025, "
            f"guidance_rescale=0.7."
        )

    # Phase E2 — CFG decay note. Only surfaces when decay actually
    # has somewhere to ramp (initial CFG > 1.5 — the floor that
    # keeps classifier-free guidance enabled throughout the loop).
    _CFG_DECAY_FLOOR = 1.5
    if config.cfgDecay and guidance > _CFG_DECAY_FLOOR and steps > 1:
        notes.append(
            f"CFG decay enabled: linearly ramping guidance_scale from "
            f"{guidance:.2f} (step 0) to {_CFG_DECAY_FLOOR} (final step) — "
            f"flow-match video models oversaturate when CFG stays high "
            f"throughout sampling. Floor stays above 1.0 so classifier-"
            f"free guidance keeps running 2-batch end-to-end."
        )

    return (
        replace(
            config,
            prompt=config.prompt,
            steps=steps,
            guidance=guidance,
            numFrames=aligned_frames,
            scheduler=scheduler,
        ),
        notes,
    )


def _is_mps(pipeline: Any) -> bool:
    return getattr(getattr(pipeline, "device", None), "type", None) == "mps"


def _use_flow_euler_for_unipc_on_mps(pipeline: Any) -> str | None:
    """Swap a flow-matching UniPC scheduler for flow-match Euler on MPS.

    Diffusers' UniPC solver is numerically unstable on MPS: fed the same inputs
    it follows the CPU trajectory for the first step and then drifts, the error
    roughly doubling every step. Wan's final latents come out several times too
    large (std about 3.4 where a healthy run is about 0.9) and decode as a burnt,
    over-saturated picture. Stepping the scheduler on CPU, or using Euler, fixes
    it. Only flow-prediction configs (Wan) are known to be affected.
    """
    scheduler = getattr(pipeline, "scheduler", None)
    config = getattr(scheduler, "config", None)
    if config is None or config.get("prediction_type") != "flow_prediction":
        return None
    try:
        euler_cls = getattr(importlib.import_module("diffusers"), "FlowMatchEulerDiscreteScheduler", None)
    except Exception:
        return None
    if euler_cls is None:
        return None
    shift = float(config.get("flow_shift") or 1.0)
    pipeline.scheduler = euler_cls(
        num_train_timesteps=int(config.get("num_train_timesteps") or 1000),
        shift=shift,
    )
    return f"UniPC is unstable on MPS; using flow-match Euler (shift {shift:g}) instead."


def swap_scheduler(pipeline: Any, scheduler_id: str | None) -> str | None:
    """Replace the pipeline's scheduler with the requested class.

    Returns a status message (non-None) iff the swap actually happened
    or failed in a user-relevant way. ``None`` means "no swap requested
    or pipeline already on this scheduler" — silent path.
    """
    if not scheduler_id:
        return None
    cls_name = _SCHEDULER_CLASSES.get(scheduler_id)
    if cls_name is None:
        return None
    current_cls = type(getattr(pipeline, "scheduler", None)).__name__
    if cls_name == "UniPCMultistepScheduler" and _is_mps(pipeline):
        if current_cls == "FlowMatchEulerDiscreteScheduler":
            return None  # already swapped on an earlier run of this pipeline
        note = _use_flow_euler_for_unipc_on_mps(pipeline)
        if note is not None:
            return note
    if current_cls == cls_name:
        return None
    try:
        diffusers = importlib.import_module("diffusers")
    except Exception:
        return "Scheduler swap skipped: diffusers import failed."
    scheduler_cls = getattr(diffusers, cls_name, None)
    if scheduler_cls is None:
        return (
            f"Scheduler {scheduler_id!r} ({cls_name}) not available in the "
            "installed diffusers — keeping the pipeline default."
        )
    try:
        pipeline.scheduler = scheduler_cls.from_config(pipeline.scheduler.config)
    except Exception as exc:  # noqa: BLE001
        return f"Scheduler swap to {scheduler_id!r} failed: {exc}"
    return f"Scheduler swapped to {scheduler_id} ({cls_name})."


def build_pipeline_kwargs(
    config: VideoGenerationConfig,
    generator: Any,
    pipeline: Any,
) -> dict[str, Any]:
    """Per-model kwarg shaping.

    Most diffusers video pipelines accept the same shape, but there are
    small variations — e.g. HunyuanVideoPipeline does not accept a
    ``negative_prompt`` argument in its canonical signature.
    """
    kwargs: dict[str, Any] = {
        "prompt": config.prompt,
        "width": config.width,
        "height": config.height,
        "num_frames": config.numFrames,
        "num_inference_steps": config.steps,
        "guidance_scale": config.guidance,
        "generator": generator,
        # Force PIL output so ``encode_frames_to_mp4`` always receives
        # ``list[PIL.Image]``. WanPipeline defaults to ``"np"``, which
        # returns a 5D numpy array (B, F, H, W, C). Our frame
        # post-processing assumes the diffusers PIL convention; a raw
        # numpy tensor leaks through and ``PIL.Image.fromarray`` then
        # raises "Image must have 1, 2, 3 or 4 channels" because it
        # reads the first non-batch dim as height. LTXPipeline
        # already defaults to "pil"; setting it explicitly here is
        # a no-op for LTX and the fix for Wan / Hunyuan / Mochi /
        # CogVideoX (all default to "np").
        "output_type": "pil",
    }
    lowered_repo = config.repo.lower()
    if "hunyuanvideo" not in lowered_repo and config.negativePrompt.strip():
        kwargs["negative_prompt"] = config.negativePrompt

    # LTX-Video kwargs parity with Lightricks' reference defaults.
    pipeline_cls = type(pipeline).__name__ if pipeline is not None else ""
    if pipeline_cls == "LTXPipeline":
        kwargs["frame_rate"] = int(config.fps)
        kwargs["decode_timestep"] = 0.05
        kwargs["decode_noise_scale"] = 0.025
        kwargs["guidance_rescale"] = 0.7
        if not kwargs.get("negative_prompt"):
            kwargs["negative_prompt"] = _LTX_DEFAULT_NEGATIVE_PROMPT
    # Private kwargs consumed by ``invoke_pipeline`` — pop'd before
    # passing to the diffusers pipeline.
    if pipeline_cls == "WanImageToVideoPipeline":
        if not config.startImagePath:
            raise RuntimeError("This run loaded the image-to-video pipeline but has no start image.")
        kwargs["image"] = load_start_image(config.startImagePath, config.width, config.height)
    if pipeline_cls == "Kandinsky6TI2VAPipeline" and config.startImagePath:
        # One class for both modes: a start picture conditions the first frame.
        kwargs["image"] = load_start_image(config.startImagePath, config.width, config.height)
    if pipeline_cls in LTX2_PIPELINE_CLASSES:
        _shape_ltx2_kwargs(kwargs, config, pipeline_cls)
    kwargs["__cfg_decay"] = bool(config.cfgDecay) and pipeline_cls not in LTX2_PIPELINE_CLASSES
    kwargs["__preview_vae"] = bool(config.previewVae)
    return kwargs


LTX2_PIPELINE_CLASSES = ("LTX2Pipeline", "LTX2ImageToVideoPipeline", "LTX2ConditionPipeline")

# H.264 CRF the LTX-2.3 pipelines were trained against for conditioning pictures (diffusers' DEFAULT_IMAGE_CRF).
LTX2_IMAGE_CRF = 33
LTX2_5_IMAGE_CRF = 18  # LTX-2.5 saw less compressed pictures; at 33 its clips start softer than the picture


def ltx2_image_crf(repo: str) -> int:
    return LTX2_5_IMAGE_CRF if "LTX-2.5" in repo else LTX2_IMAGE_CRF


def recompress_still(picture: Any, crf: int) -> Any:
    """``picture`` after one frame of H.264 compression at ``crf`` (ffmpeg's libx264); unchanged when it cannot be done.

    Same operation as diffusers' ``apply_image_conditioning_crf``, which needs PyAV. Without a libx264 ffmpeg the
    picture is used as it is: the clip still follows it, slightly less closely.
    """
    if crf <= 0:
        return picture
    import subprocess  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    from backend_service.storyboard import ffmpeg_bin  # noqa: PLC0415

    found = ffmpeg_bin.find_ffmpeg(allow_path=True)
    if found is None:
        return picture
    try:
        if ffmpeg_bin.h264_encoder() != "libx264":
            return picture
    except RuntimeError:
        return picture
    width, height = picture.size[0] // 2 * 2, picture.size[1] // 2 * 2  # yuv420p needs even sides
    if width < 2 or height < 2:
        return picture
    with tempfile.TemporaryDirectory(prefix="chaosengine-crf-") as tmp:
        folder = Path(tmp)
        picture.crop((0, 0, width, height)).save(folder / "in.png")
        encode = [found[0], "-hide_banner", "-loglevel", "error", "-y", "-i", str(folder / "in.png"), "-frames:v", "1",
                  "-c:v", "libx264", "-preset", "veryfast", "-crf", str(int(crf)), "-pix_fmt", "yuv420p", str(folder / "c.mp4")]
        decode = [found[0], "-hide_banner", "-loglevel", "error", "-y", "-i", str(folder / "c.mp4"), "-frames:v", "1",
                  str(folder / "out.png")]
        try:
            for command in (encode, decode):
                if subprocess.run(command, capture_output=True, timeout=120).returncode != 0:
                    return picture
            with Image.open(folder / "out.png") as result:
                return result.convert("RGB").copy()
        except (OSError, subprocess.TimeoutExpired):
            return picture


def _shape_ltx2_kwargs(kwargs: dict[str, Any], config: VideoGenerationConfig, pipeline_cls: str) -> None:
    """LTX-2's own arguments: frame rate, the distilled sigma schedule, and the start / end pictures.

    Video and sound are made together; guidance is the pipeline's own multi-term scheme, so the CFG decay that Wan and
    LTX-Video use is off (``build_pipeline_kwargs`` sets that flag). The distilled model is told to run its fixed
    8-step schedule at guidance 1 and gets no negative prompt (it would be ignored at guidance 1). One pass per step
    needs all six guidance terms off: the pipeline's own defaults for the other five run the model four times.

    Two switches bring the old behaviour back, for a comparison at the same seed: ``CHAOSENGINE_LTX2_EXTRA_PASSES=1``
    (the four passes) and ``CHAOSENGINE_LTX25_NO_BOS=1`` (LTX-2.5 without its start token).
    """
    from backend_service.video_runtime.ltx25_loader import is_ltx25_repo
    from backend_service.video_runtime.repos import is_ltx2_distilled_repo

    kwargs["frame_rate"] = float(config.fps)
    # The pictures are re-compressed here (with ffmpeg) instead of by the pipeline, which would need PyAV: the model
    # was trained on H.264-compressed conditioning frames and follows them better so.
    kwargs["image_crf"] = 0
    crf = ltx2_image_crf(config.repo)
    if is_ltx2_distilled_repo(config.repo):
        from diffusers.pipelines.ltx2.utils import DISTILLED_SIGMA_VALUES  # noqa: PLC0415

        kwargs["sigmas"] = list(DISTILLED_SIGMA_VALUES)
        kwargs["num_inference_steps"] = 8
        kwargs["guidance_scale"] = 1.0
        if os.environ.get("CHAOSENGINE_LTX2_EXTRA_PASSES") != "1":
            kwargs.update(audio_guidance_scale=1.0, stg_scale=0.0, audio_stg_scale=0.0, modality_scale=1.0,
                          audio_modality_scale=1.0)
        kwargs.pop("negative_prompt", None)
    elif "negative_prompt" not in kwargs:
        from diffusers.pipelines.ltx2.utils import DEFAULT_NEGATIVE_PROMPT  # noqa: PLC0415

        kwargs["negative_prompt"] = DEFAULT_NEGATIVE_PROMPT
    # LTX-2.5's pipeline leaves out the start token its text encoder expects (diffusers issue 15592). Only the pipeline
    # sees it: the saved prompt is ``config.prompt``.
    prompt = config.prompt.strip()
    if is_ltx25_repo(config.repo) and not prompt.startswith("<bos>") and os.environ.get("CHAOSENGINE_LTX25_NO_BOS") != "1":
        kwargs["prompt"] = f"<bos>{prompt}"
    if pipeline_cls == "LTX2ImageToVideoPipeline":
        if not config.startImagePath:
            raise RuntimeError("This run loaded the image-to-video pipeline but has no start image.")
        kwargs["image"] = recompress_still(
            load_start_image(config.startImagePath, config.width, config.height), crf)
    elif pipeline_cls == "LTX2ConditionPipeline":
        from diffusers.pipelines.ltx2.pipeline_ltx2_condition import LTX2VideoCondition  # noqa: PLC0415

        conditions = []
        if config.startImagePath:
            conditions.append(LTX2VideoCondition(
                frames=recompress_still(load_start_image(config.startImagePath, config.width, config.height), crf),
                index=0, strength=1.0, crf=0))
        if config.endImagePath:
            conditions.append(LTX2VideoCondition(
                frames=recompress_still(load_start_image(config.endImagePath, config.width, config.height), crf),
                index=-1, strength=1.0, crf=0))  # a latent index; -1 is the last one (diffusers' own example)
        if not conditions:
            raise RuntimeError("This run loaded the condition pipeline but has no start or end image.")
        kwargs["conditions"] = conditions


def load_start_image(path: str, width: int, height: int) -> Any:
    """The start picture as RGB at the clip's size: scaled to cover it, then centre-cropped (no stretching)."""
    from PIL import Image, ImageOps  # noqa: PLC0415 - Pillow ships with the image runtime

    with Image.open(path) as source:
        picture = ImageOps.exif_transpose(source).convert("RGB")
    return ImageOps.fit(picture, (int(width), int(height)), method=Image.Resampling.LANCZOS)


def make_step_callback(
    total_steps: int,
    initial_guidance: float,
    cfg_decay: bool,
    preview_vae: bool = False,
) -> Any:
    """Build the per-step callback the pipeline calls during sampling.

    Wires four concerns into one callback:
      1. Progress reporting via ``VIDEO_PROGRESS.set_step``.
      2. Cooperative cancel — raise ``GenerationCancelled`` when the
         user hits Cancel on the modal.
      3. Phase E2 CFG decay — linearly ramp ``pipeline.guidance_scale``
         from ``initial_guidance`` at step 0 toward 1.0 at the last
         step. Flow-match video models (LTX, Wan, HunyuanVideo) tend
         to oversaturate when CFG is held high through the whole
         schedule; decaying lets the early steps lock semantics
         (high CFG) while late steps preserve fine detail (low CFG).
      4. FU-018 part 2 — when ``preview_vae`` is on, every Nth step
         decode the current latent's middle frame via the swapped
         TAEHV/TAEW preview VAE and publish a base64 PNG to
         ``VIDEO_PROGRESS.set_thumbnail`` for the modal to render.
    """
    # Floor MUST stay strictly above 1.0 so the pipeline's
    # ``do_classifier_free_guidance`` property (``_guidance_scale > 1.0``)
    # does not flip to False mid-loop. If it did, the pipeline would
    # switch from 2-batch (cond+uncond) to 1-batch on the last step
    # while the embeddings + scheduler state are still 2-batch shape,
    # crashing with shape mismatches or producing garbled frames
    # ("Image must have 1, 2, 3 or 4 channels" on Wan, batch
    # dimension errors on LTX).
    decay_floor = 1.5
    decay_active = cfg_decay and total_steps > 1 and initial_guidance > decay_floor
    thumb_active = bool(preview_vae)
    # Stride keeps the polled endpoint payload small. Video
    # latent decode is more expensive than image (5D tensor), so
    # we cap thumbnails at ~6 per gen.
    thumb_stride = max(1, total_steps // 6) if thumb_active else 1

    def _on_step_end(_pipeline: Any, step: int, _timestep: Any, callback_kwargs: dict[str, Any]):
        VIDEO_PROGRESS.set_step(step + 1, total=max(1, total_steps))
        if VIDEO_PROGRESS.is_cancelled():
            try:
                _pipeline._interrupt = True
            except Exception:
                pass
            raise GenerationCancelled(VIDEO_PROGRESS.stall_message() or "Video generation cancelled by user")
        if decay_active:
            # Step `step` just finished (step uses scale set BEFORE it).
            # Set the scale for step `step+1`. Linear ramp from initial
            # at step 0 to decay_floor at step total_steps-1.
            next_step = step + 1
            progress = min(1.0, next_step / max(1, total_steps - 1))
            next_scale = initial_guidance * (1.0 - progress) + decay_floor * progress
            try:
                _pipeline.guidance_scale = float(next_scale)
            except Exception:
                pass
        if thumb_active:
            is_final = (step + 1) >= total_steps
            if is_final or (step % thumb_stride == 0):
                latents = callback_kwargs.get("latents") if callback_kwargs else None
                try:
                    from backend_service.helpers.preview_thumbnails import (
                        decode_video_latent_to_b64,
                    )
                    b64 = decode_video_latent_to_b64(_pipeline, latents)
                    if b64 is not None:
                        VIDEO_PROGRESS.set_thumbnail(b64)
                except Exception:
                    # Best-effort — never fail the gen on a preview
                    # decode error.
                    pass
        return callback_kwargs

    return _on_step_end


def invoke_pipeline(pipeline: Any, kwargs: dict[str, Any]) -> list[Any]:
    """Run the diffusers pipeline and return the first batch's frames.

    Carved out as a seam so tests can stub it without loading real
    weights. Diffusers video pipelines return an output with a
    ``.frames`` attribute shaped like ``list[list[PIL.Image]]`` — one
    inner list per batch item. We only ever render batchSize=1, so
    we return ``result.frames[0]``.

    Wires the diffusers per-step callback into ``VIDEO_PROGRESS`` so the
    UI bar tracks denoising in real time. Falls back to a callback-free
    invocation on older diffusers versions that don't expose the kwarg.
    """
    total_steps = int(kwargs.get("num_inference_steps") or 0)
    initial_guidance = float(kwargs.get("guidance_scale") or 1.0)
    # Phase E2: CFG decay flag is plumbed via a private kwarg the
    # caller pops before passing to the pipeline. Default-on when
    # absent so existing call sites pick up the schedule.
    cfg_decay = bool(kwargs.pop("__cfg_decay", True))
    # FU-018 part 2: previewVae flag plumbs through the same
    # private-kwarg pattern. When on, ``_make_step_callback`` emits
    # a per-step base64 thumbnail decoded via the TAESD/TAEHV swap.
    preview_vae = bool(kwargs.pop("__preview_vae", False))
    callback = make_step_callback(
        total_steps, initial_guidance, cfg_decay, preview_vae=preview_vae,
    )
    kwargs.setdefault("callback_on_step_end", callback)

    try:
        result = pipeline(**kwargs)
    except TypeError as exc:
        message = str(exc)
        # Older diffusers / pipelines that don't accept ``callback_on_step_end``.
        if "callback_on_step_end" in message:
            kwargs = {k: v for k, v in kwargs.items() if k != "callback_on_step_end"}
            try:
                result = pipeline(**kwargs)
            except TypeError as inner:
                if "negative_prompt" in str(inner) and "negative_prompt" in kwargs:
                    kwargs = {k: v for k, v in kwargs.items() if k != "negative_prompt"}
                    result = pipeline(**kwargs)
                else:
                    raise
        elif "negative_prompt" in message and "negative_prompt" in kwargs:
            # Some pipelines reject ``negative_prompt`` even when given a
            # non-empty value. Fall back once without it rather than crashing
            # the whole generation.
            kwargs = {key: value for key, value in kwargs.items() if key != "negative_prompt"}
            result = pipeline(**kwargs)
        else:
            raise

    frames = getattr(result, "frames", None)
    if frames is None:
        raise RuntimeError(
            "Video pipeline result is missing a `.frames` attribute. "
            "This usually means the installed diffusers version returns a "
            "different output shape. Upgrade diffusers: pip install -U diffusers"
        )
    if isinstance(frames, (list, tuple)) and frames and isinstance(frames[0], (list, tuple)):
        out = FrameList(frames[0])
    else:
        out = FrameList(frames)
    # LTX-2 makes sound with the picture: ``result.audio`` is the waveform (batch, channels, samples) and the vocoder
    # config says at what rate. Carried on the frame list so the encoder can put it in the mp4.
    audio = getattr(result, "audio", None)
    if audio is not None:
        out.audio = audio
        vocoder = getattr(pipeline, "vocoder", None)
        rate = getattr(getattr(vocoder, "config", None), "output_sampling_rate", None)
        # Kandinsky 6 states the rate on the pipeline (44.1 kHz), not in its vocoder config.
        rate = rate or getattr(pipeline, "audio_sample_rate", None)
        out.audio_sample_rate = int(rate) if rate else None
    return out


class FrameList(list):
    """The frames of one clip, plus the sound a pipeline made with them (None for silent models)."""

    audio: Any = None
    audio_sample_rate: int | None = None


def encode_frames_to_mp4(frames: list[Any], fps: int) -> bytes:
    """Encode a list of PIL.Image frames to an mp4 byte buffer.

    Carved out as a seam so tests can stub it. We use ``imageio`` +
    ``imageio-ffmpeg`` via the ``diffusers.utils.export_to_video`` helper
    when available (it handles the numpy conversion), and fall back to a
    direct ``imageio`` writer if diffusers hasn't exposed the helper on
    the installed version.
    """
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as handle:
        tmp_path = handle.name
    try:
        export_to_video = None
        try:
            from diffusers.utils import export_to_video as _export  # type: ignore
            export_to_video = _export
        except Exception:
            export_to_video = None

        if export_to_video is not None:
            export_to_video(frames, tmp_path, fps=fps)
        else:
            # Minimal fallback — avoids tying us to diffusers' helper
            # layout. Uses the same pyav backend imageio-ffmpeg ships.
            import numpy as np  # type: ignore
            import imageio  # type: ignore

            # One ffmpeg lookup for the app: point imageio at it and use the encoder it has.
            from backend_service.storyboard import ffmpeg_bin

            found = ffmpeg_bin.find_ffmpeg(allow_path=True)
            if found is not None:
                os.environ.setdefault("IMAGEIO_FFMPEG_EXE", found[0])
            try:
                codec = ffmpeg_bin.h264_encoder() if found is not None else "libx264"
            except RuntimeError:
                codec = "libx264"
            writer = imageio.get_writer(tmp_path, fps=fps, codec=codec, quality=8)
            try:
                for frame in frames:
                    array = np.asarray(frame)
                    if array.ndim == 2:
                        array = np.stack([array] * 3, axis=-1)
                    writer.append_data(array.astype("uint8"))
            finally:
                writer.close()

        return Path(tmp_path).read_bytes()
    finally:
        try:
            Path(tmp_path).unlink(missing_ok=True)
        except OSError:
            pass


def pipeline_class_for_repo(repo: str, image_input: bool = False, end_image: bool = False) -> Any:
    """The diffusers class for ``repo``.

    A run with a start picture gets the repo's image-to-video class; one with an end picture too (or alone) gets its
    condition class when it has one (LTX-2), else the image-to-video class.
    """
    entry = PIPELINE_REGISTRY.get(repo)
    if (image_input or end_image) and repo in IMAGE_TO_VIDEO_REGISTRY:
        entry = IMAGE_TO_VIDEO_REGISTRY[repo]
        if end_image and entry.get("endClassName"):
            entry = {**entry, "class_name": entry["endClassName"]}
    if entry is None:
        raise RuntimeError(
            f"No diffusers pipeline is registered for repo '{repo}'. "
            f"Supported repos: {sorted(PIPELINE_REGISTRY.keys())}"
        )
    class_name = entry["class_name"]
    diffusers = importlib.import_module("diffusers")
    pipeline_cls = getattr(diffusers, class_name, None)
    if pipeline_cls is None:
        raise RuntimeError(
            f"The installed diffusers version does not expose '{class_name}'. "
            "Upgrade diffusers: pip install -U diffusers"
        )
    return pipeline_cls
