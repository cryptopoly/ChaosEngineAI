"""Which build of a picture or clip model this backend holds, and which one a request loads.

One repository has several builds: the full weights, a GGUF file, a speed LoRA, a Nunchaku pack, 4 bits on load. Going
from one to another loads the weights again, so the memory gate must not read "the same repository" as "nothing to
load". A build is named by the key the diffusers engines compare themselves before they load; the warm MLX picture
engine is asked what it holds. stable-diffusion.cpp runs one process per picture or clip and holds nothing.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Callable


def _mflux_key(repo: Any, bits: Any) -> str:
    return f"mflux::{repo}::{bits or 'full'}"


def picture_key(row: dict[str, Any], body: Any = None) -> str:
    """The build a picture of this catalogue row loads (``body``: the request, whose switches can change it)."""
    engine = str(row.get("engine") or "diffusers").lower()
    if engine == "mflux":
        return _mflux_key(row.get("repo"), row.get("mfluxQuantize"))
    if engine != "diffusers":
        return f"{engine}::{row.get('id')}"
    from backend_service.image_runtime import DiffusersTextToImageEngine

    return DiffusersTextToImageEngine._build_variant_key(
        repo=str(row.get("repo") or ""),
        gguf_file=row.get("ggufFile"),
        lora_repo=row.get("loraRepo"),
        lora_file=row.get("loraFile"),
        lora_scale=row.get("loraScale"),
        preview_vae=bool(getattr(body, "previewVae", False)),
        nunchaku_repo=row.get("nunchakuRepo"),
        nunchaku_file=row.get("nunchakuFile"),
        fp8_layerwise_casting=bool(getattr(body, "fp8LayerwiseCasting", False)),
    )


def clip_key(row: dict[str, Any], body: Any = None) -> str:
    """The build a clip of this catalogue row loads. A start or end picture can need another pipeline of the same model."""
    from backend_service.ltx2_mlx_runtime import _is_ltx2_mlx_repo
    from backend_service.video_runtime import DiffusersVideoEngine

    repo = str(row.get("repo") or "")
    if _is_ltx2_mlx_repo(repo):
        return repo  # one build a repository, and the same pipeline from words and from a picture
    run = SimpleNamespace(repo=repo, startImagePath=getattr(body, "startImagePath", None),
                          endImagePath=getattr(body, "endImagePath", None))
    return DiffusersVideoEngine._build_variant_key(
        repo=repo,
        gguf_file=row.get("ggufFile"),
        use_nf4=bool(getattr(body, "useNf4", False)) or row.get("loadQuantization") == "nf4",
        lora_repo=row.get("loraRepo"),
        lora_file=row.get("loraFile"),
        lora_scale=row.get("loraScale"),
        preview_vae=bool(getattr(body, "previewVae", False)),
        distill_repo=row.get("distillTransformerRepo"),
        distill_high_file=row.get("distillTransformerHighNoiseFile"),
        distill_low_file=row.get("distillTransformerLowNoiseFile"),
        distill_precision=row.get("distillTransformerPrecision"),
        image_input=DiffusersVideoEngine._uses_image_pipeline(run),
        end_image=DiffusersVideoEngine._uses_end_image(run),
    )


def _row_of(key: str, families: list[dict[str, Any]], key_of: Callable[[dict[str, Any]], str]) -> dict[str, Any] | None:
    """The catalogue row that was loaded under ``key``: of those whose own parts are all in it, the one with the most
    (the rest of the key is what the request added, like a preview VAE)."""
    held = set(key.split("::"))
    repo = [row for family in families for row in family["variants"] if str(row.get("repo") or "") in held]
    found = [(parts, row) for row in repo for parts in (set(key_of(row).split("::")),) if parts <= held]
    return max(found, key=lambda item: len(item[0]))[1] if found else None


def loaded_picture(runtime: Any) -> tuple[str | None, dict[str, Any] | None, float | None]:
    """What the picture runtime holds: its key, its catalogue row, and the memory a process of its own holds for it
    (the warm MLX engine; ``None`` for a pipeline in this process)."""
    repo = getattr(runtime, "loaded_repo", None)
    if not repo:
        return None, None, None
    from backend_service.catalog import IMAGE_MODEL_FAMILIES
    from backend_service.helpers.images import _find_image_variant_by_repo

    engine, held_gb = getattr(runtime, "_diffusers", None), None
    if engine is not None and not engine.loaded_repo:
        from backend_service.image_runtime import mflux_engine

        status = (mflux_engine._WORKER.status() if mflux_engine._WORKER is not None else None) or {}
        held = status.get("loaded") or {}
        # ``repo`` made the last finished picture: after a cancelled one the engine may hold another model, or none.
        family = mflux_engine.mflux_family_for_repo(repo)
        same = family is not None and held.get("model") == family.model
        key = _mflux_key(repo if same else held.get("model"), held.get("quantize"))
        held_gb = status.get("footprint_gb")
    else:
        key = getattr(engine, "_loaded_variant_key", None) or repo
    return key, _row_of(key, IMAGE_MODEL_FAMILIES, picture_key) or _find_image_variant_by_repo(repo), held_gb


def loaded_clip(runtime: Any) -> tuple[str | None, dict[str, Any] | None]:
    """What the clip runtime holds: its key and its catalogue row."""
    from backend_service.catalog import VIDEO_MODEL_FAMILIES
    from backend_service.helpers.video import _find_video_variant_by_repo

    try:
        repo = str(runtime.capabilities().get("loadedModelRepo") or "")
    except Exception:  # noqa: BLE001 - a runtime that cannot be asked counts as holding nothing
        repo = ""
    if not repo:
        return None, None
    key = getattr(getattr(runtime, "_engine", None), "_loaded_variant_key", None) or repo
    return key, _row_of(key, VIDEO_MODEL_FAMILIES, clip_key) or _find_video_variant_by_repo(repo)
