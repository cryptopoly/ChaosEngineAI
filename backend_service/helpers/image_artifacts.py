"""Image artifact storage.

Daily-folder layout for generated images, JSON-sidecar metadata, hydrate /
load / find / delete CRUD over the on-disk gallery.

Extracted from ``backend_service/helpers/images.py`` as part of the
v0.8.0 refactor. Re-exported from ``helpers.images`` so existing
``from backend_service.helpers.images import _save_image_artifact``-style
imports keep working.
"""

from __future__ import annotations

import base64
import itertools
import json
import shutil
import urllib.parse
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

from backend_service.catalog.image_models import current_image_id
from backend_service.helpers.atomic_file import when_free, write_atomic
from backend_service.helpers.output_files import media_beside, metadata_files, metadata_to_delete, saved_path
from backend_service.helpers.output_records import is_meant, named_as_other_kind, saved_id, with_own_ids


def _image_output_directory(image_outputs_dir: Path, created_at: str | None = None) -> Path:
    day_label = (created_at or datetime.utcnow().isoformat())[:10]
    output_dir = image_outputs_dir / day_label
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _preview_address(artifact_id: str) -> str:
    return f"/api/images/outputs/{urllib.parse.quote(artifact_id, safe='')}/preview" if artifact_id else ""


def _hydrate_image_artifact(payload: dict[str, Any]) -> dict[str, Any]:
    prompt = str(payload.get("prompt") or "")
    model_name = str(payload.get("modelName") or payload.get("modelId") or "Image model")
    width = int(payload.get("width") or 1024)
    height = int(payload.get("height") or 1024)
    seed = int(payload.get("seed") or 0)
    image_path = str(payload.get("imagePath") or "")
    metadata_path = str(payload.get("metadataPath") or "")
    artifact_id = str(payload.get("artifactId") or "")
    return {
        "artifactId": artifact_id,
        "modelId": current_image_id(str(payload.get("modelId") or "")),
        "modelName": model_name,
        "prompt": prompt,
        "negativePrompt": str(payload.get("negativePrompt") or ""),
        "width": width,
        "height": height,
        "steps": int(payload.get("steps") or 24),
        "guidance": float(payload.get("guidance") or 5.5),
        "seed": seed,
        "createdAt": str(payload.get("createdAt") or datetime.utcnow().replace(microsecond=0).isoformat() + "Z"),
        "durationSeconds": float(payload.get("durationSeconds") or 0.0),
        "timings": payload.get("timings") if isinstance(payload.get("timings"), dict) else None,
        # An address, never the picture itself (routes/images.py sends it): the list must stay small.
        "previewUrl": _preview_address(artifact_id),
        "imagePath": image_path or None,
        "metadataPath": metadata_path or None,
        "runtimeLabel": str(payload.get("runtimeLabel") or ""),
        "runtimeNote": str(payload.get("runtimeNote") or "") or None,
        "qualityPreset": str(payload.get("qualityPreset") or "") or None,
        "draftMode": bool(payload.get("draftMode")),
        "referenceImagePaths": list(payload.get("referenceImagePaths") or []) or None,
        "imageStrength": payload.get("imageStrength") if isinstance(payload.get("imageStrength"), (int, float)) else None,
        # Set on an upscaled picture: the scale and where it came from (routes/image_upscale.py).
        "upscale": payload.get("upscale") if isinstance(payload.get("upscale"), dict) else None,
        "projectId": str(payload.get("projectId") or "") or None,
        "projectName": str(payload.get("projectName") or "") or None,
        "shotId": str(payload.get("shotId") or "") or None,
    }


def missing_pictures(*saved: Any) -> list[str]:
    """Which of the paths a saved picture or clip was made from are no longer files. Only ever given a record's own
    paths, never a request's: the answer would otherwise tell a caller what is on the disk."""
    gone = []
    for path in saved:
        try:
            if path and not Path(str(path)).is_file():
                gone.append(str(path))
        except (OSError, ValueError):
            gone.append(str(path))
    return gone


def _with_settings(data: bytes, artifact: dict[str, Any]) -> bytes:
    from backend_service.helpers.output_metadata import embed_png_settings, generation_settings

    try:
        return embed_png_settings(data, generation_settings(artifact))
    except Exception:
        return data


def free_bytes(folder: Path) -> int | None:
    """What is free on the disk ``folder`` is on, or will be once it is made; None when that cannot be read."""
    while not folder.exists() and folder != folder.parent:
        folder = folder.parent
    try:
        return shutil.disk_usage(folder).free
    except OSError:
        return None


def _save_image_artifact(artifact: dict[str, Any], image_outputs_dir: Path) -> dict[str, Any]:
    """Both files or neither: an error (a full disk) leaves no empty picture and no picture without its settings."""
    from backend_service.helpers.provenance import stamp

    artifact = stamp(artifact)
    created_at = str(artifact.get("createdAt") or datetime.utcnow().replace(microsecond=0).isoformat() + "Z")
    output_dir = _image_output_directory(image_outputs_dir, created_at)
    artifact_id = str(artifact["artifactId"])
    extension = str(artifact.get("imageExtension") or "").lstrip(".")
    preview_url = str(artifact.get("previewUrl") or "")
    if not extension:
        extension = "svg" if preview_url.startswith("data:image/svg+xml") else "png"
    image_path = output_dir / f"{artifact_id}.{extension}"
    metadata_path = output_dir / f"{artifact_id}.json"
    image_bytes = artifact.get("imageBytes")
    if isinstance(image_bytes, str):
        image_bytes = base64.b64decode(image_bytes.encode("ascii"))

    if isinstance(image_bytes, (bytes, bytearray)):
        if not image_bytes:
            raise ValueError(
                f"Cannot persist image artifact '{artifact_id}': the runtime "
                "returned zero image bytes. The engine likely failed silently "
                "— check the backend log for this generation."
            )
        content = _with_settings(bytes(image_bytes), artifact)
    elif preview_url.startswith("data:image/svg+xml"):
        content = urllib.parse.unquote(preview_url.split(",", 1)[1]).encode("utf-8")
    elif ";base64," in preview_url:
        encoded = preview_url.split(";base64,", 1)[1]
        decoded = base64.b64decode(encoded.encode("ascii"))
        if not decoded:
            raise ValueError(
                f"Cannot persist image artifact '{artifact_id}': decoded "
                "preview data was empty."
            )
        content = _with_settings(decoded, artifact)
    else:
        raise ValueError(
            f"Cannot persist image artifact '{artifact_id}': no image bytes "
            "or preview data supplied by the generation pipeline."
        )

    persisted = {
        **artifact,
        "imagePath": str(image_path),
        "metadataPath": str(metadata_path),
    }
    metadata_payload = {
        key: value
        for key, value in persisted.items()
        if key not in {"imageBytes", "imageMimeType", "imageExtension", "previewUrl"}
    }
    write_atomic(image_path, content)
    try:
        write_atomic(metadata_path, json.dumps(metadata_payload, indent=2))
    except OSError:
        image_path.unlink(missing_ok=True)
        raise
    return _hydrate_image_artifact(persisted)


def _read_metadata(metadata_path: Path, image_outputs_dir: Path) -> dict[str, Any] | None:
    from backend_service.helpers.image_preview import PICTURE_TYPES

    try:
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    picture = saved_path(metadata_path, payload.get("imagePath"), PICTURE_TYPES, ".svg", image_outputs_dir)
    return {**payload, "imagePath": picture, "metadataPath": str(metadata_path)}


def _image_output_payloads(image_outputs_dir: Path) -> Iterator[dict[str, Any]]:
    for metadata_path in image_outputs_dir.rglob("*.json") if image_outputs_dir.exists() else []:
        payload = _read_metadata(metadata_path, image_outputs_dir)
        if payload is not None:
            yield payload


def _load_image_outputs(image_outputs_dir: Path) -> list[dict[str, Any]]:
    payloads = with_own_ids(list(_image_output_payloads(image_outputs_dir)), image_outputs_dir)
    outputs = [_hydrate_image_artifact(payload) for payload in payloads]
    # Newest first. The pictures of a batch share their second and count their seeds up: those go in the order made.
    outputs.sort(key=lambda item: (item["seed"], item["artifactId"]))
    outputs.sort(key=lambda item: str(item.get("createdAt") or ""), reverse=True)
    return outputs


def _image_output_payload(artifact_id: str, image_outputs_dir: Path) -> dict[str, Any] | None:
    """One saved picture's metadata as stored, read from its own file: one picture must not cost the whole list."""
    files = itertools.chain.from_iterable(
        metadata_files(name, image_outputs_dir) for name in dict.fromkeys((artifact_id, saved_id(artifact_id))))
    named = (_read_metadata(path, image_outputs_dir) for path in files)
    # Every file is read only for a metadata file that was renamed.
    for payload in itertools.chain(named, _image_output_payloads(image_outputs_dir)):
        if payload is not None and is_meant(payload, artifact_id, image_outputs_dir):
            return {**payload, "artifactId": artifact_id}
    return None


def _find_image_output(artifact_id: str, image_outputs_dir: Path) -> dict[str, Any] | None:
    payload = _image_output_payload(artifact_id, image_outputs_dir)
    return _hydrate_image_artifact(payload) if payload is not None else None


def _delete_image_output(artifact_id: str, image_outputs_dir: Path) -> bool:
    """False when there is no such picture. The picture goes first and its metadata after it, so one that cannot be
    deleted (open in another program on Windows, a folder that may not be changed) stays whole and raises ``OSError``."""
    from backend_service.helpers.image_preview import PICTURE_TYPES, forget_previews

    shown = _image_output_payload(artifact_id, image_outputs_dir)
    metadata_path = metadata_to_delete(artifact_id, shown, image_outputs_dir)
    if metadata_path is None:
        return False
    clip = named_as_other_kind(metadata_path, "imagePath", "videoPath")
    if clip:
        from backend_service.helpers.video_artifacts import _CLIP_TYPES
        from backend_service.helpers.video_poster import forget_poster

        media = media_beside(metadata_path, clip, _CLIP_TYPES, ".mp4")
        if media.is_file():
            forget_poster(media.resolve(), image_outputs_dir)
    else:
        # Metadata that cannot be read or names no picture may still have its drawing beside it.
        media = media_beside(metadata_path, (shown or {}).get("imagePath"), PICTURE_TYPES, ".svg")
        if media.is_file():
            forget_previews(media.resolve(), image_outputs_dir)
    for path in (media, metadata_path):
        when_free(lambda path=path: path.unlink(missing_ok=True))
    return True
