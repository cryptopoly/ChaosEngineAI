"""Video artifact storage helpers — daily-folder layout + JSON sidecars.

Mirror of ``helpers/image_artifacts.py`` for the video gallery so both
runtimes write through the same shape. Generated mp4 / webm bytes land
under ``video_outputs/<YYYY-MM-DD>/<artifact_id>.<ext>`` with a sibling
``<artifact_id>.json`` carrying metadata.

Extracted from ``backend_service/helpers/video.py`` as part of the
v0.8.0 refactor. Re-exported from ``helpers.video`` so existing imports
keep working.
"""

from __future__ import annotations

import base64
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from backend_service.helpers.atomic_file import write_atomic
from backend_service.helpers.output_files import media_beside, metadata_to_delete, saved_path
from backend_service.helpers.output_records import is_meant, named_as_other_kind, with_own_ids
from backend_service.helpers.video_audio import mp4_has_audio_file

_CLIP_TYPES = (".mp4", ".webm", ".mov")


def _video_output_directory(video_outputs_dir: Path, created_at: str | None = None) -> Path:
    day_label = (created_at or datetime.utcnow().isoformat())[:10]
    output_dir = video_outputs_dir / day_label
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _artifact_has_audio(payload: dict[str, Any]) -> bool:
    """Saved clips record it; older ones are read from the file (a few KB of headers)."""
    if isinstance(payload.get("hasAudio"), bool):
        return bool(payload["hasAudio"])
    path = str(payload.get("videoPath") or "")
    extension = str(payload.get("videoExtension") or Path(path).suffix.lstrip(".") or "mp4").lower()
    return bool(path) and extension == "mp4" and mp4_has_audio_file(path)


def _number(value: Any) -> float | int | None:
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _hydrate_video_artifact(payload: dict[str, Any]) -> dict[str, Any]:
    prompt = str(payload.get("prompt") or "")
    model_name = str(payload.get("modelName") or payload.get("modelId") or "Video model")
    return {
        "artifactId": str(payload.get("artifactId") or ""),
        "modelId": str(payload.get("modelId") or ""),
        "modelName": model_name,
        "prompt": prompt,
        "negativePrompt": str(payload.get("negativePrompt") or ""),
        "width": int(payload.get("width") or 768),
        "height": int(payload.get("height") or 512),
        "numFrames": int(payload.get("numFrames") or 0),
        "fps": int(payload.get("fps") or 24),
        "steps": int(payload.get("steps") or 0),
        "guidance": float(payload.get("guidance") or 0.0),
        "seed": int(payload.get("seed") or 0),
        "createdAt": str(
            payload.get("createdAt") or datetime.utcnow().replace(microsecond=0).isoformat() + "Z"
        ),
        "durationSeconds": float(payload.get("durationSeconds") or 0.0),
        "timings": payload.get("timings") if isinstance(payload.get("timings"), dict) else None,
        "clipDurationSeconds": float(payload.get("clipDurationSeconds") or 0.0),
        "videoPath": str(payload.get("videoPath") or "") or None,
        "metadataPath": str(payload.get("metadataPath") or "") or None,
        "videoMimeType": str(payload.get("videoMimeType") or "video/mp4"),
        "videoExtension": str(payload.get("videoExtension") or "mp4"),
        "runtimeLabel": str(payload.get("runtimeLabel") or ""),
        "runtimeNote": str(payload.get("runtimeNote") or "") or None,
        "hasAudio": _artifact_has_audio(payload),
        "startImagePath": str(payload.get("startImagePath") or "") or None,
        "endImagePath": str(payload.get("endImagePath") or "") or None,
        "audioPath": str(payload.get("audioPath") or "") or None,  # lip sync: the vocal clip the mouth follows
        # lip sync with several takes (D-110): every take, its seed, sync score and whether it was kept
        "lipSyncTakes": payload.get("lipSyncTakes") if isinstance(payload.get("lipSyncTakes"), list) else None,
        # what the run was asked for; the start is None for a clip saved before these were kept, the takes for the default
        "audioStartSeconds": _number(payload.get("audioStartSeconds")),
        "lipSyncSinging": payload.get("lipSyncSinging") is True,
        "lipSyncTakesAsked": _number(payload.get("lipSyncTakesAsked")),
        "projectId": str(payload.get("projectId") or "") or None,
        "projectName": str(payload.get("projectName") or "") or None,
        "shotId": str(payload.get("shotId") or "") or None,
    }


class ClipNotSaved(RuntimeError):
    """A finished clip that no folder took; the text is a sentence for the user."""


def _save_video_artifact(artifact: dict[str, Any], video_outputs_dir: Path, own_dir: Path | None = None) -> dict[str, Any]:
    """Save into the folder chosen in Settings. When that takes no file (a full disk, a folder that may not be changed),
    a finished clip is not lost: it goes to the app's own folder (``own_dir``), and its note says so."""
    from backend_service.helpers.run_failure import disk_full, with_note

    try:
        return _write_clip(artifact, video_outputs_dir)
    except OSError as exc:
        error = exc
    full = video_outputs_dir if disk_full(error) else None
    why = f"{video_outputs_dir} could not take it ({error.strerror or error})"
    if own_dir is not None and own_dir != video_outputs_dir:
        note = f"This clip is in {own_dir}: " + (f"the disk of {video_outputs_dir} is full." if full else f"{why}.")
        try:
            return _write_clip({**artifact, "runtimeNote": with_note(note, artifact.get("runtimeNote"))}, own_dir)
        except OSError as exc:
            error = exc
            full = full or (own_dir if disk_full(error) else None)
    then = "choose another videos folder in Settings under Storage, then generate again."
    if full:  # a film tells a full disk by "disk is full" (``storyboard/failure.py``) and offers to free space, not to retry
        raise ClipNotSaved(f"The disk is full: there is no room for the clip in {full}. Free some space, or {then}") from error
    raise ClipNotSaved(f"The finished clip could not be saved: {why}. C{then[1:]}") from error


def _write_clip(artifact: dict[str, Any], video_outputs_dir: Path) -> dict[str, Any]:
    """Both files or neither: an error leaves no half clip and no clip without its settings."""
    from backend_service.helpers.provenance import stamp

    artifact = stamp(artifact)
    created_at = str(
        artifact.get("createdAt") or datetime.utcnow().replace(microsecond=0).isoformat() + "Z"
    )
    output_dir = _video_output_directory(video_outputs_dir, created_at)
    artifact_id = str(artifact["artifactId"])
    extension = str(artifact.get("videoExtension") or "mp4").lstrip(".")
    video_path = output_dir / f"{artifact_id}.{extension}"
    metadata_path = output_dir / f"{artifact_id}.json"

    video_bytes = artifact.get("videoBytes")
    if isinstance(video_bytes, str):
        video_bytes = base64.b64decode(video_bytes.encode("ascii"))
    if isinstance(video_bytes, (bytes, bytearray)):
        if not video_bytes:
            raise ValueError(
                f"Cannot persist video artifact '{artifact_id}': the runtime "
                "returned zero video bytes. The engine likely failed silently "
                "— check the backend log for this generation."
            )
        write_atomic(video_path, bytes(video_bytes))
        if extension.lower() == "mp4":
            from backend_service.helpers.output_metadata import embed_mp4_settings, generation_settings

            embed_mp4_settings(video_path, generation_settings(artifact))
    else:
        raise ValueError(
            f"Cannot persist video artifact '{artifact_id}': no raw bytes "
            "supplied. Pass `videoBytes` as bytes from the generation pipeline."
        )

    persisted = {
        **artifact,
        "videoPath": str(video_path),
        "metadataPath": str(metadata_path),
    }
    metadata_payload = {
        key: value
        for key, value in persisted.items()
        if key not in {"videoBytes", "videoMimeType", "videoExtension"}
    }
    try:
        write_atomic(metadata_path, json.dumps(metadata_payload, indent=2))
    except OSError:
        video_path.unlink(missing_ok=True)
        raise
    return _hydrate_video_artifact(persisted)


def _saved_video_outputs(video_outputs_dir: Path) -> list[dict[str, Any]]:
    if not video_outputs_dir.exists():
        return []
    outputs: list[dict[str, Any]] = []
    for metadata_path in video_outputs_dir.rglob("*.json"):
        try:
            payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict):
            continue
        clip = saved_path(metadata_path, payload.get("videoPath"), _CLIP_TYPES, ".mp4", video_outputs_dir)
        outputs.append(_hydrate_video_artifact({**payload, "videoPath": clip, "metadataPath": str(metadata_path)}))
    outputs.sort(key=lambda item: str(item.get("createdAt") or ""), reverse=True)
    return outputs


def _load_video_outputs(video_outputs_dir: Path) -> list[dict[str, Any]]:
    return with_own_ids(_saved_video_outputs(video_outputs_dir), video_outputs_dir)


def _find_video_output(artifact_id: str, video_outputs_dir: Path) -> dict[str, Any] | None:
    for output in _saved_video_outputs(video_outputs_dir):
        if is_meant(output, artifact_id, video_outputs_dir):
            return {**output, "artifactId": artifact_id}
    return None


def _delete_video_output(artifact_id: str, video_outputs_dir: Path) -> bool:
    shown = _find_video_output(artifact_id, video_outputs_dir) if artifact_id else None
    metadata_path = metadata_to_delete(artifact_id, shown, video_outputs_dir)
    if metadata_path is None:
        return False
    picture = named_as_other_kind(metadata_path, "videoPath", "imagePath")
    if picture:
        from backend_service.helpers.image_preview import PICTURE_TYPES, forget_previews

        media = media_beside(metadata_path, picture, PICTURE_TYPES, ".svg")
        if media.is_file():
            forget_previews(media.resolve(), video_outputs_dir)
    else:
        media = media_beside(metadata_path, shown.get("videoPath") if shown else None, _CLIP_TYPES, ".mp4")
    for path in (metadata_path, media):
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
    return True
