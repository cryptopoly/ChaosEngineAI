"""E2E phase 5: Video Studio. ``suite`` is the suite module (helpers, result types, capability probe)."""

from __future__ import annotations

import base64
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from e2e_phases import gpu_runtime_again as _gpu_runtime_again
from e2e_phases import time_estimate as _time_estimate
from e2e_phases import model_licences as _model_licences
from e2e_phases import territory_gate as _territory_gate
from e2e_phases import new_media_rows as _new_media_rows
from e2e_phases import rtx4090_pass as _rtx4090


def run(cap: Any, suite: Any) -> Any:
    phase = suite.PhaseResult(phase=5, name="Video Studio")
    if not cap.backend_reachable:
        phase.status = "skip"
        phase.checks.append(suite.CheckResult("phase 5", "skip", reason="backend not reachable"))
        return phase

    def _catalog():
        rc, payload, _ = suite._cli_json("video-catalog", timeout=15.0)
        if rc != 0:
            return "fail", "catalog fetch failed", {}
        return "pass", "", {"families": len((payload or {}).get("families") or [])}

    def _library():
        rc, payload, _ = suite._cli_json("video-library", timeout=15.0)
        if rc != 0:
            return "fail", "library fetch failed", {}
        return "pass", "", {}

    def _mlx_runtime():
        rc, payload, _ = suite._cli_json("video-mlx-runtime", timeout=10.0)
        if rc != 0:
            return "fail", "video-mlx-runtime failed", {}
        return "pass", "", {"activeEngine": (payload or {}).get("runtime", {}).get("activeEngine")}

    def _generate():
        rc, lib, _ = suite._cli_json("video-library", timeout=15.0)
        models = (lib or {}).get("models") or []
        installed = [m for m in models if m.get("availableLocally") or m.get("hasLocalData")]
        if not installed:
            return "skip", "no video model installed locally", {}
        model_id = installed[0].get("id") or installed[0].get("repo")
        if not model_id:
            return "skip", "could not resolve installed video model id", {}
        # numFrames ≥ 8 per VideoGenerationRequest schema. Prompt is
        # motion-rich + visually interesting at low fidelity (256x256, 4
        # steps, 8 frames) without exploding the runtime — seed=42 pins
        # output so the check stays reproducible across runs.
        rc, payload, err = suite._cli_json(
            "video-generate",
            "ember-orange phoenix gliding through volcanic ash clouds, slow ascending arc, dramatic backlight",
            "--model", model_id, "--steps", "4", "--frames", "8",
            "--width", "256", "--height", "256", "--seed", "42",
            "--timeout", "3600",
        )
        if rc != 0:
            prereq_markers = (
                "Video runtime needs these packages",
                "Install GPU runtime",
                "Install tokenizers",
                "gpu-bundle-install",
                "not installed locally",
                "missingDependencies",
            )
            if any(marker in err for marker in prereq_markers):
                return "skip", f"video runtime prerequisite missing: {err[:240]}", {}
            # FU-060 follow-up: memory gate is correct runtime behaviour —
            # it refuses video gen when the host is short of memory or the
            # model does not fit. Don't fail the build over genuine host
            # load; skip + explain.
            if suite._is_memory_refusal(err):
                return "skip", f"video-generate skipped — host memory gate fired: {err[:240]}", {}
            return "fail", f"video-generate rc={rc}: {err[:300]}", {}
        return "pass", "", {"modelId": model_id, "keys": sorted((payload or {}).keys())[:10] if isinstance(payload, dict) else None}

    # FU-102: diffusers' UniPC scheduler diverges on MPS and Wan came out burnt
    # (over 55 % of the pixels clipped to white). Apple Silicon only; skips when
    # Wan 2.1 T2V 1.3B is not downloaded or ffmpeg is not available.
    def _wan_not_burnt():
        import platform
        import tempfile

        if not (sys.platform == "darwin" and platform.machine() == "arm64"):
            return "skip", "the UniPC divergence is specific to MPS (Apple Silicon)", {}
        model_id = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
        rc, lib, _ = suite._cli_json("video-library", timeout=15.0)
        installed = {m.get("id") for m in ((lib or {}).get("models") or []) if m.get("availableLocally")}
        if model_id not in installed:
            return "skip", "Wan 2.1 T2V 1.3B not downloaded", {}
        try:
            import imageio_ffmpeg  # type: ignore
            import numpy as np  # type: ignore
            from PIL import Image  # type: ignore
        except ImportError as exc:
            return "skip", f"needs imageio-ffmpeg, numpy and Pillow in the test environment: {exc}", {}
        rc, payload, err = suite._cli_json(
            "video-generate", "a calm lake at sunrise, soft pastel colors, gentle ripples, realistic",
            "--model", model_id, "--width", "640", "--height", "352", "--frames", "17",
            "--seed", "7", "--timeout", "2400",
        )
        if rc != 0:
            if suite._is_memory_refusal(err):
                return "skip", f"host memory gate fired: {err[:200]}", {}
            return "fail", f"video-generate rc={rc}: {err[:300]}", {}
        path = ((payload or {}).get("artifact") or {}).get("videoPath")
        if not path:
            return "fail", "video-generate returned no videoPath", {}
        frame_path = Path(tempfile.mkdtemp(prefix="ce-wan-")) / "frame.png"
        done = subprocess.run(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", path,
             "-vf", "select=eq(n\\,16)", "-vframes", "1", str(frame_path)],
            capture_output=True, text=True, timeout=120,
        )
        if done.returncode != 0 or not frame_path.exists():
            return "fail", f"could not read a frame from {path}: {done.stderr[:200]}", {}
        pixels = np.asarray(Image.open(frame_path).convert("RGB"))
        clipped = float((pixels >= 250).mean())
        luma = float((pixels.astype("float64") @ np.array([0.299, 0.587, 0.114])).mean())
        # The burn grows with clip length, so the last frame of a 17-frame clip is read. Thresholds
        # come from two real runs (FU-122: burnt frames 46-69 % clipped at mean luma 232-240, a clean
        # bright beach scene 19-22 % at 226-230); a smoke guard, not a quality metric.
        if clipped > 0.35 or luma > 238:
            return "fail", f"the last frame looks burnt: {clipped:.0%} of pixels clipped to white, mean luma {luma:.0f}", {}
        return "pass", "", {"clippedShare": round(clipped, 4), "meanLuma": round(luma, 1)}

    # LTX-2.5 on its own MLX engine (ltx-2-mlx, own venv). The catalog row must
    # route there, the engine status must answer, and, when the engine and the
    # weights are present, a clip must render with the sizes snapped to 64.
    def _ltx2_engine():
        import platform

        if not (sys.platform == "darwin" and platform.machine() == "arm64"):
            return "skip", "ltx-2-mlx needs Apple Silicon (the LTX-2.5 MLX row is listed there only)", {}
        rc, payload, _ = suite._cli_json("video-catalog", timeout=15.0)
        variants = [v for f in ((payload or {}).get("families") or []) for v in (f.get("variants") or [])]
        row = next((v for v in variants if v.get("id") == "dgrauet/ltx-2.5-mlx-q4"), None)
        if row is None or "ltx-2-mlx" not in str(row.get("runtime") or ""):
            return "fail", "dgrauet/ltx-2.5-mlx-q4 is missing from the video catalog or not routed to ltx-2-mlx", {}
        rc, status, _ = suite._cli_json("ltx2-status", timeout=15.0)
        if rc != 0 or not isinstance(status, dict):
            return "fail", "ltx2-status failed", {}
        if not status.get("installed"):
            return "skip", "the LTX MLX engine is not installed", {}
        if not row.get("availableLocally"):
            return "skip", "LTX-2.5 q4 pack not downloaded", {}
        rc, payload, err = suite._cli_json(
            "video-generate", "a red fox running through fresh snow, soft morning light",
            "--model", "dgrauet/ltx-2.5-mlx-q4", "--width", "500", "--height", "330", "--frames", "26",
            "--seed", "7", "--timeout", "2400",
        )
        if rc != 0:
            if suite._is_memory_refusal(err):
                return "skip", f"host memory gate fired: {err[:200]}", {}
            return "fail", f"video-generate rc={rc}: {err[:300]}", {}
        artifact = (payload or {}).get("artifact") or {}
        if not artifact.get("videoPath"):
            return "fail", "video-generate returned no videoPath", {}
        # 500x330 -> 576x384 (multiples of 64, keeping the shape, 9b07315d) and 26 -> 25 frames: the corrections
        # must reach the artifact.
        if (artifact.get("width"), artifact.get("height")) != (576, 384) or artifact.get("numFrames") != 25:
            return "fail", f"expected 576x384 / 25 frames, got {artifact.get('width')}x{artifact.get('height')} / {artifact.get('numFrames')}", {}
        # LTX-2 writes a stereo track; the gallery and result window rely on this flag (FU-130).
        if artifact.get("hasAudio") is not True:
            return "fail", f"the clip should carry sound but hasAudio={artifact.get('hasAudio')!r}", {}
        return "pass", "", {"seconds": artifact.get("durationSeconds")}

    def _wan_image_to_video():
        # Wan 2.2 TI2V-5B (diffusers) starts a clip from a picture; its end frame is refused (LTX-2 takes both).
        rc, payload, _ = suite._cli_json("video-catalog", timeout=15.0)
        variants = [v for f in ((payload or {}).get("families") or []) for v in (f.get("variants") or [])]
        row = next((v for v in variants if v.get("id") == "Wan-AI/Wan2.2-TI2V-5B-Diffusers"), None)
        if row is None:
            return "skip", "Wan 2.2 TI2V 5B is not in this catalog", {}
        if row.get("acceptsImageInput") is not True or row.get("acceptsEndImage") is not False:
            return "fail", f"flags are acceptsImageInput={row.get('acceptsImageInput')!r}, acceptsEndImage={row.get('acceptsEndImage')!r}", {}
        if "img2video" not in (row.get("taskSupport") or []):
            return "fail", "taskSupport does not list img2video", {}
        picture = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==")
        code, data = suite._voice_http("POST", "/api/storyboard/uploads", body=picture, content_type="application/octet-stream", timeout=30.0)
        handle = (json.loads(data.decode("utf-8")) if code == 200 else {}).get("handle")
        if not handle:
            return "fail", f"picture upload: HTTP {code}", {}
        code, data = suite._voice_http("POST", "/api/video/generate", body=json.dumps({
            "modelId": "Lightricks/LTX-Video", "prompt": "x", "startImagePath": handle}).encode("utf-8"),
            content_type="application/json", timeout=60.0)
        if code != 400 or b"cannot start from an image" not in data:
            return "fail", f"a start picture on a model without image input answered HTTP {code}", {}
        if not row.get("availableLocally"):
            return "pass", "catalog and refusal only (the model is not installed)", {"live": False}
        code, data = suite._voice_http("POST", "/api/video/generate", body=json.dumps({
            "modelId": "Wan-AI/Wan2.2-TI2V-5B-Diffusers", "prompt": "waves rolling in", "startImagePath": handle,
            "endImagePath": handle, "numFrames": 17, "width": 512, "height": 320, "steps": 4, "seed": 1}).encode("utf-8"),
            content_type="application/json", timeout=60.0)
        if code != 400 or b"only a start image" not in data:
            return "fail", f"an end picture answered HTTP {code}, wanted the 400 that says only a start image", {}
        code, data = suite._voice_http("POST", "/api/video/generate", body=json.dumps({
            "modelId": "Wan-AI/Wan2.2-TI2V-5B-Diffusers", "prompt": "waves rolling in", "startImagePath": handle,
            "numFrames": 17, "width": 512, "height": 320, "steps": 4, "seed": 1}).encode("utf-8"),
            content_type="application/json", timeout=3600.0)
        artifact = (json.loads(data.decode("utf-8")) if code == 200 else {}).get("artifact") or {}
        if not artifact.get("videoPath") or not artifact.get("startImagePath"):
            if code == 503 and suite._is_memory_refusal(data.decode("utf-8", "replace")):
                return "skip", "host memory gate fired: " + data.decode("utf-8", "replace")[:160], {}
            return "fail", f"live image-to-video: HTTP {code} {data[:160]!r}", {}
        return "pass", "", {"seconds": artifact.get("durationSeconds"), "live": True}

    def _video_cache_strategy():
        # The video request carries a cache strategy and an interval of 2 to 16 (it used to be dropped, then capped at 1).
        rc, payload, _ = suite._cli_json("video-catalog", timeout=15.0)
        variants = [v for f in ((payload or {}).get("families") or []) for v in (f.get("variants") or [])]
        row = next((v for v in variants if v.get("id") == "Wan-AI/Wan2.2-TI2V-5B-Diffusers"), None)
        if row is None:
            return "skip", "Wan 2.2 TI2V 5B is not in this catalog", {}
        body = {"modelId": "Wan-AI/Wan2.2-TI2V-5B-Diffusers", "prompt": "waves rolling in", "numFrames": 17,
                "width": 512, "height": 320, "steps": 8, "seed": 1, "cacheStrategy": "taylorseer", "cacheRelL1Thresh": 3}
        code, data = suite._voice_http("POST", "/api/video/generate", body=json.dumps(body).encode("utf-8"),
                                 content_type="application/json", timeout=3600.0)
        if code == 422:
            return "fail", f"the request schema rejects a cache strategy: {data[:200]!r}", {}
        if not row.get("availableLocally"):
            return "pass", f"schema accepts the cache fields (HTTP {code}, the model is not installed)", {"live": False}
        artifact = (json.loads(data.decode("utf-8")) if code == 200 else {}).get("artifact") or {}
        if not artifact.get("videoPath"):
            if code == 503 and suite._is_memory_refusal(data.decode("utf-8", "replace")):
                return "skip", "host memory gate fired: " + data.decode("utf-8", "replace")[:160], {}
            return "fail", f"cached live run: HTTP {code} {data[:160]!r}", {}
        note = str(artifact.get("runtimeNote") or "")
        if "TaylorSeer Cache applied" not in note and "TaylorSeer Cache not applied" not in note:
            return "fail", "the runtime note does not say whether the cache was applied: " + note[-160:], {}
        return "pass", "", {"seconds": artifact.get("durationSeconds"), "live": True}

    def _ltx2_diffusers():
        # LTX-2.3 on diffusers (NVIDIA): video and sound together; takes a start and an end picture. Distilled rows
        # run a fixed schedule. Live run only when the 4-bit pack is installed (31 GB).
        rc, payload, _ = suite._cli_json("video-catalog", timeout=15.0)
        variants = [v for f in ((payload or {}).get("families") or []) for v in (f.get("variants") or [])]
        row = next((v for v in variants if v.get("id") == "OzzyGT/LTX-2.3-Distilled-bnb-nf4"), None)
        if row is None:
            return "skip", "LTX-2.3 (NVIDIA) is not in this catalog", {}
        if row.get("acceptsImageInput") is not True or row.get("acceptsEndImage") is not True or row.get("fixedSampler") is not True:
            return "fail", f"flags: image={row.get('acceptsImageInput')!r} end={row.get('acceptsEndImage')!r} fixed={row.get('fixedSampler')!r}", {}
        if not row.get("availableLocally"):
            return "pass", "catalog only (the model is not installed)", {"live": False}
        code, data = suite._voice_http("POST", "/api/video/generate", body=json.dumps({
            "modelId": "OzzyGT/LTX-2.3-Distilled-bnb-nf4", "prompt": "waves crash on a rocky shore, gulls calling",
            "width": 512, "height": 320, "numFrames": 25, "fps": 24, "seed": 3}).encode("utf-8"),
            content_type="application/json", timeout=3600.0)
        artifact = (json.loads(data.decode("utf-8")) if code == 200 else {}).get("artifact") or {}
        if not artifact.get("videoPath"):
            if code == 503 and suite._is_memory_refusal(data.decode("utf-8", "replace")):
                return "skip", "host memory gate fired: " + data.decode("utf-8", "replace")[:160], {}
            return "fail", f"live text-to-video: HTTP {code} {data[:200]!r}", {}
        if artifact.get("hasAudio") is not True:
            return "fail", f"the clip should carry sound but hasAudio={artifact.get('hasAudio')!r}: {artifact.get('runtimeNote')}", {}
        return "pass", "", {"seconds": artifact.get("durationSeconds"), "live": True}

    def _ltx25_diffusers():
        # LTX-2.5 on diffusers (NVIDIA, gated, 4-bit on load): catalog flags always; a live clip only when the
        # 71 GB of weights are already on this machine. Skips on Apple Silicon (the row is CUDA-only) and without them.
        rc, payload, _ = suite._cli_json("video-catalog", timeout=15.0)
        variants = [v for f in ((payload or {}).get("families") or []) for v in (f.get("variants") or [])]
        row = next((v for v in variants if v.get("id") == "Lightricks/LTX-2.5-Diffusers~nf4"), None)
        if row is None:
            return "skip", "LTX-2.5 (NVIDIA) is not listed on this host (CUDA-only row)", {}
        # Measured on a 24 GB NVIDIA card (2026-11-13): the basis is "measured" from then on.
        if row.get("gated") is not True or row.get("loadQuantization") != "nf4" or row.get("footprintBasis") != "measured":
            return "fail", f"flags: gated={row.get('gated')!r} quant={row.get('loadQuantization')!r} basis={row.get('footprintBasis')!r}", {}
        if row.get("acceptsImageInput") is not True or row.get("fixedSampler") is not True:
            return "fail", f"flags: image={row.get('acceptsImageInput')!r} fixed={row.get('fixedSampler')!r}", {}
        if not row.get("availableLocally"):
            verdict = suite._gated_row_blocked_check(row, token_present=suite._hf_token_present())
            return verdict[0], verdict[1], {}
        code, data = suite._voice_http("POST", "/api/video/generate", body=json.dumps({
            "modelId": "Lightricks/LTX-2.5-Diffusers~nf4", "prompt": "waves crash on a rocky shore, gulls calling",
            "width": 512, "height": 320, "numFrames": 25, "fps": 24, "seed": 3}).encode("utf-8"),
            content_type="application/json", timeout=3600.0)
        artifact = (json.loads(data.decode("utf-8")) if code == 200 else {}).get("artifact") or {}
        if not artifact.get("videoPath"):
            if code == 503 and suite._is_memory_refusal(data.decode("utf-8", "replace")):
                return "skip", "host memory gate fired: " + data.decode("utf-8", "replace")[:160], {}
            return "fail", f"live text-to-video: HTTP {code} {data[:200]!r}", {}
        if artifact.get("hasAudio") is not True:
            return "fail", f"the clip should carry sound but hasAudio={artifact.get('hasAudio')!r}: {artifact.get('runtimeNote')}", {}
        return "pass", "", {"seconds": artifact.get("durationSeconds"), "live": True}

    for name, fn in [("catalog", _catalog), ("library", _library),
                      ("mlx-runtime", _mlx_runtime), ("generate", _generate),
                      ("video rows carry estimateRef (FU-165)", lambda: _time_estimate.catalog_refs(suite, "video")),
                      ("video rows carry a structured licence (D0135)", lambda: _model_licences.catalog_licences(suite, "video")),
                      ("territory-gated rows absent and refused without a confirmation (D-76)", lambda: _territory_gate.check(suite, "video")),
        ("MiniMax H3 released: live licence link, territory and authorisation statements with the AUP, attribution, hosted-service notice (D0099)", lambda: _rtx4090.h3_notice_terms(suite)),
        ("MiniMax H3 start and end stills (sd.cpp --init-img / --end-img) and shot frames (fake sd, no weights)", lambda: _rtx4090.h3_image_to_video(suite)),
                      ("LTX-2.5 on ltx-2-mlx (routing + live)", _ltx2_engine),
                      ("LTX-2.3 on diffusers with sound (flags; live when installed)", _ltx2_diffusers),
                      ("LTX-2.5 on diffusers, 4-bit on load (flags; live when the gated weights are present)", _ltx25_diffusers),
                      ("Wan 2.2 TI2V 5B image-to-video (flags, refusals, live when installed)", _wan_image_to_video),
                      ("Video diffusion cache strategy reaches the runtime (live when installed)", _video_cache_strategy),
                      ("Wan is not burnt on MPS (FU-102)", _wan_not_burnt),
                      ("Kandinsky 6.0 Lite with sound (FU-273; live when installed)", lambda: _new_media_rows.video_row(suite)),
                      ("Settings > Diagnostics can install the GPU runtime again (read only)", lambda: _gpu_runtime_again.check(suite))]:
        phase.checks.append(suite._check(name, fn))
    fails = [c for c in phase.checks if c.status == "fail"]
    phase.status = "fail" if fails else ("skip" if all(c.status == "skip" for c in phase.checks) else "pass")
    return phase
