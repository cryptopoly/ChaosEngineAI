"""E2E phase 4: Image Studio. ``suite`` is the suite module (helpers, result types, capability probe)."""

from __future__ import annotations

import json
import sys
import time
from typing import Any

from e2e_phases import time_estimate as _time_estimate
from e2e_phases import model_licences as _model_licences
from e2e_phases import territory_gate as _territory_gate
from e2e_phases import image_upscale as _image_upscale
from e2e_phases import new_media_rows as _new_media_rows
from e2e_phases import picture_previews as _picture_previews
from e2e_phases import picture_runs as _picture_runs
from e2e_phases import rtx4090_pass as _rtx4090


def run(cap: Any, suite: Any) -> Any:
    phase = suite.PhaseResult(phase=4, name="Image Studio")
    if not cap.backend_reachable:
        phase.status = "skip"
        phase.checks.append(suite.CheckResult("phase 4", "skip", reason="backend not reachable"))
        return phase

    def _catalog():
        rc, payload, _ = suite._cli_json("image-catalog", timeout=15.0)
        if rc != 0 or not isinstance(payload, dict):
            return "fail", "catalog fetch failed", {}
        return "pass", "", {"families": len(payload.get("families") or [])}

    # FU-133: every model row carries a fit rating and size limits, every family a best-fit
    # pick, and the old 2048 px cap is gone (a model that can do more says so).
    def _fit_and_limits():
        problems = []
        biggest = 0
        for kind, command in (("image", "image-catalog"), ("video", "video-catalog")):
            rc, payload, err = suite._cli_json(command, timeout=20.0)
            if rc != 0 or not isinstance(payload, dict):
                return "fail", f"{command} failed: {err[:160]}", {}
            for family in payload.get("families") or []:
                if "bestFitVariantId" not in family:
                    problems.append(f"{kind} family {family.get('id')}: no bestFitVariantId")
                for variant in family.get("variants") or []:
                    fit = variant.get("fit") or {}
                    if fit.get("status") not in {"fits", "tight", "wont-fit", "unknown"}:
                        problems.append(f"{variant.get('id')}: bad or missing fit {fit!r}")
                    side = variant.get("maxSide")
                    if not isinstance(side, int) or side < 256:
                        problems.append(f"{variant.get('id')}: bad maxSide {side!r}")
                    else:
                        biggest = max(biggest, side)
        if biggest <= 2048:
            problems.append(f"no model allows more than 2048 px per side (largest maxSide {biggest})")
        if problems:
            return "fail", "; ".join(problems[:6]), {"count": len(problems)}
        return "pass", "", {"largestMaxSide": biggest}

    # New-feature gate: the image families added this release (Qwen-Image,
    # Z-Image Turbo, FLUX.2) must surface in the live image catalog with a
    # diffusers runtime — they were promoted out of FU-061 "watching upstream"
    # once diffusers 0.38 shipped their pipeline classes. Shape check only.
    def _new_image_families():
        rc, payload, err = suite._cli_json("image-catalog", timeout=15.0)
        if rc != 0 or not isinstance(payload, dict):
            return "fail", f"catalog fetch failed: {err[:160]}", {}
        fams = {f.get("id"): f for f in (payload.get("families") or [])}
        missing = [fid for fid in ("qwen-image", "z-image", "flux-2") if fid not in fams]
        if missing:
            return "fail", f"image families absent: {missing}", {"present": sorted(fams)}
        # Qwen-Image-2.1 ships as a stable-diffusion.cpp variant of the qwen-image
        # family (FU-096): assert it is listed and routed to the sd.cpp engine.
        q21 = next(
            (v for v in (fams.get("qwen-image") or {}).get("variants", [])
             if v.get("id") == "leejet/Qwen-Image-2.1-GGUF-q4k"),
            None,
        )
        if q21 is None or q21.get("engine") != "sdcpp":
            return "fail", f"Qwen-Image-2.1 sd.cpp variant missing or mis-routed: {q21 and q21.get('engine')}", {}
        return "pass", "", {"families": ["qwen-image", "z-image", "flux-2"]}

    # FU-096: the MLX variants run through the mflux engine (own venv). The catalog
    # lists them on Apple Silicon only, so every other host skips this.
    def _mflux_catalog_rows():
        import platform

        if not (sys.platform == "darwin" and platform.machine() == "arm64"):
            return "skip", "the mflux image rows are listed on Apple Silicon only", {}
        rc, payload, err = suite._cli_json("image-catalog", timeout=15.0)
        if rc != 0 or not isinstance(payload, dict):
            return "fail", f"catalog fetch failed: {err[:160]}", {}
        fams = {f.get("id"): f for f in (payload.get("families") or [])}
        wanted_mflux = {
            "Qwen/Qwen-Image-2.1-mflux": "qwen-image",
            "black-forest-labs/FLUX.2-klein-4B-mflux": "flux-2",
            "speridlabs/iris-3b-mflux": "iris-3b",
        }
        for variant_id, family_id in wanted_mflux.items():
            found = next(
                (v for v in (fams.get(family_id) or {}).get("variants", []) if v.get("id") == variant_id),
                None,
            )
            if found is None or found.get("engine") != "mflux":
                return "fail", f"{variant_id} missing or not routed to mflux", {}
        return "pass", "", {}

    # B0096: the diffusers Qwen-Image-2.1 row (QwenImage21Pipeline) is listed off Apple Silicon, with no time
    # estimate until it is run; the render itself is the generate check once the 33 GB snapshot is installed.
    def _qwen21_diffusers_row():
        import platform

        if sys.platform == "darwin" and platform.machine() == "arm64":
            return "skip", "the diffusers Qwen-Image-2.1 row is NVIDIA only; the Mac has the mflux rows", {}
        rc, payload, err = suite._cli_json("image-catalog", timeout=15.0)
        if rc != 0 or not isinstance(payload, dict):
            return "fail", f"catalog fetch failed: {err[:160]}", {}
        row = next((v for f in payload.get("families") or [] for v in f.get("variants") or []
                    if v.get("id") == "Qwen/Qwen-Image-2.1"), None)
        if row is None or row.get("engine") or "QwenImage21Pipeline" not in str(row.get("runtime")):
            return "fail", f"Qwen-Image-2.1 diffusers row missing or mis-routed: {row and row.get('runtime')}", {}
        return "pass", "", {"fit": (row.get("fit") or {}).get("status"), "installed": row.get("availableLocally")}

    # FU-096 (e): the FLUX.1 sd.cpp variants point at sd.cpp's own GGUF repos
    # (the city96 Q4_K_M names they used to carry do not exist on the Hub) and
    # download the GGUF only.
    def _flux_sdcpp_catalog():
        rc, payload, err = suite._cli_json("image-catalog", timeout=15.0)
        if rc != 0 or not isinstance(payload, dict):
            return "fail", f"catalog fetch failed: {err[:160]}", {}
        variants = {
            v.get("id"): v
            for f in (payload.get("families") or [])
            for v in f.get("variants", [])
        }
        for variant_id in ("leejet/FLUX.1-schnell-gguf-q4k", "leejet/FLUX.1-dev-gguf-q4k"):
            variant = variants.get(variant_id)
            if variant is None or variant.get("engine") != "sdcpp":
                return "fail", f"{variant_id} missing or not routed to sd.cpp", {}
            if variant.get("repo") != variant.get("ggufRepo") or not str(variant.get("ggufFile") or "").endswith(".gguf"):
                return "fail", f"{variant_id} does not pin its own GGUF repo and file", {}
        missing_on_hub = {"flux1-schnell-Q4_K_M.gguf", "flux1-dev-Q4_K_M.gguf"}
        dead = [vid for vid, v in variants.items() if v.get("ggufFile") in missing_on_hub]
        if dead:
            return "fail", f"FLUX variants still pin a Q4_K_M file the Hub does not have: {dead}", {}
        return "pass", "", {}

    def _library():
        rc, payload, _ = suite._cli_json("image-library", timeout=15.0)
        if rc != 0 or not isinstance(payload, dict):
            return "fail", "library fetch failed", {}
        return "pass", "", {"installedCount": len(payload.get("installed") or payload.get("models") or [])}

    def _runtime():
        rc, payload, _ = suite._cli_json("image-runtime", timeout=10.0)
        if rc != 0:
            return "fail", "image-runtime failed", {}
        return "pass", "", {"keys": sorted((payload or {}).keys())[:8] if isinstance(payload, dict) else None}

    # B0436: the sd binary's back end as the route reports it (read from the binary): mps on a Mac, cuda for a CUDA
    # build (with the card's name), vulkan for the ready-made build of a PC with another card and of Linux (D0297), cpu
    # for a CPU-only build.
    def _sdcpp_device():
        code, body = suite._voice_http("GET", "/api/video/sdcpp-runtime", timeout=20.0)
        if code != 200:
            return "fail", f"sdcpp-runtime HTTP {code}", {}
        runtime = json.loads(body.decode("utf-8")).get("runtime") or {}
        device = runtime.get("device")
        if not runtime.get("realGenerationAvailable"):
            return "skip", "the sd binary is not staged here", {}
        if sys.platform == "darwin":
            ok = device == "mps"
        else:
            ok = device in ("cpu", "vulkan") or (device == "cuda" and bool(runtime.get("deviceName")))
        if not ok:
            return "fail", f"unexpected sd device {device!r} (name {runtime.get('deviceName')!r})", {}
        return "pass", "", {"device": device, "deviceName": runtime.get("deviceName")}

    def _generate():
        rc, lib, _ = suite._cli_json("image-library", timeout=15.0)
        models = (lib or {}).get("models") or []
        installed = [m for m in models if m.get("availableLocally") or m.get("hasLocalData")]
        if not installed:
            return "skip", "no image model installed locally", {}
        # Smallest diffusers model first: the smoke must not pick a model that
        # needs more memory than the host has (Qwen-Image is 57 GB).
        installed.sort(key=lambda m: (m.get("engine") == "sdcpp", float(m.get("sizeGb") or 1e9)))
        model_id = installed[0].get("id") or installed[0].get("repo")
        if not model_id:
            return "skip", "could not resolve installed image model id", {}
        # Creative-but-deterministic prompt — seed=42 pins output so the SHA
        # check stays reproducible while the saved PNG is more visually
        # interesting than "a red circle on white" when humans inspect the
        # test-results dir. At 256x256 + 4 steps fidelity is muddy; prompt
        # is for vibes more than correctness, but well-formed CLIP tokens
        # exercise the prompt encoder + scheduler more thoroughly than a
        # two-word phrase.
        rc, payload, err = suite._cli_json(
            "image-generate",
            "cinematic neon-lit Tokyo alley at midnight, rain reflections on wet pavement, cyberpunk noir, volumetric mist",
            "--model", model_id, "--steps", "4", "--width", "256", "--height", "256",
            "--seed", "42", "--timeout", "1800",
        )
        if rc != 0:
            # FU-060 follow-up: memory gate is correct runtime behaviour —
            # refuses image gen when host pressure breaches 95%. Don't
            # fail the build over genuine host load; skip + explain.
            memory_gate_markers = (
                "Memory pressure is",
                "memory_gate_image",
                "memory_gate_video",
                # Model larger than free memory (e.g. Qwen-Image on a 64 GB Mac).
                "of free memory to load",
            )
            if any(marker in err for marker in memory_gate_markers):
                return "skip", f"image-generate skipped — host memory gate fired: {err[:240]}", {}
            return "fail", f"image-generate rc={rc}: {err[:300]}", {}
        suite._cli("image-unload", timeout=30.0)
        return "pass", "", {"modelId": model_id, "keys": sorted((payload or {}).keys())[:10] if isinstance(payload, dict) else None}

    # Unload gives the memory back, so a second generation after it is not refused. On Windows the backend used to
    # keep the whole pipeline (16.6 GB working set, 22.9 GB private for FLUX.2 Klein) after Unload on some loads: torch's
    # allocator held memory freed into segments of threads that had exited, and the gate refused the next run.
    def _memory_returns_after_unload():
        rc, lib, _ = suite._cli_json("image-library", timeout=15.0)
        models = [m for m in ((lib or {}).get("models") or [])
                  if (m.get("availableLocally") or m.get("hasLocalData")) and m.get("engine") not in ("sdcpp", "mflux")]
        if not models:
            return "skip", "no diffusers image model installed locally", {}
        models.sort(key=lambda m: float(m.get("sizeGb") or 1e9))
        model_id = models[0].get("id") or models[0].get("repo")
        before = suite._backend_private_gb()
        if before is None:
            return "skip", "the backend process is not on this machine (cannot read its memory)", {}
        rows = []
        for attempt in (1, 2):
            rc, _payload, err = suite._cli_json(
                "image-generate", "a lighthouse on a cliff at dusk", "--model", model_id, "--steps", "4",
                "--width", "512", "--height", "512", "--seed", "7", "--timeout", "1800",
            )
            if rc != 0:
                if attempt == 1 and suite._is_memory_refusal(err):
                    return "skip", f"host memory gate fired on the first run: {err[:200]}", {}
                return "fail", f"generation {attempt} after unload: rc={rc} {err[:240]}", {"rows": rows}
            loaded = suite._backend_private_gb() or 0.0
            suite._cli("image-unload", timeout=60.0)
            time.sleep(3)
            after = suite._backend_private_gb() or 0.0
            rows.append({"loadedGb": round(loaded, 1), "afterUnloadGb": round(after, 1)})
            grown = loaded - before
            if grown > 2.0 and after - before > max(2.0, 0.3 * grown):
                return "fail", (f"unload kept {after - before:.1f} GB of the {grown:.1f} GB the model took "
                                f"(backend {before:.1f} GB before, {after:.1f} GB after)"), {"rows": rows}
        return "pass", "", {"modelId": model_id, "beforeGb": round(before, 1), "rows": rows}

    # FU-096: the mflux engine end to end (own venv, one process per image).
    # Skips when the engine is not installed or its checkpoint is not on disk.
    def _generate_mflux():
        rc, status, _ = suite._cli_json("mflux-status", timeout=15.0)
        if rc != 0 or not isinstance(status, dict):
            return "fail", "mflux-status failed", {}
        if not status.get("supported"):
            return "skip", "mflux needs Apple Silicon", {}
        if not status.get("installed"):
            return "skip", "mflux engine not installed", {}
        rc, lib, _ = suite._cli_json("image-library", timeout=15.0)
        installed = {m.get("id") for m in ((lib or {}).get("models") or []) if m.get("availableLocally")}
        # Smallest first: Iris-3B Turbo (4 steps, 7.5 GB peak), then FLUX.2 klein 4B.
        model_id = next(
            (m for m in ("speridlabs/iris-3b-mflux", "black-forest-labs/FLUX.2-klein-4B-mflux") if m in installed),
            None,
        )
        if model_id is None:
            return "skip", "no mflux checkpoint downloaded (Iris-3B Turbo, FLUX.2 klein 4B)", {}
        rc, payload, err = suite._cli_json(
            "image-generate", "a red fox in the snow, golden hour",
            "--model", model_id, "--width", "512", "--height", "512", "--seed", "42", "--timeout", "900",
        )
        if rc != 0:
            if suite._is_memory_refusal(err):
                return "skip", f"host memory gate fired: {err[:200]}", {}
            return "fail", f"mflux image-generate rc={rc}: {err[:300]}", {}
        text = str(payload)
        if "mflux" not in text:
            return "fail", f"expected an mflux run, got: {text[:200]}", {}
        suite._cli("image-unload", timeout=30.0)
        return "pass", "", {"modelId": model_id}

    # FU-096 (e): FLUX.1 schnell through sd.cpp with its T5 / CLIP-L / VAE companion
    # files. Skips when the GGUF is not on disk or the engine is unavailable.
    def _generate_flux_sdcpp():
        model_id = "leejet/FLUX.1-schnell-gguf-q4k"
        rc, lib, _ = suite._cli_json("image-library", timeout=15.0)
        installed = {m.get("id") for m in ((lib or {}).get("models") or []) if m.get("availableLocally")}
        if model_id not in installed:
            return "skip", "FLUX.1 schnell sd.cpp GGUF not downloaded", {}
        rc, payload, err = suite._cli_json(
            "image-generate", "a red fox in the snow, golden hour",
            "--model", model_id, "--width", "512", "--height", "512", "--seed", "42", "--timeout", "1200",
        )
        if rc != 0:
            if suite._is_memory_refusal(err):
                return "skip", f"host memory gate fired: {err[:200]}", {}
            if "sd.cpp" in err and ("binary" in err or "not found" in err or "unavailable" in err):
                return "skip", f"sd.cpp engine unavailable: {err[:200]}", {}
            return "fail", f"sd.cpp image-generate rc={rc}: {err[:300]}", {}
        text = str(payload)
        if "sd.cpp" not in text and "stable-diffusion.cpp" not in text:
            return "fail", f"expected an sd.cpp run, got: {text[:200]}", {}
        suite._cli("image-unload", timeout=30.0)
        return "pass", "", {"modelId": model_id}

    # RTX 4090 estimate audit (FU-164): on a discrete NVIDIA card the chat memory check judges the card's own
    # memory (a 60 GB model used to "fit" because 64 GB of system RAM was free) and the FLUX.2 Klein badge follows
    # the runtime's model offload (9.1 GB measured, 20.8 GB claimed before). Skips on a Mac, a CPU host and a GPU
    # that shares system memory.
    def _cuda_estimates():
        status, raw = suite._voice_http("GET", "/api/models/memory-check?weights_gb=60&context_tokens=8192", timeout=30.0)
        if status != 200:
            return "fail", f"memory-check HTTP {status}: {raw[:160]!r}", {}
        check = json.loads(raw.decode("utf-8"))
        if check.get("memoryKind") != "gpu":
            return "skip", "not a discrete NVIDIA card (one memory pool is judged)", {}
        free_gpu = float(check.get("freeGpuGb") or 0)
        if free_gpu + float(check.get("reclaimableGb") or 0) < 50 and check.get("verdict") != "may_not_fit":
            return "fail", f"60 GB on a card with {free_gpu} GB free reads {check.get('verdict')}", check
        if check.get("verdict") == "may_not_fit" and "GPU memory" not in (check.get("message") or ""):
            return "fail", f"message does not name GPU memory: {check.get('message')!r}", {}
        rc, payload, err = suite._cli_json("image-catalog", timeout=20.0)
        if rc != 0 or not isinstance(payload, dict):
            return "fail", f"image-catalog failed: {err[:160]}", {}
        klein = next(
            (v for f in payload.get("families") or [] for v in f.get("variants") or []
             if v.get("id") == "black-forest-labs/FLUX.2-klein-4B"),
            None,
        )
        fit = (klein or {}).get("fit") or {}
        if fit.get("status") in {"fits", "tight"} and float(fit.get("needGb") or 0) > 12.0:
            return "fail", f"FLUX.2 Klein still counts the whole pipeline on the card: {fit}", {}
        return "pass", "", {"chatVerdict": check.get("verdict"), "klein": fit.get("status"), "kleinNeedGb": fit.get("needGb")}

    for name, fn in [
        ("catalog", _catalog),
        ("new image families (Qwen-Image / Z-Image / FLUX.2)", _new_image_families),
        ("mflux image rows in the catalog (FU-096)", _mflux_catalog_rows),
        ("fit ratings and size limits in the catalogs (FU-133)", _fit_and_limits),
        ("image rows carry estimateRef (FU-165)", lambda: _time_estimate.catalog_refs(suite, "image")),
        ("image rows carry a structured licence (D0135)", lambda: _model_licences.catalog_licences(suite, "image")),
        ("territory-gated rows absent and refused without a confirmation (D-76)", lambda: _territory_gate.check(suite, "image")),
        ("MiniMax-H3-Image released: live licence link, territory and authorisation statements with the AUP, attribution, hosted-service notice (D0099)", lambda: _rtx4090.h3_notice_terms(suite, "minimax-h3-image")),
        ("CUDA estimates judge the card's own memory (FU-164)", _cuda_estimates),
        ("FLUX.1 sd.cpp variants pin real GGUF files (FU-096)", _flux_sdcpp_catalog),
        ("Qwen-Image-2.1 diffusers row (B0096; NVIDIA, not yet rendered)", _qwen21_diffusers_row),
        ("library", _library), ("runtime", _runtime),
        ("sd.cpp device label read from the binary (B0436)", _sdcpp_device),
        ("saved pictures are listed by address, with a small copy for the screen (M2)", lambda: _picture_previews.check(suite)),
        ("Cancel with a run id stops that run and no other (IMG-02)", lambda: _picture_runs.cancel_by_run_id(suite)),
        ("a batch whose last picture fails keeps the finished ones and says why (IMG-03)", lambda: _picture_runs.batch_with_a_failure(suite)),
        ("generate", _generate),
        ("memory returns after unload; a second generation is not refused", _memory_returns_after_unload),
        ("generate via mflux (FU-096)", _generate_mflux),
        ("generate via sd.cpp FLUX.1 (FU-096)", _generate_flux_sdcpp),
        ("FLUX 3 Klein (diffusers, sd.cpp), Qwen-Image-2.1 Turbo, MOSS-Image and Ideogram 4.6 dev rows (FU-273; live when installed)", lambda: _new_media_rows.image_rows(suite)),
        ("Image Upscale 2x (Kandinsky ImageSR 2.0; live when installed)", lambda: _image_upscale.upscale_action(suite)),
        ("a Nunchaku row that is not downloaded refuses with a plain 409, no placeholder", lambda: _rtx4090.nunchaku_refusal(suite)),
    ]:
        phase.checks.append(suite._check(name, fn))
    fails = [c for c in phase.checks if c.status == "fail"]
    phase.status = "fail" if fails else ("skip" if all(c.status == "skip" for c in phase.checks) else "pass")
    return phase
