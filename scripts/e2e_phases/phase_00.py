"""E2E phase 0: backend reachable and capability probe. ``suite`` is the suite module (helpers, result types, capability probe)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from e2e_phases import model_licences as _model_licences
from e2e_phases import data_safety as _data_safety
from e2e_phases import d0150_rows as _d0150
from e2e_phases import rtx4090_pass as _rtx4090
from e2e_phases import hub_search as _hub_search
from e2e_phases import model_folders as _model_folders
from e2e_phases import model_advice as _model_advice
from e2e_phases import launch_settings as _launch_settings
from e2e_phases import library_rescan as _library_rescan


def run(cap: Any, suite: Any) -> Any:
    phase = suite.PhaseResult(phase=0, name="Environment probe")
    if not cap.backend_reachable:
        phase.status = "fail"
        phase.checks.append(suite.CheckResult("backend reachable", "fail", reason="backend not running on " + f"{suite._HOST}:{suite._PORT}"))
        return phase

    def _health():
        rc, payload, _ = suite._cli_json("health")
        if rc != 0 or not isinstance(payload, dict):
            return "fail", "no health response", {}
        return ("pass" if payload.get("status") == "ok" else "fail"), "", {"runtime": payload.get("runtime")}

    def _routes():
        rc, payload, _ = suite._cli_json("routes")
        if rc != 0 or not isinstance(payload, dict):
            return "fail", "routes call failed", {}
        count = payload.get("count", 0)
        return ("pass" if count >= 100 else "fail"), f"got {count} routes", {"count": count}

    def _gpu():
        rc, payload, _ = suite._cli_json("gpu-status")
        if rc != 0:
            return "fail", "gpu-status failed", {}
        return "pass", "", {"platform": payload.get("platform"), "mps": payload.get("torchMpsAvailable"), "cuda": payload.get("torchCudaAvailable")}

    def _mtplx():
        rc, payload, _ = suite._cli_json("mtplx-status")
        if rc != 0:
            return "fail", "mtplx-status failed", {}
        return "pass", "", payload

    def _tensorfold():
        rc, payload, _ = suite._cli_json("tensorfold-status")
        if rc != 0 or not isinstance(payload, dict):
            return "fail", "tensorfold-status failed", {}
        for key in ("installed", "supported", "extras"):
            if key not in payload:
                return "fail", f"tensorfold-status missing '{key}'", payload
        if not isinstance(payload["extras"], list):
            return "fail", "tensorfold-status 'extras' is not a list", payload
        return "pass", "", payload

    # FU-093 feature gate: the TensorFold registry (served by the backend)
    # and the Discover catalog must describe the same checkpoints — every
    # exclusive one is listed with backend "tensorfold" (nothing else can
    # load it), and every tested one has a catalog row.
    def _catalog_tensorfold():
        rc, payload, err = suite._cli_json("call", "GET", "/api/workspace", timeout=15.0)
        if rc != 0 or not isinstance(payload, dict):
            return "fail", f"workspace fetch failed: {err[:160]}", {}
        info = (payload.get("system") or {}).get("tensorfold") or {}
        supported = info.get("supportedModels") or []
        exclusive = info.get("exclusiveModels") or []
        if not supported:
            return "fail", "system.tensorfold.supportedModels empty", {"info": info}
        if info.get("engine") == "native":
            return "pass", "native registry; the Discover rows are the Mac engine's", {"info": info}
        variants = {
            v.get("repo"): v
            for f in (payload.get("featuredModels") or [])
            for v in (f.get("variants") or [])
        }
        problems = []
        for repo in supported:
            if repo not in variants:
                problems.append(f"{repo}: no catalog row")
        for repo in exclusive:
            backend = (variants.get(repo) or {}).get("backend")
            if repo in variants and backend != "tensorfold":
                problems.append(f"{repo}: exclusive but catalog backend is {backend!r}")
        # Image input (the optional ``vision`` extra): every checkpoint the
        # backend says can read images must be a served one whose catalog row
        # carries the vision capability, or the composer would never offer it.
        for repo in info.get("visionModels") or []:
            if repo not in supported:
                problems.append(f"{repo}: vision model is not in supportedModels")
            elif repo in variants and "vision" not in (variants[repo].get("capabilities") or []):
                problems.append(f"{repo}: vision model's catalog row lacks the vision tag")
        if problems:
            return "fail", "; ".join(problems)[:300], {"problems": problems}
        return "pass", "", {
            "supported": len(supported),
            "exclusive": len(exclusive),
            "vision": len(info.get("visionModels") or []),
        }

    def _inventory():
        return "pass", "", {
            "mlxModels": len(cap.local_mlx_models),
            "ggufFiles": len(cap.local_gguf_files),
            "mtplxAvailable": cap.mtplx_available,
            "tensorfoldAvailable": cap.tensorfold_available,
            "tensorfoldSupportedCount": len(cap.tensorfold_models),
            "mtplxSupportedCount": len(cap.mtplx_supported_models),
            "dflashSupportedCount": len(cap.dflash_supported_models),
        }

    # FU-072: Qwen3.5 / Qwen3.6 are multimodal upstream (Qwen3_5ForConditional
    # Generation + vision_config). FU-040 had wrongly marked them text-only.
    # Assert the catalog now advertises ``vision`` on both families so the
    # variant-picker / discover badges stay accurate and the re-tag can't
    # silently regress. (The composer "Attach image" button is separately
    # gated on the *runtime* visionEnabled, demoted per-engine — so this is
    # a catalog-capability assertion, not a runtime one.)
    def _catalog_vision():
        rc, payload, err = suite._cli_json("call", "GET", "/api/workspace", timeout=15.0)
        if rc != 0 or not isinstance(payload, dict):
            return "fail", f"workspace fetch failed: {err[:160]}", {}
        fams = {f.get("id"): f for f in (payload.get("featuredModels") or [])}
        missing = []
        # Qwen 3.5/3.6 (FU-072) plus this release's multimodal frontier families:
        # Kimi K2.6 (KimiK25ForConditionalGeneration), Llama 4 Scout
        # (Llama4ForConditionalGeneration), MiniMax M3 (minimax_m3_vl) — all
        # carry a functional vision encoder, verified against live config.json.
        vision_families = ("qwen-3-5", "qwen-3-6", "qwen-3-8", "kimi-k2-6", "llama-4-scout", "minimax-m3")
        for fid in vision_families:
            fam = fams.get(fid)
            if fam is None:
                missing.append(f"{fid}: family absent")
                continue
            caps = fam.get("capabilities") or []
            if "vision" not in caps:
                missing.append(f"{fid}: family caps lack vision ({caps})")
            # Qwen3.8 Flash Next is a separate (Qwen4-preview) architecture
            # whose vision support is unverified — only the 27B rows are held
            # to the policy.
            no_vision_variants = [
                v.get("id") for v in (fam.get("variants") or [])
                if "vision" not in (v.get("capabilities") or [])
                and "Flash-Next" not in str(v.get("id"))
            ]
            if no_vision_variants:
                missing.append(f"{fid}: variants without vision: {no_vision_variants[:3]}")
        # Ornith 1.0 inherits Qwen 3.5's vision_config but ships text-only
        # (agentic coding) — assert it must NOT advertise vision, guarding the
        # FU-040-class broken-composer-button regression.
        ornith = fams.get("ornith-1")
        if ornith is not None and "vision" in (ornith.get("capabilities") or []):
            missing.append("ornith-1: must be text-only, but advertises vision")
        if missing:
            return "fail", "; ".join(missing)[:300], {"missing": missing}
        return "pass", "", {"checkedFamilies": list(vision_families) + ["ornith-1 (text-only)"]}

    # Quick wins (#1 RAG, #3 native-API compat, #4 import,
    # #5 run-any-HF). Read-only liveness/shape smoke — no network, no
    # model load — so they belong in the fast Phase 0 surface.
    def _rag_status():
        rc, payload, err = suite._cli_json("call", "GET", "/api/rag/status", timeout=15.0)
        if rc != 0 or not isinstance(payload, dict):
            return "fail", f"rag status failed: {err[:160]}", {}
        mode = payload.get("mode")
        return (
            ("pass" if mode in ("vector", "lexical") else "fail"),
            f"mode={mode}",
            {"mode": mode, "binary": payload.get("binaryAvailable"), "model": payload.get("modelAvailable")},
        )

    def _native_api_compat():
        rc, ver, err = suite._cli_json("call", "GET", "/api/version", timeout=15.0)
        if rc != 0 or not isinstance(ver, dict) or not ver.get("version"):
            return "fail", f"native /api/version bad: {err[:120]}", {}
        rc2, tags, err2 = suite._cli_json("call", "GET", "/api/tags", timeout=15.0)
        if rc2 != 0 or not isinstance(tags, dict) or "models" not in tags:
            return "fail", f"native /api/tags bad: {err2[:120]}", {}
        return "pass", "", {"version": ver.get("version"), "tagCount": len(tags.get("models") or [])}

    def _model_import_scan():
        rc, payload, err = suite._cli_json("call", "GET", "/api/models/import/scan", timeout=20.0)
        if rc != 0 or not isinstance(payload, dict) or "ollama" not in payload or "lmstudio" not in payload:
            return "fail", f"import scan bad: {err[:160]}", {}
        return "pass", "", {
            "ollamaAvailable": payload["ollama"].get("available"),
            "lmstudioAvailable": payload["lmstudio"].get("available"),
        }

    def _model_share_guard():
        # Link a GGUF into the shared models folder: refusals only, nothing is linked or created.
        missing = {"path": str(Path.home() / ".chaosengine" / "e2e-no-such-model.gguf"),
                   "lmstudioDir": str(Path.home() / ".chaosengine" / "e2e-share-target")}
        rc, payload, err = suite._cli_json("call", "POST", "/api/models/share-lmstudio", "--body", json.dumps(missing),
                                     timeout=15.0)
        if rc == 0 or "404" not in f"{payload} {err}":
            return "fail", f"a missing GGUF was not refused with 404: {err[:160]}", {}
        relative = {"path": missing["path"], "lmstudioDir": "relative/folder"}
        rc, payload, err = suite._cli_json("call", "POST", "/api/models/share-lmstudio", "--body", json.dumps(relative),
                                     timeout=15.0)
        if rc == 0 or "400" not in f"{payload} {err}":
            return "fail", f"a relative folder was not refused with 400: {err[:160]}", {}
        rc, storage, err = suite._cli_json("call", "GET", "/api/settings/storage", timeout=15.0)
        if rc != 0 or not isinstance(storage, dict) or "lmstudioDir" not in storage:
            return "fail", f"storage settings lack lmstudioDir: {err[:160]}", {}
        return "pass", "", {}

    def _resolve_hf_guard():
        # Malformed repo must be rejected before any network call — proves
        # the route is wired without depending on Hugging Face reachability.
        rc, payload, err = suite._cli_json(
            "call", "POST", "/api/models/resolve-hf", "--body", json.dumps({"repo": "noslash"}), timeout=15.0
        )
        blob = f"{payload} {err}".lower()
        ok = ("owner/name" in blob) or ("400" in blob)
        return ("pass" if ok else "fail"), ("" if ok else f"unexpected: {err[:160]}"), {}

    # New-feature gate for the frontier families added this release. Asserts
    # they surface in the live Discover catalog (/api/workspace) with their
    # full variant set — a shape check, no model load (these are 150 GB+).
    # Per-family minimum variant counts keep the assertion honest as the
    # catalog evolves (Mistral Large 3 ships 2 variants, Ornith 5, etc.).
    def _new_model_families():
        rc, payload, err = suite._cli_json("call", "GET", "/api/workspace", timeout=15.0)
        if rc != 0 or not isinstance(payload, dict):
            return "fail", f"workspace fetch failed: {err[:160]}", {}
        fams = {f.get("id"): f for f in (payload.get("featuredModels") or [])}
        expected = {
            # deepseek-v4 keeps only the TensorFold-served 4-bit row; the rows no
            # shipped runtime could load were dropped (FU-112).
            "deepseek-v4": 1, "glm-5": 4, "minimax-m2": 3,
            "ornith-1": 9, "kimi-k2-6": 3, "llama-4-scout": 3,
            "minimax-m3": 3, "mistral-large-3": 2,
            # 2026-09 additions (FU-088).
            "qwen-3-8": 8, "bonsai": 8, "nemotron-3-5-lightning": 7, "minicpm-5": 3,
            # FU-093: TensorFold-served checkpoints.
            "glm-5-3-flash": 1,
            # FU-103: Kolibri 1 (Aleph Alpha), three community MLX builds plus
            # the llama.cpp Q3_K_M row.
            "kolibri-1": 4,
            # 2026-10: LFM2.5 (MLX 4/8-bit + GGUF) and Muse Glimmer GGUF.
            "lfm-2-5": 3, "muse-glimmer": 1,
            # LFM3-1.7B: MLX 4/8-bit on the vendored lfm3 architecture, and the
            # official GGUF on llama.cpp b11938+.
            "lfm-3": 3,
            # 2026-10-29: NVIDIA's Gemma-4-E4B post-train (official Q4_K_M with a
            # separately published DFlash drafter, plus ggml-org's Q8_0) and IBM
            # Granite Switch 4.1 (8B and 30B GGUF).
            "nemotron-3-5-bolt": 2, "granite-switch-4-1": 2,
            # 2026-11-19: the 4090 chat rows (Gemma 4 QAT GGUF 12B and 26B-A4B, a Q8_0 26B, Qwen3.6 MTP UD-IQ4_XS).
            "gemma-4": 14, "qwen-3-6": 13,
            # 2026-11-23: Inkling 2 Mini UD-Q4_K_M (FU-540).
            "inkling-2": 1,
            # 2026-12-02: NVIDIA's 24 GB Bolt (74B-A9B) and OpenAI's gpt-oss (GGUF 20B/120B plus MLX 20B/120B).
            "nemotron-3-5-bolt-74b": 1, "gpt-oss": 4,
        }
        missing = []
        for fid, min_variants in expected.items():
            fam = fams.get(fid)
            if fam is None:
                missing.append(f"{fid}: absent")
            elif len(fam.get("variants") or []) < min_variants:
                missing.append(f"{fid}: {len(fam.get('variants') or [])}<{min_variants} variants")
        if missing:
            return "fail", "; ".join(missing)[:300], {"missing": missing}
        return "pass", "", {"families": sorted(expected)}

    # FU-087: every GGUF row in a multi-quant repo must pin its file, or a
    # download pulls every quant (tens of GB to terabytes) and the loader
    # runs the largest. Rows in single-file repos may omit the pin, so this
    # checks the pin reaches the payload for the known multi-quant repos.
    def _gguf_pins():
        rc, payload, err = suite._cli_json("call", "GET", "/api/workspace", timeout=15.0)
        if rc != 0 or not isinstance(payload, dict):
            return "fail", f"workspace fetch failed: {err[:160]}", {}
        variants = {
            v.get("repo"): v
            for f in (payload.get("featuredModels") or [])
            for v in (f.get("variants") or [])
        }
        must_pin = (
            "lmstudio-community/Qwen3.6-27B-GGUF", "lmstudio-community/Qwen3.8-27B-GGUF",
            "ggml-org/Qwen3.8-27B-GGUF", "unsloth/GLM-5.1-GGUF",
            "unsloth/Mistral-Large-3-675B-Instruct-2512-GGUF",
            "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB", "ggml-org/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF",
            "ibm-granite/granite-switch-4.1-8b-GGUF", "ibm-granite/granite-switch-4.1-30b-GGUF",
            "nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF", "ggml-org/gpt-oss-20b-GGUF", "bartowski/openai_gpt-oss-120b-GGUF",
        )
        unpinned = [repo for repo in must_pin if not (variants.get(repo) or {}).get("ggufFile")]
        if unpinned:
            return "fail", f"GGUF rows missing ggufFile: {unpinned}", {"unpinned": unpinned}
        pinned = sum(1 for v in variants.values() if v.get("ggufFile"))
        return "pass", "", {"pinnedRows": pinned}

    # Chat library gate: checkpoints that cannot chat (3D generator parts,
    # encoders, voice models, bare weight files) are modelType "other", so the
    # Chat tab's My Models lists only chat models. A bare .safetensors file or
    # a Trellis / TripoSG path that comes back as "text" is the regression.
    def _library_chat_only():
        rc, payload, err = suite._cli_json("call", "GET", "/api/workspace", timeout=30.0)
        if rc != 0 or not isinstance(payload, dict):
            return "fail", f"workspace fetch failed: {err[:160]}", {}
        text_items = [i for i in (payload.get("library") or []) if (i.get("modelType") or "text") == "text"]
        leaked = [
            i.get("name") for i in text_items
            if (i.get("sourceKind") == "File" and str(i.get("format")).upper() == "SAFETENSORS")
            or any(k in str(i.get("path", "")).lower() for k in (
                "trellis", "triposg", "hunyuan3d", "iris-3b", "seedvr2", "voxcpm", "orpheus"))
        ]
        if leaked:
            return "fail", f"non-chat models listed as chat: {leaked[:5]}", {"leaked": leaked}
        return "pass", "", {"chatModels": len(text_items)}

    def _cancel_idle_load():
        rc, payload, err = suite._cli_json("call", "POST", "/api/models/load/cancel", timeout=15.0)
        if rc != 0 or payload != {"cancelled": False}:
            return "fail", f"expected cancelled false, got {payload} {err[:160]}", {}
        return "pass", "", {}

    # Gemma 4 dedup gate: the family must appear exactly once (a prior staging
    # collision rendered two "Gemma 4" cards) with the full 10-variant union.
    def _gemma4_single_family():
        rc, payload, err = suite._cli_json("call", "GET", "/api/workspace", timeout=15.0)
        if rc != 0 or not isinstance(payload, dict):
            return "fail", f"workspace fetch failed: {err[:160]}", {}
        gemmas = [f for f in (payload.get("featuredModels") or []) if f.get("id") == "gemma-4"]
        if len(gemmas) != 1:
            return "fail", f"expected exactly 1 gemma-4 family, got {len(gemmas)}", {"count": len(gemmas)}
        nvar = len(gemmas[0].get("variants") or [])
        if nvar < 10:
            return "fail", f"gemma-4 has {nvar} variants, expected the 10-variant union", {"variants": nvar}
        return "pass", "", {"gemma4Variants": nvar}

    # 2026-11-19: Google's QAT Gemma 4 GGUF rows (12B, 26B-A4B) are pinned to the Unsloth mtp GGUF
    # drafter that ran live on the 4090 (92 to 117 and 160 to 175 tok/s); the 26B Q8_0 stays listed
    # for 32 GB cards with no drafter. Read-only: the live speed numbers are in
    # ProjectHub progress/docs-progress/rtx4090-progress.md.
    def _gemma_qat_rows():
        rc, payload, err = suite._cli_json("call", "GET", "/api/workspace", timeout=15.0)
        if rc != 0 or not isinstance(payload, dict):
            return "fail", f"workspace fetch failed: {err[:160]}", {}
        gemmas = [f for f in (payload.get("featuredModels") or []) if f.get("id") == "gemma-4"]
        if len(gemmas) != 1:
            return "fail", f"expected exactly 1 gemma-4 family, got {len(gemmas)}", {}
        rows = {v.get("repo"): v for v in gemmas[0].get("variants") or []}
        want = {
            "google/gemma-4-12B-it-qat-q4_0-gguf": None,
            "google/gemma-4-26B-A4B-it-qat-q4_0-gguf": "gemma-4-26B_q4_0-it.gguf",
            "unsloth/gemma-4-26B-A4B-it-GGUF": "gemma-4-26B-A4B-it-Q8_0.gguf",
        }
        problems = [r for r in want if r not in rows]
        problems += [f"{r}: ggufFile {rows[r].get('ggufFile')!r}" for r, f in want.items()
                     if r in rows and rows[r].get("ggufFile") != f]
        if problems:
            return "fail", "; ".join(problems)[:300], {"problems": problems}
        return "pass", "", {"rows": sorted(want)}

    # Voice I/O feature gate (new this release). Read-only liveness + shape:
    # /api/voice/runtime must report STT/TTS availability + the model/voice
    # catalogs. No transcription/synthesis is run (would need a recorded clip
    # + a downloaded Whisper/Kokoro model) — this asserts the routes are wired
    # and the runtime probe returns the documented contract.
    def _voice_runtime():
        rc, payload, err = suite._cli_json("call", "GET", "/api/voice/runtime", timeout=15.0)
        if rc != 0 or not isinstance(payload, dict):
            return "fail", f"voice runtime fetch failed: {err[:160]}", {}
        required = {"sttAvailable", "ttsAvailable", "platform", "sttModels", "ttsVoices"}
        absent = required - set(payload)
        if absent:
            return "fail", f"voice runtime missing keys: {sorted(absent)}", {"keys": sorted(payload)}
        if not isinstance(payload.get("sttModels"), list) or not payload["sttModels"]:
            return "fail", "voice runtime sttModels empty/not-a-list", {}
        if not isinstance(payload.get("ttsVoices"), list) or not payload["ttsVoices"]:
            return "fail", "voice runtime ttsVoices empty/not-a-list", {}
        return "pass", "", {
            "platform": payload.get("platform"),
            "sttAvailable": payload.get("sttAvailable"),
            "ttsAvailable": payload.get("ttsAvailable"),
            "sttModels": len(payload["sttModels"]),
            "ttsVoices": len(payload["ttsVoices"]),
        }

    for name, fn in [
        ("health", _health), ("routes", _routes), ("gpu-status", _gpu),
        ("mtplx-status", _mtplx), ("tensorfold-status", _tensorfold),
        ("inventory", _inventory),
        ("catalog vision tags", _catalog_vision),
        ("tensorfold catalog vs registry (FU-093)", _catalog_tensorfold),
        ("text catalogue rows carry a structured licence (D0135)", lambda: _model_licences.catalog_licences(suite, "text")),
        ("rag status (#1)", _rag_status),
        ("native-api-compat (#3)", _native_api_compat),
        ("model import scan (#4)", _model_import_scan),
        ("share a GGUF into another app's folder: refusals", _model_share_guard),
        ("run-from-hf guard (#5)", _resolve_hf_guard),
        ("new model families (frontier + Ornith)", _new_model_families),
        ("text GGUF file pins (FU-087)", _gguf_pins),
        ("gemma-4 single family (dedup)", _gemma4_single_family),
        ("gemma-4 QAT GGUF rows (4090 chat pass)", _gemma_qat_rows),
        ("chat follow-up rows: Qwen3.6 Q4_K_M, Bonsai 2 Q2_0, Lightning minimum context (FU-263 to FU-269)",
         lambda: _rtx4090.chat_followup_rows(suite)),
        ("Ternary Bonsai 2.5 pins its Q2_0 file (D0150)", lambda: _d0150.catalog_rows(suite)),
        ("library lists chat models only", _library_chat_only),
        ("Scan again finds a new file at once and counts the models of a folder that is gone",
         lambda: _library_rescan.check(suite)),
        ("voice I/O runtime", _voice_runtime),
        ("launch defaults: 32K context, Vision off", lambda: _launch_settings.defaults(suite)),
        ("TurboQuant card: CPU-only build flagged when llama-server-turbo lists no GPU",
         lambda: _launch_settings.turbo_cpu_only(suite)),
        ("launch preview and memory check agree on a mixture of experts with None",
         lambda: _launch_settings.memory_check_agrees(suite)),
        ("Hugging Face search: pasted link, per-size fit and download, model card, unlisted file refused",
         lambda: _hub_search.search_and_sizes(suite)),
        ("Hugging Face search: sizes that share one n-gram table download it too",
         lambda: _hub_search.shared_table(suite)),
        ("model rows: Hugging Face release date, likes and downloads come from the daily cache",
         lambda: _hub_search.row_stats(suite)),
        ("stopping a model load answers when nothing is loading (B1461)", _cancel_idle_load),
        ("installed image and video models name the folder they open from",
         lambda: _model_folders.installed_models_have_a_folder(suite)),
        ("model advice: each row says what pictures it takes, one best and one faster pick a job, Automatic keeps a cast's look",
         lambda: _model_advice.advice_and_picture_inputs(suite)),
        ("an unreadable chat file is kept, unsaved chats are reported, a model folder moves whole, and is scanned, measured "
         "and deleted from after it (own backend, temporary folder)",
         lambda: _data_safety.kept_and_moved(suite)),
    ]:
        phase.checks.append(suite._check(name, fn))
    phase.status = "fail" if any(c.status == "fail" for c in phase.checks) else "pass"
    return phase
