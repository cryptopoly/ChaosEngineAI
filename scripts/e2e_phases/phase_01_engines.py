"""E2E phase 1: the checks for engines other than the plain MLX lanes (Splash, vLLM, TensorFold, llama.cpp)."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any


def checks(cap: Any, suite: Any) -> tuple[Any, ...]:
    # These two test llama.cpp's own drafting, so Splash is unticked around them (D0223).
    def _on_llama_cpp(check):
        def run():
            if not cap.splash_available:
                return check()

            def switch(on):
                suite._voice_http("POST", "/api/setup/splash-enabled", body=json.dumps({"enabled": on}).encode(),
                    content_type="application/json")

            _, body = suite._voice_http("GET", "/api/setup/splash-status")
            was_on = json.loads(body).get("enabled", True)
            switch(False)
            try:
                return check()
            finally:
                switch(was_on)

        return run

    # 1d1s. Splash (D0219). With Splash installed, a GGUF of a family it serves
    # loaded on llama.cpp with speculative decoding on must come up on the
    # Splash engine (a startup failure falls back to llama.cpp, which still
    # streams text and would otherwise pass) with DFlash 2 drafting. Skips
    # when Splash is not installed or no such GGUF is on disk.
    def _splash_engine():
        if not cap.splash_available:
            return "skip", "Splash not installed", {}
        sys.path.insert(0, str(suite._REPO_ROOT))
        from backend_service.inference._splash import match_family

        for ref, path in cap.local_gguf_files:
            if match_family(ref, path) is None:
                continue
            status, reason, detail = suite._load_unload_prompt(
                ref, path=path, backend="llama.cpp", spec=True, context=8192, max_tokens=24, load_timeout=1200.0,
            )
            if status != "pass":
                return status, reason, detail
            note = detail.get("runtimeNote") or ""
            if detail.get("engine") != "splash":
                return "fail", f"Splash expected but engine was {detail.get('engine')!r}: {note[:160]}", detail
            if "DFlash 2" not in note:
                return "fail", f"Splash loaded without DFlash 2 drafting: {note[:160]}", detail
            return "pass", "", detail
        return "skip", "no GGUF of a Splash family on disk", {}

    # vLLM on native Linux runs from its own environment (~/.chaosengine/vllm-venv) as a separate server, so its
    # torch and huggingface-hub never replace the GPU runtime's. Loads a small safetensors model, and asks for
    # TriAttention on a second load: that can not run there, so the load has to come up native and say so.
    def _vllm_venv_engine():
        if not sys.platform.startswith("linux"):
            return "skip", "native Linux only (Windows uses the WSL bridge)", {}
        code, raw = suite._voice_http("GET", "/api/setup/vllm-status", timeout=15.0)
        if code != 200:
            return "fail", f"/api/setup/vllm-status answered HTTP {code}", {}
        status = json.loads(raw)
        if not status.get("supported") or not status.get("installed"):
            return "skip", status.get("reason") or "vLLM is not installed in its own environment", {}
        for repo in ("Qwen/Qwen3-0.6B", "Qwen/Qwen3.5-2B"):
            snapshots = suite._hf_cache_root() / f"models--{repo.replace('/', '--')}" / "snapshots"
            folder = next((d for d in sorted(snapshots.glob("*")) if list(d.glob("*.safetensors"))), None)
            if folder is None:
                continue
            for strategy in ("native", "triattention"):
                result, reason, detail = suite._load_unload_prompt(
                    repo, path=str(folder), backend="vllm", cache_strategy=strategy, context=4096, max_tokens=24,
                    load_timeout=900.0,
                )
                if result != "pass":
                    return result, f"{strategy}: {reason}", detail
                note = detail.get("runtimeNote") or ""
                if "in its own environment" not in note:
                    return "fail", f"{strategy}: not served from vLLM's own environment: {note[:160]}", detail
                if strategy == "triattention" and "without cache compression" not in note:
                    return "fail", f"TriAttention was not reported as left out: {note[:160]}", detail
            return "pass", "", {**detail, "vllm": status.get("version"), "torch": status.get("torchVersion")}
        return "skip", "no small safetensors model in the Hugging Face cache", {}

    # 1d2. TensorFold (FU-093). Exact speculative decoding through the
    # isolated tensorfold-venv engine. The spec-dec toggle routes a tested
    # checkpoint to TensorFoldEngine, so assert the load really reports
    # engine == "tensorfold" (a startup failure falls back to standard MLX,
    # which still streams text and would otherwise pass) and that drafting
    # was requested. Skips when TensorFold isn't installed or no checkpoint
    # it serves is on disk — the smallest one is tried first.
    def _tensorfold_engine():
        if not cap.tensorfold_available:
            return "skip", "TensorFold not installed", {}
        if cap.tensorfold_native:
            return "skip", "native engine: see the TensorFold 1.x check", {}
        for repo in cap.tensorfold_models:
            leaf = repo.split("/")[-1]
            pick = suite._pick_model_by_ref_prefix(cap.local_mlx_models, leaf)
            if not pick:
                continue
            ref, path = pick
            status, reason, detail = suite._load_unload_prompt(
                leaf, path=path, backend="mlx", spec=True,
                canonical_repo=repo, context=8192, max_tokens=24,
                load_timeout=1800.0,
            )
            if status != "pass":
                return status, reason, detail
            note = (detail.get("runtimeNote") or "")
            if detail.get("engine") not in ("tensorfold", "tensorfold-native"):
                return "fail", f"TensorFold expected but engine was {detail.get('engine')!r}: {note[:160]}", detail
            if not detail.get("speculativeDecoding"):
                return "fail", f"TensorFold loaded without speculative decoding: {note[:160]}", detail
            # With the vision extra installed, a checkpoint that reads images
            # must come up with image input on (the composer's "Attach image"
            # follows this flag); without it, never.
            wants_vision = "vision" in cap.tensorfold_extras and repo in cap.tensorfold_vision_models
            if bool(detail.get("visionEnabled")) != wants_vision:
                return "fail", (
                    f"TensorFold vision expected {wants_vision} but visionEnabled was "
                    f"{detail.get('visionEnabled')!r}: {note[:120]}"
                ), detail
            return "pass", "", detail
        return "skip", "no TensorFold-served checkpoint on disk", {}

    # 1d2b. TensorFold 1.x native binary on a CUDA host (FU-111). Skips when the
    # binary is absent, the gate refuses this machine, or no served checkpoint is
    # on disk. Asserts the load really reports engine "tensorfold-native" (not a
    # fallback) and that a reply comes back; the 27B is tried with its drafter.
    def _tensorfold_native_engine():
        rc, state, _ = suite._cli_json("call", "GET", "/api/setup/tensorfold-native-status", timeout=60.0)
        if rc != 0 or not isinstance(state, dict):
            return "fail", "tensorfold-native-status failed", {}
        if not state.get("installed"):
            return "skip", "TensorFold 1.x binary not installed", {"gate": state.get("gate")}
        if sys.platform == "darwin":
            # On a Mac the native engine engages only with speculative decoding ticked (the Mac checks above and
            # the 1.2.7 families check cover it); a plain load stays on MLX by design.
            return "skip", "Mac lane is covered by the Apple Silicon TensorFold checks", {}
        if not (state.get("gate") or {}).get("offered"):
            return "skip", f"gate refused this machine: {(state.get('gate') or {}).get('message', '')[:160]}", state
        # Smallest model first so a card with little free VRAM still gets a run.
        for row in sorted(state.get("models") or [], key=lambda r: r.get("vramGb") or 0):
            if not row.get("servable") or row.get("fits") is False:
                continue
            repo = row["repo"]
            pick = suite._pick_model_by_ref_prefix(cap.local_mlx_models, repo.split("/")[-1])
            if not pick:
                continue
            _ref, path = pick
            status, reason, detail = suite._load_unload_prompt(
                repo.split("/")[-1], path=path, backend="auto", spec=bool(row.get("drafter")),
                canonical_repo=repo, context=8192, max_tokens=24, load_timeout=1800.0,
            )
            if status != "pass":
                return status, reason, detail
            if detail.get("engine") != "tensorfold-native":
                return "fail", f"expected tensorfold-native, engine was {detail.get('engine')!r}", detail
            if row.get("drafter") and not detail.get("dflashDraftModel"):
                return "fail", f"drafter {row['drafter']} not engaged: {(detail.get('runtimeNote') or '')[:160]}", detail
            return "pass", "", detail
        return "skip", "no served checkpoint that fits is on disk", {}

    # 1d2b2. Structured output through the native TensorFold binary (FU-111): needs
    # tfgrammar beside the binary. Skips when the binary, the grammar library or the
    # small Qwen3.5-2B checkpoint is absent; a reply that is not schema-valid JSON fails.
    def _tensorfold_native_grammar():
        rc, state, _ = suite._cli_json("call", "GET", "/api/setup/tensorfold-native-status", timeout=60.0)
        if rc != 0 or not isinstance(state, dict):
            return "fail", "tensorfold-native-status failed", {}
        if not state.get("installed") or sys.platform == "darwin":
            return "skip", "TensorFold 1.x binary not installed (or a Mac)", {}
        if not (state.get("gate") or {}).get("offered"):
            return "skip", "gate refused this machine", {}
        if not state.get("grammar"):
            return "skip", "tfgrammar library absent beside the binary", {}
        repo = "mlx-community/Qwen3.5-2B-MLX-4bit"
        pick = suite._pick_model_by_ref_prefix(cap.local_mlx_models, repo.split("/")[-1])
        if not pick:
            return "skip", "Qwen3.5-2B is not on disk", {}
        _ref, path = pick
        rc, loaded, err = suite._cli_json("load", repo.split("/")[-1], "--backend", "auto", "--path", path,
                                    "--canonical-repo", repo, "--context", "4096", "--timeout", "600", timeout=660.0)
        if rc != 0 or not isinstance(loaded, dict) or loaded.get("state") != "loaded":
            return "fail", f"load failed: {str(err or loaded)[:200]}", {}
        try:
            body = json.dumps({
                "prompt": "Invent a person.", "maxTokens": 160, "temperature": 0.0,
                "jsonSchema": {"type": "object", "additionalProperties": False, "required": ["name", "age"],
                               "properties": {"name": {"type": "string"}, "age": {"type": "integer"}}},
            })
            rc, gen, err = suite._cli_json("call", "POST", "/api/chat/generate", "--body", body, "--timeout", "300")
        finally:
            suite._cli("unload", timeout=60.0)
        if rc != 0 or not isinstance(gen, dict):
            return "fail", f"generate rc={rc}: {(err or '')[:200]}", {}
        try:
            text = gen["session"]["messages"][-1]["text"]
            doc = json.loads(text)
        except (KeyError, IndexError, ValueError):
            return "fail", "reply is not JSON", {"reply": str(gen)[:300]}
        if set(doc) != {"name", "age"} or not isinstance(doc["name"], str) or not isinstance(doc["age"], int):
            return "fail", f"reply breaks the schema: {text[:160]}", {}
        return "pass", "", {"reply": text[:160]}

    # 1d2c. Families the TensorFold 1.2.7 binary added (FU-168). Every repo below
    # must reach the status payload's supportedModels (the registry dropping one is
    # a fail). Then one load per family on disk, smallest first, with speculative
    # decoding ticked: the tested families route to TensorFold only that way, so a
    # load that comes back on another engine is a silent fallback, not a pass.
    # First, the status route's family report must equal the installed binary's
    # own family list with every family curated (scripts/e2e_phases/tensorfold_families.py).
    # Nanbeige needs an M5 or later Mac (TensorFold refuses M1-M4 by name), and
    # MiniMax a 256 GB Mac: those skip with the reason. Never downloads; skips when
    # TensorFold is absent or nothing of these families is on disk.
    def _tensorfold_new_families():
        families = (
            ("LFM3", ("LiquidAI/LFM3-1.7B-MLX-4bit", "LiquidAI/LFM3-1.7B-MLX-6bit", "LiquidAI/LFM3-1.7B-MLX-8bit")),
            ("Spark-X2.6", ("XHToken/Spark-X2.6-4B",)),
            ("LFM2.5", ("LiquidAI/LFM2.5-24B-A2B-MLX-4bit", "LiquidAI/LFM2.5-24B-A2B-MLX-6bit", "LiquidAI/LFM2.5-24B-A2B-MLX-8bit")),
            ("Nanbeige4.3", ("Nanbeige/Nanbeige4.3-33B-INT4", "Nanbeige/Nanbeige4.3-33B")),
            ("MiniMax-M3.1-Flash", ("BobClawblaw/MiniMax-M3.1-Flash-MLX-mix256k", "BobClawblaw/MiniMax-M3.1-Flash-MLX-mix34")),
        )
        from e2e_phases.tensorfold_families import family_report_check

        report_status, report_reason, report = family_report_check(suite._cli_json)  # FU-168: table from the binary
        if report_status == "fail":
            return "fail", f"family report: {report_reason}", report
        if not cap.tensorfold_available:
            return "skip", "TensorFold not installed", {}
        if cap.tensorfold_native:
            if report_status == "pass":
                return "pass", "", {"familyReport": report}
            return "skip", "CUDA host: LFM2.5 is covered by the TensorFold 1.x native check", {}
        missing = [repo for _name, repos in families for repo in repos if repo not in cap.tensorfold_models]
        if missing:
            return "fail", f"registry lost FU-168 checkpoints: {', '.join(missing)}", {}
        results: dict[str, str] = {}
        ran = 0
        for name, repos in families:
            pick = None
            for repo in repos:
                found = suite._pick_model_by_ref_prefix(cap.local_mlx_models, repo.split("/")[-1])
                if found:
                    pick = (repo, found[1])
                    break
            if not pick:
                results[name] = "not on disk"
                continue
            repo, path = pick
            generation = re.search(r"\bM(\d+)\b", suite._apple_chip())
            if name == "Nanbeige4.3" and generation and int(generation.group(1)) < 5:
                results[name] = f"skipped: needs an M5 or later Mac ({suite._apple_chip()})"
                continue
            status, reason, detail = suite._load_unload_prompt(
                repo.split("/")[-1], path=path, backend="mlx", spec=True,
                canonical_repo=repo, context=8192, max_tokens=24, load_timeout=1800.0,
            )
            if status != "pass":
                return status, f"{name}: {reason}", {"results": results, **detail}
            if detail.get("engine") not in ("tensorfold", "tensorfold-native"):
                return "fail", (
                    f"{name}: TensorFold expected but engine was {detail.get('engine')!r}: "
                    f"{(detail.get('runtimeNote') or '')[:160]}"
                ), {"results": results, **detail}
            results[name] = f"pass ({detail.get('engine')})"
            ran += 1
        if not ran:
            if report_status == "pass":
                return "pass", "", {"results": results, "familyReport": report}
            return "skip", f"no FU-168 family checkpoint loaded: {results}", {"results": results}
        return "pass", "", {"results": results, "familyReport": report}

    # 1d3. Kolibri 1 (FU-103). mlx-lm ships no ``kolibri1`` architecture, so the
    # worker loads the one vendored in backend_service/mlx_models; a load that
    # fails on an unknown model type is the regression this guards. Asks for a
    # German answer with thinking off (reasoning_effort "none"). Skips when no
    # Kolibri MLX build is on disk (they are 25-44 GB).
    def _kolibri():
        pick = suite._pick_model_by_ref_prefix(cap.local_mlx_models, "kolibri-1")
        if not pick:
            return "skip", "no Kolibri-1 MLX build on disk", {}
        ref, path = pick
        return suite._load_unload_prompt(
            ref, path=path, backend="mlx", context=4096, max_tokens=24,
            prompt="Antworte mit zwei Wörtern: Hallo!", load_timeout=1800.0,
        )

    # 1d4. LFM3 (Liquid AI). mlx-lm 0.32 has no ``lfm3``; the worker loads the
    # port vendored in backend_service/mlx_models. The official MLX builds are
    # in mlx-vlm's layout (weights under ``language_model.``), which the port's
    # sanitize reads. Skips when no LFM3 MLX build is on disk (about 1 GB).
    def _lfm3():
        pick = suite._pick_model_by_ref_prefix(cap.local_mlx_models, "lfm3")
        if not pick:
            return "skip", "no LFM3 MLX build on disk", {}
        ref, path = pick
        return suite._load_unload_prompt(
            ref, path=path, backend="mlx", context=4096, max_tokens=24,
            prompt="Reply with two words: hello there", load_timeout=600.0,
        )

    # 1d5. CUDA llama-server (Linux and Windows, NVIDIA). Reads the status route and
    # checks the driver gate and the install record agree. Never downloads: it skips on
    # a host without an NVIDIA driver, when the driver is too old (the message must say
    # so), and when the CUDA build is not installed. When it is installed it must list a
    # CUDA device ("in-use") and the install record must carry both archive checksums.
    def _llama_cuda():
        rc, state, _ = suite._cli_json("call", "GET", "/api/setup/llama-cuda-status", timeout=60.0)
        if rc != 0 or not isinstance(state, dict):
            return "fail", "llama-cuda-status failed", {}
        for key in ("supported", "canInstall", "state", "message", "installed", "inUse", "tag", "outdatedTag"):
            if key not in state:
                return "fail", f"status is missing {key!r}", state
        if not state["supported"]:
            return "skip", f"no NVIDIA CUDA lane on this host ({state['state']}): {state['message'][:120]}", state
        if state.get("driverTooOld"):
            if state["canInstall"] or "too old" not in state["message"]:
                return "fail", "driver too old but the status offers the install or hides why", state
            return "skip", state["message"][:160], state
        if not state["installed"]:
            return "skip", "CUDA llama-server not installed (POST /api/setup/install-llama-cuda)", state
        if not state["inUse"]:
            return "fail", f"installed but lists no CUDA device: {state['message'][:160]}", state
        if not state.get("verified"):
            return "fail", "installed build was not checked against a published sha256", state
        return "pass", "", state

    # 1e. GGUF (llama.cpp backend). Cycle through .gguf files until one loads
    # so a single broken model doesn't fail the whole check.
    def _gguf():
        if not cap.gguf_available:
            return "skip", "GGUF backend (llama-server) not available", {}
        if not cap.local_gguf_files:
            return "skip", "no .gguf files on disk", {}
        errors: list[str] = []
        for ref, gguf_path in cap.local_gguf_files:
            status, reason, detail = suite._load_unload_prompt(
                ref, path=gguf_path, backend="gguf",
                cache_strategy="native", context=4096, max_tokens=24,
                load_timeout=600.0,
            )
            if status == "pass":
                detail["triedFiles"] = 1
                return "pass", "", detail
            errors.append(f"{ref}: {reason[:120]}")
        return "fail", f"all {len(errors)} GGUF candidates failed", {"errors": errors[:5]}

    # 1e2. GGUF MTP speculative decoding (FU-047 / FU-074). Net-new check.
    # Finds a local MTP-flavoured GGUF, loads it on the llama.cpp backend
    # with --spec, and asserts the engine reports draft-mtp active (not the
    # "binary does not advertise --spec-type ... using standard decode"
    # fallback). Skips cleanly when no MTP-GGUF is on disk or the bundled
    # llama-server predates PR #22673.
    def _gguf_mtp():
        if not cap.gguf_available:
            return "skip", "GGUF backend not available", {}
        # B1433: an "mtp" in the name is not enough (a repo can be named for MTP and ship its head as a sidecar, or
        # the file can be the drafter alone): the file must hold an MTP head itself.
        mtp_files = [
            (ref, p) for (ref, p) in cap.local_gguf_files
            if ("mtp" in ref.lower() or "mtp" in p.lower()) and suite._gguf_has_mtp_head(p)
        ]
        if not mtp_files:
            return "skip", "no MTP-GGUF with an MTP head on disk", {}
        if not cap.gguf_mtp_available:
            return "skip", "llama-server lacks --spec-type draft-mtp (FU-047)", {}
        ref, gguf_path = mtp_files[0]
        status, reason, detail = suite._load_unload_prompt(
            ref, path=gguf_path, backend="gguf", spec=True,
            cache_strategy="native", context=4096, max_tokens=24,
            load_timeout=600.0,
        )
        if status != "pass":
            return status, reason, detail
        note = (detail.get("runtimeNote") or "")
        low = note.lower()
        if "mtp" not in low or "active" not in low:
            return "fail", f"MTP-GGUF + spec loaded but note doesn't report MTP active: {note[:160]}", detail
        problem = suite._spec_draft_problem(ref, gguf_path, detail)
        return ("fail", problem, detail) if problem else ("pass", "", detail)

    # 1e3. llama.cpp speculative lane for a plain GGUF (FU-089). Net-new
    # check: with --spec on a non-MTP GGUF the engine must pick a drafter
    # sidecar (dflash-/dspark-/eagle3-/mtp- beside the file) or fall back
    # to draft-free ngram-mod — and say which in the runtime note. Also
    # guards the frontend fix where GGUF spec requests were cleared.
    def _gguf_spec_lane():
        if not cap.gguf_available:
            return "skip", "GGUF backend not available", {}
        if not cap.gguf_mtp_available:
            return "skip", "llama-server lacks --spec-type (run scripts/update-llama-cpp.sh)", {}
        plain = [
            (ref, p) for (ref, p) in cap.local_gguf_files
            if "mtp" not in ref.lower() and "mtp" not in Path(p).name.lower()
        ]
        if not plain:
            return "skip", "no non-MTP GGUF on disk", {}
        ref, gguf_path = plain[0]
        status, reason, detail = suite._load_unload_prompt(
            ref, path=gguf_path, backend="gguf", spec=True,
            cache_strategy="native", context=4096, max_tokens=24,
            load_timeout=600.0,
        )
        if status != "pass":
            return status, reason, detail
        low = (detail.get("runtimeNote") or "").lower()
        if "speculative decoding active" not in low:
            return "fail", f"spec requested but note reports no active lane: {low[:160]}", detail
        problem = suite._spec_draft_problem(ref, gguf_path, detail)
        return ("fail", problem, detail) if problem else ("pass", "", detail)

    # 1e4. Nemotron 3.5 Bolt with NVIDIA's DFlash drafter. The drafter lives in a
    # repo of its own (no ``dflash-`` file beside the model), so the engine pairs
    # them by repo id; a note that names no drafter means the pairing broke.
    # Skips when the Bolt GGUF or the drafter is not on disk.
    def _bolt_drafter():
        if not cap.gguf_available:
            return "skip", "GGUF backend not available", {}
        if not cap.gguf_mtp_available:
            return "skip", "llama-server lacks --spec-type (run scripts/update-llama-cpp.sh)", {}
        bolt = [
            (ref, p) for (ref, p) in cap.local_gguf_files
            if "bolt-e4b" in p.lower() and "dflash" not in p.lower() and "uncensored" not in p.lower()
        ]
        if not bolt:
            return "skip", "no Nemotron 3.5 Bolt GGUF on disk", {}
        ref, gguf_path = bolt[0]
        status, reason, detail = suite._load_unload_prompt(
            ref, path=gguf_path, backend="gguf", spec=True,
            canonical_repo="nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB",
            cache_strategy="native", context=4096, max_tokens=24,
            load_timeout=600.0,
        )
        if status != "pass":
            return status, reason, detail
        note = detail.get("runtimeNote") or ""
        if "Nemotron-3.5-Bolt-E4B-DFlash" not in note:
            return "skip", f"drafter not on disk or not paired: {note[:160]}", detail
        return "pass", "", detail

    # 1e4b. Inkling 2 Mini (FU-540): a looped MoE read by upstream llama.cpp only from the repo's
    # ``Mainline_Support/*.gguf_file`` copy, which the app links to a ``.gguf`` name. Loads the snapshot
    # folder so the pin and the link are exercised, and needs the mmproj wired when it is on disk.
    # Skips when the model is not in the Hugging Face cache (16.6 GB; never downloaded here).
    def _inkling2_mini():
        if not cap.gguf_available:
            return "skip", "GGUF backend not available", {}
        repo = "unsloth/Inkling-2-Mini-GGUF"
        snapshots = suite._hf_cache_root() / "models--unsloth--Inkling-2-Mini-GGUF" / "snapshots"
        pin = "Mainline_Support/Inkling-2-Mini-UD-Q4_K_M"
        try:
            snapshot = next(
                d for d in snapshots.iterdir()
                if (d / f"{pin}.gguf_file").is_file() or (d / f"{pin}.gguf").is_file()
            )
        except (OSError, StopIteration):
            return "skip", "Inkling 2 Mini UD-Q4_K_M not in the Hugging Face cache", {}
        status, reason, detail = suite._load_unload_prompt(
            repo, path=str(snapshot), backend="gguf", canonical_repo=repo,
            cache_strategy="native", context=8192, max_tokens=48,
            prompt="Reply with one short sentence: what is the capital of France?",
            load_timeout=900.0, vision=True,
        )
        if status != "pass":
            return status, reason, detail
        if any(snapshot.glob("*mmproj*.gguf")) and not detail.get("visionEnabled"):
            return "fail", "mmproj on disk but vision was not enabled with Vision on", detail
        return "pass", f"{detail.get('tokS')} tok/s", detail

    # 1e4c. Mixture-of-experts expert offload (FU-550): the smallest cached MoE GGUF loads with the experts of
    # its first 8 layers kept in system RAM (``moeCpuLayers`` -> ``--n-cpu-moe 8``). The load must report the
    # blocks it moved and the note, and the model must still answer correctly. Skips without a MoE GGUF on disk
    # or with a llama-server that has no ``--n-cpu-moe``.
    def _gguf_moe_expert_offload():
        if not cap.gguf_available:
            return "skip", "GGUF backend not available", {}

        def is_moe(path: str) -> bool:
            # The same header key the app's tensor-table reader keys off: ``<arch>.expert_count``.
            try:
                with open(path, "rb") as fh:
                    return b".expert_count" in fh.read(4 * 1024 * 1024)
            except OSError:
                return False

        moes = [
            (ref, p) for (ref, p) in cap.local_gguf_files
            if not Path(p).name.lower().startswith(("mtp-", "dflash-", "mmproj")) and is_moe(p)
        ]
        if not moes:
            return "skip", "no mixture-of-experts GGUF in the model folders", {}
        ref, gguf_path = min(moes, key=lambda item: Path(item[1]).stat().st_size)
        body = json.dumps({
            "modelRef": ref, "modelName": Path(gguf_path).stem, "source": "library", "backend": "gguf",
            "path": gguf_path, "cacheStrategy": "native", "contextTokens": 4096, "moeCpuLayers": 8,
        })
        rc, result, err = suite._cli_json("call", "POST", "/api/models/load", "--body", body, "--timeout", "1800", timeout=1860.0)
        loaded = ((result or {}).get("runtime") or {}).get("loadedModel") if isinstance(result, dict) else None
        if rc != 0 or not isinstance(loaded, dict):
            suite._cli("unload", timeout=60.0)
            return "fail", f"load rc={rc}: {(err or str(result))[:200]}", {}
        note = str(loaded.get("runtimeNote") or "")
        detail = {"model": Path(gguf_path).name, "moeCpuLayers": loaded.get("moeCpuLayers"), "runtimeNote": note}
        if "--n-cpu-moe" in note:
            suite._cli("unload", timeout=60.0)
            return "skip", "this llama-server has no --n-cpu-moe", detail
        if not loaded.get("moeCpuLayers") or "system RAM" not in note:
            suite._cli("unload", timeout=60.0)
            return "fail", f"asked for 8 layers in system RAM, got {loaded.get('moeCpuLayers')!r}: {note[:160]}", detail
        chat = json.dumps({
            "model": ref, "max_tokens": suite.MOE_CHECK_MAX_TOKENS, "temperature": 0,
            "messages": [{"role": "user", "content": "What is the capital of France? Answer with the city name only."}],
        })
        rc, reply, err = suite._cli_json("call", "POST", "/v1/chat/completions", "--body", chat, "--timeout", "300", timeout=360.0)
        rc2, gen, _ = suite._cli_json("prompt", "Count from 1 to 20.", "--max-tokens", "48", "--metrics", "--quiet", "--timeout", "300")
        suite._cli("unload", timeout=60.0)
        try:
            answer = str(reply["choices"][0]["message"]["content"] or "")
        except (KeyError, IndexError, TypeError):
            return "fail", f"/v1/chat/completions rc={rc}: {(err or str(reply))[:160]}", detail
        detail.update(answer=answer[:80], tokS=(gen or {}).get("tokS") if isinstance(gen, dict) else None)
        if "paris" not in answer.lower():
            return "fail", f"wrong answer with experts in RAM: {answer[:80]!r}", detail
        if rc2 != 0 or not detail["tokS"]:
            return "fail", "no tok/s from the offloaded model", detail
        return "pass", f"{detail['moeCpuLayers']} layers in RAM, {detail['tokS']} tok/s", detail

    # 1e5. Qwen3.8-27B with the DFlash 2 drafter (``dflash-`` sidecar beside the
    # GGUF, read from the file's metadata by llama.cpp). Skips when the model or
    # its sidecar is not on disk, or when the card cannot hold both (the load
    # then fails on memory, which is not a pairing bug).
    def _qwen38_dflash2():
        if not cap.gguf_available:
            return "skip", "GGUF backend not available", {}
        if not cap.gguf_mtp_available:
            return "skip", "llama-server lacks --spec-type (run scripts/update-llama-cpp.sh)", {}
        mains = [
            (ref, p) for (ref, p) in cap.local_gguf_files
            if "qwen3.8-27b" in p.lower() and not Path(p).name.lower().startswith(("dflash-", "mtp-", "mmproj-"))
            and any(Path(p).parent.glob("dflash-Qwen3.8-27B*.gguf"))
        ]
        if not mains:
            return "skip", "no Qwen3.8-27B GGUF with a dflash- sidecar on disk", {}
        ref, gguf_path = mains[0]
        status, reason, detail = suite._load_unload_prompt(
            ref, path=gguf_path, backend="gguf", spec=True,
            canonical_repo="ggml-org/Qwen3.8-27B-GGUF",
            cache_strategy="native", context=4096, max_tokens=24,
            load_timeout=900.0,
        )
        if status != "pass":
            return status, reason, detail
        note = detail.get("runtimeNote") or ""
        if "draft-dflash" not in note or "dflash-Qwen3.8-27B" not in note:
            return "fail", f"sidecar present but note names no DFlash 2 drafter: {note[:160]}", detail
        return "pass", "", detail

    # 1e6. A GGUF with the MTP head baked into the main file (no "mtp" in the
    # name, e.g. unsloth's Qwen3.8-27B): the tensor probe must find it, the
    # server must run draft-mtp, and the reply must carry the acceptance the
    # engine reads from llama-server (FU-178). Skips without such a file.
    def _gguf_mtp_baked_acceptance():
        if not cap.gguf_available:
            return "skip", "GGUF backend not available", {}
        if not cap.gguf_mtp_available:
            return "skip", "llama-server lacks --spec-type (run scripts/update-llama-cpp.sh)", {}
        def model_has_mtp_tensors(path: str) -> bool:
            # Same marker the engine's probe reads (``<arch>.nextn_predict_layers``).
            try:
                with open(path, "rb") as fh:
                    return b"nextn_predict" in fh.read(2 * 1024 * 1024)
            except OSError:
                return False

        def block_drafter_wins(ref: str, path: str) -> bool:
            # A pinned or sidecar block drafter (DFlash / DSpark) is preferred over the baked-in head by design
            # (FU-178, ``_speculative_args``), so such a file never runs draft-mtp and cannot prove this check.
            root = str(suite._REPO_ROOT)
            if root not in sys.path:
                sys.path.insert(0, root)
            try:
                from backend_service.helpers.text_gguf import (  # noqa: PLC0415
                    BLOCK_DRAFT_TYPES,
                    resolve_pinned_drafter,
                    resolve_spec_sidecar,
                )
            except ImportError:
                return False
            drafter = resolve_pinned_drafter(ref, path) or resolve_spec_sidecar(path)
            return drafter is not None and drafter[0] in BLOCK_DRAFT_TYPES

        heads = [
            (ref, p) for (ref, p) in cap.local_gguf_files
            if not Path(p).name.lower().startswith(("mtp-", "dflash-", "mmproj")) and model_has_mtp_tensors(p)
        ]
        if not heads:
            return "skip", "no GGUF with a baked-in MTP head on disk", {}
        baked = [(ref, p) for (ref, p) in heads if not block_drafter_wins(ref, p)]
        if not baked:
            return "skip", "every GGUF with a baked-in MTP head here has a block drafter, which wins by design", {}
        ref, gguf_path = min(baked, key=lambda item: Path(item[1]).stat().st_size)
        status, reason, detail = suite._load_unload_prompt(
            ref, path=gguf_path, backend="gguf", spec=True, fused=True,
            cache_strategy="native", context=4096, max_tokens=96,
            prompt="Count from 1 to 40, separated by commas.", load_timeout=900.0,
        )
        if status != "pass":
            return status, reason, detail
        if "draft-mtp" not in (detail.get("runtimeNote") or ""):
            return "fail", f"baked-in MTP head but no draft-mtp: {detail.get('runtimeNote', '')[:160]}", detail
        rate = detail.get("dflashAcceptanceRate")
        if not isinstance(rate, (int, float)) or rate <= 0:
            return "fail", f"draft-mtp ran but the reply carries no acceptance rate ({rate!r})", detail
        return "pass", "", detail

    # 1e7. Native q8_0 KV on llama.cpp (cacheBits 8, FU-178): the load must
    # report cacheBits 8 and a "Native q8_0" note, not a silent f16 fallback.
    def _gguf_native_q8_kv():
        if not cap.gguf_available:
            return "skip", "GGUF backend not available", {}
        if not cap.local_gguf_files:
            return "skip", "no .gguf files on disk", {}
        ref, gguf_path = min(cap.local_gguf_files, key=lambda item: Path(item[1]).stat().st_size)
        status, reason, detail = suite._load_unload_prompt(
            ref, path=gguf_path, backend="gguf", fused=True, cache_strategy="native", cache_bits=8,
            context=4096, max_tokens=24, load_timeout=600.0,
        )
        if status != "pass":
            return status, reason, detail
        if detail.get("cacheBits") != 8 or "Native q8_0" not in (detail.get("runtimeNote") or ""):
            return "fail", f"asked for q8_0, got cacheBits={detail.get('cacheBits')}: {detail.get('runtimeNote', '')[:160]}", detail
        return "pass", "", detail

    return (
        _on_llama_cpp, _splash_engine, _vllm_venv_engine, _tensorfold_engine, _tensorfold_native_engine,
        _tensorfold_native_grammar, _tensorfold_new_families, _kolibri, _lfm3, _llama_cuda, _gguf, _gguf_mtp,
        _gguf_spec_lane, _bolt_drafter, _inkling2_mini, _gguf_moe_expert_offload, _qwen38_dflash2,
        _gguf_mtp_baked_acceptance, _gguf_native_q8_kv,
    )
