#!/usr/bin/env python3
"""ChaosEngineAI end-to-end test suite.

Drives the CLI sequentially through phased scenarios covering every major
app surface: chat (MLX + GGUF + cache strategies + DFlash + MTPLX + TensorFold),
chat compare, HTML challenge, image studio, video studio, setup probes,
diagnostics. Emits a JSON + Markdown report under ``~/.chaosengine/test-results/``.

Pass criteria are concrete per phase: HTTP 200, expected substrings in
``runtimeNote``, ``tokS > 0``, non-empty output bytes, etc. Phases auto-skip
when prerequisites are missing (model not on disk, install missing) rather
than hard-failing — see "Skip semantics" in docs/E2E_TESTING.md.

Usage:
    scripts/e2e_test_suite.py                  # full sweep, all phases
    scripts/e2e_test_suite.py --phases 0,1,7   # subset
    scripts/e2e_test_suite.py --smoke          # fastest possible smoke
    scripts/e2e_test_suite.py --report-dir DIR # override default location

Exit codes:
    0 = all phases pass or skipped (no failures)
    1 = at least one phase failed
    2 = could not reach backend at all
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


_REPO_ROOT = Path(__file__).resolve().parent.parent
# B1526: the in-process checks import ``backend_service`` from this checkout. Put it first on the path before any of
# them runs: an environment can also hold an installed copy in site-packages, which would otherwise win.
while str(_REPO_ROOT) in sys.path:
    sys.path.remove(str(_REPO_ROOT))
sys.path.insert(0, str(_REPO_ROOT))
_CLI =_REPO_ROOT / "scripts" / "chaosengine-cli"
_DEFAULT_REPORT_DIR = Path.home() / ".chaosengine" / "test-results"
_HOST = os.environ.get("CHAOSENGINE_HOST", "127.0.0.1")
_PORT = int(os.environ.get("CHAOSENGINE_PORT", "8876"))
_MODELS_ROOT = Path.home() / "AI_Models"


@dataclass
class CheckResult:
    name: str
    status: str  # "pass" | "fail" | "skip"
    elapsed_sec: float = 0.0
    reason: str = ""
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class PhaseResult:
    phase: int
    name: str
    status: str = "pass"  # "pass" | "fail" | "skip"
    checks: list[CheckResult] = field(default_factory=list)
    started_at: str = ""
    elapsed_sec: float = 0.0


# ---------------------------------------------------------------------------
# CLI helpers
# ---------------------------------------------------------------------------


# The MoE offload check's answer budget: the smallest MoE GGUF can be a reasoning model (Flint), which spends a
# 16-token budget on its reasoning and answers empty (S-1). 512 leaves room for the reasoning and the city.
MOE_CHECK_MAX_TOKENS = 512


def _cli(*argv: str, timeout: float = 600.0, stdin: str | None = None) -> tuple[int, str, str]:
    """Run a CLI subcommand and return (returncode, stdout, stderr)."""
    cmd = [sys.executable, str(_CLI), *argv] if os.name == "nt" else [str(_CLI), *argv]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
        input=stdin,
        cwd=str(_REPO_ROOT),
    )
    return proc.returncode, proc.stdout, proc.stderr


def _cli_json(*argv: str, timeout: float = 600.0) -> tuple[int, Any, str]:
    rc, out, err = _cli(*argv, timeout=timeout)
    try:
        return rc, json.loads(out) if out.strip() else None, err
    except json.JSONDecodeError:
        return rc, None, err or out


def _non_mlx_engine_skip(loaded: Any) -> str | None:
    """A skip reason when a load that asked for MLX landed on another engine, else None.

    The unusable-settings check sends ``jsonSchema``, which MLX corrects with a note.
    On a CUDA host an MLX request routes to TensorFold native, which has no grammar
    without its extra and answers 400 on purpose, so the check says nothing there.
    """
    engine = loaded.get("engine") if isinstance(loaded, dict) else None
    if engine == "mlx":
        return None
    return f"loaded engine is {engine!r}, not MLX; the settings guard check is the MLX lane's"


def _gguf_has_mtp_head(path: str | Path) -> bool:
    """True when a GGUF model file (not a drafter or projector) holds MTP layers in its own tensor table
    (``blk.N.nextn.*``, or the older ``mtp_*`` names), read from its header."""
    from backend_service.helpers.gguf_header import read_gguf_header  # noqa: PLC0415
    from backend_service.helpers.text_gguf import is_aux_gguf  # noqa: PLC0415

    target = Path(path)
    if not target.is_file() or is_aux_gguf(target.name):
        return False
    header = read_gguf_header(target)
    return header is not None and any(".nextn." in name or name.startswith("mtp_") or ".mtp_" in name
                                      for name, _dims, _size in header.tensors)


def _holds_model_gguf(path: str | Path) -> bool:
    """True when a GGUF library row's file or folder holds model weights, not only a drafter or projector.

    A repo downloaded for its drafter alone (``mtp-...gguf``, pinned for another model) is listed as a GGUF text
    model (FU-611) but cannot load; the checks that take "the smallest GGUF" must not pick it.
    """
    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)
    from backend_service.helpers.text_gguf import is_aux_gguf  # noqa: PLC0415

    target = Path(path)
    if target.is_file():
        return not is_aux_gguf(target.name)
    try:
        return any(not is_aux_gguf(f.name) for f in target.rglob("*.gguf"))
    except OSError:
        return False


def _check(name: str, fn) -> CheckResult:
    """Run a check fn and capture pass/fail/skip + reason."""
    started = time.perf_counter()
    try:
        status, reason, detail = fn()
    except Exception as exc:  # noqa: BLE001
        status, reason, detail = "fail", f"{type(exc).__name__}: {exc}", {}
    elapsed = round(time.perf_counter() - started, 2)
    return CheckResult(name=name, status=status, elapsed_sec=elapsed, reason=reason, detail=detail)


# ---------------------------------------------------------------------------
# Capability probe (deterministic upfront; phases skip based on this)
# ---------------------------------------------------------------------------


@dataclass
class Capability:
    backend_reachable: bool = False
    mlx_usable: bool = False
    gguf_available: bool = False
    gguf_mtp_available: bool = False
    mtplx_available: bool = False
    tensorfold_available: bool = False
    tensorfold_native: bool = False  # system.tensorfold.engine == "native" (TensorFold 1.x, CUDA)
    tensorfold_models: list[str] = field(default_factory=list)
    tensorfold_exclusive: list[str] = field(default_factory=list)
    tensorfold_extras: list[str] = field(default_factory=list)
    tensorfold_vision_models: list[str] = field(default_factory=list)
    splash_available: bool = False  # system.splash.available (Mac engine, D0219)
    dflash_supported_models: list[str] = field(default_factory=list)
    mtplx_supported_models: list[str] = field(default_factory=list)
    image_runtime_ready: bool = False
    video_runtime_ready: bool = False
    local_mlx_models: list[tuple[str, str]] = field(default_factory=list)  # (ref, path)
    local_gguf_files: list[tuple[str, str]] = field(default_factory=list)
    local_image_models: list[str] = field(default_factory=list)
    local_video_models: list[str] = field(default_factory=list)


def probe_capabilities() -> Capability:
    cap = Capability()
    try:
        urllib.request.urlopen(f"http://{_HOST}:{_PORT}/api/health", timeout=3.0).read()
        cap.backend_reachable = True
    except Exception:
        return cap

    rc, status, _ = _cli_json("status", timeout=30.0)
    if rc == 0 and isinstance(status, dict):
        system = status.get("system") or {}
        mtplx_info = system.get("mtplx") or {}
        dflash_info = system.get("dflash") or {}
        cap.mtplx_available = bool(mtplx_info.get("available"))
        cap.mtplx_supported_models = mtplx_info.get("supportedModels") or []
        tensorfold_info = system.get("tensorfold") or {}
        cap.tensorfold_available = bool(tensorfold_info.get("available"))
        cap.tensorfold_native = tensorfold_info.get("engine") == "native"
        cap.tensorfold_models = tensorfold_info.get("supportedModels") or []
        cap.tensorfold_exclusive = tensorfold_info.get("exclusiveModels") or []
        cap.tensorfold_extras = tensorfold_info.get("extras") or []
        cap.tensorfold_vision_models = tensorfold_info.get("visionModels") or []
        cap.splash_available = bool((system.get("splash") or {}).get("available"))
        cap.dflash_supported_models = dflash_info.get("supportedModels") or []

    # Until the first probe finishes, the backend answers with a placeholder that reports no drafting support.
    deadline = time.monotonic() + 90
    while True:
        rc, runtime, _ = _cli_json("runtime", timeout=30.0)
        probing = rc == 0 and isinstance(runtime, dict) and (runtime.get("nativeBackends") or {}).get("probing")
        if not probing or time.monotonic() > deadline:
            break
        time.sleep(1.0)
    if rc == 0 and isinstance(runtime, dict):
        native = runtime.get("nativeBackends") or {}
        cap.mlx_usable = bool(native.get("mlxUsable"))
        cap.gguf_available = bool(native.get("ggufAvailable"))
        cap.gguf_mtp_available = bool(native.get("ggufMtpAvailable"))

    rc, image_rt, _ = _cli_json("image-runtime", timeout=30.0)
    if rc == 0:
        cap.image_runtime_ready = True

    rc, video_rt, _ = _cli_json("video-runtime", timeout=30.0)
    if rc == 0:
        cap.video_runtime_ready = True

    # Local on-disk inventory
    if _MODELS_ROOT.exists():
        for owner in _MODELS_ROOT.iterdir():
            if not owner.is_dir():
                continue
            for model_dir in owner.iterdir():
                if not model_dir.is_dir():
                    continue
                ref = f"{owner.name}/{model_dir.name}"
                if any(model_dir.glob("*.gguf")):
                    for gguf in model_dir.glob("*.gguf"):
                        if "mmproj" not in gguf.name.lower():
                            cap.local_gguf_files.append((ref, str(gguf)))
                if any(model_dir.glob("*.safetensors")):
                    cap.local_mlx_models.append((ref, str(model_dir)))

    # Models downloaded through the app or the Hub client live in the Hugging
    # Face cache, not under ~/AI_Models. Without this the suite reported "no
    # model on disk" and skipped the LFM3, GGUF and spec-dec checks on a
    # machine that had the models.
    _read_added_folders()
    _scan_hf_cache(cap)
    cap.local_mlx_models.sort(key=lambda item: _dir_bytes(Path(item[1])))
    cap.local_gguf_files.sort(key=lambda item: _dir_bytes(Path(item[1])))

    return cap


_CHAT_ARCH_SUFFIXES = ("ForCausalLM", "ForConditionalGeneration", "LMHeadModel")


def unmeasured_listed_rows(rows: list[dict[str, Any]]) -> list[str]:
    """Keys of listed speech rows without measured numbers (Qwen3-TTS rows are exempt: they predate the rule)."""
    return [str(r.get("key")) for r in rows
            if r.get("family") != "qwen3-tts" and (r.get("estimates") or {}).get("basis") != "measured"]


def _dir_bytes(path: Path) -> int:
    """Size of a file or folder, following the snapshot symlinks into blobs/."""
    try:
        if path.is_file():
            return path.stat().st_size
        return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    except OSError:
        return 0


def _hf_cache_root() -> Path:
    explicit = os.environ.get("HF_HUB_CACHE")
    if explicit:
        return Path(explicit)
    home = os.environ.get("HF_HOME")
    return (Path(home) / "hub") if home else (Path.home() / ".cache" / "huggingface" / "hub")


# The model folders added in the app: they hold the same ``models--`` folders when a person keeps their models on another
# drive. Without them a computer full of models skipped every GGUF check.
_ADDED_FOLDERS: list[Path] = []


def _read_added_folders() -> None:
    rc, answer, _ = _cli_json("settings-get", timeout=30.0)
    settings = (answer.get("settings") or answer) if rc == 0 and isinstance(answer, dict) else {}
    _ADDED_FOLDERS[:] = [Path(str(row["path"])).expanduser() for row in settings.get("modelDirectories") or []
                         if isinstance(row, dict) and row.get("enabled") and row.get("path")]


def _hub_roots() -> list[Path]:
    return list(dict.fromkeys([_hf_cache_root(), *_ADDED_FOLDERS]))


def _drafter_for(ref: str, gguf_path: str) -> tuple[str, str] | None:
    """The drafter file the app pairs with this model. The app's lookup reads the added folders from the environment;
    they are named there for this one question only, as other phases run the app here on a throwaway home."""
    from unittest import mock  # noqa: PLC0415

    from backend_service.helpers.text_gguf import resolve_pinned_drafter, resolve_spec_sidecar  # noqa: PLC0415

    with mock.patch.dict(os.environ, {"CHAOSENGINE_EXTRA_HUB_DIRS": os.pathsep.join(map(str, _ADDED_FOLDERS))}):
        return resolve_pinned_drafter(ref, gguf_path) or resolve_spec_sidecar(gguf_path)


def _snapshots(repo: str) -> Path:
    """The snapshots folder of a Hub repository, in the first of the roots that has it."""
    folders = [root / f"models--{repo.replace('/', '--')}" / "snapshots" for root in _hub_roots()]
    return next((folder for folder in folders if folder.is_dir()), folders[0])


def _scan_hf_cache(cap: Capability) -> None:
    """Add chat-capable models from the Hugging Face cache and the app's model folders to the inventory."""
    for root in _hub_roots():
        if root.is_dir():
            _scan_hub_folder(cap, root)


def _scan_hub_folder(cap: Capability, root: Path) -> None:
    known = {ref for ref, _ in cap.local_mlx_models} | {ref for ref, _ in cap.local_gguf_files}
    for repo_dir in sorted(root.glob("models--*--*")):
        owner, _, name = repo_dir.name[len("models--"):].partition("--")
        ref = f"{owner}/{name}"
        # Test fixtures other tools drop in the cache are not real models.
        if ref in known or "internal-testing" in owner or name.lower().startswith("tiny"):
            continue
        snapshots = repo_dir / "snapshots"
        try:
            snapshot = max((d for d in snapshots.iterdir() if d.is_dir()), key=lambda d: d.stat().st_mtime)
        except (OSError, ValueError):
            continue
        for gguf in sorted(snapshot.glob("*.gguf")):
            low = gguf.name.lower()
            # A drafter is not a model: llama.cpp sidecars start with dflash- and the
            # like, and NVIDIA's Bolt drafter sits in a "...-DFlash" repo of its own.
            drafter = "dflash" in low or name.lower().endswith(("-dflash", "-dflash2", "-dspark", "-eagle3"))
            if "mmproj" not in low and not drafter and not low.startswith(("dspark-", "eagle3-", "mtp-", "t5", "clip_")):
                cap.local_gguf_files.append((ref, str(gguf)))
        if not any(snapshot.glob("*.safetensors")) or (snapshot / "model_index.json").exists():
            continue  # no weights, or a diffusion pipeline
        try:
            config = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        archs = config.get("architectures") if isinstance(config, dict) else None
        if isinstance(archs, list) and archs and str(archs[0]).endswith(_CHAT_ARCH_SUFFIXES):
            cap.local_mlx_models.append((ref, str(snapshot)))


# ---------------------------------------------------------------------------
# Phase 0 — backend reachable + capability probe
# ---------------------------------------------------------------------------


def phase_0(cap: Capability) -> PhaseResult:
    """Backend reachable and capability probe: the checks live in scripts/e2e_phases/phase_00.py."""
    from e2e_phases.phase_00 import run

    return run(cap, sys.modules[__name__])


# ---------------------------------------------------------------------------
def _spec_draft_problem(ref: str, gguf_path: str, detail: dict[str, Any]) -> str | None:
    """B0441: the drafter and draft length a GGUF load reports (``specDraft``) against the files on disk. A block
    drafter (DFlash / DSpark) beside the model must be the one used, with a draft length of 15; the MTP head drafts
    2 tokens on the repos that pin it (``get_mtp_draft_n``), else 2. None when they agree."""
    from backend_service.helpers.text_gguf import BLOCK_DRAFT_TYPES, model_gguf_in  # noqa: PLC0415
    from backend_service.inference._mtp import get_mtp_draft_n  # noqa: PLC0415

    spec = detail.get("specDraft")
    if not isinstance(spec, dict):
        return f"the load reports no specDraft (drafter and draft length): {spec!r}"
    model = Path(gguf_path)
    if model.is_dir():
        model = model_gguf_in(model) or model
    sidecar = _drafter_for(ref, str(model))
    if sidecar is not None and sidecar[0] in BLOCK_DRAFT_TYPES:
        if spec.get("drafter") != Path(sidecar[1]).name or spec.get("draftN") != 15:
            return f"expected block drafter {Path(sidecar[1]).name} with 15 drafted, got {spec}"
    elif spec.get("type") == "draft-mtp":
        expected = get_mtp_draft_n(ref) or 2
        if spec.get("draftN") != expected:
            return f"expected an MTP draft length of {expected}, got {spec}"
        if sidecar is not None and spec.get("drafter") not in (None, Path(sidecar[1]).name):
            return f"expected drafter {Path(sidecar[1]).name}, got {spec}"
    return None


# Phase 1 — Chat: MLX + GGUF + cache strategies + DFlash + MTPLX
# ---------------------------------------------------------------------------


def _apple_chip() -> str:
    """``Apple M4 Max`` and the like on a Mac, ``""`` elsewhere or when unreadable."""
    if sys.platform != "darwin":
        return ""
    try:
        out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=5, check=False)
    except (OSError, subprocess.SubprocessError):
        return ""
    return out.stdout.strip()


def _pick_model_by_ref_prefix(local: list[tuple[str, str]], *needles: str) -> tuple[str, str] | None:
    for ref, path in local:
        low = ref.lower()
        if all(n.lower() in low for n in needles):
            return ref, path
    return None


def _load_unload_prompt(ref: str, *, path: str | None = None, backend: str = "auto",
                        spec: bool = False, cache_strategy: str = "native",
                        cache_bits: int | None = None, fused: bool = False,
                        context: int = 4096, max_tokens: int = 32,
                        canonical_repo: str | None = None,
                        tree_budget: int | None = None,
                        prompt: str = "Hello, respond with two words.",
                        load_timeout: float = 1800.0, vision: bool = False) -> tuple[str, str, dict[str, Any]]:
    """Helper: load → prompt → unload. Returns (status, reason, detail)."""
    load_args = ["load", ref, "--backend", backend, "--cache-strategy", cache_strategy,
                  "--context", str(context), "--timeout", str(int(load_timeout))]
    if path:
        load_args.extend(["--path", path])
    if canonical_repo:
        load_args.extend(["--canonical-repo", canonical_repo])
    if spec:
        load_args.append("--spec")
    if tree_budget is not None:
        load_args.extend(["--tree-budget", str(tree_budget)])
    if cache_bits is not None:
        load_args.extend(["--cache-bits", str(cache_bits)])
    if fused:
        load_args.append("--fused-attention")
    if vision:
        load_args.append("--vision")

    rc, loaded, err = _cli_json(*load_args, timeout=load_timeout + 60.0)
    if rc != 0 or not isinstance(loaded, dict):
        return "fail", f"load returned rc={rc}: {err[:200] if err else 'no detail'}", {}

    if loaded.get("state") != "loaded":
        _cli("unload")
        return "fail", f"state={loaded.get('state')} runtimeNote={loaded.get('runtimeNote')}", {"loaded": loaded}

    rc, gen, err = _cli_json("prompt", prompt, "--max-tokens", str(max_tokens), "--metrics", "--quiet", "--timeout", "300")
    _cli("unload", timeout=60.0)

    if rc != 0 or not isinstance(gen, dict):
        return "fail", f"prompt rc={rc}: {err[:200] if err else 'no detail'}", {"loaded": loaded}

    tok_s = gen.get("tokS") or 0
    runtime_note = (loaded.get("runtimeNote") or "")
    detail = {
        "engine": loaded.get("engine"),
        "runtimeNote": runtime_note,
        "tokS": tok_s,
        "completionTokens": gen.get("completionTokens"),
        "wallSec": gen.get("wallSeconds"),
        # Structured spec-dec / vision signals from the loaded-model state.
        # These are authoritative — the runtimeNote is for humans, these
        # flags are what the engine actually negotiated. Spec-dec checks
        # assert on these (not note substrings) so a silent fallback can't
        # masquerade as a pass (FU-075).
        "speculativeDecoding": bool(loaded.get("speculativeDecoding")),
        "treeBudget": loaded.get("treeBudget") or 0,
        "dflashDraftModel": loaded.get("dflashDraftModel"),
        # llama.cpp: drafter type, draft length and sidecar file the server started with (B0441).
        "specDraft": loaded.get("specDraft"),
        "visionEnabled": bool(loaded.get("visionEnabled")),
        "visionAvailable": bool(loaded.get("visionAvailable")),
        "cacheBits": loaded.get("cacheBits"),
        "dflashAcceptanceRate": gen.get("dflashAcceptanceRate"),
    }
    if tok_s and tok_s > 0:
        return "pass", "", detail
    return "fail", f"tok/s = {tok_s}", detail


# Markers a runtimeNote carries when a spec-dec lane silently fell back to
# standard generation instead of engaging. FU-075: the old checks asserted
# the note merely *contained* "dflash"/"mtplx", but the fallback notes
# ("dflash-mlx could not be imported ... Falling back", "MTPLX startup
# failed ... DFLASH ... active") contain those words too — so a silent
# fallback passed. Reject these explicitly.
_SPECDEC_FALLBACK_MARKERS = (
    "could not be imported",
    "falling back",
    "startup failed",
    "initialisation failed",
    "init failed",
    "unavailable",
    "using standard decode",
)


def _specdec_fallback_reason(note: str) -> str | None:
    """Return the offending marker if the note indicates a spec-dec
    fallback to standard generation, else None."""
    low = note.lower()
    for marker in _SPECDEC_FALLBACK_MARKERS:
        if marker in low:
            return marker
    return None


def phase_1(cap: Capability) -> PhaseResult:
    """Chat: the checks live in scripts/e2e_phases/phase_01.py."""
    from e2e_phases.phase_01 import run

    return run(cap, sys.modules[__name__])


# ---------------------------------------------------------------------------
# Phase 2 — Chat Compare
# ---------------------------------------------------------------------------


def phase_2(cap: Capability) -> PhaseResult:
    phase = PhaseResult(phase=2, name="Chat Compare")
    if not cap.backend_reachable:
        phase.status = "skip"
        phase.checks.append(CheckResult("phase 2", "skip", reason="backend not reachable"))
        return phase

    def _compare_two_models():
        if len(cap.local_mlx_models) < 1:
            return "skip", "need at least 1 local model", {}
        ref_a, path_a = cap.local_mlx_models[0]
        ref_b, path_b = (cap.local_mlx_models[1] if len(cap.local_mlx_models) > 1
                          else cap.local_mlx_models[0])
        # /api/chat/compare expects models[] of CompareModelRequest.
        launch = {"contextTokens": 4096, "maxTokens": 24, "temperature": 0.7,
                  "cacheStrategy": "native", "cacheBits": 0, "fp16Layers": 0,
                  "fusedAttention": False, "fitModelInMemory": True,
                  "speculativeDecoding": False, "treeBudget": 0}
        body = {
            "prompt": "Say hello in 5 words.",
            "models": [
                {"modelRef": ref_a, "path": path_a, "backend": "mlx", "source": "library", "launch": launch},
                {"modelRef": ref_b, "path": path_b, "backend": "mlx", "source": "library", "launch": launch},
            ],
        }
        rc, payload, err = _cli_json("compare", "--body", json.dumps(body), "--timeout", "900")
        if rc != 0:
            return "fail", f"compare rc={rc}: {err[:200] if err else ''}", {}
        return "pass", "", {"keys": sorted(payload.keys())[:10] if isinstance(payload, dict) else None}

    def _terminal_chat():
        # `chaosengine-cli chat`: loads the model, keeps one backend chat across turns, /new starts another.
        if not cap.mlx_usable:
            return "skip", "MLX is not usable here (Apple Silicon only)", {}
        if not cap.local_mlx_models:
            return "skip", "need a local MLX model", {}
        ref, path = cap.local_mlx_models[0]
        script = "Say hello in 5 words.\nSay it again.\n/new\nSay hi.\n/exit\n"
        try:
            rc, out, err = _cli("chat", ref, "--path", path, "--backend", "mlx", "--max-tokens", "24",
                                "--timeout", "300", stdin=script, timeout=900.0)
        finally:
            _cli("unload", timeout=60.0)
        if rc != 0:
            return "fail", f"chat rc={rc}: {(err or out)[:200]}", {}
        if "New chat started." not in out:
            return "fail", "/new did not start a chat", {"out": out[:300]}
        replies = [p for p in out.replace("New chat started.", "\n\n").split("\n\n") if p.strip()]
        if len(replies) < 3:
            return "fail", f"expected 3 replies, saw {len(replies)}", {"out": out[:300]}
        return "pass", "", {"replies": len(replies)}

    phase.checks.append(_check("two-model compare", _compare_two_models))
    phase.checks.append(_check("terminal chat (chat command)", _terminal_chat))
    fails = [c for c in phase.checks if c.status == "fail"]
    phase.status = "fail" if fails else ("skip" if all(c.status == "skip" for c in phase.checks) else "pass")
    return phase


# ---------------------------------------------------------------------------
# Phase 3 — HTML Challenge
# ---------------------------------------------------------------------------


def phase_3(cap: Capability) -> PhaseResult:
    phase = PhaseResult(phase=3, name="HTML Challenge")
    if not cap.backend_reachable:
        phase.status = "skip"
        phase.checks.append(CheckResult("phase 3", "skip", reason="backend not reachable"))
        return phase

    def _challenges_list():
        rc, payload, err = _cli_json("challenges-list", timeout=15.0)
        if rc != 0 or not isinstance(payload, dict):
            return "fail", f"list failed: {err[:160]}", {}
        return "pass", "", {"count": len(payload.get("challenges") or [])}

    def _challenges_minimal_create():
        if not cap.local_mlx_models:
            return "skip", "need a model for challenge generation", {}
        ref, path = cap.local_mlx_models[0]
        # HtmlChallengeRequest: required title + prompt + models[]
        launch = {"contextTokens": 8192, "maxTokens": 512, "temperature": 0.7,
                  "cacheStrategy": "native", "cacheBits": 0, "fp16Layers": 0,
                  "fusedAttention": False, "fitModelInMemory": True,
                  "speculativeDecoding": False, "treeBudget": 0}
        # HTML Challenges require ≥2 model slots; for smoke we duplicate the
        # same local model (still proves the round-trip end-to-end).
        model_block = {
            "modelRef": ref, "path": path, "backend": "mlx", "source": "library",
            "thinkingMode": "off", "launch": launch,
        }
        body = {
            "title": "e2e-suite-test",
            "prompt": "Render a centered red square on white background. 80px×80px.",
            "models": [model_block, dict(model_block)],
        }
        # /api/chat/html-challenges is an SSE stream. Use generic ``call --stream``
        # to consume events and pull the challenge id out of the first frame.
        rc, raw_out, err = _cli(
            "call", "POST", "/api/chat/html-challenges",
            "--body", json.dumps(body), "--stream", "--timeout", "1800",
        )
        if rc != 0:
            return "fail", f"create rc={rc}: {(err or raw_out)[:300]}", {}
        cid = None
        for line in raw_out.splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            ch = event.get("challenge") if isinstance(event, dict) else None
            if isinstance(ch, dict) and ch.get("id"):
                cid = ch["id"]
                break
        if not cid:
            return "fail", f"no challenge id in SSE stream: {raw_out[:200]}", {}
        _cli("challenges-delete", cid, timeout=15.0)
        return "pass", "", {"id": cid}

    phase.checks.append(_check("challenges-list", _challenges_list))
    phase.checks.append(_check("challenges-create + delete", _challenges_minimal_create))
    fails = [c for c in phase.checks if c.status == "fail"]
    phase.status = "fail" if fails else ("skip" if all(c.status == "skip" for c in phase.checks) else "pass")
    return phase


# ---------------------------------------------------------------------------
# Phase 4 — Image Studio
# ---------------------------------------------------------------------------


def phase_4(cap: Capability) -> PhaseResult:
    """Image Studio: the checks live in scripts/e2e_phases/phase_04.py."""
    from e2e_phases.phase_04 import run

    return run(cap, sys.modules[__name__])


# ---------------------------------------------------------------------------
# Phase 5 — Video Studio
# ---------------------------------------------------------------------------


# Wording of the backend's memory refusals (helpers/memory_gate.py). They are
# correct behaviour on a busy or small host, so checks skip rather than fail.
_MEMORY_REFUSAL_MARKERS = (
    "Memory pressure is",
    "memory_gate_",
    "of free memory to",
    "of RAM available",
)


def _gated_row_blocked_check(row: dict[str, Any], *, token_present: bool) -> tuple[str, str] | None:
    """Verdict for a gated row whose weights are absent: ``None`` means keep going.

    A saved Hugging Face token (settings or environment) opens a gated row, so the reason is only asserted
    when no token exists. Only the presence flag is ever read, never the token.
    """
    if row.get("accessBlockedReason"):
        return "skip", "LTX-2.5 weights not on this machine (gated, ~71 GB): " + str(row["accessBlockedReason"])[:120]
    if token_present:
        return "skip", "a Hugging Face token is present, so the gated row is not blocked and its weights are not downloaded"
    if not row.get("hasLocalData"):
        return "fail", "a gated row with no weights and no token must say why it is blocked"
    return "skip", "LTX-2.5 weights not on this machine (gated, ~71 GB): not downloaded"


def _hf_token_present() -> bool:
    """Same notion as the backend: a saved settings token or the environment variable (flag only, never the value)."""
    if os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"):
        return True
    try:
        code, data = _voice_http("GET", "/api/settings", timeout=10.0)
        payload = json.loads(data.decode("utf-8")) or {}
        # GET /api/settings answers {"settings": {...}}; reading the top level always said "no token".
        return code == 200 and bool((payload.get("settings") or payload).get("hasHuggingFaceToken"))
    except Exception:
        return False


def _is_memory_refusal(err: str) -> bool:
    return any(marker in err for marker in _MEMORY_REFUSAL_MARKERS)


def _backend_private_gb() -> float | None:
    """Memory the backend process holds in GB (private bytes on Windows, resident elsewhere), or None when the
    backend is not a local process listening on the suite's port, or psutil is missing."""
    if _HOST not in ("127.0.0.1", "localhost", "::1"):
        return None
    try:
        import psutil

        for conn in psutil.net_connections("tcp"):
            if conn.laddr and conn.laddr.port == _PORT and conn.status == psutil.CONN_LISTEN and conn.pid:
                info = psutil.Process(conn.pid).memory_info()
                return float(getattr(info, "private", 0) or info.rss) / (1024 ** 3)
    except Exception:  # noqa: BLE001 - access denied, psutil missing: the check skips
        return None
    return None


def phase_5(cap: Capability) -> PhaseResult:
    """Video Studio: the checks live in scripts/e2e_phases/phase_05.py."""
    from e2e_phases.phase_05 import run

    return run(cap, sys.modules[__name__])


# ---------------------------------------------------------------------------
# Phase 6 — Setup probes (read-only; install actions skipped)
# ---------------------------------------------------------------------------


def phase_6(cap: Capability) -> PhaseResult:
    phase = PhaseResult(phase=6, name="Setup probes (read-only)")
    if not cap.backend_reachable:
        phase.status = "skip"
        phase.checks.append(CheckResult("phase 6", "skip", reason="backend not reachable"))
        return phase

    probes = [
        ("mtplx-status", "mtplx-status"),
        ("tensorfold-status", "tensorfold-status"),
        ("mflux-status", "mflux-status"),
        ("ltx2-status", "ltx2-status"),
        ("gpu-bundle-info", "gpu-bundle-info"),
        ("gpu-bundle-status", "gpu-bundle-status"),
        ("turbo-update-check", "turbo-update-check"),
    ]

    for name, cmd in probes:
        def _probe(_cmd=cmd):
            rc, payload, err = _cli_json(_cmd, timeout=30.0)
            if rc != 0:
                return "fail", f"{_cmd} rc={rc}: {err[:160]}", {}
            return "pass", "", {"keys": sorted(payload.keys())[:8] if isinstance(payload, dict) else None}
        phase.checks.append(_check(name, _probe))

    # FU-056 Phase 9: probe the new install-vllm-wsl status endpoint
    # + the seven Phase 1 capability flags that the install panels
    # gate on. The status endpoint is read-only (POST starts a job;
    # GET returns the most-recent state, defaulting to ``idle``) so
    # it's safe in this read-only phase.
    def _vllm_wsl_status():
        try:
            # With the app token (requireApiAuth is on by default); the bare urlopen got 401.
            code, raw = _voice_http("GET", "/api/setup/install-vllm-wsl/status", timeout=10.0)
            if code != 200:
                raise RuntimeError(f"HTTP {code}")
            payload = json.loads(raw)
        except Exception as exc:  # noqa: BLE001
            return "fail", f"vllm-wsl status fetch failed: {exc}", {}
        if not isinstance(payload, dict) or "phase" not in payload:
            return "fail", "vllm-wsl status payload missing 'phase'", {}
        return "pass", "", {"phase": payload.get("phase"), "done": payload.get("done")}

    def _accelerator_flags():
        try:
            with urllib.request.urlopen(
                f"http://{_HOST}:{_PORT}/api/health",
                timeout=10.0,
            ) as resp:
                payload = json.loads(resp.read())
        except Exception as exc:  # noqa: BLE001
            return "fail", f"/api/health fetch failed: {exc}", {}
        native = (payload or {}).get("nativeBackends") or {}
        # The seven FU-056 Phase 1 flags + four Phase 8 WSL fields.
        # Optional on the schema — older backends may not expose them.
        # We don't assert any are True; we assert the keys are
        # present so the frontend can read them without a fallback.
        wanted = (
            "nunchakuAvailable",
            "sageattentionAvailable",
            "dflashMlxAvailable",
            "dflashCudaAvailable",
            "triattentionAvailable",
            "kvpressAvailable",
            "wsl2Available",
        )
        missing = [k for k in wanted if k not in native]
        if missing:
            return "fail", f"nativeBackends missing FU-056 flags: {missing}", {}
        return "pass", "", {"present_flags": len(wanted), "wsl2": native.get("wsl2Available")}

    phase.checks.append(_check("vllm-wsl-status", _vllm_wsl_status))
    phase.checks.append(_check("fu-056-capability-flags", _accelerator_flags))
    phase.checks.append(_check("vLLM and TriAttention refuse at once on native Windows",
                               lambda: _rtx4090.windows_install_refusal(sys.modules[__name__])))
    from e2e_phases import sdcpp_install as _sdcpp_install
    phase.checks.append(_check("Install button for stable-diffusion.cpp", lambda: _sdcpp_install.check(sys.modules[__name__])))
    from e2e_phases import sdcpp_screens as _sdcpp_screens
    phase.checks.append(_check("stable-diffusion.cpp on the screens before and after an install", _sdcpp_screens.before_and_after))

    fails = [c for c in phase.checks if c.status == "fail"]
    phase.status = "fail" if fails else "pass"
    return phase


# ---------------------------------------------------------------------------
# Phase 7 — Diagnostics + cleanup verification
# ---------------------------------------------------------------------------


def phase_7(cap: Capability) -> PhaseResult:
    phase = PhaseResult(phase=7, name="Diagnostics + cleanup")
    if not cap.backend_reachable:
        phase.status = "skip"
        phase.checks.append(CheckResult("phase 7", "skip", reason="backend not reachable"))
        return phase

    def _snapshot():
        rc, payload, err = _cli_json("diagnostics-snapshot", timeout=30.0)
        if rc != 0:
            return "fail", f"snapshot rc={rc}: {err[:160]}", {}
        return "pass", "", {"keys": sorted(payload.keys())[:10] if isinstance(payload, dict) else None}

    def _log_tail():
        rc, payload, err = _cli_json("diagnostics-log-tail", "--lines", "50", timeout=15.0)
        if rc != 0:
            return "fail", f"log-tail rc={rc}: {err[:160]}", {}
        return "pass", "", {"lines": len((payload or {}).get("lines") or [])}

    def _no_orphans():
        rc, runtime, _ = _cli_json("runtime", timeout=10.0)
        if rc != 0:
            return "fail", "runtime failed", {}
        orphans = (runtime or {}).get("recentOrphanedWorkers") or []
        # ``terminated`` / ``killed`` records mean the backend already cleaned
        # up — that's working as intended, not a leak. Only ``kill_failed``
        # (or similar non-cleaned states) is a real regression.
        unclean = [o for o in orphans if o.get("action") not in {"terminated", "killed"}]
        return ("pass" if len(unclean) == 0 else "fail"), f"{len(orphans)} record(s), {len(unclean)} unclean", {
            "orphanRecords": orphans[:3], "uncleanCount": len(unclean),
        }

    def _idle_state():
        rc, status, _ = _cli_json("status", timeout=10.0)
        if rc != 0:
            return "fail", "status failed", {}
        rt = (status or {}).get("runtime", {})
        state = rt.get("state")
        # After all phases, runtime should be idle (we unload after every load)
        return ("pass" if state in {"idle", "loaded"} else "fail"), f"state={state}", {"state": state}

    def _border_setting():
        from e2e_phases.border_settings import check

        return check(sys.modules[__name__])

    def _theme_setting():
        from e2e_phases.theme_setting import check

        return check(sys.modules[__name__])

    def _keep_going():
        from e2e_phases.keep_going import check

        return check(sys.modules[__name__])

    def _studio_flow_shots():
        from e2e_phases.studio_flow_shots import check

        return check(sys.modules[__name__])

    def _timeline_music():
        from e2e_phases.timeline_music import check

        return check(sys.modules[__name__])

    def _studio_tiers():
        from e2e_phases.studio_tiers import check

        return check(sys.modules[__name__])

    def _flow_candidates():
        from e2e_phases.studio_flow import candidates

        return candidates(sys.modules[__name__])

    def _flow_picks():
        from e2e_phases.studio_flow import picks

        return picks(sys.modules[__name__])

    def _flow_rest():
        from e2e_phases.studio_flow_rest import check

        return check(sys.modules[__name__])

    def _studio_clip_sizes():
        from e2e_phases.studio_clip_sizes import check

        return check(sys.modules[__name__])

    for name, fn in [("diagnostics-snapshot", _snapshot), ("diagnostics-log-tail", _log_tail),
                      ("no orphan workers", _no_orphans), ("runtime idle/loaded", _idle_state),
                      ("strongControlBorders round trip", _border_setting),
                      ("theme round trip (light, system, dark; an unknown theme refused)", _theme_setting),
                      ("Project lead API behind Do the rest (hidden thread, ready check, start refused with no model, bounds, no run from a plain chat)", _keep_going),
                      ("Studio flow: shots extend, cast and lengths", _studio_flow_shots),
                      ("Studio flow: shot list checks (equal lengths, same size, long, text, fight, hand-over; fixes and Keep as is)",
                       lambda: __import__("e2e_phases.shot_checks", fromlist=["check"]).check(sys.modules[__name__])),
                      ("Studio flow: shot list templates (trailer, dialogue scene, music video laid out and checked; pick kept; None free)",
                       lambda: __import__("e2e_phases.shot_templates", fromlist=["check"]).check(sys.modules[__name__])),
                      ("Studio flow: timeline music", _timeline_music),
                      ("Studio flow: Overview models and length", lambda: __import__("e2e_phases.studio_flow_overview", fromlist=["check"]).check(sys.modules[__name__])),
                      ("Studio flow: export check", lambda: __import__("e2e_phases.studio_flow_export", fromlist=["check"]).check(sys.modules[__name__])),
                      ("Studio flow: the film's ends (a Korean title card drawn or its letters named, a still in the cut for an editor, a damaged file named)",
                       lambda: __import__("e2e_phases.film_ends", fromlist=["check"]).check(sys.modules[__name__])),
                      ("Studio flow: clip sizes", _studio_clip_sizes),
                      ("Chat quality tiers (draft <= standard <= final per installed model)", _studio_tiers),
                      ("Studio flow: candidate pictures queue, pick and clear", _flow_candidates),
                      ("Studio flow: style and cast picks", _flow_picks),
                      ("Studio flow: do the rest (refused before any pick with no chat model, no cast written without one)", _flow_rest),
                      ("Studio flow: one voice per character (lines by cast name, narrator lines, voice suggestion, no speech made)",
                       lambda: __import__("e2e_phases.character_voices", fromlist=["check"]).check(sys.modules[__name__])),
                      ("Studio flow: sound layers (scenes and ambience beds, layer volumes, clip music kept, no sound made)",
                       lambda: __import__("e2e_phases.sound_layers", fromlist=["check"]).check(sys.modules[__name__])),
                      ("Studio flow: clips wait for their pictures (the lead's clip call refused with no shot picture, nothing started; a plain image off the step refused)",
                       lambda: __import__("e2e_phases.clips_need_pictures", fromlist=["check"]).check(sys.modules[__name__])),
                      ("Studio flow: Start on a made film (the Automatic models named, nothing turns stale or is made again)",
                       lambda: __import__("e2e_phases.studio_run", fromlist=["start"]).start(sys.modules[__name__])),
                      ("Studio flow: Stop and Carry on (the owner's own footage gone stops the run, which names the shot; Stop ends the work, Carry on finishes it)",
                       lambda: __import__("e2e_phases.studio_run", fromlist=["stop"]).stop(sys.modules[__name__])),
                      ("Studio flow: lines said in the clip (on-screen lines in the clip prompt with the voice words, narrator and off-screen lines for a voice, Speak it with a voice instead)",
                       lambda: __import__("e2e_phases.clip_lines", fromlist=["check"]).check(sys.modules[__name__])),
                      ("Studio flow: voices that fit (a voice only for lines a voice speaks, never a young voice for an old character, noFit named)",
                       lambda: __import__("e2e_phases.voice_fit", fromlist=["check"]).check(sys.modules[__name__])),
                      ("Studio flow: picture check of finished clips (a spoiled clip labelled by a model that sees, none without one, a broken check keeps the clip, one remake in the lead's run)",
                       lambda: __import__("e2e_phases.look_check", fromlist=["check"]).check(sys.modules[__name__])),
                      ("Studio flow: music video fixes (lyrics with a song attached by path, the beat cut kept by the checks, song time in the writer's ask, a lone lead not pasted in, no ambience under a song, no writer lines and no line stretch in a song film, Back to the song alone, a cast from the brief's names, no Script Editor banner)",
                       lambda: __import__("e2e_phases.music_video_fixes", fromlist=["check"]).check(sys.modules[__name__])),
            ("Chat Storyboard tools only for a turn about a film (FU-231, in process)",
             lambda: _rtx4090.studio_staging(sys.modules[__name__])),
            ("plan card price route prices a render as typed (FU-240)", lambda: _rtx4090.studio_price(sys.modules[__name__]))]:
        phase.checks.append(_check(name, fn))
    fails = [c for c in phase.checks if c.status == "fail"]
    phase.status = "fail" if fails else "pass"
    return phase


# ---------------------------------------------------------------------------
# Phase 8 — Voice I/O (STT + TTS + Library)
# ---------------------------------------------------------------------------


def _voice_http(
    method: str,
    path: str,
    *,
    body: bytes | None = None,
    content_type: str | None = None,
    timeout: float = 120.0,
) -> tuple[int, bytes]:
    """Direct HTTP against the backend with bearer auth.

    The generic CLI ``call`` dispatcher JSON-decodes responses and can't
    send multipart bodies, so the voice checks (raw WAV responses, file
    uploads) talk to the backend directly. Auth token comes from the
    exempt ``/api/auth/session`` route — same handshake the frontend uses.
    """
    base = f"http://{_HOST}:{_PORT}"
    token: str | None = None
    try:
        with urllib.request.urlopen(f"{base}/api/auth/session", timeout=5.0) as resp:
            token = (json.loads(resp.read().decode("utf-8")) or {}).get("apiToken")
    except Exception:
        pass
    request = urllib.request.Request(f"{base}{path}", data=body, method=method)
    if content_type:
        request.add_header("Content-Type", content_type)
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def _silence_wav(seconds: float = 0.4, sample_rate: int = 16000) -> bytes:
    """Minimal valid mono 16-bit PCM WAV of silence (stdlib only)."""
    import io
    import wave

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(b"\x00\x00" * int(sample_rate * seconds))
    return buffer.getvalue()


def phase_8(cap: Capability) -> PhaseResult:
    """Voice I/O (STT, TTS, Library): the checks live in scripts/e2e_phases/phase_08.py."""
    from e2e_phases.phase_08 import run

    return run(cap, sys.modules[__name__])


def phase_9(cap: Capability) -> PhaseResult:
    """The agent bridge: the checks live in scripts/e2e_phases/phase_09.py."""
    from e2e_phases.phase_09 import run

    return run(cap, sys.modules[__name__])


def phase_10(cap: Capability) -> PhaseResult:
    """Storyboard core: the checks live in scripts/e2e_phases/phase_10.py."""
    from e2e_phases.phase_10 import run

    return run(cap, sys.modules[__name__])


def phase_11(cap: Capability) -> PhaseResult:
    """Music: the checks live in scripts/e2e_phases/phase_11.py."""
    from e2e_phases.phase_11 import run

    return run(cap, sys.modules[__name__])


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def phase_16(cap: Capability) -> PhaseResult:
    """Storyboard v2 (captions, OTIO, stems, resumable render): the checks live in ``scripts/e2e_phases/phase_16.py``."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("e2e_phase_16", Path(__file__).parent / "e2e_phases" / "phase_16.py")
    module = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    phase = module.run(sys.modules[__name__], cap)
    if cap.backend_reachable:  # FU-165: doubling the project size raises the batch estimate
        phase.checks.append(_check("storyboard estimate grows with project size (FU-165)", lambda: _time_estimate.storyboard_size_scales(sys.modules[__name__])))
    return phase

def phase_17(cap: Capability) -> PhaseResult:
    """Agent bridge v2; the checks live in scripts/e2e_phases/phase_17.py."""
    from e2e_phases.phase_17 import run

    return run(cap, sys.modules[__name__])


def phase_18(cap: Capability) -> PhaseResult:
    """Video tools (ffmpeg): the checks live in scripts/e2e_phases/phase_18.py."""
    from e2e_phases.phase_18 import run

    return run(cap, sys.modules[__name__])


def phase_19(cap: Capability) -> PhaseResult:
    """Skills import (D-62); the checks live in scripts/e2e_phases/phase_19.py."""
    from e2e_phases.phase_19 import run

    return run(cap, sys.modules[__name__])


def phase_20(cap: Capability) -> PhaseResult:
    """Storyboard 0.10 (plan, passes, redo, compare, sample, rough cut, captions, reconcile); scripts/e2e_phases/phase_20.py."""
    from e2e_phases.phase_20 import run

    return run(cap, sys.modules[__name__])


PHASES = {
    0: phase_0, 1: phase_1, 2: phase_2, 3: phase_3,
    4: phase_4, 5: phase_5, 6: phase_6, 7: phase_7, 8: phase_8, 9: phase_9, 10: phase_10,
    11: phase_11, 16: phase_16, 17: phase_17, 18: phase_18, 19: phase_19, 20: phase_20,
}

# Stream phases live in scripts/e2e_phases/ (one file each); scripts/ is this file's folder.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from e2e_phases.phase_14 import phase_14  # noqa: E402
from e2e_phases import time_estimate as _time_estimate  # noqa: E402
from e2e_phases import rtx4090_pass as _rtx4090  # noqa: E402
from e2e_phases.phase_15 import phase_15  # noqa: E402

PHASES[14] = phase_14
PHASES[15] = phase_15

# Overnight whole-app review (2026-11-18): group 21, one key per stream (211 A, 212 B, 214 E, 215 GGUF, 216 ROUTING).
from e2e_phases.phase_21_benchmarks_conversion import phase_21_benchmarks_conversion  # noqa: E402
from e2e_phases import phase_21_finetuning as _phase_21_finetuning  # noqa: E402
from e2e_phases.phase_21_server_activity import phase_21_server_activity  # noqa: E402
from e2e_phases.phase_gguf_routing import phase_gguf_routing  # noqa: E402
from e2e_phases.phase_routing_hints import phase_routing_hints  # noqa: E402

PHASES[211] = phase_21_benchmarks_conversion  # stream A: Benchmarks and Conversion to MLX
PHASES[_phase_21_finetuning.PHASE_KEY] = _phase_21_finetuning.bind(sys.modules[__name__])  # 212, stream B: Fine-Tuning
PHASES[214] = phase_21_server_activity  # stream E: Server Activity (model events)
PHASES[215] = phase_gguf_routing  # stream GGUF: format read from the files, not the name
PHASES[216] = phase_routing_hints  # stream ROUTING: the model's path decides the repo, not the hints (L-16)

from e2e_phases import lipsync as _lipsync  # noqa: E402

PHASES[22] = lambda cap: _lipsync.run(cap, sys.modules[__name__])  # lip sync (D-103): skips without weights or a 24 GB card

from e2e_phases import storyboard_guide as _storyboard_guide  # noqa: E402

# Storyboard guided-flow contracts (UX audit stream A) and the character lock (B1315); no model runs.
PHASES[_storyboard_guide.PHASE_KEY] = lambda cap: _storyboard_guide.run(cap, sys.modules[__name__])

from e2e_phases import voice_errors as _voice_errors  # noqa: E402

# Voice error codes (UX audit change 6): code, plain message and action beside the raw detail; no model runs.
PHASES[_voice_errors.PHASE_KEY] = lambda cap: _voice_errors.run(cap, sys.modules[__name__])

from e2e_phases import video_upscale as _video_upscale  # noqa: E402

# Video upscale (B1316): the real frame count, framesPerSecond as a number, PNG first frames; in process and live.
PHASES[_video_upscale.PHASE_KEY] = lambda cap: _video_upscale.run(cap, sys.modules[__name__])

from e2e_phases import video_upscale_quality as _video_upscale_quality  # noqa: E402

# Video upscale quality tier (FlashVSR+ Turbo, D0145): licence and fit gates, the segment loop in process, a real run.
PHASES[_video_upscale_quality.PHASE_KEY] = lambda cap: _video_upscale_quality.run(cap, sys.modules[__name__])

from e2e_phases import storyboard_character_lock as _character_lock  # noqa: E402

# Storyboard character lock on the NVIDIA lane (B1315): rules and request in process, three real stills when FLUX 3 Klein runs.
PHASES[_character_lock.PHASE_KEY] = lambda cap: _character_lock.run(cap, sys.modules[__name__])


from e2e_phases import disk_cleanup as _disk_cleanup  # noqa: E402

# Settings > Disk clean-up (/api/cleanup): list, hostile ids, a real delete that touches only what is listed and ticked; in process on a throwaway home.
PHASES[_disk_cleanup.PHASE_KEY] = lambda cap: _disk_cleanup.run(cap, sys.modules[__name__])

from e2e_phases import model_downloads as _model_downloads  # noqa: E402

# Model downloads: a full disk refuses every kind, a lost connection is waited out, the end of the app ends them; in process, stand-in Hub.
PHASES[_model_downloads.PHASE_KEY] = lambda cap: _model_downloads.run(cap, sys.modules[__name__])

from e2e_phases import editor as _editor  # noqa: E402

# The Editor (D0224): own clips, a picture and a song added in one step, split, crossfade, music, preview copy, MP4 export, variant.
PHASES[_editor.PHASE_KEY] = lambda cap: _editor.run(cap, sys.modules[__name__])

from e2e_phases import image_cpu_guard as _image_cpu_guard  # noqa: E402

# A CPU image load that cannot fit in RAM is refused with a clear message (any host, with or without CUDA).
PHASES[_image_cpu_guard.PHASE_KEY] = lambda cap: _image_cpu_guard.run(cap, sys.modules[__name__])


def _write_reports(report_dir: Path, started: datetime, ended: datetime,
                    phases: list[PhaseResult], cap: Capability) -> tuple[Path, Path]:
    report_dir.mkdir(parents=True, exist_ok=True)
    stamp = started.strftime("%Y%m%d-%H%M%S")
    json_path = report_dir / f"e2e-{stamp}.json"
    md_path = report_dir / f"e2e-{stamp}.md"

    payload = {
        "startedAt": started.isoformat(),
        "endedAt": ended.isoformat(),
        "elapsedSec": round((ended - started).total_seconds(), 2),
        "capabilities": asdict(cap),
        "phases": [asdict(p) for p in phases],
        "summary": {
            "pass": sum(1 for p in phases if p.status == "pass"),
            "fail": sum(1 for p in phases if p.status == "fail"),
            "skip": sum(1 for p in phases if p.status == "skip"),
        },
    }
    json_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    # Markdown summary
    lines = [
        f"# ChaosEngineAI E2E Test Run — {stamp}",
        "",
        f"- Started: `{started.isoformat()}`",
        f"- Ended: `{ended.isoformat()}`",
        f"- Elapsed: {round((ended - started).total_seconds(), 2)}s",
        f"- Pass / Fail / Skip: **{payload['summary']['pass']}** / **{payload['summary']['fail']}** / **{payload['summary']['skip']}**",
        "",
        "## Phases",
        "",
    ]
    for p in phases:
        emoji = {"pass": "✓", "fail": "✗", "skip": "·"}.get(p.status, "?")
        lines.append(f"### Phase {p.phase} — {p.name}  {emoji} `{p.status}`")
        lines.append("")
        lines.append("| Check | Status | Time | Reason |")
        lines.append("|---|---|---|---|")
        for c in p.checks:
            reason = (c.reason or "").replace("|", "\\|").replace("\n", " ")
            lines.append(f"| {c.name} | `{c.status}` | {c.elapsed_sec}s | {reason[:120]} |")
        lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ChaosEngineAI E2E test suite.")
    parser.add_argument("--phases", default=None, help="Comma-separated phase numbers (default: all).")
    parser.add_argument("--smoke", action="store_true", help="Run phases 0,2,3,4,5,6,7 only (skip heavy Phase 1).")
    parser.add_argument("--report-dir", default=str(_DEFAULT_REPORT_DIR))
    args = parser.parse_args(argv)

    if args.phases:
        wanted = sorted(int(x) for x in args.phases.split(",") if x.strip())
    elif args.smoke:
        # Compare (Phase 2) and full Chat sweep (Phase 1) are heavyweight —
        # both need real model loads. Smoke proves the surface without those.
        wanted = [0, 3, 4, 5, 6, 7, 8]
    else:
        wanted = sorted(PHASES.keys())

    started = datetime.now(timezone.utc)
    print(f"[e2e] starting suite at {started.isoformat()}", file=sys.stderr, flush=True)

    cap = probe_capabilities()
    if not cap.backend_reachable:
        ended = datetime.now(timezone.utc)
        phases: list[PhaseResult] = []
        phase0 = phase_0(cap)
        phases.append(phase0)
        _write_reports(Path(args.report_dir), started, ended, phases, cap)
        # Comprehensive E2E runs against the installed ChaosEngineAI app,
        # not a custom dev backend — so the actionable hint always points
        # at "open the app". The headless dev path is mentioned as a
        # fallback for contributors who already know it exists.
        print("", file=sys.stderr, flush=True)
        print(
            f"[e2e] backend not reachable at http://{_HOST}:{_PORT}/api/health.",
            file=sys.stderr,
            flush=True,
        )
        print(
            "[e2e] open the ChaosEngineAI app and re-run this command — the suite "
            "exercises the production embedded runtime.",
            file=sys.stderr,
            flush=True,
        )
        print(
            "[e2e] (advanced: `npm run tauri:dev` or `python -m backend_service.app "
            f"--port {_PORT}` from .venv works too, but won't match the user-install path)",
            file=sys.stderr,
            flush=True,
        )
        return 2

    # B-9: the run makes chats in the person's real history, where the app keeps the newest 200. Back the list up
    # and remove the run's chats at the end, however the run ends, so none of theirs is pushed out.
    from e2e_phases import chat_guard

    guard = chat_guard.start(_voice_http, Path(args.report_dir), started.strftime("%Y%m%d-%H%M%S"))
    if guard is None:
        print("[e2e] could not read and back up the chat list; not running (the run would push out real chats)",
              file=sys.stderr, flush=True)
        return 2
    print(f"[e2e] chat list backed up to {guard['backup']}", file=sys.stderr, flush=True)

    def _stop_on_signal(signum, _frame):
        raise SystemExit(128 + signum)

    import signal

    signal.signal(signal.SIGTERM, _stop_on_signal)

    phases: list[PhaseResult] = []
    try:
        for phase_num in wanted:
            fn = PHASES.get(phase_num)
            if not fn:
                continue
            started_phase = time.perf_counter()
            print(f"[e2e] phase {phase_num}: {fn.__name__} starting", file=sys.stderr, flush=True)
            result = fn(cap)
            result.started_at = datetime.now(timezone.utc).isoformat()
            result.elapsed_sec = round(time.perf_counter() - started_phase, 2)
            phases.append(result)
            emoji = {"pass": "PASS", "fail": "FAIL", "skip": "SKIP"}.get(result.status, "?")
            print(f"[e2e] phase {phase_num}: {emoji} ({result.elapsed_sec}s, {len(result.checks)} checks)", file=sys.stderr, flush=True)
    finally:
        status, reason, detail = chat_guard.finish(_voice_http, guard)
        guard_phase = PhaseResult(phase=-1, name="Chat history left as it was", status=status)
        guard_phase.checks.append(CheckResult("the run's chats removed, earlier chats all kept", status,
                                              reason=reason, detail=detail))
        phases.append(guard_phase)
        print(f"[e2e] chat guard: {status.upper()} {reason}".rstrip(), file=sys.stderr, flush=True)

    ended = datetime.now(timezone.utc)
    json_path, md_path = _write_reports(Path(args.report_dir), started, ended, phases, cap)
    print(f"[e2e] report: {json_path}", file=sys.stderr, flush=True)
    print(f"[e2e] report: {md_path}", file=sys.stderr, flush=True)

    fails = sum(1 for p in phases if p.status == "fail")
    return 1 if fails > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
