"""E2E phase 211: Benchmarks and Conversion to MLX (overnight review, stream A).

Checks, against a running backend:

Benchmarks
1. request guards: an unknown mode and a too-small ``maxTokens`` are refused (422), a model that is not on
   disk is a plain 400;
2. a throughput run on the smallest local MLX text model and on the smallest local GGUF text model gives a
   speed above zero, generated tokens, and lands first in the saved history;
3. a perplexity run (WikiText-2, 8 samples of 128 tokens) gives a finite perplexity above 1;
4. a task-accuracy run (MMLU, 10 questions, five-shot) answers every question, gives an accuracy
   between 0 and 1 and records next-token scoring; no run carries the old invented ``quality`` figure;
4a. cancel: with nothing running it answers ``cancelled: false``; a long accuracy run on the loaded model
   reports real progress (questions done of total) and, cancelled mid-way, answers ``cancelled: true``,
   saves nothing and keeps the model that was already loaded; a throughput generation cancelled mid-way
   saves nothing and leaves no model loaded;
5. the saved history survives a fresh ``GET /api/workspace``, one run can be deleted, and every run this
   phase made is removed again.

Conversion
6. request guards: no source, a dtype outside the list, 9 quantisation bits, a local path that does not
   exist and a GGUF-only repo as the base are each refused with their own message, and none starts a run;
7. real conversion of the smallest local Transformers checkpoint (10 GB at most, never downloaded) to
   4-bit MLX in a temporary folder: the folder holds ``config.json`` and safetensors, the log names the
   bits per weight, and the size is reported; the progress endpoint reports phases while it runs; the
   result carries the measured size ratio, the converter's bits per weight and a quality comparison
   (perplexity of both models, or the reason it was skipped) and no KV-cache "quality" figure;
8. converting into the same folder again is refused ("already exists") and leaves the folder alone;
9. a cancel with nothing running answers ``cancelled: false``; a second conversion is cancelled as soon
   as it is under way, answers 400 "Conversion cancelled" and leaves no output folder;
10. the converted model loads and answers a prompt.
The temporary folder is removed at the end. Nothing is downloaded by the conversion checks; the two
dataset checks (3, 4) need the Hub once and skip when it cannot be reached.
"""

from __future__ import annotations

import json
import math
import shutil
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

_MAX_CONVERT_SOURCE_GB = 10.0
_OFFLINE_MARKERS = ("couldn't reach", "could not reach", "offline", "connection", "max retries", "timed out",
                    "name resolution", "temporary failure")

_FIXTURE_MARKERS = ("internal-testing", "tiny-random")


def convertible_source(item: dict[str, Any]) -> bool:
    """Whether a library row is a real language model the MLX converter can take (S-3): not a test fixture
    (``tiny-random`` weights, ``*-internal-testing`` namespaces), and its ``config.json`` names a text-generating
    head (an audio or diffusion repo has no such config)."""
    name = str(item.get("name") or "").lower()
    if any(marker in name for marker in _FIXTURE_MARKERS):
        return False
    path = Path(str(item.get("path") or ""))
    # A Hugging Face cache row points at the repo folder; its files sit in a snapshot.
    configs = [path / "config.json", *sorted(path.glob("snapshots/*/config.json"))]
    try:
        config = json.loads(next(c for c in configs if c.is_file()).read_text(encoding="utf-8"))
    except (StopIteration, OSError, ValueError):
        return False
    architectures = config.get("architectures") if isinstance(config, dict) else None
    return any(isinstance(a, str) and a.endswith(("ForCausalLM", "LMHeadModel", "ForConditionalGeneration")) for a in architectures or [])


def history_full(count: int, limit: int) -> str | None:
    """Why a benchmark run must not be made now, or None (B1431). The app keeps the newest ``limit`` runs: with the
    history full, a run made here would push out the owner's oldest one, and deleting the run afterwards would not
    bring it back."""
    if count < limit:
        return None
    return (f"the saved benchmark history holds {count} of {limit} runs; a run here would push out the oldest "
            "(delete one under Benchmarks to run this check)")


def phase_21_benchmarks_conversion(cap: Any):
    import e2e_test_suite as suite  # scripts/ is on sys.path when the suite runs

    phase = suite.PhaseResult(phase=211, name="Benchmarks and Conversion to MLX")
    if not cap.backend_reachable:
        phase.status = "skip"
        phase.checks.append(suite.CheckResult("phase 211", "skip", reason="backend not reachable"))
        return phase
    http = suite._voice_http
    state: dict[str, Any] = {"runs": []}

    def _json(method: str, path: str, payload: dict | None = None, timeout: float = 120.0):
        body = json.dumps(payload).encode() if payload is not None else None
        code, raw = http(method, path, body=body, content_type="application/json" if body else None, timeout=timeout)
        try:
            return code, json.loads(raw.decode() or "null")
        except ValueError:
            return code, raw

    def _detail(body: Any) -> str:
        detail = body.get("detail") if isinstance(body, dict) else body
        if isinstance(detail, dict):
            detail = detail.get("message")
        return str(detail)

    def _library() -> list[dict[str, Any]]:
        if "library" not in state:
            code, body = _json("GET", "/api/workspace", timeout=60.0)
            state["workspace"] = body if code == 200 and isinstance(body, dict) else {}
            state["library"] = [
                item for item in state["workspace"].get("library") or []
                if item.get("modelType") == "text" and not item.get("broken")
            ]
        return state["library"]

    def _smallest(fmt: str) -> dict[str, Any] | None:
        rows = sorted((i for i in _library() if i.get("format") == fmt
                       and (fmt != "GGUF" or suite._holds_model_gguf(i.get("path") or ""))),
                      key=lambda i: float(i.get("sizeGb") or 0))
        return rows[0] if rows else None

    def _run(item: dict[str, Any], **extra: Any):
        payload = {
            "modelRef": item["name"], "modelName": item["name"], "source": "library",
            "backend": item.get("backend") or "auto", "path": item["path"],
            "contextTokens": 4096, "maxTokens": 96, **extra,
        }
        code, body = _json("POST", "/api/benchmarks/run", payload, timeout=1800.0)
        if code == 200 and isinstance(body, dict) and isinstance(body.get("result"), dict):
            state["runs"].append(body["result"]["id"])
        return code, body

    def _unload() -> None:
        _json("POST", "/api/models/unload", {})
        _json("POST", "/api/models/processes/stop-idle", {})

    # ---- Benchmarks -------------------------------------------------------------------------------

    def _bench_guards():
        code, _ = _json("POST", "/api/benchmarks/run", {"mode": "nonsense"})
        if code != 422:
            return "fail", f"unknown mode: expected 422, got {code}", {}
        code, _ = _json("POST", "/api/benchmarks/run", {"maxTokens": 1})
        if code != 422:
            return "fail", f"maxTokens 1: expected 422, got {code}", {}
        code, body = _json("POST", "/api/benchmarks/run", {
            "modelRef": "nobody/not-a-model-e2e", "path": "/nonexistent/e2e-model", "source": "library", "backend": "mlx",
        }, timeout=300.0)
        if code == 200:
            if isinstance(body, dict) and isinstance(body.get("result"), dict):
                state["runs"].append(body["result"]["id"])
            return "fail", "a model that is not on disk produced a benchmark result", {}
        if code != 400 or "Traceback" in _detail(body) or "not found at" not in _detail(body):
            return "fail", f"missing model: expected a 400 that names the path, got {code}: {_detail(body)[:160]}", {}
        return "pass", "", {"missingModel": _detail(body)[:120]}

    def _throughput(fmt: str, backend_ok: bool, why: str):
        def check():
            if not backend_ok:
                return "skip", why, {}
            item = _smallest(fmt)
            if item is None:
                return "skip", f"no local {fmt} text model", {}
            full = _no_room()
            if full:
                return "skip", full, {}
            code, body = _run(item, mode="throughput")
            if code != 200:
                return "fail", f"HTTP {code}: {_detail(body)[:200]}", {"model": item["name"]}
            result = body["result"]
            problems = []
            if not (result.get("tokS") or 0) > 0:
                problems.append(f"tokS {result.get('tokS')}")
            if not (result.get("completionTokens") or 0) > 0:
                problems.append("no completion tokens")
            if (body.get("benchmarks") or [{}])[0].get("id") != result["id"]:
                problems.append("run is not first in the history")
            if result.get("mode") != "throughput":
                problems.append(f"mode {result.get('mode')}")
            if "quality" in result:
                problems.append("the run carries a 'quality' figure nothing measured")
            state[f"speed_{fmt}"] = item
            detail = {"model": item["name"], "tokS": result.get("tokS"), "completionTokens": result.get("completionTokens"),
                      "loadSeconds": result.get("loadSeconds"), "engine": result.get("engineLabel")}
            return ("fail", ", ".join(problems), detail) if problems else ("pass", "", detail)
        return check

    def _dataset_skip(body: Any) -> str | None:
        text = _detail(body).lower()
        return "dataset could not be fetched (offline)" if any(marker in text for marker in _OFFLINE_MARKERS) else None

    def _perplexity():
        item = state.get("speed_MLX")
        if item is None:
            return "skip", "no MLX model was benchmarked", {}
        full = _no_room()
        if full:
            return "skip", full, {}
        code, body = _run(item, mode="perplexity", perplexityNumSamples=8, perplexitySeqLength=128)
        if code != 200:
            skip = _dataset_skip(body)
            return ("skip", skip, {}) if skip else ("fail", f"HTTP {code}: {_detail(body)[:200]}", {})
        result = body["result"]
        ppl = result.get("perplexity")
        if not isinstance(ppl, (int, float)) or not math.isfinite(ppl) or ppl <= 1:
            return "fail", f"perplexity {ppl}", {}
        if result.get("perplexityNumSamples") != 8:
            return "fail", f"samples {result.get('perplexityNumSamples')}", {}
        return "pass", "", {"perplexity": ppl, "stdError": result.get("perplexityStdError"),
                            "evalSeconds": result.get("evalSeconds")}

    def _task_accuracy():
        item = state.get("speed_MLX")
        if item is None:
            return "skip", "no MLX model was benchmarked", {}
        full = _no_room()
        if full:
            return "skip", full, {}
        code, body = _run(item, mode="task_accuracy", taskName="mmlu", taskLimit=10, taskNumShots=5)
        if code != 200:
            skip = _dataset_skip(body)
            return ("skip", skip, {}) if skip else ("fail", f"HTTP {code}: {_detail(body)[:200]}", {})
        result = body["result"]
        accuracy = result.get("taskAccuracy")
        if result.get("taskTotal") != 10 or not isinstance(accuracy, (int, float)) or not 0 <= accuracy <= 1:
            return "fail", f"total {result.get('taskTotal')}, accuracy {accuracy}", {}
        if result.get("taskScoringMethod") != "next_token":
            return "fail", f"scoring method {result.get('taskScoringMethod')!r}, expected 'next_token'", {}
        state["accuracy_ok"] = True
        return "pass", "", {"accuracy": accuracy, "correct": result.get("taskCorrect")}

    def _progress(path: str) -> dict[str, Any]:
        code, body = _json("GET", path, timeout=10.0)
        return (body or {}).get("progress") or {} if code == 200 and isinstance(body, dict) else {}

    def _history_ids() -> list[str]:
        code, body = _json("GET", "/api/workspace", timeout=60.0)
        return [run.get("id") for run in (body or {}).get("benchmarks") or []] if code == 200 else []

    def _no_room() -> str | None:
        from backend_service.helpers.persistence import MAX_BENCHMARK_RUNS

        return history_full(len(_history_ids()), MAX_BENCHMARK_RUNS)

    def _cancel_run(item: dict[str, Any], ready, **extra: Any):
        """Start a run, wait until ``ready(progress)`` is true, cancel it. Returns (answer, snapshots, told)."""
        answer: dict[str, Any] = {}

        def run() -> None:
            answer["code"], answer["body"] = _run(item, **extra)

        worker = threading.Thread(target=run, daemon=True)
        worker.start()
        snapshots: list[dict[str, Any]] = []
        told = False
        deadline = time.monotonic() + 600.0
        while time.monotonic() < deadline and worker.is_alive():
            snapshot = _progress("/api/benchmarks/progress")
            if snapshot.get("active"):
                snapshots.append(snapshot)
                if ready(snapshot):
                    code, body = _json("POST", "/api/benchmarks/cancel", {}, timeout=60.0)
                    told = code == 200 and bool((body or {}).get("cancelled"))
                    break
            time.sleep(0.1)
        worker.join(timeout=120.0)
        answer["returned"] = not worker.is_alive()
        return answer, snapshots, told

    def _bench_cancel():
        code, body = _json("POST", "/api/benchmarks/cancel", {})
        if code != 200 or body != {"cancelled": False}:
            return "fail", f"cancel with nothing running: HTTP {code} {body}", {}
        item = state.get("speed_MLX")
        if item is None or not state.get("accuracy_ok"):
            return "skip", "no accuracy run was made, so no real run to cancel (the idle answer was checked)", {}
        full = _no_room()  # the generation can finish before the cancel lands, and is then saved
        if full:
            return "skip", full, {}
        before = _history_ids()
        detail: dict[str, Any] = {}

        # 1. Between questions: the model that is already loaded stays loaded.
        answer, snapshots, told = _cancel_run(
            item, lambda p: p.get("phase") == "evaluating" and (p.get("step") or 0) >= 20,
            mode="task_accuracy", taskName="mmlu", taskLimit=2000, taskNumShots=5,
        )
        if not answer.get("returned"):
            return "fail", "the accuracy run did not return after the cancel", {}
        counted = [p for p in snapshots if p.get("phase") == "evaluating" and p.get("totalSteps") == 2000]
        if not counted or max(p.get("step") or 0 for p in counted) < 20:
            return "fail", f"no real progress was reported (phases seen: {sorted({p.get('phase') for p in snapshots})})", {}
        if "correct" not in (counted[-1].get("detail") or {}):
            return "fail", "progress carries no count of correct answers", {}
        body = answer.get("body") if isinstance(answer.get("body"), dict) else {}
        if not told or answer.get("code") != 200 or body.get("cancelled") is not True or body.get("result") is not None:
            return "fail", f"accuracy cancel: told={told}, HTTP {answer.get('code')}, {str(body)[:160]}", {}
        if body.get("modelUnloaded") is not False or not (body.get("runtime") or {}).get("loadedModel"):
            return "fail", "a model that was loaded before the run was unloaded by the cancel", {}
        detail["questionsDoneAtCancel"] = counted[-1].get("step")

        # 2. Mid-generation: the engine cannot be interrupted, so its process is ended and nothing stays loaded.
        answer, snapshots, told = _cancel_run(
            item, lambda p: p.get("phase") == "generating" and (p.get("elapsedSeconds") or 0) > 0,
            mode="throughput", maxTokens=8192,
            prompt="Count from 1 to 3000 in words, one number per line. Do not stop early and do not summarise.",
        )
        if not answer.get("returned"):
            return "fail", "the throughput run did not return after the cancel", {}
        body = answer.get("body") if isinstance(answer.get("body"), dict) else {}
        if told:
            if answer.get("code") != 200 or body.get("cancelled") is not True or body.get("result") is not None:
                return "fail", f"throughput cancel: HTTP {answer.get('code')}, {str(body)[:160]}", {}
            if body.get("modelUnloaded") is not True or (body.get("runtime") or {}).get("loadedModel"):
                return "fail", "the cancelled generation left its model loaded", {}
            detail["generationCancelled"] = True
        else:
            # The model answered before the cancel could land: a finished run, saved like any other.
            detail["generationCancelled"] = "finished first"
        if _progress("/api/benchmarks/progress").get("active"):
            return "fail", "the progress endpoint still reports a run after the cancel", {}
        after = [run_id for run_id in _history_ids() if run_id not in state["runs"]]
        if after != [run_id for run_id in before if run_id not in state["runs"]]:
            return "fail", "a cancelled run was saved to the history", {}
        return "pass", "", detail

    def _history():
        if not state["runs"]:
            return "skip", "no benchmark run was made", {}
        code, body = _json("GET", "/api/workspace", timeout=60.0)
        saved = [run.get("id") for run in (body or {}).get("benchmarks") or []] if code == 200 else []
        missing = [run_id for run_id in state["runs"] if run_id not in saved]
        if missing:
            return "fail", f"runs not in the saved history: {missing}", {}
        code, _ = _json("DELETE", "/api/benchmarks/bench-not-there-e2e")
        if code != 404:
            return "fail", f"delete of an unknown run: expected 404, got {code}", {}
        left = list(state["runs"])
        for run_id in list(state["runs"]):
            code, body = _json("DELETE", f"/api/benchmarks/{run_id}")
            if code == 200:
                state["runs"].remove(run_id)
                left = [run.get("id") for run in body.get("benchmarks") or []]
                if run_id in left:
                    return "fail", f"{run_id} still listed after its delete", {}
            else:
                return "fail", f"delete {run_id}: HTTP {code}", {}
        return "pass", "", {"deleted": len(saved) - len(left)}

    # ---- Conversion -------------------------------------------------------------------------------

    def _convert(payload: dict[str, Any], timeout: float = 120.0):
        return _json("POST", "/api/models/convert", payload, timeout=timeout)

    def _convert_guards():
        cases = (
            ("no source", {}, 400, "not a valid target"),
            ("dtype outside the list", {"modelRef": "org/model", "dtype": "floaty"}, 422, ""),
            ("9 bits", {"modelRef": "org/model", "qBits": 9}, 422, ""),
            ("missing local path", {"modelRef": "org/model", "path": "/nonexistent/e2e-source"}, 400, "Source path not found"),
            ("GGUF-only repo as the base", {"modelRef": "org/model-GGUF", "hfRepo": "org/model-GGUF"}, 400, "GGUF-only"),
        )
        _library()
        system = (state.get("workspace") or {}).get("system") or {}
        problems = []
        for name, payload, want, needle in cases:
            code, body = _convert(payload)
            if code == 400 and not system.get("converterAvailable") and want == 400:
                continue  # without the converter every 400 is the "unavailable" message
            if code != want or (needle and needle not in _detail(body)):
                problems.append(f"{name}: HTTP {code} {_detail(body)[:90]}")
        return ("fail", "; ".join(problems), {}) if problems else ("pass", "", {})

    def _convert_real():
        _library()
        system = (state.get("workspace") or {}).get("system") or {}
        if not system.get("converterAvailable"):
            return "skip", "MLX converter not available on this machine", {}
        candidates = sorted(
            (i for i in _library() if i.get("format") == "Transformers"
             and 0 < float(i.get("sizeGb") or 0) <= _MAX_CONVERT_SOURCE_GB and convertible_source(i)),
            key=lambda i: float(i.get("sizeGb") or 0),
        )
        if not candidates:
            return "skip", f"no local Transformers language model of {_MAX_CONVERT_SOURCE_GB:g} GB or less (test fixtures left out)", {}
        workdir = Path(tempfile.mkdtemp(prefix="chaosengine-e2e-convert-"))
        state["workdir"] = workdir
        tried = []
        for item in candidates[:4]:
            output = workdir / "converted-4bit-mlx"
            seen: list[dict[str, Any]] = []
            watching = threading.Event()

            def watch() -> None:
                while not watching.is_set():
                    snapshot = _progress("/api/models/convert/progress")
                    if snapshot.get("active"):
                        seen.append(snapshot)
                    time.sleep(0.2)

            watcher = threading.Thread(target=watch, daemon=True)
            watcher.start()
            started = time.monotonic()
            try:
                code, body = _convert({
                    "modelRef": item["name"], "path": item["path"], "hfRepo": item["name"], "outputPath": str(output),
                    "quantize": True, "qBits": 4, "qGroupSize": 64, "dtype": "float16", "measureQuality": True,
                }, timeout=3600.0)
            finally:
                watching.set()
                watcher.join(timeout=10.0)
            took = time.monotonic() - started
            if code != 200:
                tried.append(f"{item['name']}: {_detail(body)[:110]}")
                if "does not support architecture" in _detail(body):
                    continue  # this mlx-lm cannot convert it; try the next checkpoint
                return "fail", "; ".join(tried), {}
            conversion = body.get("conversion") or {}
            problems = []
            if not (output / "config.json").is_file():
                problems.append("no config.json in the output")
            if not list(output.glob("*.safetensors")):
                problems.append("no safetensors in the output")
            if "bits per weight" not in str(conversion.get("log")):
                problems.append("log does not name the bits per weight")
            if not (conversion.get("outputSizeGb") or 0) > 0:
                problems.append(f"outputSizeGb {conversion.get('outputSizeGb')}")
            if conversion.get("qBits") != 4:
                problems.append(f"qBits {conversion.get('qBits')}")
            # Measured values, and none of the KV-cache figures the result used to carry.
            if not (conversion.get("diskRatio") or 0) > 1:
                problems.append(f"diskRatio {conversion.get('diskRatio')}")
            if not 4 <= (conversion.get("bitsPerWeight") or 0) <= 5.5:
                problems.append(f"bitsPerWeight {conversion.get('bitsPerWeight')}")
            for stale in ("qualityPercent", "compressionRatio"):
                if stale in conversion:
                    problems.append(f"the result still carries '{stale}'")
            quality = conversion.get("quality") or {}
            if quality.get("status") == "measured":
                if not ((quality.get("sourcePerplexity") or 0) > 1 and (quality.get("convertedPerplexity") or 0) > 1):
                    problems.append(f"quality perplexities {quality.get('sourcePerplexity')} / {quality.get('convertedPerplexity')}")
            elif quality.get("status") != "skipped" or not quality.get("reason"):
                problems.append(f"quality {quality}")
            # Real progress: the endpoint named phases of this run while it ran, and counted bytes while it wrote.
            phases = [p.get("phase") for p in seen]
            if took > 3 and not set(phases) & {"preparing", "loading", "quantizing", "saving", "measuring"}:
                problems.append(f"no progress was reported during a {took:.0f} s run (phases seen: {sorted(set(phases))})")
            written = max(((p.get("detail") or {}).get("bytesWritten") or 0 for p in seen), default=0)
            if _progress("/api/models/convert/progress").get("active"):
                problems.append("the progress endpoint still reports a run after it finished")
            state["converted"] = {"path": str(output), "source": item}
            detail = {"source": item["name"], "sourceSizeGb": conversion.get("sourceSizeGb"),
                      "outputSizeGb": conversion.get("outputSizeGb"), "diskRatio": conversion.get("diskRatio"),
                      "bitsPerWeight": conversion.get("bitsPerWeight"), "quality": quality,
                      "phasesSeen": sorted(set(phases)), "bytesWrittenSeen": written}
            return ("fail", ", ".join(problems), detail) if problems else ("pass", "", detail)
        return "skip", "no local checkpoint has an architecture this mlx-lm converts: " + "; ".join(tried), {}

    def _convert_again():
        converted = state.get("converted")
        if not converted:
            return "skip", "nothing was converted", {}
        output = Path(converted["path"])
        before = sorted(p.name for p in output.iterdir())
        item = converted["source"]
        code, body = _convert({"modelRef": item["name"], "path": item["path"], "hfRepo": item["name"],
                               "outputPath": str(output), "quantize": True, "qBits": 4}, timeout=3600.0)
        if code != 400 or "already exists" not in _detail(body):
            return "fail", f"expected 400 'already exists', got {code}: {_detail(body)[:160]}", {}
        if not output.is_dir() or sorted(p.name for p in output.iterdir()) != before:
            return "fail", "the existing output folder was changed by the refused run", {}
        return "pass", "", {}

    def _convert_cancel():
        code, body = _json("POST", "/api/models/convert/cancel", {})
        if code != 200 or body != {"cancelled": False}:
            return "fail", f"cancel with nothing running: HTTP {code} {body}", {}
        converted = state.get("converted")
        if not converted:
            return "skip", "nothing was converted, so no real run to cancel (the idle answer was checked)", {}
        item = converted["source"]
        output = Path(converted["path"]).with_name("cancelled-4bit-mlx")
        answer: dict[str, Any] = {}

        def run() -> None:
            answer["code"], answer["body"] = _convert({
                "modelRef": item["name"], "path": item["path"], "hfRepo": item["name"], "outputPath": str(output),
                "quantize": True, "qBits": 4,
            }, timeout=3600.0)

        worker = threading.Thread(target=run, daemon=True)
        worker.start()
        deadline = time.monotonic() + 60.0
        told = False
        while time.monotonic() < deadline and worker.is_alive() and not told:
            code, body = _json("POST", "/api/models/convert/cancel", {})
            told = code == 200 and bool((body or {}).get("cancelled"))
            if not told:
                time.sleep(0.2)
        worker.join(timeout=120.0)
        if worker.is_alive():
            return "fail", "the convert request did not return after the cancel", {}
        if not told:
            return "fail", f"cancel never took hold; the run ended with HTTP {answer.get('code')}", {}
        if answer.get("code") != 400 or "Conversion cancelled" not in _detail(answer.get("body")):
            return "fail", f"expected 400 'Conversion cancelled', got {answer.get('code')}: {_detail(answer.get('body'))[:160]}", {}
        if output.exists():
            return "fail", "the cancelled run left its output folder behind", {}
        return "pass", "", {}

    def _converted_chats():
        converted = state.get("converted")
        if not converted:
            return "skip", "nothing was converted", {}
        return suite._load_unload_prompt("e2e-converted-4bit-mlx", path=converted["path"], backend="mlx",
                                         prompt="What is the capital of France? One short sentence.", max_tokens=64)

    try:
        for name, fn in (
            ("benchmark request guards", _bench_guards),
            ("throughput on the smallest MLX model", _throughput("MLX", cap.mlx_usable, "MLX not usable on this machine")),
            ("throughput on the smallest GGUF model", _throughput("GGUF", cap.gguf_available, "llama.cpp not available")),
            ("perplexity on WikiText-2", _perplexity),
            ("task accuracy on MMLU", _task_accuracy),
            ("benchmark cancelled mid-run with real progress, nothing saved", _bench_cancel),
            ("history saved, one run deleted, phase runs removed", _history),
            ("conversion request guards", _convert_guards),
            ("Transformers checkpoint converted to 4-bit MLX", _convert_real),
            ("existing output folder refused and untouched", _convert_again),
            ("conversion cancelled mid-run, nothing left behind", _convert_cancel),
            ("converted model loads and answers", _converted_chats),
        ):
            phase.checks.append(suite._check(name, fn))
    finally:
        _unload()
        for run_id in state["runs"]:
            _json("DELETE", f"/api/benchmarks/{run_id}")
        workdir = state.get("workdir")
        if workdir is not None:
            shutil.rmtree(workdir, ignore_errors=True)
    statuses = {c.status for c in phase.checks}
    phase.status = "fail" if "fail" in statuses else ("pass" if "pass" in statuses else "skip")
    return phase
