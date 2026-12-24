"""E2E phase 9: the agent bridge. ``suite`` is the suite module (helpers, result types, capability probe)."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


def run(cap: Any, suite: Any) -> Any:
    """Agent bridge: /mcp tools, the off answer, the stdio relay, and one real image job."""
    phase = suite.PhaseResult(phase=9, name="Agent bridge")
    if not cap.backend_reachable:
        phase.status = "skip"
        phase.checks.append(suite.CheckResult("phase 9", "skip", reason="backend not reachable"))
        return phase

    def _json_call(method: str, path: str, payload: dict[str, Any] | None = None, headers: dict[str, str] | None = None,
                   timeout: float = 90.0) -> tuple[int, Any]:
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        code, raw = suite._voice_http(method, path, body=body, content_type="application/json" if body else None, timeout=timeout)
        try:
            return code, json.loads(raw.decode("utf-8")) if raw.strip() else None
        except ValueError:
            return code, raw

    def _mcp(method: str, params: dict[str, Any] | None = None, timeout: float = 90.0) -> dict[str, Any]:
        message = {"jsonrpc": "2.0", "id": 1, "method": method, **({"params": params} if params is not None else {})}
        code, body = _json_call("POST", "/mcp", message, timeout=timeout)
        if code != 200 or not isinstance(body, dict):
            raise RuntimeError(f"/mcp {method} HTTP {code}: {str(body)[:160]}")
        return body

    def _tool(name: str, arguments: dict[str, Any] | None = None, timeout: float = 90.0) -> tuple[bool, Any]:
        result = _mcp("tools/call", {"name": name, "arguments": arguments or {}}, timeout)["result"]
        text = result["content"][0]["text"]
        try:
            return bool(result["isError"]), json.loads(text)
        except ValueError:
            return bool(result["isError"]), text

    code, access_before = _json_call("GET", "/api/agent/access")
    if code == 404:
        phase.status = "skip"
        phase.checks.append(suite.CheckResult("phase 9", "skip", reason="agent bridge not present in this build"))
        return phase
    was_enabled = bool(isinstance(access_before, dict) and access_before.get("enabled"))

    def _set_access(enabled: bool) -> None:
        _json_call("POST", "/api/agent/access", {"enabled": enabled})

    def _off_answer():
        _set_access(False)
        is_error, text = _tool("system_status")
        if not is_error or "Settings > Integrations > Agent access" not in str(text):
            return "fail", f"off state did not explain how to turn it on: {text!r}", {}
        return "pass", "", {}

    def _tools_list():
        _set_access(True)
        tools = {t["name"] for t in _mcp("tools/list")["result"]["tools"]}
        wanted = {"system_status", "recommend_models", "list_models", "list_voices", "generate_image",
                  "generate_video", "speak", "transcribe", "job_status", "wait_for_job", "cancel_job"}
        if wanted - tools:
            return "fail", f"tools missing: {sorted(wanted - tools)}", {}
        return "pass", "", {"tools": len(tools)}

    def _status_and_recommend():
        is_error, status = _tool("system_status")
        if is_error or "freeMemoryGb" not in status:
            return "fail", f"system_status: {status!r}", {}
        is_error, rec = _tool("recommend_models", {"kind": "video"})
        if is_error or "models" not in rec:
            return "fail", f"recommend_models: {rec!r}", {}
        return "pass", "", {"freeMemoryGb": status["freeMemoryGb"], "recommended": len(rec["models"])}

    def _relayed(*messages: dict[str, Any]) -> list[dict[str, Any]]:
        """What the stdio relay prints for these messages: every line of it must be one JSON message."""
        rc, out, err = suite._cli("mcp", stdin="".join(json.dumps(m) + "\n" for m in messages), timeout=90.0)
        if rc != 0:
            raise RuntimeError(f"stdio relay rc={rc}: {err[:160]}")
        return [json.loads(line) for line in out.splitlines()]

    def _waiting(rpc_id: int, job_id: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": rpc_id, "method": "tools/call", "params": {
            "name": "wait_for_job", "arguments": {"job_id": job_id, "timeout_seconds": 30}, "_meta": {"progressToken": "e2e"}}}

    def _relay_progress():
        # AA-02: with a progress token the app answers with an event stream, which ended the relay.
        replies = {r.get("id"): r for r in _relayed(_waiting(1, "job-that-is-not-there"), {"jsonrpc": "2.0", "id": 2, "method": "ping"})}
        if set(replies) != {1, 2} or not replies[1].get("result", {}).get("isError") or replies[2].get("result") != {}:
            return "fail", f"a wait with a progress token and a ping: {json.dumps(replies)[:200]}", {}
        if "progress" not in fetched:
            return "pass", "", {"progress": "not seen (no image job ran)"}
        if not fetched["progress"]:
            return "fail", "the wait for the image job passed on no progress notification", {}
        return "pass", "", {"progress": fetched["progress"]}

    def _session_route():
        # AA-01, AA-20: a visitor passed on by a web server on this computer gets no key and no details.
        def get(path: str, **headers: str) -> tuple[int, dict[str, Any]]:
            request = urllib.request.Request(f"http://{suite._HOST}:{suite._PORT}{path}", headers=headers)
            try:
                with urllib.request.urlopen(request, timeout=30.0) as answer:
                    return answer.status, json.loads(answer.read())
            except urllib.error.HTTPError as exc:
                return exc.code, json.loads(exc.read() or b"{}")

        code, body = get("/api/auth/session")
        if code != 200 or not body.get("apiToken"):
            return "fail", f"a program on this computer got no key: HTTP {code}", {}
        for header in ("X-Forwarded-For", "X-Real-IP", "Forwarded", "Via"):
            code, body = get("/api/auth/session", **{header: "203.0.113.7"})
            if code != 403 or "apiToken" in body:
                return "fail", f"a request with {header} was given the key: HTTP {code}", {}
        code, body = get("/api/health", **{"X-Forwarded-For": "203.0.113.7"})
        # With the key switched off in Settings every address is open, this one too.
        rc, settings, err = suite._cli_json("call", "GET", "/api/settings")
        if rc != 0 or not isinstance(settings, dict):
            return "fail", f"settings not read: {err[:160]}", {}
        key_needed = (settings.get("settings") or {}).get("requireApiAuth") is not False
        if code != 200 or (key_needed and set(body) != {"status", "appVersion"}):
            return "fail", f"the health check told a visitor more than that it runs: HTTP {code} {sorted(body)}", {}
        return "pass", "" if key_needed else "the key is switched off in Settings: the short health answer was not checked", {}

    def _relay():
        lines = "\n".join(json.dumps(m) for m in (
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        )) + "\n"
        rc, out, err = suite._cli("mcp", stdin=lines, timeout=60.0)
        replies = [json.loads(line) for line in out.splitlines() if line.strip()]
        if rc != 0 or len(replies) != 2 or len(replies[1].get("result", {}).get("tools", [])) < 18:
            return "fail", f"stdio relay rc={rc} out={out[:160]!r} err={err[:120]!r}", {}
        return "pass", "", {}

    def _agent_guide():
        # D-61: one guide, three ways in. Every real tool must be named in it, and the three copies must agree.
        code, raw = suite._voice_http("GET", "/api/agent/guide")
        if code != 200:
            return "fail", f"GET /api/agent/guide HTTP {code}", {}
        guide = raw.decode("utf-8")
        tools = [t["name"] for t in _mcp("tools/list")["result"]["tools"]]
        missing = [name for name in tools if f"`{name}`" not in guide]
        if missing:
            return "fail", f"the guide does not name these tools: {missing}", {}
        content = _mcp("resources/read", {"uri": "chaosengine://guide"})["result"]["contents"][0]
        if content.get("text") != guide:
            return "fail", "chaosengine://guide differs from /api/agent/guide", {}
        prompt = _mcp("prompts/get", {"name": "start_here"})["result"]["messages"][0]["content"]["text"]
        if "chaosengine://guide" not in prompt:
            return "fail", f"start_here does not point at the guide: {prompt[:120]!r}", {}
        if "chaosengine://guide" not in _mcp("initialize", {"protocolVersion": "2025-06-18"})["result"]["instructions"]:
            return "fail", "the initialize instructions do not point at the guide", {}
        return "pass", "", {"guideChars": len(guide), "tools": len(tools)}

    fetched: dict[str, Any] = {}

    def _image_job():
        is_error, models = _tool("list_models", {"kind": "image"})
        rows = [m for m in (models.get("models") if isinstance(models, dict) else None) or [] if m.get("fit") != "wont-fit"]
        if not rows:
            return "skip", "no image model installed (the suite never downloads one)", {}
        smallest = min(rows, key=lambda m: m.get("sizeGb") or 1e9)
        is_error, job = _tool("generate_image", {"prompt": "a red cube on a white table", "model": smallest["id"],
                                                 "width": 512, "height": 512, "seed": 1})
        if is_error:
            return "fail", f"generate_image refused: {job!r}", {}
        deadline = time.time() + 600
        replies = _relayed(_waiting(1, job["jobId"]))  # the first wait goes through the relay, with progress
        fetched["progress"] = sum(r.get("method") == "notifications/progress" for r in replies)
        while True:
            is_error, job = _tool("wait_for_job", {"job_id": job["jobId"], "timeout_seconds": 30}, timeout=60.0)
            if job.get("state") in ("done", "failed", "cancelled") or time.time() > deadline:
                break
        if job.get("state") != "done":
            return "fail", f"image job ended {job.get('state')}: {job.get('error')}", {}
        path = Path(str((job.get("output") or {}).get("path") or ""))
        if not path.is_file() or path.stat().st_size == 0:
            return "fail", f"job output path missing: {path}", {}
        if b"chaosengine" not in path.read_bytes():  # the tEXt chunk sits just before IEND
            return "fail", "PNG has no embedded generation settings", {}
        fetched["output"] = job.get("output") or {}
        return "pass", "", {"model": smallest["id"], "path": str(path), "notes": job.get("notes")}

    def _upload_and_fetch():
        # What an agent on another machine uses: send an image in, get an output back, nothing else readable.
        import hashlib
        import tempfile

        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            png = Path(tmp) / "in.png"
            Image.new("RGB", (64, 64), "blue").save(png)
            code, raw = suite._voice_http("POST", "/api/agent/uploads", body=png.read_bytes(), content_type="application/octet-stream")
        body = json.loads(raw.decode("utf-8")) if raw.strip() else {}
        if code != 200 or not str(body.get("handle", "")).startswith("upload:"):
            return "fail", f"upload: HTTP {code} {raw[:120]!r}", {}
        code, _ = suite._voice_http("POST", "/api/agent/uploads", body=b"not an image", content_type="application/octet-stream")
        if code != 400:
            return "fail", f"a non-image upload answered HTTP {code}, wanted 400", {}
        code, _ = suite._voice_http("GET", "/api/agent/files?path=%2Fetc%2Fhosts")
        if code != 404:
            return "fail", f"a path outside the output folders answered HTTP {code}, wanted 404", {}
        download = (fetched.get("output") or {}).get("download")
        if not download:
            return "pass", "", {"handle": body["handle"], "download": "skipped (no image job ran)"}
        code, data = suite._voice_http("GET", download["url"])
        if code != 200 or hashlib.sha256(data).hexdigest() != download["sha256"]:
            return "fail", f"fetching the job output: HTTP {code}, checksum mismatch or missing", {}
        return "pass", "", {"handle": body["handle"], "fetchedBytes": len(data)}

    def _input_refusals():
        # Cheap: the route refuses before any model loads. A wrong model must say why, not ignore the image.
        import tempfile

        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            png = Path(tmp) / "ref.png"
            Image.new("RGB", (64, 64), "red").save(png)
            cases = [
                ("/api/images/generate", {"modelId": "speridlabs/iris-3b-mflux", "prompt": "x",
                                          "referenceImagePaths": [str(png)]}, "cannot take a reference image"),
                ("/api/images/generate", {"modelId": "black-forest-labs/FLUX.1-dev-mflux", "prompt": "x",
                                          "referenceImagePaths": ["/no/such.png"]}, "not found"),
                ("/api/video/generate", {"modelId": "Lightricks/LTX-Video", "prompt": "x",
                                         "startImagePath": str(png)}, "LTX-2"),
            ]
            for path, payload, needle in cases:
                code, body = _json_call("POST", path, payload, timeout=30.0)
                detail = str((body or {}).get("detail") if isinstance(body, dict) else body)
                if code != 400 or needle not in detail:
                    return "fail", f"{payload['modelId']}: HTTP {code} {detail[:160]!r}, wanted 400 with {needle!r}", {}
        return "pass", "", {}

    try:
        for name, fn in [
            ("off answer explains how to turn it on", _off_answer),
            ("tools/list has the v1 tools", _tools_list),
            ("system_status and recommend_models", _status_and_recommend),
            ("stdio relay forwards to the app", _relay),
            ("agent guide: route, resource and start prompt", _agent_guide),
            ("the session route gives a visitor behind a web server no key", _session_route),
            ("image job to a file with embedded settings", _image_job),
            ("stdio relay passes progress on", _relay_progress),
            ("image and video input refuses the wrong model clearly", _input_refusals),
            ("upload a file and fetch an output over HTTP", _upload_and_fetch),
        ]:
            phase.checks.append(suite._check(name, fn))
    finally:
        _set_access(was_enabled)
    fails = [c for c in phase.checks if c.status == "fail"]
    phase.status = "fail" if fails else (
        "skip" if all(c.status == "skip" for c in phase.checks) else "pass"
    )
    return phase
