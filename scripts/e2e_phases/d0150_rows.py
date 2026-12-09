"""E2E checks for the rows added on 2026-11-30 (D0150): Ternary Bonsai 2.5 27B (chat, phases 0 and 1) and Fluid Speech
Pro (speech-to-text on the NVIDIA GPU, phase 8).

The catalogue check asserts the pinned file. Each live check runs only when the row's weights are on this machine and
skips with the reason otherwise: nothing here downloads. ``h`` is the suite module; each function returns
``(status, reason, detail)`` for the suite's ``_check``.
"""

from __future__ import annotations

import base64
import json
import struct
import zlib
from typing import Any

BONSAI_REPO = "prism-ml/Ternary-Bonsai-2.5-27B-GGUF"
BONSAI_FILE = "Ternary-Bonsai-2.5-27B-Q2_0.gguf"
FLUID_REPO = "FluidVoice-Labs/fluid-speech-pro"

WEATHER_TOOL = {"type": "function", "function": {
    "name": "get_weather", "description": "Current weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}


def _call(h: Any, method: str, path: str, payload: Any = None, timeout: float = 60.0) -> tuple[int, Any]:
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    code, data = h._voice_http(method, path, body=body, content_type="application/json" if body else None, timeout=timeout)
    try:
        return code, json.loads(data.decode("utf-8")) if data.strip() else None
    except (ValueError, UnicodeDecodeError):
        return code, data.decode("utf-8", "replace")


def catalog_rows(h: Any) -> tuple[str, str, dict[str, Any]]:
    """Bonsai 2.5 is listed once, pinned to its Q2_0 file (never the PQ / PTQ ones, which need the author's fork)."""
    code, workspace = _call(h, "GET", "/api/workspace", timeout=30.0)
    if code != 200 or not isinstance(workspace, dict):
        return "fail", f"/api/workspace HTTP {code}", {}
    bonsai = [v for f in workspace.get("featuredModels") or [] for v in f.get("variants") or []
              if v.get("repo") == BONSAI_REPO]
    if [v.get("ggufFile") for v in bonsai] != [BONSAI_FILE]:
        return "fail", f"{BONSAI_REPO}: expected one row pinning {BONSAI_FILE}, got {[v.get('ggufFile') for v in bonsai]}", {}
    if "vision" not in (bonsai[0].get("capabilities") or []):
        return "fail", "Bonsai 2.5 row lacks the vision tag", {}
    return "pass", "", {"bonsai": BONSAI_FILE}


def _red_square_png(side: int = 256) -> bytes:
    """A white picture with a red square in the middle, with the standard library only."""
    quarter = side // 4
    rows = []
    for y in range(side):
        inside = quarter <= y < side - quarter
        row = b"".join(b"\xdc\x14\x14" if inside and quarter <= x < side - quarter else b"\xff\xff\xff"
                       for x in range(side))
        rows.append(b"\x00" + row)

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">IIBBBBB", side, side, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(b"".join(rows))) + chunk(b"IEND", b"")


def _stream_events(raw: bytes) -> list[dict[str, Any]]:
    events = []
    for line in raw.decode("utf-8", "replace").splitlines():
        if line.startswith("data:"):
            try:
                events.append(json.loads(line[5:].strip()))
            except ValueError:
                continue
    return [e for e in events if isinstance(e, dict)]


def bonsai_chat(h: Any) -> tuple[str, str, dict[str, Any]]:
    """Bonsai 2.5 on llama.cpp: a right answer with the thinking kept apart, a tool call and a picture read. The card
    warns that an old llama.cpp answers with garbage without an error, so the replies themselves are checked."""
    code, workspace = _call(h, "GET", "/api/workspace", timeout=30.0)
    if code != 200 or not isinstance(workspace, dict):
        return "fail", f"/api/workspace HTTP {code}", {}
    entry = next((m for m in workspace.get("library") or [] if m.get("name") == BONSAI_REPO), None)
    if entry is None:
        return "skip", f"{BONSAI_REPO} not downloaded", {}
    code, loaded = _call(h, "POST", "/api/models/load", {
        "modelRef": BONSAI_REPO, "canonicalRepo": BONSAI_REPO, "path": entry["path"], "backend": "llama.cpp",
        "contextTokens": 8192, "source": "library", "vision": True}, timeout=900.0)
    if code != 200:
        text = json.dumps(loaded)
        if h._is_memory_refusal(text) or "out of memory" in text.lower() or "llama-server" in text.lower():
            return "skip", f"could not load here: {text[:200]}", {}
        return "fail", f"load HTTP {code}: {text[:240]}", {}
    try:
        def ask(prompt: str, **extra: Any) -> tuple[str, str] | str:
            body = {"prompt": prompt, "modelRef": BONSAI_REPO, "path": entry["path"], "backend": "llama.cpp",
                    "maxTokens": 2048, "temperature": 0.2, "seed": 7, "thinkingMode": "auto", **extra}
            status, raw = h._voice_http("POST", "/api/chat/generate/stream", body=json.dumps(body).encode("utf-8"),
                                        content_type="application/json", timeout=600.0)
            if status != 200:
                return f"HTTP {status}: {raw[:160]!r}"
            events = _stream_events(raw)
            return ("".join(str(e.get("token") or "") for e in events),
                    "".join(str(e.get("reasoning") or "") for e in events))

        math = ask("What is 17 * 23? Answer with the number.")
        if isinstance(math, str):
            return "fail", math, {}
        if "391" not in math[0] or not math[1] or "think>" in math[0]:
            return "fail", f"answer {math[0][:120]!r}, {len(math[1])} reasoning characters", {}
        picture = ask("What colour is the square in this picture? One word.",
                      images=[base64.b64encode(_red_square_png()).decode("ascii")])
        if isinstance(picture, str):
            return "fail", f"picture: {picture}", {}
        if "red" not in picture[0].lower():
            return "fail", f"the picture answer does not say red: {picture[0][:160]!r}", {}
        code, reply = _call(h, "POST", "/v1/chat/completions", {
            "model": BONSAI_REPO, "max_tokens": 1024, "temperature": 0.0, "tools": [WEATHER_TOOL],
            "messages": [{"role": "user", "content": "What is the weather in Paris right now? Use the get_weather tool."}],
        }, timeout=600.0)
        choice = (reply.get("choices") or [{}])[0] if isinstance(reply, dict) else {}
        calls = (choice.get("message") or {}).get("tool_calls") or []
        if code != 200 or not calls or calls[0]["function"]["name"] != "get_weather" \
                or "paris" not in calls[0]["function"]["arguments"].lower():
            return "fail", f"tool call HTTP {code}: {json.dumps(choice)[:240]}", {}
        return "pass", "", {"answer": math[0][:60], "picture": picture[0][:60]}
    finally:
        _call(h, "POST", "/api/models/unload", {}, timeout=60.0)


def fluid_dictation(h: Any, wav: bytes | None) -> tuple[str, str, dict[str, Any]]:
    """Fluid Speech Pro transcribes with its own word times through the speech-to-text GPU add-on."""
    code, runtime = _call(h, "GET", "/api/voice/runtime", timeout=30.0)
    if code != 200 or not isinstance(runtime, dict):
        return "fail", f"voice runtime HTTP {code}", {}
    row = next((m for m in runtime.get("sttModels") or [] if m.get("key") == "fluid-speech-pro"), None)
    if row is None:
        return "skip", "GPU dictation rows not offered here (no speech-to-text GPU add-on)", {}
    if row.get("id") != FLUID_REPO or row.get("licence") != "CC-BY-4.0" or row.get("needsAligner"):
        return "fail", f"unexpected row: {row.get('id')} {row.get('licence')} needsAligner={row.get('needsAligner')}", {}
    if not row.get("installed") or row.get("gpuFacts"):
        return "skip", "Fluid Speech Pro not downloaded or the GPU cannot run it", {}
    if wav is None:
        return "skip", "no Kokoro clip to transcribe", {}
    boundary = "----chaosengine-e2e-fluid"
    parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="audio"; filename="clip.wav"\r\n'
             "Content-Type: audio/wav\r\n\r\n".encode("utf-8"), wav]
    for name, value in (("model", FLUID_REPO), ("words", "true")):
        parts.append(f'\r\n--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}'.encode("utf-8"))
    parts.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
    code, data = h._voice_http("POST", "/api/voice/transcribe", body=b"".join(parts),
                               content_type=f"multipart/form-data; boundary={boundary}", timeout=600.0)
    if code != 200:
        return "fail", f"transcribe HTTP {code}: {data[:200]!r}", {}
    reply = json.loads(data.decode("utf-8"))
    words = [w for s in reply.get("segments", []) for w in s.get("words", [])]
    starts = [w["start"] for w in words]
    if reply.get("model") != FLUID_REPO or "voice" not in str(reply.get("text") or "").lower() or not words \
            or starts != sorted(starts):
        return "fail", f"answered {reply.get('model')!r}: {str(reply.get('text'))[:80]!r}, {len(words)} words", {}
    return "pass", "", {"transcript": str(reply.get("text"))[:60], "words": len(words)}
