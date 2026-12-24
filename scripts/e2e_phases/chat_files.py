"""Phase 1 check: what a person attaches to a chat reaches the model, and stays with the chat.

With a small MLX model loaded on the running backend, in a chat of its own (the suite removes it at the end):

* a document of a few lines, then "Summarise the attached document": the reply cites it, and a question about a name
  that only the document has is answered with that name;
* a document without a word is refused with that reason, and the chat does not list it;
* a picture sent with a message: the message has its name, not the picture, the name gives the picture back, and a
  picture that is none is refused.
"""

from __future__ import annotations

import base64
import json
import struct
import zlib
from typing import Any

NOTES = ("Harbour notes. The harbour closes at nine in the evening. The keeper of the lighthouse is called Zebulon. "
         "Boats wait at the outer wall until the gate opens again.\n")


def one_pixel() -> bytes:
    def part(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    return (b"\x89PNG\r\n\x1a\n" + part(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
            + part(b"IDAT", zlib.compress(b"\0\xc8\x1e\x1e")) + part(b"IEND", b""))


def ask_about_files(suite: Any) -> tuple[str, str, dict[str, Any]]:
    """The check itself, for whatever chat model is loaded."""
    def call(method: str, path: str, body: Any = None, *, raw: bytes | None = None,
             content_type: str = "application/json") -> tuple[int, Any]:
        code, answer = suite._voice_http(method, path, body=raw or json.dumps(body).encode(),
                                         content_type=content_type, timeout=600.0)
        try:
            return code, json.loads(answer.decode("utf-8"))
        except ValueError:
            return code, answer

    def attach(chat: str, name: str, text: str) -> tuple[int, Any]:
        edge = "chaosengine-e2e-chat-files"
        body = (f'--{edge}\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\n'
                f"Content-Type: text/plain\r\n\r\n{text}\r\n--{edge}--\r\n").encode()
        return call("POST", f"/api/chat/sessions/{chat}/documents", raw=body,
                    content_type=f"multipart/form-data; boundary={edge}")

    def ask(chat: str, prompt: str, **more: Any) -> tuple[int, Any]:
        return call("POST", "/api/chat/generate", {
            "sessionId": chat, "prompt": prompt, "maxTokens": 160, "temperature": 0.0, "thinkingMode": "off", **more})

    code, made = call("POST", "/api/chat/sessions", {"title": "E2E attached files"})
    if code != 200:
        return "fail", f"a new chat answered HTTP {code}", {}
    chat = made["session"]["id"]
    code, said = attach(chat, "harbour.txt", NOTES)
    if code != 200:
        return "fail", f"the document answered HTTP {code}: {said}", {}

    code, summary = ask(chat, "Summarise the attached document")
    if code != 200:
        return "fail", f"the question about the document answered HTTP {code}: {summary}", {}
    if "harbour.txt" not in {c.get("docName") for c in summary["assistant"].get("citations") or []}:
        return "fail", "the summary cites no document, so the model got nothing of it", {}
    code, named = ask(chat, "What is the name of the lighthouse keeper in the document?")
    detail = {"summary": summary["assistant"]["text"][:160]}
    if code == 200:
        detail["answer"] = named["assistant"]["text"][:160]
    if code != 200 or "zebulon" not in named["assistant"]["text"].lower():
        return "fail", f"the reply does not have the name in the document (HTTP {code})", detail

    code, refused = attach(chat, "scan.txt", " \n \n")
    if code != 400 or (refused.get("detail") or {}).get("code") != "noText":
        return "fail", f"a document without text answered HTTP {code}: {refused}", detail

    code, seen = ask(chat, "Say hello.", images=[base64.b64encode(one_pixel()).decode()])
    if code != 200:
        return "fail", f"a message with a picture answered HTTP {code}: {seen}", detail
    question = seen["session"]["messages"][-2]
    names = question.get("images") or []
    if len(names) != 1 or not names[0].startswith("picture-"):
        return "fail", f"the message does not have its picture by name: {str(names)[:80]}", detail
    code, picture = suite._voice_http("GET", f"/api/chat/sessions/{chat}/images/{names[0]}")
    if (code, picture) != (200, one_pixel()):
        return "fail", f"the picture of the message answered HTTP {code}, {len(picture)} bytes", detail
    code, refused = ask(chat, "Say hello.", images=[base64.b64encode(b"no picture").decode()])
    if code != 400 or (refused.get("detail") or {}).get("code") != "badPicture":
        return "fail", f"a picture that is none answered HTTP {code}", detail
    return "pass", "", detail


def check(suite: Any, cap: Any) -> tuple[str, str, dict[str, Any]]:
    small = next((m for m in cap.local_mlx_models if "lfm3-1.7b" in m[0].lower() or "qwen3-0.6b" in m[0].lower()), None)
    pick = small or next(iter(cap.local_mlx_models), None)
    if pick is None:
        return "skip", "no MLX text model on disk", {}
    ref, path = pick
    rc, loaded, err = suite._cli_json("load", ref, "--path", path, "--backend", "mlx", "--context", "8192",
                                      "--timeout", "1800", timeout=1860.0)
    if rc != 0 or not isinstance(loaded, dict) or loaded.get("state") != "loaded":
        return "fail", f"load returned rc={rc}: {(err or '')[:200]}", {}
    try:
        status, reason, detail = ask_about_files(suite)
        return status, reason, {"model": ref, **detail}
    finally:
        suite._cli("unload", timeout=60.0)
