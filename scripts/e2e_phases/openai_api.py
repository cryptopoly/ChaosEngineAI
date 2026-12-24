"""Phase 1: what the usual clients of ``/v1/chat/completions`` send, answered by a real llama-server (AA-05 to AA-15)."""

from __future__ import annotations

import json
from typing import Any

from e2e_phases.rtx4090_pass import WEATHER_TOOL


def usual_requests(h: Any, cap: Any) -> tuple[str, str, dict[str, Any]]:
    """The smallest local GGUF loads on llama.cpp. JSON mode must answer with an object, a stream must end with the token
    counts, ``tool_choice`` must decide whether a tool is called, and a request that cannot be met must be a 400."""
    if not cap.gguf_available:
        return "skip", "llama-server not available", {}
    if not cap.local_gguf_files:
        return "skip", "no GGUF on disk", {}
    ref, path = cap.local_gguf_files[0]
    rc, loaded, err = h._cli_json("load", ref, "--path", path, "--backend", "gguf", "--cache-strategy", "native",
                                  "--context", "4096", "--timeout", "900", timeout=960.0)
    if rc != 0 or not isinstance(loaded, dict) or loaded.get("state") != "loaded":
        h._cli("unload", timeout=60.0)
        return "fail", f"load {ref}: rc={rc} {(err or str(loaded))[:200]}", {}
    ref = str((loaded.get("loadedModel") or {}).get("ref") or ref)

    def ask(text: str, **fields: Any) -> tuple[int, str]:
        body = {"model": ref.upper(), "max_completion_tokens": 256, "temperature": 0.0, "top_p": None, "stop": None,
                "messages": [{"role": "developer", "content": "Be brief."}, {"role": "user", "content": text}], **fields}
        code, raw = h._voice_http("POST", "/v1/chat/completions", body=json.dumps(body).encode("utf-8"),
                                  content_type="application/json", timeout=300.0)
        return code, raw.decode("utf-8", "replace")

    problems: list[str] = []
    try:
        def cut(reply: str) -> bool:
            return '"finish_reason":"length"' in reply  # a model that thinks for long: nothing to judge

        code, reply = ask("Give the colour of the sky as JSON.", response_format={"type": "json_object"})
        try:
            answer = json.loads(json.loads(reply)["choices"][0]["message"]["content"])
        except (ValueError, KeyError, TypeError):
            answer = None
        if not isinstance(answer, dict) and not cut(reply):
            problems.append(f"json_object: HTTP {code} {reply[:120]}")

        code, reply = ask("Say hello.", stream=True, stream_options={"include_usage": True})
        lines = [line[6:] for line in reply.splitlines() if line.startswith("data: ")]
        last = json.loads(lines[-2]) if code == 200 and len(lines) > 2 else {}
        if last.get("choices") != [] or not (last.get("usage") or {}).get("completion_tokens"):
            problems.append(f"include_usage: HTTP {code}, last chunk {str(last)[:120]}")

        for choice, called in (("none", False), ("required", True)):
            code, reply = ask("What is the weather in Paris?", tools=[WEATHER_TOOL], tool_choice=choice)
            if code != 200 or ('"tool_calls":[' in reply) is not called and not cut(reply):
                problems.append(f"tool_choice {choice}: HTTP {code} {reply[:120]}")

        web_picture = [{"role": "user", "content": [
            {"type": "text", "text": "What is this?"},
            {"type": "image_url", "image_url": {"url": "https://example.com/picture.png"}}]}]
        schema = {"type": "json_schema", "json_schema": {"name": "a", "schema": {"type": "object"}}}
        for what, fields in (("a web address as picture", {"messages": web_picture}),
                             ("tools with a schema", {"tools": [WEATHER_TOOL], "response_format": schema})):
            code, reply = ask("Hello", **fields)
            if code != 400 or not json.loads(reply).get("detail"):
                problems.append(f"{what}: HTTP {code} instead of 400")
    finally:
        h._cli("unload", timeout=60.0)
    return ("fail", "; ".join(problems)[:300], {"problems": problems}) if problems else ("pass", "", {"model": ref})
