"""Phase 1 check: the MLX tool block reaches the model with the values a Studio call may take (B0437, FU-231).

The MLX path writes the tool schemas into the system prompt as text (``_format_tools_for_prompt``). The unit tests
check the text; this check loads a small MLX model on disk, sends the Studio tools as Chat offers them through
``/v1/chat/completions``, and compares the prompt tokens the model read with and without them against the block's
own token count from the model's tokenizer. Skips without a small MLX model; never downloads.
"""

from __future__ import annotations

import json
from typing import Any

_SMALL = ("Qwen3-0.6B", "Qwen2.5-0.5B")


def _studio_tools() -> list[dict[str, Any]]:
    from backend_service.tools.studio import STUDIO_TOOL_NAMES, _bridge, chat_schema

    by_name = {tool["name"]: tool for tool in _bridge()[0]}
    return [
        {"type": "function", "function": {"name": name, "description": by_name[name]["description"],
                                          "parameters": chat_schema(by_name[name])}}
        for name in STUDIO_TOOL_NAMES
    ]


def check(suite: Any, cap: Any) -> tuple[str, str, dict[str, Any]]:
    pick = None
    for prefix in _SMALL:
        pick = suite._pick_model_by_ref_prefix(cap.local_mlx_models, prefix)
        if pick:
            break
    if not pick:
        return "skip", "no small MLX model on disk (Qwen3-0.6B or Qwen2.5-0.5B)", {}
    ref, path = pick

    from backend_service.mlx_worker_request import _format_tools_for_prompt

    tools = _studio_tools()
    block = _format_tools_for_prompt(tools) or ""
    if "[one of:" not in block or " to " not in block:
        return "fail", "the tool block lists no allowed values or ranges", {"block": block[:400]}
    from transformers import AutoTokenizer

    block_tokens = len(AutoTokenizer.from_pretrained(path, local_files_only=True).encode(block))

    rc, _out, err = suite._cli("load", ref, "--path", path, "--backend", "mlx", "--context", "16384",
                               "--timeout", "600", timeout=660.0)
    if rc != 0:
        return "fail", f"load failed: {err[:200]}", {}
    try:
        def prompt_tokens(with_tools: bool) -> int | None:
            body: dict[str, Any] = {"model": ref, "max_tokens": 8, "temperature": 0,
                                    "messages": [{"role": "user", "content": "List the image models."}]}
            if with_tools:
                body["tools"] = tools
            rc, reply, _ = suite._cli_json("call", "POST", "/v1/chat/completions", "--body", json.dumps(body),
                                           "--timeout", "300", timeout=360.0)
            usage = reply.get("usage") if rc == 0 and isinstance(reply, dict) else None
            return int(usage["prompt_tokens"]) if isinstance(usage, dict) and usage.get("prompt_tokens") else None

        plain, with_tools = prompt_tokens(False), prompt_tokens(True)
    finally:
        suite._cli("unload", timeout=60.0)
    detail = {"model": ref, "blockTokens": block_tokens, "plain": plain, "withTools": with_tools}
    if plain is None or with_tools is None:
        return "fail", "no prompt token count in a reply", detail
    added = with_tools - plain
    # The block plus the template's own separator; a block cut short or left out reads far fewer.
    if not block_tokens * 0.95 <= added <= block_tokens + 64:
        return "fail", f"the prompt grew by {added} tokens with the tools, the block is {block_tokens}", detail
    return "pass", f"{len(tools)} tools, block {block_tokens} tokens read in full (+{added})", detail
