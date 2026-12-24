"""Module-level helpers for ``ChaosEngineState``.

Pure functions + small constants that don't depend on ``self``. Kept as a
sibling module so the parent ``__init__`` can stay focused on the class
itself; the package ``__init__`` re-exports each helper so the historical
``backend_service.state._<name>`` import paths keep working.

Extracted from ``state/__init__.py`` as part of the v0.8.0 refactor.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from fastapi import HTTPException


_CATALOG_REF_ALIASES = {
    # The non-it MLX Gemma variant lacks a chat template and is a poor default
    # for the chat picker. Resolve old saved refs to the instruct checkpoint.
    "mlx-community/gemma-4-26b-a4b-5bit": "mlx-community/gemma-4-26b-a4b-it-5bit",
    # Names that carried the card size until v0.10.0: a saved choice or a program may still ask by them.
    "Ternary Bonsai 2 27B GGUF (Q2_0, 24 GB card)": "prism-ml/Ternary-Bonsai-2-27B-gguf",
    "Ternary Bonsai 2.5 27B GGUF (Q2_0, 24 GB card)": "prism-ml/Ternary-Bonsai-2.5-27B-GGUF",
    "Qwen3.6 35B A3B GGUF (ggml-org Q4_K_M, 24 GB card)": "ggml-org/Qwen3.6-35B-A3B-GGUF",
    "Qwen3.6 35B A3B MTP GGUF (UD-IQ4_XS, 24 GB card)": "unsloth/Qwen3.6-35B-A3B-MTP-GGUF",
    "Nemotron 3.5 Lightning GGUF Q4_0 (24 GB card)": "bartowski/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF",
}


def _compose_chat_system_prompt(system_prompt: str | None, thinking_mode: str | None = None) -> str:
    return (system_prompt or "").strip()


def _build_sampler_overrides(request: Any) -> dict[str, Any]:
    """Phase 2.2: collect the request's sampler overrides into a flat dict
    keyed using the llama-server `/v1/chat/completions` field names.

    The dict contains only fields the user actually set — `None` defaults
    are skipped so the backend's defaults stay in force when the UI sends
    no override. Both engines treat unknown keys as no-ops, so the output
    is forward-compatible across llama-server / mlx-lm versions.
    """
    overrides: dict[str, Any] = {}

    def _put(dst: str, value: Any) -> None:
        if value is not None:
            overrides[dst] = value

    _put("top_p", getattr(request, "topP", None))
    _put("top_k", getattr(request, "topK", None))
    _put("min_p", getattr(request, "minP", None))
    _put("repeat_penalty", getattr(request, "repeatPenalty", None))
    _put("seed", getattr(request, "seed", None))
    mirostat_mode = getattr(request, "mirostatMode", None)
    if mirostat_mode is not None:
        overrides["mirostat"] = mirostat_mode
    _put("mirostat_tau", getattr(request, "mirostatTau", None))
    _put("mirostat_eta", getattr(request, "mirostatEta", None))
    # Modern samplers (tier 2): XTC (both engines) + DRY (llama only).
    # Engine-side key names; llama-server forwards them via
    # _LLAMA_SAMPLER_KEYS, mlx-lm reads xtc_* in _build_mlx_sampler.
    _put("xtc_probability", getattr(request, "xtcProbability", None))
    _put("xtc_threshold", getattr(request, "xtcThreshold", None))
    _put("dry_multiplier", getattr(request, "dryMultiplier", None))
    _put("dry_base", getattr(request, "dryBase", None))
    _put("dry_allowed_length", getattr(request, "dryAllowedLength", None))
    # Phase 3.3: when the user enables logprobs on a request the
    # frontend sends a top-k count; map it onto llama-server's
    # `logprobs` + `top_logprobs` parameters so the response delta
    # carries the per-token info.
    logprobs = getattr(request, "logprobs", None)
    if logprobs is not None and logprobs > 0:
        overrides["logprobs"] = True
        overrides["top_logprobs"] = int(logprobs)
    return overrides


_DIGITS = b"0123456789"
_NOT_ASCII = bytes(range(128, 256))


def _estimate_tokens(text: str) -> int:
    """Cheap token estimate (no tokenizer here), on the safe side: a chat that goes over its context is refused.

    An ASCII character counts a third, a digit 1 and a third (many tokenizers give every digit a token, and the spaces
    and commas between numbers one each), any other character half for each byte UTF-8 needs beyond the first: a
    Cyrillic letter 1/2, a Chinese or Thai one 1. Against the most tokens that one of six current tokenizers makes of
    it, that is 1.0 to 1.7 times for English, German, code, Chinese, Japanese, Thai, Arabic and Russian, 0.8 to 1.2 for
    JSON, tables, numbers, Hindi and Polish. It is too low for base64 (2/3), for emoji alone, long runs of random
    letters or signs, Greek, Hebrew and Georgian (about half), and for Armenian and Lao (a third): see
    ``SentThread.cut``.
    """
    data = text.encode("utf-8", "surrogatepass")
    digits = len(data) - len(data.translate(None, _DIGITS))
    return len(data.translate(None, _NOT_ASCII)) // 3 + digits + (len(data) - len(text)) // 2 + 1


# What a chat template puts around each message: its role and where it begins and ends.
_MESSAGE_TOKENS = 5
# A picture of an earlier message, which goes along as a copy of at most 1,024 pixels a side (``chat_pictures``): a few
# hundred in most vision models, about as many as this in those that count by its size.
_PICTURE_TOKENS = 1024
# Less than this of a reply says nothing.
_MIN_PART_TOKENS = 40


def _history_token_budget(
    *,
    context_tokens: int,
    max_tokens: int,
    system_prompt: str | None,
    prompt: str | None,
    tool_tokens: int = 0,
) -> int:
    """Token budget left for *prior* history after reserving room for the
    system prompt, the current user prompt, the generation, the tool block
    (``tool_tokens``, see ``tool_block_tokens``) and chat-template overhead.
    The reply gets at most half of what the prompts leave (the engines shorten
    a reply to the room there is). At least 1, and never more than fits.
    """
    context = int(context_tokens or 0)
    room = context - (
        _estimate_tokens(system_prompt or "")
        + _estimate_tokens(prompt or "")
        + int(tool_tokens or 0)
        + min(512, context // 4)  # chat-template overhead headroom
    )
    return max(1, room - min(int(max_tokens or 0), room // 2))


def tool_block_tokens(registry: Any, available: list[str] | None) -> int:
    """Estimated tokens of the tools a turn offers (``registry``, else the default one; ``available`` as the agent
    loop filters it). The 20 Studio tools are about 15,800 characters, far more than the 512 the budget kept for
    the template (B0231), so a long chat overflowed the context on a tool turn."""
    from backend_service.tools import registry as default_registry  # noqa: PLC0415

    reg = registry or default_registry
    schemas = [t.openai_schema() for t in reg.list_tools() if available is None or t.name in available]
    return _estimate_tokens(json.dumps(schemas)) if schemas else 0


def _with_refusal_notes(text: str, tool_calls: Any) -> str:
    """Chat's studio calls refused before they ran (the pre-check's reason, e.g. a ``what`` the tool does not
    take) stay in the history as one line each, so the next turn knows why nothing was made. The history keeps
    no other tool results. A refusal the model fixed later in the same turn (the same tool ran) is left out."""
    calls = [c for c in tool_calls if isinstance(c, dict)] if isinstance(tool_calls, list) else []

    def refusal(call: dict[str, Any]) -> str | None:
        data = call.get("data")
        if call.get("renderAs") == "studio" and isinstance(data, dict) and isinstance(data.get("error"), str):
            return data["error"]
        return None

    notes = []
    for index, call in enumerate(calls):
        reason = refusal(call)
        if reason is None:
            continue
        if any(later.get("name") == call.get("name") and refusal(later) is None for later in calls[index + 1:]):
            continue
        notes.append(f"[{call.get('name') or 'tool'} was not run: {reason}]")
    if not notes:
        return text
    return "\n\n".join([text, *notes]) if text else "\n".join(notes)


def _owner_only(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The thread as a stuck or resumed Keep going run shows it to the model: what the user wrote (with the reply each
    message answers), without the app's nudges and the model's replies to them. A model that gave the same wrong
    reply three times copied it a fourth time from its history, whatever the nudge said (2026-12-14). Nothing is
    removed from the thread on screen."""
    out: list[dict[str, Any]] = []
    for index, message in enumerate(messages):
        text = str(message.get("text") or "").strip()
        if message.get("role") != "user" or message.get("keepGoing") or not text:
            continue
        before = messages[index - 1] if index else {}
        if out and before.get("role") == "assistant" and str(before.get("text") or "").strip():
            out.append({"role": "assistant", "text": str(before["text"])})
        if out and out[-1]["role"] == "user":
            out[-1]["text"] += f"\n\n{text}"
        else:
            out.append({"role": "user", "text": text})
    return [*out, {"role": "assistant", "text": "I will carry on from the project as it is now."}] if out else []


def _shortened(text: str, tokens: int) -> str:
    """The start and the end of ``text``, about as much as ``tokens`` hold."""
    half = len(text) // 2
    while half and _estimate_tokens(text[:half]) + _estimate_tokens(text[-half:]) > tokens:
        half = half * 3 // 4
    return f"{text[:half]}\n[…]\n{text[-half:]}" if half else "[…]"


def _build_history_with_reasoning(
    messages: list[dict[str, Any]],
    *,
    preserve_reasoning: bool,
    token_budget: int | None = None,
    reply_tokens: int = 0,
) -> list[dict[str, Any]]:
    """Project a session's stored messages into the history list passed to the
    inference layer.

    When `preserve_reasoning` is true and an assistant message has a
    `reasoning` field captured by ThinkingTokenFilter on a previous turn,
    the reasoning is re-emitted inside `<think>...</think>` tags ahead of
    the visible answer. (Upstream chat templates for Qwen3 / DeepSeek-R1
    actually strip prior reasoning, so the live chat path now passes
    `preserve_reasoning=False`; the option is kept for callers that want it.)
    Falsy / missing reasoning is skipped, so this is safe to call
    unconditionally.

    When `token_budget` is set, a sliding window keeps every system message
    plus the NEWEST conversation turns that fit the budget (estimated, no
    tokenizer), dropping the oldest. This bounds prompt growth across a long
    chat, which an engine refuses once it is longer than the context. A user
    message that another one follows (it got no answer) is left out when it
    would not fit even with the room of the reply (`reply_tokens`), and the
    turns before it stay. The newest reply, and the oldest message kept of the
    user, are shortened instead: the model knows what it said last, and the
    window begins with the user, as many chat templates ask. ``None`` disables
    windowing. The ``pictures`` of a message go along as its ``images`` while
    they fit.
    """
    history: list[dict[str, Any]] = []
    for message in messages:
        role = message.get("role")
        text = str(message.get("text") or "")
        if (
            preserve_reasoning
            and role == "assistant"
            and message.get("reasoning")
        ):
            reasoning_str = str(message["reasoning"]).strip()
            if reasoning_str:
                text = f"<think>\n{reasoning_str}\n</think>\n\n{text}"
        if role == "assistant":
            text = _with_refusal_notes(text, message.get("toolCalls"))
        history.append({"role": role, "text": text,
                        **({"images": message["pictures"]} if message.get("pictures") else {})})

    if token_budget is None or token_budget <= 0:
        return history

    # System messages are always kept; window the conversation tail.
    system_msgs = [m for m in history if m["role"] == "system"]
    convo = [m for m in history if m["role"] != "system"]
    left = token_budget - sum(_estimate_tokens(m["text"]) + _MESSAGE_TOKENS for m in system_msgs)
    kept_tail: list[dict[str, Any]] = []
    has_reply = False
    after: dict[str, Any] = {"role": "user"}
    for message in reversed(convo):
        unanswered = message["role"] == after["role"] == "user"
        again = unanswered and message["text"] == after.get("text")  # the same message sent again counts once
        after = message
        cost = _estimate_tokens(message["text"]) + _MESSAGE_TOKENS
        if message.get("images"):
            with_pictures = cost + _PICTURE_TOKENS * len(message["images"])
            if with_pictures <= left:
                cost = with_pictures
            else:  # the words of the message may still fit
                message = {key: value for key, value in message.items() if key != "images"}
        fits = cost <= left
        if again or (unanswered and not fits and (cost > left + reply_tokens or left < _MIN_PART_TOKENS)):
            continue
        if not fits:
            if message["role"] != "user" and (has_reply or left < _MIN_PART_TOKENS):
                break
            message = {**message, "text": _shortened(message["text"], left - _MESSAGE_TOKENS)}
            cost = _estimate_tokens(message["text"]) + _MESSAGE_TOKENS
        left -= cost
        kept_tail.append(message)
        if not fits and message["role"] == "user":
            break
        has_reply = has_reply or message["role"] != "user"
    kept_tail.reverse()
    return system_msgs + kept_tail


_TITLE_LEADING_PATTERNS = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"^(?:please\s+)+",
        r"^(?:can|could|would|will)\s+you\s+",
        r"^(?:can|could|would|will)\s+we\s+",
        r"^i\s+(?:need|want|would\s+like)\s+(?:you\s+to\s+)?",
        r"^help\s+me\s+",
        r"^make\s+it\s+so\s+that\s+",
        r"^tell\s+me\s+(?:about\s+)?(?:the\s+)?",
        r"^show\s+me\s+(?:how\s+to\s+)?",
        r"^give\s+me\s+",
    )
]


def _legacy_title_from_prompt(prompt: str | None) -> str:
    words = str(prompt or "").strip().split()
    return " ".join(words[:4]) or "New chat"


def _clean_prompt_for_title(prompt: str | None) -> str:
    text = str(prompt or "")
    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"^[\s#>*\-\d.)]+", "", text.strip())
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return ""

    first_sentence = re.split(r"(?<=[.!?])\s+", text, maxsplit=1)[0]
    candidate = first_sentence.strip(" \t\n\r\"'`*_~:;,.!?()[]{}")
    for _ in range(4):
        previous = candidate
        for pattern in _TITLE_LEADING_PATTERNS:
            candidate = pattern.sub("", candidate).strip()
        candidate = re.sub(r"\s+please$", "", candidate, flags=re.IGNORECASE).strip()
        if candidate == previous:
            break
    return candidate.strip(" \t\n\r\"'`*_~:;,.!?()[]{}")


def _title_from_prompt(prompt: str | None) -> str:
    candidate = _clean_prompt_for_title(prompt)
    if not candidate:
        return "New chat"

    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9+'’._/#-]*", candidate)
    if not words:
        return "New chat"

    title = " ".join(words[:6]).strip()
    if len(title) > 64:
        title = title[:64].rsplit(" ", 1)[0] or title[:64]
    title = title.strip(" \t\n\r\"'`*_~:;,.!?()[]{}")
    if not title:
        return "New chat"
    if title.islower():
        title = title[:1].upper() + title[1:]
    return title


def _title_variant_pattern(base_title: str) -> re.Pattern[str]:
    return re.compile(rf"^{re.escape(base_title)}(?: \((\d+)\))?$")


def _read_text_tail(path: str | None, *, limit: int = 4096) -> str:
    if not path:
        return ""
    try:
        content = Path(path).read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""
    if len(content) <= limit:
        return content
    return content[-limit:]


def _spawn_snapshot_download(
    repo: str,
    env: dict[str, str],
    log_handle: Any,
    allow_patterns: list[str] | None = None,
    revision: str | None = None,
) -> subprocess.Popen[str]:
    from backend_service.app import HF_SNAPSHOT_DOWNLOAD_HELPER
    from backend_service.helpers.hf_cache_paths import hub_cache_kwargs

    args = [sys.executable, "-c", HF_SNAPSHOT_DOWNLOAD_HELPER, repo]
    # The helper treats an empty string as "no allowlist"; a JSON-encoded
    # list restricts the download to matching files. This is how we keep
    # diffusers video repos from ballooning to hundreds of GB when the
    # repo ships legacy standalone checkpoints alongside the pipeline
    # layout.
    args.append(json.dumps(allow_patterns) if allow_patterns else "")
    # A pinned revision (music repos) fetches that commit, not the branch head.
    if revision:
        args.append(revision)
    # A repo that already lives in a library folder the user added gets its new files there, beside the others.
    where = hub_cache_kwargs(repo).get("cache_dir")
    if where:
        env = {**env, "HF_HUB_CACHE": where}
    return subprocess.Popen(
        args,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
    )


def _normalize_remote_provider_api_base(raw_api_base: str) -> str:
    api_base = raw_api_base.strip().rstrip("/")
    parsed = urlparse(api_base)
    hostname = (parsed.hostname or "").lower()
    if not parsed.scheme or not parsed.netloc:
        raise HTTPException(status_code=400, detail="Remote provider API base must be a valid absolute URL.")
    if parsed.scheme == "https":
        return api_base
    if parsed.scheme == "http" and hostname in {"127.0.0.1", "localhost"}:
        return api_base
    raise HTTPException(
        status_code=400,
        detail="Remote providers must use HTTPS unless they point to localhost.",
    )
