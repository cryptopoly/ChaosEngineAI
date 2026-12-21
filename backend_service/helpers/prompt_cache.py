"""The size of llama-server's prompt cache in system RAM (``--cache-ram``, D0274).

llama-server keeps the KV state of earlier prompts in system memory so a conversation it saw before restarts
without a full prefill. Its own default is 8192 MiB, which no memory check counted: on a 64 GB Mac with a 36 GB
model loaded, 8 GB more could push the machine into swap. The app caps it from the memory left once the model is
loaded: a quarter of what is left, at most llama.cpp's own 8192 MiB, and off (0) when that comes to less than
256 MiB. The load (``llama_cpp_engine``) passes the cap and the launch dialog's memory check
(``/api/models/memory-check``) counts it with the same rule, so both give the same figure for the same free memory.
"""

from __future__ import annotations

MIB = 1024 ** 2
# llama.cpp's own default (``--cache-ram``, "default: 8192"), the most the app passes.
PROMPT_CACHE_MAX_MIB = 8192
# Share of the memory left after the model that the prompt cache may take.
PROMPT_CACHE_SHARE = 0.25
# Below this the cache holds too little to help, so it is turned off (``--cache-ram 0``).
PROMPT_CACHE_MIN_MIB = 256


def prompt_cache_mib(free_bytes: float, model_ram_bytes: float) -> int:
    """The ``--cache-ram`` value in MiB for ``free_bytes`` of system memory free before the load and a model that
    takes ``model_ram_bytes`` of it (weights and cache on a Mac, only the embeddings on a discrete NVIDIA card)."""
    left = max(0.0, float(free_bytes) - float(model_ram_bytes))
    mib = int(left * PROMPT_CACHE_SHARE / MIB)
    if mib < PROMPT_CACHE_MIN_MIB:
        return 0
    return min(PROMPT_CACHE_MAX_MIB, mib)
