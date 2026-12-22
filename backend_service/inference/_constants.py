"""Shared inference constants.

Lives in its own module so submodules (jsonrpc, future engine splits)
can import without setting up a circular dependency on
``backend_service.inference``'s ``__init__``.
"""

from __future__ import annotations

from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MLX_TIMEOUT_SECONDS = 120.0
# Loading large MLX models (30B+) can take much longer than a normal request,
# especially on a first-time pull from Hugging Face. Allow a generous ceiling.
MLX_LOAD_TIMEOUT_SECONDS = 1800.0
DEFAULT_LLAMA_TIMEOUT_SECONDS = 120.0


def non_stream_timeout_seconds(max_tokens: int | None) -> float:
    """How long to wait for a non-streamed reply from a local server: it sends nothing until the reply is whole,
    so wait for the longest reply the request allows (2 tok/s worst case), not a fixed 120 s (FU-186)."""
    return min(max(DEFAULT_LLAMA_TIMEOUT_SECONDS, 60.0 + max(int(max_tokens or 0), 0) * 0.5), 1800.0)

# How long a streaming reply may go without a byte from a local server (prompt processing included): the
# timeout applies to each socket read, and the first token only comes once the whole prompt is read, which
# takes minutes for a long prompt on a slow card, so 120 s cut such streams off.
STREAM_READ_TIMEOUT_SECONDS = 1800.0
# The same once the reply has begun: a slow model still sends a token every few seconds. Below the 5 minutes the chat
# page waits, so the reply so far is saved and the page is told why it ended (BC-03).
MID_REPLY_SILENCE_SECONDS = 240.0
# Native-backend capabilities (mlx/llama-server/vLLM/accelerator presence)
# only change when the user installs something — and every install path
# (pip / system pkg / cuda-torch / convert / the /api/setup/refresh-
# capabilities endpoint) calls refresh_capabilities(force=True), which
# invalidates this cache immediately. So the TTL only governs ambient
# staleness, not correctness. The old 10 s value was shorter than a single
# model load+generate (40-70 s), so load_model's refresh_capabilities()
# re-probed on *every* load — a blocking 17-31 s mlx_lm+mlx+mlx_vlm import
# subprocess each time (the creep behind the FU-068 probe-timeout bumps).
# 300 s comfortably spans back-to-back loads in a session while staying
# fresh enough for the capability UI; installs force-refresh regardless.
CAPABILITY_CACHE_TTL_SECONDS = 300.0
