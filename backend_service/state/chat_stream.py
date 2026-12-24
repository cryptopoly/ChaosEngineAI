"""The frames of a streamed chat reply while the model writes it: its words in small batches, its thoughts and its tool
calls, with the watchers that end a runaway reply and warn when the computer runs out of memory or gets too hot."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterable, Iterator
from typing import Any

from backend_service.models import GenerateRequest
from backend_service.runaway_guard import RunawayGuard

# Phase 2.0.5-G: in-stream panic monitor. While a generation
# is in flight, sample memory every PANIC_SAMPLE_INTERVAL_S
# and emit a `panic` SSE event when free RAM crosses the
# critical floor or pressure goes critical. The front-end
# renders a non-blocking banner offering Cancel / Unload
# warm / Continue. Generation is NOT auto-cancelled here —
# that's the user's call. The stricter pre-flight gate
# (Phase 2.0.5-B) blocks tight starts, this catches mid-
# flight degradation as KV cache or other activity grows.
PANIC_SAMPLE_INTERVAL_S = 5.0
PANIC_AVAILABLE_FLOOR_GB = 0.5
PANIC_PRESSURE_CEILING = 96.0

# Token coalescing: batch visible token frames so a fast decoder
# doesn't pay a json.dumps + SSE frame per token. Flush on size, a
# short time window, any non-token event, or stream end. Disabled
# when per-token logprobs are requested (they must stay 1:1 aligned).
_COALESCE_CHARS = 24
_COALESCE_SECS = 0.05


class ReplyFrames:
    """One streamed reply: ``from_engine`` or ``from_agent`` makes its frames, and the fields hold what the model has
    written so far, for whoever saves it. ``gen_start``: when the turn began (``perf_counter``); ``cancel_requested``:
    whether the reply is still wanted, asked before each piece of it."""

    def __init__(self, state: Any, request: GenerateRequest, model_tag: str, *, gen_start: float,
                 cancel_requested: Callable[[], bool]) -> None:
        self._state = state
        self._model_tag = model_tag
        self._gen_start = gen_start
        self._cancel_requested = cancel_requested
        self.full_text = ""
        self.full_reasoning = ""
        self.final_chunk: Any = None
        self.cancelled = False
        self.agent_tool_calls: list[dict[str, Any]] = []
        self.agent_prompt_tokens = 0
        self.agent_completion_tokens = 0  # the agent loop's last reply, for the context chip (no final_chunk there)
        self.agent_finish_reason = "stop"
        self.max_iterations = False
        # Phase 2.0: track prompt-eval → generating phase transition so the
        # client can render an explicit "Processing prompt..." indicator
        # instead of a blank flashing cursor while the model is still
        # ingesting the prompt. The OpenAI-compat streaming endpoint
        # exposes nothing until the first decoded token, so phase here is
        # binary (prompt_eval | generating) plus a TTFT measurement on
        # transition.
        self.phase: dict[str, Any] = {"phase": "prompt_eval"}  # what the page shows while no words come
        self.phase_first_output_seen = False
        self.ttft_seconds: float | None = None
        # Phase 2.0.5-D: output-length runaway guard. Abort the generation
        # if accumulated visible text exceeds the user's max_tokens budget
        # by 1.5×, which catches decoder loops that ignore the EOS token
        # (a known failure mode on certain quantised models). Char count
        # is a fast proxy — average ~4 chars per token across English +
        # markdown code, so the threshold is `max_tokens * 6` chars.
        self.runaway_char_budget = max(2000, int(request.maxTokens) * 6)
        self.runaway_triggered = False
        self.runaway_loop_reason: str | None = None
        # Phase 2.0.5-F: per-stream repetition / reasoning-loop guard for
        # the llama.cpp path. The MLX worker has run this guard inside the
        # subprocess for a while; the llama-server REST stream had no
        # equivalent and a runaway model could decode tokens indefinitely
        # against a paused UI. Same RunawayGuard module both paths use.
        self.llama_path_guard = RunawayGuard()
        self.last_panic_sample_at: float | None = None
        self.panic_emitted = False
        # Phase 2.0.5-I: thermal pressure watch. `pmset -g therm` on
        # macOS reports warning levels when CPU/GPU is throttling.
        # We surface the first transition to "critical" via a SSE
        # event so the user sees why decode just slowed. Linux /
        # Windows: read returns None and this watch is a no-op.
        self.thermal_warning_emitted = False
        self._coalesce_tokens = not (request.logprobs and int(request.logprobs) > 0)
        self._tok: dict[str, Any] = {"buf": [], "chars": 0, "started": 0.0, "words_sent": False}

    def _maybe_emit_generating_phase(self) -> str:
        if self.phase_first_output_seen:
            return ""
        self.phase_first_output_seen = True
        self.ttft_seconds = round(time.perf_counter() - self._gen_start, 3)
        self.phase.update(phase="generating", ttftSeconds=self.ttft_seconds)
        return f"data: {json.dumps(self.phase)}\n\n"

    def _flush_due(self) -> bool:
        """The first words go out at once, so that the page knows as soon as this does that the reply has some."""
        return (self._tok["chars"] >= _COALESCE_CHARS or time.perf_counter() - self._tok["started"] >= _COALESCE_SECS
                or (not self._tok["words_sent"] and bool(self.full_text.strip())))

    def flush_tokens(self) -> str:
        if not self._tok["buf"]:
            return ""
        merged = "".join(self._tok["buf"])
        self._tok["buf"] = []
        self._tok["chars"] = 0
        self._tok["started"] = 0.0
        self._tok["words_sent"] = bool(self.full_text.strip())
        return f"data: {json.dumps({'token': merged})}\n\n"

    def _words(self, text: str) -> Iterator[str]:
        """New words of the reply, once there are enough of them for a frame."""
        if self._coalesce_tokens:
            if not self._tok["buf"]:
                self._tok["started"] = time.perf_counter()
            self._tok["buf"].append(text)
            self._tok["chars"] += len(text)
            if self._flush_due():
                _f = self.flush_tokens()
                if _f:
                    yield _f
        else:
            yield f"data: {json.dumps({'token': text})}\n\n"

    def from_agent(self, engine_stream: Iterable[dict[str, Any]],
                   on_tool_result: Callable[[dict[str, Any]], None] | None = None) -> Iterator[str]:
        """The frames of a reply with tools; ``on_tool_result`` gets each tool's answer before the page does."""
        for event in engine_stream:
            if self._cancel_requested():
                self.cancelled = True
                break
            if "token" in event:
                phase_event = self._maybe_emit_generating_phase()
                if phase_event:
                    yield phase_event
                self.full_text += event["token"]
                yield from self._words(event["token"])
                if len(self.full_text) > self.runaway_char_budget:
                    self.runaway_triggered = True
                    self.cancelled = True
                    break
            elif "tool_call_start" in event:
                phase_event = self._maybe_emit_generating_phase()
                if phase_event:
                    yield phase_event
                _f = self.flush_tokens()
                if _f:
                    yield _f
                yield f"data: {json.dumps({'toolCallStart': event['tool_call_start']})}\n\n"
            elif "tool_call_result" in event:
                _f = self.flush_tokens()
                if _f:
                    yield _f
                self.agent_tool_calls.append(event["tool_call_result"])
                if on_tool_result is not None:
                    on_tool_result(event["tool_call_result"])
                yield f"data: {json.dumps({'toolCallResult': event['tool_call_result']})}\n\n"
            elif "tool_call_progress" in event:
                yield f"data: {json.dumps({'toolCallProgress': event['tool_call_progress']})}\n\n"
            elif "studio_plan" in event:
                # Leave prompt_eval: the page must not say the prompt is being read next to a plan to answer.
                phase_event = self._maybe_emit_generating_phase()
                if phase_event:
                    yield phase_event
                _f = self.flush_tokens()
                if _f:
                    yield _f
                yield f"data: {json.dumps({'studioPlan': event['studio_plan']})}\n\n"
            elif "studio_plan_resolved" in event:
                yield f"data: {json.dumps({'studioPlanResolved': event['studio_plan_resolved']})}\n\n"
            elif event.get("keepalive"):
                yield ": keepalive\n\n"  # SSE comment: keeps the stream open while the plan waits
            elif event.get("done"):
                # Agent loop finished: the reply is saved by whoever reads these frames
                self.agent_prompt_tokens = int(event.get("prompt_tokens") or 0)
                self.agent_completion_tokens = int(event.get("completion_tokens") or 0)
                self.agent_finish_reason = event.get("finish_reason") or "stop"
                self.max_iterations = bool(event.get("max_iterations_reached"))

    def from_engine(self, engine_stream: Iterable[Any]) -> Iterator[str]:
        """The frames of a plain reply."""
        for chunk in engine_stream:
            if self._cancel_requested():
                self.cancelled = True
                break
            if chunk.reasoning:
                phase_event = self._maybe_emit_generating_phase()
                if phase_event:
                    yield phase_event
                _f = self.flush_tokens()
                if _f:
                    yield _f
                self.full_reasoning += chunk.reasoning
                yield f"data: {json.dumps({'reasoning': chunk.reasoning})}\n\n"
            if chunk.reasoning_done:
                _f = self.flush_tokens()
                if _f:
                    yield _f
                yield f"data: {json.dumps({'reasoningDone': True})}\n\n"
            if chunk.text:
                phase_event = self._maybe_emit_generating_phase()
                if phase_event:
                    yield phase_event
                self.full_text += chunk.text
                yield from self._words(chunk.text)
                # Phase 3.3: forward per-token logprobs when
                # the inference layer captured them.
                if chunk.token_logprobs:
                    yield f"data: {json.dumps({'tokenLogprobs': chunk.token_logprobs})}\n\n"
                if len(self.full_text) > self.runaway_char_budget:
                    self.runaway_triggered = True
                    self.cancelled = True
                    break
                # Phase 2.0.5-F: feed loop / repetition guard.
                try:
                    self.llama_path_guard.feed(chunk.text)
                except RuntimeError as guard_exc:
                    self.runaway_triggered = True
                    self.runaway_loop_reason = str(guard_exc)
                    self.cancelled = True
                    break
                yield from self._watch_host()
            if chunk.done:
                self.final_chunk = chunk

    def _watch_host(self) -> Iterator[str]:
        """A word that the memory runs out or the computer is too hot, looked at every few seconds."""
        now = time.perf_counter()
        # Phase 2.0.5-G + I: panic + thermal monitors.
        # Sampled at PANIC_SAMPLE_INTERVAL_S together to
        # keep subprocess / psutil cost bounded. Each
        # emits at most once per turn.
        if (
            (not self.panic_emitted or not self.thermal_warning_emitted)
            and (
                self.last_panic_sample_at is None
                or now - self.last_panic_sample_at >= PANIC_SAMPLE_INTERVAL_S
            )
        ):
            self.last_panic_sample_at = now
            if not self.panic_emitted:
                try:
                    from backend_service.helpers.memory_gate import (
                        snapshot_memory_signals as _panic_snapshot,
                    )
                    p_avail, p_pressure = _panic_snapshot()
                    if (
                        p_avail < PANIC_AVAILABLE_FLOOR_GB
                        or p_pressure > PANIC_PRESSURE_CEILING
                    ):
                        self.panic_emitted = True
                        self._state.add_log(
                            "chat", "warning",
                            f"[{self._model_tag}] Panic: avail="
                            f"{p_avail:.1f} GB, "
                            f"pressure={p_pressure:.0f}%.",
                        )
                        _f = self.flush_tokens()
                        if _f:
                            yield _f
                        yield (
                            "data: "
                            + json.dumps({
                                "panic": True,
                                "availableGb": p_avail,
                                "pressurePercent": p_pressure,
                                "message": (
                                    "System memory critical mid-"
                                    "generation. Consider cancelling "
                                    "this turn or unloading warm "
                                    "models before retrying."
                                ),
                            })
                            + "\n\n"
                        )
                except Exception as panic_exc:
                    self._state.add_log(
                        "chat", "warning",
                        f"[{self._model_tag}] Panic sample skipped: {panic_exc}",
                    )
            if not self.thermal_warning_emitted:
                try:
                    from backend_service.helpers.thermal import (
                        read_thermal_state,
                    )
                    thermal_state = read_thermal_state()
                    if thermal_state == "critical":
                        self.thermal_warning_emitted = True
                        self._state.add_log(
                            "chat", "warning",
                            f"[{self._model_tag}] Thermal warning: critical.",
                        )
                        _f = self.flush_tokens()
                        if _f:
                            yield _f
                        yield (
                            "data: "
                            + json.dumps({
                                "thermalWarning": True,
                                "state": thermal_state,
                                "message": (
                                    "System is thermally throttling. "
                                    "Decode speed will drop until the "
                                    "machine cools. Consider pausing "
                                    "and retrying after a cooldown."
                                ),
                            })
                            + "\n\n"
                        )
                except Exception as thermal_exc:
                    self._state.add_log(
                        "chat", "warning",
                        f"[{self._model_tag}] Thermal sample skipped: {thermal_exc}",
                    )
