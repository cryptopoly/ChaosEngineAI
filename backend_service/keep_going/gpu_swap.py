"""Free GPU memory while rendering (FU-191 phase 2): a Keep going run can unload the chat model around a heavy
render and load it again afterwards, for cards where both do not fit (a 24 GB NVIDIA card, for example).

How it works: in a run's turn, an approved render call (image, video, music, sound, speech, storyboard generate,
render or captions) is not started when the swap rule says so. It is kept for after the turn, and the model is
told to end its turn. When the turn has ended the controller unloads the chat model, starts the kept renders,
waits for their jobs, loads the same model again with the same launch settings, then sends the next nudge with
the results. A model that will not load again stops the run with a reason; nothing is retried in a loop. The renders
the app starts itself ("Do the rest") go by the same rule (``swap_run.make_way``).

The rule (``swap_decision``): Never, Always, or Auto. Auto swaps only when the render's estimated peak does not fit
the memory free now but would fit with the chat model's share freed, or on the whole card where there is one: what the
app's other idle models hold there (a picture model still warm, a speech model) goes when the render starts. Free memory
is the GPU's on a CUDA card and the system's on unified memory (Apple Silicon, DGX Spark), where Auto rarely triggers.
On a CUDA card the system memory is checked too (B1303): a render that fits the card can still need more free RAM than is left beside a chat
model that keeps weights there (experts in system RAM), so Auto swaps when the render's RAM need fits only with the
chat model's files freed. A render's RAM need is taken as its peak, since its weights pass through system memory
when they load.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

MODES = ("auto", "always", "never")
HEADROOM_GB = 1.5
DEFERRED_TEXT = (
    "This render runs after your turn (the app unloads the chat model to free GPU memory) and its result comes in "
    "the next message. Do not call wait_for_job for it. End your turn now with one short sentence, in your own "
    "words, saying what is running."
)
# The kinds the job store uses, for the default peak when the catalogue gives none.
_KIND_FOR_TOOL = {"generate_image": "image", "generate_video": "video", "make_music": "music", "make_sound": "music",
                  "speak": "voice", "storyboard_generate": "video", "storyboard_batch": "video",
                  "storyboard_render": "video", "storyboard_captions": "voice"}


@dataclass
class SwapChoice:
    swap: bool
    why: str  # never | always | fits | unknown | too_big | swap


def swap_decision(mode: str, *, job_gb: float | None, free_gb: float | None, chat_gb: float | None,
                  free_ram_gb: float | None = None, chat_ram_gb: float | None = None,
                  card_gb: float | None = None) -> SwapChoice:
    """Whether to unload the chat model for a render. Pure, so every branch is unit-tested. ``free_ram_gb``,
    ``chat_ram_gb`` and ``card_gb`` (the whole card) are given on a CUDA host only (on unified memory ``free_gb`` is the
    system's already)."""
    if mode == "never":
        return SwapChoice(False, "never")
    if mode == "always":
        return SwapChoice(True, "always")
    if job_gb is None or free_gb is None:
        return SwapChoice(False, "unknown")
    if job_gb + HEADROOM_GB <= free_gb:
        if free_ram_gb is not None and job_gb + HEADROOM_GB > free_ram_gb and chat_ram_gb \
                and job_gb + HEADROOM_GB <= free_ram_gb + chat_ram_gb:
            return SwapChoice(True, "ram")  # fits the card, but not the system memory beside the chat model
        return SwapChoice(False, "fits")
    # No headroom is asked of the whole card: a render that only just fits it (the app offers those as tight) would spill
    # beside the chat model.
    if chat_gb is not None and job_gb + HEADROOM_GB > free_gb + chat_gb and job_gb > (card_gb or 0.0):
        return SwapChoice(False, "too_big")  # it would not fit without the chat model either: the job's gate says so
    return SwapChoice(True, "swap")


_PICTURE_TOOLS = frozenset({"generate_image", "generate_video", "storyboard_generate", "storyboard_batch"})


def chat_fills_gpu_message(state: Any, name: str, args: dict[str, Any]) -> str | None:
    """Why an image or video cannot run beside the chat model in a plain Studio turn, or None to let it start.

    Only a run (the lead carrying on) can unload the chat model around a render here. Without one, a chat model that fills the card
    leaves the render to die with an out-of-memory error, so say what to switch on instead. Deliberately cautious:
    it speaks only when less than half of what the render needs is free, and would be even with every other model
    unloaded. Music checks its own memory.
    """
    if name not in _PICTURE_TOOLS or getattr(getattr(state, "runtime", None), "loaded_model", None) is None:
        return None
    from backend_service.helpers.gpu import get_device_vram_total_gb
    from backend_service.helpers.memory_gate import cuda_free_vram_gb, process_vram_reserved_gb

    free = cuda_free_vram_gb(fresh=True)
    total = get_device_vram_total_gb() if free is not None else None
    if free is None or not total:
        return None
    app = AppSwap(state)
    need, chat = app.job_gb(name, args), app.chat_gb()
    if not need or not chat:
        return None
    if free + process_vram_reserved_gb() >= need / 2 or total - chat >= need / 2:
        return None
    if need + HEADROOM_GB > total:
        return None  # too big for the card on its own: the render's own check explains that
    model = getattr(state.runtime.loaded_model, "name", None) or "The chat model"
    return (
        f"{model} fills the graphics card: {free:.1f} GB of {total:.0f} GB is free and this render needs about "
        f"{need:.0f} GB. Nothing is missing and nothing needs downloading. Tell the owner to press Carry on in the "
        "project, which lets the app unload the chat model while a render runs and load it again afterwards, or "
        "to load a smaller chat model. Then end your turn."
    )


def launch_fields(loaded: Any) -> dict[str, Any] | None:
    """The load request that brings this exact model back with the same launch settings."""
    if loaded is None or not getattr(loaded, "ref", None):
        return None
    return {
        "modelRef": loaded.ref,
        "modelName": loaded.name,
        "canonicalRepo": getattr(loaded, "canonicalRepo", None),
        "source": loaded.source,
        "backend": loaded.backend,
        "path": getattr(loaded, "path", None),
        "cacheStrategy": loaded.cacheStrategy,
        "cacheBits": int(loaded.cacheBits),
        "fp16Layers": int(loaded.fp16Layers),
        "fusedAttention": bool(loaded.fusedAttention),
        "fitModelInMemory": bool(loaded.fitModelInMemory),
        "contextTokens": int(getattr(loaded, "requestedContextTokens", None) or loaded.contextTokens),
        "speculativeDecoding": bool(getattr(loaded, "speculativeDecoding", False)),
        # What the load asked for: the worker drops a tree budget it cannot verify, and the app compares against
        # the request, so the reload asks for the same again.
        "treeBudget": int(getattr(loaded, "requestedTreeBudget", None) or getattr(loaded, "treeBudget", 0) or 0),
        "vision": getattr(loaded, "vision", False) is True,
        "moeCpuLayers": getattr(loaded, "requestedMoeCpuLayers", None),
    }


def same_model(loaded: Any, fields: dict[str, Any]) -> bool:
    return loaded is not None and loaded.ref == fields.get("modelRef") and (
        not fields.get("path") or getattr(loaded, "path", None) == fields.get("path"))


def files_gb(path: str | None) -> float | None:
    """Size of a model's weights on disk (a fair floor for what it holds in memory), or None."""
    if not path:
        return None
    root = Path(path)
    try:
        files = [root] if root.is_file() else [p for p in root.rglob("*") if p.suffix in (".safetensors", ".gguf", ".bin", ".npz")]
        total = sum(p.stat().st_size for p in files if p.is_file())
    except OSError:
        return None
    return round(total / 1e9, 2) if total else None


class AppSwap:
    """The swap's view of the running app: memory now, the chat model's share, a render's peak, unload and load."""

    def __init__(self, state: Any) -> None:
        self.state = state
        self._empty_gb: float | None = None  # free on the card right after the chat model left it

    def loaded(self) -> bool:
        return self.state.runtime.loaded_model is not None

    def fields(self) -> dict[str, Any] | None:
        return launch_fields(self.state.runtime.loaded_model)

    def busy(self) -> bool:
        """Something heavy runs or waits, anybody's: the chat model does not come back beside it."""
        from backend_service.helpers.chat_room import for_state

        return for_state(self.state)._busy()  # noqa: SLF001

    def free_gb(self) -> float | None:
        from backend_service.helpers.memory_gate import cuda_free_vram_gb

        cuda = cuda_free_vram_gb(fresh=True)
        if cuda is not None:
            return cuda
        try:
            import psutil

            from backend_service.helpers.memory_gate import available_memory_gb

            memory = psutil.virtual_memory()
            return available_memory_gb(memory.total, memory.available)
        except Exception:  # noqa: BLE001 - unknown memory: Auto does not swap
            return None

    def card_gb(self) -> float | None:
        """The whole graphics card on a CUDA host, None elsewhere and where the GPU shares the system's memory."""
        from backend_service.helpers.gpu import get_device_vram_total_gb
        from backend_service.helpers.hardware_class import host_hardware_class
        from backend_service.helpers.memory_gate import cuda_free_vram_gb

        return None if cuda_free_vram_gb() is None or host_hardware_class().unified else get_device_vram_total_gb()

    def free_ram_gb(self) -> float | None:
        """Free system memory on a CUDA host (B1303), None elsewhere: on unified memory ``free_gb`` is it already."""
        from backend_service.helpers.memory_gate import cuda_free_vram_gb

        if cuda_free_vram_gb() is None:
            return None
        try:
            import psutil

            return psutil.virtual_memory().available / (1024 ** 3)
        except Exception:  # noqa: BLE001 - unknown: the card's figure decides alone
            return None

    def chat_ram_gb(self) -> float | None:
        """At most what unloading the chat model gives back to system memory, None when its weights are all on the
        card: its files' size with experts kept in system memory (``moeCpuLayers``), else the part larger than the
        card that spilled there."""
        loaded = self.state.runtime.loaded_model
        size = None if loaded is None else files_gb(getattr(loaded, "path", None))
        if not size:
            return None
        if (getattr(loaded, "moeCpuLayers", None) or 0) > 0:
            return size
        try:
            from backend_service.helpers.gpu import get_device_vram_total_gb

            total = get_device_vram_total_gb()
        except Exception:  # noqa: BLE001 - unknown card: count the files, as before
            return size
        if total is None:
            return size
        return round(size - total, 2) if size > total else None

    def gate_makes_room(self) -> bool:
        """The render's own memory gate unloads the chat model when it must (``helpers.chat_room``, hosts without
        a card of their own): this swap then stays out of it, so one render is never handled by both."""
        from backend_service.helpers.memory_gate import cuda_free_vram_gb

        return cuda_free_vram_gb() is None

    def chat_gb(self) -> float | None:
        loaded = self.state.runtime.loaded_model
        if loaded is None:
            return None
        try:  # unified memory: what unloading really gives back, the figure the render's gate is credited with
            from backend_service.helpers.chat_room import for_state

            room = for_state(self.state)
            held = room.held_gb() if room.applies() else 0.0
            if held > 0:
                return held
        except Exception:  # noqa: BLE001
            pass
        return files_gb(getattr(loaded, "path", None))

    def job_gb(self, name: str, args: dict[str, Any]) -> float | None:
        from backend_service.helpers.busy_advice import DEFAULT_JOB_PEAK_GB
        from backend_service.tools.studio_gate import plan_item

        try:
            peak = plan_item({"id": "x", "function": {"name": name, "arguments": args}}, self.state).get("peakGb")
        except Exception:  # noqa: BLE001
            peak = None
        if isinstance(peak, (int, float)) and peak > 0:
            return float(peak)
        return DEFAULT_JOB_PEAK_GB.get(_KIND_FOR_TOOL.get(name, ""), 8.0)

    def _free_now(self) -> float:
        return self.free_gb() or 0.0

    def unload(self, stopped: Callable[[], bool] = lambda: False) -> dict[str, Any] | None:
        """Unload the chat model once it answers nobody, as a render's memory gate does; its load request, or None when
        nothing was unloaded (no model, or a reply that went on for half an hour)."""
        from backend_service.helpers.chat_room import for_state

        room = for_state(self.state)
        while self.fields() and room._wait_for_replies(stopped):  # noqa: SLF001
            with room._gate:  # noqa: SLF001
                if room._unload(room.held_gb(), self._free_now):  # noqa: SLF001 - False: a reply began meanwhile
                    self._empty_gb = self.free_gb()
                    return room.fields
        return None

    def wait_for_load(self, stopped: Callable[[], bool] = lambda: False) -> None:
        """Until the model somebody is loading right now is there, at most as long as for a reply."""
        from backend_service.helpers.chat_room import for_state

        room = for_state(self.state)
        deadline = time.monotonic() + room.idle_wait_seconds
        while getattr(self.state, "_loading_state", None) is not None and not stopped() and time.monotonic() < deadline:
            time.sleep(room.poll_seconds)

    def reload(self, fields: dict[str, Any]) -> None:
        """Load the same model again, unless a model is loaded already (somebody's own choice, or this one); raises with
        a readable reason when it does not come back. Only the card's free memory is looked at, never the system's: the
        load itself says when there is too little."""
        from backend_service.helpers.chat_room import for_state
        from backend_service.models import LoadModelRequest

        room, name = for_state(self.state), fields.get("modelName") or fields.get("modelRef")
        self.wait_for_load()  # a second load would end the one somebody asked for
        with room._gate:  # noqa: SLF001
            try:
                if self.loaded():
                    return
                room.phase = "reloading"
                self._clear_card(room, name)
                self.state.load_model(LoadModelRequest(**fields))
                if not same_model(self.state.runtime.loaded_model, fields):
                    raise RuntimeError(f"{name} did not load again")
            except Exception as exc:
                self.state.add_activity("Model not loaded again", f"{name}: {exc}")
                raise
            finally:
                room.fields = room.phase = None

    def _clear_card(self, room: Any, name: Any) -> None:
        """The render models leave the card first, then the idle voice model if that is not enough."""
        from backend_service.helpers.chat_room import settle
        from backend_service.voice_client import release_gpu_for_media

        room._free_idle_media(name)  # noqa: SLF001
        free = self._free_now()
        if (self._empty_gb or 0.0) - free > HEADROOM_GB:
            release_gpu_for_media()
            settle(free, (self._empty_gb or 0.0) - free, self._free_now)

    def start_render(self, app_request: Any, name: str, args: dict[str, Any],
                     project_id: str | None = None, thread: str | None = None) -> tuple[str | None, str | None]:
        """Run one kept render call as Chat would (owner chat, same scopes), under the lead's rules for its
        ``project_id`` (D0230); returns (job id, error)."""
        from backend_service.lead.guard import LeadGuard, project_models
        from backend_service.tools.studio import studio_tools
        from backend_service.tools.studio_tiers import TierHolder

        guard = LeadGuard(project_id, project_models(app_request, project_id)) if project_id else None
        tier = TierHolder()  # the turn's tier is in the kept call already (Final, or sizes typed on the card)
        tier.exempt.add(json.dumps(args, sort_keys=True, default=str))
        tool = next((t for t in studio_tools(app_request, guard=guard, tier=tier, thread=thread) if t.name == name), None)
        if tool is None:
            return None, f"{name} is not a studio tool"
        if name.startswith("storyboard_") and "revision" in args:
            try:  # the model's own later edits in the same turn moved the project on; the render was approved
                from backend_service.routes.storyboard import get_store

                args = {**args, "revision": get_store().load(str(args["project_id"])).revision}
            except Exception:  # noqa: BLE001 - the tool reports a bad project itself
                pass
        output = tool.execute_structured(**args)
        data = output.data if isinstance(output.data, dict) else {}
        if data.get("error"):
            return None, str(data["error"])
        job_id = data.get("jobId")
        return (str(job_id), None) if job_id else (None, None)
