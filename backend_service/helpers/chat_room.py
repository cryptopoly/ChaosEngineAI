"""The chat model steps aside for a render that does not fit comfortably beside it, and comes back afterwards (B1462).

Where: at the memory gate of a render that a project batch, the project lead or an agent started (heavy-queue
sources ``storyboard`` and ``agent``). The Studios' own Generate buttons are left alone. When the gate passes with
``comfort_gb`` to spare, the chat model stays loaded and both run side by side. When it does not, and would pass with
the memory the chat model holds, the render waits until no reply is being generated for anybody, the chat model is
unloaded, the free figure is given a bounded time to come back, and the gate is asked again. So the gate itself
decides, on the real model and size: there is no second estimate to disagree with it.

Back again: a watcher loads the same model with the same launch settings once nothing heavy has run or waited for
a few seconds (so a batch of stills, then music, then clips takes one unload and one reload), and no Keep going run
goes on to a render of the app's own next (``KeepGoing.renders_next``: Do the rest's next character's pictures). That also happens
after a failure, a Stop or a cancelled batch. A model somebody loaded meanwhile is left as it is.

Hosts with a graphics card of their own (CUDA) are not handled at the gate: the gates there judge system memory while
the chat model fills the card, so Keep going's swap (``keep_going/gpu_swap.py``) decides. It unloads with the same
steps and the same ``phase`` (the rest of the app reads one), and brings the model back itself.
"""

from __future__ import annotations

import functools
import inspect
import threading
import time
from contextlib import contextmanager
from typing import Any, Callable, Iterator

from backend_service.helpers.memory_gate import comfort_gb
from backend_service.progress import GenerationCancelled

SOURCES = ("storyboard", "agent")
IDLE_WAIT_SECONDS = 30 * 60.0  # how long a render waits for the replies in progress to end
SETTLE_SECONDS = 20.0  # how long the free figure gets to come back after an unload
QUIET_SECONDS = 3.0  # nothing heavy running or waiting for this long: the chat model comes back
RELOAD_WAIT_SECONDS = 120.0  # how long the reload waits for the margin to come back once the render models are out
POLL_SECONDS = 0.5
WAIT_TEXT = (
    "This render starts when your reply ends: the app unloads the chat model to make room for it and loads it "
    "again afterwards. Do not call wait_for_job again in this reply. End your turn now with one short sentence, "
    "in your own words, saying what is running."
)
AWAY_TEXT = ("The chat model is unloaded while a render runs and is loaded again when it finishes. "
             "Send your message then.")

_CREATE = threading.Lock()
ROOMS: list["ChatRoom"] = []  # one per app state (one in the app)

_USE_LOCK = threading.Lock()
_USES = 0


@contextmanager
def _use() -> Iterator[None]:
    global _USES
    with _USE_LOCK:
        _USES += 1
    try:
        yield
    finally:
        with _USE_LOCK:
            _USES -= 1


def uses_chat_model(work: Callable[..., Any]) -> Callable[..., Any]:
    """The one count of what has the chat model working, so no render unloads it meanwhile. On the runtime's two
    generate calls it covers every answer (chat, API, shot lists, variants); on a benchmark, Compare and HTML
    challenges it also covers their load and the moments between. A generator counts from its first step to its end."""
    if inspect.isgeneratorfunction(work):
        @functools.wraps(work)
        def stream(*args: Any, **kwargs: Any) -> Any:
            with _use():
                return (yield from work(*args, **kwargs))

        return stream

    @functools.wraps(work)
    def call(*args: Any, **kwargs: Any) -> Any:
        with _use():
            return work(*args, **kwargs)

    return call


def in_use() -> bool:
    return _USES > 0


def settle(before_gb: float, expect_gb: float, read: Callable[[], float], *, timeout: float = SETTLE_SECONDS,
           poll: float = POLL_SECONDS, sleep: Callable[[float], None] = time.sleep,
           clock: Callable[[], float] = time.monotonic) -> float:
    """Wait (bounded) until the free figure has risen by most of ``expect_gb`` or has stopped moving for two
    seconds; returns the last reading. An engine's memory is not back the instant its process is told to stop."""
    target = before_gb + 0.8 * max(0.0, expect_gb)
    deadline = clock() + timeout
    last = read()
    still = 0.0
    while last < target and clock() < deadline:
        sleep(poll)
        now = read()
        still = still + poll if abs(now - last) < 0.25 else 0.0
        last = now
        if still >= 2.0:
            break
    return last


def free_gb() -> float:
    """Free memory for deciding whether two big models share the machine: the gate's figure, or the system's own
    available figure when that is lower. On a Mac the gate's figure counts pages the OS could reclaim, and a chat model
    whose weights are mapped from disk holds many of those: taking them back means reading the weights in again."""
    import psutil

    from backend_service.helpers.memory_gate import snapshot_memory_signals

    gate = float(snapshot_memory_signals()[0])
    try:
        return min(gate, psutil.virtual_memory().available / 1024 ** 3)
    except Exception:  # noqa: BLE001 - the gate's figure alone
        return gate


class ChatRoom:
    def __init__(self, state: Any) -> None:
        self.state = state
        self.phase: str | None = None  # waiting | unloading | away | reloading
        self.fields: dict[str, Any] | None = None  # the load request of the model that stepped aside
        self.share_gb = 0.0
        self._gate = threading.Lock()  # one render decides at a time, and never during the reload
        self._watching = False
        self.quiet_seconds = QUIET_SECONDS
        self.idle_wait_seconds = IDLE_WAIT_SECONDS
        self.poll_seconds = POLL_SECONDS
        self.threaded = True
        self.reload_wait_seconds = RELOAD_WAIT_SECONDS
        self._short_since: float | None = None  # when the reload first found too little free memory

    # ---- reading the app ----
    def held_gb(self) -> float:
        """What unloading the chat model gives back now (its engine's measured memory), 0 with no model loaded."""
        runtime = self.state.runtime
        loaded = runtime.loaded_model
        if loaded is None:
            return 0.0
        return runtime._at_most_in_use(runtime._held_bytes(runtime.engine, loaded)) / (1024 ** 3)  # noqa: SLF001

    def applies(self) -> bool:
        """A chat model is loaded on a host where the gates judge the memory it holds (not a CUDA card)."""
        from backend_service.helpers.memory_gate import cuda_free_vram_gb

        return self.state.runtime.loaded_model is not None and cuda_free_vram_gb() is None

    def _replying(self) -> bool:
        """The chat model is loading or working for anybody. ``active_requests`` covers a whole chat or API turn,
        with its tool calls; ``in_use`` everything else that has the model answer."""
        return (in_use() or int(getattr(self.state, "active_requests", 0) or 0) > 0
                or getattr(self.state, "_loading_state", None) is not None)

    def _log(self, level: str, text: str) -> None:
        try:
            self.state.add_log("runtime", level, text)
        except Exception:  # noqa: BLE001 - a log line never breaks a render
            pass

    # ---- stepping aside ----
    def make(self, refuses: Callable[[float], dict[str, Any] | None], source: str | None = None,
             need_gb: float | None = None) -> bool:
        """Called at a memory gate, whatever it said. True when the chat model is out of the way now: unloaded for
        this render, or ejected by its owner while the render waited (ask the gate again). ``refuses(credit_gb)`` is
        the gate with that much more memory counted as free (less, when negative). ``source`` names who started the
        render when the slot's own source does not (a project's music holds a Studio slot so the Studio's Cancel
        stops it). ``need_gb`` is the render's whole peak as if its model were not loaded yet, the figure the project
        estimate prices (``render_need``): when ``room_verdict`` says the chat model must step aside for it, it does,
        even if the gate would pass a model that is already warm (2026-12-15: a 28 GB writer stayed beside a warm
        17 GB picture model and the clips; 65.9 GB in use on a 64 GB Mac, 6 GB of swap)."""
        from backend_service.helpers.job_queue import HEAVY_JOBS

        ticket = HEAVY_JOBS.held()
        if ticket is None or (source or ticket.source) not in SOURCES:
            return False
        with self._gate:
            if not self.applies():
                return False
            share = self.held_gb()
            if share <= 0:
                return False
            both_fit = refuses(-comfort_gb()) is None
            if both_fit and need_gb:
                from backend_service.helpers.render_need import room_verdict

                both_fit = room_verdict(need_gb, free_gb(), share, comfort_gb()) != "chat-unloads"
            if both_fit:
                return False  # both fit, with room to spare
            if refuses(share) is not None:
                return False  # it would not fit without the chat model either: the refusal stands
            if not self._wait_for_replies(lambda: getattr(ticket, "stop_asked", False)):
                return False
            return self._unload(share)

    def _wait_for_replies(self, stopped: Callable[[], bool]) -> bool:
        """The chat model is never unloaded while it answers anybody. False when the wait ran out."""
        deadline = time.monotonic() + self.idle_wait_seconds
        waited = False
        try:
            while self._replying():
                if stopped():
                    raise GenerationCancelled("cancelled while waiting for the chat reply to end")
                if time.monotonic() >= deadline:
                    self._log("warning", "A render waited 30 minutes for the chat reply to end and gave up.")
                    return False
                if not waited:
                    waited = True
                    self.phase = "waiting"
                    self._log("info", "A render waits for the chat reply to end, then the chat model is unloaded for it.")
                time.sleep(self.poll_seconds)
            return True
        finally:
            if self.phase == "waiting":
                self.phase = "away" if self.fields is not None else None

    def _unload(self, share: float, read: Callable[[], float] | None = None) -> bool:
        """``read``: the free memory it is about, of the card for Keep going's swap, which loads the model again itself."""
        from backend_service.keep_going.gpu_swap import launch_fields

        state = self.state
        with state._lock:  # noqa: SLF001 - a turn that starts now sees no model, never a model going away
            if self._replying():
                return False
            loaded = state.runtime.loaded_model
            before = (read or free_gb)()
            if loaded is not None:
                fields = launch_fields(loaded)
                self.phase = "unloading"
                try:
                    state.unload_model(reason="render")
                except Exception:
                    self.phase = None
                    raise
                self.fields, self.share_gb, self.phase = fields, share, "away"
        after = settle(before, share, read or free_gb)
        if loaded is None:  # ejected by its owner while the render waited: nothing to bring back
            return True
        self._log("info", f"Unloaded {fields.get('modelName') or fields.get('modelRef')} to make room for a render: "
                          f"free memory {before:.1f} GB, then {after:.1f} GB. It is loaded again afterwards.")
        if read is None:
            self._watch()
        return True

    def set_aside(self) -> bool:
        """Unload the chat model for a render that frees everything before it starts (a Studio's XL music model) and
        load it again afterwards, as for a project render (B1525 run fix 12: a song made in the Music Studio left the
        writer unloaded, so Studio Projects' Start stayed off until it was loaded by hand). False with none loaded."""
        from backend_service.keep_going.gpu_swap import launch_fields

        with self._gate:
            loaded = self.state.runtime.loaded_model
            if loaded is None:
                return False
            share, fields = self.held_gb(), launch_fields(loaded)
            self.phase = "unloading"
            try:
                self.state.runtime.unload_model("render")
            except Exception:
                self.phase = None
                raise
            self.fields, self.share_gb, self.phase = fields, share, "away"
        self._log("info", f"Unloaded {fields.get('modelName') or fields.get('modelRef')} for a render that needs all "
                          "the memory. It is loaded again afterwards.")
        self._watch()
        return True

    # ---- coming back ----
    def _busy(self) -> bool:
        from backend_service.helpers.job_queue import HEAVY_JOBS

        queue = HEAVY_JOBS.snapshot()
        if queue.get("running") or queue.get("waiting"):
            return True
        try:
            from backend_service.storyboard.store import LIVE_BATCHES

            if LIVE_BATCHES:
                return True
        except Exception:  # noqa: BLE001
            pass
        try:
            from backend_service.mcp_bridge.jobs import MAX_KEPT, STORE

            if any(j.state in ("queued", "running") for j in STORE.list(None, MAX_KEPT)):
                return True
        except Exception:  # noqa: BLE001
            pass
        # A run's next move is a render of the app's own (Do the rest: the next character's pictures, the lines, the
        # ambience): the model stays out for it instead of loading for a few seconds in between (B1525 run fix 11).
        runs = getattr(self.state, "_keep_going", None)
        try:
            return bool(runs is not None and runs.renders_next())
        except Exception:  # noqa: BLE001
            return False

    def _watch(self) -> None:
        if self._watching or not self.threaded:
            return
        self._watching = True
        threading.Thread(target=self._watch_loop, name="chat-room-restore", daemon=True).start()

    def _watch_loop(self) -> None:
        try:
            quiet = 0.0
            while self.fields is not None:
                time.sleep(self.poll_seconds)
                quiet = 0.0 if self._busy() else quiet + self.poll_seconds
                if quiet >= self.quiet_seconds and self.restore():
                    quiet = 0.0
        finally:
            self._watching = False

    def restore(self) -> bool:
        """Load the model that stepped aside again. True when this pass is finished with it (loaded, or left
        alone because a model is loaded already, or failed for good)."""
        from backend_service.keep_going.gpu_swap import same_model
        from backend_service.models import LoadModelRequest

        with self._gate:
            fields = self.fields
            if fields is None:
                return True
            if self._busy():
                return False
            state = self.state
            name = fields.get("modelName") or fields.get("modelRef")
            if state.runtime.loaded_model is not None:  # the user, or a turn, loaded a model meanwhile
                self.fields, self.phase = None, None
                return True
            # The render's model goes first, every time: the writer used to start loading beside a still warm picture
            # model (60.5 GB in use on a 64 GB Mac). Then the margin is read again; short of it, the watcher tries
            # later, and after ``reload_wait_seconds`` the model is left for its owner to load.
            self._free_idle_media(name)
            if free_gb() < self.share_gb + comfort_gb():
                now = time.monotonic()
                self._short_since = self._short_since if self._short_since is not None else now
                if now - self._short_since < self.reload_wait_seconds:
                    return False
                self._short_since = None
                self.fields, self.phase = None, None
                self._log("error", f"Did not load {name} again after the render: too little free memory. "
                                   "Load it from the chat's model menu.")
                return True
            self._short_since = None
            self.phase = "reloading"
            error: Exception | None = None
            try:
                for attempt in (1, 2):
                    try:
                        if attempt == 2:
                            self._free_idle_media(name)
                        state.load_model(LoadModelRequest(**fields))
                        if not same_model(state.runtime.loaded_model, fields):
                            raise RuntimeError("another model is loaded")
                        error = None
                        break
                    except Exception as exc:  # noqa: BLE001 - tried once more with the idle media engines stopped
                        error = exc
            finally:
                self.fields, self.phase = None, None
            if error is None:
                self._log("info", f"Loaded {name} again after the render.")
            else:
                self._log("error", f"Could not load {name} again after the render: {error}. Load it from the chat's model menu.")
                try:
                    state.add_activity("Model not loaded again", f"{name}: {error}")
                except Exception:  # noqa: BLE001
                    pass
            return True

    def _free_idle_media(self, name: Any) -> None:
        """Stop idle image, video and music engines so the chat model fits again (a busy one is never touched; restore
        calls this only when nothing heavy runs or waits)."""
        before = free_gb()
        stopped = False
        try:
            from backend_service import warm_worker_client

            with warm_worker_client._REGISTRY_LOCK:  # noqa: SLF001
                workers = list(warm_worker_client._WORKERS)  # noqa: SLF001
            stopped = any([w.stop_if_idle(f"{name} is loaded again") for w in workers])
        except Exception:  # noqa: BLE001
            pass
        try:
            from backend_service.music_runtime import free_idle_worker

            stopped = free_idle_worker(self.state, f"loading {name} again") or stopped
        except Exception:  # noqa: BLE001
            pass
        # A picture or clip pipeline held in this process (never created here: only one a render made).
        for runtime, engine in ((getattr(self.state, "_image_runtime", None), "_diffusers"),
                                (getattr(self.state, "_video_runtime", None), "_engine")):
            try:
                held = getattr(getattr(runtime, engine, None), "_loaded_repo", None)
                if held:
                    runtime.unload()
                    stopped = True
            except Exception:  # noqa: BLE001
                pass
        if stopped:
            settle(before, max(0.0, self.share_gb - before), free_gb)


def for_state(state: Any) -> ChatRoom:
    room = getattr(state, "_chat_room", None)
    if room is None:
        with _CREATE:
            room = getattr(state, "_chat_room", None)
            if room is None:
                room = state._chat_room = ChatRoom(state)
                ROOMS.append(room)
    return room


def make_room(state: Any, refuses: Callable[[float], dict[str, Any] | None], source: str | None = None,
              need_gb: float | None = None) -> bool:
    """For a memory gate: True when the chat model stepped aside and the gate should be asked again. A fault here
    never blocks a render: the gate's own answer then stands."""
    try:
        return for_state(state).make(refuses, source, need_gb)
    except GenerationCancelled:
        raise
    except Exception as exc:  # noqa: BLE001
        try:
            state.add_log("runtime", "warning", f"Could not make room for a render: {type(exc).__name__}: {exc}")
        except Exception:  # noqa: BLE001
            pass
        return False


def phase(state: Any) -> str | None:
    room = getattr(state, "_chat_room", None)
    return room.phase if room is not None else None


def waiting_for_reply(state: Any) -> bool:
    """A render is held until the reply in progress ends (``wait_for_job`` then answers at once)."""
    return phase(state) == "waiting"


def away(state: Any) -> bool:
    """The chat model is out for a render, or on its way back."""
    return phase(state) in ("unloading", "away", "reloading")


def verdict(state: Any, need_gb: float | None) -> str:
    """What happens to a render that needs ``need_gb`` now: ``fits``, ``chat-unloads``, ``short`` or ``unknown``."""
    from backend_service.helpers.render_need import room_verdict

    try:
        room = for_state(state)
        return room_verdict(need_gb, free_gb(), room.held_gb() if room.applies() else None, comfort_gb())
    except Exception:  # noqa: BLE001 - a verdict is a nicety
        return "unknown"
