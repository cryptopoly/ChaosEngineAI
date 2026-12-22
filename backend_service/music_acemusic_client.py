"""Backend side of ACE Music: start its local service, make a song over its HTTP API, stop it when idle.

``AceMusicService`` answers the same calls as ``music_client.MusicWorker`` (``request("load" | "generate")``,
``status``, ``busy``, ``stop``, ``stop_if_idle``), so ``music_runtime`` drives both the same way and gets the same
stage and step events. The service listens on 127.0.0.1 only, on a free port picked here, and runs as a child of the
backend. A cancel asks the service to stop the song and keeps the model loaded; if the song has not ended a few
seconds later the service is stopped. Each finished song is fetched as FLAC and then deleted from the service's own
song folder, so the Music Library keeps the only copy.
"""

from __future__ import annotations

import atexit
import contextlib
import json
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Iterator

from backend_service import music_acemusic_env as pack
from backend_service.music_client import MusicCancelled, MusicWorkerError

# The first start on a GPU compiles the language model's kernels: 2 minutes on an RTX 4090, the makers say 10 to 20.
LOAD_TIMEOUT_S = 1800.0
STALL_S = 300.0
TEXT_MAX = 4096  # description and lyrics together
TOKENS_PER_SECOND = 25.0
_POLL_S = 0.25
_STOP_SONG_S = 15.0
_STOP_SERVICE_S = 20.0
_ENDED = ("complete", "failed", "stopped", "paused")
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # loopback never goes through a proxy


def kill_tree(process: subprocess.Popen) -> None:
    """Stop a process and everything it started (the model processes hold the GPU memory)."""
    children: list[Any] = []
    try:
        import psutil  # noqa: PLC0415 - in the backend's base install

        children = psutil.Process(process.pid).children(recursive=True)
    except Exception:  # noqa: BLE001 - gone already, or psutil cannot read it
        pass
    try:
        process.terminate()
        process.wait(timeout=5)
    except Exception:  # noqa: BLE001 - kill whatever is left
        process.kill()
    for child in children:
        try:
            child.kill()
        except Exception:  # noqa: BLE001 - it ended with its parent
            pass


def flac_facts(path: Path) -> dict[str, Any]:
    """Sample rate, channels and length from a FLAC file's first metadata block."""
    with path.open("rb") as handle:
        head = handle.read(42)
    if len(head) < 42 or head[:4] != b"fLaC" or head[4] & 0x7F != 0:
        raise MusicWorkerError("ACE Music returned a file that is not FLAC audio.")
    packed = int.from_bytes(head[18:26], "big")
    rate, channels, samples = packed >> 44, ((packed >> 41) & 0x7) + 1, packed & 0xFFFFFFFFF
    return {"sample_rate": rate, "channels": channels, "duration_s": round(samples / rate, 2) if rate else None}


def plan_key(key: str | None) -> str | None:
    """``Bb major`` as the model's plan spells it (``B♭ major``); a sharp keeps its ``#``."""
    if not key:
        return None
    note, _, mode = key.partition(" ")
    return f"{note[0]}{note[1:].replace('b', '♭')} {mode}"


def _own_bytes(process: Any) -> int:
    try:  # Linux: working memory without mapped files, and pages several processes share counted once
        rollup = Path(f"/proc/{process.pid}/smaps_rollup").read_text(encoding="ascii")
        return next(int(line.split()[1]) * 1024 for line in rollup.splitlines() if line.startswith("Pss_Anon:"))
    except (OSError, StopIteration):
        return int(process.memory_full_info().uss)


class AceMusicService:
    def __init__(self) -> None:
        self._process: subprocess.Popen | None = None
        self._port = 0
        self._model: str | None = None
        self._lock = threading.Lock()
        self._heavy = 0
        self._count_lock = threading.Lock()
        self._last_used = time.monotonic()
        self.idle_minutes = 10.0
        self._log_path = pack.PACK_DIR / "service.log"
        threading.Thread(target=self._idle_watch, daemon=True).start()

    # -- lifecycle -----------------------------------------------------

    @property
    def pid(self) -> int | None:
        process = self._process
        return process.pid if process is not None and process.poll() is None else None

    def running(self) -> bool:
        return self.pid is not None

    def busy(self) -> bool:
        with self._count_lock:
            return self._heavy > 0

    @contextlib.contextmanager
    def job(self) -> Iterator[None]:
        """As ``MusicWorker.job``."""
        with self._count_lock:
            self._heavy += 1
        try:
            yield
        finally:
            with self._count_lock:
                self._heavy -= 1

    def stop(self) -> None:
        with self._lock:
            self._stop()

    def _stop(self) -> None:
        process, self._process, self._model = self._process, None, None
        if process is None:
            return
        if process.poll() is None:
            try:
                self._call("/api/shutdown", {}, timeout=3.0)
                process.wait(timeout=_STOP_SERVICE_S)
            except Exception:  # noqa: BLE001 - not answering: end it
                pass
        kill_tree(process)

    def stop_if_idle(self) -> bool:
        if self.busy() or not self.running():
            return False
        self.stop()
        return True

    def idle_expired(self, now: float | None = None) -> bool:
        if self._process is None or self.idle_minutes <= 0 or self.busy():
            return False
        return (now or time.monotonic()) - self._last_used > self.idle_minutes * 60

    def _idle_watch(self) -> None:
        while True:
            time.sleep(30)
            if self.idle_expired():
                self.stop()

    def status(self) -> dict[str, Any] | None:
        if not self.running():
            return None
        return {"model": self._model, "busy": self.busy(), "footprint_gb": self._footprint_gb()}

    def _footprint_gb(self) -> float | None:
        """Memory the service's programs hold themselves. The weights are read through file mappings that several of
        them share, so adding up resident sizes gave 30 GB where about 4 GB was really taken (RTX 4090, Linux)."""
        try:
            import psutil  # noqa: PLC0415

            root = psutil.Process(self.pid)
            return round(sum(_own_bytes(p) for p in [root, *root.children(recursive=True)]) / 1e9, 2)
        except Exception:  # noqa: BLE001 - a process that ended while being read
            return None

    # -- HTTP ----------------------------------------------------------

    def _call(self, path: str, body: dict[str, Any] | None = None, *, timeout: float = 30.0, raw: bool = False) -> Any:
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(f"http://127.0.0.1:{self._port}{path}", data=data,
                                         headers={"Content-Type": "application/json"})
        try:
            with _OPENER.open(request, timeout=timeout) as reply:
                content = reply.read()
        except urllib.error.HTTPError as exc:
            try:
                detail = json.loads(exc.read().decode("utf-8")).get("error")
            except Exception:  # noqa: BLE001 - not a JSON error reply
                detail = None
            raise MusicWorkerError(str(detail or f"ACE Music answered HTTP {exc.code}.")) from exc
        except OSError as exc:
            raise MusicWorkerError(f"ACE Music did not answer ({exc}). See {self._log_path}.") from exc
        return content if raw else json.loads(content.decode("utf-8") or "{}")

    # -- load ----------------------------------------------------------

    def _command(self, models: Path) -> list[str]:
        command = [str(pack.program()), "serve", "--port", str(self._port), "--models", str(models),
                   "--out", str(pack.songs_dir())]
        # MLX picks its 4-bit folder itself; on CUDA the folder downloaded for this card is named.
        return command if pack.lane() == "mlx" else [*command, "--precision", pack.language_model()[1]]

    def _load(self, variant: dict[str, Any], timeout: float, cancel_check: Callable[[], bool] | None) -> dict[str, Any]:
        from backend_service.inference._utils import _find_open_port

        with self._lock:
            if self.running() and self._model == variant["engineModel"]:
                return {"load_s": 0.0}
            self._stop()
            if not pack.is_installed():
                raise MusicWorkerError("The ACE Music pack is not installed. Install it from Music > Models.")
            models = pack.models_dir(variant)
            if models is None:
                raise MusicWorkerError(f"{variant['name']} is not downloaded yet. Download it from Music > Models.")
            pack.songs_dir().mkdir(parents=True, exist_ok=True)
            pack.write_settings()
            self._port = _find_open_port()
            started = time.monotonic()
            with open(self._log_path, "w", encoding="utf-8") as log:
                self._process = subprocess.Popen(self._command(models), stdin=subprocess.DEVNULL, stdout=log,
                                                 stderr=subprocess.STDOUT, env=pack.service_env(), cwd=str(pack.PACK_DIR))
            try:
                self._wait_ready(started + timeout, cancel_check)
            except BaseException:
                self._stop()
                raise
            self._model = variant["engineModel"]
            return {"load_s": round(time.monotonic() - started, 1), "footprint_gb": self._footprint_gb(),
                    "device": "gpu", "step_hook": True}

    def _wait_ready(self, deadline: float, cancel_check: Callable[[], bool] | None) -> None:
        while True:
            if cancel_check is not None and cancel_check():
                raise MusicCancelled("Cancelled.")
            if self._process is None or self._process.poll() is not None:
                raise MusicWorkerError(f"ACE Music stopped while loading. See {self._log_path}.{self._log_tail()}")
            if time.monotonic() > deadline:
                raise MusicWorkerError(f"ACE Music did not finish loading in time. See {self._log_path}.")
            try:
                readiness = self._call("/api/info", timeout=5.0).get("readiness")
            except MusicWorkerError:
                readiness = None  # the port opens a moment after the start
            if readiness == "ready":
                return
            if readiness == "failed":
                raise MusicWorkerError(f"ACE Music could not load its models. See {self._log_path}.{self._log_tail()}")
            time.sleep(0.5)

    def _log_tail(self) -> str:
        try:
            lines = [line.strip() for line in self._log_path.read_text(encoding="utf-8", errors="replace").splitlines()]
        except OSError:
            return ""
        last = next((line for line in reversed(lines) if line), "")
        return f" Last line: {last[:300]}" if last else ""

    # -- generate ------------------------------------------------------

    def _song(self, body: dict[str, Any], path: Path, *, offset: float, total: float, deadline: float,
              on_event: Callable[[dict[str, Any]], None] | None, cancel_check: Callable[[], bool] | None) -> dict[str, Any]:
        """One song: post it, follow its events, save its FLAC. ``offset`` and ``total`` place it in the whole job."""
        def tell(event: dict[str, Any]) -> None:
            if on_event is not None:
                on_event(event)

        song = str(self._call("/api/sessions", body)["id"])
        seen, last_event, cancelled_at = 0, time.monotonic(), None
        singing = False  # plan and score come first, as several small stages: one label for all of them
        problem = ""
        try:
            while True:
                now = time.monotonic()
                if cancelled_at is None and cancel_check is not None and cancel_check():
                    cancelled_at = now
                    self._call(f"/api/sessions/{song}/stop", {})
                if cancelled_at is not None and now - cancelled_at > _STOP_SONG_S:
                    self.stop()
                    raise MusicCancelled("Cancelled; ACE Music was stopped because the song did not end in time.")
                if now > deadline or now - last_event > STALL_S:
                    self.stop()
                    raise MusicWorkerError(f"ACE Music stopped making progress. See {self._log_path}.")
                page = self._call(f"/api/sessions/{song}/events?since={seen}")
                for event in page.get("events") or []:
                    seen, last_event = int(event["seq"]), now
                    kind = event.get("event")
                    if kind == "lm_progress" and event.get("stage") == "music":
                        if not singing:
                            singing = True
                            tell({"event": "stage", "stage": "diffusion"})
                        done = min(float(body["duration"]), float(event.get("tokens") or 0) / TOKENS_PER_SECOND)
                        tell({"event": "step", "step": int(offset + done), "total": int(total)})
                    elif kind == "stage_end" and event.get("stage") == "music":
                        tell({"event": "stage", "stage": "decode"})
                    elif kind in ("lm_progress", "metadata") and not singing:
                        tell({"event": "stage", "stage": "encode"})
                    elif kind == "error":
                        problem = str(event.get("message") or "")
                status = page.get("status")
                if status in _ENDED:
                    break
                time.sleep(_POLL_S)
            if cancelled_at is not None:
                raise MusicCancelled("Cancelled.")
            if status != "complete":
                raise MusicWorkerError(problem or f"ACE Music ended the song early ({status}).")
            tell({"event": "stage", "stage": "write"})
            path.write_bytes(self._call(f"/api/sessions/{song}/flac", timeout=120.0, raw=True))
            return {"path": str(path), "seed": body["seed"], **flac_facts(path)}
        finally:
            if self.running():
                try:
                    self._call("/api/library", {"action": "delete_song", "id": song})
                except MusicWorkerError:
                    pass  # a copy left in the pack's own song folder; never the user's library

    def _generate(self, payload: dict[str, Any], timeout: float,
                  on_event: Callable[[dict[str, Any]], None] | None,
                  cancel_check: Callable[[], bool] | None) -> dict[str, Any]:
        started = time.monotonic()
        lyrics = "" if payload.get("instrumental") else str(payload.get("lyrics") or "")
        caption = str(payload.get("caption") or "")
        seconds, count, seed = float(payload["seconds"]), int(payload.get("variations") or 1), int(payload["seed"])
        out_dir = Path(str(payload["out_dir"]))
        out_dir.mkdir(parents=True, exist_ok=True)
        tracks = []
        for index in range(count):
            body: dict[str, Any] = {"caption": caption, "lyrics": lyrics, "duration": seconds, "seed": seed + index,
                                    "abc": bool(payload.get("write_score"))}
            for name, value in (("bpm", payload.get("bpm")), ("keyscale", plan_key(payload.get("key"))),
                                ("timesignature", payload.get("time_signature"))):
                if value:
                    body[name] = value
            tracks.append(self._song(body, out_dir / f"track-{index + 1}.flac", offset=seconds * index,
                                     total=seconds * count, deadline=started + timeout, on_event=on_event,
                                     cancel_check=cancel_check))
        return {"ok": True, "tracks": tracks, "seconds": round(time.monotonic() - started, 1), "timings": {},
                "peak_footprint_gb": self._footprint_gb()}

    # -- the worker's call ---------------------------------------------

    def request(self, cmd: str, timeout: float = 120.0, *, on_event: Callable[[dict[str, Any]], None] | None = None,
                cancel_check: Callable[[], bool] | None = None, stall_limits: dict[str, float] | None = None,
                **payload: Any) -> dict[str, Any]:
        """``load`` or ``generate``, with the events and errors of ``MusicWorker.request``."""
        from backend_service.helpers.music import find_music_variant_by_engine_model

        variant = find_music_variant_by_engine_model(str(payload.get("model") or ""))
        if variant is None or cmd not in ("load", "generate"):
            raise MusicWorkerError(f"ACE Music cannot do '{cmd}' for {payload.get('model')!r}.")
        with self._count_lock:
            self._heavy += 1
        self._last_used = time.monotonic()
        try:
            if cmd == "load":
                return self._load(variant, timeout, cancel_check)
            if not self.running() or self._model != variant["engineModel"]:
                self._load(variant, LOAD_TIMEOUT_S, cancel_check)
            return self._generate(payload, timeout, on_event, cancel_check)
        finally:
            self._last_used = time.monotonic()
            with self._count_lock:
                self._heavy -= 1


_SERVICE: AceMusicService | None = None
_SERVICE_LOCK = threading.Lock()


def get_service() -> AceMusicService:
    global _SERVICE
    with _SERVICE_LOCK:
        if _SERVICE is None:
            _SERVICE = AceMusicService()
            atexit.register(_SERVICE.stop)
        return _SERVICE
