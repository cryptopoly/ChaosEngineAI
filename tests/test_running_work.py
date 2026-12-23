"""What a restart would end (SC-11): each kind of work is named while it runs and gone when it ends, and nothing starts a
thread or a child process without being on the list or named here with the reason why it is not."""

import ast
import importlib
import subprocess
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from fastapi.testclient import TestClient

from backend_service.app import create_app
from backend_service.helpers import running_work as rw
from backend_service.helpers.chat_room import in_use
from backend_service.helpers.job_queue import HEAVY_JOBS
from backend_service.progress import BENCHMARK_PROGRESS, IMAGE_PROGRESS

IDLE = {"replies": 0, "jobs": [], "waiting": 0, "downloads": [], "installs": [], "unchecked": []}


def state(replies=0, downloads=(), **more):
    return SimpleNamespace(active_requests=replies, download_status=lambda: list(downloads), **more)


def installs():
    return rw.running_work(state())["installs"]


def job(kind, label="", step=0, total=0):
    return {"kind": kind, "label": label, "step": step, "totalSteps": total}


def unfinished(**fields):
    return SimpleNamespace(done=threading.Event(), **fields)


# Every place that starts a thread, a timer or a child process that outlives one call, by what becomes of it when the
# backend restarts. A new one fails ``test_everything_that_starts_...``: put its record in ``running_work`` and its name
# in the first group, or its name below with the reason why nothing is lost.
STARTS = {
    "running_work names it: its own record, the shared job slot, a progress tracker, or the reply it belongs to": """
        agent:_run_tool_call_live state.replies:on_own_thread state.generation:_keep_going_start_guard
        keep_going.controller:KeepGoing._app_step keep_going.controller:KeepGoing._dispatch keep_going.controller:KeepGoing._schedule
        keep_going.rest:start_music mcp_bridge.jobs:JobStore.submit
        storyboard.ambience:start storyboard.assemble:_run storyboard.batch:Batch.start_thread storyboard.candidates:start
        storyboard.render_adapter:RenderManager.start storyboard.spoken:start
        image_runtime.mflux_engine:MfluxImageEngine._run ltx2_mlx_runtime:Ltx2MlxVideoEngine._run mlx_video_runtime:MlxVideoEngine._launch
        sdcpp_image_runtime:SdCppImageEngine._run_subprocess sdcpp_video_runtime:SdCppVideoEngine._run_subprocess
        video_upscale.jobs:UpscaleJobs.start video_upscale.pipeline:process_segment video_upscale.quality_worker:process_segment
        inference.controller:RuntimeController._run_converter inference.controller:RuntimeController._run_quality_probe
        inference.conversion_progress:run_watched
        state.downloads:_start_reserved state._helpers:_spawn_snapshot_download voice_clone:start_download voice_kokoro_onnx:start_download
        music_weight_copy:start helpers.model_move:start
        helpers.pack_install_job:PackInstallJob.start helpers.pack_install_job:PackInstallJob.run voice_env:_watermark_command
        voice_env:_stop_worker_with_old_packages
        mlx_video_wan_installer:_run_convert video_upscale.quality_addon:start_install video_upscale.quality_addon:_run
        routes.setup.embedding_model:start_install_embedding_model routes.setup.ffmpeg:_start routes.setup.gpu_bundle:start_install_gpu_bundle
        routes.setup.lipsync_score:install_lipsync_score routes.setup.llama_cuda:start_llama_cuda_install
        routes.setup._script_install_job:ScriptInstallJob.start routes.setup._script_install_job:run_install_script
        routes.setup.sdcpp:install_sdcpp routes.setup.splash:start_install routes.setup.system_install:start_job routes.setup.system_install:_run
        routes.setup.tensorfold_native:start_install
        routes.setup.torch_upgrade:start_upgrade_torch routes.setup.video_upscale:install_video_upscale
        routes.setup.vllm_venv:start_install_vllm routes.setup.vllm_venv:_run routes.setup.vllm_wsl:start_install_vllm_wsl
        routes.setup.wan_install:start_install_mlx_video_wan""",
    "a loaded engine or worker: its load and what it makes are named, between them it only waits": """
        inference.jsonrpc:JsonRpcProcess._running_worker inference.jsonrpc:_Worker.__init__
        inference.llama_cpp_engine:LlamaCppEngine.load_model inference.mtplx_engine:MtplxEngine.load_model
        inference.splash_engine:SplashEngine.load_model inference.tensorfold_engine:TensorFoldEngine.load_model
        inference.tensorfold_native_engine:TensorFoldNativeEngine.load_model inference.vllm_venv_engine:VllmVenvEngine.load_model
        inference.vllm_wsl_engine:VllmWslEngine.load_model
        music_acemusic_client:AceMusicService.__init__ music_acemusic_client:AceMusicService._load
        voice_client:VoiceWorker.__init__ voice_client:VoiceWorker._start warm_worker_client:WarmWorker._ensure_started""",
    "runs inside a worker process, not in the backend": """
        mlx_worker:serve mlx_worker_lifecycle:load_model music_worker:PeakSampler.__init__ music_worker:main voice_worker_torch:_ensure_server
        warm_worker_base:PeakSampler.__init__ warm_worker_base:serve""",
    "watches, measures or reads ahead: done again when it is next needed": """
        app:_lifespan app:_watch_parent_and_exit helpers.chat_room:ChatRoom._watch helpers.gguf_header:_schedule_flush
        helpers.hardware_class:_metal_info helpers.hf_stats:refresh_in_background helpers.settings:DataLocation.__init__
        helpers.step_watchdog:StepWatchdog.__enter__
        helpers.stop_on_cancel:stop_on_cancel
        inference.controller:RuntimeController.start_capability_probe mcp_bridge.progress:stream model_events:ModelEventLog._ensure_writer
        routes.diagnostics:_cached_dir_size state.__init__:ChaosEngineState._announce_backend_readiness_when_known
        state.__init__:ChaosEngineState._kick_library_scan storyboard.batch:_look_unless_stopped storyboard.look_check:studio_look_later
        storyboard.peaks:_decode_chunks storyboard.proxy:_queue video_runtime.warmup:start_torch_warmup""",
    "kept on disk and picked up after the restart": "lead.service:watch_kept keep_going.swap_run:keep_aside",
    "the restart itself, or another program that stays open": """
        routes.server:shutdown_server helpers.model_family_payload:_reveal_path_in_file_manager
        routes.html_challenges._helpers:_open_default_app storyboard.longrun:_spawn""",
}


def started_in_the_backend() -> set[str]:
    """``module:function`` for each ``Thread(``, ``Timer(`` and ``Popen(`` in ``backend_service``."""
    root = Path(rw.__file__).resolve().parents[1]
    found = set()

    def walk(node: ast.AST, module: str, inside: list[str], in_function: bool) -> None:
        for child in ast.iter_child_nodes(node):
            names, function = inside, in_function
            if not in_function and isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                names, function = [*inside, child.name], not isinstance(child, ast.ClassDef)
            if isinstance(child, ast.Call) and (getattr(child.func, "attr", None) or getattr(child.func, "id", None)) in ("Thread", "Timer", "Popen"):
                found.add(f"{module}:{'.'.join(names)}")
            walk(child, module, names, function)

    for path in root.rglob("*.py"):
        walk(ast.parse(path.read_text(encoding="utf-8")), ".".join(path.relative_to(root).with_suffix("").parts), [], False)
    return found


class RunningWorkTests(unittest.TestCase):
    def test_everything_that_starts_a_thread_or_a_process_is_on_the_list_or_has_its_reason(self) -> None:
        """Not seen: work handed to a thread pool or to ``asyncio``, and ``subprocess.run`` and its kind, which wait for
        the program inside a request or a thread that is itself listed."""
        listed = [name for names in STARTS.values() for name in names.split()]
        started = started_in_the_backend()
        self.assertEqual(sorted(started - set(listed)), [], "work a restart may end, see STARTS")
        self.assertEqual(sorted(set(listed) - started), [], "in STARTS, but it starts nothing now: renamed, moved or gone")
        self.assertEqual(len(listed), len(set(listed)), "a name stands in STARTS twice")

    def test_nothing_running(self) -> None:
        self.assertFalse(in_use())
        self.assertEqual(rw.running_work(state(downloads=[{"repo": "a/b", "state": "completed"}])), IDLE)

    def test_replies_and_downloads(self) -> None:
        found = rw.running_work(state(2, [{"repo": "a/b", "state": "downloading"}, {"repo": "c/d", "state": "failed"}]))
        self.assertEqual((found["replies"], found["downloads"]), (2, ["a/b"]))

    def test_a_render_is_named_once_with_its_step_and_the_jobs_behind_it_are_counted(self) -> None:
        IMAGE_PROGRESS.begin(run_label="Qwen-Image 2.1", total_steps=40)
        waiter = HEAVY_JOBS
        try:
            with HEAVY_JOBS.slot("image", "ui", "qwen-image"):
                ticket = waiter.enqueue("video", "ui", "ltx")
                try:
                    found = rw.running_work(state())
                finally:
                    waiter.cancel_waiting(ticket_id=ticket.id)
        finally:
            IMAGE_PROGRESS.finish()
        self.assertEqual([(row["kind"], row["label"], row["totalSteps"]) for row in found["jobs"]], [("image", "Qwen-Image 2.1", 40)])
        self.assertEqual(found["waiting"], 1)
        self.assertEqual(rw.running_work(state()), IDLE)

    def test_speech_an_upscale_and_a_benchmark_are_named_too(self) -> None:
        with HEAVY_JOBS.slot("voice", "ui", "speech"):
            self.assertEqual(rw.running_work(state())["jobs"], [job("voice", "speech")])
        BENCHMARK_PROGRESS.begin(run_label="Qwen3-8B", total_steps=0)
        try:
            self.assertEqual([found["kind"] for found in rw.running_work(state())["jobs"]], ["benchmark"])
        finally:
            BENCHMARK_PROGRESS.finish()

    def test_every_install_record_exists_reads_idle_and_is_seen_while_it_runs(self) -> None:
        for name, (module, attribute) in rw.INSTALL_JOBS.items():
            with self.subTest(name):
                record_of = getattr(importlib.import_module(module), attribute)
                self.assertNotIn(name, installs())
                record = record_of.to_dict()
                record.update({"running": True} if "running" in record else {"phase": "installing", "done": False})
                with mock.patch.object(type(record_of), "to_dict", return_value=record):
                    self.assertIn(name, installs())
                record.update({"running": False} if "running" in record else {"phase": "done", "done": True})
                with mock.patch.object(type(record_of), "to_dict", return_value=record):
                    self.assertNotIn(name, installs())

    def test_every_installer_that_starts_work_has_its_record_on_the_list(self) -> None:
        """The record that a line of ``STARTS`` promises: without it a restart ends the install without a word."""
        started = {name.split(":")[0] for names in STARTS.values() for name in names.split() if name.startswith("routes.setup.")}
        listed = {module.removeprefix("backend_service.") for module, _ in rw.INSTALL_JOBS.values()}
        # ``_other_installs`` reads the records of the first; of the second each engine keeps its own.
        self.assertEqual(started - listed, {"routes.setup.system_install", "routes.setup._script_install_job"})
        importlib.import_module("backend_service.routes.setup")
        from backend_service.routes.setup._script_install_job import ScriptInstallJob

        engines = {job.__module__.removeprefix("backend_service.") for job in ScriptInstallJob.__subclasses__()}
        self.assertEqual(len(engines), 4)
        self.assertEqual(engines - listed, set())

    def test_a_package_installed_inside_a_request_is_seen_through_its_process(self) -> None:
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)", "pip", "install"])
        try:
            self.assertEqual(installs(), ["pythonPackage"])
        finally:
            child.kill()
            child.wait()
        self.assertEqual(installs(), [])

    def test_a_film_export_and_a_projects_other_runs_are_named(self) -> None:
        from backend_service.storyboard import ambience, batch, candidates, render_adapter, spoken

        film = unfinished(out_path=Path("exports/harbour.mp4"), fraction=0.42)
        shots = unfinished(steps=[("s1", "still"), ("s2", "still"), ("s1", "clip")], _processed=1)
        runs = {
            candidates: unfinished(job=candidates.CandidateJob(id="c", projectId="p", refId="r", kind="character", count=4, prompt="", made=["a"])),
            spoken: unfinished(job=spoken.SpeakJob(id="s", projectId="p", total=9)),
            ambience: unfinished(job=ambience.AmbienceJob(id="a", projectId="p", total=2)),
        }
        with mock.patch.object(render_adapter.RENDERS, "current", film), mock.patch.dict(batch.BATCHES, {"b": shots}, clear=True):
            self.assertEqual(rw.running_work(state())["jobs"], [job("filmExport", "harbour.mp4, 42%"), job("shots", "", 2, 3)])
            film.done.set()
            shots.done.set()
            self.assertEqual(rw.running_work(state()), IDLE)
        for (module, run), named in zip(runs.items(), (job("castPictures", "", 2, 4), job("spokenLines", "", 1, 9), job("ambience", "", 1, 2))):
            with self.subTest(named["kind"]), mock.patch.dict(module.JOBS, {"j": run}, clear=True):
                self.assertEqual(rw.running_work(state())["jobs"], [named])
                run.done.set()
                self.assertEqual(rw.running_work(state()), IDLE)

    def test_a_projects_run_is_not_named_again_by_the_step_it_makes(self) -> None:
        from backend_service.storyboard import batch

        IMAGE_PROGRESS.begin(run_label="Qwen-Image 2.1", total_steps=40)
        try:
            with mock.patch.dict(batch.BATCHES, {"b": unfinished(steps=[("s1", "still")], _processed=0)}, clear=True), \
                    HEAVY_JOBS.slot("image", "storyboard", "still", batch="b"):
                self.assertEqual(rw.running_work(state())["jobs"], [job("shots", "", 1, 1)])
        finally:
            IMAGE_PROGRESS.finish()

    def test_a_model_load_and_the_pause_between_two_keep_going_turns_are_named(self) -> None:
        from backend_service.inference import RuntimeController
        from backend_service.keep_going.controller import KeepGoing
        from backend_service.keep_going.run import Run

        self.assertIsNone(RuntimeController()._inflight_load_key)
        loading = state(_loading_state={"modelName": "Qwen3-8B"}, runtime=SimpleNamespace(_inflight_load_key=None))
        self.assertEqual(rw.running_work(loading)["jobs"], [job("load", "Qwen3-8B")])
        self.assertEqual(rw.running_work(state(runtime=SimpleNamespace(_inflight_load_key="key")))["jobs"], [job("load")])

        controller = KeepGoing.__new__(KeepGoing)
        run = Run(id="r1", session_id="s", goal="Finish the\nharbour film", state="waiting")
        controller._runs = {"s": run, "old": Run(id="r2", session_id="old", state="stopped")}
        self.assertEqual(rw.running_work(state(_keep_going=controller))["jobs"], [job("keepGoing", "Finish the harbour film")])
        run.state = "stopped"
        self.assertEqual(rw.running_work(state(_keep_going=controller)), IDLE)

    def test_voice_downloads_and_the_music_weight_copy_are_named(self) -> None:
        from backend_service import music_weight_copy, voice_clone, voice_kokoro_onnx
        from backend_service.catalog.voice_models import VOICE_MODELS

        row = VOICE_MODELS[0]
        with mock.patch.dict(voice_clone._DOWNLOADS, {row["key"]: {"state": "downloading"}}, clear=True), \
                mock.patch.dict(voice_kokoro_onnx._status, {"state": "downloading"}), mock.patch.object(music_weight_copy, "is_running", return_value=True):
            self.assertEqual(rw.running_work(state()), {**IDLE, "downloads": [row["name"], "Kokoro"], "installs": ["musicCopy"]})
        with mock.patch.dict(voice_clone._DOWNLOADS, {row["key"]: {"state": "failed"}}, clear=True):
            self.assertEqual(rw.running_work(state()), IDLE)

    def test_a_record_that_moved_or_cannot_be_read_is_named_not_taken_for_idle(self) -> None:
        importlib.import_module("backend_service.voice_env")
        for where in (("backend_service.not_there", "_JOB"), ("backend_service.not_there.either", "_JOB"), ("backend_service.voice_env", "_GONE")):
            with self.subTest(where), mock.patch.dict(rw.INSTALL_JOBS, {"modelMove": where}):
                self.assertEqual(rw.running_work(state()), {**IDLE, "unchecked": ["modelMove"]})
        with mock.patch.dict(rw.INSTALL_JOBS, {"new": ("backend_service.mlx_video_wan_convert", "_JOB")}):
            sys.modules.pop("backend_service.mlx_video_wan_convert", None)
            self.assertEqual(rw.running_work(state()), IDLE)  # there, but nothing loaded it: it runs nothing
        broken = state(_keep_going=SimpleNamespace())
        self.assertEqual(rw.running_work(broken), {**IDLE, "unchecked": ["chat"]})

    def test_the_route_answers_and_an_error_is_not_read_as_idle(self) -> None:
        fake = SimpleNamespace(active_requests=1, download_status=lambda: [], runtime=mock.Mock(_inflight_load_key=None), settings={}, server_port=8876)
        client = TestClient(create_app(state=fake, api_token="app-token"), raise_server_exceptions=False)
        client.headers.update({"Authorization": "Bearer app-token"})
        self.assertEqual(client.get("/api/running-work").json(), {**IDLE, "replies": 1})
        fake.download_status = mock.Mock(side_effect=OSError("disk"))
        self.assertEqual(client.get("/api/running-work").json(), {**IDLE, "replies": 1, "unchecked": ["downloads"]})


if __name__ == "__main__":
    unittest.main()
