"""The speech GPU add-on and CUDA rows (D-70 Phase 6, FU-149): install commands per OS, catalog rows, routing,
the PerTh note in the AI tag, and the GPU worker's pure parts. Nothing here runs on a GPU; the RTX 4090 session
does (ProjectHub progress/plans/rtx4090-test.md section 2)."""

from __future__ import annotations

import base64
import io
import importlib
import os
import sys
import tempfile
import types
import unittest
import wave
from pathlib import Path
from unittest import mock

import numpy  # noqa: F401 - loaded before any sys.modules patch

from backend_service import voice_clone, voice_clone_safety, voice_env, voice_gpu, voice_library, voice_speak
from backend_service import voice_worker_torch as wt
from backend_service.catalog import voice_models, voice_models_cuda

CUDA_KEYS = ["chatterbox-turbo-cuda", "chatterbox-mtl-cuda", "voxcpm2-cuda", "orpheus-3b-gguf"]


def make_wav(rate: int = 24_000) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(b"\x10\x00" * 2400)
    return buffer.getvalue()


class ChatterboxPinTests(unittest.TestCase):
    def test_chatterbox_is_pinned_to_an_upstream_commit_that_has_the_v3_model(self) -> None:
        # PyPI's chatterbox-tts 0.1.7 has no `t3_model` argument, so Multilingual V3 failed with
        # "from_local() got an unexpected keyword argument 't3_model'" until the pin moved to the repository.
        self.assertRegex(voice_env.CHATTERBOX_REF, r"^[0-9a-f]{40}$")
        self.assertIn(voice_env.CHATTERBOX_REF, voice_env.CHATTERBOX_PACKAGE)
        self.assertTrue(voice_env.CHATTERBOX_PACKAGE.startswith("chatterbox-tts @ https://github.com/resemble-ai/chatterbox/"))
        self.assertIn(voice_env.CHATTERBOX_PACKAGE, voice_env.SPEECH_GPU_NO_DEPS)
        worker = Path(__file__).resolve().parents[1] / "backend_service" / "voice_worker_torch.py"
        self.assertIn('t3_model="v3"', worker.read_text(encoding="utf-8"))


class InstallTests(unittest.TestCase):
    def test_commands_install_cuda_torch_then_the_hand_picked_set_then_the_models_without_deps(self) -> None:
        commands = voice_env.speech_gpu_commands("/venv/bin/python")
        self.assertEqual(commands[0], ["/venv/bin/python", "-m", "pip", "install", "torch==2.9.1", "torchaudio==2.9.1",
                                       "--index-url", "https://download.pytorch.org/whl/cu128"])
        self.assertEqual(commands[1][:4], ["/venv/bin/python", "-m", "pip", "install"])
        self.assertEqual(commands[2], ["/venv/bin/python", "-m", "pip", "install", "--no-deps", "--force-reinstall", voice_env.CHATTERBOX_PACKAGE, "voxcpm==2.0.3"])
        self.assertEqual(commands[3][:6], ["/venv/bin/python", "-m", "pip", "install", "--target", str(voice_env.qwen_site_dir())])
        self.assertEqual(commands[4][:3], ["/venv/bin/python", "-I", "-c"])
        self.assertIn("torch.cuda.is_available()", commands[4][3])
        names = " ".join(commands[1]).lower()
        for unwanted in ("gradio", "funasr", "modelscope", "datasets", "matplotlib", "pykakasi", "vllm"):
            self.assertNotIn(unwanted, names)
        self.assertTrue(all(isinstance(part, str) for command in commands for part in command))  # list form only

    def test_kaldifst_is_pinned_to_a_release_with_a_windows_wheel(self) -> None:
        # wetext asks for any kaldifst; 1.9.1 shipped without a Windows wheel and its source build failed, so the
        # add-on's install stopped on a fresh Windows PC (RTX 4090 run, 2026-11-20).
        self.assertIn("kaldifst==1.9.0", voice_env.SPEECH_GPU_PACKAGES)
        self.assertIn("kaldifst==1.9.0", voice_env.speech_gpu_commands("/venv/bin/python")[1])

    def test_the_import_check_covers_every_listed_family(self) -> None:
        # Chatterbox-Turbo, Chatterbox V3 (its Japanese stand-in), VoxCPM2 (the class the worker loads), the PerTh
        # watermark, and onnxruntime for Orpheus's SNAC decoder.
        check = voice_env.speech_gpu_commands("/venv/bin/python")[4][3]
        for module in ("chatterbox.tts_turbo", "chatterbox.mtl_tts", "from voxcpm import VoxCPM", "perth", "fugashi",
                       "unidic_lite", "onnxruntime"):
            self.assertIn(module, check)

    def test_two_cloning_downloads_install_the_watermark_one_at_a_time(self) -> None:
        # Three cloning rows downloaded together each ran pip for AudioSeal; on Windows one failed with WinError 32.
        import threading

        inside, most = [0], [0]
        guard = threading.Lock()

        def slow_install(cancel: object) -> None:
            with guard:
                inside[0] += 1
                most[0] = max(most[0], inside[0])
            threading.Event().wait(0.2)
            with guard:
                inside[0] -= 1

        with mock.patch.object(voice_env, "_install_watermark", side_effect=slow_install):
            threads = [threading.Thread(target=voice_env.install_watermark) for _ in range(3)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        self.assertEqual(most[0], 1)

    def test_windows_path_uses_the_venv_python(self) -> None:
        commands = voice_env.speech_gpu_commands(r"C:\Users\x\.chaosengine\voice-venv\Scripts\python.exe")
        self.assertTrue(all(c[0].endswith("python.exe") for c in commands))

    def test_supported_only_on_windows_or_linux_x86_with_an_nvidia_gpu(self) -> None:
        cases = [
            ("mlx", True, "x86_64", False),
            ("portable", False, "x86_64", False),
            ("portable", True, "aarch64", False),
            ("portable", True, "AMD64", True),
            ("portable", True, "x86_64", True),
        ]
        for lane, gpu, machine, expected in cases:
            with self.subTest(lane=lane, gpu=gpu, machine=machine), \
                    mock.patch.object(voice_env, "lane", return_value=lane), \
                    mock.patch.object(voice_env, "has_nvidia_gpu", return_value=gpu), \
                    mock.patch.object(voice_env.platform, "machine", return_value=machine):
                ok, why = voice_env.speech_gpu_supported()
                self.assertEqual(ok, expected)
                self.assertEqual(bool(why), not expected)

    def test_the_install_job_runs_the_add_on_commands_only_when_asked(self) -> None:
        ran: list[list[str]] = []
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(voice_env, "VOICE_VENV_DIR", Path(tmp)), \
                mock.patch.object(voice_env, "_MARKER", Path(tmp) / "m.json"), \
                mock.patch.object(voice_env, "lane", return_value="portable"), \
                mock.patch.object(voice_env, "has_nvidia_gpu", return_value=True), \
                mock.patch.object(voice_env.platform, "machine", return_value="x86_64"), \
                mock.patch.object(voice_env, "venv_python", return_value=Path(tmp) / "py"), \
                mock.patch.object(voice_env, "_run", side_effect=lambda c: ran.append(c)), \
                mock.patch("backend_service.voice_kokoro_onnx.is_installed", return_value=True), \
                mock.patch("huggingface_hub.hf_hub_download"):
            (Path(tmp) / "py").write_text("")  # the venv's python; _run is mocked
            python = str(Path(tmp) / "py")
            voice_env._run_install(["speech-gpu"])
            self.assertEqual(voice_env.job_status()["phase"], "done", voice_env.job_status()["error"])
            for command in voice_env.speech_gpu_commands(python):
                self.assertIn(command, ran)
            ran.clear()
            voice_env._run_install([])
            self.assertNotIn(voice_env.speech_gpu_commands(python)[0], ran)

    def test_runtime_offers_the_add_on_only_with_a_gpu(self) -> None:
        from backend_service import voice_runtime

        for gpu in (True, False):
            with mock.patch.object(voice_env, "lane", return_value="portable"), \
                    mock.patch.object(voice_env, "has_nvidia_gpu", return_value=gpu), \
                    mock.patch.object(voice_env.platform, "machine", return_value="x86_64"):
                ids = [e["id"] for e in voice_runtime.get_voice_capabilities()["extras"]]
            self.assertEqual("speech-gpu" in ids, gpu)


class CatalogTests(unittest.TestCase):
    def test_rows_are_pinned_list_their_files_and_say_which_add_their_own_watermark(self) -> None:
        for key in CUDA_KEYS:
            row = voice_models.voice_model(key)
            self.assertEqual(row["lanes"], ["cuda"])
            self.assertRegex(row["revision"], r"^[0-9a-f]{40}$")
            self.assertTrue(row["files"])
            self.assertIn(row["licence"]["id"], ("mit", "apache-2.0"))
            # Measured on the RTX 4090 through the app (FU-360), with the GPU needs voice_gpu checks.
            self.assertEqual(row["estimates"]["basis"], "measured")
            self.assertIn("RTX 4090", row["estimates"]["measuredOn"])
            self.assertGreater(row["minVramGb"], row["estimates"]["peakGb"])
            # PyTorch's CUDA 12.8 wheels start at Volta; Orpheus runs in llama-server, which has no such floor.
            self.assertEqual(row.get("minComputeCap"), 7.0 if row["engine"] == "torch" else None)
        self.assertEqual(voice_models.voice_model("chatterbox-turbo-cuda")["builtinWatermark"], "perth")
        self.assertEqual(voice_models.voice_model("chatterbox-mtl-cuda")["builtinWatermark"], "perth")
        self.assertIsNone(voice_models.voice_model("voxcpm2-cuda")["builtinWatermark"])
        self.assertIn("t3_mtl23ls_v3.safetensors", voice_models.voice_model("chatterbox-mtl-cuda")["files"])
        self.assertEqual(voice_models.voice_model("orpheus-3b-gguf")["engine"], "llama-gguf")
        self.assertFalse(voice_models.voice_model("orpheus-3b-gguf")["capabilities"]["clone"])

    def test_measured_cuda_rows_are_offered_on_a_pc_and_never_on_a_mac(self) -> None:
        for key in CUDA_KEYS:
            self.assertTrue(voice_models.voice_model(key)["listed"])
        with mock.patch.object(voice_env, "lane", return_value="mlx"):
            self.assertFalse(any("cuda" in r["lanes"] for r in voice_models.listed_models()))
        with mock.patch.object(voice_env, "lane", return_value="portable"):
            self.assertTrue(set(CUDA_KEYS) <= {r["key"] for r in voice_models.listed_models()})
        # The cloning rows join the clone picker; the default stays Qwen3-TTS 1.7B Base.
        clone_keys = {r["key"] for r in voice_models.CLONE_MODELS}
        self.assertTrue({"chatterbox-turbo-cuda", "chatterbox-mtl-cuda", "voxcpm2-cuda"} <= clone_keys)
        self.assertNotIn("orpheus-3b-gguf", clone_keys)
        self.assertEqual(voice_models.clone_model("")["key"], voice_models.DEFAULT_CLONE_MODEL)

    def test_a_small_gpu_gets_the_reason_instead_of_the_row(self) -> None:
        from backend_service import voice_gpu

        row = voice_models.voice_model("voxcpm2-cuda")
        with mock.patch.object(voice_gpu, "compute_capability", return_value=8.9), \
                mock.patch.object(voice_gpu, "vram_total_gb", return_value=4.0):
            self.assertEqual(voice_gpu.facts(row)["kind"], "memory")
        with mock.patch.object(voice_gpu, "compute_capability", return_value=6.1), \
                mock.patch.object(voice_gpu, "vram_total_gb", return_value=24.0):
            self.assertEqual(voice_gpu.facts(row)["kind"], "compute")

    def test_the_4090_session_switch_lists_them(self) -> None:
        with mock.patch.dict(os.environ, {"CHAOSENGINE_VOICE_UNMEASURED": "1"}):
            fresh = importlib.reload(voice_models)
            try:
                self.assertTrue(all(fresh.voice_model(k)["listed"] for k in CUDA_KEYS))
            finally:
                os.environ.pop("CHAOSENGINE_VOICE_UNMEASURED", None)
                importlib.reload(voice_models)
                importlib.reload(voice_models_cuda)

    def test_readiness_uses_the_listed_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            self.assertFalse(voice_clone.weights_ready(path, ["a.gguf"]))
            (path / "a.gguf").write_text("x")
            self.assertTrue(voice_clone.weights_ready(path, ["a.gguf"]))


class RoutingTests(unittest.TestCase):
    def _gpu_box(self):
        rows = [dict(r, listed=True) for r in voice_models.VOICE_MODELS]
        return [
            mock.patch.object(voice_models, "listed_models", return_value=rows),
            mock.patch.object(voice_env, "lane", return_value="portable"),
            mock.patch.object(voice_env, "speech_lanes", return_value=["cuda"]),
            mock.patch.object(voice_env, "is_installed", return_value=True),
            # The box this test describes has a 24 GB NVIDIA card, whatever machine runs it (a 7 GB Mac runner failed
            # the VoxCPM2 fit check on the memory it read from itself).
            mock.patch.object(voice_gpu, "compute_capability", return_value=8.9),
            mock.patch.object(voice_gpu, "vram_total_gb", return_value=24.0),
            mock.patch.object(voice_clone, "snapshot_dir", side_effect=lambda row: Path("/snap") / row["key"] if "cuda" in row["lanes"] else None),
            mock.patch.object(voice_clone, "companion_file", return_value=Path("/c/onnx/decoder_model.onnx")),
            mock.patch("backend_service.inference.binaries._resolve_llama_server", return_value="/bin/llama-server"),
        ]

    def test_a_gpu_box_runs_the_cuda_row_of_each_family(self) -> None:
        patches = self._gpu_box()
        for patch in patches:
            patch.start()
        try:
            turbo = voice_speak.build_plan("chatterbox-turbo")
            orpheus = voice_speak.build_plan("orpheus:zoe")
            design = voice_speak.build_plan("design", style="A calm man", model_key="voxcpm2-cuda")
            mtl = voice_speak.build_plan("chatterbox", language="fr")
        finally:
            for patch in reversed(patches):
                patch.stop()
        self.assertEqual((turbo.model_key, turbo.engine, turbo.extra["device"]), ("chatterbox-turbo-cuda", "torch", "cuda"))
        self.assertEqual(orpheus.engine, "llama-gguf")
        self.assertEqual(orpheus.extra["gguf"], str(Path("/snap") / "orpheus-3b-gguf" / "orpheus-3b-0.1-ft-Q8_0.gguf"))
        self.assertEqual(orpheus.extra["snacDecoderPath"], str(Path("/c/onnx/decoder_model.onnx")))
        self.assertEqual(orpheus.extra["llamaServerPath"], "/bin/llama-server")
        self.assertEqual(orpheus.tag_style, "angle")
        self.assertEqual(design.extra["instruct"], "A calm man")
        self.assertEqual((mtl.model_key, mtl.extra["language"]), ("chatterbox-mtl-cuda", "fr"))
        self.assertNotIn("defaultVoicePath", mtl.extra)  # conds.pt is in the upstream folder

    def test_cloning_is_open_on_a_gpu_box_and_closed_without_one(self) -> None:
        with mock.patch.object(voice_env, "speech_lanes", return_value=["cuda"]):
            self.assertTrue(voice_clone.available_here())
            self.assertTrue(voice_clone.runs_here(voice_models.voice_model("voxcpm2-cuda")))
            self.assertFalse(voice_clone.runs_here(voice_models.voice_model("voxcpm2")))
        with mock.patch.object(voice_env, "speech_lanes", return_value=[]):
            self.assertFalse(voice_clone.available_here())

    def test_speech_lanes(self) -> None:
        with mock.patch.object(voice_env, "lane", return_value="mlx"):
            self.assertEqual(voice_env.speech_lanes(), ["mlx"])
        with mock.patch.object(voice_env, "lane", return_value="portable"), \
                mock.patch.object(voice_env, "speech_gpu_installed", return_value=True), \
                mock.patch.object(voice_env, "speech_gpu_supported", return_value=(True, "")):
            self.assertEqual(voice_env.speech_lanes(), ["cuda"])
        with mock.patch.object(voice_env, "lane", return_value="portable"), \
                mock.patch.object(voice_env, "speech_gpu_installed", return_value=False):
            self.assertEqual(voice_env.speech_lanes(), [])


class PerthTagTests(unittest.TestCase):
    def test_cloned_speech_on_a_perth_row_records_both_marks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(voice_env, "VOICE_DATA_DIR", Path(tmp)):
            sample = Path(tmp) / "s.m4a"
            sample.write_bytes(b"x")
            voice = voice_clone.create_voice(
                speaker_name="Dan", basis="own", name="Me", sample_audio=sample, sample_ext=".m4a", sample_text=None,
                permission_confirmed=True, origin="ui", transcribe=mock.Mock(return_value={"text": "Hello there.", "durationS": 9.0}),
            )
            row = dict(voice_models.voice_model("chatterbox-turbo-cuda"), listed=True)
            worker = mock.Mock()
            worker.request.return_value = {"wavB64": base64.b64encode(make_wav()).decode(), "seconds": 0.1}
            with mock.patch.object(voice_clone, "CLONE_MODELS", [row]), mock.patch.object(voice_models, "CLONE_MODELS", [row]), \
                    mock.patch.object(voice_clone, "snapshot_dir", return_value=Path(tmp)), \
                    mock.patch.object(voice_clone, "available_here", return_value=True), \
                    mock.patch.object(voice_env, "is_installed", return_value=True), \
                    mock.patch.object(voice_env, "watermark_installed", return_value=True), \
                    mock.patch("backend_service.voice_client.get_worker", return_value=worker), \
                    mock.patch.object(voice_clone_safety, "apply_watermark", return_value=True) as mark:
                item = voice_clone.speak(voice["id"], "Hello.", "chatterbox-turbo-cuda", origin="ui")
            mark.assert_called_once()
            tag = voice_clone_safety.read_wav_tag(voice_library.audio_path(item["id"]))
            self.assertEqual(tag["builtinWatermark"], "perth")
            self.assertEqual(tag["watermark"], "audioseal-0.2.1:CE5A")
            self.assertEqual(worker.request.call_args.kwargs["engine"], "torch")

    def test_speed_or_pitch_drops_the_perth_claim_but_keeps_audioseal(self) -> None:
        # RTX 4090 run: PerTh read 1.0 on a plain Chatterbox clip and 0.0 after speed 1.3 and pitch +2,
        # while AudioSeal still read 1.0. The tag must not claim a mark that is gone.
        wav = make_wav()
        row = dict(voice_models.voice_model("chatterbox-turbo-cuda"), listed=True)
        with mock.patch.object(voice_clone_safety, "apply_watermark", return_value=True):
            plain = voice_clone_safety.read_wav_bytes_tag(voice_clone.mark_cloned(wav, row, "v1")) \
                if hasattr(voice_clone_safety, "read_wav_bytes_tag") else None
            shifted_bytes = voice_clone.mark_cloned(wav, row, "v1", altered=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "s.wav"
            path.write_bytes(shifted_bytes)
            tag = voice_clone_safety.read_wav_tag(path)
        self.assertNotIn("builtinWatermark", tag)
        self.assertEqual(tag["watermark"], "audioseal-0.2.1:CE5A")
        if plain is not None:
            self.assertEqual(plain["builtinWatermark"], "perth")


class GpuWorkerTests(unittest.TestCase):
    def test_orpheus_prompt_codes_and_snac_layers(self) -> None:
        self.assertEqual(wt.orpheus_prompt([1, 2]), [128259, 1, 2, 128009, 128260, 128261, 128257])
        frame = [wt.AUDIO_TOKEN_BASE + slot * wt.CODEBOOK + value for slot, value in enumerate([10, 11, 12, 13, 14, 15, 16])]
        tokens = [128000, *frame, *frame, wt.AUDIO_TOKEN_BASE + 5]  # a text token, two frames, a partial frame
        codes = wt.codes_from_tokens(tokens)
        self.assertEqual(codes, [10, 11, 12, 13, 14, 15, 16] * 2)
        self.assertEqual(wt.snac_layers(codes), ([10, 10], [11, 14, 11, 14], [12, 13, 15, 16, 12, 13, 15, 16]))

    def test_llama_server_command_is_local_and_list_form(self) -> None:
        command = wt.server_command("/bin/llama-server", "/m/o.gguf", 41234)
        self.assertEqual(command[:3], ["/bin/llama-server", "--model", "/m/o.gguf"])
        self.assertIn("127.0.0.1", command)
        self.assertEqual(command[command.index("--port") + 1], "41234")

    def test_the_orpheus_server_takes_a_per_start_key(self) -> None:
        # B1369: without a key any local program or web page could use the Orpheus llama-server.
        started: dict = {}

        class _Proc:
            def __init__(self, command, **kwargs):
                started.update(command=command, env=kwargs.get("env") or {})

            def poll(self):
                return None

        class _Reply:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        sent: list = []

        def _urlopen(request, timeout=None):
            if not isinstance(request, str):
                sent.append(request)
                reply = mock.Mock()
                reply.__enter__ = lambda s: s
                reply.__exit__ = lambda s, *e: False
                reply.read.return_value = b'{"tokens": [1]}'
                return reply
            return _Reply()

        with mock.patch.object(wt.subprocess, "Popen", _Proc), mock.patch.object(wt.urllib.request, "urlopen", _urlopen):
            port = wt._ensure_server("/bin/llama-server", "/m/o.gguf")
            key = started["env"]["LLAMA_API_KEY"]
            self.assertTrue(key)
            self.assertNotIn(key, started["command"])
            wt._post(port, "/tokenize", {"content": "x"})
        try:
            self.assertEqual(sent[0].get_header("Authorization"), f"Bearer {key}")
        finally:
            wt._server.update({"gguf": None, "process": None, "port": None, "key": None})

    def test_chatterbox_and_voxcpm_arguments(self) -> None:
        model = mock.Mock(sr=24_000)
        model.generate.return_value = [0.0, 0.1]
        wt.chatterbox_call(model, {"family": "chatterbox", "text": "Bonjour.", "language": "fr", "expression": 0.8,
                                   "guidance": 0.2, "refAudioPath": "/clip.wav"})
        self.assertEqual(model.generate.call_args.kwargs, {"audio_prompt_path": "/clip.wav", "language_id": "fr",
                                                           "exaggeration": 0.8, "cfg_weight": 0.2, "temperature": 0.8})
        vox = mock.Mock()
        vox.tts_model.sample_rate = 48_000
        vox.generate.return_value = [0.0]
        _samples, rate = wt.voxcpm_call(vox, {"text": "Hi.", "instruct": "A calm woman"})
        self.assertEqual((vox.generate.call_args.kwargs["text"], rate), ("(A calm woman)Hi.", 48_000))
        wt.voxcpm_call(vox, {"text": "Hi.", "refAudioPath": "/c.wav", "refText": "Hello", "mode": "exact"})
        self.assertEqual(vox.generate.call_args.kwargs["prompt_wav_path"], "/c.wav")
        self.assertEqual(vox.generate.call_args.kwargs["reference_wav_path"], "/c.wav")
        wt.voxcpm_call(vox, {"text": "Hi.", "refAudioPath": "/c.wav", "mode": "steered", "instruct": "cheerful"})
        self.assertNotIn("prompt_wav_path", vox.generate.call_args.kwargs)
        self.assertEqual(vox.generate.call_args.kwargs["text"], "(cheerful)Hi.")
        with self.assertRaisesRegex(ValueError, "does not clone"):
            wt.orpheus_call({"refAudioPath": "/c.wav", "text": "x"})

    def test_the_built_in_voice_is_back_after_a_cloned_sentence_also_after_an_error(self) -> None:
        # chatterbox-tts stores the sample's voice on the model (``prepare_conditionals`` sets ``conds``) and speaks a
        # request without a sample with whatever is stored: a person's voice, with no permission step and no label.
        class Model:
            sr = 24_000

            def __init__(self) -> None:
                self.conds = "built-in"
                self.spoke: list[str] = []
                self.fails = False

            def generate(self, _text: str, audio_prompt_path: str | None = None, **_kwargs: object) -> list[float]:
                if audio_prompt_path:
                    self.conds = audio_prompt_path
                if self.fails:
                    raise RuntimeError("CUDA out of memory")
                self.spoke.append(self.conds)
                return [0.0]

        for family in ("chatterbox-turbo", "chatterbox"):
            with self.subTest(family=family):
                model = Model()
                plain, clone = {"family": family, "text": "Hi."}, {"family": family, "text": "Hi.", "refAudioPath": "/a.wav"}
                for request in (plain, clone, clone, plain):
                    wt.chatterbox_call(model, request)
                self.assertEqual(model.spoke, ["built-in", "/a.wav", "/a.wav", "built-in"])
                model.fails = True
                with self.assertRaises(RuntimeError):
                    wt.chatterbox_call(model, clone)
                model.fails = False
                wt.chatterbox_call(model, plain)
                self.assertEqual(model.spoke[-1], "built-in")

    def test_voxcpm_without_a_c_compiler_loads_without_its_speed_up_and_says_what_to_install(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            header = Path(folder) / "Python.h"

            def note(system: str = "Linux", have: tuple[str, ...] = (), environ: dict[str, str] | None = None) -> str | None:
                return wt.voxcpm_compiler_note(system, environ or {}, lambda name: f"/bin/{name}" if name in have else None, folder)

            self.assertIn("build-essential", note() or "")
            self.assertIn("python3-dev", note(have=("gcc",)) or "")  # a compiler, but no Python.h
            header.touch()
            self.assertIn("build-essential", note() or "")
            for ready in ({"have": ("gcc",)}, {"have": ("clang",)}, {"environ": {"CC": "/opt/cc"}}):
                self.assertIsNone(note(**ready), ready)
            header.unlink()
            for system in ("Windows", "Darwin"):
                self.assertIsNone(note(system))

        loaded: list[dict] = []

        class VoxCPM:
            tts_model = types.SimpleNamespace(sample_rate=48_000)

            def __init__(self, **options: object) -> None:
                loaded.append(options)

            def generate(self, **_options: object) -> list[float]:
                return [0.0]

        from backend_service import voice_worker

        request = {"engine": "torch", "family": "voxcpm2", "source": "/s", "text": "Hi.", "instruct": "A calm man", "device": "cpu"}
        with mock.patch.dict(sys.modules, {"voxcpm": types.SimpleNamespace(VoxCPM=VoxCPM)}):
            for missing in ("no compiler", None):
                wt.unload()
                with mock.patch.object(wt, "voxcpm_compiler_note", return_value=missing):
                    replies = [voice_worker.synthesize(request) for _ in range(2)]
                self.assertEqual([reply.get("note") for reply in replies], [missing, missing])
                # Orpheus runs in llama-server and leaves VoxCPM2 loaded: the note is not about its sentence.
                with mock.patch.object(wt, "orpheus_call", return_value=([0.0], 24_000)):
                    reply = voice_worker.synthesize({"engine": "llama-gguf", "family": "orpheus", "source": "/o", "text": "Hi."})
                self.assertIsNone(reply.get("note"))
            wt.unload()
        self.assertEqual([options.get("optimize", True) for options in loaded], [False, True])
        # Another model on the same worker does not carry the note on.
        self.assertIsNone(wt.load_note())

    def test_the_worker_sends_gpu_engines_to_the_gpu_module(self) -> None:
        from backend_service import voice_worker

        with mock.patch.object(wt, "synthesize", return_value=([0.0] * 240, 24_000)) as gpu, \
                mock.patch.object(voice_worker, "_load_tts") as mlx:
            reply = voice_worker.synthesize({"engine": "torch", "family": "chatterbox-turbo", "source": "/s", "text": "Hi."})
        gpu.assert_called_once()
        mlx.assert_not_called()
        self.assertEqual(reply["sampleRate"], 24_000)


if __name__ == "__main__":
    unittest.main()


class ReferenceAudioTests(unittest.TestCase):
    """RTX 4090 run: a cloned voice saved from an .m4a memo failed in Chatterbox with audioread's NoBackendError,
    because chatterbox-tts and voxcpm read the sample with librosa/soundfile, which cannot decode AAC on Windows."""

    def setUp(self) -> None:
        wt._ref_wavs.clear()

    def test_wav_and_flac_pass_through_untouched(self) -> None:
        decode = mock.Mock()
        self.assertEqual(wt.readable_audio("/s/a.wav", decode=decode), "/s/a.wav")
        self.assertEqual(wt.readable_audio("/s/a.FLAC", decode=decode), "/s/a.FLAC")
        decode.assert_not_called()

    def test_an_m4a_sample_is_decoded_once_to_a_wav(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sample = Path(tmp) / "memo.m4a"
            sample.write_bytes(b"not really aac")
            decode = mock.Mock(side_effect=lambda src, out: Path(out).write_bytes(b"RIFF"))
            first = wt.readable_audio(str(sample), decode=decode)
            second = wt.readable_audio(str(sample), decode=decode)
        self.assertTrue(first.endswith(".wav"))
        self.assertEqual(first, second)
        decode.assert_called_once()
        self.assertEqual(decode.call_args.args[0], str(sample))

    def test_chatterbox_and_voxcpm_get_the_readable_path(self) -> None:
        captured: dict[str, dict] = {}

        class Model:
            sr = 24000

            def generate(self, text, **kwargs):
                captured["chatterbox"] = kwargs
                return [0.0, 0.0]

        class Vox:
            def generate(self, **kwargs):
                captured["voxcpm"] = kwargs
                return [0.0, 0.0]

        with mock.patch.object(wt, "readable_audio", return_value="/tmp/memo.wav") as readable:
            wt.chatterbox_call(Model(), {"text": "Hi.", "refAudioPath": "/v/memo.m4a"})
            wt.voxcpm_call(Vox(), {"text": "Hi.", "refAudioPath": "/v/memo.m4a", "refText": "Hello", "mode": "exact"})
        self.assertEqual(captured["chatterbox"]["audio_prompt_path"], "/tmp/memo.wav")
        self.assertEqual(captured["voxcpm"]["reference_wav_path"], "/tmp/memo.wav")
        self.assertEqual(captured["voxcpm"]["prompt_wav_path"], "/tmp/memo.wav")
        self.assertEqual(readable.call_count, 2)


class Float32LoudnessTests(unittest.TestCase):
    """RTX 4090 run: under NumPy 2, chatterbox-tts 0.1.7's loudness step turned the sample into float64 and every
    cloned Turbo voice failed with "expected scalar type Float but found Double"."""

    def test_the_wrapped_norm_loudness_returns_float32(self) -> None:
        import numpy as np

        class Model:
            def norm_loudness(self, wav, sr, target_lufs=-27):
                return wav * np.float64(1.5)  # what pyloudnorm's float64 gain does under NumPy 2

        model = Model()
        wt.keep_float32_loudness(model)
        out = model.norm_loudness(np.ones(4, dtype=np.float32), 24000)
        self.assertEqual(out.dtype, np.float32)
        self.assertTrue(np.allclose(out, 1.5))

    def test_wrapping_twice_does_not_stack(self) -> None:
        class Model:
            def norm_loudness(self, wav, sr):
                return wav

        model = Model()
        wt.keep_float32_loudness(model)
        first = model.norm_loudness
        wt.keep_float32_loudness(model)
        self.assertIs(model.norm_loudness, first)
