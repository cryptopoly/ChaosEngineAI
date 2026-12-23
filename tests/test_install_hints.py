"""An error that names a button names one the page shows at that moment.

The Studios show Install GPU runtime only while a core package is missing and the engine cannot run at all, Install
tokenizers while a tokenizer package is, and Install CUDA torch only for a CPU-only torch. Settings > Diagnostics always
has Install CUDA torch and Install GPU runtime again, which brings any other package of the GPU runtime. Without the app
window chaosengine-cli gpu-bundle-install does the same. No install puts that script on the path, so the text gives a whole
line that can be pasted into a terminal.
"""

import os
import re
import shlex
import subprocess
import sys
import tempfile
import types
import unittest
from importlib.machinery import SourceFileLoader
from importlib.util import module_from_spec, spec_from_file_location, spec_from_loader
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from backend_service import model_events
from backend_service.helpers import torch_status, video_runtime_diagnostics as diagnostics
from backend_service.helpers.hf_errors import _friendly_hf_download_error
from backend_service.helpers.torch_status import GPU_RUNTIME_AGAIN, cli_command
from backend_service.image_runtime import device as image_device, transformer_loaders as image_loaders
from backend_service.routes import agent
from backend_service.routes.setup.gpu_bundle import _GPU_BUNDLE_PACKAGES
from backend_service.storyboard import ffmpeg_bin, media
from backend_service.video_runtime import device as video_device, ltx25_loader, transformer_loaders as video_loaders
from backend_service.video_runtime.defaults import _CORE_DEPS, _VIDEO_MODEL_DEPS

ROOT = Path(__file__).resolve().parents[1]
STUDIO_BUTTON = r"Install GPU runtime(?! again)"  # there only while the engine cannot run at all
AGAIN = "click Install GPU runtime again under Settings > Diagnostics"
LAZY = "Failed to import diffusers.pipelines.wan because of the following error (look up to see its traceback): x"
OLD = types.ModuleType("old_library")  # a diffusers or transformers without the class that is asked for


def without(*names):
    """``find_spec`` as it answers with these packages missing and every other one there."""
    return mock.patch("importlib.util.find_spec", lambda name, *_: None if name in names else SimpleNamespace(origin=None))


def page(path: str) -> str:
    return (ROOT / "src" / path).read_text(encoding="utf-8")


class NoButtonThatIsNotThere(unittest.TestCase):
    def notes(self):
        """What the loaders say, all with an engine that runs."""
        with without("gguf", "bitsandbytes", "torchao"):
            yield image_loaders.try_load_gguf_transformer("r", "r", "f.gguf", None)[1]
            yield image_loaders.try_load_nf4_flux_transformer("p", None)[1]
            yield image_loaders.try_load_int8wo_flux_transformer("p", None)[1]
            yield video_loaders.try_load_gguf_transformer("r", "r", "f.gguf", None)[1]
            yield video_loaders.try_load_bnb_nf4_transformer("r", "p", None, "cuda")[1]
            yield ltx25_loader.build_text_encoder_quantization_config(None)[1]
        with without(), mock.patch.dict(sys.modules, {"diffusers": OLD, "transformers": OLD}):
            yield image_loaders.try_load_gguf_transformer("r", "r", "f.gguf", None)[1]
            yield image_loaders.try_load_nf4_flux_transformer("p", None)[1]
            yield image_loaders.try_load_int8wo_flux_transformer("p", None)[1]
            yield video_loaders.try_load_gguf_transformer("r", "r", "f.gguf", None)[1]
            yield video_loaders.try_load_bnb_nf4_transformer("r", "p", None, "cuda")[1]

    def test_the_loaders(self):
        for note in self.notes():
            with self.subTest(note=note):
                self.assertNotRegex(note, STUDIO_BUTTON)
                self.assertIn(GPU_RUNTIME_AGAIN, note)

    def test_what_a_failed_clip_or_picture_says(self):
        """The note of a loader reaches the person through ``diagnose_diffusers_lazy_import_error``."""
        for name in diagnostics._GPU_BUNDLE_MODULES:
            hint = diagnostics.diagnose_diffusers_lazy_import_error(f"No module named '{name}'")
            with self.subTest(name=name):
                self.assertNotRegex(hint, STUDIO_BUTTON)
                tokenizer = name in {module for _package, module in _VIDEO_MODEL_DEPS}
                self.assertIn("Install tokenizers in Video Studio" if tokenizer else GPU_RUNTIME_AGAIN, hint)
        with without("gguf"):
            note = video_loaders.try_load_gguf_transformer("r", "r", "f.gguf", None)[1]
        self.assertIn(GPU_RUNTIME_AGAIN, diagnostics.diagnose_diffusers_lazy_import_error(note))

    def test_the_error_of_a_film_keeps_no_folders_and_no_broken_command(self):
        """A film stores its errors without folder names, which would leave half of the command."""
        for note in self.notes():
            stored = media.scrub(diagnostics.diagnose_diffusers_lazy_import_error(note) or note)
            with self.subTest(stored=stored):
                self.assertNotIn("chaosengine-cli", stored)
                self.assertIn(f"{AGAIN}, then click Restart Backend", stored)

    def test_the_reason_a_run_stopped_keeps_no_broken_command(self):
        """A run's card hides the home folder; with "~" inside its quotes the command would not run."""
        for note in self.notes():
            with self.subTest(note=note):
                with mock.patch.object(model_events, "_HOME", str(ROOT / "elsewhere")):
                    self.assertEqual(model_events.redact(note), note)  # nothing of the home folder in it: it runs as it is
                with mock.patch.object(model_events, "_HOME", str(torch_status.CLI_SCRIPT.parents[2])):
                    shown = model_events.redact(note)
                self.assertNotIn("chaosengine-cli", shown)
                self.assertNotIn('"~', shown)
                self.assertIn(f"{AGAIN}, then click Restart Backend", shown)

    def missing(self, *names):
        with without(*names), mock.patch.object(diagnostics, "_probe_torch_device", return_value={"installed": True}), \
                mock.patch.object(diagnostics, "_probe_module_import_error", return_value=None):
            return diagnostics.diagnose_diffusers_lazy_import_error(LAZY)

    def test_a_missing_part_of_the_text_encoder(self):
        self.assertIn("Install GPU runtime in Image Studio or Video Studio", self.missing("torch"))  # no engine: it is there
        for name in ("sentencepiece", "google.protobuf"):
            hint = self.missing(name)
            self.assertIn("Install tokenizers in Video Studio", hint)
            self.assertNotRegex(hint, STUDIO_BUTTON)
        hint = self.missing("transformers")  # not a core package: the engine counts as ready
        self.assertIn(GPU_RUNTIME_AGAIN, hint)
        self.assertNotRegex(hint, STUDIO_BUTTON)
        self.assertIsNone(self.missing())

    def test_a_broken_part_of_the_text_encoder(self):
        with without(), mock.patch.object(diagnostics, "_probe_torch_device", return_value={"installed": True}), \
                mock.patch.object(diagnostics, "_probe_module_import_error", return_value="ImportError: broken"):
            hint = diagnostics.diagnose_diffusers_lazy_import_error(LAZY)
        self.assertIn(GPU_RUNTIME_AGAIN, hint)
        self.assertNotRegex(hint, STUDIO_BUTTON)

    def test_a_download_with_a_broken_library(self):
        for error in ("ModuleNotFoundError: No module named 'yaml.error'", "ModuleNotFoundError: No module named 'huggingface_hub.x'"):
            message = _friendly_hf_download_error("org/model", error)
            self.assertIn(GPU_RUNTIME_AGAIN, message)
            self.assertNotRegex(message, STUDIO_BUTTON)

    def test_an_install_that_met_locked_files(self):
        """It may have been started in a Studio, in Diagnostics or with the command: the text names no button."""
        source = (ROOT / "backend_service/routes/setup/gpu_bundle.py").read_text(encoding="utf-8")
        self.assertNotIn("Install GPU runtime again", source)
        self.assertEqual(source.count("then start the install again."), 3)

    def test_a_torch_that_does_not_see_the_card(self):
        messages = [image_device.cpu_load_refusal(20, 10, True)]
        broken = SimpleNamespace(cuda=SimpleNamespace(is_available=mock.Mock(side_effect=OSError("x"))))
        blind = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
        for module, card in ((image_device, "_nvidia_gpu_present"), (video_device, "nvidia_gpu_present")):
            with mock.patch.object(module.platform, "system", return_value="Windows"), mock.patch.object(module, card, return_value=True):
                messages += [module._windows_cuda_unavailable_message(torch) for torch in (SimpleNamespace(), broken, blind)]
        for message in messages:
            self.assertIn("Install CUDA torch under Settings > Diagnostics, then Restart Backend", message)

    def test_nunchaku_says_how_itself(self):
        source = (ROOT / "backend_service/image_runtime/__init__.py").read_text(encoding="utf-8")
        text = source[source.index("This Nunchaku model has no standard"):][:500]
        self.assertNotIn("Settings >", text)
        self.assertIn("Nunchaku GitHub releases", text)

    def test_an_ffmpeg_that_lacks_a_part_is_removed_first(self):
        """Settings > Accelerators shows Install video tools only while there is no ffmpeg."""
        with mock.patch.object(ffmpeg_bin, "ffmpeg_exe", return_value="ffmpeg"), mock.patch.object(ffmpeg_bin, "_h264_for", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "Settings > Accelerators click Remove, then Install video tools"):
                ffmpeg_bin.h264_encoder()


class TheButtonsAreThere(unittest.TestCase):
    """What the texts above rest on, read from the page and the command line."""

    def test_the_command_exists_and_brings_the_packages(self):
        loader = SourceFileLoader("chaosengine_cli_hints", str(ROOT / "scripts" / "chaosengine-cli"))
        cli = module_from_spec(spec_from_loader("chaosengine_cli_hints", loader))
        loader.exec_module(cli)
        line = re.search(r"run (.+) in (?:a terminal|Command Prompt)\), then", GPU_RUNTIME_AGAIN).group(1)
        python, script, *words = shlex.split(line, posix=os.name != "nt")
        self.assertTrue(Path(python.strip('"')).is_file() and Path(script.strip('"')).samefile(ROOT / "scripts" / "chaosengine-cli"))
        args = cli.build_parser().parse_args(words)
        self.assertIs(args.func, cli.cmd_gpu_bundle_install)
        self.assertTrue(args.wait)  # else it returns at once, and Restart Backend would cut the install short
        bundle = {name for name, _spec in _GPU_BUNDLE_PACKAGES}
        self.assertLessEqual({"gguf", "bitsandbytes", "torchao", "diffusers", "transformers", "pyyaml", "huggingface-hub"}, bundle)

    def test_the_line_runs_as_it_is_pasted(self):
        """In a shell of another folder that knows no chaosengine-cli."""
        with tempfile.TemporaryDirectory() as folder:
            done = subprocess.run(cli_command("gpu-bundle-install --help"), shell=True, cwd=folder, capture_output=True,
                                  text=True, timeout=240, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("--wait", done.stdout)

    def test_the_line_asks_this_app(self):
        with mock.patch.dict(os.environ, {"CHAOSENGINE_PORT": "9123"}):
            self.assertIn('chaosengine-cli" --port 9123 ', cli_command("x"))
        with mock.patch.dict(os.environ):
            os.environ.pop("CHAOSENGINE_PORT", None)
            self.assertIn('chaosengine-cli" --port 8876 ', cli_command("x"))

    def test_the_line_on_each_system(self):
        library = f'"/usr/bin/env" "LD_LIBRARY_PATH={Path(sys.prefix) / "lib"}" "'
        with mock.patch.dict(os.environ, {"CHAOSENGINE_EMBEDDED_RUNTIME": "1"}):
            for system, start, where in (("darwin", '"', "a terminal"), ("win32", '"', "Command Prompt"),
                                         ("linux", library, "a terminal")):
                with self.subTest(system=system), mock.patch.object(sys, "platform", system):
                    copy = module_from_spec(spec_from_file_location("torch_status_there", torch_status.__file__))
                    copy.__spec__.loader.exec_module(copy)
                    self.assertTrue(copy.cli_command("x").startswith(start + sys.executable), copy.cli_command("x"))
                    self.assertIn(f"--wait in {where}), then click", copy.GPU_RUNTIME_AGAIN)
        with mock.patch.dict(os.environ), mock.patch.object(sys, "platform", "linux"):
            os.environ.pop("CHAOSENGINE_EMBEDDED_RUNTIME", None)
            self.assertTrue(cli_command("x").startswith(f'"{sys.executable}"'))  # the source: Python finds its library

    def test_the_command_for_a_program_that_starts_it_without_a_shell(self):
        """Agent access hands the same command to clients that only start local programs: a list, so ``env`` sets what the
        Python inside the Linux app needs. The one inside the macOS and Windows apps finds its library by itself."""
        script = str(ROOT / "scripts" / "chaosengine-cli")
        plain = [sys.executable, script, "--port", "9123", "mcp"]
        env = ["/usr/bin/env", f"LD_LIBRARY_PATH={Path(sys.prefix) / 'lib'}"]
        for system in ("darwin", "win32", "linux"):
            for inside_the_app in (True, False):
                with self.subTest(system=system, inside_the_app=inside_the_app), mock.patch.dict(os.environ), \
                        mock.patch.object(sys, "platform", system):
                    os.environ.pop("CHAOSENGINE_EMBEDDED_RUNTIME", None)
                    if inside_the_app:
                        os.environ["CHAOSENGINE_EMBEDDED_RUNTIME"] = "1"
                    self.assertEqual(agent._stdio_command(9123), (env if system == "linux" and inside_the_app else []) + plain)
        with mock.patch.object(torch_status, "CLI_SCRIPT", ROOT / "scripts" / "none"):
            self.assertIsNone(agent._stdio_command(9123))

    @unittest.skipIf(os.name == "nt", "the form for Linux")
    def test_the_command_inside_the_linux_app_starts(self):
        """As a client starts it: a list, no shell, and nothing of the backend's environment."""
        with mock.patch.dict(os.environ, {"CHAOSENGINE_EMBEDDED_RUNTIME": "1"}), mock.patch.object(sys, "platform", "linux"):
            command = agent._stdio_command(1)  # no app answers there
        asks = '{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}\n'
        done = subprocess.run(command, input=asks, capture_output=True, text=True, timeout=240,
                              env={"PYTHONDONTWRITEBYTECODE": "1"})
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn('"serverInfo"', done.stdout)

    def test_no_core_package_is_sent_to_the_command(self):
        """A core package that is missing leaves the Studios with Install GPU runtime."""
        self.assertFalse({module for _package, module in _CORE_DEPS} & set(diagnostics._GPU_BUNDLE_MODULES))
        self.assertNotIn("transformers", {module for _package, module in _CORE_DEPS})

    def test_the_tokenizers_are_the_ones_video_studio_installs(self):
        known = page("features/video/videoStudioConstants.ts")
        known = known[known.index("KNOWN_INSTALLABLE_VIDEO_DEPS"):]
        for package, _module in _VIDEO_MODEL_DEPS:
            self.assertIn(f'"{package}"', known[:known.index("]")])
        self.assertIn('defaultValue: "Install tokenizers ({count})"', page("features/video/VideoStudioRuntimeBanner.tsx"))

    def test_diagnostics_has_install_gpu_runtime_again(self):
        self.assertTrue(GPU_RUNTIME_AGAIN.startswith(AGAIN))  # the button first
        self.assertIn('defaultValue: "Install GPU runtime again"', page("features/settings/GpuRuntimeAgain.tsx"))
        self.assertIn("<GpuRuntimeAgain", page("features/settings/DiagnosticsRecoveryActions.tsx"))

    def test_diagnostics_has_cuda_torch_on_windows_and_linux(self):
        self.assertIn('defaultValue: "Install / reinstall CUDA torch"', page("features/settings/DiagnosticsRecoveryActions.tsx"))

    def test_the_video_tools_row(self):
        text = page("features/videotools/VideoToolsRow.tsx")
        self.assertIn('defaultValue: "Remove"', text)
        self.assertIn('defaultValue: "Install video tools"', text)


if __name__ == "__main__":
    unittest.main()
