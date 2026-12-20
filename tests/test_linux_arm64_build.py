"""Linux ARM64 (DGX Spark class) build pieces: CI job, runtime staging, updater manifest, llama.cpp build."""
from __future__ import annotations

import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _read(relative: str) -> str:
    return (ROOT / relative).read_text(encoding="utf-8")


def _bash_syntax_check(script: Path) -> None:
    # On Windows runners "bash" is the WSL stub with no distribution installed,
    # so the syntax check runs only where bash is a real shell.
    if sys.platform == "win32":
        return
    # stdin + LF: CRLF checkouts confuse bash.
    subprocess.run(["bash", "-n"], input=script.read_bytes().replace(b"\r\n", b"\n"), check=True)


class WorkflowMatrixTests(unittest.TestCase):
    def test_release_and_build_workflows_have_an_arm_linux_job(self) -> None:
        for workflow in (".github/workflows/release.yml", ".github/workflows/build.yml"):
            text = _read(workflow)
            self.assertRegex(
                text,
                r"os: ubuntu-22\.04-arm\s+platform: linux\s+arch: aarch64",
                workflow,
            )


class StageRuntimeTests(unittest.TestCase):
    def test_arm_linux_stages_the_cpu_llama_build_from_the_real_asset_names(self) -> None:
        source = _read("scripts/stage-runtime.mjs")
        self.assertIn('if (plat === "linux" && arch === "arm64") return "linux-arm64";', source)
        match = re.search(r'"linux-arm64": \[\s*/(.+?)/i,', source, re.S)
        self.assertIsNotNone(match)
        pattern = re.compile(match.group(1).replace("\\.", "."), re.I)
        # Names published with llama.cpp b12649.
        self.assertTrue(pattern.match("llama-b12649-bin-ubuntu-arm64.tar.gz"))
        for other in (
            "llama-b12649-bin-ubuntu-cuda-13.5-arm64.tar.gz",
            "llama-b12649-bin-linux-arm64-snapdragon.tar.gz",
            "llama-b12649-bin-ubuntu-cuda-13.5-x64.tar.gz",
            "cudart-llama-b12649-bin-ubuntu-cuda-13.5-arm64.tar.gz",
        ):
            self.assertFalse(pattern.match(other), other)


class UpdaterManifestTests(unittest.TestCase):
    def test_arm_assets_are_optional_and_use_both_arch_spellings(self) -> None:
        source = _read("scripts/generate-updater-manifest.mjs")
        for expected in ("_aarch64.AppImage", "_arm64.deb", 'platforms["linux-aarch64"]', "linux-aarch64-${bundle.kind}"):
            self.assertIn(expected, source)
        # A release without ARM assets must not list them as missing.
        self.assertIn("if (!assetName) continue;", source)

    def test_mac_archive_is_read_under_the_tauri_action_1_name(self) -> None:
        # B0121: tauri-action 1.x names it ChaosEngineAI_<version>_aarch64.app.tar.gz.
        source = _read("scripts/generate-updater-manifest.mjs")
        self.assertIn("`ChaosEngineAI_${version}_aarch64.app.tar.gz`", source)
        workflow = _read(".github/workflows/release.yml")
        self.assertIn("tauri-apps/tauri-action@v1.", workflow)
        self.assertIn("uploadUpdaterJson: true", workflow)
        self.assertNotIn("includeUpdaterJson", workflow)


class LlamaBuildScriptTests(unittest.TestCase):
    def test_script_parses_and_picks_cuda_only_without_metal(self) -> None:
        script = ROOT / "scripts" / "update-llama-cpp.sh"
        _bash_syntax_check(script)
        text = script.read_text(encoding="utf-8")
        self.assertIn("-DGGML_METAL=ON", text)
        self.assertIn("-DGGML_CUDA=ON", text)
        self.assertLess(text.index("-DGGML_METAL=ON"), text.index("-DGGML_CUDA=ON"))
        # nvcc found on PATH or in CUDA_HOME / CUDA_PATH / /usr/local/cuda* (scripts/lib/cuda-toolkit.sh)
        self.assertIn("chaosengine_pick_cuda", text)




class PlatformWheelCheckTests(unittest.TestCase):
    def test_tags_cover_every_manylinux_level_up_to_glibc_2_35(self) -> None:
        import importlib.util

        spec = importlib.util.spec_from_file_location("wheels", ROOT / "scripts" / "check-platform-wheels.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        tags = module.platform_tags("aarch64")
        # llguidance (a vLLM dependency) ships only manylinux_2_31; a gap in this
        # list made vLLM look uninstallable on both architectures.
        for minor in (17, 28, 31, 35):
            self.assertIn(f"manylinux_2_{minor}_aarch64", tags)
        self.assertIn("manylinux2014_aarch64", tags)
        self.assertNotIn("manylinux_2_36_aarch64", tags)

    def test_core_group_mirrors_the_release_linux_venv(self) -> None:
        source = _read("scripts/check-platform-wheels.py")
        workflow = _read(".github/workflows/release.yml")
        linux_step = workflow.split("Create Python venv (Linux)", 1)[1].split("- name:", 1)[0]
        for package in ("fastapi", "psutil", "uvicorn", "python-multipart", "huggingface_hub", "babel", "pypdf"):
            self.assertIn(package, linux_step)
            self.assertIn(f'"{package}', source)


class GpuCheckScriptTests(unittest.TestCase):
    def test_script_parses_and_uses_the_bundled_tag(self) -> None:
        script = ROOT / "scripts" / "linux-gpu-check.sh"
        _bash_syntax_check(script)
        stage = _read("scripts/stage-runtime.mjs")
        tag = re.search(r'LLAMA_CPP_TAG = process\.env\.CHAOSENGINE_LLAMA_CPP_TAG \|\| "(b\d+)"', stage).group(1)
        self.assertIn(f'TAG="${{CHAOSENGINE_LLAMA_CPP_TAG:-{tag}}}"', script.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
