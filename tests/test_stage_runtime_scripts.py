"""The Setup tab's installer scripts must be staged into the packaged backend.

``routes/setup/{mflux,mtplx,tensorfold}.py`` run ``bash <backend>/scripts/<name>``,
resolved next to ``backend_service``. ``scripts/stage-runtime.mjs`` copied only the
Python packages, so the release bundle had no ``scripts`` directory and every one
of those Install buttons failed with "No such file" (found in the v0.9.3 bundle).
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _staged_scripts() -> set[str]:
    source = (ROOT / "scripts" / "stage-runtime.mjs").read_text(encoding="utf-8")
    match = re.search(r"const BUNDLED_INSTALL_SCRIPTS = \[(.*?)\];", source, re.S)
    assert match, "stage-runtime.mjs lost its BUNDLED_INSTALL_SCRIPTS list"
    return set(re.findall(r'"([^"]+\.sh)"', match.group(1)))


def _scripts_the_routes_run() -> set[str]:
    found: set[str] = set()
    for route in (ROOT / "backend_service" / "routes" / "setup").glob("*.py"):
        text = route.read_text(encoding="utf-8")
        found.update(re.findall(r'parents\[3\]\s*/\s*"scripts"\s*/\s*"([^"]+\.sh)"', text))
    return found


class InstallScriptStagingTests(unittest.TestCase):
    def test_the_routes_still_use_the_pattern_this_test_reads(self) -> None:
        self.assertGreaterEqual(
            _scripts_the_routes_run(),
            {"install-mflux.sh", "install-ltx2-mlx.sh", "install-mtplx.sh", "install-tensorfold.sh"},
        )

    def test_every_script_a_route_runs_is_staged(self) -> None:
        missing = _scripts_the_routes_run() - _staged_scripts()
        self.assertEqual(missing, set(), f"routes run scripts the bundle does not stage: {sorted(missing)}")

    def test_every_staged_script_exists(self) -> None:
        for name in _staged_scripts():
            self.assertTrue((ROOT / "scripts" / name).is_file(), name)


class BundledTurboBuilderTests(unittest.TestCase):
    """The llama-server-turbo Install button builds from scripts that must be in the bundle."""

    def test_both_builders_and_the_windows_helper_are_staged(self) -> None:
        source = (ROOT / "scripts" / "stage-runtime.mjs").read_text(encoding="utf-8")
        block = re.search(r"const BUNDLED_INSTALL_SCRIPTS = \[(.*?)\];", source, re.S).group(1)
        for name in ("build-llama-turbo.sh", "build-llama-turbo.ps1", "lib/windows-msvc-cuda.ps1"):
            self.assertIn(f'"{name}"', block)
            self.assertTrue((ROOT / "scripts" / name).is_file(), name)

    def test_the_powershell_scripts_are_ascii(self) -> None:
        # Windows PowerShell 5.1 reads a file without a byte-order mark as ANSI: a UTF-8 dash then ends in a
        # curly quote and the script does not parse.
        for script in sorted((ROOT / "scripts").rglob("*.ps1")):
            self.assertTrue(script.read_bytes().isascii(), script.name)


class LinuxCudaToolkitTests(unittest.TestCase):
    """A desktop-launched app has no /usr/local/cuda-*/bin on PATH: the builders must still find nvcc."""

    LIB = ROOT / "scripts" / "lib" / "cuda-toolkit.sh"

    def _bash(self, script: str, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
        return subprocess.run(["bash", "-c", f'source "{self.LIB}"; {script}'], capture_output=True, text=True,
                              env=env, timeout=30)

    def _fake_toolkit(self, root: Path, release: str) -> Path:
        bin_dir = root / "bin"
        bin_dir.mkdir(parents=True)
        nvcc = bin_dir / "nvcc"
        nvcc.write_text(f"#!/bin/sh\necho 'Cuda compilation tools, release {release}, V{release}.1'\n")
        nvcc.chmod(0o755)
        return nvcc

    @unittest.skipIf(sys.platform == "win32", "bash builders run on Linux and macOS")
    def test_nvcc_is_found_off_path_and_named_before_the_build(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            nvcc = self._fake_toolkit(Path(tmp) / "cuda-13.5", "13.5")
            env = {"PATH": "/usr/bin:/bin", "HOME": tmp, "CUDA_HOME": str(Path(tmp) / "cuda-13.5")}
            found = self._bash('chaosengine_find_nvcc', env)
            self.assertEqual(found.returncode, 0, found.stderr)
            self.assertEqual(found.stdout.strip(), str(nvcc))
            picked = self._bash('chaosengine_pick_cuda; echo "cuda=$CHAOSENGINE_CUDA cxx=$CUDACXX"; command -v nvcc', env)
            self.assertIn(f"==> CUDA: on, toolkit 13.5 at {nvcc}", picked.stdout)
            self.assertIn(f"cuda=1 cxx={nvcc}", picked.stdout)
            self.assertIn(str(nvcc), picked.stdout.splitlines()[-1])  # on PATH for cmake

    @unittest.skipIf(sys.platform == "win32", "bash builders run on Linux and macOS")
    def test_a_missing_toolkit_or_build_tool_is_said_plainly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env = {"PATH": "/usr/bin:/bin", "HOME": tmp, "CUDA_HOME": str(Path(tmp) / "none")}
            off = self._bash('chaosengine_pick_cuda; echo "cuda=$CHAOSENGINE_CUDA"', env)
            self.assertIn("cuda=", off.stdout)
            if "cuda=1" not in off.stdout:  # a real toolkit in /usr/local/cuda* is found, which is right too
                self.assertIn("==> CUDA: off", off.stdout)
            missing = self._bash('chaosengine_require_build_tools git no-such-tool-xyz', env)
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn("missing build tools: no-such-tool-xyz", missing.stderr)
            self.assertIn("Install them with", missing.stderr)

    def test_every_linux_builder_uses_the_shared_lookup(self) -> None:
        for name in ("build-llama-turbo.sh", "build-sdcpp.sh", "update-sdcpp.sh", "update-llama-turbo.sh",
                     "update-llama-cpp.sh"):
            text = (ROOT / "scripts" / name).read_text(encoding="utf-8")
            self.assertIn('source "$SCRIPT_DIR/lib/cuda-toolkit.sh"', text, name)
            self.assertIn("chaosengine_pick_cuda", text, name)
            self.assertNotIn("command -v nvcc", text, name)
        turbo = (ROOT / "scripts" / "build-llama-turbo.sh").read_text(encoding="utf-8")
        # the CUDA verdict comes before the long clone, and the tools are checked before anything
        self.assertLess(turbo.index("chaosengine_pick_cuda"), turbo.index("git clone"))
        self.assertLess(turbo.index("chaosengine_require_build_tools"), turbo.index("git clone"))
        source = (ROOT / "scripts" / "stage-runtime.mjs").read_text(encoding="utf-8")
        block = re.search(r"const BUNDLED_INSTALL_SCRIPTS = \[(.*?)\];", source, re.S).group(1)
        self.assertIn('"lib/cuda-toolkit.sh"', block)


class DesktopBundlePackageTests(unittest.TestCase):
    def test_every_bundle_install_carries_pillow_and_numpy(self) -> None:
        for relative in (".github/workflows/release.yml", ".github/workflows/build.yml", "build.sh"):
            text = (ROOT / relative).read_text(encoding="utf-8")
            installs = [line for line in text.splitlines() if "python-multipart" in line and "pip install" in line]
            self.assertTrue(installs, relative)
            for line in installs:
                self.assertIn("pillow numpy", line, f"{relative}: {line.strip()}")


class BundledCliTests(unittest.TestCase):
    def test_the_cli_is_staged_for_the_agent_bridge_relay(self) -> None:
        source = (ROOT / "scripts" / "stage-runtime.mjs").read_text(encoding="utf-8")
        match = re.search(r"const BUNDLED_CLI_SCRIPTS = \[(.*?)\];", source, re.S)
        self.assertTrue(match, "stage-runtime.mjs lost its BUNDLED_CLI_SCRIPTS list")
        self.assertIn('"chaosengine-cli"', match.group(1))
        self.assertTrue((ROOT / "scripts" / "chaosengine-cli").is_file())


class BundledAgentGuideTests(unittest.TestCase):
    def test_the_agent_guide_is_staged_at_the_backend_root(self) -> None:
        source = (ROOT / "scripts" / "stage-runtime.mjs").read_text(encoding="utf-8")
        match = re.search(r"const BUNDLED_ROOT_DOCS = \[(.*?)\];", source, re.S)
        self.assertTrue(match, "stage-runtime.mjs lost its BUNDLED_ROOT_DOCS list")
        self.assertIn('"AGENTS.md"', match.group(1))
        self.assertIn("...BUNDLED_ROOT_DOCS", source)
        self.assertTrue((ROOT / "AGENTS.md").is_file())


class BundledLlamaCppTests(unittest.TestCase):
    def test_the_bundled_llama_cpp_tag_matches_the_update_script_pin(self) -> None:
        stage = (ROOT / "scripts" / "stage-runtime.mjs").read_text(encoding="utf-8")
        update = (ROOT / "scripts" / "update-llama-cpp.sh").read_text(encoding="utf-8")
        staged = re.search(r'LLAMA_CPP_TAG = process\.env\.CHAOSENGINE_LLAMA_CPP_TAG \|\| "(b\d+)"', stage)
        pinned = re.search(r'LLAMA_CPP_REF="\$\{LLAMA_CPP_REF:-(b\d+)\}"', update)
        self.assertTrue(staged and pinned, "could not read one of the llama.cpp pins")
        self.assertEqual(staged.group(1), pinned.group(1))

    def test_the_release_is_fetched_by_tag_not_as_latest(self) -> None:
        stage = (ROOT / "scripts" / "stage-runtime.mjs").read_text(encoding="utf-8")
        self.assertNotIn("releases/latest", stage)
        self.assertIn("releases/tags/", stage)

    @unittest.skipIf(sys.platform == "win32" or not shutil.which("node"), "needs node and a POSIX shell")
    def test_the_release_lookup_signs_in_without_showing_the_token(self) -> None:
        stage = (ROOT / "scripts" / "stage-runtime.mjs").read_text(encoding="utf-8")
        function = stage[stage.index("function fetchLlamaRelease(tag)"):stage.index("function llamaPlatformKey()")]
        with tempfile.TemporaryDirectory() as tmp:
            curl = Path(tmp) / "curl"
            curl.write_text(f'#!/bin/sh\necho "$@" > "{tmp}/args"\ncat > "{tmp}/stdin"\necho \'{{"tag_name":"b1"}}\'\n', encoding="utf-8")
            curl.chmod(0o755)
            script = f'import {{ execFileSync }} from "node:child_process";\n{function}\nconsole.log(fetchLlamaRelease("b1").tag_name);'
            for token in ("not-a-real-token", ""):
                env = {**os.environ, "PATH": f"{tmp}{os.pathsep}{os.environ['PATH']}", "GITHUB_TOKEN": token}
                out = subprocess.run(["node", "--input-type=module", "-e", script], env=env, capture_output=True, text=True, check=True)
                self.assertEqual(out.stdout.strip(), "b1")
                self.assertNotIn("Authorization", (Path(tmp) / "args").read_text(encoding="utf-8"))
                sent = (Path(tmp) / "stdin").read_text(encoding="utf-8")
                self.assertEqual(sent, f'header = "Authorization: Bearer {token}"\n' if token else "")

    @unittest.skipIf(sys.platform == "win32" or not shutil.which("node"), "needs node and a POSIX shell")
    def test_an_empty_answer_is_named_not_a_json_error(self) -> None:
        stage = (ROOT / "scripts" / "stage-runtime.mjs").read_text(encoding="utf-8")
        function = stage[stage.index("function fetchLlamaRelease(tag)"):stage.index("function llamaPlatformKey()")]
        with tempfile.TemporaryDirectory() as tmp:
            curl = Path(tmp) / "curl"
            curl.write_text("#!/bin/sh\ncat > /dev/null\n", encoding="utf-8")
            curl.chmod(0o755)
            script = f'import {{ execFileSync }} from "node:child_process";\n{function}\ntry {{ fetchLlamaRelease("b1") }} catch (e) {{ console.log(e.message) }}'
            env = {**os.environ, "PATH": f"{tmp}{os.pathsep}{os.environ['PATH']}"}
            out = subprocess.run(["node", "--input-type=module", "-e", script], env=env, capture_output=True, text=True, check=True)
        self.assertIn("GitHub sent no release data", out.stdout)

    def test_packages_are_never_built_without_llama_cpp(self) -> None:
        steps = {"release.yml": "Build & upload (tauri-action)", "build.yml": "Build Tauri app (Linux / Windows)"}
        for workflow, name in steps.items():
            text = (ROOT / ".github" / "workflows" / workflow).read_text(encoding="utf-8")
            self.assertNotIn("CHAOSENGINE_RELEASE_ALLOW_NO_LLAMA", text)
            step = text.split(f"- name: {name}\n", 1)[1].split("- name:", 1)[0]
            self.assertIn("GITHUB_TOKEN: ${{ secrets.GITHUB_TOKEN }}", step, workflow)

    @unittest.skipUnless(shutil.which("node"), "needs node")
    def test_pythons_own_test_suite_is_left_out(self) -> None:
        stage = (ROOT / "scripts" / "stage-runtime.mjs").read_text(encoding="utf-8")
        function = stage[stage.index("function prunePythonTestSuite("):stage.index("function pruneBundledProjectArtifacts()")]
        self.assertIn("prunePythonTestSuite(pythonHomeDest, pythonInfo.versionTag);", stage)
        with tempfile.TemporaryDirectory() as tmp:
            for kept_or_not in ("lib/python3.12/test", "lib/python3.12/unittest", "lib/python3.12/site-packages/x/test"):
                (Path(tmp) / kept_or_not).mkdir(parents=True)
            script = (
                'import fs from "node:fs"; import path from "node:path";\n'
                "const safeRmSync = (p) => fs.rmSync(p, { recursive: true, force: true });\n"
                f"{function}\nprunePythonTestSuite(process.argv[1], '3.12');"
            )
            subprocess.run(["node", "--input-type=module", "-e", script, tmp], check=True)
            self.assertFalse((Path(tmp) / "lib/python3.12/test").exists())
            self.assertTrue((Path(tmp) / "lib/python3.12/unittest").exists())
            self.assertTrue((Path(tmp) / "lib/python3.12/site-packages/x/test").exists())


if __name__ == "__main__":
    unittest.main()


class ReleaseConstraintsTests(unittest.TestCase):
    """Release builds install the versions the app is tested with, not "newest today"."""

    def test_every_release_venv_install_uses_the_constraints(self) -> None:
        workflow = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
        installs = [line for line in workflow.splitlines() if re.search(r"pip install (?!--upgrade pip)", line)]
        self.assertTrue(installs)
        for line in installs:
            self.assertIn("-c release-constraints.txt", line, line.strip())

    def test_the_bundle_step_applies_them_too(self) -> None:
        stage = (ROOT / "scripts" / "stage-runtime.mjs").read_text(encoding="utf-8")
        self.assertIn('"-c", releaseConstraintsPath', stage)

    def test_core_packages_are_pinned(self) -> None:
        pins = {
            line.split("==", 1)[0].lower().replace("_", "-")
            for line in (ROOT / "release-constraints.txt").read_text(encoding="utf-8").splitlines()
            if "==" in line and not line.startswith("#")
        }
        for name in ("mlx", "mlx-lm", "huggingface-hub", "transformers", "fastapi", "uvicorn"):
            self.assertIn(name, pins)

    def test_pins_meet_the_floors_in_pyproject(self) -> None:
        # turboquant-mlx-full sat at 0.3.0 under the [turboquant] extra's >=0.11.0 (FU-644).
        try:
            import tomllib
            from packaging.requirements import Requirement
            from packaging.utils import canonicalize_name
        except ImportError as exc:
            self.skipTest(str(exc))
        pins = {
            canonicalize_name(line.split("==", 1)[0]): line.split("==", 1)[1].strip()
            for line in (ROOT / "release-constraints.txt").read_text(encoding="utf-8").splitlines()
            if "==" in line and not line.startswith("#")
        }
        extras = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["optional-dependencies"]
        below = [
            f"{extra}: {text} (pinned {pins[canonicalize_name(req.name)]})"
            for extra, texts in extras.items()
            for text in texts
            for req in [Requirement(text)]
            if not req.url and canonicalize_name(req.name) in pins
            and not req.specifier.contains(pins[canonicalize_name(req.name)], prereleases=True)
        ]
        self.assertEqual(below, [])


class WindowsArchiveNameTests(unittest.TestCase):
    def test_the_runtime_archive_is_named_without_a_drive_letter(self) -> None:
        # GNU tar (Git Bash's, first on PATH there) treats "C:\\...\\runtime.tar.gz" given to -f as host "C";
        # a local Windows release build failed with "Cannot connect to C: resolve failed".
        source = (ROOT / "scripts" / "stage-runtime.mjs").read_text(encoding="utf-8")
        call = re.search(r'execFileSync\("tar", \["-czf", (.+?), "-C"', source)
        self.assertTrue(call, "stage-runtime.mjs no longer creates the archive with tar -czf")
        self.assertEqual(call.group(1).strip(), "path.relative(workspaceRoot, archiveDest)")
        body = source[call.start():call.start() + 300]
        self.assertIn("cwd: workspaceRoot", body)


class WindowsSymlinkTests(unittest.TestCase):
    def test_windows_runtime_copy_follows_symlinks(self) -> None:
        # The Windows runner's python3.exe is a symlink to C:/hostedtoolcache/...;
        # shipped verbatim, the archive could not be unpacked and the app never started.
        source = (ROOT / "scripts" / "stage-runtime.mjs").read_text(encoding="utf-8")
        body = source[source.index("function copyTree"):source.index("function copyFile")]
        self.assertIn("dereference: onWindows", body)
        self.assertIn("verbatimSymlinks: !onWindows", body)


class ReleaseBuildScriptTests(unittest.TestCase):
    """build.sh must stage a clean pinned venv, never the dev .venv."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.script = (ROOT / "build.sh").read_text(encoding="utf-8")

    def test_uses_dedicated_release_venv_and_exports_it(self) -> None:
        self.assertIn('RELEASE_VENV="$SCRIPT_DIR/.venv-release"', self.script)
        self.assertRegex(self.script, r'export CHAOSENGINE_EMBED_PYTHON_BIN="\$RELEASE_PY"')

    def test_dev_venv_is_not_touched(self) -> None:
        self.assertNotRegex(self.script, r"(^|[^-\w])\.venv/(bin|Scripts)/")
        self.assertNotRegex(self.script, r"-m venv \.venv(\s|$)")

    def test_every_pip_install_is_constrained(self) -> None:
        installs = [l for l in self.script.splitlines() if "pip install" in l and '"$RELEASE_PY"' in l]
        self.assertTrue(installs)
        for line in installs:
            if "--upgrade pip" in line:
                continue
            self.assertIn("-c release-constraints.txt", line)

    def test_release_venv_is_ignored_by_git(self) -> None:
        ignore = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        self.assertIn(".venv-release/", [l.strip() for l in ignore])

    def test_gpu_bundle_keeps_its_warning(self) -> None:
        self.assertIn("CHAOSENGINE_BUNDLE_GPU", self.script)
        self.assertIn("WARNING: CHAOSENGINE_BUNDLE_GPU=1", self.script)

    def test_stage_runtime_guards_the_nsis_archive_limit(self) -> None:
        source = (ROOT / "scripts" / "stage-runtime.mjs").read_text(encoding="utf-8")
        self.assertIn("1.9 * 1024 ** 3", source)
        self.assertIn("assertArchiveFitsInstaller(archiveDest)", source)

    def test_archive_limit_constant_is_declared_before_main_runs(self) -> None:
        # main() is called at module level; a const declared after that call is
        # still in its temporal dead zone when main() reads it (v0.10.0 build crash).
        source = (ROOT / "scripts" / "stage-runtime.mjs").read_text(encoding="utf-8")
        self.assertLess(
            source.index("const NSIS_ARCHIVE_LIMIT_BYTES"),
            source.index("\nmain();"),
        )


class BundledLicenceTests(unittest.TestCase):
    """The MIT notice of every bundled native binary, and THIRD_PARTY_NOTICES.md, ship in the runtime."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.source = (ROOT / "scripts" / "stage-runtime.mjs").read_text(encoding="utf-8")

    def _binary_licences(self) -> dict[str, list[str]]:
        match = re.search(r"const BUNDLED_BINARY_LICENSES = \{(.*?)\};", self.source, re.S)
        self.assertTrue(match, "stage-runtime.mjs lost its BUNDLED_BINARY_LICENSES map")
        return {key: re.findall(r'"([^"]+)"', texts)
                for key, texts in re.findall(r'"?([\w-]+)"?:\s*\[([^\]]*)\]', match.group(1))}

    def test_every_staged_binary_has_a_licence_text_in_the_repo(self) -> None:
        licences = self._binary_licences()
        self.assertEqual(set(licences), {"llama-server", "llama-server-turbo", "sd"})
        for texts in licences.values():
            self.assertTrue(texts)
            for text in texts:
                body = (ROOT / "licenses" / text).read_text(encoding="utf-8")
                self.assertIn("Permission is hereby granted, free of charge", body, text)
                self.assertIn("Copyright (c)", body, text)

    def test_llama_server_ships_the_notices_of_the_libraries_compiled_into_it(self) -> None:
        # FU-365: cpp-httplib and nlohmann/json are MIT and built into llama-server; their notices go with it.
        licences = self._binary_licences()
        notices = (ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
        for binary in ("llama-server", "llama-server-turbo"):
            self.assertIn("cpp-httplib.txt", licences[binary])
            self.assertIn("nlohmann-json.txt", licences[binary])
        self.assertIn("cpp-httplib", notices)
        self.assertIn("nlohmann/json", notices)

    def test_cuda_dlls_beside_sd_bring_the_nvidia_eula(self) -> None:
        # FU-513: the CUDA EULA lets the DLLs ship only with its text kept beside them.
        self.assertIn('const CUDA_EULA_FILE = "NVIDIA-CUDA-EULA.txt";', self.source)
        block = self.source[self.source.index("const sdCudaDll"):self.source.index("no ${sdName} found")]
        self.assertIn('copyFile(eula, path.join(stageRoot, "licenses", CUDA_EULA_FILE))', block)
        self.assertIn("warnings.push(", block)
        build = (ROOT / "scripts" / "build-sdcpp.ps1").read_text(encoding="utf-8")
        self.assertIn('"NVIDIA-CUDA-EULA.txt"', build)

    def test_notices_and_licences_are_staged_after_the_binaries(self) -> None:
        match = re.search(r"const BUNDLED_NOTICE_FILES = \[(.*?)\];", self.source, re.S)
        self.assertTrue(match)
        for name in re.findall(r'"([^"]+)"', match.group(1)):
            self.assertTrue((ROOT / name).is_file(), name)
        self.assertIn('"THIRD_PARTY_NOTICES.md"', match.group(1))
        main = self.source[self.source.index("function main()"):self.source.index("relocateDarwinPythonReferences(stageRoot);")]
        self.assertLess(main.index("stageLlamaBinaries()"), main.index("stageLicenseNotices()"))

    def test_no_intel_mac_llama_prebuilt_is_looked_for(self) -> None:
        # llama.cpp stopped publishing the macos-x64 archive (gone by b13413); darwin/x64 builds from source.
        self.assertNotIn('"macos-x64"', self.source)
        self.assertIn('return "macos-arm64";', self.source)

    def test_the_llama_prebuilt_licence_files_are_kept(self) -> None:
        self.assertIn("/^LICENSE/i.test(name)", self.source)

    def test_the_bundled_python_packages_have_notice_rows(self) -> None:
        notices = (ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
        pins = {
            line.split("==", 1)[0].lower(): line.split("==", 1)[1].strip()
            for line in (ROOT / "release-constraints.txt").read_text(encoding="utf-8").splitlines()
            if "==" in line and not line.startswith("#")
        }
        for name, row in (("fastapi", "FastAPI"), ("starlette", "Starlette"), ("uvicorn", "Uvicorn"),
                          ("pypdf", "pypdf"), ("python-multipart", "python-multipart")):
            self.assertRegex(notices, rf"\| {re.escape(row)} \| {re.escape(pins[name])} \|", name)
        self.assertIn("Python Software Foundation License", notices)


class MacReleaseVenvTests(unittest.TestCase):
    """The macOS release venv has the optional packages stage-runtime.mjs bundles on darwin (it skips missing ones)."""

    def test_dflash_and_turboquant_are_installed_with_the_staged_pins(self) -> None:
        stage = (ROOT / "scripts" / "stage-runtime.mjs").read_text(encoding="utf-8")
        block = re.search(r"const optionalPackages = \[(.*?)\];", stage, re.S).group(1)
        wanted = re.findall(r'pipName: "([^"]+)"', block)
        self.assertTrue(wanted)
        workflow = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
        step = workflow[workflow.index("name: Create Python venv (macOS)"):workflow.index("name: Create Python venv (Linux)")]
        for spec in wanted:
            quoted = f'"{spec}"' if " " in spec else spec
            self.assertRegex(step, rf"(?<![\w-]){re.escape(quoted)}(?![\w-])", spec)

    def test_every_optional_package_is_installed_on_each_platform_it_is_staged_for(self) -> None:
        # FU-366: turboquant was staged "everywhere" while only the macOS venv installed it.
        stage = (ROOT / "scripts" / "stage-runtime.mjs").read_text(encoding="utf-8")
        block = re.search(r"const optionalPackages = \[(.*?)\];", stage, re.S).group(1)
        entries = re.findall(r"\{\s*pipName: \"([^\"]+)\",\s*importName: \"[^\"]+\",?\s*(platforms: \[[^\]]*\])?", block)
        self.assertTrue(entries)
        for spec, platforms in entries:
            self.assertEqual(platforms, 'platforms: ["darwin"]', spec)


class SdCppWindowsStagingTests(unittest.TestCase):
    """A Windows CUDA sd.exe needs the CUDA runtime DLLs beside it in the bundle (2026-11-20)."""

    @classmethod
    def setUpClass(cls) -> None:
        source = (ROOT / "scripts" / "stage-runtime.mjs").read_text(encoding="utf-8")
        cls.block = source[source.index('const sdName = binaryName("sd")'):source.index("return warnings;", source.index('const sdName = binaryName("sd")'))]

    def test_the_dlls_sd_loads_are_staged_on_windows_only(self) -> None:
        self.assertIn('process.platform === "win32"', self.block)
        match = re.search(r"const sdCudaDll = /(.+)/i;", self.block)
        self.assertTrue(match, "the sd.exe CUDA DLL pattern moved")
        pattern = re.compile(match.group(1), re.IGNORECASE)
        for name in ("cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll", "cudart64_13.dll"):
            self.assertTrue(pattern.match(name), name)
        for name in ("sd.exe", "cudnn64_9.dll", "nvcuda.dll", "cublas64_12.dll.bak"):
            self.assertFalse(pattern.match(name), name)

    def test_a_missing_build_is_reported_not_fatal(self) -> None:
        self.assertIn("sdCpp stays null", self.block)
