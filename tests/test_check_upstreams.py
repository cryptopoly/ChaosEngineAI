"""scripts/check-upstreams.py: pins are found in the repo, rows report behind or current, and it never blocks."""

import importlib.util
import sys
import unittest
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location("check_upstreams", Path(__file__).resolve().parent.parent / "scripts" / "check-upstreams.py")
cu = importlib.util.module_from_spec(_SPEC)
sys.modules["check_upstreams"] = cu  # dataclasses look the module up by name
_SPEC.loader.exec_module(cu)


class PinTests(unittest.TestCase):
    def test_every_pin_is_found_in_the_repo(self):
        self.assertRegex(cu.read_pin("scripts/update-llama-cpp.sh", r'LLAMA_CPP_REF="\$\{LLAMA_CPP_REF:-(b\d+)\}"') or "", r"^b\d+$")
        self.assertRegex(cu.read_pin("backend_service/inference/_tensorfold_native.py", r'^NATIVE_VERSION = "([\d.]+)"') or "", r"^\d+\.\d+\.\d+$")
        self.assertRegex(cu.read_pin("scripts/install-ltx2-mlx.sh", r'LTX2_MLX_REF="\$\{LTX2_MLX_REF:-([0-9a-f]{40})\}"') or "", r"^[0-9a-f]{40}$")
        self.assertTrue(cu.read_pin("scripts/install-mflux.sh", r'MFLUX_VERSION="\$\{MFLUX_VERSION:-([\d.]+)\}"'))
        self.assertRegex(cu.read_pin("scripts/install-mtplx.sh", r'mtplx>=([\d.]+),<\d') or "", r"^\d+\.\d+\.\d+$")
        self.assertTrue(cu.read_pin("backend_service/music_env.py", r'^ACE_REF = "([0-9a-f]{40})"'))
        self.assertTrue(cu.read_pin("backend_service/voice_env.py", r'^CHATTERBOX_REF = "([0-9a-f]{7,40})"'))
        self.assertTrue(cu.read_pin("pyproject.toml", r"triattention\.git@([0-9a-f]{40})"))
        self.assertTrue(cu.read_pin("pyproject.toml", r"dflash-mlx\.git@([0-9a-f]{40})"))
        self.assertTrue(cu.read_pin("e2e/package.json", r'"@playwright/test": "([\d.]+)"'))
        self.assertRegex(cu.read_pin("backend_service/voice_env_asr.py", r'"transformers==([\d.]+)"') or "", r"^\d+\.\d+\.\d+$")

    def test_sdcpp_is_pinned_by_one_commit_in_both_scripts(self):
        build = cu.read_pin("scripts/build-sdcpp.sh", cu.SDCPP_PIN_PATTERN)
        self.assertRegex(build or "", r"^[0-9a-f]{40}$")
        self.assertEqual(cu.read_pin("scripts/update-sdcpp.sh", cu.SDCPP_PIN_PATTERN), build)

    def test_both_posix_sdcpp_scripts_build_without_tls(self):
        """update-sdcpp.sh rebuilt without -DSD_OPENSSL=OFF, so it could link Homebrew OpenSSL into sd (2026-12-07)."""
        for name in ("build-sdcpp.sh", "update-sdcpp.sh"):
            source = (cu.ROOT / "scripts" / name).read_text(encoding="utf-8")
            self.assertIn("-DSD_OPENSSL=OFF", source, name)

    def test_the_windows_sdcpp_scripts_build_the_same_pin_with_cuda(self):
        """build-sdcpp.ps1 floated on master and passed SD_CUBLAS, which the pinned commit ignores (2026-11-20)."""
        build = cu.read_pin("scripts/build-sdcpp.sh", cu.SDCPP_PIN_PATTERN)
        windows_pin = r'\$SdcppRef\s+= if \(\$env:SDCPP_REF\)\s+\{ \$env:SDCPP_REF \}\s+else \{ "([0-9a-f]{40})" \}'
        self.assertEqual(cu.read_pin("scripts/build-sdcpp.ps1", windows_pin), build)
        self.assertEqual(cu.read_pin("scripts/update-sdcpp.ps1", windows_pin), build)
        source = (cu.ROOT / "scripts" / "build-sdcpp.ps1").read_text(encoding="utf-8")
        self.assertIn('"-DSD_CUDA=ON"', source)
        self.assertNotIn('"-DSD_CUBLAS=ON"', source)
        for dll in ("cudart64_*.dll", "cublas64_*.dll", "cublasLt64_*.dll"):
            self.assertIn(dll, source)


class DecodeTests(unittest.TestCase):
    def test_curl_output_is_read_as_utf8_not_the_console_code_page(self):
        """On Windows text=True used cp1252, which cannot decode a package index page and crashed the whole report."""
        import json
        from unittest import mock

        seen = {}

        def fake_run(cmd, **kwargs):
            seen.update(kwargs)
            return mock.Mock(stdout=json.dumps({"name": "café"}))

        with mock.patch.object(cu.subprocess, "run", fake_run):
            self.assertEqual(cu.http_json("https://example.invalid/x"), {"name": "café"})
        self.assertEqual(seen.get("encoding"), "utf-8")

    def test_an_unreadable_reply_is_unknown_not_a_crash(self):
        from unittest import mock

        with mock.patch.object(cu.subprocess, "run", return_value=mock.Mock(stdout=None)):
            self.assertIsNone(cu.http_json("https://example.invalid/x"))


class RowTests(unittest.TestCase):
    def test_states(self):
        self.assertEqual(cu.row("x", "1.2.6", "1.2.7").state, "behind")
        self.assertEqual(cu.row("x", "1.2.7", "1.2.7").state, "current")
        self.assertEqual(cu.row("x", "1.2.7", None).state, "unknown")
        self.assertEqual(cu.row("x", None, "1.2.7").state, "unknown")
        self.assertEqual(cu.row("x", "abc12345", "abc12345ffff", same=cu.sha_same).state, "current")

    def test_version_sort_is_numeric(self):
        self.assertEqual(sorted(["v1.2.10", "v1.2.9", "v1.10.0"], key=cu.version_key)[-1], "v1.10.0")
        self.assertEqual(sorted(["v1.2.10", "v1.2.9"], key=cu.version_key)[-1], "v1.2.10")

    def test_it_never_blocks(self):
        original = cu.collect
        cu.collect = lambda: [cu.Row("a", "1", "2", "behind"), cu.Row("b", "?", "?", "unknown")]
        try:
            self.assertEqual(cu.main([]), 0)
        finally:
            cu.collect = original


if __name__ == "__main__":
    unittest.main()
