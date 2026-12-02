"""The GPU runtime installs the tested versions."""
from __future__ import annotations

import unittest
from pathlib import Path
from unittest import mock

from backend_service.routes.setup import _gpu_pins as pins
from backend_service.routes.setup.gpu_bundle import _GPU_BUNDLE_PACKAGES, _GpuBundleJobState, _install_torch_walking_indexes


class GpuPinTests(unittest.TestCase):
    def test_every_bundle_package_has_a_pin(self):
        names = {label for label, _ in _GPU_BUNDLE_PACKAGES} - {"torch", "mlx-video"}
        self.assertEqual(names - pins.pinned_names(), set())
        self.assertNotIn("torch", pins.pinned_names())

    def test_a_package_the_bundle_also_carries_stays_on_its_version(self):
        def versions(path):
            lines = path.read_text(encoding="utf-8").splitlines()
            return {line.split("==")[0].lower().replace("_", "-"): line.split("==")[1] for line in lines
                    if "==" in line and not line.startswith("#")}

        release = versions(pins.CONSTRAINTS.parents[1] / "release-constraints.txt")
        gpu = versions(pins.CONSTRAINTS)
        # What the release bundle's own site-packages holds (setuptools comes with its Python).
        bundled = ("annotated-doc annotated-types anyio certifi click colorama filelock fsspec h11 hf-xet httpcore "
                   "httpx huggingface-hub idna numpy packaging pillow psutil pydantic pydantic-core pyyaml tqdm "
                   "typing-extensions typing-inspection").split()
        self.assertEqual({n: (gpu.get(n), release[n]) for n in bundled if n in release and gpu.get(n) != release[n]}, {})

    def test_pins_apply_to_the_shipped_setup_only(self):
        for platform in ("win32", "linux"):
            with mock.patch.object(pins.sys, "platform", platform):
                self.assertEqual(pins.torch_specs("3.12.9"), [f"torch=={pins.TORCH_PIN}", pins.TORCH_FLOOR_SPEC])
                self.assertEqual(pins.constraint_flags("3.12.9")[0], "--constraint")
                self.assertEqual(pins.constraint_flags("3.13.1"), [])
        with mock.patch.object(pins.sys, "platform", "darwin"):
            self.assertEqual(pins.torch_specs("3.12.9"), [pins.TORCH_FLOOR_SPEC])

    def test_a_host_without_the_tested_torch_takes_what_its_index_has(self):
        state = _GpuBundleJobState(python_version="3.12.9")
        asked = []

        def run(python, spec, extras, index_url, flags):
            asked.append(spec)
            return spec == pins.TORCH_FLOOR_SPEC, "No matching distribution found"

        with mock.patch.object(pins.sys, "platform", "win32"), \
                mock.patch("backend_service.routes.setup.gpu_bundle._run_pip_install", side_effect=run), \
                mock.patch("backend_service.routes.setup.gpu_bundle.cuda_torch_indexes", return_value=["a", "b"]):
            ok, index_url = _install_torch_walking_indexes("python", Path("extras"), state)
        self.assertEqual((ok, index_url), (True, "a"))
        self.assertEqual(asked[:3], [f"torch=={pins.TORCH_PIN}"] * 2 + [pins.TORCH_FLOOR_SPEC])

    def test_torchvision_matches_the_torch_and_comes_from_its_index(self):
        self.assertEqual(pins.torchvision_spec("2.15.0+cu134"), f"torchvision=={pins.TORCHVISION_PIN}")
        self.assertEqual(pins.torchvision_spec("2.14.1+cu130"), "torchvision==0.29.*")
        self.assertEqual(pins.torchvision_spec("2.16.0+cu134"), "torchvision")
        self.assertEqual(pins.torchvision_spec("2.6.0+cu124"), "torchvision==0.21.*")
        self.assertEqual(pins.torchvision_spec(None), "torchvision")
        calls = []

        def run(python, spec, extras, index_url, flags):
            calls.append((spec, index_url, flags))
            return True, "ok"

        state = _GpuBundleJobState()
        with mock.patch("backend_service.routes.setup.gpu_bundle._run_pip_install", side_effect=run), \
                mock.patch("backend_service.routes.setup.gpu_bundle._find_installed_torch_version",
                           return_value="2.15.0+cu134"), \
                mock.patch("backend_service.routes.setup.gpu_bundle.cuda_torch_indexes", return_value=["a"]):
            _install_torch_walking_indexes("python", Path("extras"), state)
        self.assertEqual(calls[-1], (f"torchvision=={pins.TORCHVISION_PIN}", "a", ["--force-reinstall", "--no-deps"]))

    def test_torchvision_matches_only_the_exact_installed_pin(self):
        import tempfile

        spec = f"torchvision=={pins.TORCHVISION_PIN}"
        with tempfile.TemporaryDirectory() as tmp:
            extras = Path(tmp)
            self.assertFalse(pins.torchvision_matches(extras, spec))  # nothing installed
            (extras / f"torchvision-{pins.TORCHVISION_PIN}+cu134.dist-info").mkdir()
            self.assertFalse(pins.torchvision_matches(extras, spec))  # dist-info without the package
            (extras / "torchvision").mkdir()
            self.assertTrue(pins.torchvision_matches(extras, spec))
            self.assertFalse(pins.torchvision_matches(extras, "torchvision==0.29.*"))
            self.assertFalse(pins.torchvision_matches(extras, "torchvision"))
            (extras / "torchvision-0.20.0.dist-info").mkdir()
            self.assertFalse(pins.torchvision_matches(extras, spec))  # a stale second dist-info

    def test_an_upgrade_stops_at_the_tested_torch(self):
        with mock.patch.object(pins.sys, "platform", "win32"):
            self.assertEqual(pins.cap_to_tested_torch("2.99.0+cu134", "3.12.9"), f"{pins.TORCH_PIN}+cu134")
            self.assertEqual(pins.cap_to_tested_torch("2.6.1+cu124", "3.12.9"), "2.6.1+cu124")


if __name__ == "__main__":
    unittest.main()
