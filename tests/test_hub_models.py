"""Chat Models search on Hugging Face: result shaping, quant grouping, quant-only downloads and the model card."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import io
import json
import os
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

from backend_service.helpers import hub_api, hub_search, hub_selection
from backend_service.helpers.hardware_class import HardwareClass
from backend_service.helpers.hub_fit import _catalog_variants, best_quant, quant_fits, whole_repo_fit
from backend_service.helpers.hub_quants import default_quant, group_quants, quant_label, selection_files
from backend_service.helpers.hub_readme import readme_markdown
from backend_service.helpers.discovery import _snapshot_has_complete_weights
from backend_service.helpers.text_gguf import gguf_load_bytes, model_gguf_in, resolve_spec_sidecar, shared_table_for
from backend_service.routes.model_hub import hub_readme, hub_repo, search_hub
from backend_service.state import ChaosEngineState

REPO = "unsloth/Test-35B-A3B-GGUF"
GB = 1024 ** 3


def _files(*entries: tuple[str, float]) -> list[dict]:
    return [{"path": path, "sizeBytes": int(size * GB)} for path, size in entries]


# The layout of a real quant-per-folder repo: split parts, projectors, drafters and a part-less table.
FOLDERS = _files(
    ("README.md", 0.001),
    ("Q4_K_M/Test-35B-A3B-Q4_K_M-00001-of-00002.gguf", 18),
    ("Q4_K_M/Test-35B-A3B-Q4_K_M-00002-of-00002.gguf", 11),
    ("Q8_0/Test-35B-A3B-Q8_0-00001-of-00002.gguf", 36),
    ("Q8_0/Test-35B-A3B-Q8_0-00002-of-00002.gguf", 20),
    ("MTP/mtp-Test-35B-A3B-Q4_K.gguf", 1.5),
    ("MTP/mtp-Test-35B-A3B-Q8_0.gguf", 2),
    ("mmproj-BF16.gguf", 0.9),
    ("mmproj-F16.gguf", 0.9),
    ("Test-35B-A3B-LoRA.gguf", 0.1),
    ("ngram/Test-35B-A3B-ngram-Q8_0.gguf", 20),
)
# A repo that stores the last part of every size, the same n-gram table, once.
IQ3 = "Test-IQ3_XXS-00001-of-00002.gguf"
TABLE = "ngram/Test-ngram-Q8_0.gguf"
SHARED_TABLE = _files(
    (IQ3, 15),
    ("Test-IQ2_S-00001-of-00002.gguf", 13),
    ("mmproj-Test-BF16.gguf", 0.9),
    ("ngram/Test-ngram-BF16.gguf", 41),
    (TABLE, 21),
)
Q4 = "Q4_K_M/Test-35B-A3B-Q4_K_M-00001-of-00002.gguf"
Q4_SELECTION = {
    Q4,
    "Q4_K_M/Test-35B-A3B-Q4_K_M-00002-of-00002.gguf",
    "mmproj-F16.gguf",
    "MTP/mtp-Test-35B-A3B-Q4_K.gguf",
    "README.md",
}


class QuantGroupingTests(unittest.TestCase):
    def test_groups_split_parts_and_leaves_out_everything_that_is_not_a_model(self) -> None:
        quants = group_quants(FOLDERS)
        self.assertEqual([quant["label"] for quant in quants], ["Q4_K_M", "Q8_0"])
        self.assertEqual(quants[0]["file"], Q4)
        self.assertEqual(quants[0]["bytes"], 29 * GB)
        self.assertTrue(quants[0]["complete"])

    def test_a_split_set_with_a_part_missing_is_incomplete(self) -> None:
        quants = group_quants(_files(("a-Q2_K-00001-of-00002.gguf", 1)))
        self.assertFalse(quants[0]["complete"])
        self.assertIsNone(default_quant(quants))
        self.assertIsNone(selection_files("a/b", _files(("a-Q2_K-00001-of-00002.gguf", 1)), "a-Q2_K-00001-of-00002.gguf"))

    def test_sizes_that_share_one_ngram_table_are_complete_with_it(self) -> None:
        quants = group_quants(SHARED_TABLE)
        self.assertEqual([(q["label"], q["complete"]) for q in quants], [("IQ2_S", True), ("IQ3_XXS", True)])
        self.assertEqual(quants[1]["table"]["file"], TABLE)  # the smaller precision of the two
        self.assertEqual(quants[1]["bytes"], int(15 * GB) + int(21 * GB))
        self.assertEqual(
            set(selection_files("a/b", SHARED_TABLE, IQ3)["files"]), {IQ3, TABLE, "mmproj-Test-BF16.gguf"},
        )
        # A table never stands in for a missing part in the middle.
        gap = _files(("a-Q2_K-00001-of-00003.gguf", 1), ("ngram/a-ngram-Q8_0.gguf", 1))
        self.assertFalse(group_quants(gap)[0]["complete"])

    def test_labels(self) -> None:
        cases = {
            "Qwen_Qwen4-35B-A3B-Q4_K_M.gguf": "Q4_K_M",
            "UD-IQ4_NL/Model-UD-IQ4_NL-00001-of-00002.gguf": "UD-IQ4_NL",
            "Model-i1-Q3_K_L.gguf": "i1-Q3_K_L",
            "Model-BF16.gguf": "BF16",
            "Model.Q8_0.gguf": "Q8_0",
            "mystery/Model.gguf": "mystery",
        }
        for path, label in cases.items():
            with self.subTest(path=path):
                self.assertEqual(quant_label(path), label)

    def test_selection_is_one_quant_one_projector_and_the_matching_drafter(self) -> None:
        selection = selection_files(REPO, FOLDERS, Q4)
        self.assertEqual(set(selection["files"]), Q4_SELECTION)
        self.assertEqual(selection["bytes"], int(18 * GB) + int(11 * GB) + int(0.9 * GB) + int(1.5 * GB) + int(0.001 * GB))

    def test_a_name_that_is_not_in_the_file_list_selects_nothing(self) -> None:
        for name in ("../../etc/passwd", "Q4_K_M/other.gguf", "mmproj-F16.gguf", "*", ""):
            with self.subTest(name=name):
                self.assertIsNone(selection_files(REPO, FOLDERS, name))

    def test_default_quant_prefers_q4_k_m(self) -> None:
        self.assertEqual(default_quant(group_quants(FOLDERS))["file"], Q4)


class SearchTests(unittest.TestCase):
    def test_pasted_repo_ids_and_links(self) -> None:
        for query in (
            "ggml-org/Qwen4-35B-A3B-GGUF",
            "https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/main",
            "huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF",
            "hf.co/ggml-org/Qwen4-35B-A3B-GGUF",
        ):
            with self.subTest(query=query):
                self.assertEqual(hub_search.repo_id_from_query(query), "ggml-org/Qwen4-35B-A3B-GGUF")
        self.assertIsNone(hub_search.repo_id_from_query("qwen4 coder"))

    def test_each_word_is_matched_as_a_phrase(self) -> None:
        self.assertTrue(hub_search.matches("org/Qwen4-35B-A3B-GGUF", "qwen4"))
        self.assertTrue(hub_search.matches("org/Qwen4-35B-A3B-GGUF", "qwen 4"))
        self.assertFalse(hub_search.matches("org/Qwen3-4B-GGUF", "qwen4"))
        self.assertFalse(hub_search.matches("org/Qwen3.6-35B-Q4_K_M-GGUF", "qwen4"))

    def test_the_last_word_may_be_the_beginning_of_a_word(self) -> None:
        for query in ("tiny-cro", "crow", "gg", "acme tiny-crow-1b-gg", "qwe"):
            with self.subTest(query=query):
                self.assertTrue(hub_search.matches("acme/Tiny-Crow-1B-GGUF Qwen/Qwen4-1B", query))
        for query in ("cro tiny", "row", "tin crow"):
            with self.subTest(query=query):
                self.assertFalse(hub_search.matches("acme/Tiny-Crow-1B-GGUF", query))

    def test_the_answer_says_how_many_repositories_it_leaves_out_and_names_come_first(self) -> None:
        body = json.dumps([
            {"id": "a/Big-70B", "tags": ["transformers", "tiny"], "pipeline_tag": "text-generation", "downloads": 9},
            {"id": "a/Tiny-Picture", "tags": ["diffusers"], "pipeline_tag": "text-to-image", "downloads": 8},
            {"id": "tiny-org/Small-1B", "tags": ["gguf"], "downloads": 7},
            {"id": "a/Tiny-1B", "tags": ["gguf"], "downloads": 5},
        ]).encode()
        with mock.patch.object(hub_search, "hub_get", return_value=(body, "")):
            found = hub_search.search("tiny")
            nothing = hub_search.search("tiny other")
        self.assertEqual([row["repo"] for row in found["results"]], ["a/Tiny-1B", "tiny-org/Small-1B", "a/Big-70B"])
        self.assertEqual(found["leftOut"], 1)
        self.assertEqual((nothing["results"], nothing["leftOut"]), ([], 4))

    def test_repos_without_a_pipeline_tag_show_and_media_repos_do_not(self) -> None:
        row = hub_search.shape_result({
            "id": "lmstudio-community/Qwen4-35B-A3B-GGUF",
            "tags": ["gguf", "base_model:quantized:Qwen/Qwen4-35B-A3B", "license:apache-2.0"],
            "downloads": 10,
        })
        self.assertEqual((row["format"], row["kind"], row["baseModel"]), ("GGUF", "quantized", "Qwen/Qwen4-35B-A3B"))
        self.assertEqual(row["license"], "apache-2.0")
        self.assertIsNone(hub_search.shape_result({"id": "a/b", "pipeline_tag": "text-to-image", "tags": ["gguf"]}))

    def test_kinds(self) -> None:
        def kind(repo: str, *tags: str) -> str:
            return hub_search.shape_result({"id": repo, "tags": list(tags), "pipeline_tag": "text-generation"})["kind"]

        self.assertEqual(kind("a/M-Uncensored-GGUF", "gguf"), "uncensored")
        self.assertEqual(kind("a/M-abliterated"), "uncensored")
        self.assertEqual(kind("a/M-lora", "lora"), "adapter")
        self.assertEqual(kind("a/M-tuned", "base_model:finetune:b/M"), "finetune")
        self.assertEqual(kind("a/M-GGUF", "gguf"), "quantized")
        self.assertEqual(kind("a/M"), "original")

    def test_the_hub_sorts_and_the_next_page_follows_its_link(self) -> None:
        body = json.dumps([{"id": "a/Qwen4-8B-GGUF", "tags": ["gguf"], "downloads": 5}]).encode()
        link = '<https://huggingface.co/api/models?cursor=abc123&search=qwen4>; rel="next"'
        with mock.patch.object(hub_search, "hub_get", return_value=(body, link)) as get:
            found = hub_search.search("qwen4", "likes")
            hub_search.search("qwen4", "likes", found["nextCursor"])
        self.assertIn("sort=likes", get.call_args_list[0].args[0])
        self.assertEqual(found["nextCursor"], "abc123")
        self.assertIn("cursor=abc123", get.call_args_list[1].args[0])

    def test_the_route_says_what_happened_when_the_hub_cannot_be_reached(self) -> None:
        with mock.patch.object(hub_search, "hub_get", side_effect=hub_api.HubError("offline", "No connection.")):
            answer = search_hub(query="qwen4", sort="best", cursor=None)
            repo = hub_repo(repo=REPO)
        self.assertEqual(answer["results"], [])
        self.assertEqual(answer["error"]["kind"], "offline")
        self.assertEqual(repo["error"]["message"], "No connection.")


class RepoRouteTests(unittest.TestCase):
    def test_the_answer_carries_the_free_space_for_the_question_before_a_large_download(self) -> None:
        record = {"id": REPO, "tags": ["gguf"], "siblings": [{"rfilename": "M-Q4_K_M.gguf", "size": 5 * GB}]}
        with tempfile.TemporaryDirectory() as cache, mock.patch.dict(os.environ, {"HF_HUB_CACHE": cache}), \
             mock.patch.object(hub_search, "repo_info", return_value=record), \
             mock.patch("shutil.disk_usage", return_value=mock.Mock(free=7 * GB)):
            answer = hub_repo(repo=REPO)
        self.assertEqual(answer["freeBytes"], 7 * GB)
        self.assertEqual([quant["label"] for quant in answer["quants"]], ["Q4_K_M"])


class HubApiTests(unittest.TestCase):
    def setUp(self) -> None:
        hub_api.clear_cache()
        self.addCleanup(hub_api.clear_cache)

    def _response(self, body: bytes = b"[]", headers: dict | None = None):
        response = mock.MagicMock()
        response.__enter__.return_value = response
        response.read.return_value = body
        response.headers = headers or {}
        return response

    def test_answers_are_cached(self) -> None:
        with mock.patch("urllib.request.urlopen", return_value=self._response(b"one")) as urlopen:
            self.assertEqual(hub_api.hub_get("https://huggingface.co/x", ttl=60)[0], b"one")
            self.assertEqual(hub_api.hub_get("https://huggingface.co/x", ttl=60)[0], b"one")
        self.assertEqual(urlopen.call_count, 1)

    def test_a_429_stops_further_requests_until_the_window_resets(self) -> None:
        refusal = urllib.error.HTTPError("u", 429, "slow down", {"Retry-After": "30"}, io.BytesIO())
        with mock.patch("urllib.request.urlopen", side_effect=refusal) as urlopen:
            for url in ("https://huggingface.co/a", "https://huggingface.co/b"):
                with self.assertRaises(hub_api.HubError) as raised:
                    hub_api.hub_get(url, ttl=60)
                self.assertEqual(raised.exception.kind, "rate_limited")
        self.assertEqual(urlopen.call_count, 1)

    def test_an_exhausted_rate_limit_header_stops_before_the_429(self) -> None:
        empty = self._response(b"last", {"ratelimit": '"api";r=0;t=40'})
        with mock.patch("urllib.request.urlopen", return_value=empty) as urlopen:
            hub_api.hub_get("https://huggingface.co/a", ttl=60)
            with self.assertRaises(hub_api.HubError):
                hub_api.hub_get("https://huggingface.co/b", ttl=60)
        self.assertEqual(urlopen.call_count, 1)

    def test_offline_serves_a_stale_answer(self) -> None:
        with mock.patch("urllib.request.urlopen", return_value=self._response(b"kept")):
            hub_api.hub_get("https://huggingface.co/a", ttl=0)
        with mock.patch("urllib.request.urlopen", side_effect=urllib.error.URLError("down")):
            self.assertEqual(hub_api.hub_get("https://huggingface.co/a", ttl=0)[0], b"kept")
            with self.assertRaises(hub_api.HubError) as raised:
                hub_api.hub_get("https://huggingface.co/b", ttl=0)
        self.assertEqual(raised.exception.kind, "offline")


class FitTests(unittest.TestCase):
    CARD = HardwareClass(
        kind="cuda", bucket="cuda-24", label="NVIDIA GPU, 24 GB VRAM", total_gb=64.0, usable_gb=24.0, unified=False,
    )

    def _fits(self, repo: str, files: list[dict], info: dict | None = None):
        quants = group_quants(files)
        with tempfile.TemporaryDirectory() as cache, mock.patch.dict(os.environ, {"HF_HUB_CACHE": cache}):
            return quants, quant_fits(repo, quants, info, self.CARD)

    def test_sizes_are_judged_and_the_largest_that_fits_the_card_is_offered(self) -> None:
        files = _files(("M-Q2_K.gguf", 8), ("M-Q4_K_M.gguf", 15), ("M-Q8_0.gguf", 30))
        quants, fits = self._fits("a/M-GGUF", files, {"paramsB": 27})
        self.assertEqual([fit["status"] for fit in fits], ["fits", "tight", "wont-fit"])
        self.assertEqual(best_quant(quants, fits), "M-Q4_K_M.gguf")

    def test_another_quant_of_a_model_with_a_table_in_system_ram_is_judged_without_it(self) -> None:
        files = _files(("Qwen4-35B-A3B-Q4_K_S.gguf", 29))
        _quants, with_row = self._fits(
            "someone/Qwen4-35B-A3B-GGUF", files, {"baseModel": "Qwen/Qwen4-35B-A3B", "paramsB": 56},
        )
        _quants, unknown = self._fits("someone/Other-35B-GGUF", files, {"paramsB": 56})
        self.assertLess(with_row[0]["needGb"], 22)
        self.assertEqual(unknown[0]["status"], "wont-fit")

    def test_a_measured_figure_carries_over_to_a_same_size_sibling_quant_only(self) -> None:
        # B1446: Q4_K is the same bytes as the measured Q4_K_M row; Q4_K_S is a different size.
        files = [
            {"path": "Qwen4-35B-A3B-Q4_K.gguf", "sizeBytes": int(32.9e9)},
            {"path": "Qwen4-35B-A3B-Q4_K_S.gguf", "sizeBytes": int(29e9)},
        ]
        quants, fits = self._fits("ggml-org/Qwen4-35B-A3B-GGUF", files, {"baseModel": "Qwen/Qwen4-35B-A3B"})
        by_file = {quant["file"]: fit for quant, fit in zip(quants, fits)}
        same = by_file["Qwen4-35B-A3B-Q4_K.gguf"]
        self.assertEqual(same["basis"], "measured")
        self.assertAlmostEqual(same["needGb"], 22.3, places=1)
        self.assertNotEqual(by_file["Qwen4-35B-A3B-Q4_K_S.gguf"]["basis"], "measured")


class TransformersOnAMacTests(unittest.TestCase):
    """MS-07: the same model was "Best fit" in the catalogue and "Not for this machine" in search."""

    MAC = HardwareClass(kind="apple", bucket="apple-64", label="Apple Silicon, 64 GB", total_gb=64.0, usable_gb=48.0)
    CARD = FitTests.CARD

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.engine = Path(folder.name) / "mlx_lm"
        (self.engine / "models").mkdir(parents=True)
        (self.engine / "__init__.py").write_text("raise RuntimeError('looked at, never run')")
        (self.engine / "utils.py").write_text('MODEL_REMAPPING = {\n    "tiny_old": "tiny",  # same parts\n}\n')
        (self.engine / "models" / "tiny.py").write_text("")

    def _fit(
        self, repo: str, hardware: HardwareClass, *, files: tuple[str, ...] = ("model-00001-of-00002.safetensors",),
        size: int = 4 * GB, **config: object,
    ) -> str:
        info = hub_search.shape_result({
            "id": repo, "tags": ["transformers", "safetensors"], "pipeline_tag": "text-generation", "config": config,
        })
        spec = importlib.machinery.ModuleSpec("mlx_lm", None, is_package=True)
        spec.submodule_search_locations = [str(self.engine)]
        real = importlib.util.find_spec
        with mock.patch.object(
            importlib.util, "find_spec", lambda name, *rest: spec if name == "mlx_lm" else real(name, *rest),
        ):
            return whole_repo_fit(repo, "Transformers", size, info, hardware, ["config.json", *files])["status"]

    def test_a_model_the_mac_engine_knows_is_judged_as_mlx(self) -> None:
        for model_type in ("tiny", "tiny_old", "kolibri1"):
            with self.subTest(model_type=model_type):
                self.assertEqual(self._fit("a/Tiny", self.MAC, model_type=model_type), "fits")

    def test_one_it_cannot_load_still_needs_an_nvidia_gpu(self) -> None:
        self.assertEqual(self._fit("a/Other", self.MAC, model_type="other"), "unknown")
        self.assertEqual(self._fit("a/Other", self.MAC), "unknown")
        self.assertEqual(
            self._fit("a/Tiny-FP8", self.MAC, model_type="tiny", quantization_config={"quant_method": "fp8"}),
            "unknown",
        )

    def test_weights_the_mac_engine_does_not_read_still_need_an_nvidia_gpu(self) -> None:
        for files in (("pytorch_model-00001-of-00002.bin",), ("consolidated.safetensors",), ("extra/model.safetensors",),
                      ("model.safetensors", "hf_quant_config.json")):
            with self.subTest(files=files):
                self.assertEqual(self._fit("a/Tiny", self.MAC, files=files, model_type="tiny"), "unknown")
        self.assertEqual(self._fit("a/Tiny", self.CARD, files=("pytorch_model.bin",), model_type="tiny"), "fits")

    def test_a_catalogue_row_is_judged_as_the_catalogue_judges_it(self) -> None:
        self.assertEqual(self._fit("Qwen/Qwen2.5-7B-Instruct", self.MAC, model_type="other"), "fits")

    def test_a_catalogue_row_whose_repository_holds_the_weights_twice_is_judged_by_what_is_loaded(self) -> None:
        repo = "mistralai/Mistral-Nemo-Instruct-2407"
        self.assertEqual(self._fit(repo, self.MAC, size=49 * 10 ** 9, model_type="mistral"), "fits")
        self.assertEqual(self._fit("a/Nemo", self.MAC, size=49 * 10 ** 9, model_type="tiny"), "wont-fit")

    def test_an_nvidia_computer_uses_its_own_engine(self) -> None:
        self.assertEqual(self._fit("a/Other", self.CARD, model_type="other"), "fits")

    def test_an_nvidia_computer_judges_a_catalogue_repository_by_its_own_engine(self) -> None:
        # The catalogue names the engine of a Mac on these rows, and hides them elsewhere; search does not.
        large = HardwareClass(
            kind="cuda", bucket="cuda-128", label="NVIDIA GPU, 128 GB unified", total_gb=128.0, usable_gb=110.0, unified=True,
        )
        repos = [row["repo"] for row in _catalog_variants() if row["format"] == "Transformers"]
        self.assertGreater(len(repos), 30)
        for hardware in (self.CARD, large):
            for repo in repos:
                with self.subTest(repo=repo, hardware=hardware.bucket):
                    self.assertIn(self._fit(repo, hardware), ("fits", "tight", "wont-fit"))
        self.assertEqual(self._fit("Qwen/Qwen2.5-3B-Instruct", self.CARD, size=6 * GB, model_type="qwen2"), "fits")
        nemo = "mistralai/Mistral-Nemo-Instruct-2407"
        self.assertEqual(self._fit(nemo, large, size=49 * 10 ** 9), "fits")
        self.assertEqual(self._fit("a/Nemo", large, size=100 * 10 ** 9), "wont-fit")
        nothing = HardwareClass(kind="cpu", bucket="cpu", label="No GPU", total_gb=64.0, usable_gb=48.0)
        self.assertEqual(self._fit(nemo, nothing), "unknown")


class _SelectionCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.cache = self.tmp / "hub"
        self.cache.mkdir()
        env = mock.patch.dict(os.environ, {"HF_HUB_CACHE": str(self.cache)})
        env.start()
        self.addCleanup(env.stop)
        self.repo_dir = self.cache / f"models--{REPO.replace('/', '--')}"
        self.snapshot = self.repo_dir / "snapshots" / "rev"

    def put(self, name: str, size: int = 8) -> Path:
        path = self.snapshot / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * size)
        return path

    def hub(self, **extra):
        payload = {"files": [], "allFiles": FOLDERS, **extra}
        return mock.patch("backend_service.helpers.huggingface._hub_repo_files", return_value=payload)


class SelectionTests(_SelectionCase):
    def test_a_repo_with_several_quants_downloads_one_even_when_none_was_picked(self) -> None:
        with self.hub():
            selection = hub_selection.plan(REPO)
        self.assertEqual(set(selection["files"]), Q4_SELECTION)

    def test_the_saved_pick_is_used_again(self) -> None:
        with self.hub():
            picked = hub_selection.plan(REPO, "Q8_0/Test-35B-A3B-Q8_0-00001-of-00002.gguf")
            hub_selection.write(REPO, picked)
            again = hub_selection.plan(REPO)
        self.assertEqual(again["file"], picked["file"])
        self.assertIn("MTP/mtp-Test-35B-A3B-Q8_0.gguf", again["files"])

    def test_picking_the_same_size_again_keeps_what_was_there_before_it(self) -> None:
        with self.hub():
            first = hub_selection.plan(REPO, Q4)
            hub_selection.write(REPO, first)
            # The pick fetched its projector, then was paused; Resume from the size picker names the same file.
            self.put("mmproj-F16.gguf")
            again = hub_selection.plan(REPO, Q4)
        self.assertEqual(again["before"], first["before"])
        self.assertNotIn("mmproj-F16.gguf", again["before"])

    def test_a_size_that_was_here_whole_belongs_to_what_was_there_before(self) -> None:
        with self.hub():
            self.put(Q4)
            self.assertNotIn(Q4, hub_selection.plan(REPO, Q4)["before"])  # one part of two is no whole model
            self.put(Q4.replace("00001-of", "00002-of"))
            self.assertIn(Q4, hub_selection.plan(REPO, Q4)["before"])

    def test_a_wrong_name_or_an_unreadable_file_list_downloads_nothing(self) -> None:
        with self.hub():
            with self.assertRaises(hub_selection.SelectionError):
                hub_selection.plan(REPO, "../secret.gguf")
        with self.hub(allFiles=[], warning="unknown"):
            with self.assertRaisesRegex(hub_selection.SelectionError, "Check your internet connection"):
                hub_selection.plan(REPO)
            with self.assertRaises(hub_selection.SelectionError):
                hub_selection.plan(REPO, Q4)

    def test_a_file_over_the_download_limit_is_refused_in_one_sentence(self) -> None:
        # The Hub library refuses a plain download of a file over 50 GB, after everything else has been fetched.
        big = {"path": "Test-120B-Q4_K.gguf", "sizeBytes": 63_387_346_208}
        small = {"path": "Test-120B-Q2_K.gguf", "sizeBytes": 50 * 1000 ** 3}
        sentence = r"^This model has a file of 63\.4 GB.* 50 GB.*\.$"
        with self.hub(allFiles=[big, small]):
            with self.assertRaisesRegex(hub_selection.SelectionError, sentence):  # the size that was picked
                hub_selection.plan(REPO, big["path"])
            self.assertEqual(hub_selection.plan(REPO, small["path"])["files"], [small["path"]])
            hub_selection.write(REPO, {"file": big["path"], "files": [big["path"]]})
            with self.assertRaisesRegex(hub_selection.SelectionError, sentence):  # a pick saved by an earlier version
                hub_selection.plan(REPO)
            hub_selection.forget(REPO)
        with self.hub(allFiles=[big]), self.assertRaisesRegex(hub_selection.SelectionError, sentence):  # the whole repo
            hub_selection.plan(REPO)
        with self.hub(allFiles=[big]):  # a file that is on this computer already needs no download
            self.put(big["path"])
            self.assertIsNone(hub_selection.plan(REPO))

    def test_a_catalogue_row_is_refused_for_the_files_it_fetches_only(self) -> None:
        pin = "Qwen3.6-27B-Q4_K_M.gguf"
        row = "lmstudio-community/Qwen3.6-27B-GGUF"
        for name, refused in ((pin, True), ("Qwen3.6-27B-BF16.gguf", False)):
            with self.subTest(name), self.hub(allFiles=[{"path": name, "sizeBytes": 54 * 1000 ** 3}]):
                if refused:
                    self.assertRaises(hub_selection.SelectionError, hub_selection.plan, row)
                else:
                    self.assertIsNone(hub_selection.plan(row))

    def test_patterns_match_the_exact_names_only(self) -> None:
        self.assertEqual(hub_selection.patterns_for({"files": ["a[1].gguf"]}), ["a[[]1].gguf"])

    def test_the_picked_quant_is_the_one_that_loads_not_the_largest(self) -> None:
        self.put(Q4, 8)
        self.put("Q8_0/Test-35B-A3B-Q8_0-00001-of-00002.gguf", 64)
        self.assertIn("Q8_0", str(model_gguf_in(self.snapshot)))
        hub_selection.write(REPO, {"file": Q4, "files": [Q4]})
        self.assertEqual(model_gguf_in(self.snapshot), self.snapshot / Q4)

    def test_a_shared_ngram_table_belongs_to_the_model_and_is_never_the_model(self) -> None:
        model = self.put(IQ3, 8)
        self.assertIsNone(shared_table_for(model))
        self.assertFalse(_snapshot_has_complete_weights(self.repo_dir))
        table = self.put(TABLE, 64)
        self.assertEqual(shared_table_for(model), table)
        self.assertEqual(model_gguf_in(self.snapshot), model)
        self.assertEqual(gguf_load_bytes(self.snapshot), 72)
        self.assertTrue(_snapshot_has_complete_weights(self.repo_dir))
        # A size with all its own parts needs no table.
        self.put("Test-IQ3_XXS-00002-of-00002.gguf", 8)
        self.assertIsNone(shared_table_for(model))

    def test_a_note_that_points_outside_the_snapshot_is_ignored(self) -> None:
        self.repo_dir.mkdir(parents=True)
        (self.repo_dir / hub_selection.NOTE_NAME).write_text(json.dumps({"file": "../x", "files": ["../x"]}))
        self.assertIsNone(hub_selection.read(REPO))

    def test_drafters_at_the_snapshot_root_are_found_from_a_quant_folder(self) -> None:
        model = self.put(Q4)
        drafter = self.put("MTP/mtp-Test-35B-A3B-Q4_K.gguf")
        self.assertEqual(resolve_spec_sidecar(str(model)), ("draft-mtp", str(drafter)))

    def test_discarding_an_unfinished_pick_keeps_the_model_that_was_there(self) -> None:
        kept = self.put("mmproj-F16.gguf")
        old = self.put(Q4)
        partial = self.put("Q8_0/Test-35B-A3B-Q8_0-00001-of-00002.gguf")
        hub_selection.write(REPO, {
            "file": "Q8_0/Test-35B-A3B-Q8_0-00001-of-00002.gguf",
            "files": ["Q8_0/Test-35B-A3B-Q8_0-00001-of-00002.gguf", "Q8_0/never-came.gguf", "mmproj-F16.gguf"],
            "before": [Q4, "mmproj-F16.gguf"],
        })
        self.assertTrue(hub_selection.discard_selection_files(self.repo_dir))
        self.assertTrue(old.exists() and kept.exists())
        self.assertFalse(partial.exists())
        self.assertIsNone(hub_selection.read(REPO))


class DownloadLifecycleTests(_SelectionCase):
    def setUp(self) -> None:
        super().setUp()
        self.state = ChaosEngineState(
            settings_path=self.tmp / "settings.json",
            benchmarks_path=self.tmp / "benchmarks.json",
            chat_sessions_path=self.tmp / "chats.json",
        )

    def _start(self, free: int = 500 * GB, **kwargs):
        process = mock.Mock()
        process.poll.return_value = 0
        process.returncode = 0
        process.wait.return_value = 0

        def thread(*, target=None, daemon=None):
            run = getattr(target, "__name__", "") == "_download_worker"
            return mock.Mock(start=(lambda: target()) if run else (lambda: None))

        with self.hub(), \
             mock.patch("shutil.disk_usage", return_value=mock.Mock(free=free)), \
             mock.patch("backend_service.state.downloads._spawn_snapshot_download", return_value=process) as spawn, \
             mock.patch("backend_service.helpers.huggingface._hf_repo_preflight_size_gb", return_value=110.0), \
             mock.patch("backend_service.state.downloads.threading.Thread", side_effect=thread):
            status = self.state.start_download(REPO, **kwargs)
        return status, spawn

    def test_only_the_picked_files_are_fetched_and_the_bar_is_sized_to_them(self) -> None:
        status, spawn = self._start(model_file=Q4)
        self.assertEqual(set(spawn.call_args.kwargs["allow_patterns"]), Q4_SELECTION)
        self.assertAlmostEqual(status["totalGb"], 31.4, delta=0.1)
        self.assertEqual((status["file"], status["label"]), (Q4, "Q4_K_M"))

    def test_resume_after_a_restart_fetches_the_same_files(self) -> None:
        self._start(model_file="Q8_0/Test-35B-A3B-Q8_0-00001-of-00002.gguf")
        self.state._downloads.clear()
        _status, spawn = self._start()
        self.assertIn("Q8_0/Test-35B-A3B-Q8_0-00002-of-00002.gguf", spawn.call_args.kwargs["allow_patterns"])
        self.assertNotIn(Q4, spawn.call_args.kwargs["allow_patterns"])

    def test_a_paused_size_is_listed_with_its_name_and_total_after_a_restart(self) -> None:
        # MS-17: the row read "Transformers", with no size name and no total.
        big = "Q8_0/Test-35B-A3B-Q8_0-00001-of-00002.gguf"
        self._start(model_file=big)
        blobs = self.repo_dir / "blobs"
        blobs.mkdir(parents=True, exist_ok=True)
        (blobs / "abc.incomplete").write_bytes(b"x" * 4096)

        def after_a_restart() -> list[dict]:
            self.state._downloads.clear()
            self.state._paused_downloads_read = False
            return self.state.download_status()

        (record,) = after_a_restart()
        self.assertEqual((record["repo"], record["state"], record["file"], record["label"]), (REPO, "cancelled", big, "Q8_0"))
        self.assertAlmostEqual(record["totalGb"], 58.9, delta=1.5)
        self.assertGreater(record["downloadedGb"], 0)
        self.assertEqual(self.state.download_status(), [record])

        # A pick that arrived whole is no download, nor is one whose files are gone.
        for name in hub_selection.read(REPO)["files"]:
            self.put(name)
        self.assertEqual(after_a_restart(), [])
        (blobs / "abc.incomplete").unlink()
        self.assertEqual(after_a_restart(), [])

    def test_a_full_disk_fails_the_download_before_it_starts(self) -> None:
        status, spawn = self._start(free=GB, model_file=Q4)
        self.assertEqual(status["state"], "failed")
        self.assertIn("Not enough free disk space", status["error"])
        spawn.assert_not_called()
        self.assertIsNone(hub_selection.read(REPO))

    def test_a_file_that_is_too_large_fails_the_download_before_it_starts(self) -> None:
        name = "Test-120B-Q4_K.gguf"
        with mock.patch.object(self, "hub", return_value=self.hub(allFiles=_files((name, 59)))):
            status, spawn = self._start(model_file=name)
        self.assertEqual(status["state"], "failed")
        self.assertIn("63.4 GB", status["error"])
        spawn.assert_not_called()
        self.assertIsNone(hub_selection.read(REPO))

    def test_deleting_a_finished_download_removes_the_repo(self) -> None:
        for name in Q4_SELECTION:
            self.put(name)
        hub_selection.write(REPO, {"file": Q4, "files": sorted(Q4_SELECTION), "before": []})
        self.assertEqual(self.state.delete_download(REPO)["state"], "deleted")
        self.assertFalse(self.repo_dir.exists())


class ReadmeTests(unittest.TestCase):
    CARD = """---
license: apache-2.0
---
# Title

<div align="center">
    <a href="https://example.com/guide"><img src="https://example.com/badge.png" alt="Guide"></a>
    <ul>
    <li>First <a href="https://example.com/a">link</a></li>
    <li><a href="javascript:alert(1)">bad</a></li>
    </ul>
</div>
<script>alert(1)</script>
<!-- hidden -->
<img src="x" onerror="alert(1)">
<iframe src="https://example.com"></iframe>

```html
<script>kept as code</script>
```
"""

    def test_html_becomes_plain_markdown_and_code_is_left_alone(self) -> None:
        text = readme_markdown(self.CARD)
        outside = text.split("```")[0]
        self.assertTrue(text.startswith("# Title"))
        self.assertIn("[Guide](https://example.com/guide)", outside)
        self.assertIn("- First [link](https://example.com/a)", outside)
        self.assertIn("<script>kept as code</script>", text)
        for gone in ("<div", "<img", "<script", "<iframe", "javascript:", "badge.png", "hidden", "license:"):
            with self.subTest(gone=gone):
                self.assertNotIn(gone, outside)

    def test_the_route_cuts_a_very_long_card_and_treats_none_as_empty(self) -> None:
        with mock.patch("backend_service.routes.model_hub.hub_get", return_value=(b"a" * 300_000, "")):
            answer = hub_readme(repo=REPO)
        self.assertTrue(answer["truncated"])
        with mock.patch("backend_service.routes.model_hub.hub_get", side_effect=hub_api.HubError("not_found", "no")):
            self.assertEqual(hub_readme(repo=REPO)["error"], None)


if __name__ == "__main__":
    unittest.main()
