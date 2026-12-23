"""What the app offers on a computer, that computer runs: every model the picks or the fit label offer goes through the real
check before a run, on an idle computer and without a yes. Every kind of computer, card and memory size, pictures and
clips, with each engine there or not. There is no list of exceptions: a model that fails here must not be offered."""

from __future__ import annotations

import copy
import types
import unittest
from unittest import mock

from fastapi import HTTPException

import backend_service.app  # noqa: F401 - the routes below are loaded by it
from backend_service.catalog import IMAGE_MODEL_FAMILIES, VIDEO_MODEL_FAMILIES
from backend_service.helpers import fit, generation_limits, hardware_class, memory_gate, render_need
from backend_service.helpers.model_advice import picks_for_hardware
from backend_service.lead import ready
from backend_service.models import ImageGenerationRequest, VideoGenerationRequest
from backend_service.routes import images as images_route
from backend_service.routes import video as video_route
from backend_service.storyboard.formats import size_for
from backend_service.storyboard.models import Defaults, Shot

RAM = (8, 12, 16, 24, 32, 48, 64, 96, 128, 192)
CARDS = (4, 6, 8, 10, 12, 16, 20, 24, 32, 48, 80, 96)
COMPUTERS = [
    *({"platform": "darwin", "arch": "arm64", "totalMemoryGb": ram} for ram in (8, 16, 18, 24, 32, 36, 48, 64, 96, 128, 192, 256, 512)),
    *({"platform": "windows", "arch": "amd64", "totalMemoryGb": ram, "gpuVramTotalGb": card} for ram in RAM for card in CARDS),
    *({"platform": "windows", "arch": "amd64", "totalMemoryGb": ram} for ram in RAM),
    *({"platform": "windows", "arch": "amd64", "totalMemoryGb": ram, "vulkanGraphics": True} for ram in RAM),
    {"platform": "linux", "arch": "aarch64", "totalMemoryGb": 128, "gpuVramTotalGb": 119.7, "gpuUnifiedMemory": True},
]
ENGINES = ((), ("sdcpp",), ("mflux",), ("sdcpp", "mflux", "nunchaku", "ltx-2-mlx", "mlx-video"))
JOBS = {"image": ("pictures", "pictures-look"), "video": ("clip-from-words", "clip-from-picture")}
FILM, SHOT_SECONDS = Defaults(), Shot.model_fields["seconds"].default
ROWS = {kind: {row["id"]: row for family in families for row in family["variants"]}
        for kind, families in (("image", IMAGE_MODEL_FAMILIES), ("video", VIDEO_MODEL_FAMILIES))}


class Passed(BaseException):
    """The check let the picture through: the model would be loaded now. (Not an Exception, which the route reports.)"""


def idle_free_gb(facts: dict, hardware) -> float:
    """The memory free on such a computer when only the app runs: what the label itself says a model can use there, and
    beside a card all but 8 GB or a quarter, or half of a small memory."""
    if hardware.kind == "cuda" and not hardware.unified:
        return facts["totalMemoryGb"] - min(max(8.0, facts["totalMemoryGb"] / 4), facts["totalMemoryGb"] / 2)
    return fit.media_usable_gb(hardware)


class OfferedModelsRunTests(unittest.TestCase):
    def setUp(self) -> None:
        self.facts: dict = {}
        self.hardware = None
        from backend_service.image_runtime import mflux_engine

        for target, name, value in (
            # Whether mflux keeps its model between two pictures is a matter of the computer's memory too.
            (mflux_engine, "warm_worker_wanted",
             lambda: self.hardware.kind == "apple" and self.hardware.total_gb >= mflux_engine.WARM_MIN_MEMORY_GB),
            (hardware_class, "_is_this_machine", lambda total: False),
            (hardware_class, "host_hardware_class", lambda: self.hardware),
            (memory_gate, "snapshot_memory_signals", self._memory),
            (memory_gate, "total_memory_gb", lambda: float(self.facts["totalMemoryGb"])),
            (memory_gate, "cuda_free_vram_gb", lambda **_: self._card_free_gb()),
            (images_route, "_generate_image_artifacts", mock.Mock(side_effect=Passed)),
            (images_route, "_nunchaku_generation_block", lambda *args: None),
            (images_route, "_require_territory", lambda row: None),  # a licence question, not one of memory
        ):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        state = mock.MagicMock()
        state.image_runtime.loaded_repo = None
        state.video_runtime.capabilities.return_value = {}
        state.runtime.engine = state.runtime.loaded_model = None
        self.logs = state.add_log
        self.request = types.SimpleNamespace(
            app=types.SimpleNamespace(state=types.SimpleNamespace(chaosengine=state)), headers={}, state=types.SimpleNamespace(),
        )

    def _memory(self) -> tuple[float, float]:
        total, free = float(self.facts["totalMemoryGb"]), idle_free_gb(self.facts, self.hardware)
        return free, 100 * (1 - free / total)

    def _card_free_gb(self) -> float | None:
        """What an idle desktop leaves of a card with memory of its own."""
        return self.facts["gpuVramTotalGb"] - 1.0 if self.hardware.kind == "cuda" and not self.hardware.unified else None

    def _on(self, facts: dict) -> None:
        self.facts, self.hardware = facts, hardware_class.hardware_class(facts)

    def _run(self, kind: str, row: dict, film: tuple[int, int] | None = None) -> str | None:
        """The check before a run at the model's own size, or for a shot of a film of this size. Its refusal, or None."""
        width, height = film or (int(n) for n in row["recommendedResolution"].split("x"))
        self.logs.reset_mock()
        try:
            if kind == "image":
                images_route._generate_image_locked(self.request, ImageGenerationRequest(
                    modelId=row["id"], prompt="x", width=width, height=height, steps=4, runAnyway=False))
            else:
                frames = (generation_limits.shot_clip_frames(row["repo"], SHOT_SECONDS, FILM.fps) if film
                          else generation_limits.reference_frames(row))
                picture = {"startImagePath": "shot.png"} if film and render_need.starts_from_picture(row) else {}
                video_route._video_memory_gate(self.request, row, "a clip", VideoGenerationRequest(
                    modelId=row["id"], prompt="x", width=width, height=height, numFrames=frames, runAnyway=False, **picture))
        except Passed:
            pass
        except HTTPException as exc:
            return str(exc.detail)
        skipped = [call.args[2] for call in self.logs.call_args_list if "Memory gate skipped" in str(call.args[2])]
        self.assertEqual(skipped, [], "the check itself failed")
        return None

    def test_every_pick_runs(self) -> None:
        checked, refused = 0, []
        for facts in COMPUTERS:
            self._on(facts)
            for missing in ENGINES:
                picks = picks_for_hardware(self.hardware, missing)
                for kind, jobs in JOBS.items():
                    for model in {pick["id"] for job in jobs for pick in (picks[job]["best"], picks[job]["faster"]) if pick}:
                        said = self._run(kind, ROWS[kind][model])
                        checked += 1
                        if said:
                            refused.append((facts, missing, model, said))
        self.assertEqual(refused, [])
        self.assertGreater(checked, 500)

    def test_every_pick_makes_a_new_film(self) -> None:
        """A film on Automatic, as a new one starts: its first picture and clip run, or its set-up says that the clips do not
        fit this size and names one that then runs."""
        for facts in COMPUTERS:
            self._on(facts)
            picks = picks_for_hardware(self.hardware)
            for kind, jobs in JOBS.items():
                for model in {picks[job]["best"]["id"] for job in jobs if picks[job]["best"]}:
                    row = ROWS[kind][model]
                    said = self._run(kind, row, (FILM.width, FILM.height))
                    with self.subTest(computer=facts, model=model, said=said):
                        if kind == "image":
                            self.assertIsNone(said)
                            continue
                        room, fits = self._card_free_gb() or idle_free_gb(facts, self.hardware), {}
                        for size in ready.RESOLUTIONS:
                            fits[size] = ready.clip_fit(row, *size_for(FILM.exportPreset, size), FILM.fps, room)
                        if said:
                            self.assertEqual(fits["720p"]["level"], "wontfit")
                        if fits["720p"]["level"] == "wontfit":
                            self.assertIsNone(self._run(kind, row, size_for(FILM.exportPreset, ready.size_that_fits(fits))))

    def test_every_row_that_fits_or_is_tight_runs(self) -> None:
        offered, refused = 0, []
        for facts in COMPUTERS:
            self._on(facts)
            for kind, families in (("image", IMAGE_MODEL_FAMILIES), ("video", VIDEO_MODEL_FAMILIES)):
                for family in fit.annotate_fit(copy.deepcopy(families), kind, self.hardware):
                    for row in family["variants"]:
                        if row["fit"]["status"] not in ("fits", "tight"):
                            continue
                        said = self._run(kind, ROWS[kind][row["id"]])
                        offered += 1
                        if said:
                            refused.append((facts, row["id"], said))
        self.assertEqual(refused, [])
        self.assertGreater(offered, 1000)


if __name__ == "__main__":
    unittest.main()
