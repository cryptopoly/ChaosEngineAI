"""No picture or clip row says less memory than its weights take together on that computer, and room to work.

``fixtures/media_weights.json`` holds what each model loads, part by part. How much of it is in one memory at once depends
on the engine and on where the app puts it, which is asked of the runtimes themselves, so a loader that changes later
changes this test too. A new row without an entry there fails."""

from __future__ import annotations

import json
import types
import unittest
from pathlib import Path

from backend_service.catalog import IMAGE_MODEL_FAMILIES, LATEST_IMAGE_TRACKED_SEEDS, VIDEO_MODEL_FAMILIES
from backend_service.helpers import fit
from backend_service.helpers.hardware_class import HardwareClass, hardware_class
from backend_service.image_runtime import moss_image
from backend_service.image_runtime.flux3_modular import is_flux3_modular_repo
from backend_service.image_runtime.transformer_loaders import (
    _is_flux_repo,
    preferred_execution_device,
    preferred_torch_dtype,
)
from backend_service.sdcpp_image_runtime import _OFFLOAD_REPOS

WEIGHTS = json.loads((Path(__file__).parent / "fixtures" / "media_weights.json").read_text(encoding="utf-8"))["rows"]
GIB = 1024 ** 3 / 1e9
# What a run needs beside the weights that are there with it, at the least.
ROOM_GB = {"image": 1.5, "video": 2.5}
PART_ROOM_GB = 1.5
FOUR_BITS = 0.3  # of the half-precision size: the layers that stay as they are included
TORCH = types.SimpleNamespace(float16=1.0, bfloat16=1.0, float32=2.0)

ROWS = [("image", row["id"], row) for family in IMAGE_MODEL_FAMILIES for row in family["variants"]]
ROWS += [("video", row["id"], row) for family in VIDEO_MODEL_FAMILIES for row in family["variants"]]
ROWS += [("image", f"tracked {seed['repo']}", seed) for seed in LATEST_IMAGE_TRACKED_SEEDS]

MACS = [{"platform": "darwin", "arch": "arm64", "totalMemoryGb": total} for total in (16, 24, 48, 128, 512)]
CARDS = [
    {"platform": "linux", "arch": "x86_64", "totalMemoryGb": 128, "gpuVramTotalGb": card}
    for card in (6, 8, 10, 12, 16, 24, 32, 48, 80, 96, 192)
]
SPARK = [{"platform": "linux", "arch": "aarch64", "totalMemoryGb": 128, "gpuVramTotalGb": 119.7, "gpuUnifiedMemory": True}]
NO_CARD = [{"platform": "linux", "arch": "x86_64", "totalMemoryGb": total} for total in (16, 64, 256)]


def precision(row: dict, kind: str, hardware: HardwareClass) -> float:
    """GB in memory per GB of half-precision weights."""
    if kind == "video":
        return 2.0 if hardware.kind == "cpu" else 1.0
    device = preferred_execution_device(row["repo"], {"apple": "mps", "cuda": "cuda", "cpu": "cpu"}[hardware.kind])
    return float(preferred_torch_dtype(TORCH, row["repo"], device))


def clip_room_gb(row: dict, kind: str) -> float:
    """What the row's own clip works in on a card: 0.071 GB per 1,000 latent tokens, measured there (``utils/videos.ts``)."""
    if kind != "video":
        return PART_ROOM_GB
    width, height = (int(side) for side in str(row["recommendedResolution"]).split("x"))
    frames = float(row["defaultDurationSeconds"]) * 24 + 1
    return width / 16 * height / 16 * frames / 4 / 1000 * 0.071


def made_four_bit(row: dict, kind: str) -> bool:
    """Whether the app makes this transformer 4-bit when its parts take turns on a card."""
    return kind == "image" and "FLUX.1" in row["repo"] and _is_flux_repo(row["repo"]) and not row.get("ggufFile")


def together_gb(row: dict, kind: str, parts: dict[str, float], hardware: HardwareClass) -> tuple[float, float]:
    """``(GB of weights in one memory at once, room beside them)``."""
    room, engine = ROOM_GB[kind], row.get("engine")
    if engine == "sdcpp":
        if row["repo"] in _OFFLOAD_REPOS and hardware.kind == "cuda" and not hardware.unified:
            return max(parts.values()) / GIB, PART_ROOM_GB
        return sum(parts.values()) / GIB, room
    if engine == "mflux":
        return sum(parts.values()) / GIB, room
    if kind == "video" and fit.platform_gate(row, kind) == "apple-silicon":  # the text encoder leaves before the transformer comes
        reading = sum(gb for name, gb in parts.items() if name.startswith("text_"))
        return max(reading, sum(parts.values()) - reading) / GIB, room
    if hardware.kind == "cuda" and not hardware.unified and fit._in_parts(row, hardware.usable_gb):
        if moss_image.is_moss_repo(row["repo"]):  # both stay on the card, the text encoder in 4-bit
            return sum(gb * (FOUR_BITS if name == "text_encoder" else 1) for name, gb in parts.items()) / GIB, room
        if is_flux3_modular_repo(row["repo"]):  # only the text encoder leaves
            return (max(parts["text_encoder"], parts["transformer"]) + parts["vae"]) / GIB, PART_ROOM_GB
        if made_four_bit(row, kind):
            parts = {**parts, "transformer": parts["transformer"] * FOUR_BITS}
        largest, working = max(parts.values()) / GIB, parts.get("transformer", 0) / GIB + clip_room_gb(row, kind) - PART_ROOM_GB
        return max(largest, working), PART_ROOM_GB
    gguf = parts["transformer"] if row.get("ggufFile") else 0.0  # its bits are its own in every precision
    held = ((sum(parts.values()) - gguf) * precision(row, kind, hardware) + gguf) / GIB
    if hardware.kind == "cuda":
        room = max(room, clip_room_gb(row, kind))
    if row.get("nf4EncoderFootprintGb") and hardware.usable_gb > 49:
        held += (WEIGHTS[row["repo"]]["text_encoder"] - parts["text_encoder"]) / GIB
    return held, room


class MediaWeightsTests(unittest.TestCase):
    def test_every_row_has_its_weights(self) -> None:
        self.assertEqual([name for _, name, _ in ROWS if not WEIGHTS.get(name)], [])

    def test_no_figure_is_below_the_weights_and_room_to_work(self) -> None:
        checked = 0
        for computer in (*MACS, *CARDS, *SPARK, *NO_CARD):
            hardware = hardware_class(computer)
            for kind, name, row in ROWS:
                if fit._platform_gap_reason(fit.platform_gate(row, kind), hardware) or (row.get("cudaOnly") and hardware.kind != "cuda"):
                    continue
                footprint = fit._media_footprint(row, hardware)
                held, room = together_gb(row, kind, WEIGHTS[name], hardware)
                with self.subTest(row=name, kind=hardware.kind, total=hardware.total_gb, usable=hardware.usable_gb):
                    self.assertIsNotNone(footprint)
                    # A measured peak has the room in it: it only has to be more than the weights.
                    self.assertGreaterEqual(footprint[0], held if footprint[2] == "measured" else held + room)
                checked += 1
        self.assertGreater(checked, 1000)

    def test_the_system_memory_holds_what_passes_through_it(self) -> None:
        """Beside an NVIDIA card every part of a diffusers model waits in system memory; stable-diffusion.cpp reads one file
        after the other onto the card, unless it keeps them all back (``--offload-to-cpu``)."""
        for kind, name, row in ROWS:
            if fit.platform_gate(row, kind) == "apple-silicon":
                continue
            streamed = row.get("engine") == "sdcpp" and row["repo"] not in _OFFLOAD_REPOS
            for vram_gb in (12, 24, 48, 96, None):
                parts = dict(WEIGHTS[name])
                if vram_gb and made_four_bit(row, kind) and fit._in_parts(row, vram_gb):
                    parts["transformer"] *= FOUR_BITS
                with self.subTest(row=name, vram=vram_gb):
                    self.assertGreaterEqual(
                        fit._load_gb(row, vram_gb), (max(parts.values()) if streamed else sum(parts.values())) / GIB
                    )


if __name__ == "__main__":
    unittest.main()
