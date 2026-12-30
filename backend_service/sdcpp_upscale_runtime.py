"""Image upscaling (2x and 4x) with Kandinsky ImageSR 2.0 through the staged ``sd`` binary.

sd.cpp runs this model only from a script in its Diffusion Graph Language (``sd -M dgl --script FILE``), not from
plain flags. The script below is sd.cpp's own ``dgl-templates/kandinsky_imagesr/upscale.dgl`` at 999f489 (MIT) with
the paths and the scale filled in here. (400a530 adds a 1x restore and a creativity level to it; its level 4, the
default, is the timestep used here for 2x and for 4x.) It cuts the picture into overlapping 1024-pixel output tiles, restores each
in one Euler step, and blends them. The result is exactly the source size times the scale.

The whole output is held in memory as floats while the tiles are blended, so system memory grows with the size and
GPU memory does not. sd.cpp saves at most 64 x 1024 x 1024 pixels and 16384 a side (``MAX_OUTPUT_PIXELS``).
"""

from __future__ import annotations

import io
import json
import math
import re
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from backend_service.catalog.image_upscale_models import UPSCALE_MODEL_FILE, UPSCALE_REPO, UPSCALE_VAE_FILE
from backend_service.helpers.sdcpp_progress import parse_step
from backend_service.sdcpp_image_runtime import (
    SdCppImageEngine,
    _fetch_file,
    _resolve_sd_binary,
    missing_binary_message,
)

SCALES = (2, 4)
TILE = 1024  # output pixels
# What sd.cpp's image writer accepts (validate_image_shape in src/dgl/ops/image.cpp). It refuses a larger picture only
# at the very end, after every tile has run.
MAX_OUTPUT_PIXELS = 64 * 1024 * 1024
MAX_OUTPUT_SIDE = 16384
SEED = 42  # the template's own; the model restores in one step, so another seed changes little

_SCRIPT = '''# version: 0.0.0
var {
    dit_path = __DIT__
    vae_path = __VAE__
    input_path = __INPUT__
    output_path = __OUTPUT__
    factor = __FACTOR__
    timestep = __TIMESTEP__
}

fn double_angle(weight, step) {
    return tensor::mul(weight, tensor::affine(weight, scale = -4, offset = 4))
}

fn hann_window() {
    # Hann(i) = sin(pi*i/1024)^2. Start at 1/32 of the angle and double it five times.
    angle = tensor::mul(tensor::cast(tensor::arange(0, 1024), "f32"), 3.141592653589793 / 32768)
    squared = tensor::mul(angle, angle)
    sine = tensor::mul(angle, tensor::add(1, tensor::mul(squared, tensor::affine(squared, scale = 1 / 120, offset = -1 / 6))))
    return fold([0, 1, 2, 3, 4], tensor::mul(sine, sine), process = double_angle)
}

fn boundary_window(window, index, count) {
    left = tensor::full([512], 1 - math::min(1, index))
    right = tensor::full([512], 1 - math::min(1, count - index - 1))
    return tensor::maximum(window, tensor::concat([left, right], axis = 0))
}

fn pad_indices(length, tile) {
    padded = length + tile - math::min(length, tile)
    indices = tensor::cast(tensor::arange(0, padded), "f64")
    return tensor::cast(tensor::clamp(indices, 0, length - 1), "i64")
}

fn upscale_tile(state, index, pixels, geometry, predict, vae, rng, sigmas, window) {
    cols = geometry.cols
    row = math::floor(index / cols)
    col = index - row * cols
    side = geometry.side
    left = math::min(col * geometry.stride, geometry.width - side)
    top = math::min(row * geometry.stride, geometry.height - side)
    tile = tensor::crop(pixels, axes = [0, 1], start = [left, top], size = [side, side])
    enlarged = tensor::clamp(tensor::interpolate(tile, [1024, 1024], mode = "bicubic"), 0, 1)
    encoded = vae_encode(vae, enlarged, rng = rng, posterior = "mode")
    # ImageSR uses the FLUX VAE scale without its latent shift.
    latent = tensor::mul(encoded, 0.3611)
    restored = sample(latent, sigmas, predict = predict, method = "euler", rng = rng)
    decoded = vae_decode(vae, tensor::div(restored, 0.3611), dtype = "f32")

    wx = boundary_window(window, col, cols)
    wy = boundary_window(window, row, geometry.rows)
    weight = tensor::mul(wx, tensor::reshape(wy, [1, 1024]))
    x = left * geometry.factor
    y = top * geometry.factor
    pad = [x, geometry.width * geometry.factor - x - 1024, y, geometry.height * geometry.factor - y - 1024]
    return {
        pixels = tensor::add(state.pixels, tensor::pad(tensor::mul(decoded, weight), pad)),
        weights = tensor::add(state.weights, tensor::pad(weight, pad))
    }
}

fn main() {
    dit = load_dit(dit_path, attn_type = "flash")
    vae = load_vae(vae_path, family = "flux")
    input = image::to_f32(image::load(input_path), channels = 3)
    shape = tensor::shape(input)
    side = math::floor(1024 / factor)
    stride = math::floor(3 * side / 4)
    padded_x = tensor::index_select(input, axis = 0, indices = pad_indices(shape[0], side))
    pixels = tensor::index_select(padded_x, axis = 1, indices = pad_indices(shape[1], side))
    padded = tensor::shape(pixels)
    width = padded[0]
    height = padded[1]
    cols = 1 + math::ceil_div(width - side, stride)
    rows = 1 + math::ceil_div(height - side, stride)
    geometry = {width = width, height = height, cols = cols, rows = rows, side = side, stride = stride, factor = factor}
    initial = {pixels = tensor::zeros([width * factor, height * factor, 3, 1]), weights = tensor::zeros([width * factor, height * factor])}
    tiles = tensor::to_list(tensor::arange(0, cols * rows))
    sum = fold(tiles, initial, process = upscale_tile, pixels = pixels, geometry = geometry, predict = predictor(dit, {}),
               vae = vae, rng = make_rng("cuda", seed = __SEED__), sigmas = tensor::vector([timestep, 0.0]), window = hann_window())
    cropped = tensor::crop(tensor::div(sum.pixels, sum.weights), axes = [0, 1], start = [0, 0], size = [shape[0] * factor, shape[1] * factor])
    # A plain statement: image::save returns a path only in newer builds.
    image::save(output_path, image::to_u8(cropped))
}
'''

# The checkpoint's calibrated timestep per scale.
_TIMESTEPS = {2: 0.15, 4: 0.244}


class UpscaleRefused(ValueError):
    """The picture cannot be upscaled here; the message says why and what to try."""


@dataclass(frozen=True)
class UpscaledImage:
    data: bytes
    width: int
    height: int
    duration_seconds: float
    timings: dict[str, Any] | None


def build_script(*, dit: Path, vae: Path, source: Path, output: Path, scale: int) -> str:
    """The DGL script for one picture. Strings are JSON literals, so any file name is safe in it."""
    values = {
        "__DIT__": json.dumps(dit.as_posix(), ensure_ascii=False),
        "__VAE__": json.dumps(vae.as_posix(), ensure_ascii=False),
        "__INPUT__": json.dumps(source.as_posix(), ensure_ascii=False),
        "__OUTPUT__": json.dumps(output.as_posix(), ensure_ascii=False),
        "__FACTOR__": str(int(scale)),
        "__TIMESTEP__": repr(_TIMESTEPS[scale]),
        "__SEED__": str(SEED),
    }
    # One pass, so a placeholder inside a file name is left alone.
    return re.sub("|".join(values), lambda match: values[match.group(0)], _SCRIPT)


def tile_count(width: int, height: int, scale: int) -> int:
    """How many tiles the script runs for a source of this size (same geometry as the script)."""
    side = TILE // scale
    stride = 3 * side // 4
    cols = 1 + math.ceil(max(0, width - side) / stride)
    rows = 1 + math.ceil(max(0, height - side) / stride)
    return cols * rows


def check_output_size(width: int, height: int, scale: int) -> tuple[int, int]:
    """The output size, or ``UpscaleRefused`` when sd.cpp cannot hold a picture that large."""
    out_width, out_height = width * scale, height * scale
    if out_width * out_height > MAX_OUTPUT_PIXELS or max(out_width, out_height) > MAX_OUTPUT_SIDE:
        hint = "Try 2x, or a smaller image." if scale > 2 else "Try a smaller image."
        raise UpscaleRefused(
            f"This image is too large to upscale {scale}x: the result would be {out_width} x {out_height} pixels, "
            f"and the limit is {MAX_OUTPUT_PIXELS / 1e6:.0f} megapixels and {MAX_OUTPUT_SIDE} pixels a side. {hint}"
        )
    return out_width, out_height


def open_source(path: Path) -> Any:
    """The picture upright (camera rotation applied), fully read; ``UpscaleRefused`` when it cannot be."""
    from PIL import Image, ImageOps  # noqa: PLC0415

    try:
        with Image.open(path) as image:
            check_output_size(*image.size, 2)  # before the pixels are unpacked
            image.load()
            return ImageOps.exif_transpose(image)
    except UpscaleRefused:
        raise
    except Exception as exc:  # noqa: BLE001 - Pillow raises many types for a broken file
        raise UpscaleRefused(f"{path.name} could not be read as an image.") from exc


class SdCppUpscaler:
    """Runs the upscale script; progress, cancel and errors go the same way as an sd.cpp image run."""

    def __init__(self) -> None:
        self._engine = SdCppImageEngine()

    def probe(self) -> dict[str, Any]:
        return self._engine.probe()

    def upscale(self, source: Path, scale: int, *, model_name: str) -> UpscaledImage:
        from backend_service.progress import IMAGE_PROGRESS, PHASE_LOADING, PHASE_SAVING  # noqa: PLC0415

        if scale not in _TIMESTEPS:
            raise UpscaleRefused("The upscaler makes an image 2x or 4x larger.")
        binary = _resolve_sd_binary()
        if binary is None:
            raise RuntimeError(missing_binary_message())
        picture = open_source(source)
        width, height = picture.size
        out_width, out_height = check_output_size(width, height, scale)
        tiles = tile_count(width, height, scale)
        started = time.perf_counter()
        IMAGE_PROGRESS.begin(
            run_label=f"{model_name} · {out_width}x{out_height} · sd.cpp",
            total_steps=tiles,
            phase=PHASE_LOADING,
            message=f"Loading {model_name}",
        )
        try:
            with tempfile.TemporaryDirectory(prefix="chaosengine-upscale-") as tmpdir:
                folder = Path(tmpdir)
                # A plain RGB PNG under a plain name: sd.cpp reads no camera rotation and no WebP variants.
                clean = folder / "input.png"
                picture.convert("RGB").save(clean, compress_level=1)
                script = folder / "upscale.dgl"
                output = folder / "output.png"
                script.write_text(
                    build_script(
                        dit=Path(_fetch_file(UPSCALE_REPO, UPSCALE_MODEL_FILE)),
                        vae=Path(_fetch_file(UPSCALE_REPO, UPSCALE_VAE_FILE)),
                        source=clean, output=output, scale=scale,
                    ),
                    encoding="utf-8", newline="\n",
                )
                data = self._engine._run_subprocess(
                    args=[str(binary), "-M", "dgl", "--script", str(script)],
                    config=None, output_path=output, on_line=TileProgress(tiles),
                )
            IMAGE_PROGRESS.set_phase(PHASE_SAVING, message="Saving")
            data = _with_alpha(data, picture)
        finally:
            IMAGE_PROGRESS.finish()
        return UpscaledImage(
            data=data, width=out_width, height=out_height,
            duration_seconds=round(max(0.1, time.perf_counter() - started), 1),
            timings=IMAGE_PROGRESS.last_timings(),
        )


class TileProgress:
    """Counts tiles in sd.cpp's output: every tile is its own one-step sampling run, so each prints "1/1"."""

    def __init__(self, total: int) -> None:
        self.total = total
        self.done = 0

    def __call__(self, line: str) -> None:
        from backend_service.progress import IMAGE_PROGRESS, PHASE_DIFFUSING  # noqa: PLC0415

        if parse_step(line) != (1, 1):
            return
        if self.done == 0:
            IMAGE_PROGRESS.set_phase(PHASE_DIFFUSING, message="Upscaling")
        self.done = min(self.total, self.done + 1)
        IMAGE_PROGRESS.set_step(self.done, total=self.total)


def _with_alpha(data: bytes, picture: Any) -> bytes:
    """Put a transparent source's transparency back, resized; the model works on colour only."""
    if "A" not in picture.getbands() and "transparency" not in picture.info:
        return data
    from PIL import Image  # noqa: PLC0415

    with Image.open(io.BytesIO(data)) as image:
        result = image.convert("RGB")
    result.putalpha(picture.convert("RGBA").getchannel("A").resize(result.size, Image.Resampling.LANCZOS))
    buffer = io.BytesIO()
    result.save(buffer, format="PNG")
    return buffer.getvalue()
