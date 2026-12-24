"""Recommended Studio settings per image / video model and machine: the data.

The rules that read this table (which settings an engine accepts, the measured / estimated
basis, clamping) live in ``backend_service/helpers/recommendations.py``.

``_ENTRIES`` is keyed by variant id and by hardware: an entry can apply everywhere, to one
kind of machine (``apple`` / ``cuda`` / ``cpu``), to one bucket (``apple-64``) or to machines
below a usable-memory size; later matching entries override earlier ones. ``_MEASURED`` holds
settings timed on a machine; a key counts as measured only on a machine with the same bucket
and chip. Every reason is one line a user reads in the Studio panel: say where a value comes
from (model card, upstream docs, an FU row, a run) and never claim a timing that was not taken.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from backend_service.helpers.said import Said

if TYPE_CHECKING:
    from backend_service.helpers.hardware_class import HardwareClass


@dataclass(frozen=True)
class _Entry:
    kind: str
    # Variant ids; a trailing "*" matches an id prefix. Ids, not repos: the FLUX.1-dev LoRA,
    # mflux and GGUF rows share the base repo but need different settings.
    match: tuple[str, ...]
    settings: dict[str, Any]
    reasons: dict[str, str]
    hardware: str = "*"  # "*", "apple", "cuda", "cpu" or a bucket such as "apple-64"
    below_usable_gb: float | None = None

    def matches(self, variant: dict[str, Any], kind: str, hardware: HardwareClass) -> bool:
        if kind != self.kind:
            return False
        ident = str(variant.get("id") or "")
        if not any(
            ident.startswith(pattern[:-1]) if pattern.endswith("*") else ident == pattern
            for pattern in self.match
        ):
            return False
        if self.hardware != "*" and self.hardware not in {hardware.kind, hardware.bucket}:
            return False
        if self.hardware == "cpu" and variant.get("engineDevice") == "vulkan":
            return False  # this row's engine uses the graphics card of a PC the other engines run on the CPU of (D0297)
        if self.below_usable_gb is not None and hardware.usable_gb >= self.below_usable_gb:
            return False
        return True


@dataclass(frozen=True)
class _Measurement:
    """Settings timed on one machine; ``basis`` is measured only on a matching machine."""

    bucket: str
    chip: str
    keys: frozenset[str]
    reasons: dict[str, str] = field(default_factory=dict)


def _line(key: str, text: str) -> Said:
    """One reason and its key in the page's catalogue (``settingsReason``). The page shows one line for a size, that of
    its width, so the reason of a height needs none."""
    return Said(text, {"key": key})


_FBCACHE_IMAGE = _line("fbcacheImage", "First Block Cache at 0.12 skips repeated transformer work between similar steps: about 1.8x faster on FLUX.1-dev with no visible change, by the diffusers team's own figures.")
_FBCACHE_VIDEO = _line("fbcacheVideo", "First Block Cache at the video threshold 0.08 skips repeated transformer work between similar steps; 0.08 is the tighter setting that keeps motion consistent.")
_NO_CACHE_WAN_TI2V = _line("noCacheWan", "First Block Cache and the other caches save time on this model only at settings that change the clip. Left off so the same seed gives the same clip.")
_CFG_DECAY_VIDEO = _line("cfgDecayVideo", "Relaxes guidance toward 1.5 over the run so late steps stop over-saturating; flow-match video models only.")
_FP8 = _line("fp8", "Stores the transformer in FP8 (about half the memory) on RTX 40-series and newer cards; older cards skip it.")
_CPU_SIZE = _line("cpuSize", "CPU only: a 512 px image is about a quarter of the work per step of a 1024 px one.")

_ENTRIES: tuple[_Entry, ...] = (
    # ---- Image, diffusers -------------------------------------------------------------
    _Entry(
        "image",
        ("black-forest-labs/FLUX.1-dev",),
        {"cacheStrategy": "fbcache", "cacheThreshold": 0.12},
        {"cacheStrategy": _FBCACHE_IMAGE, "cacheThreshold": _FBCACHE_IMAGE},
    ),
    _Entry(
        "image",
        ("stabilityai/stable-diffusion-xl-base-1.0",),
        {"sampler": "ays_dpmpp_2m_sdxl", "steps": 10},
        {
            "sampler": _line("aysSampler", "NVIDIA's Align Your Steps schedule for SDXL keeps detail at 10 steps where Karras and Euler look soft."),
            "steps": _line("aysSteps", "The Align Your Steps schedule has 10 steps."),
        },
    ),
    _Entry(
        "image",
        ("black-forest-labs/FLUX.1-dev", "black-forest-labs/FLUX.2-dev", "Qwen/Qwen-Image"),
        {"fp8LayerwiseCasting": True},
        {"fp8LayerwiseCasting": _FP8},
        hardware="cuda",
        below_usable_gb=25,
    ),
    # ---- Image, mflux (Apple Silicon) -------------------------------------------------
    _Entry(
        "image",
        ("speridlabs/iris-3b-mflux",),
        {"width": 1024, "height": 1024},
        {
            "width": _line("irisSize", "1024 px is Iris-3B's native size; it paints pixels directly, so 512 px comes out blocky."),
            "height": "1024 px is Iris-3B's native size.",
        },
    ),
    _Entry(
        "image",
        ("Qwen/Qwen-Image-2.1-Turbo-mflux",),
        {"width": 1024, "height": 1024},
        {
            "width": _line("tunedSize", "1024 px is the size the model is tuned for."),
            "height": "1024 px is the size the model is tuned for.",
        },
    ),
    _Entry(
        "image",
        ("Qwen/Qwen-Image-2.1-mflux", "Qwen/Qwen-Image-2.1-mflux-q8"),
        {"width": 1024, "height": 1024},
        {
            "width": _line("tunedSize", "1024 px is the size the model is tuned for."),
            "height": "1024 px is the size the model is tuned for.",
        },
    ),
    _Entry(
        "image",
        ("black-forest-labs/flux-3-image-klein-mflux",),
        {"width": 1024, "height": 1024},
        {
            "width": _line("tunedSize", "1024 px is the size the model is tuned for."),
            "height": "1024 px is the size the model is tuned for.",
        },
    ),
    # ---- Image, any engine on a CPU-only host -----------------------------------------
    _Entry(
        "image",
        ("*",),
        {"width": 512, "height": 512},
        {"width": _CPU_SIZE, "height": _CPU_SIZE},
        hardware="cpu",
    ),
    # ---- Video, ltx-2-mlx (Apple Silicon) ---------------------------------------------
    _Entry(
        "video",
        ("dgrauet/ltx-2.3-mlx-q4", "dgrauet/ltx-2.3-mlx-q8"),
        {"width": 768, "height": 512, "numFrames": 97, "fps": 24},
        {
            "width": _line("ltx23Size", "768 x 512 suits this model; it renders in two stages and upscales 2x."),
            "height": "768 x 512 suits this model.",
            "numFrames": _line("ltx23Frames", "97 frames is a 4 s clip at 24 fps, the ltx-2-mlx default length; memory barely grows with a longer clip."),
            "fps": _line("ltx23Fps", "LTX-2.3 was trained at 24 fps; other rates drift out of distribution."),
        },
    ),
    _Entry(
        "video",
        ("dgrauet/ltx-2.5-mlx-q4",),
        {"width": 768, "height": 512, "fps": 24},
        {
            "width": _line("ltx25Size", "768 x 512, as for LTX-2.3: the same two-stage pipeline."),
            "height": "768 x 512, as for LTX-2.3: the same two-stage pipeline.",
            "fps": _line("ltx25Fps", "The LTX-2 family is trained at 24 fps."),
        },
    ),
    # ---- Video, diffusers -------------------------------------------------------------
    _Entry(
        "video",
        ("Lightricks/LTX-Video", "Lightricks/LTX-Video-gguf-*"),
        {"cfgDecay": True, "cacheStrategy": "fbcache", "cacheThreshold": 0.08},
        {
            "guidance": _line("ltxGuidance", "LTX-Video is flow-matching; guidance above about 3.5 over-saturates (Lightricks card: 3)."),
            "cfgDecay": _CFG_DECAY_VIDEO,
            "cacheStrategy": _FBCACHE_VIDEO,
            "cacheThreshold": _FBCACHE_VIDEO,
        },
    ),
    _Entry(
        "video",
        ("Wan-AI/Wan2.1-T2V-1.3B-Diffusers", "Wan-AI/Wan2.1-T2V-14B-Diffusers", "samuelchristlie/Wan2.1-T2V-1.3B-GGUF-*", "city96/Wan2.1-T2V-14B-gguf-*"),
        {"cfgDecay": True, "cacheStrategy": "fbcache", "cacheThreshold": 0.08},
        {
            "cfgDecay": _CFG_DECAY_VIDEO,
            "cacheStrategy": _FBCACHE_VIDEO,
            "cacheThreshold": _FBCACHE_VIDEO,
        },
    ),
    _Entry(
        "video",
        ("Wan-AI/Wan2.2-TI2V-5B-Diffusers",),
        {"cacheStrategy": "none"},
        {"cacheStrategy": _NO_CACHE_WAN_TI2V},
    ),
    _Entry(
        "video",
        ("Wan-AI/Wan2.2-T2V-A14B-Diffusers",),
        {"cfgDecay": True, "cacheStrategy": "fbcache", "cacheThreshold": 0.08},
        {
            "cfgDecay": _CFG_DECAY_VIDEO,
            "cacheStrategy": _FBCACHE_VIDEO,
            "cacheThreshold": _FBCACHE_VIDEO,
        },
    ),
    _Entry(
        "video",
        ("hunyuanvideo-community/HunyuanVideo",),
        {"cfgDecay": True, "cacheStrategy": "fbcache", "cacheThreshold": 0.08},
        {
            "cfgDecay": _CFG_DECAY_VIDEO,
            "cacheStrategy": _FBCACHE_VIDEO,
            "cacheThreshold": _FBCACHE_VIDEO,
        },
    ),
    _Entry(
        "video",
        ("genmo/mochi-1-preview",),
        {"steps": 64, "guidance": 4.5, "cacheStrategy": "fbcache", "cacheThreshold": 0.08},
        {
            "steps": _line("mochiSteps", "64 steps is Genmo's reference pipeline setting."),
            "guidance": _line("mochiGuidance", "4.5 is the guidance in Genmo's reference pipeline."),
            "cacheStrategy": _FBCACHE_VIDEO,
            "cacheThreshold": _FBCACHE_VIDEO,
        },
    ),
    _Entry(
        "video",
        ("THUDM/CogVideoX-2b", "THUDM/CogVideoX-5b", "THUDM/CogVideoX1.5-5B"),
        {"cacheStrategy": "fbcache", "cacheThreshold": 0.08},
        {
            "cacheStrategy": _FBCACHE_VIDEO,
            "cacheThreshold": _FBCACHE_VIDEO,
        },
    ),
    _Entry(
        "video",
        ("leejet/MiniMax-H3-GGUF~*",),
        {},
        {"steps": _line("h3Steps", "20 steps is the engine's own count; the model's authors name none.")},
    ),
    _Entry(
        "video",
        ("Wan-AI/Wan2.1-T2V-14B-Diffusers", "Wan-AI/Wan2.2-T2V-A14B-Diffusers", "hunyuanvideo-community/HunyuanVideo"),
        {"fp8LayerwiseCasting": True},
        {"fp8LayerwiseCasting": _FP8},
        hardware="cuda",
        below_usable_gb=25,
    ),
)

# Settings timed on this repo's test machine (M4 Max, 64 GB), through the app's own
# generate routes, fixed prompts and seeds; wall time per image or clip with the model
# already loaded. Every number and command is in ProjectHub progress/settings-rec.md.
_M4_MAX = "Apple M4 Max"
_MEASURED: dict[str, tuple[_Measurement, ...]] = {
    "speridlabs/iris-3b-mflux": (
        _Measurement(
            "apple-64",
            _M4_MAX,
            frozenset({"steps", "width", "height"}),
            {
                "steps": _line("irisStepsTimed", "4 steps is what the model is made for; 24 gave the same picture."),
                "width": _line("irisSizeTimed", "1024 px takes about 12 s and 13 GB on this computer; 768 px is quicker, not better, and needs the same memory."),
                "height": "1024 px takes about 12 s and 13 GB on this computer.",
            },
        ),
    ),
    "black-forest-labs/flux-3-image-klein-mflux": (
        _Measurement(
            "apple-64",
            _M4_MAX,
            frozenset({"steps", "width", "height"}),
            {
                "steps": _line("kleinStepsTimed", "8 steps takes about 40 s per picture on this computer, about half the time of the maker's 16, with no visible difference."),
                "width": _line("kleinSizeTimed", "1024 px takes about 40 s at 8 steps and 15 GB on this computer."),
                "height": "1024 px takes about 40 s at 8 steps and 15 GB on this computer.",
            },
        ),
    ),
    "dgrauet/ltx-2.3-mlx-q4": (
        _Measurement(
            "apple-64",
            _M4_MAX,
            frozenset({"width", "height", "numFrames", "fps"}),
            {
                "width": _line("ltx23SizeTimed", "768 x 512 makes a 4 s clip in a little over 2 minutes on this computer with about 15 GB; 1280 x 704 takes about 6 minutes for 5 s."),
                "height": "768 x 512 makes a 4 s clip in a little over 2 minutes on this computer with about 15 GB.",
                "numFrames": _line("ltx23FramesTimed", "97 frames is a 4 s clip at 24 fps; a shorter clip is quicker and needs the same memory."),
                "fps": _line("ltx23FpsTimed", "LTX-2.3 was trained at 24 fps."),
            },
        ),
    ),
    "Qwen/Qwen-Image-2.1-mflux": (
        _Measurement(
            "apple-64",
            _M4_MAX,
            frozenset({"steps", "width", "height"}),
            {
                "steps": _line("qwenStepsTimed", "40 steps takes about 4.5 minutes per picture on this computer. 28 takes about 3 and looks close: use it for drafts."),
                "width": _line("qwenSizeTimed", "1024 px takes about 4.5 minutes at 40 steps on this computer, and up to 50 GB of memory."),
                "height": "1024 px takes about 4.5 minutes at 40 steps on this computer, and up to 50 GB of memory.",
            },
        ),
    ),
    "Qwen/Qwen-Image-2.1-Turbo-mflux": (
        _Measurement(
            "apple-64",
            _M4_MAX,
            frozenset({"steps", "width", "height"}),
            {
                "steps": _line("turboStepsTimed", "8 steps takes about 75 s per picture on this computer. 6 is a little quicker and looks close, but the model is made for 8."),
                "width": _line("turboSizeTimed", "1024 px takes about 75 s on this computer, and up to 50 GB of memory."),
                "height": "1024 px takes about 75 s on this computer, and up to 50 GB of memory.",
            },
        ),
    ),
}
