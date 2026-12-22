"""Will this model fit on this machine? One answer for the chat, image, video and music catalogs.

``variant_fit`` turns a catalog variant and a ``HardwareClass`` into the ``fit`` dict the
Models pages show as a badge::

    {"status": "fits" | "tight" | "wont-fit" | "unknown",
     "needGb": 18.4, "usableGb": 51.8, "headroomPct": 64,
     "reason": "...", "basis": "measured" | "estimated"}

The number compared against the machine is the memory the model needs once loaded, as a share of
``HardwareClass.usable_gb``: up to 70 % is ``fits``, up to 92 % is ``tight``, above is ``wont-fit``.

* Chat: the weights (file size) plus a 10 % runtime share (the same share ``/api/models/memory-check``
  adds) plus the native KV cache at an 8K context. The cache is sized from the model's own layout
  when it is on disk (``helpers.model_arch``); a model that is not downloaded is never looked up
  on the Hub from here (a catalog request must not wait on 100 network calls), so its cache comes
  from a parameter-count table. A row that states its own ``estimatedMemoryGb`` replaces the
  weights-plus-runtime part. On a discrete NVIDIA card a mixture-of-experts model that does not fit is ``tight``
  with an ``offload`` entry when it fits with some experts in system RAM (``helpers.moe_offload``, FU-550).
* Music: the catalog's measured generation peak (``helpers.music_fit``).
* Image and video: the catalog's runtime footprint for this hardware (``runtimeFootprintMpsGb`` on a
  Mac, ``runtimeFootprintCudaGb`` on an NVIDIA GPU, ``runtimeFootprintCpuGb`` without a graphics card, else
  ``runtimeFootprintGb``), falling back to the download size x 1.3. Without a graphics card such a model stays
  ``tight`` up to ``media_usable_gb``, with ``slow`` set.

``basis`` is ``measured`` only for a footprint that was read from a run on Apple Silicon (the
variants listed in ``MEASURED_FOOTPRINTS``, which mirror the "measured" comments in the catalogs, or
a catalog row that sets ``footprintBasis: "measured"``). A variant that cannot run on this kind of
machine (an MLX build on Windows, a CUDA build on a Mac) is ``unknown`` with the reason, never
``wont-fit``.

``best_fit_variant_id`` picks one variant per family: the newest release that ``fits``, then the
faster one, then the smaller.
"""

from __future__ import annotations

import logging
import math
import re
from typing import Any, Callable

from backend_service.helpers.hardware_class import HardwareClass, host_hardware_class

logger = logging.getLogger(__name__)

# Share of usable memory: at or below FITS_MAX_SHARE the model fits with room to spare, at or
# below TIGHT_MAX_SHARE it runs but leaves little for the rest of the machine.
FITS_MAX_SHARE = 0.70
TIGHT_MAX_SHARE = 0.92
_SHARE_EPSILON = 1e-9

# Pictures and clips on a computer without a graphics card (D0305): quality first, people may wait. A model that takes more
# than the shares above is ``tight``, not left out, up to all of the memory but the larger of these, which the system and
# the app keep.
NO_CARD_RESERVE_MIN_GB = 8.0
NO_CARD_RESERVE_SHARE = 0.25

# The Models list's chat estimate: native f16 cache at this context. It stays at 8K while the launch default is
# 32K: the catalog's measuredGpuGb figures were taken at 8K, and without the model's real layout the parameter
# table's cache at 32K added about 6 GB, calling Qwen-class rows that run at 32K on a 24 GB card "won't fit".
# The launch dialog checks the context actually chosen (/api/models/memory-check).
DEFAULT_CHAT_CONTEXT_TOKENS = 8192
# Memory a loaded model holds beyond its files (runtime buffers, compute graph); the same share
# the launch modal's load check (/api/models/memory-check) adds to the weights.
CHAT_RUNTIME_SHARE = 0.10
# Image / video pipelines hold more than the checkpoint (text encoder, VAE, activations).
MEDIA_SIZE_FACTOR = 1.3
# The same without a graphics card, where PyTorch runs in full precision: twice a half-precision download, and room to work.
# stable-diffusion.cpp keeps the file as it is.
CPU_MEDIA_SIZE_FACTOR = 2.3
# Decode reads the cache for a typical turn, not the whole window (see helpers.cache).
_SPEED_KV_TOKENS = 2048
# Share of a diffusers pipeline's full footprint that is on a discrete card at once under model CPU offload (one
# component plus activations), measured on an RTX 4090 at each row's recommended size: FLUX.2 Klein 4B 9.1 of 20.8 GB
# (0.44), Wan 2.2 TI2V 5B 17.3 of 22 GB (0.79, 1280x704 x 121 frames), LTX-2.3 4-bit 21 of 26 GB (0.81). Video keeps
# far more activation memory than a still image, so the two kinds get their own share.
CUDA_OFFLOAD_SHARE = {"image": 0.55, "video": 0.8}

# Footprints that came from a run on an M4 Max (the catalog comments say "measured"): variant id ->
# the footprint key the figure sits under. Rows whose number was copied from a sibling or scaled
# from another row are left out on purpose.
MEASURED_FOOTPRINTS: dict[str, str] = {
    "Qwen/Qwen-Image-2.1-mflux": "runtimeFootprintMpsGb",     # 46-50 GB peak at 1024 px / 40 steps (28.7-29.9 was an early undercount)
    "speridlabs/iris-3b-mflux": "runtimeFootprintMpsGb",      # peak MLX memory at 768x768
    "prince-canuma/LTX-2.3-distilled": "runtimeFootprintGb",  # 37.2 GB mlx-video peak, 40.0 GB process
    "dgrauet/ltx-2.3-mlx-q4": "runtimeFootprintGb",           # 15-18 GB sampled, 4-10 s clips
    "Qwen/Qwen-Image-2.1-Turbo-mflux": "runtimeFootprintMpsGb",  # 46-50 GB peak, 1024 px / 8 steps
}

_MEDIA_FOOTPRINT_KEYS: dict[str, tuple[str, str]] = {
    "apple": ("runtimeFootprintMpsGb", "runtimeFootprintGb"),
    "cuda": ("runtimeFootprintCudaGb", "runtimeFootprintGb"),
    "cpu": ("runtimeFootprintCpuGb", "runtimeFootprintGb"),
}

# KV bytes per token (native f16 cache) for a model that is not on disk, by parameter count:
# layers x KV heads x head dim x 2 (K and V) x 2 bytes for typical grouped-query models. Hybrid and
# sliding-window models cache less, so this leans safe.
_KV_BYTES_PER_TOKEN_BY_PARAMS: tuple[tuple[float, int], ...] = (
    (3.0, 28 * 4 * 128 * 4),
    (9.0, 36 * 8 * 128 * 4),
    (20.0, 40 * 8 * 128 * 4),
    (40.0, 64 * 8 * 128 * 4),
    (80.0, 80 * 8 * 128 * 4),
    (math.inf, 96 * 8 * 128 * 4),
)

# Bytes per weight by quantisation label, used only when a row has no file size.
_BYTES_PER_WEIGHT: tuple[tuple[tuple[str, ...], float], ...] = (
    (("1-bit", "q1_"), 0.15),
    (("2-bit", "q2_", "ternary"), 0.30),
    (("3-bit", "q3_", "dq3"), 0.44),
    (("4-bit", "q4_", "iq4", "mxfp4", "nf4", "ud-q4"), 0.58),
    (("5-bit", "q5_"), 0.68),
    (("6-bit", "q6_"), 0.80),
    (("8-bit", "q8_", "fp8"), 1.06),
)

_ACTIVE_PARAMS_RE = re.compile(r"[-_ .]a(\d+(?:\.\d+)?)b(?![a-z0-9])")
_RELEASE_RE = re.compile(r"(\d{4})(?:-(\d{1,2}))?")


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def _positive(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if value > 0 and math.isfinite(value) else None


def _release_key(variant: dict[str, Any]) -> tuple[int, int]:
    match = _RELEASE_RE.match(str(variant.get("releaseDate") or "").strip())
    if not match:
        return (0, 0)
    return (int(match.group(1)), int(match.group(2) or 0))


def _context_label(tokens: int) -> str:
    return f"{round(tokens / 1024)}K" if tokens >= 1024 else str(tokens)


def classify_share(need_gb: float, usable_gb: float) -> str:
    """``fits`` / ``tight`` / ``wont-fit`` for ``need_gb`` against ``usable_gb``."""
    share = need_gb / usable_gb
    if share <= FITS_MAX_SHARE + _SHARE_EPSILON:
        return "fits"
    if share <= TIGHT_MAX_SHARE + _SHARE_EPSILON:
        return "tight"
    return "wont-fit"


def _without_card(hardware: HardwareClass) -> bool:
    """A computer whose models run on the processor. A PC with an AMD or Intel card is ``cpu`` too and its label says
    "Vulkan graphics": stable-diffusion.cpp runs on that card, whose memory is not known, so it keeps the careful rule."""
    return hardware.kind == "cpu" and not hardware.label.startswith("Vulkan")


def media_usable_gb(hardware: HardwareClass) -> float:
    """What a picture or clip model can use here: ``usable_gb``, and without a graphics card all but the reserve above."""
    if not _without_card(hardware):
        return hardware.usable_gb
    reserve = max(NO_CARD_RESERVE_MIN_GB, hardware.total_gb * NO_CARD_RESERVE_SHARE)
    return max(hardware.usable_gb, hardware.total_gb - reserve)


# ---------------------------------------------------------------------------
# platform gate (mirrors src/utils/platform.ts)
# ---------------------------------------------------------------------------

def platform_gate(variant: dict[str, Any], kind: str) -> str:
    """``apple-silicon`` / ``cuda`` / ``any``: the hardware a variant's engine needs."""
    if kind == "chat":
        backend = str(variant.get("backend") or "").strip().lower()
        if backend in {"mlx", "mlx-lm", "mtplx", "tensorfold"}:
            return "apple-silicon"
        if backend == "vllm":
            return "cuda"
        return "any"
    runtime = str(variant.get("runtime") or "").strip().lower()
    engine = str(variant.get("engine") or "").strip().lower()
    repo = str(variant.get("repo") or "").strip().lower()
    tags = {str(tag).lower() for tag in (variant.get("styleTags") or [])}
    if (
        variant.get("mlxOnly") is True
        or engine in {"mflux", "mlx-video"}
        or "mflux" in runtime
        or "mlx-video" in runtime
        or "mlx native" in runtime
        or repo.startswith("prince-canuma/")
        or "apple-silicon" in tags
    ):
        return "apple-silicon"
    if "nunchaku" in runtime or "cuda" in tags or variant.get("loadQuantization") == "nf4" or "bnb-nf4" in repo:
        return "cuda"  # bitsandbytes makes and runs the 4-bit parts on an NVIDIA card only
    return "any"


def _platform_gap_reason(gate: str, hardware: HardwareClass) -> str | None:
    """Why a variant of this gate cannot run on ``hardware``, or None when it can."""
    if gate == "apple-silicon" and hardware.kind != "apple":
        return "Needs Apple Silicon (MLX); this machine cannot run it."
    if gate == "cuda" and hardware.kind != "cuda":
        where = "this Mac has none" if hardware.kind == "apple" else "no NVIDIA GPU was found here"
        return f"Needs an NVIDIA GPU (CUDA); {where}."
    return None


# ---------------------------------------------------------------------------
# chat
# ---------------------------------------------------------------------------

def _bytes_per_weight(quantization: str) -> float:
    lowered = quantization.lower()
    for markers, factor in _BYTES_PER_WEIGHT:
        if any(marker in lowered for marker in markers):
            return factor
    return 2.0  # BF16 / FP16 / unknown


def _chat_weights_gb(variant: dict[str, Any]) -> float | None:
    size = _positive(variant.get("sizeGb"))
    if size:
        return size
    params = _positive(variant.get("paramsB"))
    return params * _bytes_per_weight(str(variant.get("quantization") or "")) if params else None


def _params_equivalent_b(variant: dict[str, Any], weights_gb: float) -> float:
    """Parameter count for the cache table; rows with an unknown total derive it from the file size."""
    return _positive(variant.get("paramsB")) or weights_gb / 0.58


def _kv_bytes_per_token(variant: dict[str, Any], weights_gb: float) -> int:
    params = _params_equivalent_b(variant, weights_gb)
    for limit, per_token in _KV_BYTES_PER_TOKEN_BY_PARAMS:
        if params <= limit:
            return per_token
    return _KV_BYTES_PER_TOKEN_BY_PARAMS[-1][1]


def _chat_context(variant: dict[str, Any], context_tokens: int) -> int:
    window = variant.get("maxContext")
    if isinstance(window, (int, float)) and not isinstance(window, bool) and window > 0:
        return int(min(context_tokens, window))
    return context_tokens


def _chat_cache_gb(variant: dict[str, Any], weights_gb: float, arch: Any, context_tokens: int) -> float:
    if arch is not None:
        return arch.cache_bytes(context_tokens) / 1024 ** 3
    return _kv_bytes_per_token(variant, weights_gb) * context_tokens / 1024 ** 3


def _chat_fit_numbers(
    variant: dict[str, Any],
    arch: Any,
    explicit_memory_gb: float | None,
    context_tokens: int,
    layout: Any = None,
) -> tuple[float, str] | None:
    """``(need GB, reason)`` for a chat variant, or None without any size information.

    ``layout`` (``helpers.gguf_layout``, a downloaded GGUF on a discrete NVIDIA card) replaces the weights with
    what llama.cpp puts on the card, plus its compute buffer, measured to within 5 % on an RTX 4090.
    """
    weights = _chat_weights_gb(variant)
    explicit = _positive(explicit_memory_gb)
    if weights is None and explicit is None:
        return None
    ctx = _chat_context(variant, context_tokens)
    reference = weights if weights is not None else explicit
    cache = _chat_cache_gb(variant, reference, arch, ctx)
    label = _context_label(ctx)
    if layout is not None:
        from backend_service.helpers.chat_memory import llama_gpu_need

        parts = llama_gpu_need(layout, cache * 1024 ** 3)
        return parts["needGb"], (
            f"On the GPU: weights {parts['weightsGpuGb']:.1f} GB + {cache:.1f} GB cache at {label} context + "
            f"{parts['computeGb']:.1f} GB working memory; {parts['hostGb']:.1f} GB of embeddings stay in system RAM"
        )
    if explicit is not None:
        return explicit + cache, f"Model {explicit:.1f} GB (catalog estimate) + {cache:.1f} GB cache at {label} context"
    runtime = weights * CHAT_RUNTIME_SHARE
    if str(variant.get("backend") or "") == "vllm":
        # vLLM takes its whole memory pool when it starts, sized from the weights, not what the reply uses (B1414).
        from backend_service.inference._vllm_server import reserved_bytes

        pool = reserved_bytes(int(weights * 1024 ** 3), int(cache * 1024 ** 3)) / 1024 ** 3
        if pool > weights + runtime + cache:
            return pool, (
                f"vLLM reserves {pool:.1f} GB when it starts: weights {weights:.1f} GB x 1.3 plus "
                f"{pool - weights * 1.3:.1f} GB for its cache pool"
            )
    return (
        weights + runtime + cache,
        f"Weights {weights:.1f} GB + {runtime:.1f} GB runtime + {cache:.1f} GB cache at {label} context",
    )


def _expert_offload_fit(
    variant: dict[str, Any], arch: Any, layout: Any, context_tokens: int, hardware: HardwareClass,
) -> tuple[float, str, dict[str, Any]] | None:
    """``(GPU GB, reason, offload)`` for a mixture-of-experts GGUF that does not fit a discrete card but runs with
    some experts in system RAM (llama.cpp ``--n-cpu-moe``, FU-550), or None when it is not one or RAM is too small.

    The card is filled to the "tight" share; the rest of the experts go to RAM, which may take ``RAM_SHARE`` of the
    machine's memory. A downloaded file is split from its tensor table, any other row from its size and active
    share."""
    from backend_service.helpers.moe_offload import (
        ESTIMATE_OVERHEAD_GB,
        RAM_SHARE,
        auto_cpu_layers,
        estimate_split,
        is_moe,
        split,
    )

    if layout is None and str(variant.get("format") or "").upper() != "GGUF" and not variant.get("ggufFile"):
        return None  # only the llama.cpp engine offloads experts
    budget = hardware.usable_gb * TIGHT_MAX_SHARE
    weights = _chat_weights_gb(variant)
    if weights is None:
        return None
    ctx = _chat_context(variant, context_tokens)
    cache = _chat_cache_gb(variant, weights, arch, ctx)
    offload: dict[str, Any] | None
    if layout is not None:
        if not is_moe(layout):
            return None
        layers = auto_cpu_layers(layout, cache * 1024 ** 3, budget)
        offload = split(layout, cache * 1024 ** 3, layers) if layers else None
    else:
        if arch is not None and arch.active_fraction < 1.0:
            active = arch.active_fraction
        else:
            active = _name_active_fraction(variant)
        if active is None or active >= 1.0:
            return None
        offload = estimate_split(
            need_gb=weights + cache + ESTIMATE_OVERHEAD_GB,
            weights_gb=weights,
            active_fraction=active,
            gpu_budget_gb=budget,
            num_layers=getattr(arch, "num_layers", None),
        )
    if offload is None or hardware.total_gb <= 0 or offload["ramGb"] > hardware.total_gb * RAM_SHARE:
        return None
    layers_text = (
        f"the experts of {offload['cpuMoeLayers']} of {offload['blocks']} layers"
        if offload.get("cpuMoeLayers") and offload.get("blocks")
        else "part of the experts"
    )
    reason = (
        f"Fits with expert offload: {layers_text} stay in system RAM ({offload['ramGb']:.1f} GB) and "
        f"{offload['gpuGb']:.1f} GB goes on the GPU, with the cache at {_context_label(ctx)} context. "
        "Replies are slower than with the whole model on the GPU"
    )
    rounded = {key: (round(value, 1) if isinstance(value, float) else value) for key, value in offload.items()}
    return offload["gpuGb"], reason, rounded


def local_kv_architecture(repo: str) -> Any:
    """Attention layout of a downloaded repo from its own files, or None (never a network call)."""
    if not repo:
        return None
    try:
        from backend_service.helpers.hf_cache_paths import _hf_repo_snapshot_dir
        from backend_service.helpers.model_arch import read_kv_architecture

        snapshot = _hf_repo_snapshot_dir(repo)
        return read_kv_architecture(snapshot) if snapshot is not None else None
    except Exception:
        return None


def _name_active_fraction(variant: dict[str, Any]) -> float | None:
    """Active share of a mixture-of-experts model from its name (``...-26B-A4B-...``), or from a row's own
    ``activeParamsB`` when the name carries none."""
    params = _positive(variant.get("paramsB"))
    if not params:
        return None
    active = _positive(variant.get("activeParamsB"))
    if active:
        return max(0.02, min(1.0, active / params))
    text = f"{variant.get('name') or ''} {variant.get('repo') or ''}".lower()
    match = _ACTIVE_PARAMS_RE.search(text)
    if not match:
        return None
    return max(0.02, min(1.0, float(match.group(1)) / params))


def estimate_chat_tok_s(
    variant: dict[str, Any], *, arch: Any, bandwidth_gbps: float, cuda: bool = False, layout: Any = None,
) -> float | None:
    """Decode speed from memory bandwidth, the same estimate the launch preview shows.

    ``cuda`` (a discrete NVIDIA card) uses the per-layer overhead measured there and, with a ``layout``, only the
    bytes llama.cpp puts on the card."""
    from backend_service.helpers.cache import estimate_decode_tok_s

    weights = _chat_weights_gb(variant)
    if weights is None:
        return None
    if cuda and layout is not None and layout.gpu_bytes > 0:
        weights = layout.gpu_bytes / 1e9
    if arch is not None and arch.active_fraction < 1.0:
        active = arch.active_fraction
    else:
        active = _name_active_fraction(variant) or 1.0
    kv_read = _chat_cache_gb(variant, weights, arch, _SPEED_KV_TOKENS) * 1024 ** 3
    return estimate_decode_tok_s(
        weights_gb=weights,
        active_fraction=active,
        kv_bytes_per_token_read=kv_read,
        bandwidth_gbps=bandwidth_gbps,
        cuda_layers=((arch.num_layers if arch is not None else 32) if cuda else None),
    )


# ---------------------------------------------------------------------------
# image and video
# ---------------------------------------------------------------------------

def _media_footprint(variant: dict[str, Any], hardware: HardwareClass) -> tuple[float, str, str] | None:
    """``(GB, reason, basis)`` for an image or video variant, or None without any size information."""
    variant_id = str(variant.get("id") or "")
    if hardware.kind == "apple" and variant.get("warmFootprintMpsGb"):
        from backend_service.image_runtime.mflux_engine import warm_footprint_gb

        warm = warm_footprint_gb(variant)
        if warm:
            return warm, f"Peak memory {warm:.1f} GB (measured, with the model kept loaded between pictures)", "measured"
    keys = _MEDIA_FOOTPRINT_KEYS.get(hardware.kind, _MEDIA_FOOTPRINT_KEYS["cpu"])
    if hardware.kind == "cpu" and variant.get("engine") == "sdcpp":
        keys += ("runtimeFootprintCudaGb",)  # the same program and files on a PC with another card (D0297)
    for key in keys:
        value = _positive(variant.get(key))
        if value is None:
            continue
        measured = hardware.kind == "apple" and (
            MEASURED_FOOTPRINTS.get(variant_id) == key or variant.get("footprintBasis") == "measured"
        )
        if measured:
            return value, f"Peak memory {value:.1f} GB (measured)", "measured"
        if hardware.kind == "cuda" and variant.get("footprintBasis") == "measured" and variant.get("footprintMeasuredOn") == "cuda":
            return value, f"Peak memory {value:.1f} GB (measured)", "measured"
        return value, f"Peak memory about {value:.1f} GB (catalog estimate)", "estimated"
    size = _positive(variant.get("sizeGb"))
    if size is None:
        return None
    factor = CPU_MEDIA_SIZE_FACTOR if hardware.kind == "cpu" and variant.get("engine") != "sdcpp" else MEDIA_SIZE_FACTOR
    return (
        size * factor,
        f"Estimated from the {size:.1f} GB download (x{factor:g} for the pipeline)",
        "estimated",
    )


def media_need_gb(variant: dict[str, Any], hardware: HardwareClass) -> float | None:
    """The memory a picture or clip model takes on this kind of computer, or None without a figure or a size."""
    footprint = _media_footprint(variant, hardware)
    return footprint[0] if footprint else None


def _cuda_offload_need(variant: dict[str, Any], kind: str, need_gb: float) -> float | None:
    """GPU memory of a diffusers pipeline that the runtime places with model CPU offload on a discrete card, or
    None when it does not. The video runtime offloads any pipeline too big for the card's free memory; the image
    runtime does it for the FLUX family (``CUDA_OFFLOAD_SHARE``). An image row with its own figure
    for a card (``runtimeFootprintCudaGb``) already counts it."""
    if kind == "image" and _positive(variant.get("runtimeFootprintCudaGb")):
        return None
    engine = str(variant.get("engine") or "").strip().lower()
    runtime = str(variant.get("runtime") or "").strip().lower()
    if engine not in {"", "diffusers"} or "diffusers" not in runtime or variant.get("ggufFile"):
        return None
    if kind == "image" and "flux" not in str(variant.get("repo") or "").lower():
        from backend_service.image_runtime.transformer_loaders import CUDA_OFFLOAD_REPOS

        if str(variant.get("repo") or "") not in CUDA_OFFLOAD_REPOS:
            return None
    return need_gb * CUDA_OFFLOAD_SHARE[kind] if kind in CUDA_OFFLOAD_SHARE else None


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------

def _unknown(hardware: HardwareClass, reason: str) -> dict[str, Any]:
    return {
        "status": "unknown",
        "needGb": None,
        "usableGb": round(hardware.usable_gb, 1),
        "headroomPct": None,
        "reason": reason,
        "basis": "estimated",
    }


def variant_fit(
    variant: dict[str, Any],
    kind: str,
    hardware: HardwareClass,
    *,
    arch: Any = None,
    explicit_memory_gb: float | None = None,
    context_tokens: int = DEFAULT_CHAT_CONTEXT_TOKENS,
    layout: Any = None,
) -> dict[str, Any]:
    """The ``fit`` dict for one catalog variant (``kind`` is ``chat``, ``image``, ``video`` or ``music``).

    ``arch`` is the model's attention layout when known (chat only); ``explicit_memory_gb`` is a chat
    row's own memory figure, which replaces the weights-plus-runtime part. Music is judged on the
    catalog's generation peak and the row's ``platforms`` and ``minMemoryGb``.
    """
    if kind == "music":
        from backend_service.helpers.music_fit import music_fit

        return music_fit(variant, hardware)
    gap = _platform_gap_reason(platform_gate(variant, kind), hardware)
    if gap:
        return _unknown(hardware, gap)
    if variant.get("accessBlockedReason"):  # a gated row nobody can download yet is never recommended
        blocked = _unknown(hardware, str(variant["accessBlockedReason"]))
        # What the machine itself says, for the model advice: its pick must not move with a saved token or with
        # whether Hugging Face answered in time (the advice names the terms to accept instead).
        machine = variant_fit(
            {**variant, "accessBlockedReason": None}, kind, hardware,
            arch=arch, explicit_memory_gb=explicit_memory_gb, context_tokens=context_tokens, layout=layout,
        )
        blocked["machineStatus"] = machine["status"]
        if machine.get("slow"):
            blocked["slow"] = True
        return blocked
    usable = hardware.usable_gb
    if usable <= 0:
        return _unknown(hardware, "This machine's usable memory could not be read.")

    if kind == "chat":
        numbers = _chat_fit_numbers(
            variant, arch, explicit_memory_gb, context_tokens,
            layout=layout if hardware.kind == "cuda" and not hardware.unified else None,
        )
        if numbers is None:
            return _unknown(hardware, "No size information for this model.")
        need, reason = numbers
        basis = "estimated"
        measured = _positive(variant.get("measuredGpuGb"))
        if (
            measured is not None and layout is None and hardware.kind == "cuda" and not hardware.unified
            and context_tokens == DEFAULT_CHAT_CONTEXT_TOKENS
        ):
            # A row that was run on a discrete NVIDIA card carries the GPU memory it took there. Before the
            # file is downloaded (no layout to read) the generic weights + 10 % + cache estimate called two
            # rows named "24 GB card" "won't fit" on a 24 GB card they were measured on (FU-451).
            need, basis = measured, "measured"
            reason = f"{measured:.1f} GB of GPU memory at {_context_label(context_tokens)} context"
    else:
        footprint = _media_footprint(variant, hardware)
        if footprint is None:
            return _unknown(hardware, "No size information for this model.")
        need, reason, basis = footprint

    status = classify_share(need, usable)
    if kind != "chat" and status != "fits" and basis != "measured" and hardware.kind == "cuda" and not hardware.unified:
        offloaded = _cuda_offload_need(variant, kind, need)
        if offloaded is not None and classify_share(offloaded, usable) != "wont-fit":
            need, status = offloaded, classify_share(offloaded, usable)
            reason = (
                f"About {offloaded:.1f} GB on the GPU with model offload: the whole pipeline waits in system RAM "
                "and its parts take turns on the card (estimate)"
            )
    if status == "wont-fit" and basis == "measured" and need <= usable:
        # A peak that was measured on this kind of machine did run, so it cannot be "won't fit";
        # it is as tight as it gets (Qwen-Image-2.1 peaks at 46-50 GB of 51.8).
        status = "tight"
    slow = False
    if kind != "chat" and _without_card(hardware):
        most = media_usable_gb(hardware)
        if status == "wont-fit" and usable < most and need <= most + _SHARE_EPSILON:
            status = "tight"
        usable, slow = most, status == "tight"
        if status != "wont-fit":
            reason += ". Works without a graphics card, but slowly"
    offload: dict[str, Any] | None = None
    if kind == "chat" and status == "wont-fit" and hardware.kind == "cuda" and not hardware.unified:
        # A mixture of experts runs with some experts in system RAM (FU-550): "tight", never recommended over a
        # row that fits the card, and the badge says it fits with offload.
        moe = _expert_offload_fit(variant, arch, layout, context_tokens, hardware)
        if moe is not None:
            need, reason, offload = moe
            status = "tight"
    if status != "fits" and hardware.kind == "cuda" and offload is None:
        reason += " (GPU memory only; offloading to system RAM would run far slower)"
    result = {
        "status": status,
        "needGb": round(need, 1),
        "usableGb": round(usable, 1),
        "headroomPct": round((usable - need) / usable * 100),
        "reason": reason,
        "basis": basis,
    }
    if offload is not None:
        result["offload"] = offload
    if kind != "chat" and need > hardware.total_gb and (hardware.kind != "cuda" or hardware.unified):
        result["overTotal"] = True  # more than all the memory there is: the check before a run never lets it start
    if slow:
        result["slow"] = True  # it runs on the processor, in most of the memory: the advice says so
    if kind != "chat" and _without_card(hardware):
        result["onProcessor"] = True  # no time is known for such a computer: the Studios say that it will be slow
    return result


def best_fit_variant_id(
    variants: list[dict[str, Any]],
    kind: str,
    *,
    speed_for: Callable[[dict[str, Any]], float | None] | None = None,
) -> str | None:
    """Id of the variant to recommend, or None when none ``fits``.

    Newest ``releaseDate`` among the variants that fit. Ties: for chat the larger model (``paramsB``;
    a family that lists several sizes released together should recommend the most capable one that
    fits comfortably, not the smallest), then the faster, then the smaller; for image and video the
    shorter ``estimatedGenerationSeconds``, then the smaller, then the id.
    """
    from backend_service.helpers.engine_presence import cannot_be_installed

    # A territory-limited row (D-76) is never recommended, even after the user confirmed it, nor one whose engine is
    # missing and cannot be installed from the app (M1).
    fitting = [v for v in variants if (v.get("fit") or {}).get("status") == "fits" and not v.get("territoryGate")
               and not cannot_be_installed(v)]
    if not fitting:
        return None
    # A row that must be converted from full-precision weights first is a fallback: the
    # recommendation goes to a row that runs as downloaded when one fits.
    direct = [v for v in fitting if v.get("launchMode") != "convert"]
    if direct:
        fitting = direct
    newest = max(_release_key(v) for v in fitting)
    tied = [v for v in fitting if _release_key(v) == newest]
    if len(tied) == 1:
        return str(tied[0].get("id"))

    def speed_rank(variant: dict[str, Any]) -> float:
        if kind == "chat":
            try:
                speed = speed_for(variant) if speed_for is not None else None
            except Exception:
                speed = None
            return -speed if speed else math.inf
        seconds = _positive(variant.get("estimatedGenerationSeconds"))
        return seconds if seconds is not None else math.inf

    def capability_rank(variant: dict[str, Any]) -> float:
        if kind != "chat":
            return 0.0
        return -(_positive(variant.get("paramsB")) or 0.0)

    def order(variant: dict[str, Any]) -> tuple[float, float, float, float, str]:
        return (
            capability_rank(variant),
            speed_rank(variant),
            variant["fit"].get("needGb") or math.inf,
            _positive(variant.get("sizeGb")) or math.inf,
            str(variant.get("id")),
        )

    return str(min(tied, key=order).get("id"))


def annotate_fit(
    families: list[dict[str, Any]],
    kind: str,
    hardware: HardwareClass | None = None,
) -> list[dict[str, Any]]:
    """Attach ``fit`` to every image or video variant and ``bestFitVariantId`` to every family.

    Mutates the dicts it is given (the payload builders create them per request) and returns the
    list. Never raises: a failure leaves the payload as it was and is logged.
    """
    try:
        hw = hardware or host_hardware_class()
        for family in families:
            for variant in family.get("variants") or []:
                variant["fit"] = variant_fit(variant, kind, hw)
            family["bestFitVariantId"] = best_fit_variant_id(family.get("variants") or [], kind)
    except Exception:
        logger.warning("Could not compute model fit for the %s catalog", kind, exc_info=True)
    return families


def annotate_variants(
    variants: list[dict[str, Any]],
    kind: str,
    hardware: HardwareClass | None = None,
) -> list[dict[str, Any]]:
    """Attach ``fit`` to a flat list of variants (the "latest" rows, which have no family)."""
    try:
        hw = hardware or host_hardware_class()
        for variant in variants:
            variant["fit"] = variant_fit(variant, kind, hw)
    except Exception:
        logger.warning("Could not compute model fit for the %s list", kind, exc_info=True)
    return variants


def annotate_chat_families(
    families: list[dict[str, Any]],
    hardware: HardwareClass,
    *,
    explicit_memory: dict[str, float] | None = None,
    arch_for: Callable[[str], Any] | None = None,
    measured_speed_for: Callable[[dict[str, Any]], float | None] | None = None,
) -> list[dict[str, Any]]:
    """Attach ``fit`` / ``bestFitVariantId`` to the chat catalog.

    ``explicit_memory`` maps variant id to a row's own ``estimatedMemoryGb``; ``arch_for`` maps a repo
    to its attention layout (default: the downloaded files, never the network); ``measured_speed_for``
    returns this machine's median tok/s for a variant, used to break ties before the bandwidth estimate.
    """
    lookup = arch_for if arch_for is not None else local_kv_architecture
    explicit = explicit_memory or {}
    try:
        bandwidth: list[float] = []

        def bandwidth_gbps() -> float:
            if not bandwidth:
                from backend_service.helpers.bandwidth import memory_bandwidth

                bandwidth.append(memory_bandwidth()[0])
            return bandwidth[0]

        for family in families:
            archs: dict[str, Any] = {}
            layouts: dict[str, Any] = {}
            variants = family.get("variants") or []
            for variant in variants:
                variant_id = str(variant.get("id") or "")
                runnable = _platform_gap_reason(platform_gate(variant, "chat"), hardware) is None
                arch = None
                if runnable:
                    try:
                        arch = lookup(str(variant.get("repo") or ""))
                    except Exception:
                        arch = None
                archs[variant_id] = arch
                layout = None
                if runnable and hardware.kind == "cuda" and not hardware.unified and arch is not None:
                    from backend_service.helpers.chat_memory import local_variant_layout

                    layout = local_variant_layout(str(variant.get("repo") or ""), variant.get("ggufFile"))
                layouts[variant_id] = layout
                variant["fit"] = variant_fit(
                    variant, "chat", hardware, arch=arch, explicit_memory_gb=explicit.get(variant_id), layout=layout,
                )

            def speed_for(
                variant: dict[str, Any], _archs: dict[str, Any] = archs, _layouts: dict[str, Any] = layouts,
            ) -> float | None:
                if measured_speed_for is not None:
                    try:
                        measured = measured_speed_for(variant)
                    except Exception:
                        measured = None
                    if measured:
                        return measured
                variant_id = str(variant.get("id") or "")
                return estimate_chat_tok_s(
                    variant, arch=_archs.get(variant_id), bandwidth_gbps=bandwidth_gbps(),
                    cuda=hardware.kind == "cuda" and not hardware.unified, layout=_layouts.get(variant_id),
                )

            family["bestFitVariantId"] = best_fit_variant_id(variants, "chat", speed_for=speed_for)
    except Exception:
        logger.warning("Could not compute model fit for the chat catalog", exc_info=True)
    return families
