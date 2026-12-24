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
  Mac, ``runtimeFootprintCpuGb`` without a graphics card, else ``runtimeFootprintGb``, everything in one memory),
  falling back to the download size x 1.3. On an NVIDIA card it follows where the app puts the model there (whole, or
  its parts in turn: ``_card_footprint``), and the system memory has to hold the weights on their way as well
  (``run_need_gb``, the figure the check before a run asks for). Without a graphics card such a model stays ``tight``
  up to ``media_usable_gb``, with ``slow`` set.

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
from backend_service.helpers.said import beside, said

logger = logging.getLogger(__name__)

# Share of usable memory: at or below FITS_MAX_SHARE the model fits with room to spare, at or
# below TIGHT_MAX_SHARE it runs but leaves little for the rest of the machine.
FITS_MAX_SHARE = 0.70
TIGHT_MAX_SHARE = 0.92
_SHARE_EPSILON = 1e-9

# Pictures and clips on a computer without a graphics card (D0305): quality first, people may wait. A model that takes more
# than the shares above is ``tight``, not left out, up to all of the memory but the larger of these (never more than half of
# it), which the system and the app keep. Beside an NVIDIA card the same is left when a model passes through the system
# memory.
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
# Share of a picture pipeline's full footprint that is on a discrete card at once under model CPU offload (one part and
# room to work), for a row without a figure of its own: FLUX.2 Klein 4B took 9.1 of 20.8 GB on an RTX 4090 (0.44).
CUDA_OFFLOAD_SHARE = 0.55
# System memory a model takes on its way to an NVIDIA card, against its download, for a row that does not say it
# (``loadMemoryGb``): the weights, and the part that is being moved.
CUDA_LOAD_FACTOR = 1.1
CARD_DESKTOP_GB = 1.0  # what an idle desktop takes of a graphics card, up to
_GIB = 1024 ** 3

# Footprints that came from a run on an M4 Max (the catalog comments say "measured"): variant id ->
# the footprint key the figure sits under. Rows whose number was copied from a sibling or scaled
# from another row are left out on purpose.
MEASURED_FOOTPRINTS: dict[str, str] = {
    "Qwen/Qwen-Image-2.1-mflux": "runtimeFootprintMpsGb",     # 46-50 GB peak at 1024 px / 40 steps (28.7-29.9 was an early undercount)
    "speridlabs/iris-3b-mflux": "runtimeFootprintMpsGb",      # the peak a run reported
    "black-forest-labs/flux-3-image-klein-mflux": "runtimeFootprintMpsGb",
    "leejet/flux-3-image-klein-GGUF-q4k": "runtimeFootprintMpsGb",  # the engine's own sums at 1024 px
    "prince-canuma/LTX-2.3-distilled": "runtimeFootprintGb",  # 37.2 GB mlx-video peak, 40.0 GB process
    "dgrauet/ltx-2.3-mlx-q4": "runtimeFootprintGb",           # 15-18 GB sampled, 4-10 s clips
    "Qwen/Qwen-Image-2.1-Turbo-mflux": "runtimeFootprintMpsGb",  # 46-50 GB peak, 1024 px / 8 steps
}

_MEDIA_FOOTPRINT_KEYS: dict[str, tuple[str, ...]] = {
    "apple": ("runtimeFootprintMpsGb", "runtimeFootprintGb"),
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

# Every sentence of a verdict, for every kind of model (``helpers.said``; the page's are in library.json, ``fitText``).
SENTENCES = {
    "needsApple": "Needs Apple Silicon (MLX); this machine cannot run it.",
    "needsNvidiaMac": "Needs an NVIDIA GPU (CUDA); this Mac has none.",
    "needsNvidia": "Needs an NVIDIA GPU (CUDA); no NVIDIA GPU was found here.",
    "gated": "{repo} is gated on Hugging Face. Accept its licence on the model page, then add a Hugging Face token "
             "with read access in Settings. The weights are not on this computer yet.",
    "memoryNotRead": "This machine's usable memory could not be read.",
    "noSize": "No size information for this model.",
    "chatCard": "On the GPU: weights {weights:.1f} GB + {cache:.1f} GB cache at {window} context + {work:.1f} GB working memory; "
                "{ram:.1f} GB of embeddings stay in system RAM",
    "chatCatalog": "Model {model:.1f} GB (catalog estimate) + {cache:.1f} GB cache at {window} context",
    "chatVllm": "vLLM reserves {pool:.1f} GB when it starts: weights {weights:.1f} GB x 1.3 plus {rest:.1f} GB for its cache pool",
    "chatWeights": "Weights {weights:.1f} GB + {runtime:.1f} GB runtime + {cache:.1f} GB cache at {window} context",
    "chatMeasured": "{gb:.1f} GB of GPU memory at {window} context",
    "chatExperts": "Fits with expert offload: the experts of {moved} of {layers} layers stay in system RAM ({ram:.1f} GB) and "
                   "{gpu:.1f} GB goes on the GPU, with the cache at {window} context. "
                   "Replies are slower than with the whole model on the GPU",
    "chatSomeExperts": "Fits with expert offload: part of the experts stay in system RAM ({ram:.1f} GB) and "
                       "{gpu:.1f} GB goes on the GPU, with the cache at {window} context. "
                       "Replies are slower than with the whole model on the GPU",
    "peakEstimated": "Peak memory about {gb:.1f} GB (catalog estimate)",
    "peakMeasured": "Peak memory {gb:.1f} GB (measured)",
    "peakKeptLoaded": "Peak memory {gb:.1f} GB (measured, with the model kept loaded between pictures)",
    "fromDownload": "Estimated from the {size:.1f} GB download (x{factor:g} for the pipeline)",
    "inParts": "About {gb:.1f} GB on the GPU with model offload: the whole pipeline waits in system RAM "
               "and its parts take turns on the card (estimate)",
    "onItsWay": "Needs about {gb:.1f} GB of system memory on its way to the graphics card",
    "withoutCard": "{reason}. Works without a graphics card, but slowly",
    "cardOnly": "{reason} (GPU memory only; offloading to system RAM would run far slower)",
    "musicNotOnApple": "This model does not run on Apple Silicon.",
    "musicNotOnNvidia": "This model does not run on an NVIDIA GPU.",
    "musicNeedsEither": "Needs Apple Silicon (MLX) or an NVIDIA GPU.",
    "musicNoMemory": "No memory figure for this model.",
    "musicNoVram": "No VRAM figure for this model on an NVIDIA GPU yet.",
    "musicMeasured": "Peak memory {gb:.1f} GB while generating",
    "musicMeasuredIdle": "Peak memory {gb:.1f} GB while generating ({idle:.1f} GB idle)",
    "musicEstimated": "Peak memory about {gb:.1f} GB while generating (catalog estimate)",
    "musicEstimatedIdle": "Peak memory about {gb:.1f} GB while generating ({idle:.1f} GB idle) (catalog estimate)",
    "musicVramMeasured": "Peak VRAM {gb:.1f} GB while generating",
    "musicVramCard": "Peak VRAM about {gb:.0f} GB on an NVIDIA GPU (model card; not measured here)",
    "musicVramSmaller": "Peak VRAM about {gb:.0f} GB on an NVIDIA GPU ({source}; not measured here)",
    "musicBiggerMac": "Needs a Mac with {gb:.0f} GB or more. {reason}",
    "musicUnloadsAll": "{reason}. Everything else is unloaded first",
    "voiceNotHere": "This model does not run on this machine.",
    "voiceNotMeasured": "Not measured yet.",
    "voicePeak": "Peak memory {gb:.1f} GB while speaking",
    "voiceProcessPeak": "Peak memory about {gb:.1f} GB while speaking (process memory, not GPU memory)",
}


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


def _kept_free_gb(hardware: HardwareClass) -> float:
    """The system memory a picture or clip run leaves to the system and the app (the reserve above)."""
    return min(max(NO_CARD_RESERVE_MIN_GB, hardware.total_gb * NO_CARD_RESERVE_SHARE), hardware.total_gb / 2)


def media_usable_gb(hardware: HardwareClass) -> float:
    """What a picture or clip model can use here: ``usable_gb``, and without a graphics card all but the reserve above."""
    if not _without_card(hardware):
        return hardware.usable_gb
    return max(hardware.usable_gb, hardware.total_gb - _kept_free_gb(hardware))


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
        return said(SENTENCES, "needsApple")
    if gate == "cuda" and hardware.kind != "cuda":
        return said(SENTENCES, "needsNvidiaMac" if hardware.kind == "apple" else "needsNvidia")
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
        return parts["needGb"], said(SENTENCES, "chatCard", weights=parts["weightsGpuGb"], cache=cache, window=label,
                                     work=parts["computeGb"], ram=parts["hostGb"])
    if explicit is not None:
        return explicit + cache, said(SENTENCES, "chatCatalog", model=explicit, cache=cache, window=label)
    runtime = weights * CHAT_RUNTIME_SHARE
    if str(variant.get("backend") or "") == "vllm":
        # vLLM takes its whole memory pool when it starts, sized from the weights, not what the reply uses (B1414).
        from backend_service.inference._vllm_server import reserved_bytes

        pool = reserved_bytes(int(weights * 1024 ** 3), int(cache * 1024 ** 3)) / 1024 ** 3
        if pool > weights + runtime + cache:
            return pool, said(SENTENCES, "chatVllm", pool=pool, weights=weights, rest=pool - weights * 1.3)
    return (
        weights + runtime + cache,
        said(SENTENCES, "chatWeights", weights=weights, runtime=runtime, cache=cache, window=label),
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
    known = offload.get("cpuMoeLayers") and offload.get("blocks")
    reason = said(SENTENCES, "chatExperts" if known else "chatSomeExperts", moved=offload.get("cpuMoeLayers"),
                  layers=offload.get("blocks"), ram=offload["ramGb"], gpu=offload["gpuGb"], window=_context_label(ctx))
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

def _in_parts(variant: dict[str, Any], vram_gb: float) -> bool | None:
    """Whether the app moves this model's parts onto a card of this size in turn, the rest waiting in system memory, or
    None for a model it always puts there the same way. Asked of the runtimes' own placement rules, so a figure is about
    what will really be on the card."""
    engine = str(variant.get("engine") or "").strip().lower()
    repo = str(variant.get("repo") or "")
    if engine not in {"", "diffusers"}:
        return None
    from backend_service.image_runtime import flux3_modular, moss_image
    from backend_service.image_runtime.transformer_loaders import offloads_on_cuda, should_use_model_cpu_offload
    from backend_service.video_runtime import defaults

    if flux3_modular.is_flux3_modular_repo(repo):
        return not flux3_modular.holds_everything(vram_gb, flux3_modular.WEIGHTS_GB)
    if moss_image.is_moss_repo(repo):
        return vram_gb < moss_image.FULL_BF16_GB
    if offloads_on_cuda(repo):
        return should_use_model_cpu_offload(repo, "cuda", vram_gb, _positive(variant.get("fullGpuFootprintGb")))
    if defaults.always_offloads(repo):
        return True
    parts = defaults.video_parts_gb(repo, variant.get("ggufFile"))
    if parts is None:
        return None
    on_load = variant.get("loadQuantization") == "nf4"
    weights = defaults._estimate_model_footprint_gb(repo, "bfloat16", variant.get("ggufFile"), nf4_on_load=on_load)
    largest = max(parts) * (0.3 if on_load else 1.0)  # 4 bits of 16, and what stays as it is
    return defaults._prefers_model_cpu_offload("cuda", vram_gb * _GIB / 1e9, weights, largest)


def _card_footprint(variant: dict[str, Any], hardware: HardwareClass) -> tuple[float, str, str] | None:
    """``(GB, reason, basis)`` on an NVIDIA card. ``fullGpuFootprintGb`` or ``runtimeFootprintGb`` is the whole model in one
    memory; ``runtimeFootprintCudaGb`` what a card takes when the parts have their turn there (or, for a model that is
    always put there the same way, what it takes on a card)."""
    own = _positive(variant.get("runtimeFootprintCudaGb"))
    size = _positive(variant.get("sizeGb"))
    whole = _positive(variant.get("fullGpuFootprintGb")) or _positive(variant.get("runtimeFootprintGb"))
    if hardware.unified:
        # One memory for the card and the system: the whole model, and never less than its load takes.
        value = max(whole or own or (size or 0.0) * MEDIA_SIZE_FACTOR, _load_gb(variant, None) or 0.0)
        return (value, said(SENTENCES, "peakEstimated", gb=value), "estimated") if value else None
    in_parts = _in_parts(variant, hardware.usable_gb)
    four_bit = _positive(variant.get("nf4EncoderFootprintGb"))
    if four_bit is not None:
        from backend_service.video_runtime.ltx25_loader import text_encoder_precision

        # The loader looks at the free memory of the card.
        whole = four_bit if text_encoder_precision(hardware.usable_gb - CARD_DESKTOP_GB) == "nf4" else whole
    sdcpp = variant.get("engine") == "sdcpp"
    measured = variant.get("footprintBasis") == "measured" and variant.get("footprintMeasuredOn") == "cuda"
    if own is not None and (in_parts is not False or whole is None):
        value = own
    elif in_parts and (whole or size):
        value, measured = (whole or size * MEDIA_SIZE_FACTOR) * CUDA_OFFLOAD_SHARE, False
    elif whole is not None:
        value, measured = whole, measured and sdcpp
    elif size is not None:
        value = size * MEDIA_SIZE_FACTOR
        return value, said(SENTENCES, "fromDownload", size=size, factor=MEDIA_SIZE_FACTOR), "estimated"
    else:
        return None
    if measured:
        return value, said(SENTENCES, "peakMeasured", gb=value), "measured"
    if in_parts:
        return value, said(SENTENCES, "inParts", gb=value), "estimated"
    return value, said(SENTENCES, "peakEstimated", gb=value), "estimated"


def _media_footprint(variant: dict[str, Any], hardware: HardwareClass) -> tuple[float, str, str] | None:
    """``(GB, reason, basis)`` for an image or video variant, or None without any size information."""
    variant_id = str(variant.get("id") or "")
    if hardware.kind == "cuda":
        return _card_footprint(variant, hardware)
    if hardware.kind == "apple" and variant.get("warmFootprintMpsGb"):
        from backend_service.image_runtime.mflux_engine import warm_footprint_gb

        warm = warm_footprint_gb(variant)
        if warm:
            return warm, said(SENTENCES, "peakKeptLoaded", gb=warm), "measured"
    for key in _MEDIA_FOOTPRINT_KEYS.get(hardware.kind, _MEDIA_FOOTPRINT_KEYS["cpu"]):
        value = _positive(variant.get(key))
        if value is None:
            continue
        measured = hardware.kind == "apple" and (
            MEASURED_FOOTPRINTS.get(variant_id) == key
            or (variant.get("footprintBasis") == "measured" and variant.get("footprintMeasuredOn") != "cuda")
        )
        if measured:
            return value, said(SENTENCES, "peakMeasured", gb=value), "measured"
        return value, said(SENTENCES, "peakEstimated", gb=value), "estimated"
    size = _positive(variant.get("sizeGb"))
    if size is None:
        return None
    factor = CPU_MEDIA_SIZE_FACTOR if hardware.kind == "cpu" and variant.get("engine") != "sdcpp" else MEDIA_SIZE_FACTOR
    return (
        size * factor,
        said(SENTENCES, "fromDownload", size=size, factor=factor),
        "estimated",
    )


def media_need_gb(variant: dict[str, Any], hardware: HardwareClass) -> float | None:
    """The memory a picture or clip model takes on this kind of computer, or None without a figure or a size."""
    footprint = _media_footprint(variant, hardware)
    return footprint[0] if footprint else None


def _load_gb(variant: dict[str, Any], vram_gb: float | None) -> float | None:
    """System memory a picture or clip model takes on its way to an NVIDIA card of this size, where its parts also wait for
    their turn: what the row says (``loadMemoryInPartsGb`` where a part is made 4-bit when they take turns), else a little
    more than its download."""
    size = _positive(variant.get("sizeGb"))
    smaller = _positive(variant.get("loadMemoryInPartsGb"))
    if smaller is not None and vram_gb is not None and _in_parts(variant, vram_gb):
        return smaller
    return _positive(variant.get("loadMemoryGb")) or (size * CUDA_LOAD_FACTOR if size else None)


def run_need_gb(variant: dict[str, Any], hardware: HardwareClass) -> float | None:
    """The free system memory the check before a run asks for, for this model at its own size (``memory_gate``). It is the
    figure of the fit, except beside an NVIDIA card with memory of its own: there the fit's figure is the card's, and
    ``variant_fit`` judges this one as well. One rule for both, so a model that is offered is never refused by its run."""
    if hardware.kind == "cuda" and not hardware.unified:
        return _load_gb(variant, hardware.usable_gb)
    return media_need_gb(variant, hardware)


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
        **beside(reason),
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
        blocked = _unknown(hardware, variant["accessBlockedReason"])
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
        return _unknown(hardware, said(SENTENCES, "memoryNotRead"))

    if kind == "chat":
        numbers = _chat_fit_numbers(
            variant, arch, explicit_memory_gb, context_tokens,
            layout=layout if hardware.kind == "cuda" and not hardware.unified else None,
        )
        if numbers is None:
            return _unknown(hardware, said(SENTENCES, "noSize"))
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
            reason = said(SENTENCES, "chatMeasured", gb=measured, window=_context_label(context_tokens))
    else:
        footprint = _media_footprint(variant, hardware)
        if footprint is None:
            return _unknown(hardware, said(SENTENCES, "noSize"))
        need, reason, basis = footprint

    status = classify_share(need, usable)
    desktop_gb = CARD_DESKTOP_GB if hardware.kind == "cuda" and not hardware.unified else 0.0
    if status == "wont-fit" and basis == "measured" and need <= usable - desktop_gb:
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
            reason = said(SENTENCES, "withoutCard", reason=reason)
    loading: float | None = None
    if kind != "chat" and hardware.kind == "cuda" and not hardware.unified and hardware.total_gb > 0:
        load, room = _load_gb(variant, hardware.usable_gb), hardware.total_gb - _kept_free_gb(hardware)
        if load is not None and (load > hardware.total_gb or (load > room + _SHARE_EPSILON and status != "wont-fit")):
            # The card would do, the system memory does not: the check before the run counts that one.
            loading, usable, status, basis = load, room, "wont-fit", "estimated"
            need, reason = load, said(SENTENCES, "onItsWay", gb=load)
    offload: dict[str, Any] | None = None
    if kind == "chat" and status == "wont-fit" and hardware.kind == "cuda" and not hardware.unified:
        # A mixture of experts runs with some experts in system RAM (FU-550): "tight", never recommended over a
        # row that fits the card, and the badge says it fits with offload.
        moe = _expert_offload_fit(variant, arch, layout, context_tokens, hardware)
        if moe is not None:
            need, reason, offload = moe
            status = "tight"
    in_parts = kind != "chat" and hardware.kind == "cuda" and not hardware.unified and _in_parts(variant, hardware.usable_gb)
    if status != "fits" and hardware.kind == "cuda" and offload is None and loading is None and not in_parts:
        reason = said(SENTENCES, "cardOnly", reason=reason)
    result = {
        "status": status,
        "needGb": round(need, 1),
        "usableGb": round(usable, 1),
        "headroomPct": round((usable - need) / usable * 100),
        "reason": reason,
        **beside(reason),
        "basis": basis,
    }
    if offload is not None:
        result["offload"] = offload
    if in_parts:
        result["inParts"] = True  # the parts take turns on the card: a larger clip adds less there
    if loading is not None:
        result["systemMemory"] = True  # the figures are the system's memory, not the card's
    if kind != "chat" and need > hardware.total_gb and (hardware.kind != "cuda" or hardware.unified or loading is not None):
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
