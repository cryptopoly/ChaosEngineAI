/**
 * Accelerator registry (FU-056 Phase 2).
 *
 * Source of truth for the accelerators the in-app install
 * UX surfaces. Each entry pairs a stable ``id`` with the metadata that
 * downstream components need to render a "Recommended" badge, an
 * Install button, an "Installed ✓" pill, or a Boost Pack row:
 *
 *   - ``pipPackage`` — argument to ``POST /api/setup/install-package``.
 *     Must match a key in the backend's ``_INSTALLABLE_PIP_PACKAGES``
 *     allow-list ([backend_service/routes/setup/__init__.py]) — or in
 *     ``_MANUAL_INSTALL_MESSAGES`` for packages with no usable PyPI
 *     release (nunchaku, sageattention; ``manualSetup``), where the endpoint
 *     answers 400 with build/wheel instructions.
 *   - ``capabilityField`` / ``versionField`` — the ``NativeBackendStatus``
 *     keys to read for installed state + display version. Wired in
 *     FU-056 Phase 1 on the backend.
 *   - ``speedupClaim`` / ``appliesTo`` — copy for the "🚀 Nunchaku +3×
 *     available" pill. Marketing-honest: never claim more than the
 *     model card / upstream benchmark reports for the *typical* case
 *     a user will hit.
 *   - ``sizeOnDiskLabel`` — rough human-readable on-disk footprint
 *     (compressed download + extracted wheel). Sourced from the
 *     FOLLOW_UPS.md FU rows that registered each package.
 *   - ``installMode`` — ``"sync"`` for ~5 min installs that we can hold
 *     a single HTTP call open for; ``"async"`` for the >5 min builds
 *     (triattention compiles flash-attn from source; vLLM with its CUDA
 *     torch is ~9 GB) that need the background-job + poll-status shape.
 *   - ``platformGate`` — when set, the affordance hides on platforms
 *     where the accelerator can't run at all (e.g. dflash-mlx on
 *     Windows, vLLM native on macOS). Diagnostic surfaces that show
 *     "everything" can override this to render a disabled row with
 *     an explanation.
 *   - ``windowsUnsupported`` — the package cannot install or run on
 *     native Windows (the backend's ``_WINDOWS_UNSUPPORTED``) and the app
 *     has no other Windows lane for it, so its row hides there (D0160).
 *
 * kvpress (FU-027) has no row: the backend can install it, but nothing
 * in the app uses it yet (D0160).
 *
 * Adding an accelerator is one entry here + one Phase 1 capability
 * flag + one row in ``_INSTALLABLE_PIP_PACKAGES``. No component edit.
 */

import type { NativeBackendStatus } from "../types/server";
import type { SystemStats } from "../types/system";
import { isVariantCompatibleWithHost } from "../utils/platform";

export type AcceleratorId =
  | "nunchaku"
  | "sageattention"
  | "dflash-mlx"
  | "dflash-cuda"
  | "triattention";

export type PlatformGate = "cuda" | "apple-silicon" | "any";

export interface AcceleratorMeta {
  id: AcceleratorId;
  /** Human-readable label shown in cards + Boost Pack rows. */
  label: string;
  /** Short noun phrase suitable for a pill: "4-bit FLUX/SD3" not "Adds 4-bit support". */
  shortLabel: string;
  /** Pip name as it appears in ``_INSTALLABLE_PIP_PACKAGES``. */
  pipPackage: string;
  /** Capability flag on ``NativeBackendStatus`` (FU-056 Phase 1). */
  capabilityField: keyof NativeBackendStatus;
  /** Version string field (may be ``null`` when installed without a __version__). */
  versionField: keyof NativeBackendStatus;
  /** One-line copy explaining the speedup. Used in the "🚀 X available" pill. */
  speedupClaim: string;
  /** Models / pipelines this accelerator applies to. Free-text — humans read this. */
  appliesTo: string;
  /** Rough on-disk footprint label, e.g. "~50 MB". */
  sizeOnDiskLabel: string;
  /** ``sync`` = one HTTP call held open; ``async`` = background job + status poll. */
  installMode: "sync" | "async";
  /** No PyPI release the app can install: it takes a build or a hand-picked wheel, so no Install button is
   * offered and the Studios leave the card out until it is there. */
  manualSetup?: boolean;
  /** Platforms where this can actually run. Affordances hide on the wrong platform. */
  platformGate: PlatformGate;
  /** Cannot install or run on native Windows and has no WSL lane in the app: hidden on Windows. */
  windowsUnsupported?: boolean;
  /** FU row in FOLLOW_UPS.md that registered or owns this accelerator. For provenance. */
  followUp: string;
  /** Optional doc link slug under ``docs/features/`` for a "Learn more" affordance. */
  docsSlug?: string;
}

export const ACCELERATOR_CATALOG: ReadonlyArray<AcceleratorMeta> = [
  {
    id: "nunchaku",
    label: "Nunchaku",
    shortLabel: "SVDQuant 4-bit",
    pipPackage: "nunchaku",
    capabilityField: "nunchakuAvailable",
    versionField: "nunchakuVersion",
    speedupClaim: "≈3× faster FLUX/SD3.5/Qwen-Image on CUDA",
    appliesTo: "FLUX.1, SD3.5, Qwen-Image, SANA, PixArt-Σ",
    sizeOnDiskLabel: "~50 MB",
    installMode: "sync",
    manualSetup: true,
    platformGate: "cuda",
    followUp: "FU-023",
  },
  {
    id: "sageattention",
    label: "SageAttention",
    shortLabel: "Fast attention DiT",
    pipPackage: "sageattention",
    capabilityField: "sageattentionAvailable",
    versionField: "sageattentionVersion",
    speedupClaim: "Stacks with FBCache for ~1.4× extra on DiT pipelines",
    appliesTo: "Any CUDA DiT image / video pipeline",
    sizeOnDiskLabel: "~30 MB",
    installMode: "sync",
    manualSetup: true,
    platformGate: "cuda",
    followUp: "FU-016",
  },
  {
    id: "dflash-mlx",
    label: "DFlash (MLX)",
    shortLabel: "Speculative decoding",
    pipPackage: "dflash-mlx",
    capabilityField: "dflashMlxAvailable",
    versionField: "dflashMlxVersion",
    speedupClaim: "≈1.5-2× tokens/sec on Qwen3.x and DeepSeek chat models",
    appliesTo: "Apple Silicon — any LLM with a registered draft model",
    sizeOnDiskLabel: "~80 MB",
    installMode: "sync",
    platformGate: "apple-silicon",
    followUp: "FU-031",
    docsSlug: "dflash",
  },
  {
    id: "dflash-cuda",
    label: "DFlash (CUDA)",
    shortLabel: "Speculative decoding",
    // FU-091: DFlash on CUDA is built into vLLM >=0.28 — the install
    // button upgrades vLLM. The PyPI ``dflash`` package is not used
    // (its module name collides with our in-repo ``dflash`` registry).
    pipPackage: "vllm",
    capabilityField: "dflashCudaAvailable",
    versionField: "dflashCudaVersion",
    speedupClaim: "≈1.5-2× tokens/sec on Qwen3.x and DeepSeek chat models",
    appliesTo: "CUDA — any LLM with a registered draft model",
    // vLLM has no Windows build: on Windows it is installed into WSL2 (Boost Pack), which the bridge serves
    // DFlash from. The WSL venv measured 9.4 GB (RTX 4090, 2026-11-19: CUDA torch, flashinfer, triton).
    sizeOnDiskLabel: "~9 GB (vLLM 0.28+; in WSL2 on Windows)",
    installMode: "async",
    platformGate: "cuda",
    followUp: "FU-048",
    docsSlug: "dflash",
  },
  {
    id: "triattention",
    label: "TriAttention",
    shortLabel: "KV compressor + LongLive",
    // The full pip git+url is resolved server-side by the install-package
    // registry — the client only needs the package name as the registry
    // key. Keeps the catalog readable + avoids leaking the upstream pin
    // into the frontend bundle.
    pipPackage: "triattention",
    capabilityField: "triattentionAvailable",
    versionField: "triattentionVersion",
    // FU-171: the chat KV compression only runs on vLLM 0.18 or older (the
    // app's vLLM is newer) and needs a per-model stats file.
    speedupClaim: "Real-time long Wan video; chat KV compression only on vLLM 0.18 or older",
    appliesTo: "Wan 2.1 1.3B (LongLive), long generations with a per-model stats file",
    // Pulls vLLM (about 9 GB with CUDA torch, measured in the WSL venv) and needs triton, which has no Windows
    // build: it installs on Linux or inside WSL2, not on native Windows (see ``_WINDOWS_UNSUPPORTED``).
    sizeOnDiskLabel: "~9 GB (pulls vllm; Linux or WSL2 only)",
    installMode: "async",
    platformGate: "cuda",
    // The capability probe reads only the app's own Python, so an install inside WSL2 is not used either.
    windowsUnsupported: true,
    followUp: "FU-003 / FU-002",
  },
];

/** Lookup an entry by id. Returns ``undefined`` for unknown ids so the
 * caller can render a "missing catalog row" diagnostic rather than
 * crashing — relevant for forward-compat when a backend probe lists a
 * new accelerator the frontend doesn't know about yet. */
export function getAccelerator(id: string): AcceleratorMeta | undefined {
  return ACCELERATOR_CATALOG.find((entry) => entry.id === id);
}

/** Map a model repo to the accelerators that *apply* to it.
 *
 * Pattern-match on the repo slug. Catalog-side metadata (the FU-007
 * route — per-variant ``recommendedAccelerators: AcceleratorId[]``)
 * is the eventual home for this mapping, but Phase 3 lands the data
 * here so the surfaces can ship without a catalog migration. The
 * patterns reflect upstream model-card scope:
 *
 *   - **nunchaku** (FU-023 / nunchaku v1.2.1): FLUX.1 (dev / schnell /
 *     Tools / Kontext / Krea), SD3.5 (large / medium), Qwen-Image
 *     (+ 2512), Z-Image (+ Turbo), SANA, PixArt-Σ. NOT SDXL or SD1.5
 *     — those are UNet pipelines and nunchaku is DiT-only.
 *   - **sageattention** (FU-016): any CUDA DiT image or video
 *     pipeline. Includes everything nunchaku covers, plus video DiTs
 *     (Wan, HunyuanVideo, LTX-Video, CogVideoX, Mochi). UNet
 *     pipelines no-op.
 *   - **triattention** (FU-003 + FU-002): Wan 2.1 1.3B real-time
 *     long video via LongLive. Other Wan sizes don't carry the
 *     LongLive LoRAs yet.
 *
 * Returns the accelerator ids in display-priority order — most
 * impactful first. Empty array = no DiT accelerator applies
 * (SDXL / SD1.5 / SVD / non-diffusion repos) → render nothing.
 */
export function getApplicableAccelerators(repo: string | null | undefined): AcceleratorId[] {
  if (!repo) return [];
  const lower = repo.toLowerCase();

  // Image / video DiTs that nunchaku covers (CUDA 4-bit SVDQuant).
  // Match on case-insensitive substring of the family — works across
  // the various provider prefixes (black-forest-labs/FLUX.1-dev,
  // stabilityai/stable-diffusion-3.5-large, Qwen/Qwen-Image).
  const nunchakuFamilies = [
    "flux.1",
    "flux1",          // some HF mirror names drop the dot
    "stable-diffusion-3.5",
    "sd3.5",
    "sd35",
    "qwen-image",
    "qwen-image-2512",
    "z-image",
    "sana",
    "pixart-sigma",
    "pixart-σ",
  ];
  const matchesNunchaku = nunchakuFamilies.some((needle) => lower.includes(needle));

  // SageAttention applies to any CUDA DiT — superset of nunchaku +
  // the video DiTs.
  const videoFamilies = [
    "wan2.1",
    "wan2.2",
    "wan-2.1",
    "wan-2.2",
    "hunyuanvideo",
    "hunyuan-video",
    "ltx-video",
    "ltx-2",
    "cogvideox",
    "cogvideo",
    "mochi",
  ];
  const matchesVideo = videoFamilies.some((needle) => lower.includes(needle));
  const matchesSageAttention = matchesNunchaku || matchesVideo;

  // TriAttention specifically targets Wan 2.1 1.3B for LongLive
  // real-time long-clip mode; other Wan sizes don't carry the LongLive
  // LoRAs yet. Keep the match narrow until upstream broadens.
  const matchesTriAttention = /wan[-.]?2\.1[-_]t2v[-_]1\.3b/i.test(lower);

  const result: AcceleratorId[] = [];
  if (matchesNunchaku) result.push("nunchaku");
  if (matchesSageAttention) result.push("sageattention");
  if (matchesTriAttention) result.push("triattention");
  return result;
}


/** True when this accelerator's ``platformGate`` is satisfied by the
 * current ``NativeBackendStatus``. The caller can use this to hide
 * irrelevant cards (e.g. dflash-mlx on Windows) or to dim them with an
 * explanation tooltip. ``any`` always satisfies. */
export function isPlatformCompatible(
  meta: AcceleratorMeta,
  capabilities: Pick<NativeBackendStatus, "mlxAvailable">,
): boolean {
  switch (meta.platformGate) {
    case "any":
      return true;
    case "apple-silicon":
      // ``mlxAvailable`` is the strongest signal we have for "this is an
      // Apple Silicon box where MLX worker subprocesses can spawn".
      // ``platform.system() === "Darwin"`` would catch Intel Macs too, but
      // none of the MLX-side accelerators run on Intel anyway, so MLX
      // availability is the better gate.
      return Boolean(capabilities.mlxAvailable);
    case "cuda":
      // We don't have a single ``cudaAvailable`` capability flag today
      // (the vllm probe carries it implicitly). For Phase 2 we approximate
      // "this is a CUDA box" with "MLX is NOT available" — i.e. not an
      // Apple Silicon box. A more precise probe lands in Phase 8 alongside
      // the WSL bridge work, when we surface ``cudaAvailable`` explicitly.
      return !capabilities.mlxAvailable;
  }
}


/** True when ``meta`` can run on ``host``: its hardware gate passes and it is
 * not a row native Windows cannot run. Without ``host`` every row shows. */
export function isAcceleratorShownOnHost(
  meta: AcceleratorMeta,
  host: Pick<SystemStats, "platform" | "arch" | "gpuVramTotalGb"> | null | undefined,
): boolean {
  if (!isVariantCompatibleWithHost(meta.platformGate, host)) return false;
  return !(meta.windowsUnsupported && (host?.platform ?? "").trim().toLowerCase() === "windows");
}


/** The boosters patch a diffusers pipeline. MLX-native engines (mflux,
 * mlx-video), the stable-diffusion.cpp subprocess and LongLive never load
 * one, so none of them applies to those variants. */
function runsOnDiffusers(runtime: string | undefined): boolean {
  const label = (runtime ?? "").toLowerCase();
  return !(
    label.includes("mflux")
    || label.includes("mlx")
    || label.includes("stable-diffusion.cpp")
    || label.includes("sd.cpp")
    || label.includes("longlive")
  );
}

/** The accelerators worth showing for ``variant`` on ``host``: those that
 * apply to its repo, run on a diffusers pipeline, and whose hardware the host
 * has. The CUDA boosters never show on a Mac or on a PC without an NVIDIA
 * GPU. Without ``host`` every applicable accelerator is returned. */
export function getApplicableAcceleratorsForHost(
  variant: { repo: string; runtime?: string } | null | undefined,
  host: Pick<SystemStats, "platform" | "arch" | "gpuVramTotalGb"> | null | undefined,
): AcceleratorId[] {
  if (!variant || !runsOnDiffusers(variant.runtime)) return [];
  return getApplicableAccelerators(variant.repo).filter((id) => {
    const meta = getAccelerator(id);
    return meta !== undefined && isAcceleratorShownOnHost(meta, host);
  });
}
