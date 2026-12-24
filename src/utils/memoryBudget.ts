/**
 * What the memory estimates of the Image and Video Studios share: the kind of computer a run is judged for, how much
 * memory it has, what loaded chat models leave of it, and the words of the warning.
 */
import i18next from "i18next";
import { gbFigure } from "./format";

/** ``vulkan`` is a graphics card without CUDA, which only stable-diffusion.cpp runs on (D0297). The app does not know
 * that card's own memory, so its budget is the careful one of the processor. */
export type EffectiveDevice = "mps" | "cuda" | "vulkan" | "cpu";

export type GenerationRiskLevel = "safe" | "caution" | "danger";

/** Best-effort host-platform detection for the case where the backend probe
 * never came back (sidecar crashed, "Failed to fetch", first-launch race).
 * We use ``navigator.userAgentData.platform`` when available (modern
 * Chromium) and fall back to ``navigator.platform`` / ``navigator.userAgent``
 * — the WKWebView shipped inside macOS Tauri only exposes the legacy
 * fields, but they're reliable for the macOS-vs-not split.
 *
 * The bucket is intentionally coarse: we only need to decide "should the
 * memory warning say Apple Silicon or this GPU?" so anything that isn't
 * obviously macOS is treated as a CUDA host. Linux without an NVIDIA card
 * still ends up in the CUDA bucket — over-stating the headroom there is
 * less harmful than the inverse (telling a Windows RTX 4090 user that
 * their 24 GB card is "close to the safe limit on Apple Silicon"). */
export function inferDeviceFromHostPlatform(): "mps" | "cuda" {
  if (typeof navigator === "undefined") return "mps";
  // ``userAgentData`` is the modern UA-CH API; it's narrower and more
  // reliable than the deprecated ``platform`` string but isn't supported
  // by Safari / WKWebView yet — hence the layered fallback below.
  const uaData = (navigator as unknown as { userAgentData?: { platform?: string } }).userAgentData;
  const uaDataPlatform = (uaData?.platform ?? "").toLowerCase();
  if (uaDataPlatform) {
    if (uaDataPlatform.includes("mac")) return "mps";
    return "cuda";
  }
  const legacyPlatform = (navigator.platform ?? "").toLowerCase();
  const ua = (navigator.userAgent ?? "").toLowerCase();
  if (legacyPlatform.includes("mac") || ua.includes("mac os")) return "mps";
  return "cuda";
}

/** Default memory baselines when the backend can't tell us. We assume 16 GB
 * on MPS because that's the base-model M1/M2/M3/M4 and it's the most
 * failure-prone config in the wild. On CUDA we assume 12 GB because mid-
 * range consumer cards cluster there (3060, 4070, etc.). CPU gets a small
 * number so we don't accidentally green-light a crash. */
const DEFAULT_MPS_MEMORY_GB = 16;
const DEFAULT_CUDA_MEMORY_GB = 12;
const DEFAULT_CPU_MEMORY_GB = 8;

/** The device a run is judged for. Without a word from the backend (probe failed, sidecar gone) the host's own system
 * decides, so a PC with a graphics card is never warned about as if it were a Mac. */
export function runDevice(device: string | null | undefined): { effectiveDevice: EffectiveDevice; effectiveDeviceWasInferred: boolean } {
  const said = (device ?? "").toLowerCase();
  const effectiveDevice = said.startsWith("cuda")
    ? "cuda"
    : said === "cpu" || said === "mps" || said === "vulkan" ? said : null;
  return {
    effectiveDevice: effectiveDevice ?? inferDeviceFromHostPlatform(),
    effectiveDeviceWasInferred: effectiveDevice === null,
  };
}

/** How much memory that device has, or the baseline while nobody has said. */
export function deviceTotalGb(device: EffectiveDevice, deviceMemoryGb: number | null | undefined): number {
  if (deviceMemoryGb != null && Number.isFinite(deviceMemoryGb) && deviceMemoryGb > 0) return deviceMemoryGb;
  if (device === "cuda") return DEFAULT_CUDA_MEMORY_GB;
  return device === "mps" ? DEFAULT_MPS_MEMORY_GB : DEFAULT_CPU_MEMORY_GB;
}

/** An AMD or Intel graphics card nobody has read the memory of: the total is only a stand-in. ``withoutCard``: the
 * backend judged the model as on a computer without an NVIDIA card (``fit.onProcessor``), where the total it gives is
 * the computer's own memory. */
export function cardMemoryUnknown(device: EffectiveDevice, deviceMemoryGb: number | null | undefined, withoutCard = false): boolean {
  return device === "vulkan" && (withoutCard || !(deviceMemoryGb != null && deviceMemoryGb > 0));
}

function positiveRuntimeFootprint(value: number | null | undefined): number | null {
  return typeof value === "number" && Number.isFinite(value) && value > 0 ? value : null;
}

/** The catalogue's own figure for this kind of computer, or its general one. */
export function runtimeFootprintForDevice(opts: {
  device: EffectiveDevice;
  runtimeFootprintGb?: number | null;
  runtimeFootprintMpsGb?: number | null;
  runtimeFootprintCudaGb?: number | null;
  runtimeFootprintCpuGb?: number | null;
}): number | null {
  if (opts.device === "mps") {
    return positiveRuntimeFootprint(opts.runtimeFootprintMpsGb) ?? positiveRuntimeFootprint(opts.runtimeFootprintGb);
  }
  if (opts.device === "cuda") {
    return positiveRuntimeFootprint(opts.runtimeFootprintCudaGb) ?? positiveRuntimeFootprint(opts.runtimeFootprintGb);
  }
  return positiveRuntimeFootprint(opts.runtimeFootprintCpuGb) ?? positiveRuntimeFootprint(opts.runtimeFootprintGb);
}

/** A figure that is there and above zero, else 0. */
export function positiveOrZero(value: number | null | undefined): number {
  return positiveRuntimeFootprint(value) ?? 0;
}

/** The size to estimate from when the backend sent no fit figure. */
export function sizeForMemoryEstimate(variant: {
  sizeGb?: number | null;
  coreWeightsGb?: number | null;
  onDiskGb?: number | null;
  repoSizeGb?: number | null;
}): number {
  // The catalogue's size first (M3): the Hub's ``coreWeightsGb`` adds up every weights file in the repo, which is
  // several copies of the same model for SDXL, and ``onDiskGb`` counts shared parts and duplicate shards (LTX-2.3
  // MLX). Those three stand in only for a row the catalogue gives no size.
  return positiveOrZero(
    [variant.sizeGb, variant.coreWeightsGb, variant.onDiskGb, variant.repoSizeGb].find((size) => positiveOrZero(size) > 0),
  );
}

/** "1024x1024" as numbers, or ``fallback`` when there is no size in it. */
export function parseResolution(
  value: string | null | undefined,
  fallback: { width: number; height: number },
): { width: number; height: number } {
  const match = /(\d{3,5})\s*[x×]\s*(\d{3,5})/i.exec(value ?? "");
  const width = Number.parseInt(match?.[1] ?? "", 10);
  const height = Number.parseInt(match?.[2] ?? "", 10);
  return width > 0 && height > 0 ? { width, height } : fallback;
}

/** Note appended to a warning when a loaded chat model is part of the pressure. */
export function residentModelNote(otherResidentGb: number | null | undefined, count?: number | null): string | null {
  if (!otherResidentGb || otherResidentGb < 0.5) return null;
  const gb = gbFigure(otherResidentGb);
  // B0229: the figure is every loaded chat model, the active one and those kept warm; say so when there are several.
  if (count && count > 1) {
    return i18next.t("studio:residentChatModelsNote", {
      defaultValue: "{count} loaded chat models hold about {gb} GB of this memory; unloading them frees that.",
      count,
      gb,
    });
  }
  return i18next.t("studio:residentChatModelNote", {
    defaultValue: "A loaded chat model holds about {gb} GB of this memory; unloading it frees that.",
    gb,
  });
}

/** Device budget left for this run once other loaded models are counted. */
export function budgetAfterResidentModels(budgetGb: number, otherResidentGb: number | null | undefined): number {
  const other = otherResidentGb && otherResidentGb > 0 ? otherResidentGb : 0;
  return Math.max(budgetGb * 0.1, budgetGb - other);
}

/** ``result`` with that note after its reason, where it has one. */
export function withResidentNote<T extends { reason: string | null }>(
  result: T,
  other: { otherResidentGb?: number | null; otherResidentCount?: number | null },
): T {
  const note = result.reason ? residentModelNote(other.otherResidentGb, other.otherResidentCount) : null;
  return note ? { ...result, reason: `${result.reason} ${note}` } : result;
}

/** The device by name, for the sentences of the warning. */
export function deviceName(device: EffectiveDevice): string {
  if (device === "cpu") return i18next.t("studio:memoryCheck.device.cpu", { defaultValue: "CPU generation" });
  return device === "mps"
    ? i18next.t("studio:memoryCheck.device.apple", { defaultValue: "Apple Silicon (MPS)" })
    : i18next.t("studio:memoryCheck.device.gpu", { defaultValue: "this GPU" });
}

/** Why these settings are a risk, where the model itself would fit. */
export function settingsReason(riskLevel: GenerationRiskLevel, device: EffectiveDevice, gb: {
  peak: number;
  model: number;
  attention: number;
  budget: number;
  total: number;
}): string {
  const values = {
    peak: gbFigure(gb.peak),
    breakdown: gb.model > 0
      ? ` ${i18next.t("studio:memoryCheck.breakdown", {
          defaultValue: "(model ≈ {model} GB + attention ≈ {attention} GB)",
          model: gbFigure(gb.model),
          attention: gbFigure(gb.attention),
        })}`
      : "",
    platform: deviceName(device),
    working: gbFigure(gb.budget),
    total: gbFigure(gb.total),
  };
  return riskLevel === "danger"
    ? i18next.t("studio:memoryCheck.settingsDanger", {
        defaultValue: "These settings would need around {peak} GB of peak memory{breakdown} — above what {platform} can safely allocate (~{working} GB of {total} GB total). Generation is likely to crash the backend.",
        ...values,
      })
    : i18next.t("studio:memoryCheck.settingsCaution", {
        defaultValue: "These settings need around {peak} GB of peak memory{breakdown} — close to the safe limit on {platform} (~{working} GB of {total} GB total). Generation may run slowly or fail.",
        ...values,
      });
}
