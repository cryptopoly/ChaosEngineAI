/**
 * What the screens say about a model whose engine is not installed (M1, M11). The fact comes from the backend
 * (``engineMissing`` on each catalogue row, ``helpers/engine_presence.py``); nothing here decides it.
 */
import i18next from "i18next";
import type { SdcppCheck } from "../../hooks/useSdcppInstall";
import type { EngineMissing } from "../../types";
import { formatBytes } from "../../utils/format";
import { formatGb } from "../RunEstimateStrip";

const studio = (key: string, options: Record<string, unknown>): string => i18next.t(`studio:${key}`, options) as string;

/** Why this computer has no ready-made build of stable-diffusion.cpp (``REASONS`` in ``sdcpp_release.py``). */
export function sdcppReasonText(code: string | null | undefined): string {
  switch (code) {
    case "macTooOld":
      return i18next.t("common:sdcpp.reason.macTooOld", { defaultValue: "The ready-made build needs macOS 26 or newer." });
    case "macIntel":
      return i18next.t("common:sdcpp.reason.macIntel", { defaultValue: "The app installs the ready-made build only on Macs with Apple silicon, and only when the app itself does not run through Rosetta." });
    case "windowsArm":
      return i18next.t("common:sdcpp.reason.windowsArm", { defaultValue: "There is no ready-made build for Windows on ARM." });
    case "linuxArm":
      return i18next.t("common:sdcpp.reason.linuxArm", { defaultValue: "There is no ready-made build for Linux on ARM." });
    case "linuxTooOld":
      return i18next.t("common:sdcpp.reason.linuxTooOld", {
        defaultValue: "The ready-made build needs a newer Linux system: glibc 2.39, as in Ubuntu 24.04, Debian 13 or Fedora 40.",
      });
    case "noVulkanWindows":
      return i18next.t("common:sdcpp.reason.noVulkanWindows", {
        defaultValue: "The ready-made build needs a graphics driver with Vulkan, and none was found. Install or update the driver of your graphics card.",
      });
    case "noVulkanLinux":
      return i18next.t("common:sdcpp.reason.noVulkanLinux", {
        defaultValue: "The ready-made build needs the Vulkan library, and it was not found. It is the package libvulkan1 on Ubuntu and Debian, vulkan-loader on Fedora.",
      });
    default:
      return i18next.t("common:sdcpp.reason.unsupported", { defaultValue: "There is no ready-made build for this computer." });
  }
}

/** Why the model cannot run yet: under Generate, on a row that is off, and as a tooltip. ``check``: the program is
 * there by now (``useSdcppCheck``). */
export function engineMissingText(gap: EngineMissing, check: SdcppCheck = null): string {
  if (gap.engine === "nvidia") return i18next.t("studio:needsNvidia.text", { defaultValue: "This model runs only on an NVIDIA graphics card, and none was found in this computer. Choose another model." });
  if (check === "checking") {
    return i18next.t("studio:engineMissing.checking", {
      engine: gap.name,
      defaultValue: "The {engine} engine is installed. The app is checking it now…",
    });
  }
  if (check === "still" && !gap.minBuild) {
    return i18next.t("studio:engineMissing.still", {
      engine: gap.name,
      defaultValue: "The {engine} engine is installed, but the app still does not find it for this model. Check again, or restart the app.",
    });
  }
  if (gap.minBuild) {
    const outdated = i18next.t("studio:engineMissing.outdated", {
      engine: gap.name,
      needed: gap.minBuild,
      build: gap.build,
      defaultValue: "This model needs {engine} build {needed} or newer. The one in use is build {build}.",
    });
    return gap.reasonCode ? `${outdated} ${sdcppReasonText(gap.reasonCode)}` : outdated;
  }
  if (gap.installable) {
    return i18next.t("studio:engineMissing.notInstalled", {
      engine: gap.name,
      defaultValue: "This model runs on the {engine} engine, which is not installed yet.",
    });
  }
  if (gap.reasonCode) {
    return i18next.t("studio:engineMissing.noBuild", {
      engine: gap.name,
      reason: sdcppReasonText(gap.reasonCode),
      defaultValue: "This model runs on {engine}, which the app cannot install on this computer. {reason}",
    });
  }
  if (gap.engine === "nunchaku") {
    return i18next.t("studio:engineMissing.manual", {
      engine: gap.name,
      defaultValue: "This model runs on {engine}, which needs a manual set-up: ChaosEngineAI cannot install it.",
    });
  }
  return i18next.t("studio:engineMissing.notIncluded", {
    engine: gap.name,
    defaultValue: "This model runs on {engine}, which this copy of ChaosEngineAI does not include, so it cannot be used here.",
  });
}

/** The same said once for a film's picture and clip models that wait for the same engine; null where each needs its own
 * sentence. */
export function engineMissingBothText(pictures: string, clips: string, gap: EngineMissing): string | null {
  if (gap.minBuild) return null;
  if (gap.installable) {
    return i18next.t("studio:engineMissing.both", {
      pictures, clips, engine: gap.name,
      defaultValue: "{pictures} and {clips} run on the {engine} engine, which is not installed yet.",
    });
  }
  return gap.reasonCode
    ? i18next.t("studio:engineMissing.bothNoBuild", {
        pictures, clips, engine: gap.name, reason: sdcppReasonText(gap.reasonCode),
        defaultValue: "{pictures} and {clips} run on {engine}, which the app cannot install on this computer. {reason}",
      })
    : null;
}

/** Why Download and Generate are off for a row, or null: an engine the app can install comes with the download. */
export function engineBlockedText(gap: EngineMissing | null | undefined): string | null {
  return gap && !gap.installable ? engineMissingText(gap) : null;
}

/** What a download brings besides the model, or null: "Also installs its mflux engine (about 1.3 GB)." */
export function engineComesWithText(gap: EngineMissing | null | undefined): string | null {
  if (!gap?.installable) return null;
  if (gap.downloadGb && gap.diskGb) {
    return i18next.t("studio:engineMissing.comesWithSpace", {
      engine: gap.name,
      size: formatBytes(gap.downloadGb * 1e9),
      space: formatBytes(gap.diskGb * 1e9),
      defaultValue: "The download also installs its {engine} engine ({size}, which needs {space} of free disk space).",
    });
  }
  return gap.downloadGb
    ? i18next.t("studio:engineMissing.comesWithSized", {
        engine: gap.name,
        size: formatGb(studio, gap.downloadGb),
        defaultValue: "The download also installs its {engine} engine (about {size}).",
      })
    : i18next.t("studio:engineMissing.comesWith", {
        engine: gap.name,
        defaultValue: "The download also installs its {engine} engine.",
      });
}

/**
 * Why "Use same settings" and "Vary seed" cannot use the model that made a saved picture or clip, and what to do about
 * it: get the model, or its engine. ``maker`` is the model's catalogue row, if there still is one.
 */
export function makerUnusableText(
  made: "picture" | "clip",
  name: string,
  maker: { availableLocally?: boolean; engineMissing?: EngineMissing | null } | null | undefined,
): string {
  const gap = maker?.engineMissing;
  const blocked = engineBlockedText(gap) ?? (gap?.minBuild ? engineMissingText(gap) : null);
  if (blocked) return i18next.t("studio:engineMissing.named", { name, reason: blocked, defaultValue: "{name}: {reason}" });
  if (gap && maker?.availableLocally) {
    return made === "picture"
      ? i18next.t("studio:savedPictures.modelNeedsEngine", {
          name,
          engine: gap.name,
          defaultValue: "{name}, which made this picture, needs the {engine} engine, which is not installed. Choose the model in Image Studio to install the engine.",
        })
      : i18next.t("studio:videoStudio.result.modelNeedsEngine", {
          name,
          engine: gap.name,
          defaultValue: "{name}, which made this clip, needs the {engine} engine, which is not installed. Choose the model in Video Studio to install the engine.",
        });
  }
  return made === "picture"
    ? i18next.t("studio:savedPictures.modelNotInstalled", {
        name,
        defaultValue: "{name}, which made this picture, is not installed, so its settings were not applied. Look for it in Images > Models.",
      })
    : i18next.t("studio:videoStudio.result.modelNotInstalled", {
        name,
        defaultValue: "{name}, which made this clip, is not installed, so its settings were not applied. Look for it in Video > Models.",
      });
}

/** The status line under a Studio's model picker: "mflux engine not installed". */
export function engineStatusText(gap: EngineMissing, check: SdcppCheck = null): string {
  if (gap.engine === "nvidia") return i18next.t("studio:needsNvidia.status", { defaultValue: "Needs an NVIDIA graphics card" });
  if (check) return i18next.t("studio:engineMissing.statusNotReady", { engine: gap.name, defaultValue: "{engine} engine not ready yet" });
  if (gap.minBuild) return i18next.t("studio:engineMissing.statusOutdated", { engine: gap.name, defaultValue: "{engine} is too old for this model" });
  return i18next.t("studio:engineMissing.status", { engine: gap.name, defaultValue: "{engine} engine not installed" });
}
