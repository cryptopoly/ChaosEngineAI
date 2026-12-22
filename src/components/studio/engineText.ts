/**
 * What the screens say about a model whose engine is not installed (M1, M11). The fact comes from the backend
 * (``engineMissing`` on each catalogue row, ``helpers/engine_presence.py``); nothing here decides it.
 */
import i18next from "i18next";
import type { EngineMissing } from "../../types";
import { formatGb } from "../RunEstimateStrip";

const studio = (key: string, options: Record<string, unknown>): string => i18next.t(`studio:${key}`, options) as string;

/** Why the model cannot run yet: under Generate, on a row that is off, and as a tooltip. */
export function engineMissingText(gap: EngineMissing): string {
  if (gap.installable) {
    return i18next.t("studio:engineMissing.notInstalled", {
      engine: gap.name,
      defaultValue: "This model runs on the {engine} engine, which is not installed yet.",
    });
  }
  if (gap.noBuild) {
    return i18next.t("studio:engineMissing.noBuild", {
      engine: gap.name,
      defaultValue:
        "This model runs on {engine}, which has no build for this computer. It needs macOS 26 or newer on Apple Silicon, or Windows or Linux on an x86_64 processor.",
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

/** Why Download and Generate are off for a row, or null: an engine the app can install comes with the download. */
export function engineBlockedText(gap: EngineMissing | null | undefined): string | null {
  return gap && !gap.installable ? engineMissingText(gap) : null;
}

/** What a download brings besides the model, or null: "Also installs its mflux engine (about 1.3 GB)." */
export function engineComesWithText(gap: EngineMissing | null | undefined): string | null {
  if (!gap?.installable) return null;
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

/** The status line under a Studio's model picker: "mflux engine not installed". */
export function engineStatusText(gap: EngineMissing): string {
  return i18next.t("studio:engineMissing.status", { engine: gap.name, defaultValue: "{engine} engine not installed" });
}
