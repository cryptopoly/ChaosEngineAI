/**
 * Words for the best-fit chat row (``Recommendation.bestFit``): its size, the memory it
 * needs and the speed to expect, as the Dashboard's Hardware Fit panel shows them.
 */

import type { TFunction } from "i18next";
import type { ChatPick, ModelFamily } from "../../types";
import type { ModelAdvicePick } from "../../types/advice";
import { number, sizeLabel } from "../../utils";

/** "about 120 tok/s (estimate)" or "233 tok/s, measured on this computer"; ``null`` without a figure. */
export function pickSpeedText(pick: ChatPick, t: TFunction<"dashboard">): string | null {
  if (!pick.tokS || pick.tokS <= 0) return null;
  const value = number(pick.tokS, 0);
  if (pick.tokSBasis === "measured") {
    return t("bestFit.speedMeasured", { defaultValue: "{value} tok/s, measured on this computer", value });
  }
  if (pick.tokSBasis === "rtx4090") {
    return t("bestFit.speedRtx4090", { defaultValue: "About {value} tok/s on a similar card", value });
  }
  return t("bestFit.speedEstimated", { defaultValue: "about {value} tok/s (estimate)", value });
}

/** "Needs about 10 GB of 24 GB GPU memory" (``gpu`` when the card has its own memory). */
export function pickMemoryText(pick: ChatPick, gpu: boolean, t: TFunction<"dashboard">): string | null {
  const need = pick.fit?.needGb;
  const usable = pick.fit?.usableGb;
  if (need == null || !usable) return null;
  const values = { need: number(need, need >= 10 ? 0 : 1), usable: number(usable, usable >= 10 ? 0 : 1) };
  return gpu
    ? t("bestFit.needsGpu", { defaultValue: "needs about {need} GB of {usable} GB GPU memory", ...values })
    : t("bestFit.needsMemory", { defaultValue: "needs about {need} GB of {usable} GB usable memory", ...values });
}

/** One line under the pick's name: download size, memory, speed. */
export function pickSummary(pick: ChatPick, gpu: boolean, t: TFunction<"dashboard">): string {
  const parts = [
    pick.sizeGb ? t("bestFit.download", { defaultValue: "{size} download", size: sizeLabel(pick.sizeGb) }) : null,
    pickMemoryText(pick, gpu, t),
    pickSpeedText(pick, t),
  ];
  return parts.filter(Boolean).join(" · ");
}

/** A PC whose graphics card has its own memory runs the model there (the Models page judges by the card). */
export function hasDedicatedGpu(system: { gpuVramTotalGb?: number | null; gpuUnifiedMemory?: boolean | null }): boolean {
  return Boolean(system.gpuVramTotalGb) && system.gpuUnifiedMemory === false;
}

/** The chat model a new install is told to get first (SHELL-16, D0291), with the row's repository to download. */
export interface FirstRunPick {
  pick: ModelAdvicePick;
  repo: string;
}

/**
 * The catalogue's quality-ranked chat pick for this computer (``catalog/advice.py``, job ``film-lead``, the one
 * ranked chat job), read from the advice the backend puts on the chat rows. ``null`` when no ranked model runs
 * here: Start here then offers only the Models pages.
 */
export function firstRunPick(families: ReadonlyArray<Pick<ModelFamily, "variants">>): FirstRunPick | null {
  for (const family of families) {
    for (const variant of family.variants ?? []) {
      const pick = variant.advice?.find((item) => item.job === "film-lead" && item.pick === "best");
      if (pick && variant.repo) return { pick, repo: variant.repo };
    }
  }
  return null;
}
