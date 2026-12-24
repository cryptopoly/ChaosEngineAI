/**
 * Words for the best-fit chat row (``Recommendation.bestFit``): its size, the memory it
 * needs and the speed to expect, as the Dashboard's Hardware Fit panel shows them.
 */

import type { TFunction } from "i18next";
import type { ChatPick, ModelFamily } from "../../types";
import { gbFigure, number, sizeLabel } from "../../utils";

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
  const values = { need: gbFigure(need), usable: gbFigure(usable) };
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

/** A chat model a newcomer is offered (SHELL-16, D0291): the catalogue row to download and what to say about it. */
export interface FirstRunPick {
  /** The catalogue row: Chat Models opens on it. */
  id: string;
  name: string;
  /** The row's repository, which the download is known by. */
  repo: string;
  sizeGb: number | null;
  /** `partly`: a part of it stays in the computer's normal memory beside the graphics card. */
  fit: "fits" | "tight" | "partly";
  /** First in the catalogue's ranking. False: no ranked model runs here, and this one fits the computer best. */
  ranked: boolean;
}

/**
 * The first chat model for this computer: the catalogue's quality-ranked pick (``catalog/advice.py``, job
 * ``film-lead``, the one ranked chat job, D0292), read from the advice the backend puts on the chat rows. Where no
 * ranked model runs (a Mac with 8 GB, a PC with 16 GB and no card), the best-fit row the Dashboard already names
 * (``recommendation.bestFit``, FS-05). ``null`` when there is neither: only the Models pages are offered.
 */
export function firstRunPick(
  families: ReadonlyArray<Pick<ModelFamily, "variants">>,
  bestFit?: ChatPick | null,
): FirstRunPick | null {
  for (const family of families) {
    for (const variant of family.variants ?? []) {
      const pick = variant.advice?.find((item) => item.job === "film-lead" && item.pick === "best");
      if (!pick || !variant.repo) continue;
      const fit = variant.fit?.offload ? "partly" : pick.tight ? "tight" : "fits";
      return { id: variant.id, name: pick.name, repo: variant.repo, sizeGb: pick.sizeGb ?? variant.sizeGb ?? null, fit, ranked: true };
    }
  }
  if (!bestFit?.repo) return null;
  const { variantId: id, name, repo, sizeGb } = bestFit;
  return { id, name, repo, sizeGb, fit: "fits", ranked: false };
}

/** The small model Chat offers for a quick try beside the first pick: the row the catalogue marks, when it fits here. */
export function quickTryPick(families: ReadonlyArray<Pick<ModelFamily, "variants">>): FirstRunPick | null {
  for (const family of families) {
    for (const { id, name, repo, sizeGb, quickTry, fit } of family.variants ?? []) {
      if (quickTry && fit?.status === "fits") return { id, name, repo, sizeGb, fit: "fits", ranked: false };
    }
  }
  return null;
}
