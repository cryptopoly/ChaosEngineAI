/**
 * The memory check of the Image and Video Studios, from the same figure the Models pages show (M3, M25).
 *
 * The backend's ``fit`` says what a model needs at its recommended size (and clip length) and what this computer can
 * give a model. A run at that size needs exactly that; a larger one adds what the extra pixels or frames take. So the
 * two pages can never disagree, and a model that fits never opens on settings called likely to crash.
 */
import i18next from "i18next";
import type { ModelFit } from "../types/models";
import { gbFigure } from "./format";

export type MemoryFit = Pick<ModelFit, "status" | "needGb" | "usableGb" | "overTotal" | "systemMemory" | "inParts" | "onProcessor">;

/** The backend's limit for "tight" (``TIGHT_MAX_SHARE`` in ``helpers/fit.py``): above it a run is likely to fail. */
const DANGER_SHARE = 0.92;
const CAUTION_SHARE = 0.8;

export interface FitJudgement {
  riskLevel: "safe" | "caution" | "danger";
  peakGb: number;
  /** The model at its recommended size does not fit either, so a smaller run is no way out. */
  modelTooLarge: boolean;
  /** A run held back though it takes no more than a model can use here: the warning says how close it is (FS-13). */
  onlyJust: boolean;
}

/** The fit with a figure to go by, or null: a model this computer cannot run, an older backend, a repo from the Hub. */
export function usableFit(fit: MemoryFit | null | undefined): (MemoryFit & { needGb: number }) | null {
  if (!fit || fit.status === "unknown" || !fit.needGb || !(fit.needGb > 0) || !(fit.usableGb > 0)) return null;
  return fit as MemoryFit & { needGb: number };
}

/** ``growthGb``: what this run takes beyond the recommended size (negative for a smaller one, where that counts).
 * ``freeGb``: what loaded chat models leave of ``fit.usableGb``. Neither says anything about a figure that is the system
 * memory's beside a card (``systemMemory``): that one is the same at every size, and such a model does not fit. */
export function judgeByFit(fit: MemoryFit & { needGb: number }, growthGb: number, freeGb: number): FitJudgement {
  // A peak measured on this kind of computer can be "tight" up to all of the usable memory.
  const limit = fit.status === "tight" ? Math.max(DANGER_SHARE, fit.needGb / fit.usableGb) : DANGER_SHARE;
  const over = (gb: number) => gb / freeGb > limit + 1e-9;
  const peakGb = Math.max(fit.needGb / 2, fit.needGb + growthGb);
  return {
    riskLevel: over(peakGb) ? "danger" : peakGb / freeGb >= CAUTION_SHARE ? "caution" : "safe",
    peakGb,
    modelTooLarge: over(fit.needGb),
    onlyJust: over(peakGb) && peakGb <= freeGb && !fit.overTotal && !fit.systemMemory,
  };
}

/** The sentence under the warning, or null when there is nothing to warn about. */
export function fitReason(fit: MemoryFit & { needGb: number }, judged: FitJudgement, freeGb: number): string | null {
  if (judged.riskLevel === "safe") return null;
  const figures = { peak: gbFigure(judged.peakGb), need: gbFigure(fit.needGb), free: gbFigure(freeGb) };
  if (fit.systemMemory) {
    return fit.overTotal
      ? i18next.t("studio:memoryCheck.systemMemoryTotal", {
          ...figures,
          defaultValue: "This model needs about {need} GB of system RAM on its way to the graphics card, more than this computer has, so it cannot run here. Choose a smaller model.",
        })
      : i18next.t("studio:memoryCheck.systemMemory", {
          ...figures,
          defaultValue: "This model needs about {need} GB of system RAM on its way to the graphics card, and a model can use about {free} GB of it here. The run may fail or be very slow; a smaller model will work better.",
        });
  }
  if (fit.overTotal) {
    return i18next.t("studio:memoryCheck.overTotal", {
      ...figures,
      defaultValue: "This model needs about {need} GB, more than all the memory of this computer, so it cannot run here. Choose a smaller model.",
    });
  }
  if (judged.riskLevel === "caution") {
    return i18next.t("studio:memoryCheck.caution", {
      ...figures,
      defaultValue: "This run needs about {peak} GB of the {free} GB a model can use here. It may be slow; close other apps first.",
    });
  }
  if (judged.onlyJust) {
    return i18next.t("studio:picturePages.onlyJustRun", {
      ...figures,
      defaultValue: "This run needs about {peak} GB of the {free} GB a model can use here, so there is little to spare. Close large apps first. If it still fails, use a smaller size or a smaller model.",
    });
  }
  return judged.modelTooLarge
    ? i18next.t("studio:memoryCheck.modelTooLarge", {
        ...figures,
        defaultValue: "This model needs about {need} GB at its recommended size, and a model can use about {free} GB here. The run may fail or be very slow; a smaller model will work better.",
      })
    : i18next.t("studio:memoryCheck.runTooLarge", {
        ...figures,
        defaultValue: "These settings need about {peak} GB, and a model can use about {free} GB here. The run is likely to fail; at its recommended size this model needs about {need} GB.",
      });
}
