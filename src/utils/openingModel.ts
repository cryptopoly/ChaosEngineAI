/**
 * The model a Studio opens on (M7): the recommended one that is installed and can run here, then the first installed
 * one that can; with neither, the recommended one, which the page offers to download, and where none is recommended the
 * one that needs the least memory (`emptyPick`). The recommendation is the backend's (`advice` on each catalogue row).
 */
import type { AdviceJob, EngineMissing, ModelAdvicePick } from "../types";

interface RowFit {
  status: string;
  needGb?: number | null;
  usableGb?: number | null;
  overTotal?: boolean;
}

interface Row {
  id: string;
  advice?: ModelAdvicePick[];
  fit?: RowFit | null;
  engineMissing?: EngineMissing | null;
}

/** It takes nearly all the memory a model can use here, and not more: it can run, with little to spare (FS-13). */
export function onlyJustFits(fit: RowFit | null | undefined): boolean {
  return Boolean(fit && fit.status !== "fits" && !fit.overTotal && fit.needGb && fit.usableGb && fit.needGb <= fit.usableGb);
}

/** The app knows that this row cannot be used on this computer: its download is not offered (FS-15). */
export function cannotRunHere(row: Pick<Row, "fit" | "engineMissing">): boolean {
  return Boolean(row.engineMissing && !row.engineMissing.installable) || (row.fit?.status === "wont-fit" && !onlyJustFits(row.fit));
}

/**
 * ``jobs`` in order of weight: what the page is for first. ``usable``: installed, with its engine here
 * (``imageVariantUsable``, ``videoVariantUsable``). Null when nothing runs here and nothing is recommended.
 */
export function openingModel<T extends Row>(
  rows: readonly T[],
  jobs: readonly AdviceJob[],
  usable: (row: T) => boolean,
): T | null {
  const recommended = (among: readonly T[]): T | undefined => {
    for (const which of ["best", "faster"] as const) {
      for (const job of jobs) {
        const found = among.find((row) => row.advice?.some((pick) => pick.job === job && pick.pick === which));
        if (found) return found;
      }
    }
    return undefined;
  };
  const runs = rows.filter((row) => usable(row) && row.fit?.status !== "wont-fit");
  return recommended(runs) ?? runs[0] ?? recommended(rows) ?? emptyPick(rows, jobs)?.least ?? null;
}

/** Why no model is recommended: `least`, the one that needs the least memory among those that can be used, and `blocked`,
 * the smallest that takes less and would fit but runs on an engine the app cannot install here. */
export interface EmptyPick<T> {
  blocked: T | null;
  least: T | null;
}

/** Null when a model is recommended for one of these jobs, when one fits without being ranked, or before the fits are
 * known. */
export function emptyPick<T extends Row>(rows: readonly T[], jobs: readonly AdviceJob[]): EmptyPick<T> | null {
  if (rows.some((row) => row.advice?.some((pick) => jobs.includes(pick.job)))) return null;
  const sized = rows.filter((row) => row.fit?.needGb != null).sort((a, b) => a.fit!.needGb! - b.fit!.needGb!);
  const off = (row: T) => Boolean(row.engineMissing && !row.engineMissing.installable);
  const open = sized.filter((row) => !off(row));
  if (sized.length === 0 || open.some((row) => row.fit!.status === "fits")) return null;
  const least = open.find((row) => !row.fit!.overTotal) ?? open[0] ?? null; // one that more than all the memory holds never runs
  const less = (row: T) => least === null || row.fit!.needGb! < least.fit!.needGb!;
  return { blocked: sized.find((row) => off(row) && row.fit!.status !== "wont-fit" && less(row)) ?? null, least };
}
