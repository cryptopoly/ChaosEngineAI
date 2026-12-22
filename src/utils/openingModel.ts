/**
 * The model a Studio opens on (M7): the recommended one that is installed and can run here, then the first installed
 * one that can; with neither, the recommended one, which the page offers to download. The recommendation is the
 * backend's (`advice` on each catalogue row).
 */
import type { AdviceJob, ModelAdvicePick } from "../types";

interface Row {
  id: string;
  advice?: ModelAdvicePick[];
  fit?: { status: string } | null;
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
  return recommended(runs) ?? runs[0] ?? recommended(rows) ?? null;
}
