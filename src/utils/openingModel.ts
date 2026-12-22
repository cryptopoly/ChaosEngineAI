/**
 * The model a Studio opens on (M7): the recommended one that is installed and can run here, then the first installed
 * one that can; with neither, the recommended one, which the page offers to download. The recommendation is the
 * backend's (`advice` on each catalogue row).
 */
import type { AdviceJob, EngineMissing, ModelAdvicePick } from "../types";

interface Row {
  id: string;
  availableLocally?: boolean;
  advice?: ModelAdvicePick[];
  engineMissing?: EngineMissing | null;
  fit?: { status: string } | null;
}

/** ``jobs`` in order of weight: what the page is for first. Null when nothing runs here and nothing is recommended. */
export function openingModel<T extends Row>(
  rows: readonly T[],
  jobs: readonly AdviceJob[],
  engineMissing: (row: T) => boolean = (row) => Boolean(row.engineMissing),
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
  const runs = rows.filter((row) => row.availableLocally && !engineMissing(row) && row.fit?.status !== "wont-fit");
  return recommended(runs) ?? runs[0] ?? recommended(rows) ?? null;
}
