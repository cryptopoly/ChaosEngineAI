/**
 * Model advice shared by every model picker: the one line on what pictures a model takes, which model the
 * catalogue recommends for a job on this computer, and the picker order that puts it first. The facts come from
 * the backend (`pictureInput` and `advice` on each catalogue row); nothing here names a model.
 */
import type { AdviceJob, EngineMissing, ModelAdvicePick, PictureInput } from "../../types";
import { onlyJustFits } from "../../utils/openingModel";
import { saidText } from "../../utils/saidText";
import { engineComesWithText, engineMissingText } from "./engineText";

type TFn = (key: string, options: Record<string, unknown>) => string;

interface Advised {
  id: string;
  advice?: ModelAdvicePick[];
  availableLocally?: boolean;
  engineMissing?: EngineMissing | null;
  fit?: { status: string; needGb?: number | null; usableGb?: number | null; overTotal?: boolean } | null;
}

/** "Takes pictures: keeps a character's look (up to 4)", "Starts from a picture", "Words only: ...". */
export function pictureInputText(t: TFn, input: PictureInput | undefined | null): string {
  if (!input || input.use === "none") {
    return t("advice.wordsOnly", { defaultValue: "Words only: cannot use your pictures" });
  }
  if (input.use === "look") {
    return t("advice.takesLook", { max: input.count, defaultValue: "Takes pictures: keeps a character's look (up to {max})" });
  }
  if (input.use === "redraw") {
    return t("advice.takesRedraw", { defaultValue: "Takes one picture and redraws it: does not carry a character into a new scene" });
  }
  return input.endFrame
    ? t("advice.startsAndEnds", { defaultValue: "Starts from a picture, and can end on one" })
    : t("advice.startsFromPicture", { defaultValue: "Starts from a picture" });
}

/** The row's own recommendation among these jobs: the best pick before a faster one. */
export function adviceOf(row: Advised | null | undefined, jobs: readonly AdviceJob[]): ModelAdvicePick | null {
  const found = (row?.advice ?? []).filter((pick) => jobs.includes(pick.job));
  return found.find((pick) => pick.pick === "best") ?? found[0] ?? null;
}

/** Why the catalogue recommends it, in the app's language. */
export function adviceReason(pick: ModelAdvicePick): string {
  return saidText("studio:adviceText.", pick.say, pick.reason);
}

/** The catalogue's pick for a job on this computer, installed or not; null when no ranked model runs here. */
export function recommendedFor(
  rows: readonly Advised[],
  job: AdviceJob,
  which: ModelAdvicePick["pick"] = "best",
): ModelAdvicePick | null {
  for (const row of rows) {
    const pick = (row.advice ?? []).find((entry) => entry.job === job && entry.pick === which);
    if (pick) return pick;
  }
  return null;
}

/** The same rows with the recommended one first and the faster one second; the rest keep their order. */
export function recommendedFirst<T extends Advised>(rows: readonly T[], jobs: readonly AdviceJob[]): T[] {
  const weight = (row: T) => {
    const pick = adviceOf(row, jobs);
    return pick === null ? 2 : pick.pick === "best" ? 0 : 1;
  };
  return rows.map((row, index) => ({ row, index })).sort((a, b) => weight(a.row) - weight(b.row) || a.index - b.index).map((entry) => entry.row);
}

/** Families with the one holding the recommended row first, and that row first inside it. */
export function recommendedFamiliesFirst<F extends { variants: Advised[] }>(families: readonly F[], jobs: readonly AdviceJob[]): F[] {
  const sorted = families.map((family) => ({ ...family, variants: recommendedFirst(family.variants, jobs) }));
  const weight = (family: F) => {
    const pick = adviceOf(family.variants[0], jobs);
    return pick === null ? 2 : pick.pick === "best" ? 0 : 1;
  };
  return sorted.map((family, index) => ({ family, index })).sort((a, b) => weight(a.family) - weight(b.family) || a.index - b.index).map((entry) => entry.family);
}

/** A picker option's text: the name, marked when it is the recommended or the faster pick, and when the model is on the
 * disk but cannot be used until its engine is installed. */
export function adviceOptionLabel(t: TFn, name: string, row: Advised, jobs: readonly AdviceJob[]): string {
  const pick = adviceOf(row, jobs);
  const label = pick === null
    ? name
    : pick.pick === "best"
      ? t("advice.recommendedOption", { name, defaultValue: "{name} (recommended)" })
      : t("advice.fasterOption", { name, defaultValue: "{name} (faster)" });
  return row.availableLocally && row.engineMissing && !row.fit?.overTotal
    ? `${label} · ${t("engineMissing.needs", { engine: row.engineMissing.name, defaultValue: "Needs {engine}" })}`
    : row.availableLocally && row.fit?.status === "wont-fit"
      ? `${label} · ${onlyJustFits(row.fit)
        ? t("picturePages.onlyJustTitle", { defaultValue: "Only just enough memory" })
        : t("advice.tooLarge", { defaultValue: "Probably too large here" })}`
      : label;
}

/** "FLUX Kommunity licence: limits commercial use." or null when the licence is open. */
export function adviceLicenceText(t: TFn, pick: ModelAdvicePick): string | null {
  if (!pick.licence) return null;
  return pick.licence.commercial === "no"
    ? t("advice.licenceNo", { licence: pick.licence.name, defaultValue: "{licence}: no commercial use." })
    : t("advice.licenceLimited", { licence: pick.licence.name, defaultValue: "{licence}: limits commercial use." });
}

/** " A tight fit on this computer: ..." for a pick that leaves little memory, and that it is slow without a graphics
 * card; empty for one that fits with room to spare. */
export function adviceFitText(t: TFn, pick: ModelAdvicePick): string {
  if (!pick.tight) return "";
  const tight = t("advice.tight", { defaultValue: "A tight fit on this computer: close other apps first." });
  return ` ${tight}${pick.slow ? ` ${t("advice.slow", { defaultValue: "It works without a graphics card, but slowly." })}` : ""}`;
}

/** What to know before getting a model: its terms to accept on Hugging Face, and the engine its download brings (or,
 * for a model on disk, the engine it still needs). Null when there is nothing to say. */
export function adviceBeforeText(t: TFn, pick: ModelAdvicePick): string | null {
  const gap = pick.engineMissing;
  const engine = gap ? (pick.installed ? null : engineComesWithText(gap)) ?? engineMissingText(gap) : null;
  const terms = pick.gated && !pick.installed ? t("advice.gated", { defaultValue: "Accept its terms on Hugging Face before the download." }) : null;
  return [terms, engine].filter(Boolean).join(" ") || null;
}
