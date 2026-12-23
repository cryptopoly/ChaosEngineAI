/**
 * Pure rules for the Plan tab and the style (S8, S15): the length choices, how a proposal's
 * length compares with the aim, what the direction chat's changes say in words, which fields a reworked shot
 * changes, where a brief picture goes, the style settings with their defaults filled in for older projects, and the shot
 * count suggested from the brief's length (`shotSuggestion`).
 * No React here so the rules are unit-tested directly.
 */
import type {
  StoryboardBrand,
  StoryboardPlan,
  StoryboardPlanChanges,
  StoryboardPlannedShot,
  StoryboardProject,
  StoryboardReference,
  StoryboardShot,
} from "../../types";
import { MAX_PLAN_SECONDS, briefSeconds } from "./briefLength";
import { MAX_PICTURES } from "./pickerLogic";

/** Film lengths offered next to the brief, in seconds. */
export const LENGTH_CHOICES = [15, 30, 45, 60, 90, 120, 180, 300] as const;
/**
 * The most shots one proposal writes (mirrors PLAN_MAX_SHOTS in planner.py): 30 shots' prompts fit one reply of the
 * chat model, and 30 shots of 4 s (the shortest cap a film's size sets) is the longest Length offered, 2 minutes.
 */
export const MAX_PROPOSE_SHOTS = 30;
/** The longest clip a clip model makes (planner.CLIP_MAX_SECONDS); the film's size can cap a shot lower. */
export const CLIP_MAX_SECONDS = 10;
/** The longest shot the writer is asked for (planner.PLAN_SHOT_SECONDS, D0247): 5 s, or 8 s when someone speaks. */
export const PLAN_SHOT_SECONDS = 5;
/** A proposal more than 10 % under the asked length offers Fill (planner.FILL_RATIO). */
export const FILL_RATIO = 0.9;

/** The counts the Shots picker offers: 4 to 8, and up to the shots of about 4 s the length holds (at most 30). */
export function shotCountChoices(target: number | null | undefined): number[] {
  const top = Math.min(MAX_PROPOSE_SHOTS, Math.max(8, target ? Math.ceil(target / 4) : 8));
  return Array.from({ length: top - 3 }, (_, i) => i + 4);
}

/**
 * The range the model chooses from when no count is picked (planner.shot_range at the 5 s a shot is asked for; a
 * film size that caps shots lower raises it on the backend): the fewest 5 s shots that fill the length (at least 4)
 * to the most shots of about 5 s it holds (at least 8). 60 s is 12.
 */
export function autoShotRange(target: number | null | undefined): { low: number; high: number } {
  const low = Math.min(MAX_PROPOSE_SHOTS, Math.max(4, target ? Math.ceil(target / PLAN_SHOT_SECONDS) : 0));
  const high = Math.min(MAX_PROPOSE_SHOTS, Math.max(low, 8, target ? Math.ceil(target / 5) : 0));
  return { low, high };
}

/** Whether the card offers Fill: a length was asked and the shots fall more than 10 % short of it. */
export function canFill(total: number, target: number | null | undefined): boolean {
  return Boolean(target) && total < (target as number) * FILL_RATIO;
}
/** Colours kept per style (mirrors MAX_PALETTE in models.py). */
export const MAX_PALETTE = 8;

export const DEFAULT_BRAND: StoryboardBrand = {
  logo: null,
  logoCorner: "bottom-right",
  captions: { font: null, colour: "#ffffff", position: "bottom" },
  styleUse: "auto",
};

export const DEFAULT_PLAN: StoryboardPlan = { brief: "", filmSeconds: null };

export function planOf(project: Pick<StoryboardProject, "plan">): StoryboardPlan {
  return { ...DEFAULT_PLAN, ...(project.plan ?? {}) };
}

export function brandOf(project: Pick<StoryboardProject, "brand">): StoryboardBrand {
  const brand = project.brand;
  if (!brand) return DEFAULT_BRAND;
  return { ...DEFAULT_BRAND, ...brand, captions: { ...DEFAULT_BRAND.captions, ...(brand.captions ?? {}) } };
}

export function stylesOf(project: Pick<StoryboardProject, "references">): StoryboardReference[] {
  return project.references.styles ?? [];
}

/** Every colour of every style, once each, in order. */
export function projectPalette(project: Pick<StoryboardProject, "references">, limit = 12): string[] {
  const out: string[] = [];
  for (const ref of stylesOf(project)) for (const colour of ref.palette ?? []) if (!out.includes(colour)) out.push(colour);
  return out.slice(0, limit);
}

/** A shot length to one decimal ("4.0"): the one formatter for every place a shot's length is shown. */
export function shotSeconds(seconds: number): string {
  return roundSeconds(seconds).toFixed(1);
}

/** A shot length rounded to 0.1 s, the precision it is shown at. */
export function roundSeconds(seconds: number): number {
  return Math.round((Number.isFinite(seconds) ? seconds : 0) * 10) / 10;
}

/** The sum of the shots' seconds, to one decimal. */
export function totalSeconds(shots: readonly Pick<StoryboardPlannedShot, "seconds">[]): number {
  return Math.round(shots.reduce((sum, shot) => sum + (Number.isFinite(shot.seconds) ? shot.seconds : 0), 0) * 10) / 10;
}

export type LengthVerdict = "match" | "short" | "long" | "none";

/** Within 15 % of the aim is a match; no aim gives "none". */
export function lengthVerdict(total: number, target: number | null | undefined): LengthVerdict {
  if (!target) return "none";
  if (total < target * 0.85) return "short";
  if (total > target * 1.15) return "long";
  return "match";
}

/** "1 min", "1 min 30 s", "45 s". */
export function lengthLabel(seconds: number): { minutes: number; seconds: number } {
  const whole = Math.round(seconds);
  return { minutes: Math.floor(whole / 60), seconds: whole % 60 };
}

export function changeCount(changes: StoryboardPlanChanges | null | undefined): number {
  if (!changes) return 0;
  return changes.edits.length + changes.add.length + changes.remove.length;
}

export type ChangeRow =
  | { kind: "edit"; number: number; title: string; fields: string[] }
  | { kind: "add"; after: number; title: string }
  | { kind: "remove"; number: number; title: string };

/** The direction chat's changes as rows the user can read before applying them. Unknown shots are dropped. */
export function changeRows(changes: StoryboardPlanChanges, shots: readonly Pick<StoryboardShot, "id" | "title">[]): ChangeRow[] {
  const numberOf = (id: string | null) => (id === null ? 0 : shots.findIndex((s) => s.id === id) + 1);
  const rows: ChangeRow[] = [];
  for (const edit of changes.edits) {
    const number = numberOf(edit.shotId);
    if (number <= 0) continue;
    const fields = (["title", "stillPrompt", "motionPrompt", "seconds"] as const).filter((key) => edit[key] !== undefined);
    rows.push({ kind: "edit", number, title: shots[number - 1].title, fields });
  }
  for (const id of changes.remove) {
    const number = numberOf(id);
    if (number > 0) rows.push({ kind: "remove", number, title: shots[number - 1].title });
  }
  for (const added of changes.add) {
    const after = numberOf(added.after);
    if (after >= 0) rows.push({ kind: "add", after, title: added.title });
  }
  return rows;
}

export type ShotField = "title" | "stillPrompt" | "motionPrompt" | "seconds";

/** The fields a reworked shot changes, compared with the shot as it is. */
export function changedFields(shot: Pick<StoryboardShot, ShotField>, suggestion: Pick<StoryboardPlannedShot, ShotField>): ShotField[] {
  return (["title", "stillPrompt", "motionPrompt", "seconds"] as const).filter((key) => {
    if (key === "seconds") return Math.abs(shot.seconds - suggestion.seconds) > 0.01;
    return (shot[key] ?? "").trim() !== (suggestion[key] ?? "").trim() && (suggestion[key] ?? "").trim() !== "";
  });
}

/** `edit_shot` arguments for a reworked shot: only what changed. */
export function reworkEdit(shot: Pick<StoryboardShot, "id" | ShotField>, suggestion: Pick<StoryboardPlannedShot, ShotField>) {
  const args: { shotId: string; title?: string; stillPrompt?: string; motionPrompt?: string; seconds?: number } = { shotId: shot.id };
  for (const key of changedFields(shot, suggestion)) {
    if (key === "seconds") args.seconds = suggestion.seconds;
    else args[key] = suggestion[key];
  }
  return args;
}

/** The style a brief picture joins: the first with room, or null when a new style is needed. */
export function styleWithRoom(project: Pick<StoryboardProject, "references">): StoryboardReference | null {
  return stylesOf(project).find((ref) => ref.images.length < MAX_PICTURES) ?? null;
}

/** True when an apply would replace shots that already have pictures or clips. */
export function replaceLosesTakes(project: Pick<StoryboardProject, "shots">): number {
  return project.shots.filter((shot) => shot.takes.length > 0).length;
}

export function lockedCount(project: Pick<StoryboardProject, "shots">): number {
  return project.shots.filter((shot) => shot.locked).length;
}

/** `#rrggbb` only (what the backend takes). */
export function isHexColour(value: string): boolean {
  return /^#[0-9a-f]{6}$/.test(value);
}

/** Black or white text, whichever reads better on the colour (for swatch labels and the caption preview). */
export function inkOn(hex: string): "#000000" | "#ffffff" {
  if (!isHexColour(hex)) return "#ffffff";
  const [r, g, b] = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255);
  const lin = (c: number) => (c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
  const luminance = 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b);
  return luminance > 0.4 ? "#000000" : "#ffffff";
}

/** What the backend's error code means for the Plan tab. */
export type PlanFailure = "noModel" | "busy" | "other";

export function planFailure(code: string | null | undefined): PlanFailure {
  if (code === "no-model") return "noModel";
  if (code === "busy") return "busy";
  return "other";
}

/** The style word on an active take (`settings.style`), when the batch recorded one. */
export function takeStyle(shot: Pick<StoryboardShot, "takes" | "activeTake">): "pictures" | "words" | null {
  const take = shot.takes.find((t) => t.id === shot.activeTake);
  const value = take?.settings?.style;
  return value === "pictures" || value === "words" ? value : null;
}

// ---- shot count and length suggestion (FU-188 item 5) ----
export type FilmKind = "ad" | "trailer" | "film";

/** Seconds per shot the suggestion assumes: a shot of 4 to 5 s reads well and fits every clip model. */
export const SUGGEST_SHOT_SECONDS = { short: 4, long: 5 } as const;
/** A usual length when the brief states none: an ad 30 s, a trailer 60 s, anything else 30 s. */
export const TYPICAL_SECONDS: Record<FilmKind, number> = { ad: 30, trailer: 60, film: 30 };

const AD_RE =
  /(?<![\p{L}])(ad|ads|advert|adverts|advertisement|commercial|promo|werbung|werbespot|spot|publicité|publicite|anuncio|comercial|anúncio|propaganda|реклам\p{L}*)(?![\p{L}])|広告|コマーシャル|广告|廣告|광고/iu;
const TRAILER_RE = /(?<![\p{L}])(trailer|bande-annonce|tráiler|трейлер\p{L}*)(?![\p{L}])|予告|トレーラー|预告|預告|예고편|트레일러/iu;

/** What kind of film a brief asks for, from a few words in any shipping language: an ad, a trailer, or another film. */
export function briefKind(brief: string): FilmKind {
  if (AD_RE.test(brief)) return "ad";
  if (TRAILER_RE.test(brief)) return "trailer";
  return "film";
}

export interface ShotSuggestion {
  seconds: number;
  /** Where the length came from: the brief's words, the Length choice, or the usual length for the kind. */
  source: "brief" | "target" | "typical";
  kind: FilmKind;
  low: number;
  high: number;
}

/**
 * A rule-of-thumb shot count for the Plan tab, labelled as a suggestion: a length stated in the brief wins, then the
 * project's Length choice, then the usual length for the kind of film; shots of 4 to 5 s give the range
 * (30 s is about 6 to 8 shots). Null while the brief is empty and no length is chosen.
 */
export function shotSuggestion(brief: string, target: number | null | undefined): ShotSuggestion | null {
  const text = brief.trim();
  const kind = briefKind(text);
  const asked = briefSeconds(text);
  const stated = asked !== null && asked <= MAX_PLAN_SECONDS ? asked : null;
  let seconds: number;
  let source: ShotSuggestion["source"];
  if (stated != null) [seconds, source] = [stated, "brief"];
  else if (target) [seconds, source] = [target, "target"];
  else if (text) [seconds, source] = [TYPICAL_SECONDS[kind], "typical"];
  else return null;
  const low = Math.max(1, Math.ceil(seconds / SUGGEST_SHOT_SECONDS.long));
  const high = Math.max(low, Math.ceil(seconds / SUGGEST_SHOT_SECONDS.short));
  return { seconds, source, kind, low, high };
}
