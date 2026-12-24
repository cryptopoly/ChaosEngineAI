/**
 * The pieces of Export's check (audit change 6, studio flow WP7). The backend's `guide.readiness` has three groups of
 * items (`stops`, `worthFixing`, `forInfo`), each with a plain sentence, the shots it is about and an action code.
 * This file maps an action code to its fix (a step, or one shot's editor), lists the facts only the app knows
 * (loudness, captions, the AI tag, the preview), and says whether the Export button is on. `flow/export/
 * exportCheckLogic.ts` makes the one list from them.
 */
import type {
  StoryboardColourGrain,
  StoryboardColourLook,
  StoryboardColourMatch,
  StoryboardGuideAction,
  StoryboardProject,
  StoryboardReadiness,
} from "../../types";
import { COLOUR_DEFAULTS } from "./colour/colourLogic";
import { exportPointText } from "./exportPoint";
import type { ProjectTabId } from "./projectRoute";

/** Which button an action gives: where it goes and what the button says (the words come from the tab). */
export type FixKind = "plan" | "song" | "style" | "cast" | "storyboard" | "clips" | "shot" | "mixer";

export interface ReadinessFix {
  kind: FixKind;
  tab: ProjectTabId;
  /** Set for `kind: "shot"` when the item is about exactly one shot: the editor of that shot opens. */
  shotId: string | null;
}

/** Action codes that open Pictures (where pictures are made, and a run is watched, resumed or retried). */
const PICTURE_ACTIONS: StoryboardGuideAction[] = [
  "open-storyboard",
  "watch-batch",
  "resume-batch",
  "retry-failed",
  "make-drafts",
  "make-pictures",
  "make-missing",
];
/** Action codes that open Clips (where clips are made, remade, and made at full size). */
const CLIP_ACTIONS: StoryboardGuideAction[] = ["make-clips", "make-final", "choose-final", "remake-stale"];
/** Lip-sync fixes that change one shot (its length, its lock, its speed). */
const SHOT_ACTIONS: StoryboardGuideAction[] = ["real-speed", "unlock", "lengthen", "shorten"];
/** The song step in Plan: attach, cut, give each shot its vocal, make the lip-sync clips, read the coverage. */
const SONG_ACTIONS: StoryboardGuideAction[] = ["attach-song", "cut-plan", "assign-vocals", "make-lipsync", "open-coverage"];

/**
 * The button for an action code, or null when there is none to press (no action, or the action is "check" or
 * "export", which is this tab). `shotIds` is what the item is about: a single shot opens its own editor.
 */
export function fixForAction(action: StoryboardGuideAction | null, shotIds: string[] = []): ReadinessFix | null {
  if (!action) return null;
  if (action === "plan-shots" || action === "open-shots") return { kind: "plan", tab: "shots", shotId: null };
  if (action === "open-style") return { kind: "style", tab: "style", shotId: null };
  if (SONG_ACTIONS.includes(action)) return { kind: "song", tab: "shots", shotId: null };
  if (action === "open-cast") return { kind: "cast", tab: "cast", shotId: null };
  if (action === "open-mixer" || action === "make-score") return { kind: "mixer", tab: "timeline", shotId: null };
  if (SHOT_ACTIONS.includes(action)) return { kind: "shot", tab: "pictures", shotId: shotIds.length === 1 ? shotIds[0] : null };
  if (CLIP_ACTIONS.includes(action)) return { kind: "clips", tab: "clips", shotId: null };
  if (PICTURE_ACTIONS.includes(action)) return { kind: "storyboard", tab: "pictures", shotId: null };
  return null;
}

/** Facts only the app knows, shown under "For your information". */
export type LocalLine =
  | { id: "upscale"; size: string; method: "fast" | "lanczos" }
  | { id: "loudness"; lufs: number | null }
  | { id: "colour"; match: StoryboardColourMatch; look: StoryboardColourLook; grain: StoryboardColourGrain }
  | { id: "captions"; count: number; how: "srt+burn" | "srt" | "burn" | "none" }
  /** `own`: nothing in the film was generated, so its export has no tag whatever the switch says (VID-06). */
  | { id: "aiTag"; on: boolean; cloned: boolean; own: boolean }
  | { id: "preview" };

export interface LocalFacts {
  /** The upscaled size ("3840 × 2160") when the export scales the film up, else null. */
  upscaledTo: string | null;
  method: "fast" | "lanczos";
  previewStale: boolean;
  clonedVoice: boolean;
  /** Whether anything in the film was generated (the guide's `machineGenerated`); true while that is not known. */
  generated: boolean;
  /** Captions inside the film (`filmCaptionCount`). */
  captions: number;
}

export function localLines(project: Pick<StoryboardProject, "export">, facts: LocalFacts): LocalLine[] {
  const lines: LocalLine[] = [];
  if (facts.upscaledTo) lines.push({ id: "upscale", size: facts.upscaledTo, method: facts.method });
  const lufs = project.export?.loudnessLufs;
  lines.push({ id: "loudness", lufs: lufs ?? null });
  // The colour finish, as the sound's levelling is (polish review n15).
  const colour = { ...COLOUR_DEFAULTS, ...(project.export?.colour ?? {}) };
  lines.push({ id: "colour", match: colour.match, look: colour.look, grain: colour.grain });
  const srt = Boolean(project.export?.captionsSrt);
  const burn = Boolean(project.export?.captionsBurn);
  lines.push({ id: "captions", count: facts.captions, how: srt && burn ? "srt+burn" : srt ? "srt" : burn ? "burn" : "none" });
  const own = !facts.generated && !facts.clonedVoice;
  lines.push({ id: "aiTag", on: facts.clonedVoice || (!own && Boolean(project.export?.aiLabel?.embedTag)), cloned: facts.clonedVoice, own });
  if (facts.previewStale) lines.push({ id: "preview" });
  return lines;
}

/** The Export button is off only when the backend says something stops the export. Without the guide: when no shot has a clip. */
export function exportAllowed(readiness: StoryboardReadiness | null, hasClips: boolean): boolean {
  return readiness ? readiness.ready : hasClips;
}

/** With things worth fixing the button says "Export anyway"; the choice stays the user's. */
export function exportAnyway(readiness: StoryboardReadiness | null): boolean {
  return Boolean(readiness && readiness.ready && readiness.worthFixing.length > 0);
}

/** The first thing that stops the export, for the line under a disabled button. */
export function stopReason(readiness: StoryboardReadiness | null): string | null {
  return readiness && !readiness.ready && readiness.stops[0] ? exportPointText(readiness.stops[0]) : null;
}
