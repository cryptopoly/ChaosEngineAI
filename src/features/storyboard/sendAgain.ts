/**
 * A change refused because the project moved on (SF-03): may it be sent once more at the new revision? Yes when what it is
 * about is still there and nobody else changed that meanwhile. A run saves every picture and clip it finishes, and each
 * save raises the revision; without this, a click made just before one was lost.
 */
import type { StoryboardOpArgs, StoryboardOpName, StoryboardProject } from "../../types";
import { CAST_OUT } from "../../types/storyboard";

type Thing = Record<string, unknown>;

/** What runs write by themselves: on the project, on its shots and on its references. */
const RUNS = new Set(["revision", "batches", "undoStack", "redoStack", "takes", "activeTake", "status", "redo", "candidates"]);

/** The fields these changes are about, where their arguments do not name them. The marks on a take are about the take in use. */
const FIELDS: Partial<Record<StoryboardOpName, string[]>> = {
  lock: ["locked"], set_clip_size: ["clipSize"], set_end_image: ["endImage"], set_vocal_clip: ["vocalClip"], clear_vocals: ["vocalClip"],
  set_lines: ["lines"], set_shot_cast: ["referenceImages", CAST_OUT], discard_candidates: ["candidates"],
  pick_take: ["activeTake"], remove_takes: ["activeTake"], import_take: ["activeTake"], mark_redo: ["activeTake", "redo"], set_kept: ["activeTake", "kept"],
};
/** Changes that name fields of one part of the project. */
const PARTS: Partial<Record<StoryboardOpName, keyof StoryboardProject>> = { set_plan: "plan", edit_song: "song", set_flow: "flow", set_brand: "brand" };
/** Changes that count on which shots there are, in which order. */
const ORDER: StoryboardOpName[] = ["reorder", "add_shot", "add_media", "board_add_shot"];
/** Changes of the captions as a whole. */
const CAPTIONS: StoryboardOpName[] = ["set_captions", "add_caption"];
const IDS = ["shotId", "shotIds", "refId", "clipId", "captionId"];

const text = (value: unknown) => JSON.stringify(value, (key, inner) => (RUNS.has(key) ? undefined : inner)) ?? "";
/** `keys` of `of`; all of it when it does not have one of them (a new picture, for example). */
const parts = (of: unknown, keys: string[]) => {
  const thing = (of ?? {}) as Thing;
  return keys.every((key) => key in thing) ? keys.map((key) => [thing[key]]) : thing;
};

/** What a change is about, as the project has it; null when that is gone. */
function about<K extends StoryboardOpName>(project: StoryboardProject, name: K, given: StoryboardOpArgs[K]): string | null {
  const args = given as Thing;
  if (name === "edit_project") {
    const { defaults, export: film, ...own } = args as { defaults?: Thing; export?: Thing };
    return text([parts(project, Object.keys(own)), parts(project.defaults, Object.keys(defaults ?? {})), parts(project.export, Object.keys(film ?? {}))]);
  }
  const part = PARTS[name];
  // Which step is open is not a change another window can stand in the way of.
  if (part) return text(parts(project[part], Object.keys(args).filter((key) => key !== "step")));
  if (ORDER.includes(name)) return text(project.shots.map((shot) => shot.id));
  if (CAPTIONS.includes(name)) return text(project.captions);
  const lengths = name === "set_lengths" ? Object.keys((args as StoryboardOpArgs["set_lengths"]).seconds) : null;
  const ids = lengths ?? (name === "set_clip_size" && !args.shotIds ? project.shots.map((shot) => shot.id) : IDS.flatMap((key) => (args[key] ?? []) as string | string[]));
  if (ids.length === 0) return text(project);
  const { characters, places, styles } = project.references;
  const all = [...project.shots, ...characters, ...(places ?? []), ...(styles ?? []), ...project.audio, ...project.captions] as Array<{ id: string }>;
  const found = ids.map((id) => all.find((one) => one.id === id));
  if (found.some((one) => !one)) return null;
  const keys = lengths ? ["seconds"] : FIELDS[name] ?? (name.startsWith("edit_") ? Object.keys(args).filter((key) => !IDS.includes(key)) : null);
  return text(keys ? found.map((one) => parts(one, keys)) : found);
}

export function sendAgain<K extends StoryboardOpName>(before: StoryboardProject, now: StoryboardProject, name: K, args: StoryboardOpArgs[K]): boolean {
  const then = about(before, name, args);
  return then !== null && then === about(now, name, args);
}

/** Nothing but a run's own results differs, and Undo and Redo would replay the same step. */
export function onlyRunsDiffer(before: StoryboardProject, now: StoryboardProject): boolean {
  return text(before) === text(now) && String(before.undoStack) === String(now.undoStack) && String(before.redoStack) === String(now.redoStack);
}
