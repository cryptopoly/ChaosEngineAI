/**
 * The shot editor's "More" group (D0178): seed, shot sound level, trims and speed, the values most shots keep. These
 * rules say what each one is when nobody changed it, how many differ (the group's "N changed" mark) and what Reset
 * puts back. No React here so the rules are unit-tested directly.
 */
import type { StoryboardProject } from "../../types";
import { CLIP_SOUND_MUTED_DB, CLIP_SOUND_ON_DB, hasSong } from "./mixer/clipSound";
import type { ShotDraft } from "./storyboardLogic";

export const SHOT_MORE_KEYS = ["seed", "nativeSoundDb", "trimIn", "trimOut", "speed"] as const;
export type ShotMoreKey = (typeof SHOT_MORE_KEYS)[number];

/** A new shot's values: a random seed, the whole take at normal speed, its own sound at 0 dB (muted under a song). */
export function shotMoreDefaults(project: Pick<StoryboardProject, "song">): Pick<ShotDraft, ShotMoreKey> {
  return {
    seed: "",
    nativeSoundDb: String(hasSong(project) ? CLIP_SOUND_MUTED_DB : CLIP_SOUND_ON_DB),
    trimIn: "0",
    trimOut: "",
    speed: "1",
  };
}

/** The value as the backend reads it: empty text is "none", a number is compared as a number ("1.0" is "1"). */
function valueOf(text: string): number | null {
  const trimmed = text.trim();
  if (trimmed === "") return null;
  const value = Number(trimmed);
  return Number.isFinite(value) ? value : Number.NaN;
}

/** How many of the group's values differ from a new shot's. */
export function shotMoreChanged(draft: Pick<ShotDraft, ShotMoreKey>, defaults: Pick<ShotDraft, ShotMoreKey>): number {
  return SHOT_MORE_KEYS.filter((key) => !Object.is(valueOf(draft[key]), valueOf(defaults[key]))).length;
}

/** The draft with the group's values put back to a new shot's (the user still saves). */
export function shotMoreReset<T extends Pick<ShotDraft, ShotMoreKey>>(draft: T, defaults: Pick<ShotDraft, ShotMoreKey>): T {
  return { ...draft, ...defaults };
}
