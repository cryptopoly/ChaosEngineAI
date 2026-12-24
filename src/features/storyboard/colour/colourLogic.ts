/**
 * The colour finish's settings (B1490, `backend_service/storyboard/colour.py`): defaults for projects saved before
 * it, and the `edit_project` patches the Colour group sends. The backend merges `export.colour` key by key.
 */
import type {
  StoryboardColourGrain,
  StoryboardColourLook,
  StoryboardColourMatch,
  StoryboardColourSettings,
  StoryboardProject,
} from "../../../types";

export const COLOUR_MATCHES: StoryboardColourMatch[] = ["off", "light", "medium", "strong"];
export const COLOUR_LOOKS: StoryboardColourLook[] = ["none", "warm", "cool", "film", "vivid"];
export const COLOUR_GRAINS: StoryboardColourGrain[] = ["off", "fine", "medium"];

export const COLOUR_DEFAULTS: StoryboardColourSettings = { match: "medium", look: "none", grain: "fine", shotRefs: {}, shotsOff: [] };

/** What a new project of this kind starts with: the clip editor matches no colours, a person's own clips stay as they are. */
export function colourDefaults(project: StoryboardProject): StoryboardColourSettings {
  return project.editor ? { ...COLOUR_DEFAULTS, match: "off" } : COLOUR_DEFAULTS;
}

export function colourOf(project: StoryboardProject): StoryboardColourSettings {
  return { ...COLOUR_DEFAULTS, ...(project.export.colour ?? {}) };
}

/** How many of match, look and grain differ from the defaults (the group's "changed" mark). */
export function colourChanged(settings: StoryboardColourSettings, defaults = COLOUR_DEFAULTS): number {
  return (["match", "look", "grain"] as const).filter((key) => settings[key] !== defaults[key]).length
    + (Object.keys(settings.shotRefs).length > 0 || settings.shotsOff.length > 0 ? 1 : 0);
}

export function colourPatch(change: Partial<StoryboardColourSettings>): { export: { colour: Partial<StoryboardColourSettings> } } {
  return { export: { colour: change } };
}

/** A shot's reference choice: "auto" (its scene's first shot), "off" (not matched) or another shot's id. */
export type ShotMatchChoice = "auto" | "off" | string;

export function shotChoice(settings: StoryboardColourSettings, shotId: string): ShotMatchChoice {
  if (settings.shotsOff.includes(shotId)) return "off";
  return settings.shotRefs[shotId] ?? "auto";
}

export function shotChoicePatch(settings: StoryboardColourSettings, shotId: string, choice: ShotMatchChoice) {
  const shotRefs = { ...settings.shotRefs };
  delete shotRefs[shotId];
  const shotsOff = settings.shotsOff.filter((id) => id !== shotId);
  if (choice === "off") shotsOff.push(shotId);
  else if (choice !== "auto") shotRefs[shotId] = choice;
  return colourPatch({ shotRefs, shotsOff });
}

/** "Shot 3" or "Shot 3 · Harbour at dawn", by the shot's place in the project. */
export function shotName(project: StoryboardProject, shotId: string, shotWord: (n: number) => string): string {
  const index = project.shots.findIndex((shot) => shot.id === shotId);
  const base = shotWord(index + 1);
  const title = index >= 0 ? project.shots[index].title?.trim() : "";
  return title ? `${base} · ${title}` : base;
}
