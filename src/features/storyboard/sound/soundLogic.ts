/**
 * Film sound layers (B1491), pure: the sound settings with their defaults, the layers the card shows, and which
 * shots have music muted in their own sound (the same reading as `clip_sound.music_muted`).
 */
import { lineCarried } from "../voices/voicesLogic";
import type { StoryboardAudioClip, StoryboardProject, StoryboardShot, StoryboardSoundSettings } from "../../../types";

export const SOUND_DEFAULTS: StoryboardSoundSettings = {
  levelClips: true, duckDb: 10, ambience: true, dialogueDb: 0, clipDb: 0, ambienceDb: 0, musicDb: 0,
};

export const LAYER_MIN_DB = -24;
export const LAYER_MAX_DB = 12;
export const DUCK_CHOICES = [0, 6, 10, 14] as const;

export type LayerKey = "dialogueDb" | "clipDb" | "ambienceDb" | "musicDb";
/** Top to bottom, as they sit in the mix. */
export const LAYERS: LayerKey[] = ["dialogueDb", "clipDb", "ambienceDb", "musicDb"];

export function soundSettings(project: Pick<StoryboardProject, "export">): StoryboardSoundSettings {
  return { ...SOUND_DEFAULTS, ...(project.export.sound ?? {}) };
}

export function clampLayer(db: number): number {
  return Math.min(LAYER_MAX_DB, Math.max(LAYER_MIN_DB, Math.round(db)));
}

/** "+3 dB", "0 dB", "-6 dB". */
export function dbText(db: number): string {
  return `${db > 0 ? "+" : ""}${db} dB`;
}

/** The clip's own sound has music in it: "muted" in the film, "kept" by the owner, or null (none found). */
export function clipMusic(shot: Pick<StoryboardShot, "takes" | "activeTake" | "keepClipMusic"> & Partial<Pick<StoryboardShot, "lines">>): "muted" | "kept" | null {
  const take = shot.takes.find((t) => t.id === shot.activeTake);
  if (!take?.sound?.music || take.origin === "upload") return null;
  if (saysLines(shot)) return null; // D0260: a clip that says its own lines is the dialogue, never muted
  return shot.keepClipMusic ? "kept" : "muted";
}

/** How many ambience beds the project has. */
export function bedCount(project: Pick<StoryboardProject, "audio">): number {
  return project.audio.filter((clip) => clip.role === "ambience").length;
}

const LEVEL_TARGET_DB = -24;
const SPEECH_TARGET_DB = -14; // a clip that says its own lines sits at the spoken lines' level (D0260)

/** The clip in use says at least one of its shot's lines itself (`clip_sound.says_lines`). */
function saysLines(shot: Pick<StoryboardShot, "takes" | "activeTake"> & Partial<Pick<StoryboardShot, "lines">>): boolean {
  return (shot.lines ?? []).some((line) => lineCarried(shot, line));
}
const MAX_BOOST_DB = 12;
const MAX_CUT_DB = 24;
const PEAK_CEILING_DB = -1;

/** The dB that levels a clip's own sound (`clip_sound.level_gain`); 0 when it was not measured. */
export function levelGainDb(sound: { rmsDb: number | null; peakDb: number | null } | null | undefined, target = LEVEL_TARGET_DB): number {
  if (!sound || sound.rmsDb === null) return 0;
  let gain = Math.min(Math.max(target - sound.rmsDb, -MAX_CUT_DB), MAX_BOOST_DB);
  if (sound.peakDb !== null) gain = Math.min(gain, Math.max(PEAK_CEILING_DB - sound.peakDb, -MAX_CUT_DB));
  return Math.round(gain * 10) / 10;
}

/** The gain the film gives a shot's own sound (`clip_sound.native_db` plus the clip layer); -Infinity is muted. */
export function nativeDbFor(project: Pick<StoryboardProject, "export">, shot: StoryboardShot): number {
  if (clipMusic(shot) === "muted") return -Infinity;
  const sound = soundSettings(project);
  const base = shot.nativeSoundDb;
  if (base <= -60) return base;
  const take = shot.takes.find((t) => t.id === shot.activeTake);
  const target = saysLines(shot) ? SPEECH_TARGET_DB : LEVEL_TARGET_DB;
  return base + (sound.levelClips ? levelGainDb(take?.sound, target) : 0) + sound.clipDb;
}

/** A lane clip's gain plus its layer's volume (`timeline.layer_gain`). */
export function layerGainDb(project: Pick<StoryboardProject, "export">, clip: StoryboardAudioClip): number {
  const sound = soundSettings(project);
  const extra = clip.kind === "voice" ? sound.dialogueDb : clip.role === "ambience" ? sound.ambienceDb
    : clip.kind === "music" ? sound.musicDb : 0;
  return clip.gainDb + extra;
}
