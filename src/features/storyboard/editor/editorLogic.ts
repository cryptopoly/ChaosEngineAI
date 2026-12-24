/**
 * The Editor's rules (D0224), with no React: which files it takes, the clip order after a drag, where a split
 * falls in a clip's source, the light preview copies swapped into the rough cut, and the small number formats.
 */
import type { StoryboardAudioClip, StoryboardProject, StoryboardShot, StoryboardShotSpan } from "../../../types";
import type { StoryboardProxy } from "../../../api/storyboard";
import type { CutPiece, RoughCut } from "../preview/roughCutLogic";

export type MediaKind = "video" | "image" | "audio";

/** What the backend accepts (`storyboard/media.py`), by extension. */
export const MEDIA_EXTENSIONS: Record<MediaKind, readonly string[]> = {
  video: ["mp4", "mov", "m4v", "webm", "mkv"],
  image: ["png", "jpg", "jpeg", "webp"],
  audio: ["mp3", "wav", "m4a", "aac", "flac", "ogg"],
};

export const ALL_MEDIA_EXTENSIONS: string[] = [...MEDIA_EXTENSIONS.video, ...MEDIA_EXTENSIONS.image, ...MEDIA_EXTENSIONS.audio];

/** The `accept` list of the browser's file input. */
export const MEDIA_ACCEPT = ALL_MEDIA_EXTENSIONS.map((ext) => `.${ext}`).join(",");

/** A clip shorter than this cannot be split off (the backend's own floor is 0.04 s). */
export const MIN_PART_S = 0.1;
/** A held picture's parts last at least this long (a shot's shortest length). */
export const MIN_PICTURE_S = 0.5;

export function mediaKindOf(name: string): MediaKind | null {
  const ext = name.toLowerCase().split(".").pop() ?? "";
  for (const kind of Object.keys(MEDIA_EXTENSIONS) as MediaKind[]) {
    if (MEDIA_EXTENSIONS[kind].includes(ext)) return kind;
  }
  return null;
}

/** Splits dropped or picked names into the ones the Editor takes and the ones it does not. */
export function sortFiles<T extends { name: string }>(files: readonly T[]): { usable: T[]; refused: T[] } {
  const usable: T[] = [];
  const refused: T[] = [];
  for (const file of files) (mediaKindOf(file.name) ? usable : refused).push(file);
  return { usable, refused };
}

/** The order after moving the item at `from` to position `to` (the ids in a new array). */
export function moveId(ids: readonly string[], from: number, to: number): string[] {
  const next = [...ids];
  if (from < 0 || from >= next.length) return next;
  const [item] = next.splice(from, 1);
  next.splice(Math.max(0, Math.min(to, next.length)), 0, item);
  return next;
}

/** Whether a reorder changes anything. */
export function sameOrder(a: readonly string[], b: readonly string[]): boolean {
  return a.length === b.length && a.every((id, i) => id === b[i]);
}

/**
 * The second of the clip's source (a picture: of its length) that is on screen at film time `t`, when a split there
 * leaves two usable parts; null when `t` is outside the shot or too close to an end.
 */
export function splitPoint(span: StoryboardShotSpan, shot: Pick<StoryboardShot, "speed" | "holdStill">, t: number): number | null {
  if (t <= span.start || t >= span.end) return null;
  const at = span.source_in + (t - span.start) * (shot.holdStill ? 1 : shot.speed || 1);
  const floor = shot.holdStill ? MIN_PICTURE_S : MIN_PART_S;
  if (at - span.source_in < floor || span.source_out - at < floor) return null;
  return Math.round(at * 1000) / 1000;
}

/** Where a clip may start and end in its file: the two never cross and leave at least `MIN_PART_S` (VID-14). */
export function trimRange(trimIn: number, trimOut: number | null, end: number): { startMax: number; endMin: number } {
  const last = Math.min(trimOut ?? end, end);
  return {
    startMax: Math.max(0, Math.floor((last - MIN_PART_S) * 100 + 1e-6) / 100),
    endMin: Math.min(end, Math.ceil((trimIn + MIN_PART_S) * 100 - 1e-6) / 100),
  };
}

/** What a number field does with the typed text: the number it settles on, and whether that is not the one typed. */
export function settleNumber(text: string, value: number, min: number, max: number): { value: number; moved: boolean } {
  const typed = text.trim() === "" ? NaN : Number(text);
  if (!Number.isFinite(typed) || typed === value) return { value, moved: false };
  const next = Math.max(min, Math.min(max, typed));
  return { value: next, moved: next !== typed };
}

/** The shot on screen at film time `t` (the later one during a crossfade), or null. */
export function shotAt(spans: readonly StoryboardShotSpan[], t: number): StoryboardShotSpan | null {
  let found: StoryboardShotSpan | null = null;
  for (const span of spans) if (t >= span.start && t < span.end) found = span;
  return found ?? (spans.length && t >= spans[spans.length - 1].end ? spans[spans.length - 1] : null);
}

/** The active take's clip of each shot: the files that may need a preview copy. */
export function shotClips(project: StoryboardProject): string[] {
  const clips: string[] = [];
  for (const shot of project.shots) {
    const take = shot.takes.find((t) => t.id === shot.activeTake);
    if (take?.clip && !clips.includes(take.clip)) clips.push(take.clip);
  }
  return clips;
}

/** True while a clip's preview copy is still being made (or not asked about yet): the player waits for it. */
export function waitsForCopy(clip: string, proxies: Record<string, StoryboardProxy> | null): boolean {
  if (proxies === null) return true;
  const entry = proxies[clip];
  return entry !== undefined && (entry.state === "pending" || entry.state === "running");
}

/** Any copy still being made: keep asking. */
export function copiesPending(proxies: Record<string, StoryboardProxy> | null): boolean {
  return proxies !== null && Object.values(proxies).some((entry) => entry.state === "pending" || entry.state === "running");
}

/**
 * The rough cut with each clip's light copy in place of the clip (picture and its own sound), and the clips still
 * waiting for a copy left blank and silent so a big original is never loaded. Returns the cut and the shots waiting.
 */
export function withPreviewCopies(cut: RoughCut, proxies: Record<string, StoryboardProxy> | null): { cut: RoughCut; waiting: Set<string> } {
  const waiting = new Set<string>();
  const swap = new Map<string, string>();
  const pieces: CutPiece[] = cut.pieces.map((piece) => {
    if (piece.media.kind !== "clip") return piece;
    const clip = piece.media.clip;
    if (waitsForCopy(clip, proxies)) {
      waiting.add(piece.shotId);
      return { ...piece, media: { kind: "none" } };
    }
    const copy = proxies?.[clip]?.state === "ready" ? proxies[clip].proxy : null;
    if (!copy) return piece;
    swap.set(clip, copy);
    return { ...piece, media: { ...piece.media, clip: copy } };
  });
  const sounds = cut.sounds
    .filter((sound) => !(sound.kind === "native" && waiting.has(sound.id.slice("native:".length))))
    .map((sound) => (sound.kind === "native" && swap.has(sound.path) ? { ...sound, path: swap.get(sound.path) as string } : sound));
  return { cut: { ...cut, pieces, sounds }, waiting };
}

/** The music clips, in the order they play. */
export function musicClips(project: StoryboardProject): StoryboardAudioClip[] {
  return project.audio.filter((clip) => clip.kind === "music").sort((a, b) => (a.start ?? 0) - (b.start ?? 0));
}

/** "1:05.2" for seconds (tenths shown under ten minutes). */
export function formatClock(seconds: number): string {
  const s = Math.max(0, Number.isFinite(seconds) ? seconds : 0);
  const minutes = Math.floor(s / 60);
  const rest = s - minutes * 60;
  const text = minutes >= 10 ? Math.floor(rest).toString().padStart(2, "0") : rest.toFixed(1).padStart(4, "0");
  return `${minutes}:${text}`;
}

/** A gain in dB as a 0 to 100 slider position (0 is silent, 100 is the clip as it is: 0 dB). */
export function dbToPercent(db: number): number {
  if (!Number.isFinite(db) || db <= -60) return 0;
  return Math.round(Math.min(1, Math.pow(10, db / 20)) * 100);
}

export function percentToDb(percent: number): number {
  if (percent <= 0) return -60;
  return Math.max(-60, Math.min(0, Math.round(20 * Math.log10(percent / 100) * 10) / 10));
}

/** A name for the next variant that is not taken yet: "Holiday 2", "Holiday 3", ... */
export function nextVariantName(base: string, taken: readonly string[]): string {
  const root = base.replace(/\s+\d+$/, "").trim() || base;
  for (let n = 2; n < 1000; n += 1) {
    const name = `${root} ${n}`;
    if (!taken.includes(name)) return name;
  }
  return `${root} copy`;
}
