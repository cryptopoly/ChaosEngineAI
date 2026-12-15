/**
 * Shot variations, the pure part: a shot's takes grouped by picture (two takes with the same still hash hold the same
 * picture), the marks and actions of each tile, the placeholders of a run that is still making them, the size a
 * variation is made at by default, and the request the popover prices and starts. No React here, so every rule is
 * tested directly.
 */
import type { StoryboardEstimate } from "../../../api/storyboard";
import type {
  StoryboardBatchRecord,
  StoryboardBatchResult,
  StoryboardProject,
  StoryboardShot,
  StoryboardSize,
  StoryboardTake,
  StoryboardTakeQuality,
  VariationCount,
} from "../../../types";
import { formatDuration, formatGb } from "../../../components/RunEstimateStrip";
import { takeQualityOf, type TFn } from "../qualityText";
import { activeTakeOf, isVariationBatch } from "../storyboardLogic";

export type VariationAction = "more-stills" | "more-clips";

export const VARIATION_COUNTS: readonly VariationCount[] = [1, 2, 4];

/** A shot holds at most this many takes (`backend_service/storyboard/models.py`). */
export const MAX_TAKES = 50;

/** Four pictures, two clips: a clip costs far more. */
export function defaultCount(action: VariationAction): VariationCount {
  return action === "more-stills" ? 4 : 2;
}

// ---- grouping ----

/** One picture of a shot and the takes whose clips were made from it (same still hash), oldest first. */
export interface TakeGroup {
  /** The take that holds this picture first. */
  picture: StoryboardTake;
  /** Every take with this picture that has a clip, oldest first. */
  clips: StoryboardTake[];
  /** Takes with this picture and no clip, oldest first (the picture on its own, waiting for a clip). */
  stillOnly?: StoryboardTake[];
  /** Clips with no picture of their own (a shot that starts from text or the previous shot, or an imported clip). */
  noPicture?: boolean;
}

/** What makes two takes "the same picture": the still hash, else the still file. Null for a take with no still. */
export function pictureKey(take: StoryboardTake): string | null {
  return take.still ? (take.hashes.still ?? take.still) : null;
}

function oldestFirst(takes: readonly StoryboardTake[]): StoryboardTake[] {
  return takes
    .map((take, index) => ({ take, index }))
    .sort((a, b) => a.take.createdAt - b.take.createdAt || a.index - b.index)
    .map((entry) => entry.take);
}

/** A shot's takes grouped by picture, oldest picture first. Clips with no picture form one group of their own. */
export function takeGroups(shot: Pick<StoryboardShot, "takes">): TakeGroup[] {
  const groups = new Map<string, Required<Omit<TakeGroup, "noPicture">>>();
  const loose: StoryboardTake[] = [];
  for (const take of oldestFirst(shot.takes)) {
    const key = pictureKey(take);
    if (key === null) {
      if (take.clip) loose.push(take);
      continue;
    }
    const group = groups.get(key) ?? { picture: take, clips: [], stillOnly: [] };
    groups.set(key, group);
    (take.clip ? group.clips : group.stillOnly).push(take);
  }
  const out: TakeGroup[] = [...groups.values()];
  if (loose.length > 0) out.push({ picture: loose[0], clips: loose, stillOnly: [], noPicture: true });
  return out.sort((a, b) => a.picture.createdAt - b.picture.createdAt);
}

// ---- names ----

/**
 * Where a take sits in the Variations panel: its picture's number (0 for a clip with no picture), the number of its
 * clip in that picture's row (null for the picture on its own) and, for a picture on its own, which copy it is (a
 * picture with no clip held by two takes).
 */
export interface TakePlace {
  picture: number;
  clip: number | null;
  copy: number;
}

/** Every take's place, numbered as the panel numbers its rows and tiles. A take with no still and no clip has none. */
export function takePlaces(shot: Pick<StoryboardShot, "takes">): Map<string, TakePlace> {
  const out = new Map<string, TakePlace>();
  let pictures = 0;
  for (const group of takeGroups(shot)) {
    const picture = group.noPicture ? 0 : (pictures += 1);
    group.clips.forEach((take, i) => out.set(take.id, { picture, clip: i + 1, copy: 1 }));
    (group.stillOnly ?? []).forEach((take, i) => out.set(take.id, { picture, clip: null, copy: i + 1 }));
  }
  return out;
}

/** "Picture 2, clip 1", "Picture 3", "Picture 3, copy 2" or "Clip 2" (a shot whose clips start from no picture). */
export function takeNameText(t: TFn, place: TakePlace): string {
  const picture = t("variations.picture", { defaultValue: "Picture {n}", n: place.picture });
  if (place.clip !== null) {
    return place.picture > 0
      ? t("variations.clipOf", { defaultValue: "{picture}, clip {n}", picture, n: place.clip })
      : t("variations.clip", { defaultValue: "Clip {n}", n: place.clip });
  }
  return place.copy > 1 ? t("variations.pictureCopy", { defaultValue: "{picture}, copy {n}", picture, n: place.copy }) : picture;
}

/** The short mark on a small thumbnail: "2·1" for picture 2, clip 1; "3" for picture 3; "2" for clip 2 with no picture. */
export function takeShortName(t: TFn, place: TakePlace): string {
  if (place.clip !== null && place.picture > 0) {
    return t("variations.shortClipOf", { defaultValue: "{picture}·{clip}", picture: place.picture, clip: place.clip });
  }
  return String(place.clip ?? place.picture);
}

/** Every take's name, the same wherever a take is shown (the panel, the takes strip, the viewers, Compare). */
export function takeNames(t: TFn, shot: Pick<StoryboardShot, "takes">): (takeId: string) => string {
  const places = takePlaces(shot);
  return (takeId) => {
    const place = places.get(takeId);
    if (place) return takeNameText(t, place);
    return t("board.takes.take", { defaultValue: "Take {n}", n: shot.takes.findIndex((take) => take.id === takeId) + 1 });
  };
}

/** A variation a run is making, counted within the run for its shot: "Picture 2 of 4", "Clip 1 of 2". */
export function variationStepName(t: TFn, kind: "still" | "clip", n: number, total: number): string {
  return kind === "still"
    ? t("board.batch.pictureOf", { defaultValue: "Picture {n} of {total}", n, total })
    : t("board.batch.clipOf", { defaultValue: "Clip {n} of {total}", n, total });
}

/** Every take of a shot but the one in use: what "Discard the others" takes out. */
export function otherTakeIds(shot: StoryboardShot): string[] {
  return shot.activeTake ? shot.takes.filter((take) => take.id !== shot.activeTake).map((take) => take.id) : [];
}

// ---- what can be made ----

/** More pictures: only a shot that starts from a still it makes. */
export function canMoreStills(shot: StoryboardShot): boolean {
  return shot.startFrom === "generate" && shot.status !== "missing";
}

/**
 * More clips: a shot that starts from its own still needs a picture to start from; one that continues the previous
 * shot or starts from text makes "more clips" with no picture named. An uploaded shot makes nothing.
 */
export function canMoreClips(shot: StoryboardShot): boolean {
  if (shot.startFrom === "upload" || shot.status === "missing") return false;
  return shot.startFrom !== "generate" || shot.takes.some((take) => Boolean(take.still));
}

/** Clips are made from a picture the owner points at (a take with a still) only for a shot that makes its own still. */
export function clipsFromPicture(shot: StoryboardShot): boolean {
  return shot.startFrom === "generate";
}

/** The take More clips starts from when none is named: the take in use, if it has a picture. */
export function clipSource(shot: StoryboardShot, takeId?: string | null): StoryboardTake | null {
  if (!clipsFromPicture(shot)) return null;
  const named = takeId ? shot.takes.find((take) => take.id === takeId) : null;
  const take = named ?? activeTakeOf(shot);
  return take?.still ? take : null;
}

/** "Shot 3 has 48 takes. A shot holds 50. Discard some first." when `count` more would pass the limit. */
export function takeLimitText(t: TFn, number: number, takes: number, count: number): string | null {
  if (takes + count <= MAX_TAKES) return null;
  return t("variations.limit", {
    defaultValue: "Shot {n} has {takes} takes. A shot holds {max}. Discard some first.",
    n: number,
    takes,
    max: MAX_TAKES,
  });
}

// ---- size ----

/**
 * A recorded size is a draft when its area is at most halfway between the draft's and the film's: the backend's rule
 * (`half_is_draft` in `backend_service/storyboard/variations.py`). Null when the draft size is not known or a draft
 * is no smaller than the film here, so the take's pass decides.
 */
export function isDraftSized(
  size: StoryboardSize | null | undefined,
  target: StoryboardSize | null | undefined,
  draftSize: StoryboardSize | null | undefined,
): boolean | null {
  if (!size || !target || !draftSize) return null;
  const full = target.width * target.height;
  const draft = draftSize.width * draftSize.height;
  if (draft >= full) return null;
  return size.width * size.height <= (draft + full) / 2;
}

/**
 * The size a variation is made at unless the owner changes it: the size of what it varies, read from the sizes the
 * take recorded (a take marked final can hold a clip made at the draft size after the full size failed).
 * More clips: the source take's clip, else its still. More pictures: the take in use's still. No take: a draft.
 */
export function defaultDraft(
  shot: StoryboardShot,
  action: VariationAction,
  options: {
    takeId?: string | null;
    target?: StoryboardSize | null;
    /** The draft size (`guide.quality.draftSize`); without it the take's pass decides. */
    draftSize?: StoryboardSize | null;
    quality?: Record<string, StoryboardTakeQuality>;
  } = {},
): boolean {
  const source = action === "more-clips" ? (clipSource(shot, options.takeId) ?? activeTakeOf(shot)) : activeTakeOf(shot);
  if (!source) return true;
  const quality = takeQualityOf(source, options.quality?.[source.id]);
  const size = action === "more-clips" && source.clip ? quality.clip : quality.still ?? quality.clip;
  return isDraftSized(size, options.target, options.draftSize) ?? source.renderPass === "draft";
}

// ---- the request ----

export interface VariationRequest {
  what: VariationAction;
  shotIds: string[];
  count: VariationCount;
  /** null: each at the size of what it varies (the backend's rule). */
  draft: boolean | null;
  takeId?: string;
}

/** The body the estimate is asked with, and what Start sends: the same fields, so the time shown is the time asked. */
export function variationRequest(
  what: VariationAction,
  shotIds: string[],
  count: VariationCount,
  draft: boolean | null,
  takeId?: string | null,
): VariationRequest {
  return { what, shotIds, count, draft, ...(takeId ? { takeId } : {}) };
}

/** The arguments of `startBatch` for a request. */
export function startArgs(request: VariationRequest): [VariationAction, string[], boolean, boolean | null, { count: VariationCount; takeId?: string }] {
  return [request.what, request.shotIds, false, request.draft, { count: request.count, ...(request.takeId ? { takeId: request.takeId } : {}) }];
}

/** "About 6 min for 4. Each variation adds the same time again." */
export function variationTimeText(t: TFn, estimate: Pick<StoryboardEstimate, "seconds"> | null, total: number): string {
  const each = t("variations.timeEach", { defaultValue: "Each variation adds the same time again." });
  if (estimate?.seconds == null) return `${t("variations.timeUnknown", { defaultValue: "The time is not known until one is made." })} ${each}`;
  return `${t("variations.timeFor", { defaultValue: "About {time} for {n}.", time: formatDuration(t, estimate.seconds), n: total })} ${each}`;
}

/** "Needs about 21 GB while it runs." with the note on room, or null when the peak is not known. */
export function variationMemoryText(t: TFn, estimate: Pick<StoryboardEstimate, "peakGb" | "room"> | null): string | null {
  if (estimate?.peakGb == null) return null;
  const peak = t("variations.memory", { defaultValue: "Needs about {size} while it runs.", size: formatGb(t, estimate.peakGb) });
  if (estimate.room === "short") return `${peak} ${t("variations.memoryShort", { defaultValue: "That may not fit in the free memory now." })}`;
  if (estimate.room === "chat-unloads") {
    return `${peak} ${t("estimate.chatUnloads", { defaultValue: "The chat model is unloaded while this renders and loaded again afterwards." })}`;
  }
  return peak;
}

// ---- marks ----

/** The clip was made from another still than the one the take holds now (after Redo still only). */
export function clipBehind(take: StoryboardTake): boolean {
  const madeFrom = take.settings?.clipStill;
  return Boolean(take.clip) && typeof madeFrom === "string" && Boolean(take.hashes.still) && madeFrom !== take.hashes.still;
}

/** The newest variations run that made something for this shot. */
export function newestVariationBatch(project: Pick<StoryboardProject, "batches">, shotId: string): StoryboardBatchRecord | null {
  for (let i = project.batches.length - 1; i >= 0; i -= 1) {
    const batch = project.batches[i];
    if (isVariationBatch(batch) && batch.results.some((r) => r.shotId === shotId && r.state === "done" && r.takeId)) return batch;
  }
  return null;
}

/** Takes marked New: made by the newest variations run for this shot and not looked at yet. */
export function newTakeIds(project: Pick<StoryboardProject, "batches">, shot: StoryboardShot, seen: ReadonlySet<string>): Set<string> {
  const batch = newestVariationBatch(project, shot.id);
  const out = new Set<string>();
  if (!batch) return out;
  const takes = new Set(shot.takes.map((take) => take.id));
  for (const r of batch.results) {
    if (r.shotId === shot.id && r.state === "done" && r.takeId && takes.has(r.takeId) && !seen.has(r.takeId) && r.takeId !== shot.activeTake) {
      out.add(r.takeId);
    }
  }
  return out;
}

// ---- tiles ----

export interface VariationTile {
  kind: "picture" | "clip";
  /** The take this tile stands for. A picture whose first take has a clip is shown by that clip's tile as well. */
  take: StoryboardTake;
  /** The take is the tile's own: it can be used, discarded and compared from here. */
  own: boolean;
  /** The film uses it: the take in use (a clip), or the picture the take in use holds. */
  inFilm: boolean;
  isNew: boolean;
  behind: boolean;
  canUse: boolean;
  canDiscard: boolean;
}

export interface VariationRow {
  key: string;
  /** 1-based picture number; 0 for the clips with no picture. */
  number: number;
  group: TakeGroup;
  picture: VariationTile | null;
  clips: VariationTile[];
  /** The take in use holds this picture and no clip: the film leaves the shot out until its clip is made. */
  stillOnlyInFilm: boolean;
  /** More clips can start from this picture. */
  canMoreClips: boolean;
}

/** The panel's rows: one per picture, its clips to the right, with what each tile shows and allows. */
export function variationRows(shot: StoryboardShot, fresh: ReadonlySet<string>): VariationRow[] {
  const active = activeTakeOf(shot);
  const activeKey = active ? pictureKey(active) : null;
  const fromPicture = clipsFromPicture(shot) && shot.startFrom !== "upload" && shot.status !== "missing";
  let pictures = 0;
  return takeGroups(shot).map((group) => {
    const number = group.noPicture ? 0 : (pictures += 1);
    const key = group.noPicture ? "no-picture" : pictureKey(group.picture) ?? group.picture.id;
    const clip = (take: StoryboardTake): VariationTile => {
      const inUse = take.id === shot.activeTake;
      return { kind: "clip", take, own: true, inFilm: inUse, isNew: fresh.has(take.id), behind: clipBehind(take), canUse: !inUse, canDiscard: !inUse };
    };
    let picture: VariationTile | null = null;
    if (!group.noPicture) {
      const take = group.stillOnly?.[0] ?? group.picture;
      const own = !take.clip;
      const inUse = take.id === shot.activeTake;
      picture = {
        kind: "picture",
        take,
        own,
        inFilm: activeKey !== null && activeKey === key,
        isNew: own && fresh.has(take.id),
        behind: false,
        canUse: own && !inUse,
        canDiscard: own && !inUse,
      };
    }
    return {
      key,
      number,
      group,
      picture,
      clips: group.clips.map(clip),
      stillOnlyInFilm: Boolean(active && !active.clip && activeKey === key && !group.noPicture),
      canMoreClips: fromPicture && !group.noPicture,
    };
  });
}

// ---- a run that is still making them ----

export interface VariationPlaceholder {
  key: string;
  kind: "still" | "clip";
  /** 1-based variation number, of `total` this run makes of the shot. */
  variation: number;
  total: number;
  state: "queued" | "running" | "failed";
  result: StoryboardBatchResult;
  /** The run the step belongs to (the running one, or one waiting its turn). */
  batch: StoryboardBatchRecord;
}

/** The steps of a variations run for this shot that have no take yet: waiting, making, or failed. */
export function variationPlaceholders(batch: StoryboardBatchRecord | null | undefined, shot: StoryboardShot): VariationPlaceholder[] {
  if (!batch || !isVariationBatch(batch)) return [];
  const takes = new Set(shot.takes.map((take) => take.id));
  // Counted as the run bar and the job queue count them: every step this run has for the shot.
  const mine = batch.results.filter((result) => result.shotId === shot.id);
  const total = Math.max(mine.length, ...mine.map((result) => result.variation ?? 0));
  const out: VariationPlaceholder[] = [];
  mine.forEach((result, index) => {
    const variation = result.variation ?? index + 1;
    const open = result.state === "queued" || result.state === "running";
    // A failure stays on show until the run is read again; a done step shows as its take once the take is here.
    if (!open && result.state !== "failed") return;
    if (result.takeId && takes.has(result.takeId)) return;
    out.push({ key: `${batch.id}:${result.kind}:${variation}`, kind: result.kind, variation, total, state: result.state as VariationPlaceholder["state"], result, batch });
  });
  return out;
}

/**
 * What a variations step records besides the shared fields (`BatchResult` in `backend_service/storyboard/models.py`):
 * the take whose picture a clip starts from, and whether it is made at the draft size. Null when not recorded.
 */
export function stepSource(result: StoryboardBatchResult): { fromTake: string | null; draft: boolean | null } {
  return { fromTake: result.fromTake ?? null, draft: typeof result.draft === "boolean" ? result.draft : null };
}

/**
 * The row whose clips a "more clips" run is making: the picture of a clip it already made, else the take its steps
 * start from, else the take it was started from (remembered this session), else the take in use. Null for a "more
 * pictures" run (each makes a row).
 */
export function placeholderRowKey(shot: StoryboardShot, batch: StoryboardBatchRecord | null | undefined, startedFrom: string | null): string | null {
  if (!batch || batch.what !== "more-clips") return null;
  const byId = (id: string | null | undefined) => (id ? shot.takes.find((take) => take.id === id) ?? null : null);
  const mine = batch.results.filter((r) => r.shotId === shot.id);
  const made = mine.find((r) => r.state === "done" && byId(r.takeId));
  const named = mine.map((r) => byId(stepSource(r).fromTake)).find((take) => take !== null);
  const take = byId(made?.takeId) ?? named ?? byId(startedFrom) ?? activeTakeOf(shot);
  return (take && pictureKey(take)) ?? "no-picture";
}

export interface ShotVariationLive {
  /** Pictures or clips: a run makes one kind. */
  kind: "still" | "clip";
  /** The variation being made now, or null while this shot's steps wait. */
  making: number | null;
  total: number;
  /** Steps not started yet. */
  waiting: number;
}

/** Per shot, where a running variations run is: "Clip 2 of 4 is being made". */
export function liveVariations(batch: StoryboardBatchRecord | null | undefined): Map<string, ShotVariationLive> {
  const live = new Map<string, ShotVariationLive>();
  if (!batch || !isVariationBatch(batch) || (batch.state !== "running" && batch.state !== "queued")) return live;
  const counts = new Map<string, number>();
  for (const result of batch.results) {
    const index = (counts.get(result.shotId) ?? 0) + 1;
    counts.set(result.shotId, index);
    const entry = live.get(result.shotId) ?? { kind: result.kind, making: null, total: 0, waiting: 0 };
    entry.total += 1;
    if (result.state === "running") entry.making = result.variation ?? index;
    if (result.state === "queued") entry.waiting += 1;
    live.set(result.shotId, entry);
  }
  for (const [shotId, entry] of live) if (entry.making === null && entry.waiting === 0) live.delete(shotId);
  return live;
}

/** The card's line for a running variations run, or null: "Clip 2 of 4 is being made", counted as the run bar and
 *  the panel count it. */
export function liveVariationText(t: TFn, live: ShotVariationLive | null | undefined): string | null {
  if (!live) return null;
  if (live.making !== null) {
    return t("variations.live.makingNamed", {
      defaultValue: "{name} is being made",
      name: variationStepName(t, live.kind, live.making, live.total),
    });
  }
  return t("variations.live.waiting", {
    defaultValue: "{n, plural, one {# variation waits its turn} other {# variations wait their turn}}",
    n: live.waiting,
  });
}

// ---- several shots ----

/** The shots a request for several shots covers: the ones asked for (every shot when none), unlocked, that it works on. */
export function variationShotIds(shots: readonly StoryboardShot[], action: VariationAction, asked: readonly string[]): string[] {
  const pool = asked.length > 0 ? shots.filter((shot) => asked.includes(shot.id)) : shots;
  return pool
    .filter((shot) => !shot.locked && (action === "more-stills" ? canMoreStills(shot) : canMoreClips(shot) && (!clipsFromPicture(shot) || Boolean(activeTakeOf(shot)?.still))))
    .map((shot) => shot.id);
}
