/**
 * The Pictures and Clips steps, the pure part (WP5). A shot's pictures and clips are its takes, grouped by picture
 * as the Variations panel groups them (`variations/variationsLogic.ts`): the picked picture is the picture of the take
 * in use, and the picked clip is the take in use when it has one. Pictures are always made with the film's picture
 * model at the film's size (`draft: false`); a clip is made at the shot's own size (`Shot.clipSize`). Times come from
 * the estimate route, one request per kind and size, shared out over the shots. No React here.
 */
import type { StoryboardEstimate } from "../../../../api/storyboard";
import type {
  StoryboardBatchRecord,
  StoryboardBatchResult,
  StoryboardClipSize,
  StoryboardProject,
  StoryboardQuality,
  StoryboardShot,
  StoryboardTake,
  StoryboardTakeQuality,
  VariationCount,
} from "../../../../types";
import { activeTakeOf, isVariationBatch } from "../../storyboardLogic";
import { isDraftSized, pictureKey, takeGroups, takePlaces, type TakeGroup } from "../../variations/variationsLogic";

export type SizeKind = StoryboardClipSize;

export const VARIATION_CHOICES: readonly VariationCount[] = [1, 2, 4];

// ---- what a shot can have ----

/** The shot makes its own picture (the others start from text, the shot before, or an upload). */
export function makesPicture(shot: Pick<StoryboardShot, "startFrom">): boolean {
  return shot.startFrom === "generate";
}

const NONE: ReadonlySet<string> = new Set();

/**
 * What the shot has in the film but whose file is gone (ST-7). `missing` (`store.check_media`) says what it plays is
 * gone: its clip, or its picture when it has no clip. `gone`: the shots whose picture is gone too (`useLostPictures`).
 */
export function lostFiles(shot: StoryboardShot, gone: ReadonlySet<string> = NONE): { clip: boolean; picture: boolean } {
  if (shot.status !== "missing") return { clip: false, picture: false };
  const clip = Boolean(activeTakeOf(shot)?.clip);
  return { clip, picture: !clip || gone.has(shot.id) };
}

/** What the shot plays is the owner's own footage: when its file is gone it is found again, never made (ST-7). */
export function ownFootage(shot: StoryboardShot): boolean {
  const take = activeTakeOf(shot);
  return shot.startFrom === "upload" || (Boolean(take?.clip) && take?.origin === "upload");
}

/** Words to make a picture from: a shot with none is left out of Make (the Shots step says so). */
export function hasWords(shot: Pick<StoryboardShot, "stillPrompt" | "motionPrompt">): boolean {
  return Boolean(shot.stillPrompt.trim() || shot.motionPrompt.trim());
}

/** Any take of the shot holds a picture. */
export function hasAnyPicture(shot: Pick<StoryboardShot, "takes">): boolean {
  return shot.takes.some((take) => Boolean(take.still));
}

/** Shots "Make every missing picture" works on: they make their own picture, have words, and have no picture yet, or
 *  lost the file of the one in the film. */
export function missingPictureIds(shots: readonly StoryboardShot[], gone?: ReadonlySet<string>): string[] {
  return shots
    .filter((s) => makesPicture(s) && !s.locked && hasWords(s) && (!hasAnyPicture(s) || lostFiles(s, gone).picture))
    .map((s) => s.id);
}

/**
 * The Pictures step counts a shot done when it has a picture in the film, or needs none (`stages.has_picture`). A clip
 * made here is not a picture; the owner's own clip is their footage, so it counts.
 */
export function hasPictureInFilm(shot: StoryboardShot, gone?: ReadonlySet<string>): boolean {
  if (shot.startFrom === "text" || shot.startFrom === "previous-shot") return true;
  const take = activeTakeOf(shot);
  return Boolean(pickedPicture(shot, gone) || (take?.clip && take.origin === "upload"));
}

// ---- pictures ----

export interface PictureChoice {
  /** The picture's key (its still hash): two takes with the same key hold the same picture. */
  key: string;
  /** 1-based, oldest first, as the Variations panel numbers them. */
  number: number;
  /** The take that stands for this picture: its take with no clip, else its first take. */
  take: StoryboardTake;
  /** The take a pick puts in the film. */
  pickTake: string;
  picked: boolean;
  /** Clips made from this picture. */
  clips: number;
  /** Made at the draft size (an older project's draft picture); null when not known. */
  draft: boolean;
}

/** The picture a pick puts in the film: the take holding it with no clip, else its newest clip, else its first take. */
export function pickTakeOf(group: TakeGroup, activeTake: string | null): string {
  const all = [group.picture, ...group.clips, ...(group.stillOnly ?? [])];
  const inUse = all.find((take) => take.id === activeTake);
  if (inUse) return inUse.id;
  return group.stillOnly?.[0]?.id ?? group.clips[group.clips.length - 1]?.id ?? group.picture.id;
}

/** Whether a take's still is a draft-size picture (an older project's fast draft), by size, else its pass. */
export function stillIsDraft(take: StoryboardTake, label: StoryboardTakeQuality | undefined, quality: Pick<StoryboardQuality, "target" | "draftSize"> | null | undefined): boolean {
  if (label?.stillSize) return label.stillSize === "draft";
  const known = isDraftSized(label?.still ?? null, quality?.target ?? null, quality?.draftSize ?? null);
  return known ?? take.renderPass === "draft";
}

/** The shot's pictures, oldest first. */
export function pictureChoices(shot: StoryboardShot, quality?: Pick<StoryboardQuality, "target" | "draftSize" | "takes"> | null): PictureChoice[] {
  const active = activeTakeOf(shot);
  const activeKey = active ? pictureKey(active) : null;
  const labels = quality?.takes?.[shot.id] ?? {};
  return takeGroups(shot)
    .filter((group) => !group.noPicture)
    .map((group, index) => {
      const take = group.stillOnly?.[0] ?? group.picture;
      const key = pictureKey(group.picture) ?? group.picture.id;
      return {
        key,
        number: index + 1,
        take,
        pickTake: pickTakeOf(group, shot.activeTake),
        picked: activeKey !== null && activeKey === key,
        clips: group.clips.length,
        draft: stillIsDraft(take, labels[take.id], quality),
      };
    });
}

/** The take holding the picked picture, or null: also when its file is gone, since no clip can start from it. */
export function pickedPicture(shot: StoryboardShot, gone?: ReadonlySet<string>): StoryboardTake | null {
  const take = activeTakeOf(shot);
  return take?.still && !lostFiles(shot, gone).picture ? take : null;
}

// ---- clips ----

export interface ClipChoice {
  take: StoryboardTake;
  /** 1-based over the shot's clips, oldest first. */
  number: number;
  /** The number of the picture it was made from; 0 for a clip with no picture (text, the shot before, an import). */
  picture: number;
  /** In the film: the take in use. */
  picked: boolean;
  /** Made from the picked picture. */
  fromPicked: boolean;
  size: SizeKind;
  /** Its own size when it was made at the full size of a smaller film (D0306), else null. */
  smaller?: { width: number; height: number } | null;
}

/** A clip's size: the backend's label by size, else the recorded size against the draft size, else its pass. */
export function clipSizeOfTake(take: StoryboardTake, label: StoryboardTakeQuality | undefined, quality: Pick<StoryboardQuality, "target" | "draftSize" | "draftClipSize"> | null | undefined): SizeKind {
  if (label?.clipSize) return label.clipSize;
  const draft = quality?.draftClipSize ?? quality?.draftSize ?? null;
  const known = isDraftSized(label?.clip ?? null, quality?.target ?? null, draft);
  return (known ?? take.renderPass === "draft") ? "draft" : "full";
}

/** Every clip of the shot, oldest first, with the picture it was made from. */
export function clipChoices(shot: StoryboardShot, quality?: Pick<StoryboardQuality, "target" | "draftSize" | "draftClipSize" | "takes"> | null): ClipChoice[] {
  const places = takePlaces(shot);
  const active = activeTakeOf(shot);
  const activeKey = active ? pictureKey(active) : null;
  const labels = quality?.takes?.[shot.id] ?? {};
  return [...shot.takes]
    .filter((take) => Boolean(take.clip))
    .map((take, index) => ({ take, index }))
    .sort((a, b) => a.take.createdAt - b.take.createdAt || a.index - b.index)
    .map(({ take }, i) => ({
      take,
      number: i + 1,
      picture: places.get(take.id)?.picture ?? 0,
      picked: take.id === shot.activeTake,
      fromPicked: activeKey !== null && pictureKey(take) === activeKey,
      size: clipSizeOfTake(take, labels[take.id], quality),
      smaller: labels[take.id]?.smaller ? labels[take.id].clip : null,
    }));
}

/** Every picture and clip made for these shots: what leaves the film when they are written again (ST-8). */
export function madeCounts(shots: readonly StoryboardShot[]): { pictures: number; clips: number } {
  return shots.reduce(
    (sum, shot) => ({ pictures: sum.pictures + pictureChoices(shot).length, clips: sum.clips + clipChoices(shot).length }),
    { pictures: 0, clips: 0 },
  );
}

/** The size a shot's clips are made at. */
export function shotSize(shot: Pick<StoryboardShot, "clipSize">): SizeKind {
  return shot.clipSize ?? "draft";
}

/** The size every shot is at, or null when they differ (or there are none). */
export function allSize(shots: readonly Pick<StoryboardShot, "clipSize">[]): SizeKind | null {
  if (shots.length === 0) return null;
  const first = shotSize(shots[0]);
  return shots.every((shot) => shotSize(shot) === first) ? first : null;
}

/**
 * A clip can be made for the shot: from its picked picture when it makes its own, else from text or the shot before.
 * Uploads and locked shots get none.
 */
export function canMakeClip(shot: StoryboardShot, gone?: ReadonlySet<string>): boolean {
  if (shot.startFrom === "upload" || shot.locked) return false;
  return makesPicture(shot) ? pickedPicture(shot, gone) !== null : true;
}

/** The shot has a clip in the film, and its file is there. */
export function hasClipInFilm(shot: StoryboardShot): boolean {
  return Boolean(activeTakeOf(shot)?.clip) && !lostFiles(shot).clip;
}

/** Shots "Make every missing clip" works on: a clip can be made and none is in the film. Lost footage is not one. */
export function missingClipIds(shots: readonly StoryboardShot[], gone?: ReadonlySet<string>): string[] {
  return shots.filter((shot) => canMakeClip(shot, gone) && !hasClipInFilm(shot) && !ownFootage(shot)).map((shot) => shot.id);
}

/** Shot ids split by the size their clips are made at (each size is its own run). */
export function bySize(shots: readonly StoryboardShot[], ids: readonly string[]): Record<SizeKind, string[]> {
  const out: Record<SizeKind, string[]> = { draft: [], full: [] };
  for (const shot of shots) if (ids.includes(shot.id)) out[shotSize(shot)].push(shot.id);
  return out;
}

/** Shots set to Full size whose clip in the film is a draft (the backend's list, else worked out here). */
export function smallClipIds(shots: readonly StoryboardShot[], quality?: Pick<StoryboardQuality, "smallClips" | "target" | "draftSize" | "draftClipSize" | "takes"> | null): string[] {
  if (quality?.smallClips) return quality.smallClips;
  return shots
    .filter((shot) => {
      if (shotSize(shot) !== "full") return false;
      const take = activeTakeOf(shot);
      return Boolean(take?.clip) && clipSizeOfTake(take!, quality?.takes?.[shot.id]?.[take!.id], quality) === "draft";
    })
    .map((shot) => shot.id);
}

// ---- references ----

export interface RefChip {
  id: string;
  kind: "style" | "character" | "place";
  name: string;
  /** The picture the shot uses (the reference's first), or null: then it goes in as words only. */
  image: { rel: string; hash: string | null } | null;
}

/**
 * The references a shot's picture uses, as the backend picks them (`cast.effective_references`, `style.styles_in_use`):
 * the film's style, then the shot's ticked characters and places, then every character in every shot it keeps.
 */
export function shotReferences(project: Pick<StoryboardProject, "references" | "brand">, shot: Pick<StoryboardShot, "referenceImages"> & { castOut?: string[] }): RefChip[] {
  const chip = (kind: RefChip["kind"]) => (ref: StoryboardProject["references"]["characters"][number]): RefChip => ({
    id: ref.id,
    kind,
    name: ref.name,
    image: ref.images[0] ? { rel: ref.images[0].path, hash: ref.images[0].hash } : null,
  });
  const styleUse = project.brand?.styleUse ?? "pictures";
  const styles = styleUse === "off" ? [] : (project.references.styles ?? []).filter((r) => r.images.length > 0 || r.description.trim() || (r.palette ?? []).length > 0);
  const byId = new Map<string, RefChip>();
  for (const ref of project.references.characters) byId.set(ref.id, chip("character")(ref));
  for (const ref of project.references.places) byId.set(ref.id, chip("place")(ref));
  const ids = shot.referenceImages.filter((id) => byId.has(id));
  const out = new Set(shot.castOut ?? []);
  for (const ref of project.references.characters) {
    if (ref.inEveryShot && !ids.includes(ref.id) && !out.has(ref.id)) ids.push(ref.id);
  }
  return [...styles.map(chip("style")), ...ids.map((id) => byId.get(id)!)];
}

/**
 * How many more pictures a row offers first (review m10): 2 when its picture uses a reference picture (each one adds
 * about a picture's time), else 4.
 */
export function defaultPictureCount(project: Pick<StoryboardProject, "references" | "brand">, shot: Pick<StoryboardShot, "referenceImages"> & { castOut?: string[] }): VariationCount {
  return shotReferences(project, shot).some((ref) => ref.image !== null) ? 2 : 4;
}

// ---- runs on their way ----

export interface MakingSlot {
  key: string;
  /** paused: a step a paused run makes when it is resumed (review M3). */
  state: "queued" | "running" | "paused";
  /** A variations run's step (its placeholder can be named "Picture 2 of 4"); null for a plain run. */
  variation: { n: number; total: number } | null;
}

/**
 * The steps of this kind on their way for a shot, in every live run (the running one and those waiting), and those a
 * paused run makes when it is resumed (state `paused`), so the rows show what Resume will make.
 */
export function makingSlots(runs: readonly (StoryboardBatchRecord | null | undefined)[], shot: Pick<StoryboardShot, "id">, kind: "still" | "clip"): MakingSlot[] {
  const out: MakingSlot[] = [];
  for (const run of runs) {
    if (!run || (run.state !== "queued" && run.state !== "running" && run.state !== "paused")) continue;
    const paused = run.state === "paused";
    const mine = run.results.filter((r: StoryboardBatchResult) => r.shotId === shot.id && r.kind === kind);
    const total = Math.max(mine.length, ...mine.map((r) => r.variation ?? 0));
    mine.forEach((r, index) => {
      if (r.state !== "queued" && r.state !== "running") return;
      out.push({
        key: `${run.id}:${kind}:${r.variation ?? index + 1}`,
        state: paused ? "paused" : r.state,
        variation: isVariationBatch(run) ? { n: r.variation ?? index + 1, total } : null,
      });
    });
  }
  return out;
}

// ---- times ----

export interface TimeFigure {
  seconds: number;
  measured: boolean;
}

/** The time of one picture, from an estimate of `stills` pictures; null when not known. */
export function perPicture(estimate: Pick<StoryboardEstimate, "seconds" | "stills" | "basis"> | null | undefined): TimeFigure | null {
  if (!estimate || estimate.seconds == null || !estimate.stills) return null;
  return { seconds: estimate.seconds / estimate.stills, measured: estimate.basis === "measured" };
}

/**
 * The time of one clip of each shot, from one estimate over many shots: the total shared out by length (a clip's
 * time grows with its length; measured times are a rate per second of clip). Null when not known.
 */
export function perShotClip(
  estimate: Pick<StoryboardEstimate, "seconds" | "basis"> | null | undefined,
  shots: readonly Pick<StoryboardShot, "id" | "seconds">[],
): Map<string, TimeFigure> {
  const out = new Map<string, TimeFigure>();
  if (!estimate || estimate.seconds == null) return out;
  const total = shots.reduce((sum, shot) => sum + Math.max(0, shot.seconds), 0);
  if (total <= 0) return out;
  for (const shot of shots) out.set(shot.id, { seconds: (estimate.seconds * Math.max(0, shot.seconds)) / total, measured: estimate.basis === "measured" });
  return out;
}

/** Several figures as one: the times add up; measured only when every one was. Null when any is unknown. */
export function sumTimes(figures: readonly (TimeFigure | null | undefined)[]): TimeFigure | null {
  if (figures.length === 0 || figures.some((f) => !f)) return null;
  return { seconds: figures.reduce((sum, f) => sum + f!.seconds, 0), measured: figures.every((f) => f!.measured) };
}

export function timesN(figure: TimeFigure | null | undefined, n: number): TimeFigure | null {
  return figure ? { seconds: figure.seconds * n, measured: figure.measured } : null;
}
