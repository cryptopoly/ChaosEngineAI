/**
 * The step bar's rules (the step flow, schema 4; the audit's stage rail before it), without React so they are
 * unit-tested directly. The backend decides each step's status, short status line, sentence and action code
 * (`guide.stages`, `backend_service/storyboard/stages.py`); this file decides only what the app does with them: which
 * steps show, which one is current, how each one reads, where each action code goes (one of the project's steps, or
 * the batch the run bar would start), and which step an old stage id is now.
 */
import type {
  StoryboardBatchWhat,
  StoryboardGuide,
  StoryboardGuideAction,
  StoryboardLegacyStageId,
  StoryboardProject,
  StoryboardShot,
  StoryboardStage,
  StoryboardStageId,
  StoryboardStages,
} from "../../../types";
import type { ProjectTabId } from "../projectRoute";
import { clipOutdated } from "../remakeLogic";
import { finalPassShotIds, missingShotIds } from "../storyboardLogic";
import { hasPictureInFilm, hasWords, lostFiles, makesPicture, ownFootage, pickedPicture, shotSize } from "../flow/pictures/makingLogic";

/** The batches a step button can start: the same ones the Storyboard's run bar and shot cards start. */
export type StageBatch = "drafts" | "pictures" | "missing" | "final" | "stale" | "failed" | "failed-pictures";

/** What a stage's one button does. */
export type StageDestination =
  | { kind: "tab"; tab: ProjectTabId }
  | { kind: "batch"; batch: StageBatch; tab: ProjectTabId }
  | { kind: "resume"; tab: ProjectTabId };

/** Stage ids from before the step flow, and the step each one is now (as `stages.LEGACY_STAGE_IDS`). */
export const LEGACY_STAGE_IDS: Record<StoryboardLegacyStageId, StoryboardStageId> = {
  look: "style",
  drafts: "pictures",
  final: "clips",
  sound: "timeline",
  check: "export",
};

/** A stage id, old or new, as the step it is now; null for anything else. */
export function normalizeStageId(value: unknown): StoryboardStageId | null {
  if (typeof value !== "string") return null;
  if ((STAGE_IDS as readonly string[]).includes(value)) return value as StoryboardStageId;
  return Object.prototype.hasOwnProperty.call(LEGACY_STAGE_IDS, value) ? LEGACY_STAGE_IDS[value as StoryboardLegacyStageId] : null;
}

/** The steps in order (as `stages.STAGE_IDS`). */
export const STAGE_IDS: readonly StoryboardStageId[] = ["overview", "song", "style", "cast", "shots", "pictures", "clips", "lipsync", "timeline", "export"];

/**
 * Where each action code goes. The song, its cut plan and lip sync live in the Shots step's Song section, so every
 * song and lip-sync code (and the coverage table's fixes) opens Shots; the check before export is in Export. A batch
 * that is running, paused or failed opens the step it belongs to (`stageId`: Clips, else Pictures).
 */
export function destinationOf(action: StoryboardGuideAction, stageId?: StoryboardStageId | null): StageDestination {
  const making: ProjectTabId = stageId === "clips" ? "clips" : "pictures";
  switch (action) {
    case "attach-song":
    case "cut-plan":
    case "plan-shots":
    case "open-shots":
    case "assign-vocals":
    case "make-lipsync":
    case "open-coverage":
    case "real-speed":
    case "unlock":
    case "lengthen":
    case "shorten":
      return { kind: "tab", tab: "shots" };
    case "open-style":
      return { kind: "tab", tab: "style" };
    case "open-cast":
      return { kind: "tab", tab: "cast" };
    case "open-storyboard":
      return { kind: "tab", tab: "pictures" };
    case "watch-batch":
      return { kind: "tab", tab: making };
    case "choose-final":
      return { kind: "tab", tab: "clips" };
    case "resume-batch":
      return { kind: "resume", tab: making };
    case "retry-failed":
      return { kind: "batch", batch: making === "clips" ? "failed" : "failed-pictures", tab: making };
    case "make-drafts":
      return { kind: "batch", batch: "drafts", tab: "pictures" };
    case "make-pictures":
      return { kind: "batch", batch: "pictures", tab: "pictures" };
    case "make-missing":
    case "make-clips":
      return { kind: "batch", batch: "missing", tab: "clips" };
    case "make-final":
      return { kind: "batch", batch: "final", tab: "clips" };
    case "remake-stale":
      return { kind: "batch", batch: "stale", tab: "clips" };
    case "open-mixer":
    case "make-score": // the button makes it in place (ScoreAction); the music lane is in the Timeline
      return { kind: "tab", tab: "timeline" };
    case "open-check":
    case "export":
      return { kind: "tab", tab: "export" };
    default:
      return { kind: "tab", tab: "overview" };
  }
}

/** The actions whose work is in the Plan tab's Song section, below the brief: the button scrolls to it. */
export function opensSongSection(action: StoryboardGuideAction): boolean {
  return action === "attach-song" || action === "cut-plan" || action === "assign-vocals" || action === "make-lipsync" || action === "open-coverage";
}

/**
 * Bring the Song section into view and put focus on its heading. The tab it lives in renders after the click, so
 * this looks for the heading for a few frames. Returns a function that stops the search.
 */
export function focusSongSection(doc: Document = document, frames = 20): () => void {
  let left = frames;
  let handle = 0;
  const look = () => {
    const heading = doc.getElementById("song-panel-title");
    if (heading) {
      heading.focus();
      heading.scrollIntoView?.({ block: "start" });
      return;
    }
    if (--left > 0) handle = requestAnimationFrame(look);
  };
  handle = requestAnimationFrame(look);
  return () => cancelAnimationFrame(handle);
}

/** The arguments of `story.startBatch` for a stage batch, or null when it has no shot to work on. */
export interface StageBatchArgs {
  what: StoryboardBatchWhat;
  shotIds: string[];
  force: boolean;
  draft: boolean;
}

/** `gone`: the shots that lost their clip and their picture too (`useLostPictures`). */
export function batchArgs(
  batch: StageBatch,
  project: Pick<StoryboardProject, "shots">,
  guide: Pick<StoryboardGuide, "quality"> | null | undefined,
  gone?: ReadonlySet<string>,
): StageBatchArgs | null {
  const shots = project.shots;
  // The shots with nothing made yet, and those whose file is gone (ST-7), in film order.
  const unmade = (lost: (s: StoryboardShot) => boolean) => {
    const ids = new Set(missingShotIds(shots));
    return shots.filter((s) => ids.has(s.id) || (!s.locked && !ownFootage(s) && hasWords(s) && lost(s))).map((s) => s.id);
  };
  const lostPicture = (s: StoryboardShot) => makesPicture(s) && lostFiles(s, gone).picture;
  const unlocked = (ids: Set<string>) => shots.filter((s) => ids.has(s.id) && !s.locked).map((s) => s.id);
  let out: StageBatchArgs;
  switch (batch) {
    case "drafts":
      // As "Make drafts" in the run bar: draft stills of the missing shots.
      out = { what: "still", shotIds: missingShotIds(shots), force: false, draft: true };
      break;
    case "pictures":
      // The Pictures step: a picture for each shot that has none, with the film's picture model.
      out = { what: "still", shotIds: unmade(lostPicture), force: false, draft: false };
      break;
    case "missing":
      out = { what: "both", shotIds: unmade((s) => s.status === "missing"), force: false, draft: false };
      break;
    case "final": {
      // "Final pass on kept shots"; with nothing kept and nothing made yet, the shots at full size.
      const kept = finalPassShotIds(shots);
      out = kept.length > 0
        ? { what: "final", shotIds: kept, force: false, draft: false }
        : { what: "both", shotIds: missingShotIds(shots), force: false, draft: false };
      break;
    }
    case "stale": {
      const stale = new Set([...shots.filter((s) => s.status === "stale").map((s) => s.id), ...(guide?.quality.staleShots ?? [])]);
      out = { what: "both", shotIds: unlocked(stale), force: false, draft: false };
      break;
    }
    case "failed":
      // On Clips: a failed shot with its picture (or that needs none), as `stages._clips`. Only its clip is made again.
      out = { what: "clip", shotIds: unlocked(new Set(shots.filter((s) => s.status === "failed" && hasPictureInFilm(s)).map((s) => s.id))), force: false, draft: false };
      break;
    case "failed-pictures":
      // On Pictures: only the pictures, so each is seen before a clip is made from it.
      out = { what: "still", shotIds: unlocked(new Set(shots.filter((s) => s.status === "failed" && !hasPictureInFilm(s)).map((s) => s.id))), force: false, draft: false };
      break;
  }
  return out.shotIds.length > 0 ? out : null;
}

/** The runs a stage batch starts, in order. What makes clips honours each shot's clip size (Draft or Full size, as on
 *  Clips). "Make the clips" and "Make them again": the shots at full size get one run of pictures and clips at full
 *  size; the draft-size shots get a run of the pictures they lack, or whose picture is behind too (always the film's
 *  picture model at full size), then a run of draft-size clips, which waits its turn and so starts from those
 *  pictures. "Try them again" on Clips is a run of clips for each size. A shot whose file is gone gets its picture first
 *  when that is gone, then its clip, at either size (ST-7). Every other batch is one run, as `batchArgs`. */
export function batchRuns(
  batch: StageBatch,
  project: Pick<StoryboardProject, "shots">,
  guide: Pick<StoryboardGuide, "quality"> | null | undefined,
  gone?: ReadonlySet<string>,
): StageBatchArgs[] {
  const args = batchArgs(batch, project, guide, gone);
  if (!args) return [];
  if (batch !== "missing" && batch !== "stale" && batch !== "failed") return [args];
  const ids = new Set(args.shotIds);
  const shots = project.shots.filter((s) => ids.has(s.id));
  const draft = shots.filter((s) => shotSize(s) === "draft");
  const full = shots.filter((s) => shotSize(s) === "full");
  const lost = full.filter((s) => s.status === "missing").map((s) => s.id);
  const whole = full.filter((s) => s.status !== "missing").map((s) => s.id);
  const needPicture = batch === "failed" ? []
    : shots.filter((s) => makesPicture(s) && (shotSize(s) === "draft" || s.status === "missing")
      && (!pickedPicture(s, gone) || (batch === "stale" && !clipOutdated(s)))).map((s) => s.id);
  const runs: StageBatchArgs[] = [];
  if (needPicture.length > 0) runs.push({ what: "still", shotIds: needPicture, force: false, draft: false });
  if (draft.length > 0) runs.push({ what: "clip", shotIds: draft.map((s) => s.id), force: false, draft: true });
  if (whole.length > 0) runs.push({ what: batch === "failed" ? "clip" : "both", shotIds: whole, force: false, draft: false });
  if (lost.length > 0) runs.push({ what: "clip", shotIds: lost, force: false, draft: false });
  return runs;
}

/** How a stage reads on the rail. `skipped`: optional, never started, and the work has moved past it. A current
 *  stage that needs attention reads as `attention` (the rail still marks it current). */
export type StageLook = "done" | "current" | "attention" | "progress" | "skipped" | "todo";

export interface RailStage {
  stage: StoryboardStage;
  look: StageLook;
  current: boolean;
  /** 1-based place on the rail (hidden stages do not count). */
  number: number;
}

export interface RailOptions {
  /** The project was started as a music video: the Song stage shows (and leads) before a song is attached. */
  musicVideo?: boolean;
  /** The film's shot list is a music video's (ST-2): the Song stage shows, without leading. */
  songStage?: boolean;
}

/**
 * The steps the bar shows. A step whose `applies` is false is hidden (no song: Song and Lip sync), so a film without
 * a song reads Overview, Style, Cast, Shots, Pictures, Clips, Timeline, Export. A music video (started as one, or by its
 * shot list) shows Song and Lip sync before the song is attached.
 */
export function visibleStages(stages: StoryboardStage[], options: RailOptions = {}): StoryboardStage[] {
  const song = options.musicVideo === true || options.songStage === true;
  return stages.filter((stage) => stage.applies || (song && (stage.id === "song" || stage.id === "lipsync")));
}

/** The current stage: the backend's, except that a music video start leads with Song until a song is attached. */
export function currentStage(block: StoryboardStages, options: RailOptions = {}): StoryboardStageId | null {
  if (options.musicVideo) {
    const song = block.stages.find((stage) => stage.id === "song");
    if (song && song.status !== "done") return "song";
  }
  return block.current;
}

export function railStages(block: StoryboardStages, options: RailOptions = {}): RailStage[] {
  const shown = visibleStages(block.stages, options);
  const current = currentStage(block, options);
  const currentIndex = current ? shown.findIndex((stage) => stage.id === current) : shown.length;
  return shown.map((stage, index) => {
    const isCurrent = stage.id === current;
    let look: StageLook;
    if (stage.status === "done") look = "done";
    else if (stage.status === "needs-attention") look = "attention";
    else if (isCurrent) look = "current";
    else if (stage.status === "in-progress") look = "progress";
    else if (stage.optional && currentIndex >= 0 && index < currentIndex) look = "skipped";
    else look = "todo";
    return { stage, look, current: isCurrent, number: index + 1 };
  });
}

/** The stage whose sentence and button show under the rail: the one picked, else the current one, else the last. */
export function shownStage(rail: RailStage[], picked: StoryboardStageId | null): RailStage | null {
  return rail.find((item) => item.stage.id === picked) ?? rail.find((item) => item.current) ?? rail[rail.length - 1] ?? null;
}
