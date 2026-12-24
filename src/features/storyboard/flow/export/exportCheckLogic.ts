/**
 * Export's one check list (studio flow, WP7): the backend's readiness items (`guide.readiness`, sentences and action
 * codes), the steps' own state (`guide.stages`: the style, the cast, the music), the film's length against the length
 * asked, the clip sizes, and the facts only the app knows (`exportReadiness.localLines`), as one list in the order
 * stops, worth fixing, fine, for your information. Draft-size clips are one line with "Make N at full size": the
 * shots whose active clip is a draft (`guide.quality.draftShots`, the size the clip really is), whatever their
 * `clipSize` says. Clips made at the full size of a smaller film are kept and named with their size (D0306).
 */
import type { StoryboardGuide, StoryboardProject, StoryboardStage, StoryboardTimeline } from "../../../../types";
import { exportPointText } from "../../exportPoint";
import { fixForAction, type LocalLine, type ReadinessFix } from "../../exportReadiness";
import { exportedSeconds } from "../../mixer/mixerLogic";
import { castOutOfShots } from "../shots/shotsLogic";
import { uncastNames, uncastShotIds } from "../shots/uncastLogic";
import { allLines, lineState } from "../../voices/voicesLogic";

export type CheckLevel = "stop" | "warn" | "ok" | "info";

/** A line the step adds from the project and the guide. */
export type FlowLine =
  | { id: "clips-ok"; n: number }
  | { id: "full-size"; width: number; height: number }
  | { id: "drafts"; shotIds: string[]; width: number; height: number }
  /** Clips made when the film was smaller: `sizes` are theirs, `width` and `height` the film's. */
  | { id: "smaller"; shotIds: string[]; sizes: string[]; width: number; height: number }
  /** `seconds` is what the export writes now without its title cards, `cards` what those add, `planned` the shots' own
   *  seconds, `target` the length asked. */
  | { id: "length"; seconds: number; cards: number; planned: number; target: number; leftOut: number }
  /** `uploaded`: shots whose picture in the film is the owner's own, which no style picture made (review m10). */
  | { id: "style"; state: "picked" | "skipped" | "missing"; uploaded: number }
  /** `inShots` false: the character is in none of the shots, so its picture does not matter to the film (review M5). */
  | { id: "cast"; refId: string; name: string; picked: boolean; inShots: boolean }
  /** People the shots name who are not in the cast (review M1). */
  | { id: "uncast"; names: string[]; shotIds: string[] }
  /** SF-02: letters of these texts that no font on this computer has (`guide.readiness`, code `font-letters`). */
  | { id: "fontLetters"; letters: string; parts: FilmText[] }
  /** SF-02: cards in a script this ffmpeg cannot set (`font-order`: letters unjoined or in the wrong order). */
  | { id: "fontOrder"; parts: FilmText[] }
  | { id: "music"; state: "music-in" | "song-in" | "no-music" | "no-music-yet" }
  | { id: "endTitle"; text: string | null }
  /** A title card has no title to show (ST-15, `guide.titleAsk`): `text` is the name it shows now, null while the card
   *  waits for a title. */
  | { id: "noTitle"; text: string | null }
  | { id: "clipSound"; on: boolean }
  /** Spoken lines that run past their shot or past the film's end (D0257, `guide.lines`). */
  | { id: "linesLate"; pastShot: string[]; pastEnd: number; cutSeconds: number }
  /** Lines with no sound of their own and not said by a clip (ST-10); `cast` when a speaker of one has no voice. */
  | { id: "silentLines"; n: number; cast: boolean }
  /** Shots whose clip came from words alone while the film has cast or style pictures (B1525 fix D, `guide.noPicture`). */
  | { id: "noPicture"; shotIds: string[]; numbers: number[] }
  /** Shots whose picture may not match the words or the picture model (`guide.unsurePictures`, an older film). */
  | { id: "unsurePictures"; shotIds: string[]; numbers: number[] }
  /** Shots whose clip was heard not to say its lines, even after one remake (D0260, `guide.unheard`). */
  | { id: "unheard"; shotIds: string[]; numbers: number[] };

/** A text the export draws into the picture. */
export type FilmText = "title" | "end" | "captions";

export type CheckLine =
  | { level: CheckLevel; source: "guide"; code: string; message: string; shotIds: string[]; fix: ReadinessFix | null }
  | { level: CheckLevel; source: "flow"; line: FlowLine; fix: ReadinessFix | null }
  | { level: CheckLevel; source: "local"; local: LocalLine; fix: ReadinessFix | null };

const ORDER: CheckLevel[] = ["stop", "warn", "ok", "info"];

/** A clip's own sound at or above this is heard (`readiness.AUDIBLE_DB`). */
export const AUDIBLE_DB = -40;

/** The film's length is as asked when it is within a second of it (the Shots step's rule). */
export const LENGTH_SLACK_SECONDS = 1;

const tenth = (n: number) => Math.round(n * 10) / 10;

/**
 * The film's length as the export writes it (`guide.length.made`, the shots with a clip) without the title cards,
 * which the length asked never counted (ST-14); what the cards add; the shots' own seconds as planned on Shots; and
 * how many shots the export leaves out. Without the backend's figure (an older fixture) the shots the timeline marks
 * ready stand in.
 */
export function filmLength(
  project: Pick<StoryboardProject, "shots">,
  timeline: Pick<StoryboardTimeline, "total" | "shots">,
  guide: Pick<StoryboardGuide, "length"> | null,
): { seconds: number; cards: number; planned: number; leftOut: number } {
  const planned = tenth(project.shots.reduce((sum, shot) => sum + (Number.isFinite(shot.seconds) ? shot.seconds : 0), 0));
  if (guide?.length) {
    const { made, cards = 0, leftOut } = guide.length;
    return { seconds: tenth(made - cards), cards: tenth(cards), planned: tenth(guide.length.planned), leftOut: leftOut.length };
  }
  const left = timeline.shots.filter((span) => !span.ready).length;
  return { seconds: tenth(left > 0 ? exportedSeconds(timeline as StoryboardTimeline) : timeline.total), cards: 0, planned, leftOut: left };
}

function stage(guide: Pick<StoryboardGuide, "stages"> | null, id: StoryboardStage["id"]): StoryboardStage | null {
  const found = guide?.stages.stages.find((s) => s.id === id);
  return found && found.applies ? found : null;
}

/** The shot's take in the film is the owner's own picture or clip. */
function ownFile(shot: StoryboardProject["shots"][number]): boolean {
  const take = shot.takes?.find((item) => item.id === shot.activeTake);
  return take?.origin === "upload" && Boolean(take.still || take.clip);
}

/** The lines the step adds, from the project, its timeline and the guide. */
export function flowLines(
  project: Pick<StoryboardProject, "name" | "shots" | "plan" | "song" | "references" | "export" | "audio" | "defaults">,
  timeline: Pick<StoryboardTimeline, "total" | "shots">,
  guide: Pick<StoryboardGuide, "readiness" | "quality" | "stages" | "length" | "lines" | "noPicture" | "unsurePictures" | "unheard" | "titleAsk"> | null,
): FlowLine[] {
  const lines: FlowLine[] = [];
  const shots = project.shots.length;
  const ready = new Set(timeline.shots.filter((span) => span.ready).map((span) => span.id));
  const codes = new Set([...(guide?.readiness.stops ?? []), ...(guide?.readiness.worthFixing ?? [])].map((item) => item.code));
  if (shots > 0 && ready.size > 0 && !codes.has("missing-clips") && !codes.has("no-clips")) lines.push({ id: "clips-ok", n: shots });
  if (guide && ready.size > 0) {
    const drafts = project.shots.filter((shot) => ready.has(shot.id) && guide.quality.draftShots.includes(shot.id)).map((shot) => shot.id);
    // The size the drafts were made at, not the draft picture size (real run 17 Dec: "640 × 368" for 576 × 320 clips),
    // which the guide knows only for a clip model that was named: with Automatic the clips themselves tell.
    const made = drafts.map((id) => guide.quality.takes?.[id]?.[project.shots.find((shot) => shot.id === id)?.activeTake ?? ""]?.clip).find(Boolean);
    if (drafts.length) {
      const { width, height } = made ?? guide.quality.draftClipSize ?? guide.quality.draftSize;
      lines.push({ id: "drafts", shotIds: drafts, width, height });
    }
    const film = { width: guide.quality.target.width, height: guide.quality.target.height };
    const smaller = (guide.quality.smallerClips ?? []).filter((clip) => ready.has(clip.shotId));
    if (smaller.length) {
      lines.push({ id: "smaller", shotIds: smaller.map((clip) => clip.shotId), sizes: [...new Set(smaller.map((clip) => `${clip.width} × ${clip.height}`))], ...film });
    }
    if (!drafts.length && !smaller.length) lines.push({ id: "full-size", ...film });
  }
  const late = guide?.lines;
  if (late && (late.pastEnd > 0 || late.pastShot.length > 0)) lines.push({ id: "linesLate", ...late });
  // A film cut to its song has no spoken lines to miss (the backend's `song-lines` item is about those).
  const silent = project.song ? [] : allLines(project).filter(({ shot, line }) => lineState(project, line, shot) === "unspoken");
  if (silent.length > 0) {
    const mute = new Set(project.references.characters.filter((ref) => !ref.voice).map((ref) => ref.id));
    lines.push({ id: "silentLines", n: silent.length, cast: silent.some(({ line }) => line.speaker !== null && mute.has(line.speaker)) });
  }
  // A clip made from words alone ignores the cast and style pictures, so the style and cast lines below never say the
  // look holds while one is in the film (B1525 fix D).
  const noPicture = (guide?.noPicture ?? []).filter((id) => project.shots.some((shot) => shot.id === id));
  if (noPicture.length > 0) {
    lines.push({ id: "noPicture", shotIds: noPicture, numbers: noPicture.map((id) => project.shots.findIndex((shot) => shot.id === id) + 1) });
  }
  const unsure = (guide?.unsurePictures ?? []).filter((id) => project.shots.some((shot) => shot.id === id));
  if (unsure.length > 0) {
    lines.push({ id: "unsurePictures", shotIds: unsure, numbers: unsure.map((id) => project.shots.findIndex((shot) => shot.id === id) + 1) });
  }
  const unheard = (guide?.unheard ?? []).filter((id) => project.shots.some((shot) => shot.id === id));
  if (unheard.length > 0) {
    lines.push({ id: "unheard", shotIds: unheard, numbers: unheard.map((id) => project.shots.findIndex((shot) => shot.id === id) + 1) });
  }
  const target = project.plan?.filmSeconds ?? null;
  if (shots > 0 && target && !project.song) lines.push({ id: "length", target, ...filmLength(project, timeline, guide) });
  const style = stage(guide, "style")?.short?.code;
  // A film of own files alone has no look to hold: no model makes one of its shots (SF-18).
  if (shots > 0 && style && !project.shots.every((shot) => ownFile(shot))) {
    const uploaded = project.shots.filter((shot) => shot.startFrom === "generate" && ownFile(shot)).length;
    const state = style === "picked" ? "picked" : style === "skipped" ? "skipped" : "missing";
    if (!(state === "picked" && noPicture.length > 0)) lines.push({ id: "style", state, uploaded });
  }
  if (shots > 0) {
    // The stages' rule (`stages._cast`): a card with no name, no words and no picture is not part of the cast, and a
    // character in none of the shots does not hold the film up (review M5).
    const outOfShots = castOutOfShots(project);
    for (const ref of project.references.characters) {
      if (!ref.name.trim() && !ref.description.trim() && ref.images.length === 0) continue;
      if (ref.images.length > 0 && noPicture.length > 0) continue; // the noPicture line says the look does not hold
      lines.push({ id: "cast", refId: ref.id, name: ref.name.trim(), picked: ref.images.length > 0, inShots: !outOfShots.has(ref.id) });
    }
    const uncast = uncastNames(project);
    if (uncast.length > 0) lines.push({ id: "uncast", names: uncast.map((u) => u.name), shotIds: uncastShotIds(project, uncast) });
  }
  for (const { code, data } of guide?.readiness.worthFixing ?? []) {
    const parts = String(data?.parts ?? "").split(",") as FilmText[];
    if (code === "font-letters") lines.push({ id: "fontLetters", letters: String(data.letters), parts });
    if (code === "font-order") lines.push({ id: "fontOrder", parts });
  }
  const music = stage(guide, "timeline")?.short?.code;
  if (shots > 0 && (music === "music-in" || music === "song-in" || music === "no-music" || music === "no-music-yet")) lines.push({ id: "music", state: music });
  if (shots > 0) {
    const ending = project.export.endCard ? (project.export.endText?.trim() || project.name) : null;
    const ask = guide?.titleAsk;
    if (ask) lines.push({ id: "noTitle", text: ask.on ? project.name : null });
    if (!ask?.cards.includes("endCard")) lines.push({ id: "endTitle", text: ending });
    // With a song the backend's readiness says which clips are heard over it (`clip-sound-audible` / `-muted`).
    if (!project.song) lines.push({ id: "clipSound", on: project.shots.some((shot) => shot.nativeSoundDb > AUDIBLE_DB) });
  }
  return lines;
}

function flowLevel(line: FlowLine): CheckLevel {
  switch (line.id) {
    case "clips-ok":
    case "full-size":
      return "ok";
    case "drafts":
    case "smaller":
    case "linesLate":
    case "silentLines":
    case "noPicture":
    case "unsurePictures":
    case "unheard":
    case "noTitle":
      return "warn";
    case "length":
      return Math.abs(line.seconds - line.target) <= LENGTH_SLACK_SECONDS ? "ok" : "warn";
    case "style":
      return line.state === "picked" ? "ok" : line.state === "skipped" ? "info" : "warn";
    case "cast":
      return !line.inShots ? "info" : line.picked ? "ok" : "warn";
    case "uncast":
    case "fontLetters":
    case "fontOrder":
      return "warn";
    case "music":
      return line.state === "no-music" ? "info" : line.state === "no-music-yet" ? "warn" : "ok";
    case "endTitle":
    case "clipSound":
      return "info";
  }
}

function flowFix(line: FlowLine, level: CheckLevel): ReadinessFix | null {
  if (level === "ok" || level === "info") return null;
  switch (line.id) {
    case "linesLate":
      return { kind: "plan", tab: "shots", shotId: null };
    case "silentLines":
      // A voice is picked on Cast; lines whose voice is set are spoken from Timeline.
      return line.cast ? { kind: "cast", tab: "cast", shotId: null } : { kind: "mixer", tab: "timeline", shotId: null };
    case "noPicture":
    case "unsurePictures":
      return { kind: "storyboard", tab: "pictures", shotId: null };
    case "noTitle":
      return { kind: "plan", tab: "overview", shotId: null };
    case "unheard":
      return { kind: "clips", tab: "clips", shotId: line.shotIds[0] ?? null };
    case "length":
      // Shots left out for want of a clip are made on Clips; a film written too long or short is fixed on Shots.
      return line.leftOut > 0 ? { kind: "clips", tab: "clips", shotId: null } : { kind: "plan", tab: "shots", shotId: null };
    case "style":
      return { kind: "style", tab: "style", shotId: null };
    case "cast":
    case "uncast":
      return { kind: "cast", tab: "cast", shotId: null };
    case "music":
      return { kind: "mixer", tab: "timeline", shotId: null };
    default:
      return null; // drafts, smaller: the line has its own "Make N at full size"
  }
}

/** The backend's items the step has a line of its own for: they are left out here. */
const OWN_LINES = new Set<string>(["drafts", "font-letters", "font-order"]);

/** The one list, stops first. */
export function checkList(
  readiness: StoryboardGuide["readiness"] | null,
  flow: FlowLine[],
  local: LocalLine[],
): CheckLine[] {
  const lines: CheckLine[] = [];
  const add = (level: CheckLevel, items: StoryboardGuide["readiness"]["stops"]) => {
    for (const item of items) {
      if (OWN_LINES.has(item.code)) continue;
      lines.push({ level, source: "guide", code: item.code, message: exportPointText(item), shotIds: item.shotIds, fix: fixForAction(item.action, item.shotIds) });
    }
  };
  if (readiness) {
    add("stop", readiness.stops);
    add("warn", readiness.worthFixing);
    add("info", readiness.forInfo);
  }
  for (const line of flow) {
    const level = flowLevel(line);
    lines.push({ level, source: "flow", line, fix: flowFix(line, level) });
  }
  for (const line of local) {
    lines.push({ level: "info", source: "local", local: line, fix: line.id === "preview" ? { kind: "mixer", tab: "timeline", shotId: null } : null });
  }
  return lines
    .map((line, index) => ({ line, index }))
    .sort((a, b) => ORDER.indexOf(a.line.level) - ORDER.indexOf(b.line.level) || a.index - b.index)
    .map(({ line }) => line);
}

/**
 * How many lines of Export's check are worth a look (review m9): the step line's "N points are worth a look" counts
 * this list, not the backend's readiness alone, so the two never disagree.
 */
export function worthALook(
  project: Parameters<typeof flowLines>[0],
  timeline: Parameters<typeof flowLines>[1],
  guide: StoryboardGuide,
): number {
  return checkList(guide.readiness, flowLines(project, timeline, guide), []).filter((line) => line.level === "warn").length;
}
