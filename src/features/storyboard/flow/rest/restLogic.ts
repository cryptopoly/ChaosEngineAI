/**
 * "Do the rest for me" in the project header (WP9), pure: what the control shows, read from the lead's snapshot (its
 * run, and the backend's own reading of the steps left, `rest`), the hours its renders are approved for, and whether
 * a pick is the writer's ("Writer's pick", `flow.writerPicks`).
 */
import type { LeadReady, LeadSnapshot, RestPlan, RestStepId } from "../../../../api/storyboardLead";
import type { LipSyncGap, StoryboardProject, StoryboardReference, WaitingModel } from "../../../../types";
import { hasClipInFilm, makesPicture, pickedPicture, shotSize } from "../pictures/makingLogic";
import { KEEP_GOING_DEFAULT_HOURS, clampHours } from "../../../chat/keepGoing";
import { jobWhat } from "../../lead/jobWhat";

export type RestControl =
  /** Nothing read yet: the button shows and starts. */
  | { kind: "start"; step: RestStepId | null }
  /** The rest's run is going on: the step it is at, and Stop. */
  | { kind: "running"; step: RestStepId | null }
  /** Every step before Export is done or skipped. */
  | { kind: "done" }
  /** The lead is at work on the whole film: one run at a time. */
  | { kind: "lead" };

export function restControl(lead: LeadSnapshot | null): RestControl {
  const run = lead?.run ?? null;
  const step = lead?.rest?.current ?? null;
  const going = Boolean(run && run.state !== "stopped");
  // The step a render is making goes first (run 2: the header read "Style" while the pictures were being made).
  if (going && run?.job === "rest") return { kind: "running", step: (lead?.job ? jobWhat(lead)?.step : null) ?? step };
  if (going || lead?.turn.running) return { kind: "lead" };
  if (lead?.rest && lead.rest.current === null) return { kind: "done" };
  return { kind: "start", step };
}

/** The hours the rest's renders are approved for: how the last run worked, else the default. The same limit as the
 * lead's (`clampHours`). */
export function restHours(lead: LeadSnapshot | null): number {
  const last = lead?.run?.lastGrant?.mode === "auto" ? lead.run.lastGrant.hours : null;
  return clampHours(last ?? KEEP_GOING_DEFAULT_HOURS);
}

/** The run picked this candidate, take or music clip by itself. */
export function isWriterPick(project: Pick<StoryboardProject, "flow"> | null | undefined, id: string | null | undefined): boolean {
  return Boolean(id && project?.flow?.writerPicks?.includes(id));
}

// ---- the confirm dialog (design review B1) ----

/** What one step left does, with the counts the dialog says. `seconds` is filled in from the estimate routes. */
export type RestWork =
  | { kind: "pick"; step: "style" | "cast"; n: number }
  | { kind: "make"; step: "style" | "cast"; n: number; refIds: string[]; picks: number }
  | { kind: "writeCast" }
  | { kind: "describeStyle" }
  | { kind: "writeShots"; filmSeconds: number | null; shots: number }
  | { kind: "pictures"; shotIds: string[] | null }
  | { kind: "clips"; draftIds: string[] | null; fullIds: string[] | null }
  /** `seconds`: null while the film has no length. */
  | { kind: "music"; seconds: number | null }
  /** B1489: the app speaks the lines left, each with its speaker's voice; `speech` says why it cannot here. */
  | { kind: "lines"; n: number; speech: string | null }
  /** B1491: the app makes one ambience bed per scene, with the sound model or cut from the scenes' own clip sound. */
  | { kind: "ambience"; n: number; from: "model" | "clips" };

export interface RestRow {
  step: RestStepId;
  work: RestWork;
  /** Words are missing on the step: it needs the writer. */
  writes?: boolean;
}

type RefLike = Pick<StoryboardReference, "id" | "name" | "description" | "images" | "candidates">;

const filled = (ref: RefLike) => Boolean(ref.name.trim() || ref.description.trim() || ref.images.length);

/** The steps left, in order, with what each makes (`keep_going/rest.py` does the same reading). */
export function restRows(rest: RestPlan | null | undefined, project: StoryboardProject, musicSeconds: number | null): RestRow[] {
  const rows: RestRow[] = [];
  // The backend counts a shot's clip as left only once the shot has its picture: while the shots or the pictures are
  // still to make, the clips after them are listed too.
  const before = (rest?.steps ?? []).some((step) => (step.id === "shots" || step.id === "pictures") && step.state === "todo");
  for (const step of rest?.steps ?? []) {
    // Lines no voice here can speak are listed too, so the dialog says they stay silent (B1489).
    const silent = Boolean(step.lines && step.speech);
    if (step.state !== "todo" && !silent && !(step.id === "clips" && step.state === "done" && before)) continue;
    const id = step.id;
    if (id === "style" || id === "cast") {
      const refs = id === "style"
        ? (project.references.styles ?? []).slice(0, 1)
        : project.references.characters.filter((ref) => filled(ref) && ref.images.length === 0);
      if (refs.length === 0) {
        rows.push({ step: id, work: id === "style" ? { kind: "describeStyle" } : { kind: "writeCast" } });
        continue;
      }
      const toMake = refs.filter((ref) => !(ref.candidates?.length));
      const picks = refs.length - toMake.length;
      rows.push({ step: id, work: toMake.length
        ? { kind: "make", step: id, n: toMake.length, refIds: toMake.map((ref) => ref.id), picks }
        : { kind: "pick", step: id, n: picks } });
    } else if (id === "shots") {
      rows.push({ step: id, work: { kind: "writeShots", filmSeconds: project.plan?.filmSeconds ?? null, shots: project.shots.length } });
    } else if (id === "pictures") {
      const ids = step.shotIds ?? project.shots.filter((shot) => makesPicture(shot) && !pickedPicture(shot)).map((shot) => shot.id);
      rows.push({ step: id, work: { kind: "pictures", shotIds: project.shots.length ? ids : null } });
    } else if (id === "clips") {
      // Every shot that can have a clip and has none (its picture may be made first by this run).
      const left = project.shots.filter((shot) => shot.startFrom !== "upload" && shot.status !== "missing" && !shot.locked && !hasClipInFilm(shot));
      if (step.state !== "todo" && project.shots.length && !left.length) continue;
      if (step.draftIds && step.fullIds && project.shots.length) {
        rows.push({ step: id, work: { kind: "clips", draftIds: step.draftIds, fullIds: step.fullIds } });
        continue;
      }
      rows.push({ step: id, work: project.shots.length
        ? { kind: "clips", draftIds: left.filter((s) => shotSize(s) === "draft").map((s) => s.id), fullIds: left.filter((s) => shotSize(s) === "full").map((s) => s.id) }
        : { kind: "clips", draftIds: null, fullIds: null } });
    } else if (step.lines || step.ambience) {
      if (step.lines) rows.push({ step: id, work: { kind: "lines", n: step.lines, speech: step.speech ?? null } });
      if (step.ambience && step.state === "todo") {
        rows.push({ step: id, work: { kind: "ambience", n: step.ambience, from: step.ambienceFrom === "clips" ? "clips" : "model" } });
      }
      if (step.music) rows.push({ step: id, work: { kind: "music", seconds: musicSeconds } });
    } else {
      rows.push({ step: id, work: { kind: "music", seconds: musicSeconds } });
    }
  }
  const writing = new Set((rest?.steps ?? []).filter((step) => step.writes).map((step) => step.id));
  return rows.map((row) => (writing.has(row.step) ? { ...row, writes: true } : row));
}

/** The kinds of model the steps left need: the writer only for a step with words to write. */
export function restNeeds(rows: readonly RestRow[]): { writer: boolean; pictures: boolean; clips: boolean } {
  const kinds = rows.map((row) => row.work.kind);
  return {
    writer: rows.some((row) => row.writes),
    pictures: kinds.some((kind) => kind === "make" || kind === "describeStyle" || kind === "writeCast" || kind === "pictures"),
    clips: kinds.includes("clips"),
  };
}

export type RestProblem =
  | { kind: "noWriter" }
  | { kind: "writerNotLoaded"; model: string | null }
  | { kind: "noPictures" }
  | { kind: "noClips" }
  /** Why the model that is on the disk, or that the film names, is not used. */
  | { kind: "waiting"; media: "image" | "video"; model: WaitingModel }
  /** A clip the run would make has a vocal that the film's clips model cannot follow. */
  | { kind: "lipSync"; gap: LipSyncGap };

/** What stops the run before it starts: a model a step left needs, or its engine, is not installed (or the writer is not
 * loaded). */
export function restProblems(
  rows: readonly RestRow[],
  facts: { chatLoaded: boolean; chatInstalled: number; preferredChat: string | null; ready: LeadReady | null },
): RestProblem[] {
  const needs = restNeeds(rows);
  const out: RestProblem[] = [];
  if (needs.writer && !facts.chatLoaded) {
    out.push(facts.chatInstalled > 0 ? { kind: "writerNotLoaded", model: facts.preferredChat } : { kind: "noWriter" });
  }
  const missing = (id: "pictures" | "clips") => {
    const line = facts.ready?.lines.find((l) => l.id === id);
    return line?.level === "stop" && (line.code === "missing" || line.code === "not-installed");
  };
  const waiting = (id: "pictures" | "clips") => facts.ready?.lines.find((l) => l.id === id)?.waiting;
  const [picture, clip] = [needs.pictures ? waiting("pictures") : null, needs.clips ? waiting("clips") : null];
  if (picture) out.push({ kind: "waiting", media: "image", model: picture });
  if (clip) out.push({ kind: "waiting", media: "video", model: clip });
  if (needs.pictures && !picture && missing("pictures")) out.push({ kind: "noPictures" });
  const noClips = needs.clips && !clip && missing("clips");
  // It names the model to use or to get, so nothing else is said about the clips model; with none to name, what the
  // film's own lacks is said too.
  const gap = facts.ready?.lines.find((l) => l.id === "clips")?.lipSync;
  if (gap && rows.some(({ work }) => work.kind === "clips" && [...(work.draftIds ?? []), ...(work.fullIds ?? [])].some((id) => gap.shotIds.includes(id)))) {
    if (gap.pick) return [...out.filter((p) => !(p.kind === "waiting" && p.media === "video")), { kind: "lipSync", gap }];
    return [...out, ...(noClips ? [{ kind: "noClips" as const }] : []), { kind: "lipSync", gap }];
  }
  if (noClips) out.push({ kind: "noClips" });
  return out;
}

/** Seconds a spoken line took in this session's finished speech jobs for the film; null when none was timed. */
export function linesSecondsPer(jobs: ReadonlyArray<{ state: string; spoken: string[]; createdAt?: number; finishedAt?: number | null }>): number | null {
  let seconds = 0;
  let lines = 0;
  for (const job of jobs) {
    if (job.state !== "done" || !job.spoken.length || !job.createdAt || !job.finishedAt || job.finishedAt <= job.createdAt) continue;
    seconds += job.finishedAt - job.createdAt;
    lines += job.spoken.length;
  }
  return lines ? seconds / lines : null;
}

/** The names of the voices the lines are spoken with (the cast's and the Narrator's), each once; ids the list does not know stay ids. */
export function restVoiceNames(
  project: Pick<StoryboardProject, "references" | "defaults">,
  voices: ReadonlyArray<{ id: string; name: string }> | null,
): string[] {
  const ids = [...project.references.characters.map((ref) => ref.voice), project.defaults.voice].filter((id): id is string => Boolean(id));
  return [...new Set(ids.map((id) => voices?.find((voice) => voice.id === id)?.name ?? id))];
}
