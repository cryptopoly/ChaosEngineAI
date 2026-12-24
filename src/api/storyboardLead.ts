/**
 * The project lead's client (D0230): one lead thread per project, read and driven by the project id. Every turn
 * runs in the backend, so nothing here streams: the screen polls `fetchLead` for the thread, the turn in progress,
 * the run and the job that is rendering.
 */
import type { LipSyncGap, ModelAdvicePick, PictureInput, TooLarge, WaitingModel } from "../types";
import type { ChatMessage, KeepGoingRun, StudioJob, StudioPlan, ToolCallInfo } from "../types";
import { request } from "./storyboard";

export type LeadGrant = "auto" | "manual";
export type LeadFitLevel = "safe" | "tight" | "wontfit" | "unknown";

export interface LeadNote {
  code: "no-music" | "cast-words" | "tries" | "failed";
  shots?: number | number[];
  shot?: number;
  tries?: number;
  /** cast-words: the cast picture was not made yet, or the pictures model takes none. */
  why?: "not-made" | "model";
}

export interface LeadSnapshot {
  projectId: string;
  sessionId: string;
  messageCount: number;
  /** Null when the screen already has `have` messages. */
  messages: ChatMessage[] | null;
  run: KeepGoingRun | null;
  turn: {
    running: boolean;
    plans: StudioPlan[];
    partial: { text: string; reasoning: string; toolCalls: ToolCallInfo[] } | null;
  };
  /** The chat model is unloaded for a render and comes back when it ends. */
  resting: boolean;
  job: StudioJob | null;
  notes: LeadNote[];
  /** "Do the rest for me": the steps it goes through, and the first one not done (null: all done or skipped). */
  rest?: RestPlan | null;
  /** Stop was pressed and what was being made is not ready yet: it is kept, and nothing starts after it (ST-4).
   *  Optional: older backends do not send it. */
  finishing?: boolean;
}

export type RestStepId = "style" | "cast" | "shots" | "pictures" | "clips" | "timeline";

export interface RestPlan {
  steps: Array<{
    id: RestStepId;
    state: "done" | "skipped" | "todo";
    /** Words are missing on this step, so it needs the chat model; every other step the app does alone. */
    writes?: boolean;
    /** The shots whose picture (`shotIds`) and clip (by size) the run makes, those made again among them. */
    shotIds?: string[];
    draftIds?: string[];
    fullIds?: string[];
    /** The sound step (B1489): the spoken lines left, whether the music follows, why none can be spoken here. */
    lines?: number;
    music?: boolean;
    speech?: string | null;
    /** B1491: the ambience beds the sound step makes, and from what (the sound model, or the clips' own sound). */
    ambience?: number;
    ambienceFrom?: "model" | "clips" | null;
    /** D0260: lines the clips say themselves (made with the clips, never spoken on the sound step). */
    inClip?: number;
  }>;
  current: RestStepId | null;
  /** Something is being made for the project now; false while the run only waits (re-run 17 Dec). Optional: older
   *  backends do not send it. */
  making?: boolean;
}

export interface LeadReadyLine {
  id: "pictures" | "clips" | "music";
  level: "ok" | "warn" | "stop";
  code: string;
  model?: string | null;
  modelId?: string | null;
  /** `engine-missing`, `too-large`: the model is on the disk and waits for its engine, or Automatic leaves it out.
   * `not-offered`, `not-installed`: the film names a model that is not on the disk. */
  waiting?: WaitingModel;
  /** The model chosen for the film is probably too large here; it is used. */
  tooLarge?: TooLarge | null;
  finalModel?: string | null;
  /** The catalogue's pick for this line's job on this computer, installed or not; null when nothing can do it. */
  recommended?: ModelAdvicePick | null;
  pictureInput?: PictureInput;
  /** Clips: the model makes clips from words only, so a clip cannot start from its shot's picture. */
  wordsOnly?: boolean;
  needGb?: number | null;
  /** The largest size that fits, when the chosen one does not. */
  fitsAt?: string | null;
  cast?: string[];
  /** Clips: shots with a vocal that this model cannot follow, with what to do. */
  lipSync?: LipSyncGap;
}

export interface LeadReady {
  lines: LeadReadyLine[];
  resolutions: Record<string, { level: LeadFitLevel; needGb: number | null }>;
  roomGb: number | null;
  /** The chat model is unloaded for each of this film's clips; null when unknown. */
  stepsAside?: boolean | null;
  lookModels: Array<{ id: string; name: string }>;
  /** The chat model recommended to lead a film on this computer, installed or not; null when none runs here. */
  leadRecommended?: ModelAdvicePick | null;
  canStart: boolean;
}

const base = (projectId: string) => `/api/storyboard/projects/${encodeURIComponent(projectId)}/lead`;

export async function fetchLead(projectId: string, have?: number): Promise<LeadSnapshot> {
  return await request("GET", have === undefined ? base(projectId) : `${base(projectId)}?have=${have}`);
}

export async function fetchLeadReady(projectId: string): Promise<LeadReady> {
  return await request("GET", `${base(projectId)}/ready`);
}

/** What each size takes on this computer with the clips model of the film (Automatic's pick with none chosen). */
export interface FilmSizes {
  model: string | null;
  modelId: string | null;
  resolutions: LeadReady["resolutions"];
}

/** The size marks of a film that is not made yet: what `fetchLeadReady` answers once it is (SF-07). */
export async function fetchFilmSizes(aspect: string, fps: number, videoModel: string | null): Promise<FilmSizes> {
  const query = new URLSearchParams({ aspect, fps: String(fps), ...(videoModel ? { videoModel } : {}) });
  return await request("GET", `/api/storyboard/lead/sizes?${query}`);
}

/** Start the lead or carry it on; `job` "rest" is "Do the rest for me" in the project header. */
export async function startLead(projectId: string, grant: LeadGrant, hours: number, job: "lead" | "rest" = "lead"): Promise<LeadSnapshot> {
  return await request("POST", `${base(projectId)}/start`, job === "rest" ? { grant, hours, job } : { grant, hours });
}

export async function stopLead(projectId: string): Promise<LeadSnapshot> {
  return await request("POST", `${base(projectId)}/stop`, {});
}


/** Project id to the word on its card: working, needsYou or paused. */
export async function fetchLeadStatuses(): Promise<Record<string, "working" | "needsYou" | "paused">> {
  return (await request<{ projects: Record<string, "working" | "needsYou" | "paused"> }>("GET", "/api/storyboard/lead-status")).projects;
}
