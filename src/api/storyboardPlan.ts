/**
 * Plan and style client (S8, S15): the loaded chat model and how the style reaches the still model, shots the
 * model proposes for a brief, a reworked prompt for one shot, a turn of the direction chat, and the installed
 * fonts for the caption look. Nothing here changes the project except the direction chat's log; proposals are
 * applied as ordinary ops (`apply_plan`, `edit_shot`, `plan_changes`) so Undo works.
 */
import type {
  StoryboardPlanChanges,
  StoryboardPlannedShot,
  StoryboardProjectPayload,
} from "../types";
import { request } from "./storyboard";

/** The model can take a while on a long brief: wait up to five minutes. */
export const PLAN_TIMEOUT_MS = 300000;

const base = (projectId: string) => `/api/storyboard/projects/${encodeURIComponent(projectId)}/plan`;

export type StoryboardStyleMode = "pictures" | "words" | "none";

export interface StoryboardPlanStatus {
  chatModel: { name: string; ref: string; vision: boolean } | null;
  /** The longest shot to plan (the Shots step's length fit): what fits in memory at the film's size, or the clip
   *  model's limit. Absent from an older backend. */
  shotCap?: { seconds: number; reason: "memory" | "model" };
  style: {
    mode: StoryboardStyleMode;
    stillModel: string | null;
    pictureSlots: number;
    words: string;
    problem: string | null;
  };
}

/** What every model answer carries besides its content. */
export interface StoryboardModelFacts {
  model: string;
  seconds: number;
  sawPictures: boolean;
}

export interface StoryboardProposal extends StoryboardModelFacts {
  shots: StoryboardPlannedShot[];
  note: string;
  /** The longest shot asked for, and why: what fits in memory at the film's size, or the clip model's limit. */
  shotCap?: number;
  capReason?: "memory" | "model";
  maxShots?: number;
  /** What filling a short reply did, or null when it was long enough. */
  filled?: StoryboardFill | null;
  /** How many shot lengths were fitted to the asked length, and the shots' total after it. */
  fitted?: number;
  total?: number;
  /** Written from a shot list template (B1492): its id, each shot's beat, and the shot list checks still open. */
  template?: string;
  beats?: string[];
  checks?: number;
}

/** One shot of a shot list template as the app lays it out (B1492). */
export interface StoryboardTemplateSlot {
  beat: string;
  size: string;
  /** "A", "B", "AB" (who is seen) or "" (the writer decides). */
  who: string;
  speech: boolean;
  peak: boolean;
  seconds: number;
}

/** `GET .../shot-templates`: the owner's pick, the suggestion, the one in force and its shots at the film's length. */
export interface StoryboardShotTemplates {
  chosen: string;
  suggested: string;
  used: string;
  templates: { id: string; shots: number; seconds: number; beats: string[] }[];
  slots: StoryboardTemplateSlot[];
  /** The music video is cut to the attached song. */
  song: boolean;
}

export async function getStoryboardShotTemplates(projectId: string): Promise<StoryboardShotTemplates> {
  return await request("GET", `/api/storyboard/projects/${encodeURIComponent(projectId)}/shot-templates`);
}

export interface StoryboardFill {
  stretched: number;
  added: number;
  total: number;
  /** Still more than 10 % under the asked length. */
  short: boolean;
}

export interface StoryboardFilled {
  shots: StoryboardPlannedShot[];
  filled: StoryboardFill;
  shotCap: number;
  capReason: "memory" | "model";
  maxShots: number;
}

/** What "Make the score" would make: the music model that can run now, or the one the film needs. */
export interface StoryboardScoreStatus {
  wanted: boolean;
  made: boolean;
  seconds: number;
  caption: string;
  model: { id: string; name: string } | null;
  needed: { id: string; name: string; installed: boolean } | null;
  reason: string | null;
}

/** Making the score waits for the music model: up to fifteen minutes. */
export const SCORE_TIMEOUT_MS = 900000;

export interface StoryboardRework extends StoryboardModelFacts {
  shot: StoryboardPlannedShot;
  why: string;
}

export interface StoryboardDirection extends StoryboardModelFacts, StoryboardProjectPayload {
  reply: string;
  changes: StoryboardPlanChanges;
}

export interface StoryboardChatTurn {
  role: "user" | "assistant";
  text: string;
}

export async function getStoryboardPlanStatus(projectId: string): Promise<StoryboardPlanStatus> {
  return await request("GET", `${base(projectId)}/status`);
}

export async function proposeStoryboardPlan(
  projectId: string,
  body: { brief?: string; filmSeconds?: number | null; shots?: number | null },
): Promise<StoryboardProposal> {
  const payload: Record<string, unknown> = { brief: body.brief ?? "" };
  if (body.filmSeconds) payload.filmSeconds = body.filmSeconds;
  if (body.shots) payload.shots = body.shots;
  return await request("POST", `${base(projectId)}/propose`, payload, PLAN_TIMEOUT_MS);
}

/** The proposed shots lengthened, then added to by the model, until they reach the asked length. */
export async function fillStoryboardPlan(
  projectId: string,
  shots: StoryboardPlannedShot[],
  filmSeconds: number | null,
): Promise<StoryboardFilled> {
  const payload: Record<string, unknown> = { shots };
  if (filmSeconds) payload.filmSeconds = filmSeconds;
  return await request("POST", `${base(projectId)}/fill`, payload, PLAN_TIMEOUT_MS);
}

export async function getStoryboardScore(projectId: string): Promise<StoryboardScoreStatus> {
  return await request("GET", `/api/storyboard/projects/${encodeURIComponent(projectId)}/score`);
}

/** Makes the film's score and puts it on the music lane; the saved project comes back. */
export async function makeStoryboardScore(projectId: string): Promise<StoryboardProjectPayload> {
  return await request("POST", `/api/storyboard/projects/${encodeURIComponent(projectId)}/score`, {}, SCORE_TIMEOUT_MS);
}

export async function reworkStoryboardShot(
  projectId: string,
  shotId: string,
  message: string,
  history: StoryboardChatTurn[],
): Promise<StoryboardRework> {
  return await request("POST", `${base(projectId)}/rework`, { shotId, message, history }, PLAN_TIMEOUT_MS);
}

export async function directStoryboardPlan(projectId: string, message: string): Promise<StoryboardDirection> {
  return await request("POST", `${base(projectId)}/direct`, { message }, PLAN_TIMEOUT_MS);
}
