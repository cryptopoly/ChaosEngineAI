/**
 * The Timeline step's client (WP6): the film's music (models, takes, the time a take takes, making takes, picking one
 * onto the music lane, the writer's words) and effects made at the playhead. Making waits for the model; picking and
 * an effect come back as the project payload, so the step reloads the project after them.
 */
import { request } from "../../../../api/storyboard";
import type { StoryboardProjectPayload } from "../../../../types";

/** Making music or a sound waits for the model: up to fifteen minutes (as the stage rail's score button). */
export const MAKE_TIMEOUT_MS = 900000;
const WRITE_TIMEOUT_MS = 300000;

export type TakeCount = 1 | 2 | 4;
export const TAKE_COUNTS: TakeCount[] = [1, 2, 4];

/** How long a run will take: measured from this computer's own runs of the model, else the catalogue's estimate. */
export interface TimeEstimate {
  seconds: number | null;
  /** The model's load time, inside `seconds` once, when it is not loaded. */
  coldSeconds?: number;
  basis: "measured" | "estimated";
  runs: number;
  /** Where an estimate's figures come from: "mlx" is a Mac. */
  lane?: string | null;
}

export interface AudioModelRow {
  id: string;
  name: string;
  ready: boolean;
  reason: string | null;
  minSeconds?: number | null;
  maxSeconds?: number | null;
  /** A licence that asks for its name, linked, where its music is made (ACE Music). */
  attribution?: string | null;
  attributionUrl?: string | null;
}

export interface MusicTake {
  id: string;
  title: string | null;
  caption: string;
  seconds: number | null;
  jobSeconds: number | null;
  model: string | null;
  modelName: string | null;
  seed: number | null;
  createdAt: number | null;
  onLane: boolean;
  missing: boolean;
}

export interface ScoreInfo {
  wanted: boolean;
  made: boolean;
  /** The take's length: the film's and the spare. */
  seconds: number;
  filmSeconds: number;
  spareSeconds: number;
  /** The brief's music sentences: the words a take is made from when none are typed. */
  caption: string;
  model: { id: string; name: string } | null;
  needed: { id: string; name: string; installed: boolean } | null;
  reason: string | null;
  /** The project's music model: null Automatic, "none", or a model id. */
  choice: string | null;
  models: AudioModelRow[];
  takes: MusicTake[];
  /** One take with `model`. */
  estimate: TimeEstimate | null;
}

export interface EffectsInfo {
  choice: string | null;
  models: AudioModelRow[];
  seconds: number;
  model: { id: string; name: string; minSeconds?: number | null; maxSeconds?: number | null } | null;
  needed: { id: string; name: string; installed: boolean } | null;
  reason: string | null;
  estimate: TimeEstimate | null;
}

const base = (projectId: string) => `/api/storyboard/projects/${encodeURIComponent(projectId)}`;

export async function getScoreInfo(projectId: string): Promise<ScoreInfo> {
  return await request("GET", `${base(projectId)}/score`);
}

/** Makes takes of the music (they wait for the model); none goes on the lane until one is picked. */
export async function makeScoreTakes(
  projectId: string,
  body: { count: TakeCount; caption: string; modelId?: string | null },
): Promise<StoryboardProjectPayload & { made: string[] }> {
  const payload: Record<string, unknown> = { count: body.count, caption: body.caption, place: false };
  if (body.modelId) payload.modelId = body.modelId;
  return await request("POST", `${base(projectId)}/score`, payload, MAKE_TIMEOUT_MS);
}

/** Puts a take on the music lane in place of the one there (null takes it off). One Undo step. */
export async function pickScoreTake(projectId: string, itemId: string | null, revision: number): Promise<StoryboardProjectPayload> {
  return await request("POST", `${base(projectId)}/score/pick`, { itemId, revision });
}

/** The music in words, from the brief, the length and the shots. Changes nothing. */
export async function writeScoreWords(projectId: string): Promise<{ words: string; model: string; seconds: number }> {
  return await request("POST", `${base(projectId)}/score/write`, {}, WRITE_TIMEOUT_MS);
}

export async function getEffectsInfo(projectId: string, seconds: number): Promise<EffectsInfo> {
  return await request("GET", `${base(projectId)}/effects?seconds=${encodeURIComponent(String(seconds))}`);
}

/** Makes one described sound and puts it on the effects lane at `at` seconds (one Undo step). */
export async function makeEffect(
  projectId: string,
  body: { caption: string; seconds: number; at: number },
): Promise<StoryboardProjectPayload> {
  return await request("POST", `${base(projectId)}/effects`, body, MAKE_TIMEOUT_MS);
}
