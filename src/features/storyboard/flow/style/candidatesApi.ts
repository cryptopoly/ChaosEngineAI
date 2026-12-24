/**
 * The Style and Cast steps' calls (WP2 and WP3): candidate picture jobs (make, watch, list, cancel, price) and the
 * writer's help (style words, suggested characters, one look). The writer's calls write nothing; the step applies
 * what it keeps as an op. Built on the storyboard client's `request`, so errors arrive as `StoryboardApiError`.
 */
import { request } from "../../../../api/storyboard";
import type { StoryboardCandidateEstimate, StoryboardCandidateJob, TooLarge, WaitingModel } from "../../../../types";
import type { Say } from "../../../../utils/saidText";

const base = (projectId: string) => `/api/storyboard/projects/${encodeURIComponent(projectId)}`;
/** A writer's answer can take a while on a large model. */
const WRITER_TIMEOUT_MS = 300_000;

export interface CandidatePrice {
  count: number;
  model: string | null;
  modelName: string | null;
  width: number | null;
  height: number | null;
  references: string[];
  note: string | null;
  /** The note as a key and its values (`castNote` words it); an older backend sends none. */
  noteSay?: Say | null;
  estimate: StoryboardCandidateEstimate | null;
  /** Plain sentences naming a picture model to install when none can run (empty when one can). */
  missing?: string[];
  /** The picture model on the disk that waits for its engine, when that is why none can run. */
  waiting?: WaitingModel | null;
  /** The film's own picture model is probably too large for this computer. */
  tooLarge?: TooLarge | null;
}

export interface WriterText {
  text: string;
  model: string;
  seconds: number;
}

export interface SuggestedCharacter {
  name: string;
  description: string;
  inEveryShot: boolean;
  /** D0260: how they sound when a clip says their lines, when the writer gave it. */
  voiceDescription?: string;
}

export async function getCandidateJob(projectId: string, jobId: string): Promise<StoryboardCandidateJob> {
  return (await request<{ job: StoryboardCandidateJob }>("GET", `${base(projectId)}/candidates/${encodeURIComponent(jobId)}`)).job;
}

export async function listCandidateJobs(projectId: string): Promise<StoryboardCandidateJob[]> {
  return (await request<{ jobs: StoryboardCandidateJob[] }>("GET", `${base(projectId)}/candidates`)).jobs;
}

export async function cancelCandidateJob(projectId: string, jobId: string): Promise<void> {
  await request("POST", `${base(projectId)}/candidates/${encodeURIComponent(jobId)}/cancel`, {});
}

export async function priceCandidates(projectId: string, refId: string, count: number): Promise<CandidatePrice> {
  const query = new URLSearchParams({ refId, count: String(count) });
  return await request<CandidatePrice>("GET", `${base(projectId)}/candidates/estimate?${query.toString()}`);
}

export async function writeStyleWords(projectId: string): Promise<WriterText> {
  return await request<WriterText>("POST", `${base(projectId)}/flow/style-words`, {}, WRITER_TIMEOUT_MS);
}

export async function suggestCharacters(projectId: string): Promise<{ characters: SuggestedCharacter[]; model: string }> {
  return await request("POST", `${base(projectId)}/flow/suggest-cast`, {}, WRITER_TIMEOUT_MS);
}

export async function describeReference(projectId: string, refId: string, name?: string): Promise<WriterText> {
  return await request<WriterText>("POST", `${base(projectId)}/flow/describe`, { refId, ...(name !== undefined ? { name } : {}) }, WRITER_TIMEOUT_MS);
}
