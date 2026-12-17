/**
 * One voice per character (B1489): the calls that speak a film's lines and suggest the cast's voices
 * (`routes/storyboard_voices.py`). A line's words and speaker, and a character's voice, are ordinary ops
 * (`set_lines`, `set_voices`, `edit_reference` field `voice`).
 */
import { request } from "../../../api/storyboard";

const base = (projectId: string) => `/api/storyboard/projects/${encodeURIComponent(projectId)}`;

export interface SpeakJob {
  id: string;
  projectId: string;
  state: "queued" | "running" | "done" | "failed" | "cancelled";
  total: number;
  /** Line ids spoken so far. */
  spoken: string[];
  /** Character id -> the voice given to them first. */
  picked: Record<string, string>;
  notes: string[];
  error: string | null;
  /** Unix seconds the job was made and ended (null while it runs). */
  createdAt?: number;
  finishedAt?: number | null;
}

export interface LinesState {
  total: number;
  left: number;
  /** Why no line can be spoken here (no voice is ready); null when one can. */
  speech: string | null;
  jobs: SpeakJob[];
}

export async function getLinesState(projectId: string): Promise<LinesState> {
  return await request<LinesState>("GET", `${base(projectId)}/lines`);
}

export async function speakLines(projectId: string, shotIds?: string[]): Promise<SpeakJob> {
  return (await request<{ job: SpeakJob }>("POST", `${base(projectId)}/lines/speak`, shotIds ? { shotIds } : {})).job;
}

export async function getSpeakJob(projectId: string, jobId: string): Promise<SpeakJob> {
  return (await request<{ job: SpeakJob }>("GET", `${base(projectId)}/lines/${encodeURIComponent(jobId)}`)).job;
}

export async function cancelSpeakJob(projectId: string, jobId: string): Promise<void> {
  await request("POST", `${base(projectId)}/lines/${encodeURIComponent(jobId)}/cancel`, {});
}

export async function suggestVoices(projectId: string): Promise<{ voices: Record<string, string>; speech: string | null }> {
  return await request("POST", `${base(projectId)}/voices/suggest`, {});
}
