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

/** A character with a line a voice speaks for whom no voice here fits (bug N): what their words say they are. */
export interface VoiceNoFit {
  refId: string;
  gender: "female" | "male" | null;
  age: "old" | "young" | null;
}

export interface LinesState {
  total: number;
  left: number;
  /** Why no line can be spoken here (no voice is ready); null when one can. */
  speech: string | null;
  /** D0260: lines the clips say themselves. */
  inClip?: number;
  /** Bug N: characters no voice here fits; their lines a voice would speak stay silent. */
  noFit?: VoiceNoFit[];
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
