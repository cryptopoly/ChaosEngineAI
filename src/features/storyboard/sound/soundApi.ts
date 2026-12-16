/**
 * Film sound layers (B1491): the calls behind the Timeline step's sound card (`routes/storyboard_sound.py`). The
 * layer volumes, the levelling and the dip under speech are the `edit_project` op's `export.sound`; keeping a clip's
 * music is the `edit_shot` op's `keepClipMusic`.
 */
import { request } from "../../../api/storyboard";

const base = (projectId: string) => `/api/storyboard/projects/${encodeURIComponent(projectId)}`;

export interface AmbienceJob {
  id: string;
  projectId: string;
  state: "queued" | "running" | "done" | "failed" | "cancelled";
  /** Beds to make. */
  total: number;
  /** The first shot id of each scene given a bed. */
  made: string[];
  /** Clips whose own sound was measured first. */
  measured: number;
  source: "model" | "clips" | null;
  notes: string[];
  error: string | null;
}

export interface AmbienceScene {
  first: string;
  last: string;
  /** Shot numbers in the film. */
  shots: Array<number | null>;
  place: string | null;
  seconds: number;
  /** The bed's clip id, or null. */
  bed: string | null;
}

export interface AmbienceState {
  on: boolean;
  scenes: AmbienceScene[];
  left: number;
  /** How beds would be made here: the sound model, or cut from the scenes' own clip sound; null with `reason`. */
  how: "model" | "clips" | null;
  reason: string | null;
  model: { id: string; name: string | null } | null;
  unmeasured: number;
  /** Shots whose clip has music in its own sound, muted in the film. */
  music: Array<{ shotId: string; number: number | null; notes: number }>;
  estimate: { seconds: number | null; basis: "measured" | "estimated" } | null;
  job: AmbienceJob | null;
}

export async function getAmbience(projectId: string): Promise<AmbienceState> {
  return await request<AmbienceState>("GET", `${base(projectId)}/ambience`);
}

export async function makeAmbience(projectId: string): Promise<AmbienceJob> {
  return (await request<{ job: AmbienceJob }>("POST", `${base(projectId)}/ambience/make`, {})).job;
}

export async function getAmbienceJob(projectId: string, jobId: string): Promise<AmbienceJob> {
  return (await request<{ job: AmbienceJob }>("GET", `${base(projectId)}/ambience/${encodeURIComponent(jobId)}`)).job;
}

export async function cancelAmbienceJob(projectId: string, jobId: string): Promise<void> {
  await request("POST", `${base(projectId)}/ambience/${encodeURIComponent(jobId)}/cancel`, {});
}
