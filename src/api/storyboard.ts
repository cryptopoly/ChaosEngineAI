/**
 * Storyboard API client (``/api/storyboard/*``).
 *
 * Every call that changes a project sends the ``revision`` the caller last saw. A stale one answers
 * 409 with the current project; that is raised as a `StoryboardRevisionConflict` that carries the
 * fresh project so the caller can adopt it and tell the user. Other failures raise `StoryboardApiError`.
 * Project media needs the bearer token, so files are fetched as blob URLs (`fetchStoryboardFileBlobUrl`).
 */

import { apiFetch, readErrorDetail } from "./index";
import type {
  StoryboardBatchStatus,
  StoryboardColourOverview,
  StoryboardCandidateJob,
  StoryboardCandidateRequest,
  StoryboardRunAnyway,
  StoryboardCutPlan,
  StoryboardSongAnalysis,
  StoryboardSongVocals,
  StoryboardBatchWhat,
  VariationCount,
  StoryboardExportPreset,
  StoryboardFlowStep,
  StoryboardGuide,
  StoryboardListRow,
  StoryboardOpArgs,
  StoryboardOpName,
  StoryboardProject,
  StoryboardPeaks,
  StoryboardProjectPayload,
  StoryboardRenderJob,
  TooLarge,
  WaitingModel,
} from "../types";

export class StoryboardApiError extends Error {
  readonly status: number;
  /** A machine-readable reason from the backend, e.g. "install-ffmpeg" when video tools are missing. */
  readonly code: string | null;
  constructor(message: string, status: number, code: string | null = null) {
    super(message);
    this.name = "StoryboardApiError";
    this.status = status;
    this.code = code;
  }
}

/** The project changed since the caller loaded it; `project` is the current one. */
export class StoryboardRevisionConflict extends StoryboardApiError {
  readonly project: StoryboardProject;
  readonly revision: number;
  constructor(message: string, project: StoryboardProject) {
    super(message, 409);
    this.name = "StoryboardRevisionConflict";
    this.project = project;
    this.revision = project.revision;
  }
}

/** Reads the 409 body of a stale revision; null when it is some other 409 (a busy render, for example). */
export function parseRevisionConflict(status: number, body: unknown): StoryboardRevisionConflict | null {
  if (status !== 409 || !body || typeof body !== "object") return null;
  const detail = (body as { detail?: unknown }).detail;
  if (!detail || typeof detail !== "object") return null;
  const { message, project } = detail as { message?: unknown; project?: unknown };
  if (!project || typeof project !== "object" || typeof (project as StoryboardProject).revision !== "number") return null;
  return new StoryboardRevisionConflict(typeof message === "string" ? message : "Revision conflict", project as StoryboardProject);
}

export async function request<T>(
  method: "GET" | "POST" | "DELETE",
  path: string,
  body?: object,
  timeoutMs = 60000,
): Promise<T> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await apiFetch(path, {
      method,
      headers: body ? { "Content-Type": "application/json" } : undefined,
      body: body ? JSON.stringify(body) : undefined,
      signal: controller.signal,
    });
    return await readResponse<T>(response);
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      throw new StoryboardApiError(`Request to ${path} timed out after ${Math.round(timeoutMs / 1000)}s`, 0);
    }
    throw err;
  } finally {
    clearTimeout(timer);
  }
}

/** The ``detail.code`` of an error body, when the backend sent one. */
export function errorCodeOf(body: unknown): string | null {
  const detail = body && typeof body === "object" ? (body as { detail?: unknown }).detail : null;
  const code = detail && typeof detail === "object" ? (detail as { code?: unknown }).code : null;
  return typeof code === "string" ? code : null;
}

async function readResponse<T>(response: Response): Promise<T> {
  if (response.ok) return (await response.json()) as T;
  let parsed: unknown = null;
  try {
    parsed = await response.clone().json();
  } catch {
    parsed = null;
  }
  const conflict = parseRevisionConflict(response.status, parsed);
  if (conflict) throw conflict;
  throw new StoryboardApiError(
    await readErrorDetail(response, `Request failed with status ${response.status}`),
    response.status,
    errorCodeOf(parsed),
  );
}

const base = (projectId: string) => `/api/storyboard/projects/${encodeURIComponent(projectId)}`;

// ---- projects ----
export async function listStoryboardProjects(): Promise<StoryboardListRow[]> {
  return (await request<{ projects: StoryboardListRow[] }>("GET", "/api/storyboard/projects")).projects;
}

export async function createStoryboardProject(
  name: string,
  defaults?: Record<string, unknown>,
  editor = false,
): Promise<StoryboardProjectPayload> {
  return await request("POST", "/api/storyboard/projects", { name, ...(defaults ? { defaults } : {}), ...(editor ? { editor } : {}) });
}

/** "Save as variant" (D0224): a copy of the project under `name`, sharing its media; the new project. */
export async function saveStoryboardVariant(projectId: string, name: string): Promise<StoryboardProjectPayload> {
  return await request("POST", `${base(projectId)}/variant`, { name }, 120000);
}

/** One shot clip's light preview copy: `none` plays the clip itself, `ready` plays `proxy`. */
export interface StoryboardProxy {
  state: "none" | "pending" | "running" | "ready" | "failed";
  proxy: string | null;
}

/** The preview copy of each shot clip (project-relative path), queuing the ones still missing. */
export async function getStoryboardProxies(projectId: string): Promise<Record<string, StoryboardProxy>> {
  const answer = await request<{ clips: Record<string, StoryboardProxy> }>("POST", `${base(projectId)}/proxies`, undefined, 120000);
  return answer.clips;
}

/** A video, picture or sound dropped where no file path is known; the answer's handle goes to `add_media`. */
export async function uploadStoryboardMedia(file: Blob): Promise<{ handle: string; bytes: number }> {
  const response = await apiFetch("/api/storyboard/uploads/media", {
    method: "POST",
    headers: { "Content-Type": "application/octet-stream" },
    body: file,
  });
  return await readResponse<{ handle: string; bytes: number }>(response);
}

export async function getStoryboardProject(projectId: string): Promise<StoryboardProjectPayload> {
  return await request("GET", base(projectId));
}

/** Read-only: the guide block alone (quality, lip-sync coverage, failures, export readiness, stages). Every
 *  project payload carries the same block as `guide`. */
export async function getStoryboardGuide(projectId: string): Promise<{ projectId: string; revision: number; guide: StoryboardGuide }> {
  return await request("GET", `${base(projectId)}/guide`, undefined, 30000);
}

export async function deleteStoryboardProject(projectId: string, revision: number): Promise<{ deleted: string }> {
  return await request("DELETE", `${base(projectId)}?revision=${revision}`);
}

// ---- ops ----
export async function runStoryboardOp<K extends StoryboardOpName>(
  projectId: string,
  revision: number,
  op: K,
  args: StoryboardOpArgs[K],
): Promise<StoryboardProjectPayload> {
  // Bringing in many big files copies, hashes and measures each one first: give that longer.
  return await request("POST", `${base(projectId)}/ops`, { revision, op, args }, op === "add_media" ? 1_800_000 : 120000);
}

type OpWrapper<K extends StoryboardOpName> = (
  projectId: string,
  revision: number,
  args: StoryboardOpArgs[K],
) => Promise<StoryboardProjectPayload>;

function wrap<K extends StoryboardOpName>(op: K): OpWrapper<K> {
  return (projectId, revision, args) => runStoryboardOp(projectId, revision, op, args);
}

/** One typed wrapper per op name. */
export const storyboardOps = {
  editProject: wrap("edit_project"),
  addReference: wrap("add_reference"),
  editReference: wrap("edit_reference"),
  removeReference: wrap("remove_reference"),
  addShot: wrap("add_shot"),
  editShot: wrap("edit_shot"),
  removeShot: wrap("remove_shot"),
  reorder: wrap("reorder"),
  lock: wrap("lock"),
  pickTake: wrap("pick_take"),
  markRedo: wrap("mark_redo"),
  setKept: wrap("set_kept"),
  importTake: wrap("import_take"),
  setEndImage: wrap("set_end_image"),
  setVocalClip: wrap("set_vocal_clip"),
  relink: wrap("relink"),
  addAudio: wrap("add_audio"),
  editAudio: wrap("edit_audio"),
  removeAudio: wrap("remove_audio"),
  setCaptions: wrap("set_captions"),
  addCaption: wrap("add_caption"),
  editCaption: wrap("edit_caption"),
  removeCaption: wrap("remove_caption"),
  // Schema 4, the step flow (backend_service/storyboard/flow_ops.py).
  pickCandidate: wrap("pick_candidate"),
  discardCandidates: wrap("discard_candidates"),
  setFlow: wrap("set_flow"),
  setClipSize: wrap("set_clip_size"),
  extendShot: wrap("extend_shot"),
  setShotCast: wrap("set_shot_cast"),
  setLengths: wrap("set_lengths"),
  // WP3, the Style and Cast steps (backend_service/storyboard/cast_ops.py).
  addCharacters: wrap("add_characters"),
  addOwnCandidate: wrap("add_own_candidate"),
};

/**
 * Ask for candidate pictures of a style, character or place (schema 4). Answers the queued job; until the generator
 * is built the backend answers 501 with `detail.code` "not-built" and the job it would run.
 */
export async function requestStoryboardCandidates(projectId: string, body: StoryboardCandidateRequest): Promise<{ job: StoryboardCandidateJob }> {
  return await request("POST", `${base(projectId)}/candidates`, body);
}

/** The step or view the owner has open (`flow.step`), so the project reopens there. Not an edit: no new revision. */
export async function rememberStoryboardStep(projectId: string, step: StoryboardFlowStep): Promise<{ projectId: string; step: StoryboardFlowStep }> {
  return await request("POST", `${base(projectId)}/flow/step`, { step });
}

export async function undoStoryboard(projectId: string, revision: number): Promise<StoryboardProjectPayload> {
  return await request("POST", `${base(projectId)}/undo`, { revision });
}

export async function redoStoryboard(projectId: string, revision: number): Promise<StoryboardProjectPayload> {
  return await request("POST", `${base(projectId)}/redo`, { revision });
}

// ---- batches ----
export async function startStoryboardBatch(
  projectId: string,
  options: {
    /** Null starts it for the project as it is now, whatever its revision. */
    revision: number | null; what?: StoryboardBatchWhat; shotIds?: string[]; force?: boolean;
    /** Variations: null or absent makes them at the size of what they vary; true / false asks for draft / full size. */
    draft?: boolean | null;
    /** Variations only: how many per shot. */
    count?: VariationCount;
    /** `more-clips` on one shot: the take whose picture the clips start from (default: the take in use). */
    takeId?: string;
    /** For this run only. */
    runAnyway?: StoryboardRunAnyway[];
  },
): Promise<StoryboardBatchStatus & { batchId: string }> {
  const { revision, what = "both", shotIds, force = false, draft = false, count, takeId, runAnyway } = options;
  const variation = what === "more-stills" || what === "more-clips";
  const size = variation ? (typeof draft === "boolean" ? { draft } : {}) : draft ? { draft } : {};
  return await request("POST", `${base(projectId)}/batches`, {
    revision, what, shotIds: shotIds ?? null, force, ...size, ...(count ? { count } : {}), ...(takeId ? { takeId } : {}),
    ...(runAnyway?.length ? { runAnyway } : {}),
  });
}

export async function getStoryboardBatch(projectId: string, batchId: string): Promise<StoryboardBatchStatus> {
  return await request("GET", `${base(projectId)}/batches/${encodeURIComponent(batchId)}`, undefined, 15000);
}

export async function cancelStoryboardBatch(projectId: string, batchId: string): Promise<{ cancelled: boolean }> {
  return await request("POST", `${base(projectId)}/batches/${encodeURIComponent(batchId)}/cancel`);
}

/** Stop a running batch after the step in progress; it becomes `paused` and keeps its remaining steps (S-M1). */
export async function pauseStoryboardBatch(projectId: string, batchId: string): Promise<{ pausing: boolean }> {
  return await request("POST", `${base(projectId)}/batches/${encodeURIComponent(batchId)}/pause`);
}

/** Continue a paused batch from its remaining steps (S-M1), with the "Run anyway" it was started with. A new one goes with
 * it when something the first named has changed since. */
export async function resumeStoryboardBatch(
  projectId: string,
  batchId: string,
  revision: number,
  runAnyway: StoryboardRunAnyway[] = [],
): Promise<StoryboardBatchStatus & { batchId: string }> {
  return await request("POST", `${base(projectId)}/batches/${encodeURIComponent(batchId)}/resume`, {
    revision, ...(runAnyway.length ? { runAnyway } : {}),
  });
}

// ---- song, cut plan and lyric captions (S-M1) ----
/** Attach a song from the Music library (`libraryId`) or a file (`path`: local path or `upload:` handle) and analyse it. */
export async function attachStoryboardSong(
  projectId: string,
  body: { revision: number; libraryId?: string; path?: string; title?: string; addToMixer?: boolean; lyrics?: string },
): Promise<StoryboardProjectPayload & { analysis: StoryboardSongAnalysis }> {
  return await request("POST", `${base(projectId)}/song`, body, 300000);
}

/** B1581: the song's words out of the shots' spoken lines (with their voices and the ambience beds), and the song's
 *  cut lengths back, in one Undo. */
export async function takeSongLinesOut(
  projectId: string,
  body: { revision: number },
): Promise<StoryboardProjectPayload & { linesOut: { lines: number; voices: number; beds: number; lengths: number; total: number } }> {
  return await request("POST", `${base(projectId)}/song/lines-out`, body, 120000);
}

/** Shots cut to the attached song's sections and beats; nothing is written (apply with `apply_plan`). */
export async function proposeStoryboardCutPlan(
  projectId: string,
  body: { maxShotSeconds?: number; minShotSeconds?: number; keepPrompts?: boolean } = {},
): Promise<StoryboardCutPlan> {
  return await request("POST", `${base(projectId)}/cut-plan`, body);
}

/** Song to lip-sync shots (FU-371): each shot gets its slice of the vocal stem (or the song), sung, 0.4 s lead-in. */
export async function attachStoryboardSongVocals(
  projectId: string,
  body: { revision: number; stemPath?: string },
): Promise<StoryboardProjectPayload & { vocals: StoryboardSongVocals }> {
  return await request("POST", `${base(projectId)}/song/vocals`, body, 300000);
}

/** Whether lyric captions can be timed by speech-to-text on this machine. */
export async function getLyricsSpeechStatus(): Promise<{ ready: boolean; reason: string | null }> {
  return await request("GET", "/api/storyboard/lyrics/speech", undefined, 15000);
}

/** Time the song's lyrics as captions on its mixer clip (from the sections, or by speech-to-text). */
export async function makeStoryboardLyricCaptions(
  projectId: string,
  body: { revision: number; timing?: "auto" | "sections" | "speech"; language?: string },
): Promise<StoryboardProjectPayload & { timing: "sections" | "speech"; notes: string[] }> {
  return await request("POST", `${base(projectId)}/lyrics/captions`, body, 1800000);
}

/** B1569: the song's lyrics written down by speech-to-text (a first draft) and timed as captions on its clip. */
export async function transcribeStoryboardLyrics(
  projectId: string,
  body: { revision: number; language?: string },
): Promise<StoryboardProjectPayload & { timing: "speech"; notes: string[] }> {
  return await request("POST", `${base(projectId)}/lyrics/transcribe`, body, 1800000);
}

// ---- renders (used by the Mixer) ----
export async function startStoryboardRender(
  projectId: string,
  revision: number,
  preview = true,
): Promise<{ render: StoryboardRenderJob }> {
  return await request("POST", `${base(projectId)}/render`, { revision, preview, notify: !preview });
}

/** Transcribe the voice clips (or the named ones) into captions. Slow: it runs the speech model. */
export async function generateStoryboardCaptions(
  projectId: string,
  revision: number,
  options: { clipIds?: string[]; language?: string } = {},
): Promise<StoryboardProjectPayload & { notes: string[] }> {
  return await request("POST", `${base(projectId)}/captions/generate`, { revision, ...options }, 1800000);
}

/** Write the captions as an .srt in the project's exports folder. */
export async function exportStoryboardCaptions(projectId: string): Promise<{ file: string; cues: number }> {
  return await request("POST", `${base(projectId)}/captions/export`);
}

/** Write the cut as an OpenTimelineIO file for an editor. */
export async function exportStoryboardOtio(projectId: string): Promise<{ file: string; warnings: string[] }> {
  return await request("POST", `${base(projectId)}/otio`);
}

/** `hasPreview`: exports/preview.mp4 is there (absent from an older backend). */
export async function getStoryboardRender(projectId: string): Promise<{ render: StoryboardRenderJob | null; hasPreview?: boolean }> {
  return await request("GET", `${base(projectId)}/render`, undefined, 15000);
}

export async function cancelStoryboardRender(projectId: string): Promise<{ cancelled: boolean }> {
  return await request("POST", `${base(projectId)}/render/cancel`);
}

// ---- bundles ----
export async function exportStoryboardBundle(projectId: string): Promise<{ file: string; bytes: number }> {
  return await request("POST", `${base(projectId)}/bundle`, undefined, 600000);
}

/** Import a `.chaosfilm`: the raw bytes of a picked file, or `{ path }` for a file on this machine. */
export async function importStoryboardBundle(source: Blob | { path: string }): Promise<StoryboardProjectPayload> {
  if ("path" in source) return await request("POST", "/api/storyboard/import", { path: source.path }, 600000);
  const response = await apiFetch("/api/storyboard/import", {
    method: "POST",
    headers: { "Content-Type": "application/octet-stream" },
    body: source,
  });
  return await readResponse<StoryboardProjectPayload>(response);
}

/** What a batch would cost (``POST .../estimate``). Unknown parts are null; ``missing`` names absent models. */
/** One pass of `StoryboardEstimate.passes`, priced for its own model and size. */
export interface StoryboardPassEstimate {
  shots: number;
  stills: number;
  clips: number;
  /** Draft: the stills only (clips are optional, see `clipSeconds`). Final: stills and clips. */
  seconds: number | null;
  stillSeconds: number | null;
  clipSeconds: number | null;
  basis: "measured" | "estimated" | null;
  imageModel: string | null;
  videoModel: string | null;
  width: number;
  height: number;
  /** Final only: no shot is kept yet, so every shot is priced. */
  assumedAllKept?: boolean;
  /** Draft only: draft clips have their own size (the clip model's shape). */
  clipWidth?: number;
  clipHeight?: number;
  fromTakes?: boolean;
  tooLong?: StoryboardTooLong | null;
}

export interface StoryboardEstimate {
  what: StoryboardBatchWhat;
  shots: number;
  stills: number;
  clips: number;
  seconds: number | null;
  peakGb: number | null;
  totalGb: number | null;
  /** A model runs on a graphics card whose memory the app cannot read: `totalGb` is the computer's, not the card's. */
  cardMemoryUnknown?: boolean;
  diskMb: number | null;
  basis: "measured" | "estimated" | null;
  missing: string[];
  /** Per kind in `missing`, the model on the disk that waits for its engine, if that is why. */
  waiting?: { image?: WaitingModel; video?: WaitingModel };
  /** A model chosen for the film that is probably too large here: it is used, with a warning. */
  tooLarge?: { image?: TooLarge; video?: TooLarge };
  imageModel: string | null;
  videoModel: string | null;
  stillSeconds?: number | null;
  clipSeconds?: number | null;
  /** Whether the batch fits in free memory now; "chat-unloads": only without the chat model, which steps aside for it. */
  room?: "fits" | "chat-unloads" | "short" | "unknown";
  /** Both passes for the same shots: drafts and the final pass on the kept shots. */
  passes?: { draft: StoryboardPassEstimate; final: StoryboardPassEstimate; all?: StoryboardPassEstimate };
  /** Variations (`more-stills` / `more-clips`) only: how many a shot. */
  count?: number;
  /** Variations only: every shot priced at the draft size (true) or the full size (false); null when they differ. */
  draft?: boolean | null;
  /** Variations only: the size they are priced at; null when the shots differ. */
  width?: number | null;
  height?: number | null;
  /** Variations only: the sentence a batch with this request would be refused with before it starts; null when it would start. */
  refusal?: string | null;
  /** Priced from this project's takes at another size (drafts), scaled by the model's curve. */
  fromTakes?: boolean;
  /** Clips too long to fit this computer's memory at this size (shot numbers and ids) and the longest length that fits. */
  tooLong?: StoryboardTooLong | null;
}

export interface StoryboardTooLong {
  shots: number[];
  shotIds: string[];
  longest: number | null;
  width: number;
  height: number;
}

export async function estimateStoryboardBatch(
  projectId: string,
  body: {
    what: StoryboardBatchWhat; shotIds?: string[]; draft?: boolean | null; count?: VariationCount; takeId?: string;
    /** Shots not written yet, priced in place of `shotIds`: `shots` of `seconds` each, `refs` reference pictures a picture. */
    planned?: { shots: number; seconds: number; refs?: number };
    /** Price the pictures as made after the style and cast pictures still to make (the whole film's price). */
    referencesMade?: boolean;
  },
): Promise<StoryboardEstimate> {
  return await request("POST", `${base(projectId)}/estimate`, body, 30000);
}

/** An installed still model with the catalogue time for one still at the asked size. */
export interface StoryboardStillModel {
  id: string;
  name: string;
  fit: string | null;
  territoryRestricted: boolean;
  secondsPerStill: number | null;
}

/** The still models and what Automatic picks: `fast` for Make and drafts, `quality` for the final pass. */
export interface StoryboardStillModels {
  models: StoryboardStillModel[];
  fast: string | null;
  quality: string | null;
  /** Automatic's pick for Make is the installed model that keeps a character's look, not the fastest. */
  fastKeepsLook?: boolean;
  width: number;
  height: number;
}

export async function getStoryboardStillModels(width: number, height: number, cast = false): Promise<StoryboardStillModels> {
  return await request("GET", `/api/storyboard/still-models?width=${width}&height=${height}${cast ? "&cast=true" : ""}`, undefined, 15000);
}

/**
 * Send a picture the user chose, dropped or pasted (PNG, JPEG or WebP; the type is read from its bytes). The
 * answer is an ``upload:`` handle that ``add_reference`` and ``edit_reference`` take in place of a path.
 */
export async function uploadStoryboardPicture(picture: Blob): Promise<{ handle: string; bytes: number }> {
  const response = await apiFetch("/api/storyboard/uploads", {
    method: "POST",
    headers: { "Content-Type": "application/octet-stream" },
    body: picture,
  });
  return await readResponse<{ handle: string; bytes: number }>(response);
}

// ---- files ----
/** Short side in pixels of a picture thumbnail (``thumb`` on the files route). */
export type StoryboardThumbSize = 128 | 256 | 512;

/** The API path of a file inside a project (``media/...`` or ``exports/...``). */
export function storyboardFilePath(projectId: string, rel: string): string {
  return `${base(projectId)}/files?path=${encodeURIComponent(rel)}`;
}

/**
 * Fetch a project file with the API token and wrap it in an object URL. The caller revokes it
 * (`URL.revokeObjectURL`) when it no longer needs it.
 */
export async function fetchStoryboardFileBlobUrl(projectId: string, rel: string, thumb?: StoryboardThumbSize): Promise<string> {
  const path = storyboardFilePath(projectId, rel) + (thumb ? `&thumb=${thumb}` : "");
  const response = await apiFetch(path, { method: "GET" });
  if (!response.ok) {
    throw new StoryboardApiError(`Failed to load ${rel} (${response.status})`, response.status);
  }
  return URL.createObjectURL(await response.blob());
}

// ---- colour finish (B1490) ----
/** Each film shot's scene and the shot it is colour matched to. */
export async function getStoryboardColour(projectId: string): Promise<StoryboardColourOverview> {
  return await request("GET", `${base(projectId)}/colour`);
}

/** One frame of a shot before or after its colour finish, as an object URL the caller revokes. */
export async function fetchStoryboardColourFrame(projectId: string, shotId: string, which: "before" | "after"): Promise<string> {
  const path = `${base(projectId)}/colour/frame?shot=${encodeURIComponent(shotId)}&which=${which}`;
  const response = await apiFetch(path, { method: "GET" });
  if (!response.ok) {
    throw new StoryboardApiError(await readErrorDetail(response, `Failed to load the frame (${response.status})`), response.status);
  }
  return URL.createObjectURL(await response.blob());
}

/** Peak buckets are bounded by the server (32 to 4000). */
export const PEAKS_MIN_BUCKETS = 32;
export const PEAKS_MAX_BUCKETS = 4000;

/** Waveform peaks of a project file (an audio clip, or a shot's clip for its own sound). */
export async function getStoryboardPeaks(projectId: string, rel: string, buckets = 400): Promise<StoryboardPeaks> {
  const count = Math.max(PEAKS_MIN_BUCKETS, Math.min(PEAKS_MAX_BUCKETS, Math.round(buckets)));
  return await request("GET", `${base(projectId)}/peaks?path=${encodeURIComponent(rel)}&buckets=${count}`, undefined, 120000);
}

/**
 * The size in bytes of a project file. A one-byte range request answers it when the response header is
 * readable (it is hidden from cross-origin pages unless the server exposes it); otherwise the file is read.
 */
export async function fetchStoryboardFileSize(projectId: string, rel: string): Promise<number> {
  const path = storyboardFilePath(projectId, rel);
  const probe = await apiFetch(path, { method: "GET", headers: { Range: "bytes=0-0" } });
  if (!probe.ok) throw new StoryboardApiError(`Failed to read ${rel} (${probe.status})`, probe.status);
  const total = /\/(\d+)$/.exec(probe.headers.get("Content-Range") ?? "");
  if (total) return Number(total[1]);
  if (probe.status !== 206) return (await probe.blob()).size;
  const full = await apiFetch(path, { method: "GET" });
  if (!full.ok) throw new StoryboardApiError(`Failed to read ${rel} (${full.status})`, full.status);
  return (await full.blob()).size;
}

/** The bundled sample film (S12): whether this install has it, and what its card shows. */
export interface StoryboardSampleInfo {
  available: boolean;
  name?: string;
  shots?: number;
  seconds?: number;
  aspect?: StoryboardExportPreset;
  resolution?: string;
  fps?: number;
  poster?: boolean;
}

export async function getStoryboardSample(): Promise<StoryboardSampleInfo> {
  return await request("GET", "/api/storyboard/sample", undefined, 15000);
}

/** Copies the sample into the storyboards folder as an ordinary new project, named `name` when given. */
export async function installStoryboardSample(name?: string): Promise<StoryboardProjectPayload> {
  return await request("POST", "/api/storyboard/sample", name ? { name } : {}, 120000);
}

/** The sample's first still as an object URL (revoke it when done). */
export async function fetchStoryboardSamplePosterUrl(): Promise<string> {
  const response = await apiFetch("/api/storyboard/sample/poster", { method: "GET" });
  if (!response.ok) throw new StoryboardApiError(`Failed to load the sample picture (${response.status})`, response.status);
  return URL.createObjectURL(await response.blob());
}
