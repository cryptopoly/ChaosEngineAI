/**
 * The files and recordings of Transcribe, worked through one at a time, and the transcript that is open. It lives
 * outside the page: opening another page stops nothing and loses nothing (SND-02).
 */
import { cancelTranscribe, getLibraryItem, newRunId, parseVoiceErrorInfo, transcribeBlob, type TranscribeResult } from "../../../api/voice";
import type { VoiceLibraryItem } from "../../../types";
import { keepPage } from "../keepPage";
import { describeVoiceError, describeVoiceErrorInfo, type VoiceErrorView } from "../voiceErrorText";
import { voiceStore } from "../voiceStore";
import type { JobOptions } from "./TranscribeSettings";

export interface TranscribeJob {
  id: number;
  name: string;
  file: Blob;
  options: JobOptions;
  status: "queued" | "running" | "done" | "error" | "cancelled";
  error?: VoiceErrorView;
  /** The finished transcript in the Library. */
  libraryId?: string;
  /** The finished transcript when the Library could not take it: only this page has it. */
  unsaved?: VoiceLibraryItem;
  /** Why the Library did not take it, once it is known. */
  notSaved?: string;
  startedAt?: number;
  seconds?: number;
  note?: string;
}

export interface OpenTranscript {
  item: VoiceLibraryItem;
  audio: Blob | null;
}

export const transcribeJobs = voiceStore<TranscribeJob[]>([]);
export const openTranscript = voiceStore<OpenTranscript | null>(null);

const UNSAVED = "unsaved-";

export function isUnsaved(item: VoiceLibraryItem): boolean {
  return item.id.startsWith(UNSAVED);
}

let nextId = 1;
let working = false;
let current: { id: number; runId: string; controller: AbortController } | null = null;

transcribeJobs.subscribe(() => {
  keepPage("transcripts", transcribeJobs.get().some((job) => job.status === "queued" || job.status === "running" || job.unsaved));
});

export function patchJob(id: number, patch: Partial<TranscribeJob>): void {
  transcribeJobs.set((all) => all.map((job) => (job.id === id ? { ...job, ...patch } : job)));
}

export function addToTranscribe(files: Array<{ blob: Blob; name: string; note?: string }>, options: JobOptions): void {
  transcribeJobs.set((all) => [
    ...all,
    ...files.map(({ blob, name, note }) => ({ id: nextId++, name, file: blob, note, options, status: "queued" as const })),
  ]);
  void work();
}

/** The same file again, with the settings that are chosen now. */
export function transcribeAgain(id: number, options: JobOptions): void {
  patchJob(id, { status: "queued", error: undefined, options });
  void work();
}

export function cancelTranscribeJob(id: number): void {
  if (current?.id === id) {
    current.controller.abort();
    void cancelTranscribe(current.runId);
  } else {
    patchJob(id, { status: "cancelled" });
  }
}

export function removeTranscribeJob(id: number): void {
  transcribeJobs.set((all) => all.filter((job) => job.id !== id));
}

/** Takes the rows of transcripts that are in the Library off the list. */
export function clearFinishedJobs(): void {
  transcribeJobs.set((all) => all.filter((job) => !job.libraryId));
}

async function work(): Promise<void> {
  if (working) return;
  working = true;
  try {
    for (let job = nextJob(); job; job = nextJob()) await transcribe(job);
  } finally {
    working = false;
  }
}

function nextJob(): TranscribeJob | undefined {
  return transcribeJobs.get().find((job) => job.status === "queued");
}

async function transcribe(job: TranscribeJob): Promise<void> {
  const controller = new AbortController();
  const runId = newRunId();
  current = { id: job.id, runId, controller };
  patchJob(job.id, { status: "running", startedAt: Date.now() });
  try {
    const result = await transcribeBlob(job.file, job.name, {
      model: job.options.model || undefined,
      language: job.options.language || undefined,
      task: job.options.translate ? "translate" : "transcribe",
      words: true,
      speakers: job.options.speakers,
      speakerCount: job.options.speakerCount,
      save: true,
      runId,
      signal: controller.signal,
    });
    current = null;
    const saveError = parseVoiceErrorInfo(result.saveError);
    const done = {
      status: "done" as const,
      libraryId: result.libraryId,
      unsaved: result.libraryId ? undefined : unsavedItem(job, result),
      notSaved: saveError ? describeVoiceErrorInfo(saveError, "").sentence : undefined,
      seconds: result.seconds ?? undefined,
      note: result.note ?? job.note,
    };
    patchJob(job.id, done);
    // Show the first finished file, or this one if nothing is open. The row is done either way.
    if (!openTranscript.get()) await openJob({ ...job, ...done }).catch(() => undefined);
  } catch (err) {
    patchJob(job.id, controller.signal.aborted ? { status: "cancelled" } : { status: "error", error: describeVoiceError(err) });
  } finally {
    current = null;
  }
}

export async function openJob(job: TranscribeJob): Promise<void> {
  const item = job.unsaved ?? (job.libraryId ? await getLibraryItem(job.libraryId) : null);
  if (item) openTranscript.set({ item, audio: job.file });
}

/** The open transcript changed; one that is in no Library is changed in its row too. */
export function transcriptChanged(id: string, patch: Partial<VoiceLibraryItem>): void {
  openTranscript.set((now) => (now?.item.id === id ? { ...now, item: { ...now.item, ...patch } } : now));
  const row = transcribeJobs.get().find((job) => job.unsaved?.id === id);
  if (row?.unsaved) patchJob(row.id, { unsaved: { ...row.unsaved, ...patch } });
}

function unsavedItem(job: TranscribeJob, result: TranscribeResult): VoiceLibraryItem {
  return {
    id: `${UNSAVED}${job.id}`,
    kind: "transcript",
    title: job.name.replace(/\.[^.]+$/, ""),
    text: result.text,
    segments: result.segments,
    durationS: result.durationS,
    language: result.language,
    model: result.model,
    task: result.task,
    speakers: {},
  } as VoiceLibraryItem;
}
