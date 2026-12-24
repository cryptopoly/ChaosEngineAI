/**
 * Changes to transcripts on their way to the Library. A change whose save fails stays here, is tried again, and is
 * still there when the transcript is opened again, also after another page was open in between.
 */
import { VoiceApiError, saveMadeTranscript, updateLibraryItem } from "../../../api/voice";
import type { VoiceLibraryPatch } from "../../../types";
import { keepPage } from "../keepPage";
import { describeVoiceError } from "../voiceErrorText";
import { voiceStore } from "../voiceStore";
import { openTranscript, patchJob, transcribeJobs, transcriptChanged } from "./transcribeQueue";

const SAVE_DELAY_MS = 800;
const FIRST_RETRY_MS = 10_000;
const LONGEST_RETRY_MS = 5 * 60_000;

export interface WaitingChange {
  patch: VoiceLibraryPatch;
  /** Why the last try failed; null while a try is on its way. */
  failed: string | null;
}

export const waitingChanges = voiceStore<Record<string, WaitingChange | undefined>>({});

const timers = new Map<string, ReturnType<typeof setTimeout>>();
const tries = new Map<string, number>();
const saving = new Set<string>();
const savingRows = new Set<number>();

waitingChanges.subscribe(() => keepPage("transcript-changes", Object.values(waitingChanges.get()).some(Boolean)));

function put(id: string, change: WaitingChange | undefined): void {
  waitingChanges.set((all) => ({ ...all, [id]: change }));
}

function saveIn(id: string, ms: number): void {
  clearTimeout(timers.get(id));
  timers.set(id, setTimeout(() => void saveTranscript(id), ms));
}

export function changeTranscript(id: string, patch: VoiceLibraryPatch): void {
  put(id, { patch: { ...waitingChanges.get()[id]?.patch, ...patch }, failed: null });
  saveIn(id, SAVE_DELAY_MS);
}

/** Save what waits for this transcript now. */
export async function saveTranscript(id: string): Promise<void> {
  const change = waitingChanges.get()[id];
  if (!change || saving.has(id)) return;
  clearTimeout(timers.get(id));
  saving.add(id);
  if (change.failed !== null) put(id, { ...change, failed: null });
  try {
    const item = await updateLibraryItem(id, change.patch);
    tries.delete(id);
    const newer = Object.entries(waitingChanges.get()[id]?.patch ?? {}).filter(
      ([field, value]) => change.patch[field as keyof VoiceLibraryPatch] !== value,
    );
    transcriptChanged(id, item);
    put(id, newer.length > 0 ? { patch: Object.fromEntries(newer), failed: null } : undefined);
    if (newer.length > 0) saveIn(id, SAVE_DELAY_MS);
  } catch (err) {
    const patch = waitingChanges.get()[id]?.patch ?? change.patch;
    put(id, { patch, failed: describeVoiceError(err).sentence });
    // A transcript that was deleted does not come back.
    if (err instanceof VoiceApiError && err.status === 404) return;
    const tried = tries.get(id) ?? 0;
    tries.set(id, tried + 1);
    saveIn(id, Math.min(FIRST_RETRY_MS * 2 ** tried, LONGEST_RETRY_MS));
  } finally {
    saving.delete(id);
  }
}

/** Save the finished transcript of a row that the Library did not take at first. */
export async function saveUnsavedTranscript(jobId: number): Promise<void> {
  const row = () => transcribeJobs.get().find((job) => job.id === jobId);
  const job = row();
  if (!job?.unsaved || savingRows.has(jobId)) return;
  const sent = job.unsaved;
  savingRows.add(jobId);
  try {
    const saved = await saveMadeTranscript(sent, job.file, job.name);
    // What was changed while it was on its way, and a title of the person's own.
    const { title, segments, text, speakers } = row()?.unsaved ?? sent;
    patchJob(jobId, { libraryId: saved.id, unsaved: undefined, notSaved: undefined });
    const open = openTranscript.get();
    if (open?.item.id === sent.id) openTranscript.set({ ...open, item: { ...saved, title, segments, text, speakers } });
    if (title !== saved.title || segments !== sent.segments || speakers !== sent.speakers) {
      changeTranscript(saved.id, { title, segments, text, speakers });
    }
  } catch (err) {
    patchJob(jobId, { notSaved: describeVoiceError(err).sentence });
  } finally {
    savingRows.delete(jobId);
  }
}
