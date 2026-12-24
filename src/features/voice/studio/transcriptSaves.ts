/**
 * Changes to transcripts on their way to the Library. A change whose save fails stays here, is tried again, and is
 * still there when the transcript is opened again, also after another page was open in between.
 */
import { VoiceApiError, saveMadeTranscript, updateLibraryItem } from "../../../api/voice";
import type { VoiceLibraryPatch } from "../../../types";
import { keepPage } from "../keepPage";
import { describeVoiceError } from "../voiceErrorText";
import { voiceStore } from "../voiceStore";
import { openTranscript, patchJob, removeTranscribeJob, transcribeJobs, transcriptChanged } from "./transcribeQueue";

const SAVE_DELAY_MS = 800;
const FIRST_RETRY_MS = 10_000;
const LONGEST_RETRY_MS = 5 * 60_000;

export interface WaitingChange {
  patch: VoiceLibraryPatch;
  /** Why the last try failed; null while a try is on its way. */
  failed: string | null;
  /** The transcript is no longer in the Library, so this can never be saved. */
  deleted?: boolean;
}

export const waitingChanges = voiceStore<Record<string, WaitingChange | undefined>>({});

const timers = new Map<string, ReturnType<typeof setTimeout>>();
const tries = new Map<string, number>();
const saving = new Set<string>();
const savingRows = new Set<number>();

waitingChanges.subscribe(() => {
  keepPage("transcript-changes", Object.values(waitingChanges.get()).some((change) => change && !change.deleted));
});

function put(id: string, change: WaitingChange | undefined): void {
  waitingChanges.set((all) => ({ ...all, [id]: change }));
}

function saveIn(id: string, ms: number): void {
  clearTimeout(timers.get(id));
  timers.set(id, setTimeout(() => void saveTranscript(id), ms));
}

export function changeTranscript(id: string, patch: VoiceLibraryPatch): void {
  const now = waitingChanges.get()[id];
  const all = { ...now?.patch, ...patch };
  if (now?.deleted) return put(id, { ...now, patch: all });
  put(id, { patch: all, failed: null });
  saveIn(id, SAVE_DELAY_MS);
}

/** These transcripts were deleted from the Library: their changes, their rows in Transcribe and the open editor go too. */
export function forgetTranscripts(ids: string[]): void {
  for (const id of ids) {
    clearTimeout(timers.get(id));
    if (waitingChanges.get()[id]) put(id, undefined);
    if (openTranscript.get()?.item.id === id) openTranscript.set(null);
    for (const job of transcribeJobs.get()) if (job.libraryId === id) removeTranscribeJob(job.id);
  }
}

/** Save what waits for this transcript now. */
export async function saveTranscript(id: string): Promise<void> {
  const change = waitingChanges.get()[id];
  if (!change || change.deleted || saving.has(id)) return;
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
    const now = waitingChanges.get()[id];
    if (!now) return; // let go of meanwhile
    // A transcript that was deleted does not come back.
    const deleted = err instanceof VoiceApiError && err.status === 404;
    put(id, { patch: now.patch, failed: describeVoiceError(err).sentence, ...(deleted ? { deleted } : {}) });
    if (deleted) return;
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
