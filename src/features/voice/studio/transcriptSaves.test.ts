import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const updateLibraryItem = vi.hoisted(() => vi.fn());
const saveMadeTranscript = vi.hoisted(() => vi.fn());
vi.mock("../../../api/voice", async (original) => ({ ...(await original<object>()), updateLibraryItem, saveMadeTranscript }));

import { VoiceApiError } from "../../../api/voice";
import type { VoiceLibraryItem } from "../../../types";
import { openTranscript, transcribeJobs, transcriptChanged, type TranscribeJob } from "./transcribeQueue";
import { changeTranscript, forgetTranscripts, saveTranscript, saveUnsavedTranscript, waitingChanges } from "./transcriptSaves";

const waits = () => waitingChanges.get()["t-1"];
let asks: Set<unknown>;

beforeEach(() => {
  vi.useFakeTimers();
  asks = new Set();
  vi.stubGlobal("window", {
    addEventListener: (_: string, ask: unknown) => asks.add(ask),
    removeEventListener: (_: string, ask: unknown) => asks.delete(ask),
  });
  updateLibraryItem.mockReset();
  updateLibraryItem.mockImplementation(async (id: string, patch: object) => ({ id, title: "old", text: "old", ...patch }));
  openTranscript.set({ item: { id: "t-1", title: "old", text: "old" } as VoiceLibraryItem, audio: null });
});
afterEach(async () => {
  await vi.runAllTimersAsync();
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe("a correction in a transcript that could not be saved", () => {
  it("is saved by itself, and the open transcript has it", async () => {
    changeTranscript("t-1", { title: "new" });
    changeTranscript("t-1", { text: "words" });
    expect(updateLibraryItem).not.toHaveBeenCalled();
    await vi.advanceTimersByTimeAsync(800);
    expect(updateLibraryItem.mock.calls).toEqual([["t-1", { title: "new", text: "words" }]]);
    expect(waits()).toBeUndefined();
    expect(openTranscript.get()?.item).toMatchObject({ title: "new", text: "words" });
    expect(asks.size).toBe(0);
  });

  it("stays after a failed save, asks before the page is closed, and is tried again later", async () => {
    updateLibraryItem.mockRejectedValueOnce(new VoiceApiError("No space left on device", 507));
    changeTranscript("t-1", { title: "new" });
    await vi.advanceTimersByTimeAsync(800);
    expect(waits()).toEqual({ patch: { title: "new" }, failed: "No space left on device" });
    expect(asks.size).toBe(1);
    await vi.advanceTimersByTimeAsync(10_000);
    expect(updateLibraryItem).toHaveBeenCalledTimes(2);
    expect(waits()).toBeUndefined();
    expect(asks.size).toBe(0);
  });

  it("is saved at once with Try again or on leaving, together with what was changed since", async () => {
    updateLibraryItem.mockRejectedValueOnce(new Error("no"));
    changeTranscript("t-1", { title: "new" });
    await vi.advanceTimersByTimeAsync(800);
    changeTranscript("t-1", { text: "words" });
    await saveTranscript("t-1");
    expect(updateLibraryItem).toHaveBeenLastCalledWith("t-1", { title: "new", text: "words" });
    expect(waits()).toBeUndefined();
    await vi.advanceTimersByTimeAsync(60_000);
    expect(updateLibraryItem).toHaveBeenCalledTimes(2);
  });

  it("does not lose what is typed while a save is on its way", async () => {
    let done = (_: unknown) => {};
    updateLibraryItem.mockReturnValueOnce(new Promise((resolve) => (done = resolve)));
    changeTranscript("t-1", { title: "one", text: "words" });
    await vi.advanceTimersByTimeAsync(800);
    changeTranscript("t-1", { title: "one two" });
    await vi.advanceTimersByTimeAsync(800);
    expect(updateLibraryItem).toHaveBeenCalledTimes(1);
    done({ id: "t-1", title: "one", text: "words" });
    await vi.advanceTimersByTimeAsync(800);
    expect(updateLibraryItem.mock.calls[1]).toEqual(["t-1", { title: "one two" }]);
    expect(openTranscript.get()?.item.title).toBe("one two");
  });

  it("stops trying when the transcript was deleted", async () => {
    updateLibraryItem.mockRejectedValue(new VoiceApiError("Item not found.", 404));
    changeTranscript("t-1", { title: "new" });
    await vi.advanceTimersByTimeAsync(3_600_000);
    expect(updateLibraryItem).toHaveBeenCalledTimes(1);
    expect(waits()).toEqual({ patch: { title: "new" }, failed: "Item not found.", deleted: true });
    changeTranscript("t-1", { text: "words" });
    await saveTranscript("t-1");
    await vi.advanceTimersByTimeAsync(3_600_000);
    expect(updateLibraryItem).toHaveBeenCalledTimes(1);
    expect(waits()).toMatchObject({ patch: { title: "new", text: "words" }, deleted: true });
    // It can never be saved, so closing the page does not ask about it for ever.
    expect(asks.size).toBe(0);
  });

  it("lets go of a deleted transcript: its change, its row and the open editor", async () => {
    updateLibraryItem.mockRejectedValue(new VoiceApiError("Item not found.", 404));
    transcribeJobs.set([
      { id: 1, name: "a.wav", status: "done", libraryId: "t-1" } as unknown as TranscribeJob,
      { id: 2, name: "b.wav", status: "done", libraryId: "t-2" } as unknown as TranscribeJob,
    ]);
    changeTranscript("t-1", { title: "new" });
    forgetTranscripts(["t-1"]);
    await vi.advanceTimersByTimeAsync(60_000);
    expect(updateLibraryItem).not.toHaveBeenCalled();
    openTranscript.set({ item: { id: "t-1", title: "old", text: "old" } as VoiceLibraryItem, audio: null });
    changeTranscript("t-1", { title: "new" });
    await vi.advanceTimersByTimeAsync(800);
    expect(waits()?.deleted).toBe(true);
    forgetTranscripts(["t-1"]);
    expect(waits()).toBeUndefined();
    expect(openTranscript.get()).toBeNull();
    expect(transcribeJobs.get().map((job) => job.id)).toEqual([2]);
    expect(asks.size).toBe(0);
    transcribeJobs.set([]);
  });

  it("does not bring a change back whose save was on its way when the transcript was let go", async () => {
    let fail = (_: unknown) => {};
    updateLibraryItem.mockReturnValueOnce(new Promise((_, reject) => (fail = reject)));
    changeTranscript("t-1", { title: "new" });
    await vi.advanceTimersByTimeAsync(800);
    forgetTranscripts(["t-1"]);
    fail(new VoiceApiError("Item not found.", 404));
    await vi.advanceTimersByTimeAsync(60_000);
    expect(waits()).toBeUndefined();
    expect(updateLibraryItem).toHaveBeenCalledTimes(1);
  });
});

describe("a finished transcript that the Library did not take", () => {
  const unsaved = { id: "unsaved-1", title: "talk", text: "hi", segments: [], speakers: {} } as unknown as VoiceLibraryItem;
  const file = new Blob(["RIFF"]);
  beforeEach(() => {
    transcribeJobs.set([{ id: 1, name: "talk.wav", file, status: "done", unsaved } as unknown as TranscribeJob]);
    openTranscript.set({ item: unsaved, audio: file });
  });
  afterEach(() => transcribeJobs.set([]));

  it("is saved later with its sound, without hearing the recording again", async () => {
    saveMadeTranscript.mockResolvedValueOnce({ ...unsaved, id: "t-9" });
    await saveUnsavedTranscript(1);
    expect(saveMadeTranscript).toHaveBeenLastCalledWith(unsaved, file, "talk.wav");
    expect(transcribeJobs.get()[0]).toMatchObject({ libraryId: "t-9", unsaved: undefined });
    expect(openTranscript.get()?.item.id).toBe("t-9");
    expect(waitingChanges.get()["t-9"]).toBeUndefined();
  });

  it("keeps what was changed while it was on its way", async () => {
    let answer: (item: VoiceLibraryItem) => void = () => {};
    saveMadeTranscript.mockReturnValueOnce(new Promise((resolve) => (answer = resolve)));
    const saving = saveUnsavedTranscript(1);
    transcriptChanged("unsaved-1", { title: "Better" });
    answer({ ...unsaved, id: "t-9" });
    await saving;
    expect(openTranscript.get()?.item).toMatchObject({ id: "t-9", title: "Better" });
    expect(waitingChanges.get()["t-9"]?.patch).toMatchObject({ title: "Better" });
  });

  it("stays, with the reason, when the Library still cannot be written", async () => {
    saveMadeTranscript.mockRejectedValueOnce(new VoiceApiError("raw", 507, { code: "disk_full", message: "", action: "none", extra: null }));
    await saveUnsavedTranscript(1);
    expect(transcribeJobs.get()[0]).toMatchObject({ unsaved, notSaved: "The disk is full, so this could not be saved." });
    expect(openTranscript.get()?.item.id).toBe("unsaved-1");
  });
});
