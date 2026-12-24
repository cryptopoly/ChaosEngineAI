import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const api = vi.hoisted(() => ({ transcribeBlob: vi.fn(), cancelTranscribe: vi.fn(), getLibraryItem: vi.fn() }));
vi.mock("../../../api/voice", async (original) => ({ ...(await original<object>()), ...api }));

import type { TranscribeResult } from "../../../api/voice";
import { settled } from "../__tests__/fakeMic";
import {
  addToTranscribe, cancelTranscribeJob, clearFinishedJobs, isUnsaved, openTranscript, removeTranscribeJob, transcribeAgain, transcribeJobs, transcriptChanged,
} from "./transcribeQueue";

const options = { model: "a", language: "", translate: false, speakers: false, speakerCount: 0 };
const file = (name: string) => ({ blob: new Blob([name]), name });
const answer = (over: Partial<TranscribeResult> = {}) => ({ text: "hi", language: "en", segments: [], durationS: 1, model: "a", seconds: 2, libraryId: "t-1", ...over });
const rows = () => transcribeJobs.get().map((job) => `${job.name} ${job.status}`);

/** One open request per file, answered by the test. */
let requests: Array<{ name: string; options: { runId: string; model: string }; resolve: (value: unknown) => void; reject: (error: unknown) => void }>;

beforeEach(() => {
  vi.stubGlobal("window", { addEventListener: () => {}, removeEventListener: () => {} });
  requests = [];
  api.transcribeBlob.mockImplementation((_blob: Blob, name: string, opts: { runId: string; model: string; signal: AbortSignal }) =>
    new Promise((resolve, reject) => {
      requests.push({ name, options: opts, resolve, reject });
      opts.signal.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError")));
    }),
  );
  api.getLibraryItem.mockImplementation(async (id: string) => ({ id, title: id }));
});
afterEach(async () => {
  for (const job of transcribeJobs.get()) cancelTranscribeJob(job.id);
  await settled();
  transcribeJobs.set([]);
  openTranscript.set(null);
  vi.clearAllMocks();
  vi.unstubAllGlobals();
});

describe("the queue of Transcribe", () => {
  it("works through the files one at a time, whatever page is open, and opens the first one that is done", async () => {
    addToTranscribe([file("one.wav"), file("two.wav")], options);
    expect(rows()).toEqual(["one.wav running", "two.wav queued"]);
    requests[0].resolve(answer());
    await settled();
    expect(rows()).toEqual(["one.wav done", "two.wav running"]);
    expect(openTranscript.get()?.item.id).toBe("t-1");
    requests[1].resolve(answer({ libraryId: "t-2" }));
    await settled();
    expect(openTranscript.get()?.item.id).toBe("t-1");
    clearFinishedJobs();
    expect(rows()).toEqual([]);
  });

  it("Cancel names its own run to the backend and goes on with the next file (SND-10)", async () => {
    addToTranscribe([file("one.wav"), file("two.wav"), file("three.wav")], options);
    const { runId } = requests[0].options;
    expect(runId).toMatch(/^[0-9a-f]{32}$/);
    cancelTranscribeJob(transcribeJobs.get()[1].id);
    expect(api.cancelTranscribe).not.toHaveBeenCalled();
    cancelTranscribeJob(transcribeJobs.get()[0].id);
    await settled();
    expect(api.cancelTranscribe.mock.calls).toEqual([[runId]]);
    expect(rows()).toEqual(["one.wav cancelled", "two.wav cancelled", "three.wav running"]);
    expect(requests[1].options.runId).not.toBe(runId);
  });

  it("keeps the file of a failed run and tries it again with the settings chosen now", async () => {
    addToTranscribe([file("one.wav")], options);
    requests[0].reject(new TypeError("Failed to fetch"));
    await settled();
    const [job] = transcribeJobs.get();
    expect(job).toMatchObject({ status: "error", error: { sentence: "The backend is not answering. Try again when the app has reconnected." } });
    transcribeAgain(job.id, { ...options, model: "b" });
    expect(requests[1]).toMatchObject({ name: "one.wav", options: { model: "b" } });
    expect(transcribeJobs.get()[0].error).toBeUndefined();
    requests[1].resolve(answer());
    await settled();
    expect(rows()).toEqual(["one.wav done"]);
  });

  it("keeps a transcript that the Library did not take, with what is changed in it", async () => {
    addToTranscribe([file("talk.wav")], options);
    requests[0].resolve(answer({ libraryId: undefined, saveError: { code: "library_unwritable", message: "", action: "none", extra: null, detail: "raw" } }));
    await settled();
    const [job] = transcribeJobs.get();
    expect(job).toMatchObject({ status: "done", notSaved: "The folder of the Voice Library could not be written, so this was not saved.", unsaved: { title: "talk", text: "hi" } });
    const { item } = openTranscript.get()!;
    expect(isUnsaved(item)).toBe(true);
    transcriptChanged(item.id, { title: "Better" });
    expect(openTranscript.get()?.item.title).toBe("Better");
    expect(transcribeJobs.get()[0].unsaved?.title).toBe("Better");
    clearFinishedJobs();
    expect(rows()).toEqual(["talk.wav done"]);
    removeTranscribeJob(job.id);
    expect(rows()).toEqual([]);
  });
});
