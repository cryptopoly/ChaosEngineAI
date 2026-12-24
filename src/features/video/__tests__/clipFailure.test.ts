import { afterEach, describe, expect, it, vi } from "vitest";
import { ClipError, generateVideo } from "../../../api/video";
import type { VideoGenerationPayload } from "../../../types";
import { readClipFailure } from "../clipFailure";

afterEach(() => vi.unstubAllGlobals());

describe("what the page says of a clip that was not made", () => {
  it("offers Run anyway for the free-memory refusal, once, and not for a model past all the memory (VID-09, D0308)", () => {
    const free = new ClipError("The model needs 20 GB, and 12 GB are free.", "modelFree");
    expect(readClipFailure(free, false)).toEqual({ text: free.message, raw: null, canRunAnyway: true, hint: false });
    expect(readClipFailure(free, true).canRunAnyway).toBe(false);
    expect(readClipFailure(new ClipError("It needs 90 GB of 32 GB.", "modelTotal"), false)).toMatchObject({ canRunAnyway: false, hint: false });
  });

  it("puts an engine's log behind a plain sentence (VID-12)", () => {
    const log = `Video generation failed for Some/Repo: Error(s) in loading state_dict:\n${"size mismatch ".repeat(40)}`;
    expect(readClipFailure(new Error(log), false)).toEqual({
      text: "The engine stopped with an error before the clip was finished.", raw: log, canRunAnyway: false, hint: true,
    });
  });

  it("keeps a sentence with advice first and the engine's own words apart", () => {
    const failure = readClipFailure(new Error("The memory ran out. Choose a smaller size.\n\nRuntimeError: out of memory"), false);
    expect(failure).toMatchObject({ text: "The memory ran out. Choose a smaller size.", raw: "RuntimeError: out of memory", hint: false });
  });
});

describe("a refused clip", () => {
  const answer = (detail: unknown) => vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify({ detail }), { status: 409 })));

  it("carries the key of its refusal", async () => {
    answer({ message: "Needs more.", localized: "Braucht mehr.", say: { key: "modelFree" } });
    await expect(generateVideo({} as VideoGenerationPayload)).rejects.toMatchObject({ key: "modelFree" });
    answer("cancelled");
    await expect(generateVideo({} as VideoGenerationPayload)).rejects.toMatchObject({ message: "cancelled", key: null });
  });
});
