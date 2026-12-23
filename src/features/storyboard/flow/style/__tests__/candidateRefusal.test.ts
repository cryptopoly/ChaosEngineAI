/** A picture refused for lack of memory while its job runs: Style and Cast say it in the app's language. */
import { afterEach, describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));
const answer = vi.hoisted(() => ({ job: {} as Record<string, unknown> }));
vi.mock("../candidatesApi", async (importOriginal) => ({
  ...(await importOriginal<typeof import("../candidatesApi")>()),
  listCandidateJobs: async () => [{ id: "cj_1", refId: "r_a", state: "running", made: [] }],
  getCandidateJob: async () => ({ id: "cj_1", refId: "r_a", state: "failed", made: [], ...answer.job }),
  priceCandidates: async () => ({ tooLarge: null }),
}));

import i18next from "i18next";
import { mountHook } from "../../../__tests__/hookRunner";
import type { UseStoryboardResult } from "../../../useStoryboard";
import { POLL_MS, useCandidateJob } from "../useCandidateJob";

const story = { reload: async () => undefined } as unknown as UseStoryboardResult;

afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
});

async function errorOf(job: Record<string, unknown>) {
  vi.useFakeTimers();
  answer.job = job;
  const hook = mountHook(() => useCandidateJob(story, "p1", "r_a", 4));
  await vi.advanceTimersByTimeAsync(POLL_MS + 10);
  const { error } = hook.now;
  hook.unmount();
  return error;
}

describe("a picture job that failed", () => {
  it("says a refusal from its figures, and any other failure in its own words", async () => {
    const say = { key: "modelFree", name: "FLUX.1 Dev", need: 24, free: 9.5 };
    const translated = vi.spyOn(i18next, "t").mockReturnValue("FLUX.1 Dev braucht 24 GB." as never);
    expect(await errorOf({ error: "FLUX.1 Dev needs about 24 GB.", errorSay: say })).toBe("FLUX.1 Dev braucht 24 GB.");
    expect(translated).toHaveBeenCalledWith("studio:memoryRefusal.modelFree", expect.objectContaining({ need: 24, free: 9.5 }));
    expect(await errorOf({ error: "The disk is full." })).toBe("The disk is full.");
  });
});
