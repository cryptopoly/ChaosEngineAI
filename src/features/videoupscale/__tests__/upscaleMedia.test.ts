/** Which film the person asked for: a short one is loaded by itself, a long one with Play the result. */
import { expect, it, vi } from "vitest";
import type { VideoUpscaleJob } from "../../../api/videoUpscale";

vi.mock("../../../api", () => ({
  fetchVideoUpscaleFrameUrl: vi.fn(async () => null),
  fetchVideoUpscaleFileUrl: vi.fn(async (_id: string, side = "output") => `blob:${side}`),
}));

import { mountHook } from "../../storyboard/__tests__/hookRunner";
import { useUpscaleMedia } from "../useUpscaleMedia";

const job = (framesTotal: number) => ({ id: "j1", state: "done", framesTotal }) as VideoUpscaleJob;

it("a short film that was loaded by itself was not asked for", async () => {
  const hook = mountHook(() => useUpscaleMedia(job(100)));
  await vi.waitFor(() => expect(hook.now.playUrl).toBe("blob:output"));
  expect(hook.now.asked).toBe(false);
  hook.unmount();
});

it("a long film was, by Play the result", async () => {
  const hook = mountHook(() => useUpscaleMedia(job(20_000)));
  expect(hook.now.playUrl).toBeNull();
  hook.now.play();
  await vi.waitFor(() => expect(hook.now.playUrl).toBe("blob:output"));
  expect(hook.now.asked).toBe(true);
  hook.unmount();
});
