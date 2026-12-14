import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { watchFinishedJobs } from "../useRefreshWhileOpen";
import imageTabs from "../../app/ImageTabs.tsx?raw";
import videoTabs from "../../app/VideoTabs.tsx?raw";
import musicLibrary from "../../features/music/MusicLibraryTab.tsx?raw";
import voiceLibrary from "../../features/voice/VoiceLibraryTab.tsx?raw";

// B1463: pictures the project lead made were on disk but not in the Image Gallery, because the app read the
// outputs once at start and after its own Generate button only.
describe("a library that is open follows the jobs that finish", () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => vi.useRealTimers());

  it("reads the list when it opens, then again each time a job has finished, and stops when closed", async () => {
    let finished = 4;
    const refresh = vi.fn(async () => undefined);
    const stop = watchFinishedJobs({ refresh, readFinished: async () => finished, intervalMs: 1000 });
    expect(refresh).toHaveBeenCalledTimes(1); // on open
    await vi.advanceTimersByTimeAsync(3000);
    expect(refresh).toHaveBeenCalledTimes(1); // nothing finished: the list is not read again
    finished = 5;
    await vi.advanceTimersByTimeAsync(1000);
    expect(refresh).toHaveBeenCalledTimes(2);
    await vi.advanceTimersByTimeAsync(2000);
    expect(refresh).toHaveBeenCalledTimes(2);
    stop();
    finished = 6;
    await vi.advanceTimersByTimeAsync(3000);
    expect(refresh).toHaveBeenCalledTimes(2);
  });

  it("can leave the first read to the screen, and survives a backend that does not answer", async () => {
    let fail = true;
    const refresh = vi.fn(async () => undefined);
    const stop = watchFinishedJobs({
      refresh,
      onOpen: false,
      intervalMs: 1000,
      readFinished: async () => {
        if (fail) throw new Error("offline");
        return 2;
      },
    });
    expect(refresh).not.toHaveBeenCalled();
    await vi.advanceTimersByTimeAsync(2000);
    fail = false;
    await vi.advanceTimersByTimeAsync(1000); // the first count read is the baseline, not a finished job
    expect(refresh).not.toHaveBeenCalled();
    stop();
  });

  it("is used by the image, video, music and voice libraries", () => {
    expect(imageTabs).toContain("useRefreshWhileOpen(backendOnline, imgState.refreshImageOutputs)");
    expect(videoTabs).toContain("useRefreshWhileOpen(backendOnline, videoState.refreshVideoOutputs)");
    expect(musicLibrary).toContain("useRefreshWhileOpen(backendOnline, refreshLibrary)");
    expect(voiceLibrary).toContain("useRefreshWhileOpen(backendOnline, load, { onOpen: false })");
  });
});
