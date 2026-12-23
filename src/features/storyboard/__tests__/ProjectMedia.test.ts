/**
 * A project file that cannot be read (ST-7): a tile that asks is told the file is gone only when the server says so
 * (404); any other failure, such as the backend restarting, is asked again. Who does not ask sees no change.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { StoryboardProject } from "../../../types";

const files = vi.hoisted(() => ({ answers: [] as Array<string | number | null>, asked: 0 }));
vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));
vi.mock("../../../api", async (original) => ({
  ...(await original<object>()),
  // A string: the file's URL; a number: the server's status; null: no server.
  fetchStoryboardFileBlobUrl: async () => {
    files.asked += 1;
    const answer = files.answers.shift() ?? null;
    if (typeof answer === "string") return answer;
    throw answer === null ? new TypeError("Failed to fetch") : Object.assign(new Error("no"), { status: answer });
  },
}));

import { useLostPictures } from "../flow/pictures/useLostPictures";
import { useProjectFileUrl } from "../ProjectMedia";
import { shot, take } from "../variations/__tests__/fixtures";
import { mountHook } from "./hookRunner";

beforeEach(() => {
  vi.useFakeTimers();
  files.asked = 0;
});
afterEach(() => vi.useRealTimers());
const later = (ms: number) => vi.advanceTimersByTimeAsync(ms);

describe("useProjectFileUrl", () => {
  it("says a file is gone when the server answers 404", async () => {
    files.answers = [404];
    const onGone = vi.fn();
    const hook = mountHook(() => useProjectFileUrl("p", "media/a.png", "h", { onGone }));
    await later(60_000);
    expect(onGone).toHaveBeenLastCalledWith(true);
    expect([hook.now, files.asked]).toEqual([null, 1]);
    hook.unmount();
  });

  it("asks again while the server does not answer, or answers something else, and then shows the file", async () => {
    files.answers = [null, 503, "blob:there"];
    const onGone = vi.fn();
    const hook = mountHook(() => useProjectFileUrl("p", "media/a.png", "h", { onGone }));
    await later(5_000);
    expect(onGone).not.toHaveBeenCalledWith(true);
    expect(files.asked).toBe(2);
    await later(5_000);
    expect(onGone).not.toHaveBeenCalledWith(true);
    expect([hook.now, files.asked]).toEqual(["blob:there", 3]);
    hook.unmount();
  });

  it("stops asking once the tile is gone", async () => {
    files.answers = [];
    const hook = mountHook(() => useProjectFileUrl("p", "media/a.png", "h", { onGone: vi.fn() }));
    await later(0);
    hook.unmount();
    await later(120_000);
    expect(files.asked).toBe(1);
  });

  it("tries once and stays empty for everyone who does not ask, as before", async () => {
    files.answers = [503, "blob:there"];
    const hook = mountHook(() => useProjectFileUrl("p", "media/a.png", "h"));
    await later(120_000);
    expect([hook.now, files.asked]).toEqual([null, 1]);
    hook.unmount();
  });
});

describe("useLostPictures", () => {
  it("waits for the server's answer before it calls a picture lost", async () => {
    files.answers = [null, 404];
    const project = { id: "p", shots: [shot([take("t", 1, "a", "c")], { id: "s", activeTake: "t", status: "missing" })] } as unknown as StoryboardProject;
    const hook = mountHook(() => useLostPictures(project));
    await later(1_000);
    expect(hook.now.has("s")).toBe(false);
    await later(5_000);
    expect(hook.now.has("s")).toBe(true);
    hook.unmount();
  });
});
