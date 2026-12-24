import { beforeEach, describe, expect, it, vi } from "vitest";

const api = vi.hoisted(() => ({ checkStoryboardMedia: vi.fn(), uploadStoryboardMedia: vi.fn() }));
vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));
vi.mock("../../../../api", async (original) => ({ ...await original<typeof import("../../../../api")>(), ...api }));

import { StoryboardApiError } from "../../../../api";
import type { UseStoryboardResult } from "../../useStoryboard";
import { mountHook } from "../../__tests__/hookRunner";
import { useAddFiles } from "../useEditorMedia";

const file = (name: string) => ({ name }) as File;

function files(op = vi.fn(async () => true)) {
  const at = () => 2;
  const story = { op } as unknown as UseStoryboardResult;
  return { op, hook: mountHook(() => useAddFiles(story, at)) };
}

describe("files added to the Editor (SF-08)", () => {
  beforeEach(() => {
    api.uploadStoryboardMedia.mockReset().mockImplementation(async (sent: File) => ({ handle: `upload:${sent.name}`, bytes: 1 }));
    api.checkStoryboardMedia.mockReset().mockResolvedValue({ unreadable: [], tooLarge: [], maxBytes: 8 * 1024 ** 3 });
  });

  it("puts the good ones in with one op and names the ones that cannot be read", async () => {
    // One the upload already refuses (its bytes are no video), one only a video tool finds damaged.
    api.uploadStoryboardMedia.mockImplementation(async (sent: File) => {
      if (sent.name === "words.mp4") throw new StoryboardApiError("Not a picture, video or sound.", 400);
      return { handle: `upload:${sent.name}`, bytes: 1 };
    });
    api.checkStoryboardMedia.mockResolvedValue({ unreadable: [1], tooLarge: [], maxBytes: 8 * 1024 ** 3 });
    const { op, hook } = files();
    await expect(hook.now.addBrowserFiles(["one.mp4", "words.mp4", "half.mov", "two.png", "notes.txt"].map(file))).resolves.toBe(true);
    expect(api.checkStoryboardMedia).toHaveBeenCalledWith(["upload:one.mp4", "upload:half.mov", "upload:two.png"]);
    expect(op).toHaveBeenCalledTimes(1);
    expect(op).toHaveBeenCalledWith("add_media", { paths: ["upload:one.mp4", "upload:two.png"], index: 2, names: ["one.mp4", "two.png"] });
    await vi.waitFor(() => expect(hook.now.state).toEqual({ uploading: null, adding: false, refused: ["notes.txt"], broken: ["words.mp4", "half.mov"], error: null }));
  });

  it("changes nothing in the film when none can be read", async () => {
    api.checkStoryboardMedia.mockResolvedValue({ unreadable: [0], tooLarge: [], maxBytes: 8 * 1024 ** 3 });
    const { op, hook } = files();
    await expect(hook.now.addBrowserFiles([file("half.mov")])).resolves.toBe(false);
    expect(op).not.toHaveBeenCalled();
    await vi.waitFor(() => expect(hook.now.state).toMatchObject({ adding: false, broken: ["half.mov"] }));
  });

  it("says of a file that is too large what the limit is", async () => {
    api.checkStoryboardMedia.mockResolvedValue({ unreadable: [0, 1], tooLarge: [1], maxBytes: 8 * 1024 ** 3 });
    const { hook } = files();
    await hook.now.addBrowserFiles([file("half.mov"), file("big.mp4"), file("good.mp4")]);
    await vi.waitFor(() => expect(hook.now.state.broken).toEqual(["half.mov", "big.mp4 (> 8.6 GB)"]));
  });

  it("stops at an answer that is not about the file, and adds all when the check cannot answer", async () => {
    api.uploadStoryboardMedia.mockRejectedValueOnce(new StoryboardApiError("The disk is full.", 507));
    const stopped = files();
    await expect(stopped.hook.now.addBrowserFiles([file("one.mp4"), file("two.mp4")])).resolves.toBe(false);
    expect(stopped.op).not.toHaveBeenCalled();
    await vi.waitFor(() => expect(stopped.hook.now.state.error).toBe("The disk is full."));

    api.checkStoryboardMedia.mockRejectedValue(new StoryboardApiError("Not found", 404));
    const old = files();
    await expect(old.hook.now.addBrowserFiles([file("one.mp4")])).resolves.toBe(true);
    expect(old.op).toHaveBeenCalledWith("add_media", { paths: ["upload:one.mp4"], index: 2, names: ["one.mp4"] });
  });
});
