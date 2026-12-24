import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));
const api = vi.hoisted(() => ({ list: vi.fn(), save: vi.fn(), remove: vi.fn() }));
vi.mock("../../../api", () => ({
  getMusicLibrary: api.list,
  saveUnsavedMusicItem: api.save,
  deleteUnsavedMusicItem: api.remove,
  deleteMusicLibraryItems: vi.fn(),
  updateMusicLibraryItem: vi.fn(),
}));

import { useMusicLibrary } from "../../../hooks/useMusicLibrary";
import { pass, renderHook, stubPage } from "../../../hooks/__tests__/renderHook";
import type { MusicUnsavedItem } from "../../../types";
import { INITIAL_GENERATION, generationReducer } from "../musicLogic";
import { INITIAL_SOUND_RUN, soundRunReducer } from "../soundsLogic";
import { UnsavedTracks } from "../UnsavedTracks";

const kept = (code: MusicUnsavedItem["saveError"]["code"] = "disk-full", over: Partial<MusicUnsavedItem> = {}): MusicUnsavedItem =>
  ({
    id: "1790000000_0a1b2c3d", kind: "track", title: "Harbour lights", caption: "piano", lyrics: "", tags: [], createdAt: 1, updatedAt: 1, audio: ".flac",
    model: "m", modelName: "M", seed: 7, saveError: { code, text: "[Errno 5] Input/output error" }, ...over,
  }) as MusicUnsavedItem;

const noop = async () => null;
const html = (unsaved: MusicUnsavedItem[], kind?: "track" | "sound") =>
  renderToStaticMarkup(<UnsavedTracks library={{ unsaved, saveUnsaved: noop, deleteUnsaved: async () => undefined }} kind={kind} />);

describe("a finished track the library could not take", () => {
  it("is named with the reason, Save again and Delete", () => {
    const page = html([kept()]);
    expect(page).toMatch(/role="alert"/);
    expect(page).toContain("Harbour lights is finished but could not be saved.");
    expect(page).toContain("The disk is full. Free some space, then save it again. It is kept until you save or delete it.");
    expect(page).toContain(">Save again<");
    expect(page).toContain(">Delete<");
    expect(html([kept("not-writable")])).toContain("The app cannot write to the library&#x27;s folder.");
    expect(html([kept("other")])).toContain("[Errno 5] Input/output error");
  });

  it("stands in the Studio of its own kind only", () => {
    expect(html([kept()], "sound")).toBe("");
    expect(html([kept("disk-full", { kind: "sound" })], "sound")).toContain("Harbour lights");
  });

  it("joins the session's results once it is saved, in both modes", () => {
    const result = { item: kept(), jobSeconds: 16, seed: 7 };
    expect(generationReducer(INITIAL_GENERATION, { type: "saved", result }).results).toEqual([result]);
    expect(soundRunReducer(INITIAL_SOUND_RUN, { type: "saved", result }).results).toEqual([result]);
  });
});

describe("useMusicLibrary: tracks that wait to be saved", () => {
  beforeEach(() => {
    vi.useFakeTimers();
    stubPage();
  });
  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
    vi.clearAllMocks();
  });

  it("keeps the track with the new reason when the second try fails, and has it in the list when one works", async () => {
    api.list.mockResolvedValue({ items: [], count: 0, diskBytes: 0, unsaved: [kept()] });
    const hook = await renderHook(() => useMusicLibrary(() => undefined));
    await pass(0, () => void hook.now.refreshLibrary());
    expect(hook.now.unsaved).toHaveLength(1);

    let saved: unknown = "not asked";
    const tryAgain = () => pass(0, () => void hook.now.saveUnsaved(kept().id).then((item) => (saved = item)));
    api.save.mockRejectedValueOnce(new Error("507"));
    api.list.mockResolvedValue({ items: [], count: 0, diskBytes: 0, unsaved: [kept("not-writable")] });
    await tryAgain();
    expect(saved).toBeNull();
    expect(hook.now.unsaved[0].saveError.code).toBe("not-writable");

    api.save.mockResolvedValueOnce({ ...kept(), saveError: undefined });
    api.list.mockResolvedValue({ items: [kept()], count: 1, diskBytes: 9, unsaved: [] });
    await tryAgain();
    expect(saved).toMatchObject({ id: kept().id });
    expect([hook.now.unsaved, hook.now.items.length]).toEqual([[], 1]);
    await hook.close();
  });

  it("reads an older backend's answer, which has no such list", async () => {
    api.list.mockResolvedValue({ items: [], count: 0, diskBytes: 0 });
    const hook = await renderHook(() => useMusicLibrary(() => undefined));
    await pass(0, () => void hook.now.refreshLibrary());
    expect(hook.now.unsaved).toEqual([]);
    await hook.close();
  });
});
