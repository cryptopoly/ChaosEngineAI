import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const api = vi.hoisted(() => ({
  generateMusic: vi.fn(), generateSound: vi.fn(), cancel: vi.fn(), progress: vi.fn(), library: vi.fn(),
}));
vi.mock("../../api", () => ({
  generateMusic: api.generateMusic,
  generateSound: api.generateSound,
  cancelMusicGeneration: api.cancel,
  getMusicProgress: api.progress,
  ...Object.fromEntries(["Image", "Video"].map((kind) => [`get${kind}GenerationProgress`, vi.fn()])),
  getBenchmarkProgress: vi.fn(),
  getConversionProgress: vi.fn(),
  getMusicLibrary: api.library,
  estimateMusicRun: vi.fn(async () => null),
  MusicApiError: class extends Error {
    constructor(message: string, readonly status: number, readonly copy = null) { super(message); }
  },
}));

import type { MusicModelVariant, MusicProgressSnapshot } from "../../types";
import { keptRuns, ownRunView } from "../../features/music/musicRun";
import { useMusicStudio } from "../useMusicStudio";
import { useSoundsStudio } from "../useSoundsStudio";
import { pass, renderHook, stubPage } from "./renderHook";

const VARIANT = { id: "m", name: "M", minSeconds: 10, maxSeconds: 600, defaultSettings: { seconds: 60 } } as unknown as MusicModelVariant;
const refresh = async () => undefined;
const studio = () => renderHook(() => useMusicStudio({ backendOnline: true, variant: VARIANT, runtime: null, refreshRuntime: refresh, refreshLibrary: refresh }));

const snapshot = (over: Partial<MusicProgressSnapshot> = {}): MusicProgressSnapshot => ({
  kind: "music", active: false, phase: "idle", message: "", step: 0, totalSteps: 0, startedAt: 0, updatedAt: 0, elapsedSeconds: 0, runLabel: null,
  runId: null, queue: { waiting: false, position: 0, agentAhead: false, runId: null }, ...over,
});
const atWork = (runId: string | null, startedAt = 1000) => snapshot({ active: true, phase: "compose", step: 3, totalSteps: 8, startedAt, runId });
const item = (id: string, createdAt: number, over = {}) => ({ id, kind: "track", title: id, caption: "", lyrics: "", tags: [], createdAt, updatedAt: createdAt, audio: ".flac", seed: 4, jobSeconds: 9, source: "ui", ...over });

function storage(): Storage {
  const kept = new Map<string, string>();
  return { getItem: (k: string) => kept.get(k) ?? null, setItem: (k: string, v: string) => void kept.set(k, v), removeItem: (k: string) => void kept.delete(k) } as unknown as Storage;
}

let local: Storage;
let session: Storage;
/** A window as a reload leaves it: the stores stay, everything else is new. Every window has a session store of its own. */
function load(own = session) {
  stubPage();
  Object.assign(window, { localStorage: local, sessionStorage: own, setTimeout, clearTimeout });
}

beforeEach(() => {
  vi.useFakeTimers();
  vi.setSystemTime(1_000_000);
  local = storage();
  session = storage();
  load();
  api.progress.mockResolvedValue(snapshot());
  api.library.mockResolvedValue({ items: [], count: 0, diskBytes: 0 });
  api.cancel.mockResolvedValue(true);
});
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.resetAllMocks();
});

/** A song that is asked for and whose answer never reaches this page. */
async function askAndReload() {
  api.generateMusic.mockReturnValue(new Promise(() => undefined));
  const page = await studio();
  await pass(0, () => page.now.setForm({ caption: "warm piano", lyrics: "la la", seconds: 90 }));
  await pass(0, () => void page.now.generate());
  const { runId } = api.generateMusic.mock.calls[0][0];
  await page.close();
  load();
  return runId as string;
}

describe("a track's own id (IMG-02 for music)", () => {
  it("goes with the request and with Cancel, and is dropped when the answer comes", async () => {
    let answer: (value: unknown) => void = () => undefined;
    api.generateMusic.mockReturnValue(new Promise((resolve) => (answer = resolve)));
    const page = await studio();
    await pass(0, () => page.now.setForm({ caption: "warm piano", mode: "instrumental" }));
    await pass(0, () => void page.now.generate());
    const { runId } = api.generateMusic.mock.calls[0][0];
    expect(runId).toMatch(/^[0-9a-f]{32}$/);
    expect(keptRuns().map((run) => run.id)).toEqual([runId]);
    await pass(0, () => void page.now.cancel());
    expect(api.cancel).toHaveBeenCalledWith(runId);
    await pass(0, () => answer({ items: [item("a", 1001)], seed: 4, seconds: 9 }));
    expect([page.now.generation.phase, keptRuns()]).toEqual(["done", []]);
    await page.close();
  });

  it("goes with a sound too", async () => {
    api.generateSound.mockReturnValue(new Promise(() => undefined));
    const page = await renderHook(() => useSoundsStudio({ backendOnline: true, variant: { ...VARIANT, kind: "sound", maxSeconds: 11, minSeconds: 1 }, runtime: null, refreshRuntime: refresh, refreshLibrary: refresh }));
    await pass(0, () => page.now.setForm({ caption: "door" }));
    await pass(0, () => void page.now.generate());
    await pass(0, () => void page.now.cancel());
    expect(api.cancel).toHaveBeenCalledWith(api.generateSound.mock.calls[0][0].runId);
    await page.close();
  });

  it("shows no other job's steps as its own", () => {
    expect(ownRunView(atWork("me"), "me")?.step).toBe(3);
    expect(ownRunView(atWork("other"), "me")).toBeNull();
    const behind = { ...atWork("other"), queue: { waiting: true, position: 1, agentAhead: false, runId: "me" } };
    expect(ownRunView(behind, "me")).toMatchObject({ active: false, queue: { position: 1 } });
    // Mine is at work and another window's waits: no word about waiting here.
    expect(ownRunView({ ...behind, runId: "me" }, "me")?.queue).toBeUndefined();
  });
});

describe("a page that is loaded again in the middle of a track (SND-11)", () => {
  it("has the form, the progress, Cancel and then the track", async () => {
    const runId = await askAndReload();
    api.progress.mockResolvedValue(atWork(runId));
    const page = await studio();
    await pass(0);
    expect(page.now.form).toMatchObject({ caption: "warm piano", lyrics: "la la", seconds: 90 });
    expect([page.now.running, page.now.generation.startedAt, page.now.progress?.step]).toEqual([true, 1_000_000, 3]);

    // The Library also holds an older track, a film's, and a sound: none of them is this run's.
    api.library.mockResolvedValue({
      items: [item("mine", 1031), item("old", 999), item("film", 1030, { source: "storyboard" }), item("door", 1030, { kind: "sound" })], count: 4, diskBytes: 1,
    });
    api.progress.mockResolvedValue(snapshot());
    await pass(2000);
    expect([page.now.generation.phase, page.now.generation.results.map((result) => result.item.id)]).toEqual(["done", ["mine"]]);
    expect(keptRuns()).toEqual([]);
    await page.close();
  });

  it("stops that run with its id, and says it was cancelled", async () => {
    const runId = await askAndReload();
    api.progress.mockResolvedValue(atWork(runId));
    const page = await studio();
    await pass(0);
    await pass(0, () => void page.now.cancel());
    expect(api.cancel).toHaveBeenCalledWith(runId);
    api.progress.mockResolvedValue(snapshot());
    await pass(2000);
    expect(page.now.generation.error?.kind).toBe("cancelled");
    await page.close();
  });

  it("goes on waiting behind another job, and says so when it made nothing", async () => {
    const runId = await askAndReload();
    api.progress.mockResolvedValue({ ...atWork(null), queue: { waiting: true, position: 1, agentAhead: false, runId } });
    const page = await studio();
    await pass(0);
    expect([page.now.running, page.now.progress?.active, page.now.progress?.queue?.position]).toEqual([true, false, 1]);
    api.progress.mockResolvedValue(atWork(runId, 1020));
    await pass(1100);
    expect(page.now.progress?.active).toBe(true);
    // A track saved while this one waited is not this one.
    api.library.mockResolvedValue({ items: [item("theirs", 1015)], count: 1, diskBytes: 1 });
    api.progress.mockResolvedValue(snapshot());
    await pass(2000);
    expect([page.now.generation.phase, page.now.generation.error?.kind, page.now.generation.results]).toEqual(["error", "generic", []]);
    await page.close();
  });

  it("is cancelled while it waits, and takes no track that another window's run saved meanwhile", async () => {
    const runId = await askAndReload();
    const behind = { ...atWork("theirs", 900), queue: { waiting: true, position: 1, agentAhead: false, runId } };
    api.progress.mockResolvedValue(behind);
    const page = await studio();
    await pass(3000);
    await pass(0, () => void page.now.cancel());
    expect(api.cancel).toHaveBeenCalledWith(runId);
    api.library.mockResolvedValue({ items: [item("theirs", 1004, { jobSeconds: 90 })], count: 1, diskBytes: 1 });
    api.progress.mockResolvedValue(snapshot());
    await pass(1100);
    expect([page.now.generation.error?.kind, page.now.generation.results]).toEqual(["cancelled", []]);
    await page.close();
  });

  it("is refused after it waited, and the track before it is not its result", async () => {
    const runId = await askAndReload();
    api.progress.mockResolvedValue({ ...atWork("theirs", 900), queue: { waiting: true, position: 1, agentAhead: false, runId } });
    const page = await studio();
    await pass(3000);
    api.library.mockResolvedValue({ items: [item("theirs", 1004, { jobSeconds: 90 })], count: 1, diskBytes: 1 });
    api.progress.mockResolvedValue(snapshot());
    await pass(1100);
    expect([page.now.generation.error?.kind, page.now.generation.results]).toEqual(["generic", []]);
    await page.close();
  });

  it("asks once and forgets a run the backend does not know", async () => {
    await askAndReload();
    api.progress.mockClear();
    const page = await studio();
    await pass(5000);
    expect([page.now.running, api.progress.mock.calls.length, keptRuns()]).toEqual([false, 1, []]);
    await page.close();
  });

  it("asks nothing where no run is kept", async () => {
    const page = await studio();
    await pass(5000);
    expect(api.progress).not.toHaveBeenCalled();
    await page.close();
  });

  it("follows the same run on after the backend was away", async () => {
    const runId = await askAndReload();
    api.progress.mockResolvedValue(atWork(runId));
    let backendOnline = true;
    const page = await renderHook(() => useMusicStudio({ backendOnline, variant: VARIANT, runtime: null, refreshRuntime: refresh, refreshLibrary: refresh }));
    await pass(0);
    backendOnline = false;
    await page.again();
    expect(page.now.running).toBe(true);
    api.library.mockResolvedValue({ items: [item("mine", 1031), item("old", 5)], count: 2, diskBytes: 1 });
    api.progress.mockResolvedValue(snapshot());
    backendOnline = true;
    await page.again();
    await pass(0);
    expect(page.now.generation.results.map((result) => result.item.id)).toEqual(["mine"]);
    await page.close();
  });
});

describe("two windows", () => {
  /** Window A's track is at work, this window's waits behind it. */
  async function waitingBehindA() {
    const windowA = storage();
    load(windowA);
    const a = await askAndReload();
    load();
    api.generateMusic.mockClear();
    const b = await askAndReload();
    load();
    expect(a).not.toBe(b);
    api.progress.mockResolvedValue({ ...atWork(a), queue: { waiting: true, position: 1, agentAhead: false, runId: b } });
    return { a, b, windowA };
  }

  it("finds its own waiting run after a reload, and Cancel names that one", async () => {
    const { a, b, windowA } = await waitingBehindA();
    const page = await studio();
    await pass(0);
    expect([page.now.running, page.now.progress?.active, page.now.progress?.queue?.position]).toEqual([true, false, 1]);
    await pass(0, () => void page.now.cancel());
    expect(api.cancel.mock.calls).toEqual([[b]]);
    await page.close();

    load(windowA);
    const other = await studio();
    await pass(0);
    expect([other.now.running, other.now.progress?.step]).toEqual([true, 3]);
    await pass(0, () => void other.now.cancel());
    expect(api.cancel).toHaveBeenLastCalledWith(a);
    await other.close();
  });

  it("a new window takes over no run of another one", async () => {
    await waitingBehindA();
    load(storage());
    const page = await studio();
    await pass(3000);
    expect([page.now.running, page.now.form.caption]).toEqual([false, ""]);
    await page.close();
  });
});
