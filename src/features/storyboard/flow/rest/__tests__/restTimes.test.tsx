/**
 * The times behind "Do the rest for me" and Overview: one price for one film (ST-12, ST-20), and rows that wait for
 * their own times (ST-21). The estimate routes are stand-ins; the hooks run without a DOM.
 */
import { afterEach, describe, expect, it, vi } from "vitest";
import type { StoryboardProject } from "../../../../../types";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import * as api from "../../../../../api";
import * as planApi from "../../../../../api/storyboardPlan";
import { mountHook } from "../../../__tests__/hookRunner";
import { estimatePlanned, filmMusicSeconds, filmSecondsOf, plannedShots, priceMusic, referencesLeft } from "../../overview/filmPrice";
import * as timelineApi from "../../timeline/timelineApi";
import { useFilmTimes } from "../../overview/useFilmTimes";
import { priceRow, restTotal, useRestTimes } from "../RestDialog";
import { restRows, type RestRow } from "../restLogic";

const film = (over: Record<string, unknown> = {}) => ({
  id: "p1", revision: 3, shots: [], audio: [], plan: { brief: "A trailer about bees.", filmSeconds: null },
  defaults: { musicModel: null }, references: { styles: [], characters: [], places: [] }, ...over,
}) as unknown as StoryboardProject;

const todo = { current: "style", steps: (["style", "cast", "shots", "pictures", "clips", "timeline"] as const).map((id) => ({ id, state: "todo" as const })) } as never;
const settle = async (ms = 0) => { await new Promise((done) => setTimeout(done, ms)); };

/** 30 s a picture, 60 s a draft clip, 200 s a full one, whatever the request; music 1.5 times its length. */
function routes() {
  vi.spyOn(timelineApi, "getScoreInfo").mockRejectedValue(new Error("offline"));
  vi.spyOn(api, "estimateMusicRun").mockImplementation(async (_model, seconds) => ({ estimate: { seconds: seconds * 1.5 } }) as never);
  return vi.spyOn(api, "estimateStoryboardBatch").mockImplementation(async (_pid, body) => {
    const n = body.planned?.shots ?? body.shotIds?.length ?? 0;
    const seconds = n * (body.what === "still" ? 30 : body.draft ? 60 : 200);
    return { stills: n, clips: n, seconds, stillSeconds: seconds, clipSeconds: seconds, basis: "estimated", missing: [] } as never;
  });
}

afterEach(() => {
  vi.restoreAllMocks();
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe("one price for a film with no shot written", () => {
  it("says when style or cast pictures are still to make: the steps Do the rest lists beside the pictures", () => {
    const made = { name: "Mara", description: "", images: ["a.png"] };
    const refs = (styles: unknown[], characters: unknown[]) => film({ references: { styles, characters, places: [] } } as never);
    expect(referencesLeft(film())).toBe(true);
    expect(referencesLeft(refs([made], [made]))).toBe(false);
    expect(referencesLeft(refs([made], [made, { ...made, images: [] }]))).toBe(true);
    expect(referencesLeft(refs([{ ...made, images: [] }], [made]))).toBe(true);
    expect(referencesLeft(film({ flow: { styleSkipped: true, castSkipped: true } } as never))).toBe(false);
  });

  it("counts the shots its template lays out, else its length, else none", () => {
    const slots = [{ seconds: 3 }, { seconds: 2 }, { seconds: 4 }];
    expect(plannedShots(film(), slots)).toEqual({ shots: 3, seconds: 3, refs: 2 });
    expect(plannedShots(film({ plan: { brief: "", filmSeconds: 20 } }))).toMatchObject({ shots: 4, seconds: 5 });
    expect(plannedShots(film())).toBeNull();
    expect(filmSecondsOf(film(), plannedShots(film(), slots))).toBe(9);
    expect(filmMusicSeconds(film(), null)).toBeNull();
    expect(filmMusicSeconds(film({ plan: { brief: "", filmSeconds: 20 } }), null)).toBe(30);
  });

  it("counts the pictures each one is made from: the cast, else the style alone (with a cast the style goes in as words)", () => {
    const ten = { plan: { brief: "", filmSeconds: 10 } };
    const refs = (over: Record<string, unknown>) => plannedShots(film({ ...ten, ...over }))!.refs;
    const cast = { styles: [], places: [], characters: [{ name: "Ada", description: "", images: [] }] };
    expect(refs({})).toBe(2);
    expect(refs({ references: cast })).toBe(1);
    expect(refs({ flow: { castSkipped: true } })).toBe(1);
    expect(refs({ flow: { castSkipped: true }, brand: { styleUse: "words" } })).toBe(0);
    expect(refs({ flow: { castSkipped: true, styleSkipped: true } })).toBe(0);
  });

  it("asks for written shots' pictures as they are once the style and the cast are made, on both screens", async () => {
    const batch = routes();
    const overview = mountHook(() => useFilmTimes("p1", 3, ["a", "b"], { shots: null, loading: false }, null));
    await settle(500);
    await priceRow({ step: "pictures", work: { kind: "pictures", shotIds: ["a", "b"] } } as RestRow, film());
    const stills = batch.mock.calls.map(([, body]) => body).filter((body) => body.what === "still");
    expect(stills).toEqual([1, 2].map(() => ({ what: "still", shotIds: ["a", "b"], draft: false, referencesMade: true })));
    overview.unmount();
  });

  it("Overview and the dialog show the same pictures, clips and music", async () => {
    routes();
    const project = film({ plan: { brief: "", filmSeconds: 20 } });
    const planned = plannedShots(project)!;
    const music = filmMusicSeconds(project, planned)!;
    const overview = mountHook(() => useFilmTimes("p1", 3, [], { shots: planned, loading: false }, { model: null, seconds: music }));
    expect(overview.now).toBeNull();  // still working it out
    await settle(500);
    const rows = restRows(todo, project, music);
    const times = await Promise.all(rows.map((row) => priceRow(row, project, planned)));
    const of = (kind: RestRow["work"]["kind"]) => times[rows.findIndex((row) => row.work.kind === kind)]?.seconds;
    expect([of("pictures"), of("clips"), of("music")]).toEqual([
      overview.now?.pictures?.stillSeconds, overview.now?.draftClips?.clipSeconds, overview.now?.music?.seconds]);
    expect([of("pictures"), of("clips"), of("music")]).toEqual([120, 240, 45]);
    overview.unmount();
  });

  const open = (music: Parameters<typeof useFilmTimes>[4] = null) =>
    mountHook(() => useFilmTimes("p1", 3, ["a", "b"], { shots: null, loading: false }, music));

  it("asks again when the backend was too busy to answer, and says so only after the fourth try", async () => {
    vi.useFakeTimers();
    const batch = routes();
    const answers = batch.getMockImplementation()!;
    batch.mockRejectedValue(new Error("Request timed out after 30s"));
    const overview = open();
    await vi.advanceTimersByTimeAsync(1000);
    expect(overview.now).toBeNull(); // still "Working it out…", not "Not known yet"
    batch.mockImplementation(answers);
    await vi.advanceTimersByTimeAsync(5000);
    expect(overview.now).toMatchObject({ pictures: { stillSeconds: 60 }, draftClips: { clipSeconds: 120 }, fullClips: { clipSeconds: 400 } });
    await vi.advanceTimersByTimeAsync(600_000);
    expect(batch).toHaveBeenCalledTimes(6); // answered: not asked again
    overview.unmount();
  });

  it("goes on asking every minute while the page is open and in view, so a line is known once the backend answers", async () => {
    vi.useFakeTimers();
    vi.stubGlobal("document", { visibilityState: "visible" });
    const batch = routes();
    const answers = batch.getMockImplementation()!;
    batch.mockRejectedValue(new Error("no answer"));
    const overview = open();
    await vi.advanceTimersByTimeAsync(82_000);
    expect(overview.now).toEqual({ pictures: null, draftClips: null, fullClips: null, music: null });
    expect(batch).toHaveBeenCalledTimes(12);
    await vi.advanceTimersByTimeAsync(600_000);
    expect(batch).toHaveBeenCalledTimes(12 + 30);
    vi.stubGlobal("document", { visibilityState: "hidden" });
    await vi.advanceTimersByTimeAsync(600_000);
    expect(batch).toHaveBeenCalledTimes(12 + 30);
    vi.stubGlobal("document", { visibilityState: "visible" });
    batch.mockImplementation(answers);
    await vi.advanceTimersByTimeAsync(60_000);
    expect(overview.now).toMatchObject({ pictures: { stillSeconds: 60 }, fullClips: { clipSeconds: 400 } });
    overview.unmount();
  });

  it("the music's time is asked for again too, by itself: the times that are known stay", async () => {
    vi.useFakeTimers();
    const batch = routes();
    const music = vi.mocked(api.estimateMusicRun);
    const answers = music.getMockImplementation()!;
    music.mockRejectedValue(new Error("no answer"));
    const overview = open({ model: null, seconds: 40 });
    await vi.advanceTimersByTimeAsync(1000);
    expect(overview.now).toMatchObject({ pictures: { stillSeconds: 60 }, music: null });
    batch.mockRejectedValue(new Error("no answer"));
    music.mockImplementation(answers);
    await vi.advanceTimersByTimeAsync(5000);
    expect(overview.now).toMatchObject({ pictures: { stillSeconds: 60 }, music: { seconds: 60 } });
    expect(batch).toHaveBeenCalledTimes(3);
    overview.unmount();
  });

  it("asks nothing once the page is left, between two tries or while one is out", async () => {
    vi.useFakeTimers();
    const batch = routes();
    batch.mockRejectedValue(new Error("no answer"));
    const between = open();
    await vi.advanceTimersByTimeAsync(1000);
    between.unmount();
    await vi.advanceTimersByTimeAsync(600_000);
    expect(batch).toHaveBeenCalledTimes(3);
    const fail: Array<() => void> = [];
    batch.mockImplementation(() => new Promise((_, reject) => { fail.push(() => reject(new Error("no answer"))); }));
    const out = open();
    await vi.advanceTimersByTimeAsync(1000);
    batch.mockRejectedValue(new Error("no answer"));
    out.unmount();
    fail.forEach((one) => one());
    await vi.advanceTimersByTimeAsync(600_000);
    expect(batch).toHaveBeenCalledTimes(6);
  });

  it("prices every shot of a film longer than one estimate takes", async () => {
    const batch = routes();
    const got = await estimatePlanned("p1", { shots: 90, seconds: 3, refs: 1 }, "still", false);
    expect(batch).toHaveBeenCalledWith("p1", { what: "still", draft: false, planned: { shots: 60, seconds: 3, refs: 1 } });
    expect([got.stills, got.stillSeconds]).toEqual([90, 2700]);
  });

  it("times the music from this computer's own runs, else from the model's figures with its load", async () => {
    routes();
    expect(await priceMusic("p1", "ace", 40)).toEqual({ seconds: 60, measured: false });
    expect(api.estimateMusicRun).toHaveBeenCalledWith("ace", 40, 1, undefined, null, true);
    const info = vi.spyOn(timelineApi, "getScoreInfo");
    info.mockResolvedValue({ seconds: 20, model: { id: "flash", name: "Flash" }, estimate: { seconds: 25, coldSeconds: 5, basis: "measured", runs: 2 } } as never);
    expect(await priceMusic("p1", null, 40)).toEqual({ seconds: 45, measured: true });
    info.mockResolvedValue({ seconds: 20, model: { id: "flash", name: "Flash" }, estimate: { seconds: 25, basis: "estimated", runs: 0 } } as never);
    await priceMusic("p1", null, 40);
    expect(api.estimateMusicRun).toHaveBeenLastCalledWith("flash", 40, 1, undefined, null, true);  // the film's Automatic
    info.mockResolvedValue({ seconds: 20, model: null, estimate: null } as never);
    expect(await priceMusic("p1", null, 40)).toBeNull();
  });
});

describe("the dialog with no length", () => {
  it("leaves the pictures, the clips and the music out of the total, and says which (ST-12)", async () => {
    routes();
    const project = film();
    const rows = restRows(todo, project, filmMusicSeconds(project, null));
    const times = await Promise.all(rows.map((row) => priceRow(row, project, null)));
    const total = restTotal(rows, times)!;
    expect(total.unknown.map((row) => row.work.kind)).toEqual(["pictures", "clips", "music"]);
    expect([total.seconds, total.writing]).toEqual([90, true]);  // the look's picture and two guessed cast pictures
  });
});

describe("the rows' times (ST-21)", () => {
  it("wait for their own, also when the steps left arrive after the dialog opened", async () => {
    let answer: (() => void) | null = null;
    const price = vi.fn(() => new Promise<{ seconds: number; measured: boolean }>((done) => { answer = () => done({ seconds: 5, measured: false }); }));
    let rows: RestRow[] = [];
    const project = film();
    const hook = mountHook(() => useRestTimes(rows, project, null, false, price));
    await settle();
    expect(hook.now).toEqual([]);  // no step read yet: nothing to price
    rows = [{ step: "pictures", work: { kind: "pictures", shotIds: ["a"] } }];
    hook.rerender();
    expect(hook.now).toBeNull();  // "working it out", not "time not known"
    answer!();
    await settle();
    expect(hook.now).toEqual([{ seconds: 5, measured: false }]);
    hook.unmount();
  });

  it("are asked for again when the planned shots change, and only then", async () => {
    const project = film();
    const rows: RestRow[] = [{ step: "pictures", work: { kind: "pictures", shotIds: ["a"] } }];
    const price = vi.fn(async () => ({ seconds: 5, measured: false }));
    let shots = 2;
    const hook = mountHook(() => useRestTimes(rows, project, { shots, seconds: 4, refs: 0 }, false, price));
    await settle();
    hook.rerender();
    await settle();
    expect(price).toHaveBeenCalledTimes(1);
    shots = 3;
    hook.rerender();
    await settle();
    expect(price).toHaveBeenCalledTimes(2);
    hook.unmount();
  });
});

describe("the planned shots", () => {
  it("are read once for a film with none written", async () => {
    const { usePlannedShots } = await import("../../overview/filmPrice");
    const read = vi.spyOn(planApi, "getStoryboardShotTemplates").mockResolvedValue({ slots: [{ seconds: 3 }, { seconds: 5 }] } as never);
    const project = film();
    const hook = mountHook(() => usePlannedShots(project));
    expect(hook.now).toEqual({ planned: null, loading: true });
    await settle();
    expect(hook.now).toEqual({ planned: { shots: 2, seconds: 4, refs: 2 }, loading: false });
    const written = mountHook(() => usePlannedShots(film({ shots: [{ id: "a", seconds: 4 }] })));
    expect(written.now).toEqual({ planned: null, loading: false });
    expect(read).toHaveBeenCalledTimes(1);
    read.mockRejectedValue(new Error("offline"));
    const offline = mountHook(() => usePlannedShots(film({ plan: { brief: "", filmSeconds: 10 } })));
    await settle();
    expect(offline.now).toMatchObject({ planned: { shots: 2, seconds: 5 }, loading: false });
    [hook, written, offline].forEach((h) => h.unmount());
  });
});
