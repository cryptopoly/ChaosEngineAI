/**
 * "Do the rest for me" (WP9) on the screen: what the header control shows from the lead's snapshot (start, the step it
 * is at with Stop, nothing left, the lead at work), that a press opens the confirm dialog and sends nothing (design
 * review B1), the dialog's steps, models, times, grant and the models it needs, the writer's chip, the "Writer's
 * pick" mark on a picked candidate, and the run's line once the rest is done or a step failed.
 * Mounted without a DOM; the translations are stand-ins.
 */
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { LeadReady, LeadSnapshot, RestPlan } from "../../../../../api/storyboardLead";
import type { KeepGoingRun, StoryboardCandidate, StoryboardProject } from "../../../../../types";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));
vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, options: Record<string, unknown> = {}) =>
      String(options.defaultValue ?? key).replace(/\{(\w+)\}/g, (match, name: string) => (name in options ? String(options[name]) : match)),
  }),
}));

import { CandidateTiles } from "../../style/FlowParts";
import { leadPause } from "../../../lead/leadPause";
import { leadSentence } from "../../../lead/LeadStatusLine";
import { leadStatus } from "../../../lead/leadStatus";
import type { UseLeadResult } from "../../../lead/useLead";
import { DoTheRest, WriterChip } from "../DoTheRest";
import { GUESSED_CAST, plannedShots } from "../../overview/filmPrice";
import { LINE_SECONDS, priceRow, RestDialog, restTotal } from "../RestDialog";
import { isWriterPick, linesSecondsPer, restControl, restHours, restNeeds, restProblems, restRows, restVoiceNames } from "../restLogic";

const t = ((key: string, options: Record<string, unknown> = {}) =>
  String(options.defaultValue ?? key).replace(/\{(\w+)\}/g, (m, name: string) => (name in options ? String(options[name]) : m))) as never;

function run(over: Partial<KeepGoingRun> = {}): KeepGoingRun {
  return {
    runId: "kg-1", sessionId: "lead-p1", state: "running", phase: "turn", nudges: 1, cap: 20, goal: "", projectId: "p1",
    startedAt: 1, updatedAt: 1, noProgress: 0, stopCode: null, stopReason: null, stopDetail: null, stoppedAt: null,
    resumable: false, grant: { mode: "auto", until: 9, secondsLeft: 3600 }, gpuMode: "auto", turnRunning: false,
    pendingPlans: 0, messageCount: 2, job: "rest", ...over,
  };
}

const plan = (current: RestPlan["current"]): RestPlan => ({
  current,
  steps: [{ id: "style", state: "done" }, { id: "cast", state: "skipped" }, { id: "shots", state: current === "shots" ? "todo" : "done" }],
});

function snap(over: Partial<LeadSnapshot> = {}): LeadSnapshot {
  return {
    projectId: "p1", sessionId: "lead-p1", messageCount: 0, messages: [], run: null,
    turn: { running: false, plans: [], partial: null }, resting: false, job: null, notes: [], rest: plan("shots"), ...over,
  };
}

function lead(s: LeadSnapshot | null, over: Partial<UseLeadResult> = {}): UseLeadResult {
  const ok = vi.fn(async () => true);
  return { lead: s, messages: [], busy: false, error: null, doTheRest: ok, stop: ok, clearError: vi.fn(), refresh: vi.fn(), ...over };
}

const names = { style: "Style", cast: "Cast", shots: "Shots", pictures: "Pictures", clips: "Clips", timeline: "Timeline" };

const film = {
  id: "p1", name: "Film", revision: 3, audio: [], captions: [], batches: [],
  plan: { brief: "A keeper keeps the light on.", filmSeconds: 30 },
  defaults: { exportPreset: "16:9", resolution: "720p", width: 1280, height: 720, fps: 24, imageModel: "img", videoModel: "vid", musicModel: "ace" },
  references: {
    styles: [{ id: "s1", name: "Look", description: "fog", images: [], candidates: [{ id: "c1", path: "a.png" }], picked: null }],
    characters: [
      { id: "k1", name: "Elara", description: "a keeper", images: [], candidates: [] },
      { id: "k2", name: "Tomas", description: "a fisherman", images: [], candidates: [] },
      { id: "k3", name: "", description: "", images: [], candidates: [] },
    ],
    places: [],
  },
  shots: [
    { id: "a", startFrom: "generate", seconds: 4, clipSize: "draft", takes: [], activeTake: null, status: "idle" },
    { id: "b", startFrom: "generate", seconds: 4, clipSize: "full", takes: [], activeTake: null, status: "idle" },
  ],
} as unknown as StoryboardProject;

const readyOk: LeadReady = {
  lines: [{ id: "pictures", level: "ok", code: "keeps-look", model: "Iris" }, { id: "clips", level: "ok", code: "safe", model: "Wan" },
    { id: "music", level: "ok", code: "ok", model: "ACE" }],
  resolutions: {}, roomGb: 24, lookModels: [], canStart: true,
};
const chatLoaded = { chatModels: [{ key: "q", label: "Qwen" }], preferredChatModel: "q", loadedChatModel: "Qwen", onLoadChatModel: vi.fn() } as never;
const shell = { stepNames: names, project: film, ready: readyOk, chat: chatLoaded };
const allTodo: RestPlan = { current: "style", steps: (["style", "cast", "shots", "pictures", "clips", "timeline"] as const).map((id) => ({ id, state: "todo" as const, ...(id === "shots" ? { writes: true } : {}) })) };

describe("restControl", () => {
  it("starts, runs at a step, has nothing left, or waits for the lead", () => {
    expect(restControl(null)).toEqual({ kind: "start", step: null });
    expect(restControl(snap())).toEqual({ kind: "start", step: "shots" });
    expect(restControl(snap({ run: run() }))).toEqual({ kind: "running", step: "shots" });
    expect(restControl(snap({ rest: plan(null) }))).toEqual({ kind: "done" });
    expect(restControl(snap({ run: run({ job: "lead" }) }))).toEqual({ kind: "lead" });
    // A stopped rest run carries on from the same button.
    expect(restControl(snap({ run: run({ state: "stopped", stopCode: "user_stopped", resumable: true }) }))).toEqual({ kind: "start", step: "shots" });
  });

  it("keeps the lead's hours limit", () => {
    expect(restHours(null)).toBe(2);
    expect(restHours(snap({ run: run({ state: "stopped", lastGrant: { mode: "auto", hours: 7 } }) }))).toBe(7);
    expect(restHours(snap({ run: run({ state: "stopped", lastGrant: { mode: "auto", hours: 40 } }) }))).toBe(12);
  });

  it("knows the writer's picks", () => {
    const project = { flow: { step: null, styleSkipped: false, castSkipped: false, writerPicks: ["c_1", "t_2"] } } as Pick<StoryboardProject, "flow">;
    expect([isWriterPick(project, "c_1"), isWriterPick(project, "t_2"), isWriterPick(project, "t_3"), isWriterPick({ flow: undefined }, "c_1")])
      .toEqual([true, true, false, false]);
  });
});

describe("DoTheRest", () => {
  it("shows the button, and the step with Stop while it runs", () => {
    const idle = renderToStaticMarkup(<DoTheRest {...shell} lead={lead(snap())} stepNames={names} />);
    expect(idle).toContain("Do the rest for me");
    expect(idle).not.toContain("disabled");
    const running = renderToStaticMarkup(<DoTheRest {...shell} lead={lead(snap({ run: run() }))} stepNames={names} />);
    expect(running).toContain("Doing the rest · Shots");
    expect(running).toContain("Stop");
    expect(running).not.toContain("Do the rest for me");
  });

  it("names the Cast step while the writer's cast is made (D0244)", () => {
    const atCast = snap({ run: run(), rest: { current: "cast", steps: [{ id: "style", state: "done" }, { id: "cast", state: "todo" }] } });
    expect(restControl(atCast)).toEqual({ kind: "running", step: "cast" });
    expect(renderToStaticMarkup(<DoTheRest {...shell} lead={lead(atCast)} stepNames={names} />)).toContain("Doing the rest · Cast");
  });

  it("is off with nothing left or while the lead works", () => {
    const done = renderToStaticMarkup(<DoTheRest {...shell} lead={lead(snap({ rest: plan(null) }))} stepNames={names} />);
    expect(done).toContain("disabled");
    expect(done).toContain("Every step before Export is done.");
    const busy = renderToStaticMarkup(<DoTheRest {...shell} lead={lead(snap({ run: run({ job: "lead" }) }))} stepNames={names} />);
    expect(busy).toContain("The lead is at work on this film.");
  });

  it("a press opens the confirm dialog and starts nothing (design review B1)", async () => {
    const doTheRest = vi.fn(async () => true);
    const l = lead(snap(), { doTheRest });
    stateSets.length = 0;
    const element = DoTheRest({ ...shell, lead: l }) as React.ReactElement<{ children: React.ReactNode[] }>;
    const button = (element.props.children as React.ReactElement<{ onClick?: () => void }>[]).find((child) => child?.props?.onClick) as React.ReactElement<{ onClick: () => void }>;
    button.props.onClick();
    await Promise.resolve();
    expect(doTheRest).not.toHaveBeenCalled();
    expect(stateSets).toContainEqual(true);  // asking: the dialog shows
  });

  it("the writer's chip names the loaded chat model, or says there is none", () => {
    expect(renderToStaticMarkup(<WriterChip model="Qwen 9B" />)).toContain("Writer: Qwen 9B");
    expect(renderToStaticMarkup(<WriterChip model={null} />)).toContain("No writer");
  });
});

const stateSets: unknown[] = [];
vi.mock("react", async (original) => {
  const real = await original<typeof import("react")>();
  return { ...real, useId: () => "id", useState: <S,>(init: S | (() => S)) => [typeof init === "function" ? (init as () => S)() : init, (next: unknown) => stateSets.push(next)] };
});

describe("the confirm dialog", () => {
  it("lists the steps left with what each makes, in order", () => {
    const rows = restRows(allTodo, film, 40);
    expect(rows.map((row) => row.step)).toEqual(["style", "cast", "shots", "pictures", "clips", "timeline"]);
    expect(rows[0].work).toEqual({ kind: "pick", step: "style", n: 1 });
    expect(rows[1].work).toMatchObject({ kind: "make", n: 2, refIds: ["k1", "k2"] });
    expect(rows[2].work).toMatchObject({ kind: "writeShots", shots: 2 });
    expect(rows[3].work).toEqual({ kind: "pictures", shotIds: ["a", "b"] });
    expect(rows[4].work).toEqual({ kind: "clips", draftIds: ["a"], fullIds: ["b"] });
    expect(rows[5].work).toEqual({ kind: "music", seconds: 40 });
    // The clips come after pictures still to make, though the backend has none left yet.
    const picturesFirst: RestPlan = { current: "pictures", steps: [{ id: "pictures", state: "todo" }, { id: "clips", state: "done" }] };
    expect(restRows(picturesFirst, film, 40).map((row) => row.step)).toEqual(["pictures", "clips"]);
    // A film with no cast: the writer suggests it (D0244). Done and skipped steps are not listed.
    const noCast = { ...film, references: { ...film.references, characters: [] } } as StoryboardProject;
    expect(restRows({ current: "cast", steps: [{ id: "style", state: "done" }, { id: "cast", state: "todo" }] }, noCast, 40))
      .toEqual([{ step: "cast", work: { kind: "writeCast" } }]);
  });

  it("counts what the backend says is made again: a new picture for a shot that has one, a full-size clip again", () => {
    const again: RestPlan = { current: "pictures", steps: [
      { id: "pictures", state: "todo", shotIds: ["b"] }, { id: "clips", state: "todo", draftIds: [], fullIds: ["a", "b"] }] };
    expect(restRows(again, film, 40).map((row) => row.work)).toEqual([
      { kind: "pictures", shotIds: ["b"] }, { kind: "clips", draftIds: [], fullIds: ["a", "b"] }]);
  });

  it("does not say everything is done before the steps left are read", () => {
    const html = renderToStaticMarkup(
      <RestDialog project={film} rest={undefined} stepNames={names} ready={null} chat={chatLoaded} hours={2} onStart={vi.fn()} onCancel={vi.fn()} />,
    );
    expect(html).toContain("Reading what is left to do…");
    expect(html).not.toContain("Every step before Export is done.");
    expect(html).not.toContain(">Start<");
  });

  it("needs the writer only for words to write, and says which model is missing", () => {
    const picks: RestPlan = { current: "style", steps: [{ id: "style", state: "todo" }] };
    const picksOnly = restRows(picks, film, 40);
    expect(restNeeds(picksOnly)).toEqual({ writer: false, pictures: false, clips: false });
    const all = restRows(allTodo, film, 40);
    expect(restNeeds(all)).toEqual({ writer: true, pictures: true, clips: true });
    // Pictures and clips made again from words that are there, and the music: no chat model.
    const again: RestPlan = { current: "pictures", steps: [{ id: "shots", state: "done" }, { id: "pictures", state: "todo", shotIds: ["b"] },
      { id: "clips", state: "todo", draftIds: [], fullIds: ["b"] }, { id: "timeline", state: "todo" }] };
    const noChat = { chatLoaded: false, chatInstalled: 0, preferredChat: null, ready: readyOk };
    expect(restNeeds(restRows(again, film, 40))).toEqual({ writer: false, pictures: true, clips: true });
    expect(restProblems(restRows(again, film, 40), noChat)).toEqual([]);
    const none = { chatLoaded: false, chatInstalled: 0, preferredChat: null, ready: { ...readyOk, lines: [
      { id: "pictures", level: "stop", code: "not-installed" }, { id: "clips", level: "stop", code: "missing" }] } as LeadReady };
    expect(restProblems(all, none).map((p) => p.kind)).toEqual(["noWriter", "noPictures", "noClips"]);
    expect(restProblems(all, { ...none, chatInstalled: 1, preferredChat: "Qwen" })[0]).toEqual({ kind: "writerNotLoaded", model: "Qwen" });
    expect(restProblems(picksOnly, none)).toEqual([]);
    // One that the film names, or that waits for its engine, is said by its name and nothing else.
    const named = { id: "a/b", name: "Klein", absent: "not-installed" as const };
    const waits = { ...readyOk, lines: [
      { id: "pictures", level: "stop", code: "not-installed", waiting: named }, { id: "clips", level: "stop", code: "missing", waiting: named }] } as LeadReady;
    expect(restProblems(all, { chatLoaded: true, chatInstalled: 1, preferredChat: null, ready: waits }).map((p) => p.kind)).toEqual(["waiting", "waiting"]);
    // A size that does not fit is not a missing model.
    const tight = { ...readyOk, lines: [{ id: "clips", level: "stop", code: "wontfit", fitsAt: "480p" }] } as LeadReady;
    expect(restProblems(all, { chatLoaded: true, chatInstalled: 1, preferredChat: null, ready: tight })).toEqual([]);
  });

  it("shows the steps, the models, the grant and Start; a missing model turns Start off with its fix", () => {
    const html = renderToStaticMarkup(
      <RestDialog project={film} rest={allTodo} stepNames={names} ready={readyOk} chat={chatLoaded} hours={2} onStart={vi.fn()} onCancel={vi.fn()} />,
    );
    // The stand-in translations leave the plural forms as they are; the counts are what is checked.
    expect(html).toContain("<strong>Style</strong>: {n, plural, one {picks the first picture made}");
    expect(html).toContain("<strong>Cast</strong>: {n, plural, one {makes 1 picture and picks it} other {makes 1 picture of each of # and picks it}}");
    expect(html).toContain("(1 draft size, 1 full size)");
    expect(html).toContain("<strong>Shots</strong>: the writer finishes the shots");
    expect(html).toContain("<dt>Writer</dt><dd>Qwen</dd>");
    expect(html).toContain("<dt>Clips</dt><dd>Wan</dd>");
    expect(html).toContain("Renders are approved for up to # hours.");
    expect(html).toMatch(/<button[^>]*class="primary-button"[^>]*>Start<\/button>/);
    expect(html).not.toMatch(/<button[^>]*disabled[^>]*>Start</);
    const off = renderToStaticMarkup(
      <RestDialog project={film} rest={allTodo} stepNames={names} chat={{ chatModels: [] }} hours={2} onStart={vi.fn()} onCancel={vi.fn()}
        ready={{ ...readyOk, lines: [{ id: "pictures", level: "stop", code: "not-installed" }] } as LeadReady} onOpenAppTab={vi.fn()} />,
    );
    expect(off).toContain("No chat model is installed. The writer needs one.");
    expect(off).toContain(">Get a chat model<");
    expect(off).toContain("No picture model is installed.");
    expect(off).toMatch(/<button[^>]*disabled=""[^>]*>Start<\/button>/);
  });

  it("prices each step with the estimate routes; the writing has no price", async () => {
    const api = await import("../../../../../api");
    const lib = await import("../../style/candidatesApi");
    const batch = vi.spyOn(api, "estimateStoryboardBatch").mockResolvedValue({ seconds: 60, basis: "measured" } as never);
    const music = vi.spyOn(api, "estimateMusicRun").mockResolvedValue({ estimate: { seconds: 30 } } as never);
    const candidate = vi.spyOn(lib, "priceCandidates").mockResolvedValue({ estimate: { seconds: 20, perPicture: 20, basis: "estimated" } } as never);
    const rows = restRows(allTodo, film, 40);
    const times = await Promise.all(rows.map((row) => priceRow(row, film)));
    expect(times).toEqual([null, { seconds: 40, measured: false }, null, { seconds: 60, measured: true }, { seconds: 120, measured: true }, { seconds: 30, measured: false }]);
    expect(candidate).toHaveBeenCalledWith("p1", "k1", 1);
    expect(batch).toHaveBeenCalledWith("p1", { what: "clip", shotIds: ["a"], draft: true });
    expect(batch).toHaveBeenCalledWith("p1", { what: "clip", shotIds: ["b"], draft: false });
    expect(music).toHaveBeenCalledWith("ace", 40, 1, undefined, null, true);  // cold: the renders before it take its memory
    vi.restoreAllMocks();
  });

  it("prices every step before the shots or the cast exist, and the total adds them all (run 2, film B)", async () => {
    // Film B read "All of it about 9 s, plus the writing" for a run of 8 minutes: only the music had a price.
    const api = await import("../../../../../api");
    const batch = vi.spyOn(api, "estimateStoryboardBatch").mockImplementation(async (_pid, body) =>
      ({ seconds: body.what === "clip" ? 150 : 40 * (body.planned?.shots ?? 1), basis: "estimated" }) as never);
    const music = vi.spyOn(api, "estimateMusicRun").mockResolvedValue({ estimate: { seconds: 72 } } as never);
    const bare = {
      ...film, plan: { brief: "Ada and Felix take a swarm.", filmSeconds: 10 }, shots: [],
      references: { styles: [], characters: [], places: [] },
    } as unknown as StoryboardProject;
    expect(plannedShots(bare)).toEqual({ shots: 2, seconds: 5, refs: GUESSED_CAST });
    const rows = restRows(allTodo, bare, 20);
    expect(rows.map((row) => row.work.kind)).toEqual(["describeStyle", "writeCast", "writeShots", "pictures", "clips", "music"]);
    const times = await Promise.all(rows.map((row) => priceRow(row, bare)));
    expect(times.map((time) => time?.seconds ?? null)).toEqual([40, 80, null, 80, 150, 72]);
    expect(batch).toHaveBeenCalledWith("p1", { what: "still", draft: false, planned: { shots: 2, seconds: 5, refs: 2 } });
    expect(batch).toHaveBeenCalledWith("p1", { what: "clip", draft: true, planned: { shots: 2, seconds: 5, refs: 2 } });
    expect(music).toHaveBeenCalledWith("ace", 20, 1, undefined, null, true);
    expect(restTotal(rows, times)).toEqual({ seconds: 422, writing: true, unknown: [] });
    vi.restoreAllMocks();
  });

  it("adds the writing to the total only when the writer has work, and names the steps with no price (ST-12)", () => {
    const renders = [
      { step: "style", work: { kind: "pick", step: "style", n: 1 } },
      { step: "pictures", work: { kind: "pictures", shotIds: ["a"] } },
    ] as never;
    expect(restTotal(renders, [null, { seconds: 50, measured: true }])).toEqual({ seconds: 50, writing: false, unknown: [] });
    expect(restTotal(renders, [null, null])).toBeNull();
    const clips = { step: "clips", work: { kind: "clips", draftIds: ["a"], fullIds: [] } };
    const unknownClips = [...(renders as unknown[]), clips] as never;
    expect(restTotal(unknownClips, [null, { seconds: 50, measured: true }, null])).toEqual({ seconds: 50, writing: false, unknown: [clips] });
  });
});

describe("the dialog's lines and voices (polish review M8)", () => {
  it("times a spoken line from this session's speech jobs, else a few seconds a line", async () => {
    expect(linesSecondsPer([])).toBeNull();
    expect(linesSecondsPer([
      { state: "done", spoken: ["a", "b"], createdAt: 100, finishedAt: 104 },
      { state: "done", spoken: ["c"], createdAt: 200, finishedAt: 202 },
      { state: "failed", spoken: ["d"], createdAt: 300, finishedAt: 330 },
    ])).toBe(2);
    const voices = await import("../../../voices/voicesApi");
    const state = vi.spyOn(voices, "getLinesState").mockResolvedValue({ total: 3, left: 3, speech: null, jobs: [] });
    const lines = { step: "timeline", work: { kind: "lines", n: 3, speech: null } } as never;
    expect(await priceRow(lines, film)).toEqual({ seconds: 3 * LINE_SECONDS, measured: false });
    // Lines no voice can speak are not priced, and add nothing unknown to the total.
    const silent = { step: "timeline", work: { kind: "lines", n: 3, speech: "No voice is ready." } } as never;
    expect(await priceRow(silent, film)).toBeNull();
    expect(restTotal([silent, { step: "pictures", work: { kind: "pictures", shotIds: ["a"] } }] as never, [null, { seconds: 50, measured: true }]))
      .toEqual({ seconds: 50, writing: false, unknown: [] });
    expect(state).toHaveBeenCalledTimes(1);
    vi.restoreAllMocks();
  });

  it("names the voices the lines use, each once", () => {
    const project = {
      references: { characters: [{ voice: "af_bella" }, { voice: "am_fenrir" }, { voice: "af_bella" }, { voice: null }] },
      defaults: { voice: "x_unknown" },
    } as unknown as StoryboardProject;
    expect(restVoiceNames(project, [{ id: "af_bella", name: "Bella" }, { id: "am_fenrir", name: "Fenrir" }])).toEqual(["Bella", "Fenrir", "x_unknown"]);
  });
});

describe("Writer's pick on the steps", () => {
  const candidates = [{ id: "c_1", path: "media/refs/r/c_1.png" }, { id: "c_2", path: "media/refs/r/c_2.png" }] as StoryboardCandidate[];

  it("marks the picked candidate the run picked, and only that one", () => {
    const html = renderToStaticMarkup(
      <CandidateTiles projectId="p1" candidates={candidates} picked="c_1" pending={0} label={(i) => `Picture ${i + 1}`} writerPicks={["c_1"]} onPick={vi.fn()} />,
    );
    expect(html.match(/Writer&#x27;s pick/g)?.length).toBe(1);
    const owners = renderToStaticMarkup(
      <CandidateTiles projectId="p1" candidates={candidates} picked="c_2" pending={0} label={(i) => `Picture ${i + 1}`} writerPicks={["c_1"]} onPick={vi.fn()} />,
    );
    expect(owners).not.toContain("Writer");
  });
});

describe("the lead's line for the rest", () => {
  it("says the rest is done, and why a step stopped it", () => {
    const finished = leadStatus(snap({ run: run({ state: "stopped", stopCode: "complete_rest" }) }), true);
    expect(finished.state).toBe("finished");
    expect(leadSentence(t, finished, null, { size: "720p" })).toBe("Everything before Export is done. Check the film and export it.");
    const failed = run({ state: "stopped", stopCode: "step_failed", stopDetail: "No picture model is installed.", resumable: true });
    const pause = leadPause(failed, null, true);
    expect(pause).toEqual({ kind: "step", fix: "carryOn", details: "No picture model is installed." });
    expect(leadSentence(t, leadStatus(snap({ run: failed }), true), pause, { size: "720p" })).toBe("Paused: a step could not be done.");
  });
});
