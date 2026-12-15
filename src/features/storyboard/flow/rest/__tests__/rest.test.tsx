/**
 * "Do the rest for me" (WP9) on the screen: what the header control shows from the lead's snapshot (start, the step it
 * is at with Stop, nothing left, the lead at work), what a press sends (the rest's job, renders approved for the lead's
 * hours), the "Writer's pick" mark on a picked candidate, and the lead's line once the rest is done or a step failed.
 * Mounted without a DOM; the translations are stand-ins.
 */
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { LeadSnapshot, RestPlan } from "../../../../../api/storyboardLead";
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
import { DoTheRest } from "../DoTheRest";
import { isWriterPick, restControl, restHours } from "../restLogic";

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
  return { lead: s, messages: [], busy: false, error: null, start: ok, doTheRest: ok, stop: ok, send: ok, grant: ok, fresh: ok, clearError: vi.fn(), ...over };
}

const names = { style: "Style", cast: "Cast", shots: "Shots", pictures: "Pictures", clips: "Clips", timeline: "Timeline" };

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
    expect(restHours(null, null)).toBe(2);
    expect(restHours(null, 5)).toBe(5);
    expect(restHours(snap({ run: run({ state: "stopped", lastGrant: { mode: "auto", hours: 7 } }) }), 5)).toBe(7);
    expect(restHours(null, 40)).toBe(12);
  });

  it("knows the writer's picks", () => {
    const project = { flow: { step: null, styleSkipped: false, castSkipped: false, writerPicks: ["c_1", "t_2"] } } as Pick<StoryboardProject, "flow">;
    expect([isWriterPick(project, "c_1"), isWriterPick(project, "t_2"), isWriterPick(project, "t_3"), isWriterPick({ flow: undefined }, "c_1")])
      .toEqual([true, true, false, false]);
  });
});

describe("DoTheRest", () => {
  it("shows the button, and the step with Stop while it runs", () => {
    const idle = renderToStaticMarkup(<DoTheRest projectId="p1" lead={lead(snap())} stepNames={names} />);
    expect(idle).toContain("Do the rest for me");
    expect(idle).not.toContain("disabled");
    const running = renderToStaticMarkup(<DoTheRest projectId="p1" lead={lead(snap({ run: run() }))} stepNames={names} />);
    expect(running).toContain("Doing the rest · Shots");
    expect(running).toContain("Stop");
    expect(running).not.toContain("Do the rest for me");
  });

  it("names the Cast step while the writer's cast is made (D0244)", () => {
    const atCast = snap({ run: run(), rest: { current: "cast", steps: [{ id: "style", state: "done" }, { id: "cast", state: "todo" }] } });
    expect(restControl(atCast)).toEqual({ kind: "running", step: "cast" });
    expect(renderToStaticMarkup(<DoTheRest projectId="p1" lead={lead(atCast)} stepNames={names} />)).toContain("Doing the rest · Cast");
  });

  it("is off with nothing left or while the lead works", () => {
    const done = renderToStaticMarkup(<DoTheRest projectId="p1" lead={lead(snap({ rest: plan(null) }))} stepNames={names} />);
    expect(done).toContain("disabled");
    expect(done).toContain("Every step before Export is done.");
    const busy = renderToStaticMarkup(<DoTheRest projectId="p1" lead={lead(snap({ run: run({ job: "lead" }) }))} stepNames={names} />);
    expect(busy).toContain("The lead is at work on this film.");
  });

  it("starts the rest's job with the lead's hours", async () => {
    const doTheRest = vi.fn(async () => true);
    const l = lead(snap(), { doTheRest });
    const element = DoTheRest({ projectId: "p1", lead: l, stepNames: names }) as React.ReactElement<{ children: React.ReactNode[] }>;
    const button = (element.props.children as React.ReactElement<{ onClick: () => void }>[])[0];
    button.props.onClick();
    await Promise.resolve();
    expect(doTheRest).toHaveBeenCalledWith(2);
  });
});

vi.mock("react", async (original) => {
  const real = await original<typeof import("react")>();
  return { ...real, useState: <S,>(init: S | (() => S)) => [typeof init === "function" ? (init as () => S)() : init, vi.fn()] };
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
