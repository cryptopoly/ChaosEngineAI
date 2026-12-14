/**
 * The project lead on the screen (D0230): the ready list and Start, the one status line, the lead column in each
 * state, the small card on Plan and the Board, and the word on a project's card.
 */
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { LeadReady, LeadSnapshot } from "../../../api/storyboardLead";
import type { ChatMessage, KeepGoingRun, StoryboardProject, StudioPlan } from "../../../types";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import { AskLeadCard } from "../lead/AskLeadCard";
import { LeadPanel } from "../lead/LeadPanel";
import { canStart, leadRow, readyRows, MIN_CONTEXT_TOKENS } from "../lead/leadReady";
import { LeadSetup } from "../lead/LeadSetup";
import { lastLeadLine, leadRows, leadStatus, minutesLeft } from "../lead/leadStatus";
import { LeadStatusLine } from "../lead/LeadStatusLine";
import { leadIsBusy, type UseLeadResult } from "../lead/useLead";
import type { PlanChatDeps } from "../PlanTab";
import { cardStatus } from "../useStoryboardProjects";
import type { UseStoryboardResult } from "../useStoryboard";

const project = {
  id: "p1", name: "Film", revision: 3, shots: [], audio: [], captions: [], batches: [],
  references: { characters: [], places: [], styles: [] }, plan: { brief: "A fox crosses a frozen lake at dawn." },
  defaults: { exportPreset: "16:9", resolution: "1080p", width: 1920, height: 1080, fps: 24, imageModel: "img", videoModel: "vid" },
} as unknown as StoryboardProject;

const chat: PlanChatDeps = {
  chatModels: [{ key: "qwen", label: "Qwen 9B" }] as never, preferredChatModel: "qwen", loadedChatModel: "Qwen 9B",
  loadedSupportsTools: true, loadedContextTokens: 32768, onLoadChatModel: async () => undefined,
};

function ready(over: Partial<LeadReady> = {}): LeadReady {
  return {
    lines: [
      { id: "pictures", level: "ok", code: "keeps-look", model: "Iris" },
      { id: "clips", level: "ok", code: "safe", model: "Wan" },
      { id: "music", level: "ok", code: "ok", model: "ACE" },
    ],
    resolutions: {
      "480p": { level: "safe", needGb: 8 }, "720p": { level: "safe", needGb: 12 }, "1080p": { level: "tight", needGb: 20 },
      "1440p": { level: "wontfit", needGb: 40 }, "2160p": { level: "wontfit", needGb: 70 },
    },
    roomGb: 24, lookModels: [{ id: "iris", name: "Iris" }], canStart: true,
    ...over,
  };
}

function run(over: Partial<KeepGoingRun> = {}): KeepGoingRun {
  return {
    runId: "kg-1", sessionId: "lead-p1", state: "running", phase: "turn", nudges: 2, cap: 20, goal: "g", projectId: "p1",
    startedAt: 1, updatedAt: 2, noProgress: 0, stopCode: null, stopReason: null, stopDetail: null, stoppedAt: null,
    resumable: false, grant: { mode: "manual", until: null, secondsLeft: null }, gpuMode: "auto", turnRunning: true,
    pendingPlans: 0, messageCount: 2, ...over,
  };
}

function snapshot(over: Partial<LeadSnapshot> = {}): LeadSnapshot {
  return {
    projectId: "p1", sessionId: "lead-p1", messageCount: 0, messages: [], run: null,
    turn: { running: false, plans: [], partial: null }, resting: false, job: null, notes: [], ...over,
  };
}

const plan: StudioPlan = {
  planId: "plan-1", sessionId: "lead-p1", status: "pending",
  items: [{ callId: "c1", tool: "storyboard_generate", kind: "image", prompt: "Fox on ice", estimatedSeconds: 40 }],
  memory: { chatModel: "Qwen 9B", freeGb: 20, level: "ok", advice: null },
} as unknown as StudioPlan;

const thread: ChatMessage[] = [
  { role: "user", text: "Keep going (automatic message 1 of 20 from the app, not from the user).\nThe owner pressed Start.", keepGoing: { nudge: 1, cap: 20, why: "start" } },
  { role: "assistant", text: "I will make the four pictures first.", toolCalls: [
    { id: "t1", name: "storyboard_project", arguments: {}, result: "{}", elapsed: 0.1 },
    { id: "t2", name: "list_models", arguments: {}, result: "{}", elapsed: 0.1 },
  ] },
  { role: "user", text: "Make the fox red." },
  { role: "assistant", text: "Should the lake be at dawn or at dusk?" },
] as unknown as ChatMessage[];

function lead(snap: LeadSnapshot | null, messages: ChatMessage[] = [], over: Partial<UseLeadResult> = {}): UseLeadResult {
  const ok = async () => true;
  return { lead: snap, messages, busy: false, error: null, start: ok, stop: ok, send: ok, grant: ok, fresh: ok, clearError: () => undefined, ...over };
}

const story = { busy: false, op: vi.fn(async () => true), reload: vi.fn() } as unknown as UseStoryboardResult;

function panel(snap: LeadSnapshot | null, messages: ChatMessage[] = [], p = project, r: LeadReady | null = ready()) {
  const l = lead(snap, messages);
  return renderToStaticMarkup(
    <LeadPanel project={p} story={story} lead={l} status={leadStatus(snap, p.shots.length > 0)} ready={r} chat={chat} onTab={vi.fn()} />,
  );
}

describe("the ready list before Start", () => {
  it("the lead's own line: loaded and able, not loaded, none installed, no tools", () => {
    const facts = { loaded: "Qwen", supportsTools: true, contextTokens: 32768, installed: 2 };
    expect(leadRow(facts, false)).toMatchObject({ level: "ok", code: "ok" });
    expect(leadRow({ ...facts, loaded: null }, false)).toMatchObject({ level: "stop", code: "not-loaded" });
    expect(leadRow({ ...facts, loaded: null, installed: 0 }, false)).toMatchObject({ level: "stop", code: "none-installed" });
    expect(leadRow({ ...facts, supportsTools: false }, false)).toMatchObject({ level: "stop", code: "no-tools" });
    expect(leadRow({ ...facts, supportsTools: false }, true)).toMatchObject({ level: "warn", code: "tools-anyway" });
    expect(leadRow({ ...facts, supportsTools: null }, false).level).toBe("ok");
  });

  it("a stop on any line keeps Start off, a warning does not, and an unread check keeps it off", () => {
    const facts = { loaded: "Qwen", supportsTools: true, contextTokens: 32768, installed: 1 };
    expect(canStart(readyRows(ready(), facts, false), ready())).toBe(true);
    const warned = ready({ lines: [{ id: "pictures", level: "warn", code: "words-only", model: "Flux" }] });
    expect(canStart(readyRows(warned, facts, false), warned)).toBe(true);
    const stopped = ready({ lines: [{ id: "clips", level: "stop", code: "missing" }] });
    expect(canStart(readyRows(stopped, facts, false), stopped)).toBe(false);
    expect(canStart(readyRows(null, facts, false), null)).toBe(false);
    expect(canStart(readyRows(ready(), { ...facts, loaded: null }, false), ready())).toBe(false);
    const small = readyRows(ready(), { ...facts, contextTokens: MIN_CONTEXT_TOKENS - 1 }, false);
    expect(small.find((row) => row.id === "context")).toMatchObject({ level: "warn" });
  });

  function setup(r: LeadReady | null, c: PlanChatDeps = chat, p = project) {
    return renderToStaticMarkup(
      <LeadSetup project={p} ready={r} chat={c} busy={false} again={false} onStart={vi.fn()} onByHand={vi.fn()}
        onOpenAppTab={vi.fn()} onUseSize={vi.fn()} onUseImageModel={vi.fn()} />,
    );
  }
  const startButton = (html: string) => /<button[^>]*class="primary-button"[^>]*>Start the lead<\/button>/.exec(html)?.[0] ?? "";

  it("all clear: the brief, every line fine, the three sizes with their fit, Start on", () => {
    const html = setup(ready());
    expect(html).toContain("A fox crosses a frozen lake at dawn.");
    expect(html).toContain("Project lead: Qwen 9B. It can use tools.");
    expect(html).toContain("Pictures: Iris. It keeps a character&#x27;s look from a cast picture.");
    expect(html).toContain("Clips: Wan at 1080p.");
    expect(html).toContain("The lead rests while a render runs");
    expect(html).not.toContain('data-level="stop"');
    expect(startButton(html)).not.toContain("disabled");
    expect(html).toContain("Work by hand instead");
    // 720p, 1080p and 4K are in view with their fit; the film's size is the chosen one.
    expect(html).toMatch(/aria-checked="false"[^>]*data-fit="safe"[^>]*>.*?720p.*?Fits/s);
    expect(html).toMatch(/aria-checked="true"[^>]*data-fit="tight"[^>]*>.*?1080p.*?Tight/s);
    expect(html).toMatch(/data-fit="wontfit"[^>]*>.*?4K.*?Will not fit/s);
    expect(html).not.toContain(">1440p<");
  });

  it("warnings: words-only pictures are said before anything renders, with a model that keeps a look on offer", () => {
    const html = setup(ready({ lines: [
      { id: "pictures", level: "warn", code: "words-only", model: "Flux" },
      { id: "clips", level: "warn", code: "tight", model: "Wan" },
      { id: "music", level: "warn", code: "missing" },
    ] }));
    expect(html).toContain("It cannot use a cast picture, so a character is described in words and may look different from shot to shot.");
    expect(html).toContain("Pick a model that keeps a look");
    expect(html).toContain("is tight on this computer");
    expect(html).toContain("the film will have no music");
    expect(startButton(html)).not.toContain("disabled");
  });

  it("nothing installed: each stop has its fix and Start is off", () => {
    const html = setup(
      ready({ lines: [{ id: "pictures", level: "stop", code: "missing" }, { id: "clips", level: "stop", code: "missing" }], canStart: false }),
      { chatModels: [], loadedChatModel: null },
    );
    for (const text of ["No chat model is installed", "Open Chat Models", "No image model is installed", "Open Image Models", "No video model is installed", "Open Video Models"]) {
      expect(html).toContain(text);
    }
    expect(startButton(html)).toContain("disabled");
  });

  it("a chat model that is installed but not loaded can be loaded from the line; one without tools can be tried anyway", () => {
    expect(setup(ready(), { ...chat, loadedChatModel: null })).toContain("Load Qwen 9B");
    const html = setup(ready(), { ...chat, loadedSupportsTools: false });
    expect(html).toContain("is not known to use tools");
    expect(html).toContain("Try it anyway");
    expect(startButton(html)).toContain("disabled");
  });

  it("a size that does not fit stops Start and offers the size that does", () => {
    const html = setup(ready({ lines: [{ id: "clips", level: "stop", code: "wontfit", model: "Wan", fitsAt: "720p" }] }));
    expect(html).toContain("Wan cannot make 1080p clips on this computer.");
    expect(html).toContain("Use 720p (fits)");
    expect(html).toContain("Keep 1080p anyway");
    expect(startButton(html)).toContain("disabled");
  });

  it("an older project with no brief says the lead goes on from what is missing", () => {
    const old = { ...project, plan: { brief: "" } } as unknown as StoryboardProject;
    expect(setup(ready(), chat, old)).toContain("No brief is saved. The lead goes on from the film as it is");
  });
});

describe("the lead's state, worked out by the app", () => {
  it("covers each state", () => {
    expect(leadStatus(null, false).state).toBe("idle");
    expect(leadStatus(snapshot(), false).state).toBe("setup");
    // An older project with shots and no lead keeps the stage's own line until the lead is started.
    expect(leadStatus(snapshot(), true).state).toBe("idle");
    expect(leadStatus(snapshot({ run: run(), turn: { running: true, plans: [], partial: null } }), true)).toMatchObject({ state: "thinking", active: true });
    expect(leadStatus(snapshot({ run: run(), turn: { running: true, plans: [plan], partial: null } }), true)).toMatchObject({ state: "approval", planItems: 1 });
    const rendering = leadStatus(snapshot({
      run: run({ phase: "waiting_job" }), resting: true,
      job: { id: "j", label: "render", state: "running", progress: { phase: "clip 2 of 4", etaSeconds: 380 } } as never,
    }), true);
    expect(rendering).toMatchObject({ state: "rendering", resting: true, jobPhase: "clip 2 of 4", etaSeconds: 380 });
    const stopped = (stopCode: string) => leadStatus(snapshot({ run: run({ state: "stopped", stopCode, turnRunning: false }) }), true).state;
    expect(stopped("asked_owner")).toBe("question");
    expect(stopped("complete")).toBe("finished");
    expect(stopped("user_stopped")).toBe("paused");
    expect(stopped("needs_owner")).toBe("paused");
    expect(stopped("app_restart")).toBe("paused");
    expect(stopped("context_full")).toBe("blocked");
    expect(minutesLeft(380)).toBe(6);
    expect(minutesLeft(null)).toBeNull();
  });

  it("the poll is fast only while the lead works", () => {
    expect(leadIsBusy(null)).toBe(false);
    expect(leadIsBusy(snapshot())).toBe(false);
    expect(leadIsBusy(snapshot({ run: run() }))).toBe(true);
    expect(leadIsBusy(snapshot({ run: run({ state: "stopped" }) }))).toBe(false);
    expect(leadIsBusy(snapshot({ turn: { running: true, plans: [], partial: null } }))).toBe(true);
  });

  it("the thread: app steps are dividers, the owner's and the lead's words stay, the open question is marked", () => {
    const rows = leadRows(thread, true);
    expect(rows.map((row) => row.kind)).toEqual(["step", "lead", "owner", "lead"]);
    expect(rows[3]).toMatchObject({ question: true });
    expect(rows[1]).toMatchObject({ question: false });
    expect(lastLeadLine(thread)).toBe("Should the lake be at dawn or at dusk?");
    expect(lastLeadLine([])).toBeNull();
  });
});

describe("the one status line", () => {
  function line(snap: LeadSnapshot, onOverview = false) {
    return renderToStaticMarkup(
      <LeadStatusLine status={leadStatus(snap, true)} run={snap.run} busy={false} onOverview={onOverview}
        onStop={vi.fn()} onOpenLead={vi.fn()} onExport={vi.fn()} />,
    );
  }

  it("working: the sentence and Stop", () => {
    const html = line(snapshot({ run: run(), turn: { running: true, plans: [], partial: null } }));
    expect(html).toContain("<strong>Lead</strong>");
    expect(html).toContain("Working out the next step");
    expect(html).toContain(">Stop<");
  });

  it("rendering says the lead is resting, with the time left", () => {
    const html = line(snapshot({
      run: run({ phase: "gpu_swap" }), resting: true,
      job: { id: "j", label: "render", state: "running", progress: { phase: "clip 2 of 4", etaSeconds: 380 } } as never,
    }));
    expect(html).toContain("Making clip 2 of 4 · about 6 min left. The lead is resting.");
    expect(html).toContain(">Stop<");
  });

  it("an approval offers Review away from the Overview and Stop everywhere", () => {
    const waiting = snapshot({ run: run({ phase: "awaiting_approval" }), turn: { running: true, plans: [plan], partial: null } });
    expect(line(waiting)).toContain("Needs your OK to make 1 thing.");
    expect(line(waiting)).toContain(">Review<");
    expect(line(waiting, true)).not.toContain(">Review<");
    expect(line(waiting, true)).toContain(">Stop<");
  });

  it("a question, a pause and a finished film each have their one button and no Stop", () => {
    const stopped = (stopCode: string, over: Partial<KeepGoingRun> = {}) => line(snapshot({ run: run({ state: "stopped", stopCode, turnRunning: false, ...over }) }));
    expect(stopped("asked_owner")).toContain("Has a question for you.");
    expect(stopped("asked_owner")).toContain(">Answer<");
    expect(stopped("user_stopped")).toContain("Paused: you stopped it.");
    expect(stopped("user_stopped")).toContain(">Carry on<");
    expect(stopped("complete")).toContain("The film is finished.");
    expect(stopped("complete")).toContain(">Export<");
    for (const code of ["asked_owner", "user_stopped", "complete"]) expect(stopped(code)).not.toContain(">Stop<");
  });

  it("carrying on without asking shows the time left", () => {
    const html = line(snapshot({
      run: run({ grant: { mode: "auto", until: 9, secondsLeft: 5 * 3600 + 40 * 60 } }), turn: { running: true, plans: [], partial: null },
    }));
    expect(html).toContain("Carrying on without asking · 5 h 40 min left.");
  });
});

describe("the lead column", () => {
  it("a new project shows the setup, never a chat box", () => {
    const html = panel(snapshot());
    expect(html).toContain("Before we start");
    expect(html).toContain("Start the lead");
    expect(html).not.toContain("lead-panel__reply");
  });

  it("the shot list kept with the project shows without asking the planner again", () => {
    const kept = { ...project, proposal: { shots: [{ title: "The road", stillPrompt: "A salt road at dawn", motionPrompt: "walk", seconds: 4 }], note: "One road.", model: "Qwen 9B", seconds: 4, sawPictures: false } } as unknown as StoryboardProject;
    const html = panel(snapshot(), [], kept);
    expect(html).toContain("Here is a shot list for your brief.");
    expect(html).toContain("A salt road at dawn");
    expect(html).toContain("Use these 1 shots");
    expect(html).not.toContain("Before we start");
  });

  it("an older project with shots and no lead thread shows the setup too", () => {
    const old = { ...project, shots: [{ id: "s1" }], plan: { brief: "" } } as unknown as StoryboardProject;
    const html = panel(snapshot(), [], old);
    expect(html).toContain("Start the lead");
    expect(html).toContain("The lead goes on from the film as it is");
  });

  it("the thread folds the app's steps and the reading calls, and marks the open question", () => {
    const snap = snapshot({ messageCount: 4, run: run({ state: "stopped", stopCode: "asked_owner", turnRunning: false }) });
    const html = panel(snap, thread);
    expect(html).toContain("Carried on (1 of 20)");
    expect(html).not.toContain("automatic message 1 of 20");
    expect(html).toContain("2 steps · Details");
    expect(html).toContain("Make the fox red.");
    expect(html).toContain("The lead needs you");
    expect(html).toContain("Should the lake be at dawn or at dusk?");
    expect(html).toContain('placeholder="Answer the lead…"');
    expect(html).not.toContain("Reached maximum tool-use iterations");
  });

  it("a plan card in the running turn has the lead's three choices", () => {
    const snap = snapshot({ messageCount: 2, run: run({ phase: "awaiting_approval" }), turn: { running: true, plans: [plan], partial: null } });
    const html = panel(snap, thread.slice(0, 2));
    for (const label of ["Approve this step", "Approve and carry on without asking", "Decline"]) expect(html).toContain(label);
    expect(html).not.toContain("Edit by chat");
  });

  it("while a render runs with the lead resting, the reply box is off and says why", () => {
    const snap = snapshot({ messageCount: 2, run: run({ phase: "gpu_swap" }), resting: true, job: { id: "j", label: "render", state: "running" } as never });
    const html = panel(snap, thread.slice(0, 2));
    expect(html).toMatch(/<textarea[^>]*disabled/);
    expect(html).toContain("The lead is resting while this renders. It reads your message when it is back.");
  });

  it("paused: the reason and the approval choice again; after a restart it says nothing was lost", () => {
    const stopped = (stopCode: string) => panel(snapshot({ messageCount: 2, run: run({ state: "stopped", stopCode, turnRunning: false }) }), thread.slice(0, 2));
    const html = stopped("user_stopped");
    expect(html).toContain("The lead paused: you stopped it.");
    expect(html).toContain("Carry on, I approve each step");
    expect(html).toContain("Carry on without asking");
    expect(stopped("app_restart")).toContain("The app closed while the lead was working. Everything made so far is saved.");
    const full = stopped("context_full");
    expect(full).toContain("Start a fresh lead thread");
    expect(full).not.toContain("Carry on, I approve each step");
  });

  it("finished: the notes say which pictures were made without the cast picture, and what failed", () => {
    const snap = snapshot({
      messageCount: 2, run: run({ state: "stopped", stopCode: "complete", turnRunning: false }),
      notes: [{ code: "cast-words", shots: 3 }, { code: "tries", shot: 2, tries: 3 }, { code: "failed", shots: [4] }],
    });
    const html = panel(snap, thread.slice(0, 2));
    expect(html).toContain("3 pictures were made without the cast picture: the pictures model cannot use one.");
    expect(html).toContain("Shot 2 took 3 tries.");
    expect(html).toContain("Shot 4 failed and still needs a look.");
    expect(html).toContain('placeholder="Ask for a change…"');
  });
});

describe("the small lead card on Plan and the Board", () => {
  it("shows the status, the lead's last line and one box that sends to the same thread", () => {
    const snap = snapshot({ messageCount: 4, run: run({ state: "stopped", stopCode: "asked_owner", turnRunning: false }) });
    const html = renderToStaticMarkup(<AskLeadCard lead={lead(snap, thread)} status={leadStatus(snap, true)} onOpenLead={vi.fn()} />);
    expect(html).toContain("Project lead");
    expect(html).toContain("Has a question for you.");
    expect(html).toContain("Should the lake be at dawn or at dusk?");
    expect(html).toContain('placeholder="Ask the lead"');
    expect(html).toContain("Open the conversation");
    const quiet = snapshot({ messageCount: 2 });
    const idle = renderToStaticMarkup(<AskLeadCard lead={lead(quiet, thread.slice(0, 2))} status={leadStatus(quiet, true)} onOpenLead={vi.fn()} />);
    expect(idle).toContain("The lead is idle.");
    expect(idle).not.toMatch(/<input[^>]*disabled/);
  });

  it("is off until the lead has been started, with the way to Overview", () => {
    const html = renderToStaticMarkup(<AskLeadCard lead={lead(snapshot())} status={leadStatus(snapshot(), true)} onOpenLead={vi.fn()} />);
    expect(html).toMatch(/<button[^>]*class="lead-link"[^>]*>Start the lead on Overview first<\/button>/);
    expect(html).toMatch(/<input[^>]*disabled/);
    expect(html).toMatch(/<button type="submit"[^>]*disabled/);
    expect(html).not.toContain("Open the conversation");
    // Before the first read there is no lead to ask either.
    expect(renderToStaticMarkup(<AskLeadCard lead={lead(null)} status={leadStatus(null, true)} onOpenLead={vi.fn()} />)).toMatch(/<input[^>]*disabled/);
  });
});

describe("the word on a project's card", () => {
  it("the lead's word goes first", () => {
    expect(cardStatus({ exported: true, lead: "working" })).toBe("working");
    expect(cardStatus({ exported: false, lead: "needsYou" })).toBe("needsYou");
    expect(cardStatus({ lead: "paused" })).toBe("paused");
    expect(cardStatus({ exported: true })).toBe("exported");
    expect(cardStatus({})).toBe("byHand");
  });
});
