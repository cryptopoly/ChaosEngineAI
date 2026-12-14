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
import { stageButtonHidden } from "../lead/byHand";
import { leadBefore, leadStarted } from "../lead/leadGate";
import { leadPause } from "../lead/leadPause";
import { pauseFull, pauseShort } from "../lead/leadPauseText";
import { LeadPanel } from "../lead/LeadPanel";
import { canStart, leadRow, readyRows, MIN_CONTEXT_TOKENS } from "../lead/leadReady";
import { LeadSetup } from "../lead/LeadSetup";
import { lastLeadLine, leadRows, leadStatus, minutesLeft } from "../lead/leadStatus";
import { LeadStatusLine } from "../lead/LeadStatusLine";
import { rememberPick } from "../lead/LeadWork";
import { afterSend, leadIsBusy, type UseLeadResult } from "../lead/useLead";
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

const answer = { role: "user", text: "At dawn, please." } as ChatMessage;

function lead(snap: LeadSnapshot | null, messages: ChatMessage[] = [], over: Partial<UseLeadResult> = {}): UseLeadResult {
  const ok = async () => true;
  return { lead: snap, messages, busy: false, error: null, start: ok, stop: ok, send: ok, grant: ok, fresh: ok, clearError: () => undefined, ...over };
}

const story = { busy: false, op: vi.fn(async () => true), reload: vi.fn() } as unknown as UseStoryboardResult;

function panel(snap: LeadSnapshot | null, messages: ChatMessage[] = [], p = project, r: LeadReady | null = ready(), writing = false) {
  const l = lead(snap, messages);
  return renderToStaticMarkup(
    <LeadPanel project={p} story={story} lead={l} status={leadStatus(snap, p.shots.length > 0)} ready={r} chat={chat} byHand={false} onByHand={vi.fn()}
      writing={writing} onWriting={vi.fn()}
      pause={leadPause(snap?.run ?? null, r, true)} onUseSize={vi.fn()} onReload={vi.fn()} />,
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

  function setup(r: LeadReady | null, c: PlanChatDeps = chat, p = project, work: "auto" | "manual" | null = "manual") {
    return renderToStaticMarkup(
      <LeadSetup project={p} ready={r} chat={c} busy={false} again={false} onStart={vi.fn()} onByHand={vi.fn()}
        work={work} hours={2} onWork={vi.fn()} onHours={vi.fn()}
        onOpenAppTab={vi.fn()} onUseSize={vi.fn()} onUseImageModel={vi.fn()} onUseVideoModel={vi.fn()} onSaveBrief={vi.fn(async () => true)} />,
    );
  }

  describe("the chat model recommended to lead the film", () => {
    const qwen4 = {
      job: "film-lead" as const, pick: "best" as const, id: "ggml-org/Qwen4-35B-A3B-GGUF", name: "Qwen4 35B A3B",
      reason: "It led a whole test film by itself here, from the brief to the finished film.", thin: false, tight: false,
      installed: false, sizeGb: 32.9, gated: false, seconds: null, licence: null,
    };

    it("with no chat model installed: the pick with its reason and one button to get it, with its size", () => {
      const html = setup(ready({ leadRecommended: qwen4 }), { ...chat, chatModels: [], loadedChatModel: null });
      const row = html.slice(html.indexOf('data-row="lead"'), html.indexOf('data-row="pictures"'));
      expect(row).toContain("Recommended: Qwen4 35B A3B. It led a whole test film by itself here");
      expect(row).toContain("Get Qwen4 35B A3B (32.9 GB)");
      expect(row).not.toContain("Open Chat Models");
    });

    it("with a loaded model not known to use tools: Load the pick when it is installed, and Try it anyway kept as a quiet second", () => {
      const models = [...(chat.chatModels ?? []), { key: "k-qwen4", label: "Qwen4", repo: "ggml-org/Qwen4-35B-A3B-GGUF" }];
      const html = setup(ready({ leadRecommended: { ...qwen4, installed: true } }), { ...chat, chatModels: models, loadedSupportsTools: false });
      const row = html.slice(html.indexOf('data-row="lead"'), html.indexOf('data-row="pictures"'));
      expect(row).toMatch(/<button[^>]*class="secondary-button"[^>]*>Load Qwen4 35B A3B<\/button><button[^>]*class="lead-link"[^>]*>Try it anyway<\/button>/);
    });

    it("says nothing more when the lead is fine or the catalogue has no pick", () => {
      expect(setup(ready({ leadRecommended: qwen4 }))).not.toContain("led a whole test film");
      expect(setup(ready(), { ...chat, chatModels: [], loadedChatModel: null })).toContain("Open Chat Models");
    });
  });

  it("asks how the lead should work only once nothing blocks Start, and says a short memory in plain words", () => {
    const blocked = setup(ready(), { ...chat, loadedChatModel: null }, project, null);
    expect(blocked).not.toContain("How should the lead work?");
    expect(blocked).toContain("Start is off until the lines marked above are fixed.");
    expect(setup(ready(), chat, project, null)).toContain("How should the lead work?");
    const short = setup(ready(), { ...chat, loadedContextTokens: 8192 });
    expect(short).toContain("This chat model can keep only a short conversation in mind. A long film may need the lead to start afresh part way.");
    expect(short).not.toMatch(/tokens|fresh thread/);
  });

  describe("the recommended model on a line that falls short", () => {
    const pick = (over: Record<string, unknown> = {}) => ({
      job: "pictures-look" as const, pick: "best" as const, id: "klein", name: "Klein", reason: "Keeps a character's look from up to 4 pictures.",
      thin: true, tight: false, installed: true, sizeGb: 8.1, gated: false, seconds: 30, licence: null, ...over,
    });
    const row = (html: string, id: string) => new RegExp(`<li[^>]*data-row="${id}".*?</li>`, "s").exec(html)?.[0] ?? "";

    it("pictures from words only: says so, names the model that keeps a look, one button to switch", () => {
      const html = row(setup(ready({ lines: [{ id: "pictures", level: "warn", code: "words-only", model: "Iris", modelId: "iris", recommended: pick() }], lookModels: [{ id: "klein", name: "Klein" }] })), "pictures");
      expect(html).toContain("may look different from shot to shot");
      expect(html).toContain("Recommended: Klein. Keeps a character&#x27;s look from up to 4 pictures.");
      expect(html.match(/<button/g)).toHaveLength(1);
      expect(html).toContain(">Switch to Klein</button>");
      expect(html).not.toContain("<select");
    });

    it("offers to get it, with the size, when it is not installed", () => {
      const html = row(setup(ready({ lines: [{ id: "pictures", level: "warn", code: "words-only", model: "Iris", modelId: "iris", recommended: pick({ installed: false }) }] })), "pictures");
      expect(html.match(/<button/g)).toHaveLength(1);
      expect(html).toContain(">Get Klein (8.1 GB)</button>");
      expect(html).not.toContain("Switch to");
    });

    it("says nothing more when the film already uses it, or the line is fine", () => {
      const same = row(setup(ready({ lines: [{ id: "pictures", level: "ok", code: "keeps-look", model: "Klein", modelId: "klein", recommended: pick() }] })), "pictures");
      expect(same).not.toContain("Recommended:");
      expect(same).not.toContain("<button");
      const other = row(setup(ready({ lines: [{ id: "pictures", level: "ok", code: "keeps-look", model: "Base", modelId: "base", recommended: pick() }] })), "pictures");
      expect(other).not.toContain("Recommended:");
    });

    it("clips from words only: says so and switches to the model that starts from a picture", () => {
      const ltx = pick({ job: "clip-from-picture", id: "ltx", name: "LTX", reason: "Starts from a picture." });
      const html = row(setup(ready({ lines: [{ id: "clips", level: "warn", code: "safe", model: "Wan", modelId: "wan", wordsOnly: true, recommended: ltx }] })), "clips");
      expect(html).toContain("Clips: Wan makes clips from words only, so a clip cannot start from its shot&#x27;s picture.");
      expect(html).toContain("Recommended: LTX. Starts from a picture.");
      expect(html).toContain(">Switch to LTX</button>");
      // A size that does not fit keeps its own fix: the size comes first.
      const big = row(setup(ready({ lines: [{ id: "clips", level: "stop", code: "wontfit", model: "Wan", modelId: "wan", wordsOnly: true, fitsAt: "720p", recommended: ltx }] })), "clips");
      expect(big).toContain("Use 720p (fits)");
      expect(big).not.toContain("Switch to LTX");
    });

    it("no model at all: the recommended one is named with its licence and a button to get it", () => {
      const html = setup(ready({ lines: [
        { id: "pictures", level: "stop", code: "missing", recommended: pick({ installed: false, licence: { name: "Research licence", commercial: "no" } }) },
        { id: "music", level: "warn", code: "missing", recommended: pick({ job: "instrumental", id: "ace", name: "ACE", installed: false, sizeGb: 10, reason: "Makes music without vocals too." }) },
      ] }));
      expect(row(html, "pictures")).toContain("Recommended: Klein. Keeps a character&#x27;s look from up to 4 pictures. Research licence: no commercial use.");
      expect(row(html, "pictures")).toContain(">Get Klein (8.1 GB)</button>");
      expect(row(html, "pictures")).not.toContain("Open Image Models");
      expect(row(html, "music")).toContain("No music model is ready on this computer, so the film will have no music.");
      expect(row(html, "music")).toContain("Recommended: ACE. Makes music without vocals too.");
      expect(row(html, "music")).toContain(">Get ACE (10 GB)</button>");
    });
  });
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

  it("asks how the lead should work, with nothing chosen at first and Start off until one is", () => {
    const html = setup(ready(), chat, project, null);
    expect(html).toContain("How should the lead work?");
    expect(html).toContain("Keep going by itself");
    expect(html).toContain("It makes the film without asking before each step, for up to 2 hours. You can stop it at any time.");
    expect(html).toContain("Ask me first");
    expect(html).toContain("It shows you each step and waits for your OK before anything renders.");
    expect(html).not.toMatch(/<input type="radio"[^>]*checked/);
    expect(startButton(html)).toContain("disabled");
    expect(html).toContain('id="lead-start-why" class="muted-text lead-setup__why">Choose how the lead should work.</p>');
    // The question sits directly above Start.
    expect(html.indexOf("How should the lead work?")).toBeGreaterThan(html.indexOf("Before we start"));
    expect(html.indexOf("How should the lead work?")).toBeLessThan(html.indexOf("lead-setup__actions"));
    // No suggestion when everything fits side by side, or when it is not known.
    expect(html).not.toContain("Suggested on this computer");
    expect(setup(ready({ stepsAside: false }), chat, project, null)).not.toContain("Suggested on this computer");
    // The chat model steps aside for each render: the first choice is suggested, still not chosen.
    const aside = setup(ready({ stepsAside: true }), chat, project, null);
    expect(aside).toMatch(/Keep going by itself<\/strong><span class="badge lead-work__suggested">Suggested on this computer<\/span>/);
    expect(aside).toContain("The chat model is unloaded for each render and loaded again after it, so waiting for your OK each time adds up.");
    expect(aside).not.toMatch(/<input type="radio"[^>]*checked/);
    // Once chosen, Start is on and the reason goes.
    const auto = setup(ready(), chat, project, "auto");
    expect(auto.match(/<input type="radio"[^>]*checked=""/g)).toHaveLength(1);
    expect(startButton(auto)).not.toContain("disabled");
    expect(auto).not.toContain("lead-start-why");
    // A line to fix is said before the choice.
    const stopped = setup(ready({ lines: [{ id: "pictures", level: "stop", code: "missing" }], canStart: false }), chat, project, null);
    expect(stopped).toContain("Start is off until the lines marked above are fixed.");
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

  it("an older project with no brief has a box to write one, and says what the lead does without it", () => {
    const old = { ...project, plan: { brief: "" } } as unknown as StoryboardProject;
    const html = setup(ready(), chat, old);
    expect(html).toContain("Tell the lead what this film is");
    expect(html).toMatch(/<textarea[^>]*class="text-area"/);
    expect(html).toContain("Save the brief");
    expect(html).toContain("Without a brief the lead goes on from the film as it is");
    // A saved brief shows as text with a way to edit it.
    const saved = setup(ready());
    expect(saved).toContain("Edit the brief");
    expect(saved).not.toContain("<textarea");
  });

  it("when Start is off the reason is text on the screen, tied to the button", () => {
    const off = setup(ready({ lines: [{ id: "clips", level: "stop", code: "missing" }] }));
    expect(off).toMatch(/<button[^>]*disabled=""[^>]*aria-describedby="lead-start-why"[^>]*>Start the lead/);
    expect(off).toMatch(/<p id="lead-start-why"[^>]*>Start is off until the lines marked above are fixed\.<\/p>/);
    expect(setup(null)).toContain("Start is off while the models are checked.");
    expect(setup(ready())).not.toContain("lead-start-why");
  });

  it("uses plain words about the fit and the app's own select style", () => {
    const html = setup(ready({ lines: [{ id: "pictures", level: "warn", code: "words-only", model: "Flux" }] }));
    expect(html).not.toContain("gives back");
    expect(html).toContain("say what this computer can make");
    expect(html).toMatch(/<select class="text-input"/);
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
    expect(leadIsBusy(snapshot({ kept: [answer] }))).toBe(true);
  });

  it("an answer kept while the model is away: the question is answered, the render is what goes on", () => {
    const asked = { run: run({ state: "stopped", stopCode: "asked_owner", turnRunning: false }), resting: true };
    expect(leadStatus(snapshot(asked), true).state).toBe("question");
    expect(leadStatus(snapshot({ ...asked, kept: [answer] }), true)).toMatchObject({ state: "rendering", resting: true, active: false });
  });

  it("only what was sent leaves the box", () => {
    expect(afterSend("Make it night.", "Make it night.")).toBe("");
    expect(afterSend("Make it night. And add rain", "Make it night.")).toBe("And add rain");
    expect(afterSend("Something else", "Make it night.")).toBe("Something else");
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
  function line(snap: LeadSnapshot, onOverview = false, r: LeadReady | null = ready(), loaded = true, before: "writing" | "shots" | "setup" | null = null) {
    return renderToStaticMarkup(
      <LeadStatusLine status={leadStatus(snap, true)} run={snap.run} busy={false} onOverview={onOverview} before={before}
        pause={leadPause(snap.run, r, loaded)} facts={{ size: "1080p" }}
        onStop={vi.fn()} onOpenLead={vi.fn()} onExport={vi.fn()} onUseSize={vi.fn()} onReload={vi.fn()} />,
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

  it("before the lead has a run it says what the lead is at: writing the shots, offering them, waiting for the setup", () => {
    const fresh = snapshot();
    const writing = line(fresh, true, ready(), true, "writing");
    expect(writing).toContain("<strong>Lead</strong>");
    expect(writing).toContain("Writing the shots…");
    expect(writing).not.toContain("<button");
    const offered = line(fresh, false, ready(), true, "shots");
    expect(offered).toContain("Has a shot list for you to check.");
    expect(offered).toContain(">Review<");
    // On Overview the list and its buttons are in the lead column.
    expect(line(fresh, true, ready(), true, "shots")).not.toContain("<button");
    const setup = line(fresh, true, ready(), true, "setup");
    expect(setup).toContain("Waiting for you to check the setup.");
    expect(setup).not.toContain("<button");
  });

  it("a screen reader is told the sentence alone: the time left and the buttons are outside the live region", () => {
    const auto = run({ phase: "gpu_swap", grant: { mode: "auto", secondsLeft: 7140 } } as Partial<KeepGoingRun>);
    const html = line(snapshot({
      run: auto, resting: true,
      job: { id: "j", label: "render", state: "running", progress: { phase: "clip 2 of 4", etaSeconds: 380 } } as never,
    }));
    // What is on the screen is unchanged.
    expect(html).toContain("Making clip 2 of 4 · about 6 min left. The lead is resting.");
    expect(html).toContain("Keeps going by itself · 1 h 59 min left.");
    const live = html.match(/<p class="sr-only" role="status" aria-live="polite">(.*?)<\/p>/)?.[1] ?? "";
    expect(live).toBe("Lead · Making clip 2 of 4. The lead is resting.");
    expect(html.match(/aria-live/g)).toHaveLength(1);
    expect(html.match(/role="status"/g)).toHaveLength(1);
    // A pause is said as it reads.
    const paused = line(snapshot({ run: run({ state: "stopped", stopCode: "user_stopped", turnRunning: false }) }));
    expect(paused).toContain('<p class="sr-only" role="status" aria-live="polite">Lead · Paused: you stopped it.</p>');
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

  it("a pause has the one button that solves it, and no raw error on the line", () => {
    const stopped = (stopCode: string, stopDetail: string | null, r = ready(), loaded = true) =>
      line(snapshot({ run: run({ state: "stopped", stopCode, stopDetail, turnRunning: false }) }), false, r, loaded);
    const wontfit = ready({ lines: [{ id: "clips", level: "stop", code: "wontfit", model: "Wan", fitsAt: "720p" }] });
    const size = stopped("needs_owner", "storyboard_project edit: The film's size ... you may not change them", wontfit);
    expect(size).toContain("Paused: 1080p does not fit.");
    expect(size).toContain(">Use 720p<");
    expect(size).not.toContain("you may not");
    const reload = stopped("gpu_reload_failed", "RuntimeError: [metal] Command buffer execution failed", ready(), false);
    expect(reload).toContain("Paused: the chat model did not load again.");
    expect(reload).toContain(">Load the model again<");
    expect(reload).not.toContain("RuntimeError");
    expect(stopped("cap_reached", null)).toContain("Paused: it has worked for a long while.");
    expect(stopped("cap_reached", null)).toContain(">Carry on<");
    for (const code of ["cap_reached", "no_progress", "call_refused", "repeated_error"]) {
      expect(stopped(code, "x")).not.toMatch(/nudge|turns in a row|limit|\d+ of \d+/i);
    }
  });

  it("keeping going by itself shows the time left, off Overview: there the panel's header says it", () => {
    const going = snapshot({
      run: run({ grant: { mode: "auto", until: 9, secondsLeft: 5 * 3600 + 40 * 60 } }), turn: { running: true, plans: [], partial: null },
    });
    expect(line(going)).toContain("Keeps going by itself · 5 h 40 min left.");
    expect(line(going, true)).not.toContain("5 h 40 min left");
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

  it("the shot list being written shows in the column from the shell's word, so a look at another tab does not lose it", () => {
    const html = panel(snapshot(), [], project, ready(), true);
    expect(html).toContain("Writing the shots…");
    expect(html).not.toContain("Before we start");
  });

  it("the shot list screen does not ask again how the lead works: it says the answer, with Change", () => {
    const kept = { ...project, id: "p-asked", proposal: { shots: [{ title: "The road", stillPrompt: "A salt road at dawn", motionPrompt: "walk", seconds: 4 }], note: "", model: "Qwen 9B", seconds: 4, sawPictures: false } } as unknown as StoryboardProject;
    // Nothing chosen yet (the list was written before a reload): the question is asked here.
    expect(panel(snapshot({ projectId: "p-asked" }), [], kept)).toContain("How should the lead work?");
    // Chosen on the setup screen a moment ago: one line says it.
    rememberPick("p-asked", { mode: "manual", hours: 2 });
    const html = panel(snapshot({ projectId: "p-asked" }), [], kept);
    rememberPick("p-asked", null);
    expect(html).toContain("Use these 1 shots");
    expect(html).not.toContain("How should the lead work?");
    expect(html).toMatch(/<span data-work="manual">Asks you first<\/span> · <button type="button" class="lead-link">Change<\/button>/);
  });

  it("an older project with shots and no lead thread shows the setup too", () => {
    const old = { ...project, shots: [{ id: "s1" }], plan: { brief: "" } } as unknown as StoryboardProject;
    const html = panel(snapshot(), [], old);
    expect(html).toContain("Start the lead");
    expect(html).toContain("the lead goes on from the film as it is");
  });

  it("the thread folds the app's steps and the reading calls, and marks the open question", () => {
    const snap = snapshot({ messageCount: 4, run: run({ state: "stopped", stopCode: "asked_owner", turnRunning: false }) });
    const html = panel(snap, thread);
    // The app's own steps are words for the model: no divider, no count, no text.
    expect(html).not.toContain("Carried on");
    expect(html).not.toContain("1 of 20");
    expect(html).not.toContain("automatic message");
    expect(html).not.toContain("The owner pressed Start");
    expect(html).toContain("2 steps · Details");
    expect(html).toContain("Make the fox red.");
    expect(html).toContain("The lead needs you");
    expect(html).toContain("Should the lake be at dawn or at dusk?");
    expect(html).toContain('placeholder="Answer the lead…"');
    expect(html).not.toContain("Reached maximum tool-use iterations");
  });

  it("the reply being written has no chat role label: the column is the lead's, and its finished replies have none", () => {
    const snap = snapshot({ messageCount: 2, run: run(), turn: { running: true, plans: [], partial: { text: "Looking at the four shots", reasoning: "", toolCalls: [] } } });
    const html = panel(snap, thread.slice(0, 2));
    expect(html).toContain("Looking at the four shots");
    expect(html).not.toContain(">Agent<");
    // Nothing written yet: the waiting sentence, still without the label.
    const waiting = panel(snapshot({ messageCount: 2, run: run(), turn: { running: true, plans: [], partial: null } }), thread.slice(0, 2));
    expect(waiting).toContain("This reply is still being made.");
    expect(waiting).not.toContain(">Agent<");
  });

  it("a plan card in the running turn has the lead's three choices", () => {
    const snap = snapshot({ messageCount: 2, run: run({ phase: "awaiting_approval" }), turn: { running: true, plans: [plan], partial: null } });
    const html = panel(snap, thread.slice(0, 2));
    for (const label of ["Approve this step", "Approve and carry on without asking", "Decline"]) expect(html).toContain(label);
    expect(html).not.toContain("Edit by chat");
  });

  it("the Ask the lead card takes a message while the lead rests: it is kept and delivered later", () => {
    const snap = snapshot({ messageCount: 2, run: run({ phase: "gpu_swap" }), resting: true, job: { id: "j", label: "render", state: "running" } as never });
    const html = renderToStaticMarkup(
      <AskLeadCard lead={lead(snap, thread.slice(0, 2))} status={leadStatus(snap, true)} pause={null} facts={{ size: "1080p" }} onOpenLead={vi.fn()} />,
    );
    expect(html).toMatch(/<input id="lead-card-ask"(?![^>]*disabled)[^>]*placeholder="The lead reads this when its render is done"/);
  });

  it("while a render runs with the lead resting, a message can be written and the kept ones show", () => {
    const snap = snapshot({ messageCount: 2, run: run({ phase: "gpu_swap" }), resting: true, job: { id: "j", label: "render", state: "running" } as never, kept: [answer] });
    const html = panel(snap, thread.slice(0, 2));
    expect(html).not.toMatch(/<textarea[^>]*disabled/);
    expect(html).toContain("At dawn, please.");
    expect(html).toContain("The lead is resting while this renders. It reads your message when it is back.");
  });

  it("says in the header how the lead works, with Change, and Carry on keeps the choice", () => {
    const asking = panel(snapshot({ messageCount: 2, run: run({ grant: { mode: "manual", until: null, secondsLeft: null } }), turn: { running: true, plans: [], partial: null } }), thread.slice(0, 2));
    expect(asking).toMatch(/<span data-work="manual">Asks you first<\/span> · <button type="button" class="lead-link">Change<\/button>/);
    const going = panel(snapshot({ messageCount: 2, run: run({ grant: { mode: "auto", until: 1, secondsLeft: 6000 } }), turn: { running: true, plans: [], partial: null } }), thread.slice(0, 2));
    expect(going).toContain('<span data-work="auto">Keeps going by itself, 1 h 40 min left</span>');
    const minutes = panel(snapshot({ messageCount: 2, run: run({ grant: { mode: "auto", until: 1, secondsLeft: 1500 } }), turn: { running: true, plans: [], partial: null } }), thread.slice(0, 2));
    expect(minutes).toContain("Keeps going by itself, 25 min left");
    // The time is up: the lead asks first again.
    const over = panel(snapshot({ messageCount: 2, run: run({ grant: { mode: "auto", until: 1, secondsLeft: 0 } }), turn: { running: true, plans: [], partial: null } }), thread.slice(0, 2));
    expect(over).toContain(">Asks you first<");
    // Paused: one Carry on, which keeps how the run worked and says which. A stopped run has no grant any more
    // (it ends with the run), so the way it worked comes with it as `lastGrant`.
    const paused = (lastGrant: KeepGoingRun["lastGrant"], stopCode = "user_stopped") =>
      panel(snapshot({ messageCount: 2, run: run({ state: "stopped", stopCode, turnRunning: false, grant: null, lastGrant }) }), thread.slice(0, 2));
    const auto = paused({ mode: "auto", hours: 3 });
    expect(auto).toContain('<small class="lead-panel__carry-note" data-work="auto">It keeps going by itself, for up to 3 hours. Change is at the top.</small>');
    expect(auto).toContain('<span data-work="auto">Keeps going by itself</span>');
    // The time ran out: Carry on gives the same hours again.
    expect(paused({ mode: "auto", hours: 1 }, "approval_expired")).toContain("It keeps going by itself, for up to 1 hour. Change is at the top.");
    const manual = paused({ mode: "manual", hours: null });
    expect(manual).toContain('data-work="manual">It asks you first, as before. Change is at the top.</small>');
    expect(manual).not.toContain("Carry on without asking");
    expect(manual).not.toContain("How should the lead work?");
    // The setup, where the choice is asked, has no such line.
    expect(panel(null, [])).not.toContain("lead-work-line");
  });

  it("paused with no word of how the lead worked (the app was closed since): Carry on asks first", () => {
    const html = panel(snapshot({ messageCount: 2, run: run({ state: "stopped", stopCode: "app_restart", turnRunning: false, grant: null, lastGrant: null }) }), thread.slice(0, 2));
    expect(html).toContain("The app closed while the lead was working.");
    // The question is in the box, nothing is picked, and Carry on waits for the answer.
    expect(html).toMatch(/lead-panel__paused[\s\S]*How should the lead work\?[\s\S]*<button[^>]*class="primary-button"[^>]*disabled=""[^>]*>Carry on<\/button>/);
    expect(html).not.toMatch(/<input type="radio"[^>]*checked=""/);
    expect(html).not.toContain("as before");
    expect(html).not.toContain("lead-work-line");
  });

  it("paused: one plain sentence and Carry on first", () => {
    const stopped = (stopCode: string, stopDetail: string | null = null, r: LeadReady | null = ready()) =>
      panel(snapshot({ messageCount: 2, run: run({ state: "stopped", stopCode, stopDetail, turnRunning: false }) }), thread.slice(0, 2), project, r);
    const html = stopped("user_stopped");
    expect(html).toContain("You stopped the lead. Everything made so far is saved.");
    expect(html).toMatch(/<button[^>]*class="primary-button"[^>]*>Carry on<\/button>/);
    // The status line is the live region: the box is not one, so the pause is read out once.
    expect(html).not.toMatch(/class="lead-panel__paused"[^>]*role="status"/);
    expect(stopped("app_restart")).toContain("The app closed while the lead was working. Everything made so far is saved.");
    const full = stopped("context_full", "7,900 of 8,192 tokens");
    expect(full).toContain("This conversation is full.");
    expect(full).toMatch(/<button[^>]*class="primary-button"[^>]*>Start a fresh lead thread<\/button>/);
    expect(full).not.toContain(">Carry on<");
  });

  it("a size that does not fit offers the size that does, before anything else", () => {
    const wontfit = ready({ lines: [{ id: "clips", level: "stop", code: "wontfit", model: "Wan", fitsAt: "720p" }] });
    const snap = snapshot({ messageCount: 2, run: run({ state: "stopped", stopCode: "needs_owner", stopDetail: "storyboard_project edit: you may not change them", turnRunning: false }) });
    const html = panel(snap, thread.slice(0, 2), project, wontfit);
    expect(html).toContain("Wan cannot make 1080p clips on this computer, so the lead stopped.");
    expect(html).toMatch(/<button[^>]*class="primary-button"[^>]*>Use 720p<\/button>/);
    expect(html).not.toContain(">Carry on<");
    expect(html).not.toContain("you may not");
  });

  it("a failed reload offers the load, with the raw error only under Details", () => {
    const raw = "RuntimeError: [metal] Command buffer execution failed: Insufficient Memory";
    const snap = snapshot({ messageCount: 2, run: run({ state: "stopped", stopCode: "gpu_reload_failed", stopDetail: raw, turnRunning: false }) });
    const html = renderToStaticMarkup(
      <LeadPanel project={project} story={story} lead={lead(snap, thread.slice(0, 2))} status={leadStatus(snap, false)} ready={ready()} chat={chat}
        byHand={false} onByHand={vi.fn()} writing={false} onWriting={vi.fn()} pause={leadPause(snap.run, ready(), false)} onUseSize={vi.fn()} onReload={vi.fn()} />,
    );
    expect(html).toContain("The chat model could not be loaded again after the render.");
    expect(html).toMatch(/<button[^>]*class="primary-button"[^>]*>Load the model again<\/button>/);
    expect(html.split(raw).length - 1).toBe(1);
    expect(html).toMatch(/<details class="lead-panel__details"><summary>Details<\/summary><pre>RuntimeError/);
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
    const html = renderToStaticMarkup(<AskLeadCard lead={lead(snap, thread)} status={leadStatus(snap, true)} pause={null} facts={{ size: "1080p" }} onOpenLead={vi.fn()} />);
    expect(html).toContain("Project lead");
    expect(html).toContain("Has a question for you.");
    expect(html).toContain("Should the lake be at dawn or at dusk?");
    expect(html).toContain('placeholder="Ask the lead"');
    expect(html).toContain("Open the conversation");
    const quiet = snapshot({ messageCount: 2 });
    const idle = renderToStaticMarkup(<AskLeadCard lead={lead(quiet, thread.slice(0, 2))} status={leadStatus(quiet, true)} pause={null} facts={{ size: "1080p" }} onOpenLead={vi.fn()} />);
    expect(idle).toContain("The lead is idle.");
    expect(idle).not.toMatch(/<input[^>]*disabled/);
  });

  it("is off until the lead has been started, with the way to Overview", () => {
    const html = renderToStaticMarkup(<AskLeadCard lead={lead(snapshot())} status={leadStatus(snapshot(), true)} pause={null} facts={{ size: "1080p" }} onOpenLead={vi.fn()} />);
    expect(html).toMatch(/<button[^>]*class="lead-link"[^>]*>Start the lead on Overview first<\/button>/);
    expect(html).toMatch(/<input[^>]*disabled/);
    expect(html).toMatch(/<button type="submit"[^>]*disabled/);
    expect(html).not.toContain("Open the conversation");
    // Before the first read there is no lead to ask either.
    expect(renderToStaticMarkup(<AskLeadCard lead={lead(null)} status={leadStatus(null, true)} pause={null} facts={{ size: "1080p" }} onOpenLead={vi.fn()} />)).toMatch(/<input[^>]*disabled/);
  });
});

describe("why the lead is paused, in the owner's words", () => {
  const t = ((_key: string, options: Record<string, unknown>) =>
    String(options.defaultValue).replace(/\{(\w+)\}/g, (_m, name: string) => String(options[name] ?? ""))) as never;
  const stopped = (stopCode: string, stopDetail: string | null = null) => run({ state: "stopped", stopCode, stopDetail, turnRunning: false });

  it("each stop has its kind and the button that solves it", () => {
    const kinds = (code: string) => leadPause(stopped(code), ready(), true);
    expect(leadPause(run(), ready(), true)).toBeNull();
    expect(leadPause(null, ready(), true)).toBeNull();
    expect(kinds("user_stopped")).toMatchObject({ kind: "stopped", fix: "carryOn" });
    expect(kinds("user_message")).toMatchObject({ kind: "message", fix: "carryOn" });
    expect(kinds("app_restart")).toMatchObject({ kind: "restart", fix: "carryOn" });
    expect(kinds("approval_expired")).toMatchObject({ kind: "time", fix: "carryOn" });
    expect(kinds("plan_declined")).toMatchObject({ kind: "declined" });
    expect(kinds("cap_reached")).toMatchObject({ kind: "long" });
    expect(kinds("no_progress")).toMatchObject({ kind: "stuck" });
    expect(kinds("needs_owner")).toMatchObject({ kind: "owner", fix: "carryOn" });
    expect(kinds("context_full")).toMatchObject({ kind: "full", fix: "fresh" });
    expect(kinds("job_stalled")).toMatchObject({ kind: "stalled" });
    expect(kinds("something_new")).toMatchObject({ kind: "other", fix: "carryOn" });
    expect(leadPause(stopped("gpu_reload_failed"), ready(), false)).toMatchObject({ kind: "reload", fix: "reload" });
    expect(leadPause(stopped("gpu_reload_failed"), ready(), true)).toMatchObject({ kind: "reload", fix: "carryOn" });
  });

  it("a size that does not fit wins over the run's own reason, but not over a stop the owner chose", () => {
    const wontfit = ready({ lines: [{ id: "clips", level: "stop", code: "wontfit", model: "Wan", fitsAt: "720p" }] });
    for (const code of ["needs_owner", "call_refused", "no_progress", "repeated_error", "cap_reached"]) {
      expect(leadPause(stopped(code), wontfit, true)).toMatchObject({ kind: "size", fix: "useSize", fitsAt: "720p", model: "Wan" });
    }
    expect(leadPause(stopped("user_stopped"), wontfit, true)).toMatchObject({ kind: "stopped", fix: "carryOn" });
  });

  it("words for the model are never the detail; a raw error is", () => {
    expect(leadPause(stopped("call_refused", "storyboard_project edit: you may not change them"), ready(), true)?.details).toBeNull();
    expect(leadPause(stopped("needs_owner", "the film's size"), ready(), true)?.details).toBeNull();
    expect(leadPause(stopped("turn_failed", "RuntimeError: boom"), ready(), true)?.details).toBe("RuntimeError: boom");
  });

  it("no sentence speaks of nudges, turns, limits or counts", () => {
    const all = ["user_stopped", "user_message", "app_restart", "approval_expired", "plan_declined", "plan_unanswered", "cap_reached",
      "no_progress", "call_refused", "calls_unreadable", "repeated_error", "needs_owner", "job_stalled", "turn_failed", "context_full",
      "gpu_reload_failed", "something_new"];
    for (const code of all) {
      const pause = leadPause(stopped(code, "the same call was refused 3 turns in a row"), ready(), false)!;
      const text = `${pauseShort(t, pause, { size: "1080p" })} ${pauseFull(t, pause, { size: "1080p", minutes: 20 })}`;
      expect(text).not.toMatch(/nudge|turns? in a row|limit|\d+ of \d+|refused/i);
      expect(text).not.toContain("undefined");
    }
    const size = leadPause(stopped("needs_owner"), ready({ lines: [{ id: "clips", level: "stop", code: "wontfit", model: "Wan", fitsAt: "720p" }] }), true)!;
    expect(pauseFull(t, size, { size: "2160p" })).toBe("Wan cannot make 4K clips on this computer, so the lead stopped.");
  });
});

describe("the one bright button on Overview before the lead starts", () => {
  it("the stage line has no button on Overview until the lead starts or the owner works by hand", () => {
    expect(stageButtonHidden({ onOverview: true, leadStarted: false, byHand: false })).toBe(true);
    expect(stageButtonHidden({ onOverview: true, leadStarted: false, byHand: false, paused: true })).toBe(false); // Resume stays
    expect(stageButtonHidden({ onOverview: true, leadStarted: false, byHand: true })).toBe(false);
    expect(stageButtonHidden({ onOverview: true, leadStarted: true, byHand: false })).toBe(false);
    expect(stageButtonHidden({ onOverview: false, leadStarted: false, byHand: false })).toBe(false);
  });

  it("before the lead has a run, the line under the tabs is the lead's while the lead is the one acting", () => {
    const setup = leadStatus(snapshot(), false);
    const idle = leadStatus(snapshot(), true);
    const base = { status: setup, started: false, byHand: false, writing: false, proposal: false, onOverview: true };
    // A new film on Overview: the lead waits for the setup to be checked. On another tab the stage speaks.
    expect(leadBefore(base)).toBe("setup");
    expect(leadBefore({ ...base, onOverview: false })).toBeNull();
    // A film with shots and no lead yet keeps the stage's sentence.
    expect(leadBefore({ ...base, status: idle })).toBeNull();
    // The shot list, written and then offered, on every tab.
    expect(leadBefore({ ...base, writing: true, onOverview: false })).toBe("writing");
    expect(leadBefore({ ...base, proposal: true, onOverview: false })).toBe("shots");
    expect(leadBefore({ ...base, status: idle, proposal: true })).toBe("shots");
    // By hand the stage speaks to the owner, unless the lead was started and is writing the shots.
    expect(leadBefore({ ...base, byHand: true })).toBeNull();
    expect(leadBefore({ ...base, byHand: true, proposal: true })).toBeNull();
    expect(leadBefore({ ...base, byHand: true, writing: true })).toBe("writing");
    // Once the lead has a run, its own states say it.
    expect(leadBefore({ ...base, started: true, proposal: true })).toBeNull();
  });

  it("a lead has started once it has a thread, a run or a turn", () => {
    expect(leadStarted(null)).toBe(false);
    expect(leadStarted(snapshot())).toBe(false);
    expect(leadStarted(snapshot({ messageCount: 1 }))).toBe(true);
    expect(leadStarted(snapshot({ run: run({ state: "stopped" }) }))).toBe(true);
    expect(leadStarted(snapshot({ turn: { running: true, plans: [], partial: null } }))).toBe(true);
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
