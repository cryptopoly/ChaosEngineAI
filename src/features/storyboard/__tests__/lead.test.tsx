/**
 * The lead's engine on the screen, as "Do the rest for me" uses it (design review B2): the run's state, its status
 * card under the step line (M6), why it paused in the owner's words with the one button that solves it, and the word
 * on a project's card.
 */
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { LeadNote, LeadReady, LeadSnapshot } from "../../../api/storyboardLead";
import chatWords from "../../../locales/en/chat.json";
import studioWords from "../../../locales/en/studio.json";
import type { KeepGoingRun, StoryboardProject, StudioPlan } from "../../../types";
import { leadPause } from "../lead/leadPause";
import { pauseShort } from "../lead/leadPauseText";
import { jobWhat, jobWhatText } from "../lead/jobWhat";
import { leadStatus, minutesLeft } from "../lead/leadStatus";
import { restControl } from "../flow/rest/restLogic";
import { LeadStatusLine } from "../lead/LeadStatusLine";
import { readDismissed, runLines, writeDismissed, writerPicksByStep } from "../lead/runNotes";
import { leadIsBusy, restKey } from "../lead/useLead";
import { cardStatus } from "../useStoryboardProjects";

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
    expect(rendering).toMatchObject({ state: "rendering", resting: true, jobWhat: { step: "clips", n: 2, total: 4 }, etaSeconds: 380 });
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
    // ST-4: read at the working pace until what Stop left in progress is ready.
    expect(leadIsBusy(snapshot({ run: run({ state: "stopped" }), finishing: true }))).toBe(true);
  });
});

describe("the run's status card", () => {
  function line(snap: LeadSnapshot, r: LeadReady | null = ready(), loaded = true, installed = 1, onDismiss?: () => void) {
    return renderToStaticMarkup(
      <LeadStatusLine status={leadStatus(snap, true)} run={snap.run} busy={false}
        pause={leadPause(snap.run, r, loaded, installed)} facts={{ size: "1080p" }}
        onStop={vi.fn()} onCarryOn={vi.fn()} onExport={vi.fn()} onUseSize={vi.fn()} onReload={vi.fn()} onGet={vi.fn()} onDismiss={onDismiss} />,
    );
  }
  const rest = (over: Partial<KeepGoingRun> = {}) => run({ job: "rest", ...over } as Partial<KeepGoingRun>);

  it("working: the sentence and Stop, named for Do the rest (an older version's run too)", () => {
    const html = line(snapshot({ run: rest(), turn: { running: true, plans: [], partial: null } }));
    expect(html).toContain("<strong>Do the rest</strong>");
    expect(html).toContain("Working out the next step");
    expect(html).toContain(">Stop<");
    expect(line(snapshot({ run: run(), turn: { running: true, plans: [], partial: null } }))).toContain("<strong>Do the rest</strong>");
  });

  it("rendering says the writer is resting, with the time left and how long it keeps going", () => {
    const html = line(snapshot({
      run: rest({ phase: "gpu_swap", grant: { mode: "auto", until: 9, secondsLeft: 5 * 3600 + 40 * 60 } }), resting: true,
      job: { id: "j", label: "render", state: "running", progress: { phase: "clip 2 of 4", etaSeconds: 380 } } as never,
    }));
    expect(html).toContain("Making clip 2 of 4 · about 6 min left. The writer is resting.");
    expect(html).toContain("Keeps going by itself · 5 h 40 min left.");
    expect(html).toContain(">Stop<");
  });

  it("a screen reader is told the sentence alone: the time left and the buttons are outside the live region", () => {
    const html = line(snapshot({
      run: rest({ phase: "gpu_swap", grant: { mode: "auto", secondsLeft: 7140 } } as Partial<KeepGoingRun>), resting: true,
      job: { id: "j", label: "render", state: "running", progress: { phase: "clip 2 of 4", etaSeconds: 380 } } as never,
    }));
    const live = html.match(/<p class="sr-only" role="status" aria-live="polite">(.*?)<\/p>/)?.[1] ?? "";
    expect(live).toBe("Do the rest · Making clip 2 of 4. The writer is resting.");
    expect(html.match(/aria-live/g)).toHaveLength(1);
  });

  it("a refused Carry on says why on the card and offers to load the writer (B1572)", () => {
    const snap = snapshot({ run: rest({ state: "stopped", stopCode: "approval_expired", turnRunning: false }) });
    const card = (error: string | null, writerLoaded: boolean) => renderToStaticMarkup(
      <LeadStatusLine status={leadStatus(snap, true)} run={snap.run} busy={false} pause={leadPause(snap.run, ready(), writerLoaded, 1)}
        facts={{ size: "720p" }} onStop={vi.fn()} onCarryOn={vi.fn()} onExport={vi.fn()} onUseSize={vi.fn()} onReload={vi.fn()}
        onGet={vi.fn()} error={error} writerLoaded={writerLoaded} />,
    );
    const refused = card("No chat model is loaded. Load one first: it is the writer.", false);
    expect(refused).toContain('role="alert"');
    expect(refused).toContain("No chat model is loaded.");
    expect(refused).toContain(">Load the chat model<");
    expect(refused).not.toContain(">Carry on<");
    expect(card(null, false)).toContain(">Carry on<");
    expect(card(null, true)).not.toContain("run-error");
  });

  it("a question, a pause and a finished run each have their one button, no Stop, and can be put away", () => {
    const stopped = (stopCode: string) => line(snapshot({ run: rest({ state: "stopped", stopCode, turnRunning: false }) }), ready(), true, 1, vi.fn());
    expect(stopped("asked_owner")).toContain("Has a question for you.");
    expect(stopped("asked_owner")).toContain(">Carry on<");
    expect(stopped("user_stopped")).toContain("Paused: you stopped it.");
    expect(stopped("user_stopped")).toContain(">Carry on<");
    expect(stopped("complete_rest")).toContain("Everything before Export is done.");
    expect(stopped("complete_rest")).toContain(">Export<");
    for (const code of ["asked_owner", "user_stopped", "complete_rest"]) {
      expect(stopped(code)).not.toContain(">Stop<");
      expect(stopped(code)).toContain('aria-label="Dismiss"');
    }
    expect(line(snapshot({ run: rest(), turn: { running: true, plans: [], partial: null } }), ready(), true, 1, vi.fn())).not.toContain('aria-label="Dismiss"');
  });

  it("after Stop it says what is still being finished, then that it is paused (ST-4)", () => {
    const stopped = { run: rest({ state: "stopped", stopCode: "user_stopped" }) };
    const html = line(snapshot({ ...stopped, finishing: true }));
    expect(html).toContain("Stopping. What is being made now is finished first; nothing starts after it.");
    expect(html).toContain(">Carry on<");
    expect(html).not.toContain(">Stop<");
    expect(line(snapshot(stopped))).toContain("Paused: you stopped it.");
  });

  it("a pause has the one button that solves it, and no words meant for the model on the card", () => {
    const stopped = (stopCode: string, stopDetail: string | null, r = ready(), loaded = true, installed = 1) =>
      line(snapshot({ run: rest({ state: "stopped", stopCode, stopDetail, turnRunning: false }) }), r, loaded, installed);
    const wontfit = ready({ lines: [{ id: "clips", level: "stop", code: "wontfit", model: "Wan", fitsAt: "720p" }] });
    const size = stopped("needs_owner", "storyboard_project edit: The film's size ... you may not change them", wontfit);
    expect(size).toContain("Paused: 1080p does not fit.");
    expect(size).toContain(">Use 720p<");
    expect(size).not.toContain("you may not");
    const reload = stopped("gpu_reload_failed", "RuntimeError: [metal] Command buffer execution failed", ready(), false);
    expect(reload).toContain("Paused: the chat model did not load again.");
    expect(reload).toContain(">Load the model again<");
    expect(reload).toMatch(/data-testid="run-details"[^>]*>RuntimeError: \[metal\]/);
    // No render unloaded it (design review B1): never "after the render".
    const notLoaded = stopped("model_unavailable", "no model", ready(), false, 2);
    expect(notLoaded).toContain("Paused: the chat model is not loaded.");
    expect(notLoaded).toContain(">Load the chat model<");
    const none = stopped("model_unavailable", "no model", ready(), false, 0);
    expect(none).toContain("Paused: no chat model is installed.");
    expect(none).toContain(">Get a chat model<");
    expect(none).not.toMatch(/again|render/);
    for (const code of ["cap_reached", "no_progress", "call_refused", "repeated_error"]) {
      expect(stopped(code, "x")).not.toMatch(/nudge|turns in a row|limit|\d+ of \d+/i);
    }
  });
});

describe("what stopped a run is on its card (ST-9)", () => {
  const card = (stopCode: string, stopDetail: string | null, step: string | null) => {
    const snap = snapshot({ run: run({ job: "rest", state: "stopped", stopCode, stopDetail, turnRunning: false } as Partial<KeepGoingRun>) });
    return renderToStaticMarkup(
      <LeadStatusLine status={leadStatus(snap, true)} run={snap.run} busy={false} pause={leadPause(snap.run, ready(), true, 1)} step={step}
        facts={{ size: "720p" }} onStop={vi.fn()} onCarryOn={vi.fn()} onExport={vi.fn()} onUseSize={vi.fn()} onReload={vi.fn()} onGet={vi.fn()} />,
    );
  };

  it("names the step and says what went wrong under the sentence", () => {
    const step = card("step_failed", "Some clips could not be made. Check them on the Clips step.", "Clips");
    expect(step).toContain("<strong>Do the rest</strong> · Clips · Paused: a step could not be done.");
    expect(step).toMatch(/data-testid="run-details"[^>]*>Some clips could not be made\. Check them on the Clips step\.</);
    expect(step).toContain('aria-live="polite">Do the rest · Clips · Paused: a step could not be done.</p>');
    expect(card("turn_failed", "The model ran out of memory", "Shots")).toContain(">The model ran out of memory<");
    expect(card("asked_owner", "Is the dragon red or green?", "Shots")).toContain(">Is the dragon red or green?<");
    expect(card("no_progress", null, "Shots")).toContain("Do the rest</strong> · Shots · Paused: the writer is stuck.");
  });

  it("says nothing more when there is nothing to say, or once the run is done", () => {
    expect(card("user_stopped", null, null)).not.toContain("run-details");
    expect(card("needs_owner", "storyboard_project edit: you may not change them", "Shots")).not.toContain("you may not");
    expect(card("complete_rest", null, "Clips")).toContain("<strong>Do the rest</strong> · Everything before Export is done.");
  });
});

describe("a pause whose cause is over (SF-20), and the film's length (SF-13)", () => {
  const card = (stopCode: string, step: string, states: Record<string, "done" | "skipped" | "todo">, current: string | null, over: object = {}) => {
    const steps = Object.entries(states).map(([id, state]) => ({ id, state }));
    const snap = snapshot({ run: run({ job: "rest", state: "stopped", stopCode, stopDetail: "Some clips could not be made.", step, turnRunning: false } as Partial<KeepGoingRun>), rest: { current, steps } as never, ...over });
    return renderToStaticMarkup(
      <LeadStatusLine status={leadStatus(snap, true)} run={snap.run} busy={false} pause={leadPause(snap.run, ready(), true, 1, snap.rest)}
        facts={{ size: "720p", seconds: 70, target: 16 }} onStop={vi.fn()} onCarryOn={vi.fn()} onExport={vi.fn()} onUseSize={vi.fn()} onReload={vi.fn()} onGet={vi.fn()} />,
    );
  };

  it("names no failure that was put right, and offers what is left", () => {
    const failed = card("step_failed", "clips", { clips: "todo", timeline: "todo" }, "clips");
    expect(failed).toContain("a step could not be done.");
    expect(failed).toContain("Some clips could not be made.");
    const solved = card("step_failed", "clips", { clips: "done", timeline: "todo" }, "timeline");
    expect(solved).toContain("Paused: what stopped it is done now. Carry on with the rest.");
    expect(solved).not.toContain("could not");
    expect(solved).toContain(">Carry on<");
    const all = card("step_failed", "clips", { clips: "done", timeline: "skipped" }, null);
    expect(all).toContain("Everything before Export is done.");
    expect(all).toContain(">Export<");
    expect(all).not.toContain("could not");
    expect(card("user_stopped", "clips", { clips: "done", timeline: "todo" }, "timeline")).toContain("Paused: you stopped it.");
    expect(card("user_stopped", "clips", { clips: "done", timeline: "done" }, null, { finishing: true })).not.toContain("Everything before");
  });

  it("names the two lengths when the writer did not get the shots to the film's", () => {
    expect(card("length_off", "shots", { shots: "todo" }, "shots")).toContain("Paused: the shots add up to 70 s, but the film is to be 16 s.");
    expect(card("length_off", "shots", { shots: "done", pictures: "todo" }, "pictures")).toContain("what stopped it is done now");
  });
});

it("no word on the Studio screens speaks of a lead at work: it is Do the rest, or the writer (ST-9)", () => {
  const found: string[] = [];
  const walk = (node: unknown, at: string) => {
    if (typeof node === "string") {
      if (/\b(the|project|fresh) leads?\b/i.test(node)) found.push(`${at}: ${node}`);
    } else if (node && typeof node === "object") {
      for (const [key, value] of Object.entries(node)) walk(value, at ? `${at}.${key}` : key);
    }
  };
  walk(studioWords, "");
  walk(chatWords.keepGoing, "chat");
  expect(found).toEqual([]);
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
    // Not loaded with no render behind it: load it, or get one when none is installed.
    expect(leadPause(stopped("model_unavailable"), ready(), false, 1)).toMatchObject({ kind: "notLoaded", fix: "reload" });
    expect(leadPause(stopped("model_unavailable"), ready(), false, 0)).toMatchObject({ kind: "noModel", fix: "get" });
    expect(leadPause(stopped("model_unavailable"), ready(), true, 1)).toMatchObject({ fix: "carryOn" });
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
      const text = pauseShort(t, pause, { size: "1080p" });
      expect(text).not.toMatch(/nudge|turns? in a row|limit|\d+ of \d+|refused/i);
      expect(text).not.toContain("undefined");
    }
    const size = leadPause(stopped("needs_owner"), ready({ lines: [{ id: "clips", level: "stop", code: "wontfit", model: "Wan", fitsAt: "720p" }] }), true)!;
    expect(pauseShort(t, size, { size: "2160p" })).toBe("Paused: 4K does not fit.");
  });
});

describe("what a run's render makes, in the step's words", () => {
  const tt = ((_key: string, options: Record<string, unknown> = {}) =>
    String(options.defaultValue).replace(/\{(\w+)\}/g, (_m, name: string) => String(options[name] ?? ""))) as never;
  const rest = { current: "style", steps: [] } as never;
  it("never shows a job's own label or phase (run 2 bug 5)", () => {
    const batch = { id: "j", kind: "storyboard", label: "storyboard b_83dd46f7", state: "running", progress: { phase: "rendering" } };
    const load = { id: "j", kind: "music", label: "make_music", state: "running", progress: { phase: "load" } } as never;
    const words = (job: unknown, over = {}) => jobWhatText(tt, jobWhat(snapshot({ job: job as never, run: run({ job: "rest" }), rest, ...over })));
    expect(words(batch)).toBe("the style picture");  // no step in the batch's progress: the run's own step
    expect(words(load)).toBe("the music");
    // The sound step with no music job (lines, ambience) is not called the music (real run 17 Dec).
    expect(words(null, { rest: { current: "timeline", steps: [] } })).toBe("the sound");
    expect(words({ ...batch, progress: { phase: "still 1 of 2", kind: "still", kindIndex: 1, kindTotal: 2 } })).toBe("picture 1 of 2");
    expect(words({ ...batch, progress: { phase: "clip 2 of 4" } })).toBe("clip 2 of 4");
    expect(words(batch, { run: run() })).toBeNull();  // the lead's own run: nothing to name, so "A render is running."
  });

  it("a rest run waiting with nothing being made is working out its next step, not making the sound (re-run 17 Dec)", () => {
    const waiting = { run: run({ job: "rest", phase: "waiting_job" } as never), resting: true };
    expect(leadStatus(snapshot({ ...waiting, rest: { current: "timeline", steps: [], making: false } as never }), true).state).toBe("thinking");
    expect(leadStatus(snapshot({ ...waiting, rest: { current: "timeline", steps: [], making: true } as never }), true)).toMatchObject({ state: "rendering", jobWhat: { step: "timeline" } });
    expect(leadStatus(snapshot({ ...waiting, rest: { current: "timeline", steps: [] } as never }), true).state).toBe("rendering"); // older backend
  });

  it("the project is reloaded when Do the rest's own steps move on, not only when the run ends (re-run 17 Dec)", () => {
    const at = (current: string, lines: number, making: boolean) =>
      restKey({ rest: { current, making, steps: [{ id: "timeline", state: "todo", lines }] } as never });
    expect(at("timeline", 8, true)).toBe(at("timeline", 8, true));
    expect(at("timeline", 0, true)).not.toBe(at("timeline", 8, true)); // the lines were spoken
    expect(at("timeline", 0, false)).not.toBe(at("timeline", 0, true)); // the ambience was made
    expect(restKey(null)).toBe("");
  });

  it("the header names the step being made (run 2 bug 10)", () => {
    const making = { id: "j", kind: "storyboard", label: "storyboard b_1", state: "running", progress: { phase: "still 1 of 2" } } as never;
    expect(restControl(snapshot({ run: run({ job: "rest" }), rest, job: making }))).toEqual({ kind: "running", step: "pictures" });
    expect(restControl(snapshot({ run: run({ job: "rest" }), rest }))).toEqual({ kind: "running", step: "style" });
  });
});

describe("the word on a project's card", () => {
  it("the run's word goes first", () => {
    expect(cardStatus({ exported: true, lead: "working" })).toBe("working");
    expect(cardStatus({ exported: false, lead: "needsYou" })).toBe("needsYou");
    expect(cardStatus({ lead: "paused" })).toBe("paused");
    // Run 2: during a run's pictures and clips the card says Making or Paused, as the step bar does.
    const making = { step: "pictures", state: "making", n: 1, total: 2 } as const;
    expect(cardStatus({ exported: false, lead: "working", render: making })).toBe("render");
    expect(cardStatus({ exported: false, lead: "paused", render: { ...making, step: "clips", state: "paused" } })).toBe("render");
    expect(cardStatus({ exported: false, lead: "needsYou", render: making })).toBe("needsYou");
    expect(cardStatus({ exported: true })).toBe("exported");
    expect(cardStatus({})).toBe("byHand");
  });
});

describe("a stopped run's notes in its card", () => {
  const project = {
    flow: { writerPicks: ["c1", "k1", "k2", "t1", "t2", "t3", "m1"] },
    references: {
      styles: [{ candidates: [{ id: "c1" }, { id: "c2" }] }],
      characters: [{ candidates: [{ id: "k1" }] }, { candidates: [{ id: "k2" }] }],
      places: [],
    },
    shots: [{ takes: [{ id: "t1", still: "media/a/t1/still.png", clip: null },
      { id: "t2", still: "media/a/t2/still.png", clip: "media/a/t2/clip.mp4" }, { id: "t3", still: null, clip: "media/b/t3/clip.mp4" }] }],
    audio: [{ id: "m1" }, { id: "m2" }],
  } as unknown as StoryboardProject;
  const names = { style: "Style", cast: "Cast", shots: "Shots", pictures: "Pictures", clips: "Clips", timeline: "Timeline" };

  it("counts the Writer's picks per step, in the steps' order", () => {
    expect(writerPicksByStep(project)).toEqual([
      { step: "style", n: 1 }, { step: "cast", n: 2 }, { step: "pictures", n: 2 }, { step: "clips", n: 2 }, { step: "timeline", n: 1 },
    ]);  // a take with its picture and its clip counts on both steps; a clip from words only on Clips
    expect(writerPicksByStep({ ...project, flow: { writerPicks: [] } } as unknown as StoryboardProject)).toEqual([]);
  });

  it("lists them with a link to each step, and the run's own notes, once the run has stopped", () => {
    const onStep = vi.fn();
    const finished = snapshot({ run: run({ state: "stopped", stopCode: "complete_rest", turnRunning: false }) });
    const html = renderToStaticMarkup(
      <LeadStatusLine status={leadStatus(finished, true)} run={finished.run} busy={false} pause={null} facts={{ size: "720p" }}
        onStop={vi.fn()} onCarryOn={vi.fn()} onExport={vi.fn()} onUseSize={vi.fn()} onReload={vi.fn()} onGet={vi.fn()}
        picks={writerPicksByStep(project)} stepNames={names} onStep={onStep}
        notes={[{ code: "cast-words", shots: 3, why: "model" }, { code: "cast-words", shots: 2, why: "not-made" }, { code: "tries", shot: 2, tries: 3 }, { code: "failed", shots: [4] }, { code: "no-music" }]} />,
    );
    // ST-17: the picks share one line, each a short link that says the rest in its tooltip; the notes are folded.
    const picks = html.slice(html.indexOf('data-testid="run-picks"'), html.indexOf("</p>", html.indexOf('data-testid="run-picks"')));
    expect(picks).toContain("Writer&#x27;s picks:");
    expect(picks).toContain('title="2 Writer&#x27;s picks on Cast">Cast (2)</button>');
    expect(picks).toContain(">Style (1)</button>");
    expect(html).toContain("<summary>5 notes</summary>");
    expect(html).toContain("3 pictures were made without the cast picture: the pictures model cannot use one.");
    // Run 2 bug 4: a picture made before the cast picture existed is not blamed on the pictures model.
    expect(html).toContain("2 pictures were made before the cast picture, so the cast went in as words only.");
    expect(html).toContain("Shot 2 took 3 tries.");
    expect(html).toContain("Shot 4 failed and still needs a look.");
    expect(html).toContain("Get a music model and its pack under Music and Audio &gt; Models.");
    // While the run works there is nothing to read yet.
    const working = snapshot({ run: run() });
    expect(renderToStaticMarkup(
      <LeadStatusLine status={leadStatus(working, true)} run={working.run} busy={false} pause={null} facts={{ size: "720p" }}
        onStop={vi.fn()} onCarryOn={vi.fn()} onExport={vi.fn()} onUseSize={vi.fn()} onReload={vi.fn()} onGet={vi.fn()}
        picks={writerPicksByStep(project)} stepNames={names} onStep={onStep} />,
    )).not.toContain("run-notes");
  });

  it("keeps the notes open when a shot failed, and folded otherwise (ST-17)", () => {
    const finished = snapshot({ run: run({ state: "stopped", stopCode: "complete_rest", turnRunning: false }) });
    const notes = (list: LeadNote[]) => renderToStaticMarkup(
      <LeadStatusLine status={leadStatus(finished, true)} run={finished.run} busy={false} pause={null} facts={{ size: "720p" }}
        onStop={vi.fn()} onCarryOn={vi.fn()} onExport={vi.fn()} onUseSize={vi.fn()} onReload={vi.fn()} onGet={vi.fn()} notes={list} />,
    ).match(/<details[^>]*>/)?.[0];
    expect(notes([{ code: "tries", shot: 2, tries: 3 }])).not.toContain("open");
    expect(notes([{ code: "tries", shot: 2, tries: 3 }, { code: "failed", shots: [4] }])).toContain("open");
  });

  it("has no Export button on the Export step, where it would do nothing (ST-16)", () => {
    const finished = snapshot({ run: run({ state: "stopped", stopCode: "complete_rest", turnRunning: false }) });
    const html = (onExport: (() => void) | null) => renderToStaticMarkup(
      <LeadStatusLine status={leadStatus(finished, true)} run={finished.run} busy={false} pause={null} facts={{ size: "720p" }}
        onStop={vi.fn()} onCarryOn={vi.fn()} onExport={onExport} onUseSize={vi.fn()} onReload={vi.fn()} onGet={vi.fn()} />,
    );
    expect(html(vi.fn())).toContain(">Export</button>");
    expect(html(null)).not.toContain(">Export</button>");
    expect(html(null)).toContain("Everything before Export is done.");
  });

  it("says how many clips are draft size, once finished (ST-18)", () => {
    const html = (state: "running" | "stopped", draftClips: number) => {
      const snap = snapshot({ run: run({ state, stopCode: state === "stopped" ? "complete_rest" : null, turnRunning: false }) });
      return renderToStaticMarkup(
        <LeadStatusLine status={leadStatus(snap, true)} run={snap.run} busy={false} pause={null} facts={{ size: "720p" }} draftClips={draftClips}
          onStop={vi.fn()} onCarryOn={vi.fn()} onExport={vi.fn()} onUseSize={vi.fn()} onReload={vi.fn()} onGet={vi.fn()} />,
      );
    };
    expect(html("stopped", 7)).toContain("7 clips are draft size. Export can make them again at full size.");
    expect(html("stopped", 1)).toContain("1 clip is draft size. Export can make it again at full size.");
    expect(html("stopped", 0)).not.toContain("draft size");
    expect(html("running", 7)).not.toContain("draft size");
  });

  it("counts as spoken only the lines that have their sound, once finished (ST-10)", () => {
    const line = (id: string, over = {}) => ({ id, text: "Hello.", speaker: null, clipId: null, voiceUsed: null, ...over });
    const film = {
      defaults: { voice: "v" }, references: { styles: [], characters: [], places: [] },
      audio: [{ id: "a1", status: "ok" }, { id: "a2", status: "missing" }],
      shots: [{ id: "s1", order: 0, takes: [], activeTake: null, referenceImages: [], startFrom: "generate", castOut: [],
        lines: [line("l1", { clipId: "a1", voiceUsed: "v" }), line("l2", { clipId: "a2", voiceUsed: "v" }), line("l3"), line("l4", { clipId: "a1", voiceUsed: "old" })] }],
    } as unknown as StoryboardProject;
    expect(runLines(film, false)).toEqual({ inClip: 0, voice: 4 }); // what the run will speak
    expect(runLines(film, true)).toEqual({ inClip: 0, voice: 2 });
  });

  it("remembers a put-away card per project, for that run", () => {
    const store = new Map<string, string>();
    vi.stubGlobal("window", { localStorage: { getItem: (k: string) => store.get(k) ?? null, setItem: (k: string, v: string) => void store.set(k, v) } });
    expect(readDismissed("p1")).toBeNull();
    writeDismissed("p1", "kg-1@5");
    expect(readDismissed("p1")).toBe("kg-1@5");
    expect(readDismissed("p2")).toBeNull();
    vi.unstubAllGlobals();
  });
});
