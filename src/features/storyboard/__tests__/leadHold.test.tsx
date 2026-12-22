import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { StoryboardEstimate } from "../../../api/storyboard";
import type { KeepGoingRun, StoryboardBatchRecord } from "../../../types";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import { holdReason, LeadHoldNote, LeadHoldProvider } from "../lead/LeadHold";
import { leadHold, runKeepsBatch } from "../lead/leadGate";
import type { LeadPause } from "../lead/leadPause";
import type { LeadStatus } from "../lead/leadStatus";
import { PlanModelBar } from "../PlanModelBar";
import { RunBar } from "../RunBar";

// D0230: while the lead works or has a render running, nothing else heavy starts in the project, and each button
// that would start it is off with the lead's own sentence as the reason.

const t = ((_key: string, options: Record<string, unknown>) =>
  String(options.defaultValue).replace(/\{(\w+)\}/g, (_m, name: string) => String(options[name] ?? ""))) as never;
const status = (state: LeadStatus["state"], extra: Partial<LeadStatus> = {}): LeadStatus => ({ state, resting: false, active: true, ...extra });
const MAKING = "Do the rest is making clip 2 of 4.";

describe("what the lead's state holds", () => {
  it("holds while it renders, works or waits for an OK, and not otherwise", () => {
    expect(holdReason(t, leadHold(status("rendering", { jobWhat: { step: "clips", n: 2, total: 4 }, resting: true })))).toBe(MAKING);
    expect(holdReason(t, leadHold(status("rendering")))).toBe("Do the rest has a render running.");
    expect(holdReason(t, leadHold(status("thinking")))).toBe("Do the rest is working.");
    expect(holdReason(t, leadHold(status("approval")))).toBe("Do the rest is waiting for your OK on Overview.");
    for (const state of ["idle", "setup", "paused", "blocked", "question", "finished"] as const) {
      expect(leadHold(status(state, { active: false }))).toBeNull();
    }
  });
});

describe("the paused batch of a stopped run (ST-24)", () => {
  const stopped = { stoppedAt: 1000 } as KeepGoingRun;
  const carryOn = { kind: "stopped", fix: "carryOn", details: null } as LeadPause;
  const batch = (over: Partial<StoryboardBatchRecord> = {}) => ({ id: "b1", state: "paused", createdAt: 900, ...over }) as StoryboardBatchRecord;
  const paused = status("paused", { active: false });

  it("is the card's when the run was making it: Carry on goes on with it", () => {
    expect(runKeepsBatch(paused, stopped, carryOn, batch())).toBe(true);
    expect(runKeepsBatch(paused, stopped, carryOn, batch({ createdAt: 1002 }))).toBe(true); // it was starting when Stop was pressed
    expect(runKeepsBatch({ ...paused, finishing: true }, stopped, carryOn, batch({ state: "running" }))).toBe(true);
  });

  it("is the owner's own when it started later, when no run stopped, or when the card offers something else", () => {
    expect(runKeepsBatch(paused, stopped, carryOn, batch({ createdAt: 1100 }))).toBe(false);
    expect(runKeepsBatch(paused, stopped, carryOn, batch({ resumedAt: 1100 }))).toBe(false);
    expect(runKeepsBatch(paused, stopped, carryOn, batch({ state: "running" }))).toBe(false);
    expect(runKeepsBatch(status("idle", { active: false }), null, null, batch())).toBe(false);
    expect(runKeepsBatch(status("finished", { active: false }), stopped, carryOn, batch())).toBe(false);
    expect(runKeepsBatch(paused, stopped, { ...carryOn, kind: "size", fix: "useSize" }, batch())).toBe(false);
    expect(runKeepsBatch(paused, stopped, carryOn, null)).toBe(false);
  });
});

describe("buttons that start heavy work while the lead holds the project", () => {
  const estimate: StoryboardEstimate = {
    what: "both", shots: 3, stills: 2, clips: 3, seconds: 190, peakGb: 12, totalGb: 48, diskMb: 40, basis: "estimated",
    missing: [], imageModel: "Img", videoModel: "Vid",
  };
  const bar = (hold: string | null) => renderToStaticMarkup(
    <LeadHoldProvider value={hold}>
      <LeadHoldNote />
      <RunBar missing={3} stills={1} stale={0} unlocked={3} estimate={estimate} batch={null} running={false} busy={false}
        finalShots={2} onFinalPass={vi.fn()} onMakeMissing={vi.fn()} onMakeAll={vi.fn()} onCancel={vi.fn()} />
    </LeadHoldProvider>,
  );

  it("the run bar's buttons are off with the reason, and the reason is text on the tab", () => {
    const held = bar(MAKING);
    expect(held).toContain('<p class="lead-hold-note" role="note">While Do the rest works, making, exporting and loading a chat model are off.');
    const buttons = held.match(/<button[^>]*>/g) ?? [];
    expect(buttons.length).toBeGreaterThan(1);
    for (const button of buttons) {
      expect(button).toContain('disabled=""');
      expect(button).toContain(`title="${MAKING}"`);
    }
    const free = bar(null);
    expect(free).not.toContain("lead-hold-note");
    expect(free).toMatch(/<button[^>]*class="primary-button"(?![^>]*disabled)[^>]*>/);
  });

  it("the chat model put down for a render is not reported as missing", () => {
    const model = (hold: string | null) => renderToStaticMarkup(
      <LeadHoldProvider value={hold}>
        <PlanModelBar chatModel={null} known choices={[{ key: "a", label: "Qwen3.8-27B" }]} loading={false} onLoad={vi.fn()} />
      </LeadHoldProvider>,
    );
    const held = model(MAKING);
    expect(held).not.toContain("No chat model is loaded.");
    expect(held).not.toContain("callout warning");
    expect(held).not.toContain(">Load<");
    expect(held).toContain("Do the rest is using the chat model. It is free again when the run is done.");
    expect(model(null)).toContain("No chat model is loaded.");
  });
});
