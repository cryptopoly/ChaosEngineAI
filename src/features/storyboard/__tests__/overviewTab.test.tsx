import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { StoryboardProject, StoryboardShot, StoryboardTimeline } from "../../../types";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import type { LeadSnapshot } from "../../../api/storyboardLead";
import { leadStatus } from "../lead/leadStatus";
import type { UseLeadResult } from "../lead/useLead";
import { sheetItems } from "../overviewLogic";
import { shotsFormatOutdates } from "../storyboardLogic";
import { OverviewTab } from "../OverviewTab";
import type { UseStoryboardResult } from "../useStoryboard";

function shot(id: string): StoryboardShot {
  return {
    id, order: 0, title: `Shot ${id}`, status: "idle", stillPrompt: "a street", motionPrompt: "", referenceImages: [],
    startFrom: "generate", endImage: null, seconds: 4, seed: null, locked: false, trimIn: 0, trimOut: null,
    speed: 1, takes: [], activeTake: null, transition: { type: "cut", seconds: 0 }, nativeSoundDb: 0, redo: false,
  };
}

const project = {
  id: "p1", name: "Film", revision: 3, shots: ["a", "b", "c", "d"].map(shot), audio: [], captions: [], batches: [],
  references: { characters: [], places: [], styles: [] },
  defaults: { exportPreset: "16:9", width: 1280, height: 720, fps: 24, imageModel: "slow", videoModel: null },
} as unknown as StoryboardProject;
const timeline = { shots: [], audio: [], total: 16, problems: [] } as unknown as StoryboardTimeline;

function render(p: StoryboardProject, snap: LeadSnapshot | null = null) {
  const story = { batch: null, batchProgress: null, busy: false, op: vi.fn(), startBatch: vi.fn(), cancelBatch: vi.fn() } as unknown as UseStoryboardResult;
  const deps = { imageGallery: [], videoGallery: [], imageModels: [], videoModels: [] };
  const ok = async () => true;
  const lead: UseLeadResult = { lead: snap, messages: [], busy: false, error: null, start: ok, stop: ok, send: ok, grant: ok, fresh: ok, clearError: () => undefined };
  return renderToStaticMarkup(
    <OverviewTab story={story} project={p} timeline={timeline} deps={deps} onTab={vi.fn()} onOpenShot={vi.fn()} lead={lead} leadStatus={leadStatus(snap, p.shots.length > 0)} byHand={false} onByHand={vi.fn()} leadWriting={false} onLeadWriting={vi.fn()} ready={null} pause={null} onUseSize={vi.fn()} onFormat={vi.fn()} onReload={vi.fn()} />,
  );
}

describe("Overview after the stage rail (audit change 1)", () => {
  it("leaves the next step to the stage rail: no next-step card and no checklist", () => {
    const html = render(project);
    expect(html).not.toContain("Next step");
    expect(html).not.toContain("overview-checklist");
    expect(html).not.toContain("Make 4 missing");
  });

  it("still shows the shots at a glance", () => {
    const html = render(project);
    expect(html).toContain("4 shots");
    expect(html.match(/contact-sheet__item /g)).toHaveLength(4);
  });

  it("D0230: a shot's picture opens large, a clip as a clip, and going to the shot is its own small action", () => {
    const take = (id: string, still: string | null, clip: string | null) => ({ id, still, clip, hashes: { still: "h1", clip: clip ? "h2" : null } });
    const shots = [
      { ...project.shots[0], takes: [take("t1", "a.png", "a.mp4")], activeTake: "t1" },
      { ...project.shots[1], takes: [take("t2", "b.png", null)], activeTake: "t2" },
      project.shots[2],
    ];
    const made = { ...project, shots } as unknown as StoryboardProject;
    const html = render(made);
    expect(html).toMatch(/<button type="button" class="open-large contact-sheet__item[^"]*" aria-label="Open shot 1 large"/);
    expect(html).toContain('aria-label="Open shot 2 large"');
    // A shot with nothing made has nothing to open, but can still be gone to.
    expect(html).not.toContain('aria-label="Open shot 3 large"');
    expect(html.match(/aria-label="Go to shot \d"/g)).toHaveLength(3);
    expect(sheetItems(made, (n) => `Shot ${n}`)).toEqual([
      { shotId: "a", takeId: "t1", hasStill: true, rel: "a.mp4", version: "h2", kind: "clip", label: "Shot 1" },
      { shotId: "b", takeId: "t2", hasStill: true, rel: "b.png", version: "h1", kind: "still", label: "Shot 2" },
    ]);
  });

  it("shows the take count under a shot that has variations, and none under a shot with one take", () => {
    const take = (id: string) => ({ id, still: `${id}.png`, clip: null, hashes: { still: id } });
    const shots = [
      { ...project.shots[0], takes: [take("t1"), take("t2"), take("t3")], activeTake: "t1" },
      { ...project.shots[1], takes: [take("t4")], activeTake: "t4" },
      project.shots[2],
    ];
    const html = render({ ...project, shots } as unknown as StoryboardProject);
    expect(html.match(/contact-sheet__takes/g)).toHaveLength(1);
    expect(html).toMatch(/<span class="muted-text contact-sheet__takes">3 takes<\/span>/);
  });

  it("D0230: Film setup has no size row; the size is one control, Film size", () => {
    const html = render(project);
    expect(html.match(/>Film size</g)).toHaveLength(1);
    expect(html).not.toContain(">Resolution<");
    for (const size of ["720p", "1080p", "4K"]) expect(html).toMatch(new RegExp(`role="radio"[^>]*>\\s*<span class="preset-pill-label">${size}<`));
    expect(html).not.toContain(">480p<");
    expect(html).not.toContain(">1440p<");
  });

  it("D0230: counts the shots a change of format puts out of date", () => {
    const take = (basis: string | null) => ({ id: "t", still: "a.png", clip: null, hashes: {}, basis });
    const shots = [
      { ...project.shots[0], takes: [take("b1")], activeTake: "t", status: "done" },
      { ...project.shots[1], takes: [take(null)], activeTake: "t", status: "done" },   // imported: never out of date
      { ...project.shots[2], takes: [take("b2")], activeTake: "t", status: "stale" },  // already out of date
      project.shots[3],
    ];
    expect(shotsFormatOutdates({ shots } as unknown as StoryboardProject)).toBe(1);
  });

  it("D0230: the lead column is on the left, the film and Film setup on the right", () => {
    const html = render(project);
    expect(html).toContain("overview-tab--lead");
    expect(html.indexOf("lead-panel")).toBeLessThan(html.indexOf("overview-tab__film"));
    expect(html).toContain("Film setup");
  });

  it("Film setup is open for a new film, and closed once the lead has started, shots or not", () => {
    const isOpen = (html: string) => /<details[^>]*id="disclosure-story-settings"[^>]*\sopen=""/.test(html);
    const empty = { ...project, shots: [] } as StoryboardProject;
    expect(isOpen(render(empty))).toBe(true);
    const working: LeadSnapshot = {
      projectId: "p1", sessionId: "lead-p1", messageCount: 1, messages: [], run: null,
      turn: { running: true, plans: [], partial: null }, resting: false, job: null, notes: [],
    };
    expect(isOpen(render(empty, working))).toBe(false);
    expect(render(empty, working)).toContain("Film setup");
  });

  it("shows no shot sheet for an empty project", () => {
    expect(render({ ...project, shots: [] } as StoryboardProject)).not.toContain("contact-sheet");
  });
});
