import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { StoryboardProject } from "../../../types";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import { ProjectCard } from "../ProjectCard";
import { StartFilmCard } from "../StartFilmCard";
import { cardStatus, type ProjectCardData } from "../useStoryboardProjects";

function card(props: Partial<Parameters<typeof StartFilmCard>[0]> = {}): string {
  return renderToStaticMarkup(<StartFilmCard onStart={() => undefined} onByHand={() => undefined} {...props} />);
}

describe("the start card (D0230)", () => {
  it("asks one question, with the brief box named by it and Start off until there is a brief", () => {
    const html = card();
    expect(html).toContain(">What film do you want to make?<");
    expect(html).toMatch(/<textarea[^>]*aria-labelledby="start-film-title"/);
    expect(html).toMatch(/<textarea[^>]*maxLength="4000"/);
    expect(html).toContain("A one-minute trailer for a puppet fantasy film.");
    expect(html).toContain("Opens the film&#x27;s Overview with your words as its brief. Nothing renders until you ask.");
    expect(html).toMatch(/<button type="button" class="primary-button start-film__start" disabled=""[^>]*>Start</);
    expect(html.match(/primary-button/g)).toHaveLength(1);
  });

  it("shows what was read from the words, and says why Start is off", () => {
    const read = card({ initialBrief: "A square 4K advert for a small bakery, about two minutes" });
    expect(read).toContain("Read from your words:");
    expect(read).toContain("<strong>1:1 · 4K · about 2 min</strong>");
    expect(read).toContain("named A small bakery");
    expect(read).not.toContain("start-film-why");
    const plain = card({ initialBrief: "Rain on a tin roof at night, 45 seconds" });
    expect(plain).toContain("<strong>16:9 · 720p · about 45 s</strong>");
    expect(card({ initialBrief: "A tea shop advert" })).toContain("16:9 · 720p · no length said");
    const short = card({ initialBrief: "Tea shop" });
    expect(short).toMatch(/<button[^>]*disabled=""[^>]*aria-describedby="start-film-why"[^>]*>Start</);
    expect(short).toContain('id="start-film-why">Write a few more words to start.</p>');
    // Chinese and Japanese briefs have no spaces.
    expect(card({ initialBrief: "雨夜里的一家小茶馆" })).not.toContain("start-film-why");
    expect(card({ initialBrief: "預告片" })).toContain("start-film-why");
    // An empty box says nothing yet; a stopped engine does.
    expect(card()).not.toContain("start-film-why");
    expect(card({ offline: true })).toContain("Start is off until the app&#x27;s engine answers.");
  });

  it("offers the three by-hand ways in after Start, in order", () => {
    const html = card();
    const order = ["Start<", "Or start by hand:", ">Blank or template<", ">Music video<", ">Edit my own files<"].map((text) => html.indexOf(text));
    expect(order.every((at) => at > 0)).toBe(true);
    expect([...order].sort((a, b) => a - b)).toEqual(order);
  });

  it("says where a missing chat model is handled, only when none is installed", () => {
    const line = "No chat model is installed yet. You can still start: the next screen shows what to download.";
    expect(card()).not.toContain(line);
    expect(card({ chatModelInstalled: false })).toContain(line);
  });

  it("shows why a start failed, with the details closed", () => {
    const html = card({ error: "text must not contain control characters" });
    expect(html).toContain('role="alert"');
    expect(html).toContain("The project could not be started.");
    expect(html).toContain("text must not contain control characters");
    expect(card()).not.toContain('role="alert"');
  });
});

describe("the status word on a project card (D0230)", () => {
  const project = {
    id: "p1", name: "Harbour", revision: 1, createdAt: 0,
    defaults: { exportPreset: "16:9", resolution: "720p", width: 1280, height: 720, fps: 24 },
    references: { characters: [], places: [] },
    shots: [], audio: [], captions: [], batches: [], undoStack: [], redoStack: [],
  } as unknown as StoryboardProject;
  const data: ProjectCardData = { id: "p1", name: "Harbour", project, timeline: null, error: null, recency: 0, createdAt: 0, seconds: 0 };
  const render = (extra: Partial<ProjectCardData>) =>
    renderToStaticMarkup(
      <ProjectCard card={{ ...data, ...extra }} now={0} onOpen={() => undefined} onExport={() => undefined} onRename={() => undefined} onDelete={() => undefined} />,
    );

  it("reads Exported once the film is exported, else In progress", () => {
    expect(cardStatus({ exported: true })).toBe("exported");
    expect(cardStatus({ exported: false })).toBe("byHand");
    expect(cardStatus({})).toBe("byHand");
    expect(render({ exported: true })).toContain('<span class="project-card__status">Exported</span>');
    expect(render({})).toContain('<span class="project-card__status">In progress</span>');
    // A film started from a brief, with nothing made yet, is not "by hand".
    const briefed = { ...project, plan: { brief: "A tea shop advert" } } as unknown as StoryboardProject;
    expect(render({ project: briefed })).toContain('<span class="project-card__status">Ready to start</span>');
    expect(cardStatus({ project: { ...briefed, shots: [{ id: "s1" }] } as unknown as StoryboardProject })).toBe("byHand");
    // The run's word goes first: Do the rest at work, a question, a stop (design review B2).
    expect(render({ exported: true, lead: "working" })).toContain('<span class="project-card__status">Doing the rest</span>');
    expect(render({ lead: "needsYou" })).toContain('<span class="project-card__status">Needs you</span>');
    expect(render({ lead: "paused" })).toContain('<span class="project-card__status">Stopped</span>');
  });
});
