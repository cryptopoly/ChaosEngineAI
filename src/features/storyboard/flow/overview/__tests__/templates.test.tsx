import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import type { StoryboardShotTemplates } from "../../../../../api/storyboardPlan";
import type { StoryboardProject } from "../../../../../types";
import type { UseStoryboardResult } from "../../../useStoryboard";
import { beatsText, templateChoices, templateSummary } from "../templateLogic";
import { TemplateRow } from "../TemplateRow";

const trailer: StoryboardShotTemplates = {
  chosen: "auto", suggested: "trailer", used: "trailer", song: false,
  templates: [{ id: "trailer", shots: 3, seconds: 9, beats: ["hook", "world"] }],
  slots: [
    { beat: "hook", size: "wide", who: "", speech: false, peak: false, seconds: 3 },
    { beat: "world", size: "wide", who: "", speech: false, peak: false, seconds: 3.5 },
    { beat: "world", size: "medium", who: "A", speech: false, peak: false, seconds: 2.5 },
  ],
};

describe("shot list templates (B1492)", () => {
  it("names what Automatic picks, then None and each template", () => {
    expect(templateChoices("trailer").map((c) => [c.id, c.label])).toEqual([
      ["auto", "Automatic: {name}"], ["none", "None, free"], ["trailer", "Trailer"], ["dialogue", "Dialogue scene"],
      ["music-video", "Music video"],
    ]);
    expect(templateChoices("none")[0].label).toBe("Automatic");
  });

  it("says how many shots and the parts in order, each once in a row", () => {
    const summary = templateSummary(trailer);
    expect([summary.kind, summary.count, summary.beats]).toEqual(["trailer", 3, ["hook", "world"]]);
    expect(beatsText(summary.beats, (_b, english) => english)).toBe("hook, the world");
    expect(templateSummary({ ...trailer, used: "none", slots: [] }).kind).toBe("free");
    expect(templateSummary({ ...trailer, used: "music-video", song: true }).kind).toBe("musicVideoSong");
  });
});

describe("TemplateRow", () => {
  it("shows every choice with the owner's pick pressed", () => {
    const story = { op: vi.fn(), busy: false } as unknown as UseStoryboardResult;
    const project = { id: "p1", revision: 2, plan: { brief: "A trailer", filmSeconds: 30, template: "dialogue" } } as unknown as StoryboardProject;
    const html = renderToStaticMarkup(<TemplateRow story={story} project={project} />);
    expect(html).toContain("Shot list");
    for (const label of ["Automatic", "None, free", "Trailer", "Dialogue scene", "Music video"]) expect(html).toContain(label);
    expect(html).toMatch(/aria-pressed="true"[^>]*>Dialogue scene</);
  });
});
