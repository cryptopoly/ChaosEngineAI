import { beforeEach, describe, expect, it, vi } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));
const REASON = "FLUX.1 Dev is downloaded, but it cannot run yet.";
const priced = vi.hoisted(() => ({ missing: [] as string[] }));
vi.mock("../../useProjectEstimate", () => ({ useProjectEstimate: () => ({ missing: priced.missing, waiting: {} }) }));

import type { LipSyncGap, StoryboardGuide, StoryboardGuideAction, StoryboardProject } from "../../../../types";
import { LipSyncGapContext } from "../../LipSyncGap";
import type { ProjectTabId } from "../../projectRoute";
import type { RailStage } from "../stageLogic";
import { StagePanel } from "../StagePanel";

const pictured = { takes: [{ id: "t1", still: "media/a/t1/still.png", clip: null }], activeTake: "t1" };
/** A film with one failed shot: a clip can only be made again for one that has its picture. */
const film = (id: "pictures" | "clips") => ({
  id: "p1", revision: 1, defaults: {},
  shots: [{ id: "a", status: "failed", startFrom: "generate", stillPrompt: "a harbour", takes: [], locked: false, ...(id === "clips" ? pictured : {}) }],
}) as unknown as StoryboardProject;

function line(id: "pictures" | "clips", action: StoryboardGuideAction, currentTab: ProjectTabId, gap?: Partial<LipSyncGap>, project = film(id)): string {
  const shown = { stage: { id, status: "needs-attention", message: "1 did not render.", action }, look: "attention" } as unknown as RailStage;
  const guide = { stages: [shown.stage], readiness: { stops: [] }, failures: [{ shotId: "a", kind: id === "clips" ? "clip" : "still" }] } as unknown as StoryboardGuide;
  const story = { busy: false, batch: null, startBatch: vi.fn(), resumeBatch: vi.fn() };
  const panel = <StagePanel shown={shown} guide={guide} project={project} story={story} onTab={vi.fn()} currentTab={currentTab} />;
  return renderToStaticMarkup(gap ? (
    <LipSyncGapContext.Provider value={{ gap: { shotIds: ["a"], model: "Vid Plain", chosen: false, pick: null, ...gap }, op: vi.fn(async () => true) }}>{panel}</LipSyncGapContext.Provider>
  ) : panel);
}

beforeEach(() => { priced.missing = [REASON]; });

describe("why nothing can be made", () => {
  it("is said once on the step: by its own card, after a failed Make too", () => {
    for (const [id, action] of [["pictures", "make-pictures"], ["pictures", "retry-failed"], ["clips", "make-clips"], ["clips", "retry-failed"]] as const) {
      expect(line(id, action, id), `${id} ${action}`).not.toContain('role="note"');
      expect(line(id, action, "overview"), `${id} ${action}, from another step`).toContain(`role="note">${REASON}`);
    }
  });

  it("is the vocal the clips model cannot follow, when a button's run is only of such shots (SF-01)", () => {
    priced.missing = [];
    const button = (html: string) => /<button[^>]*stage-rail__button"[^>]*>/.exec(html)?.[0] ?? "";
    const other = { ...film("clips").shots[0], id: "b", status: "failed" };
    const two = { ...film("clips"), shots: [...film("clips").shots, other] } as StoryboardProject;
    for (const tab of ["clips", "overview"] as const) {
      const html = line("clips", "retry-failed", tab, {});
      expect(button(html), tab).toContain("disabled");
      expect(button(html), tab).toContain("a vocal to lip-sync, and Vid Plain cannot do that.");
      expect(html, tab).not.toContain("There are no shots to make yet.");
      // Clips says it on its own card, with the ways on.
      expect(html.includes("Film without lip sync"), tab).toBe(tab === "overview");
      expect(button(line("clips", "retry-failed", tab, {}, two)), tab).not.toContain("disabled");  // the other shot is made
    }
    priced.missing = [REASON];  // no model can lip-sync here and none can make a plain clip either: both are said
    const both = line("clips", "retry-failed", "overview", {});
    expect(both).toContain("Vid Plain cannot do that.");
    expect(both).toContain(REASON);
    expect(line("clips", "retry-failed", "overview", { pick: { id: "x", name: "Vid Sings", installed: true } as never })).not.toContain(REASON);
  });
});
