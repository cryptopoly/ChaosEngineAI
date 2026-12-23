import { describe, expect, it, vi } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));
const REASON = "FLUX.1 Dev is downloaded, but it cannot run yet.";
vi.mock("../../useProjectEstimate", () => ({ useProjectEstimate: () => ({ missing: [REASON], waiting: {} }) }));

import type { StoryboardGuide, StoryboardGuideAction, StoryboardProject } from "../../../../types";
import type { ProjectTabId } from "../../projectRoute";
import type { RailStage } from "../stageLogic";
import { StagePanel } from "../StagePanel";

const pictured = { takes: [{ id: "t1", still: "media/a/t1/still.png", clip: null }], activeTake: "t1" };
/** A film with one failed shot: a clip can only be made again for one that has its picture. */
const film = (id: "pictures" | "clips") => ({
  id: "p1", revision: 1, defaults: {},
  shots: [{ id: "a", status: "failed", startFrom: "generate", stillPrompt: "a harbour", takes: [], locked: false, ...(id === "clips" ? pictured : {}) }],
}) as unknown as StoryboardProject;

function line(id: "pictures" | "clips", action: StoryboardGuideAction, currentTab: ProjectTabId): string {
  const shown = { stage: { id, status: "needs-attention", message: "1 did not render.", action }, look: "attention" } as unknown as RailStage;
  const guide = { stages: [shown.stage], readiness: { stops: [] }, failures: [{ shotId: "a", kind: id === "clips" ? "clip" : "still" }] } as unknown as StoryboardGuide;
  const story = { busy: false, batch: null, startBatch: vi.fn(), resumeBatch: vi.fn() };
  return renderToStaticMarkup(<StagePanel shown={shown} guide={guide} project={film(id)} story={story} onTab={vi.fn()} currentTab={currentTab} />);
}

describe("why nothing can be made", () => {
  it("is said once on the step: by its own card, after a failed Make too", () => {
    for (const [id, action] of [["pictures", "make-pictures"], ["pictures", "retry-failed"], ["clips", "make-clips"], ["clips", "retry-failed"]] as const) {
      expect(line(id, action, id), `${id} ${action}`).not.toContain('role="note"');
      expect(line(id, action, "overview"), `${id} ${action}, from another step`).toContain(`role="note">${REASON}`);
    }
  });
});
