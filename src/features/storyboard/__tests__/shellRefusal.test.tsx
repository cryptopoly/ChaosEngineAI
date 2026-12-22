/** A start the backend refused for its model (Make on any step): the shell says it in the app's language. */
import { renderToStaticMarkup } from "react-dom/server";
import { expect, it, vi } from "vitest";
import { MFLUX_MISSING } from "../../../components/models/__tests__/fixtures";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));
const held = vi.hoisted(() => ({ error: "" }));
vi.mock("../useStoryboard", () => ({
  useStoryboard: () => ({
    project: { id: "p1", name: "Film", revision: 1, defaults: { imageModel: null, videoModel: null }, undoStack: [], redoStack: [], shots: [],
      references: { characters: [], places: [], styles: [] } },
    timeline: { total: 0 }, guide: null, error: held.error, notFound: false, busy: false, batch: null, notice: null,
  }),
}));
vi.mock("../lead/useLeadReady", () => ({
  useLeadReady: () => ({ lines: [{ id: "pictures", level: "stop", code: "engine-missing", waiting: { id: "org/klein", name: "Klein", engineMissing: MFLUX_MISSING } }] }),
}));
vi.mock("../guide/useGuide", () => ({ useGuide: () => null }));
vi.mock("../flow", () => ({ FLOW_STEP_SCREENS: {} }));

import { ProjectShell, type ProjectWorkspaceDeps } from "../ProjectShell";

const deps = { imageGallery: [], videoGallery: [], imageModels: [], videoModels: [] } as unknown as ProjectWorkspaceDeps;
function shell(error: string): string {
  held.error = error;
  return renderToStaticMarkup(<ProjectShell projectId="p1" tab="pictures" backendOnline deps={deps} onBack={vi.fn()} onTab={vi.fn()} />);
}

it("says why a start was refused for its model in the app's language, and any other reason as it came", () => {
  const html = shell("The project's image model, Klein, cannot run yet. It needs the mflux engine, which is not installed.");
  expect(html).toContain("<p>Klein: This model runs on the mflux engine, which is not installed yet.</p>");
  expect(html).not.toContain("cannot run yet");
  expect(shell("The disk is full.")).toContain("<p>The disk is full.</p>");
});
