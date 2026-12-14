import type { ReactNode } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { StoryboardProject } from "../../../../types";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import { ProjectDialog } from "../../ProjectDialog";
import { ProjectShellHeader } from "../../ProjectShellHeader";
import type { ProjectTabId } from "../../projectRoute";
import { navItems, selectedNavItem } from "../navLogic";

const base = {
  id: "p1", name: "Night Drive", revision: 1, undoStack: [], redoStack: [],
  defaults: { exportPreset: "16:9", resolution: "720p", fps: 24 },
  references: { characters: [], places: [] },
  shots: [],
} as unknown as StoryboardProject;

function header(project: StoryboardProject, tab: ProjectTabId = "overview", stagePanel?: ReactNode) {
  const items = navItems(null);
  return renderToStaticMarkup(
    <ProjectShellHeader project={project} busy={false} conflict={false}
      onDismissConflict={() => undefined} onBack={() => undefined}
      onUndo={() => undefined} onRedo={() => undefined}
      nav={{ items, selected: selectedNavItem(items, tab, null), onSelect: () => undefined }} stagePanel={stagePanel} />,
  );
}

describe("project header: one navigation row and the stage panel (D0178, D0230, audit change 1)", () => {
  it("has one tab list, and puts the stage panel under the top row", () => {
    const html = header(base, "overview", <div className="stage-rail__panel">panel</div>);
    expect(html.match(/role="tablist"/g)).toHaveLength(1);
    expect(html.indexOf("stage-rail__panel")).toBeGreaterThan(html.indexOf('role="tablist"'));
    // The workspace header names the project; this one does not repeat it.
    expect(html).not.toContain("Night Drive");
  });

  it("always shows the Board and the Editor in the row, with no More menu (D0230)", () => {
    const html = header(base);
    expect(html).toContain('id="project-nav-freestyle"');
    expect(html).toContain('id="project-nav-editor"');
    expect(html).not.toContain(">More<");
    expect(html).not.toContain('aria-haspopup="menu"');
  });

  it("shows Board as the selected tab while it is open", () => {
    const html = header(base, "freestyle");
    expect(html).toMatch(/id="project-nav-freestyle" aria-selected="true"/);
  });
});

describe("new project dialog (audit change 9)", () => {
  it("offers Music video after Blank", () => {
    const html = renderToStaticMarkup(<ProjectDialog mode="create" onSubmit={() => undefined} onCancel={() => undefined} />);
    const blank = html.indexOf(">Blank<");
    const music = html.indexOf(">Music video<");
    expect(blank).toBeGreaterThan(0);
    expect(music).toBeGreaterThan(blank);
    expect(html).toContain("Starts with the song");
  });
});
