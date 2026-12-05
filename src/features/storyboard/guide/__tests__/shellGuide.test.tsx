import type { ReactNode } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { StoryboardProject } from "../../../../types";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import { ProjectDialog } from "../../ProjectDialog";
import { ProjectShellHeader } from "../../ProjectShellHeader";
import { visibleTabs, type ProjectTabId } from "../../projectRoute";
import { navItems, selectedNavItem } from "../navLogic";

const base = {
  id: "p1", name: "Night Drive", revision: 1, undoStack: [], redoStack: [],
  defaults: { exportPreset: "16:9", resolution: "720p", fps: 24 },
  references: { characters: [], places: [] },
  shots: [],
} as unknown as StoryboardProject;

function header(project: StoryboardProject, tab: ProjectTabId = "overview", stagePanel?: ReactNode) {
  const items = navItems(null, visibleTabs(project, tab));
  return renderToStaticMarkup(
    <ProjectShellHeader project={project} busy={false} conflict={false}
      onDismissConflict={() => undefined} onBack={() => undefined}
      onUndo={() => undefined} onRedo={() => undefined} onTab={() => undefined}
      nav={{ items, selected: selectedNavItem(items, tab, null), onSelect: () => undefined }} stagePanel={stagePanel} />,
  );
}

describe("project header: one navigation row, the stage panel and More (D0178, audit changes 1 and 12)", () => {
  it("has one tab list, and puts the stage panel under the top row", () => {
    const html = header(base, "overview", <div className="stage-rail__panel">panel</div>);
    expect(html.match(/role="tablist"/g)).toHaveLength(1);
    expect(html.indexOf("stage-rail__panel")).toBeGreaterThan(html.indexOf('role="tablist"'));
    // The workspace header names the project; this one does not repeat it.
    expect(html).not.toContain("Night Drive");
  });

  it("keeps Board behind More until it has cards, then shows it as a tab", () => {
    const empty = header(base);
    expect(empty).not.toContain('id="project-nav-freestyle"');
    expect(empty).toContain(">More<");
    const used = header({ ...base, board: { pos: { s1: { x: 10, y: 20 } } } } as StoryboardProject);
    expect(used).toContain('id="project-nav-freestyle"');
    expect(used).not.toContain(">More<");
  });

  it("shows Board as the selected tab while it is open, from a remembered route", () => {
    const html = header(base, "freestyle");
    expect(html).toMatch(/id="project-nav-freestyle" aria-selected="true"/);
    expect(html).not.toContain(">More<");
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
