/** Settings > Storage: what the badge of a model folder says (FS-21), and the link to the removal guide (FS-08). */
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { emptyWorkspace } from "../../../defaults";
import type { ModelDirectorySetting } from "../../../types";
import { settingsDraftFromWorkspace } from "../../../utils";
import { StorageSection } from "../StorageSection";

vi.mock("../DataFolderPanel", () => ({ DataFolderPanel: () => null }));
vi.mock("../ModelStoragePanel", () => ({ ModelStoragePanel: () => null }));

const FOLDER: ModelDirectorySetting = { id: "home-models", label: "Models", path: "~/Models", enabled: true, source: "default", exists: false, modelCount: 0 };

function storage(folder: Partial<ModelDirectorySetting>): string {
  return renderToStaticMarkup(
    <StorageSection
      settingsDraft={{ ...settingsDraftFromWorkspace(emptyWorkspace.settings), modelDirectories: [{ ...FOLDER, ...folder }] }}
      newDirectoryLabel="" onNewDirectoryLabelChange={vi.fn()} newDirectoryPath="" onNewDirectoryPathChange={vi.fn()}
      onPickFolder={vi.fn()} onSaveSettingsPatch={vi.fn()} onPickDirectory={vi.fn()} onAddDirectory={vi.fn()}
      onUpdateDirectoryPath={vi.fn()} onToggleDirectory={vi.fn()} onRemoveDirectory={vi.fn()}
      backendOnline onRestartServer={vi.fn()} busyAction={null} onOpenExternalUrl={vi.fn()}
    />,
  );
}

describe("a model folder in Settings > Storage", () => {
  it("is grey and not there yet when the app listed it itself", () => {
    expect(storage({})).toContain('<span class="badge muted">Not there yet</span>');
    expect(storage({ exists: true })).toContain('<span class="badge success">Found</span>');
  });

  it("is missing when somebody chose it, also in place of a default one or after a move to another drive", () => {
    const missing = '<span class="badge warning">Missing</span>';
    expect(storage({ source: "user", path: "~/Models" })).toContain(missing);
    expect(storage({ path: "/Volumes/models" })).toContain(missing);
    expect(storage({ path: "~/.cache/huggingface/hub", realPath: "/Volumes/models/hub" })).toContain(missing);
  });

  it("links to the guide's removal section", () => {
    expect(storage({})).toMatch(/installation\.md#remove-chaosengineai"[^>]*>How to remove ChaosEngineAI and its files</);
  });
});
