import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { ProvidersSection } from "../ProvidersSection";
import { StorageSection } from "../StorageSection";
import { SaveNote } from "../saveNote";
import { settingsDraftFromWorkspace } from "../../../utils";
import { emptyWorkspace } from "../../../defaults";

// SHELL-5 (D0291): no Save buttons in Settings; changes save at once with a note beside them.

const DRAFT = {
  ...settingsDraftFromWorkspace(emptyWorkspace.settings),
  remoteProviders: [{ id: "p1", label: "One", apiBase: "https://a.test/v1", model: "m", apiKey: "" }],
  modelDirectories: [{ id: "d1", label: "Models", path: "/m", enabled: true, source: "user" as const }],
};

describe("Settings save at once", () => {
  it("Providers has no Save button", () => {
    const markup = renderToStaticMarkup(
      <ProvidersSection settingsDraft={DRAFT} onSettingsDraftChange={vi.fn()} onSaveSettingsPatch={vi.fn()} />,
    );
    expect(markup).not.toMatch(/>Save[^<]*</);
    expect(markup).toContain("Hugging Face token");
  });

  it("Storage has no Save button until a data folder is picked", () => {
    const markup = renderToStaticMarkup(
      <StorageSection
        settingsDraft={DRAFT}
        newDirectoryLabel=""
        onNewDirectoryLabelChange={vi.fn()}
        newDirectoryPath=""
        onNewDirectoryPathChange={vi.fn()}
        onPickFolder={vi.fn()}
        onSaveSettingsPatch={vi.fn()}
        onPickDirectory={vi.fn()}
        onAddDirectory={vi.fn()}
        onUpdateDirectoryPath={vi.fn()}
        onToggleDirectory={vi.fn()}
        onRemoveDirectory={vi.fn()}
        backendOnline={false}
        onRestartServer={vi.fn()}
        busyAction={null}
        onOpenExternalUrl={vi.fn()}
      />,
    );
    expect(markup).not.toMatch(/>Save[^<]*</);
    expect(markup).not.toContain("data-directory-pending");
  });

  it("the note says Saving..., Saved, or the refusal as an alert", () => {
    expect(renderToStaticMarkup(<SaveNote state={{ status: "saving" }} />)).toContain("Saving...");
    expect(renderToStaticMarkup(<SaveNote state={{ status: "saved" }} />)).toMatch(/role="status".*Saved/);
    expect(renderToStaticMarkup(<SaveNote state={{ status: "error", message: "No" }} />)).toMatch(/role="alert".*No/);
    expect(renderToStaticMarkup(<SaveNote />)).toBe("");
  });
});
