/** The restart buttons of Settings > Storage restarted at once, over a running render or download (SC-11). */
import { renderToStaticMarkup } from "react-dom/server";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { emptyWorkspace } from "../../../defaults";
import { settingsDraftFromWorkspace } from "../../../utils";
import { confirmRestart } from "../../server/restartConfirm";
import { StorageSection } from "../StorageSection";

const panels = vi.hoisted(() => ({}) as Record<string, () => void>);
vi.mock("../../server/restartConfirm", () => ({ confirmRestart: vi.fn() }));
vi.mock("../DataFolderPanel", () => ({
  DataFolderPanel: (props: { onRestartServer: () => void }) => { panels.data = props.onRestartServer; return null; },
}));
vi.mock("../ModelStoragePanel", () => ({
  ModelStoragePanel: (props: { onRestartServer: () => void }) => { panels.models = props.onRestartServer; return null; },
}));

describe("a restart from Settings > Storage", () => {
  const onRestartServer = vi.fn();
  beforeEach(() => {
    onRestartServer.mockClear();
    vi.mocked(confirmRestart).mockReset();
    renderToStaticMarkup(
      <StorageSection
        settingsDraft={settingsDraftFromWorkspace(emptyWorkspace.settings)}
        newDirectoryLabel="" onNewDirectoryLabelChange={vi.fn()} newDirectoryPath="" onNewDirectoryPathChange={vi.fn()}
        onPickFolder={vi.fn()} onSaveSettingsPatch={vi.fn()} onPickDirectory={vi.fn()} onAddDirectory={vi.fn()}
        onUpdateDirectoryPath={vi.fn()} onToggleDirectory={vi.fn()} onRemoveDirectory={vi.fn()}
        backendOnline onRestartServer={onRestartServer} busyAction={null} onOpenExternalUrl={vi.fn()}
      />,
    );
  });

  it.each(["data", "models"])("the %s panel restarts only after the question was answered with yes", async (panel) => {
    vi.mocked(confirmRestart).mockResolvedValue(false);
    panels[panel]();
    await new Promise((done) => setTimeout(done, 0));
    expect(confirmRestart).toHaveBeenCalled();
    expect(onRestartServer).not.toHaveBeenCalled();

    vi.mocked(confirmRestart).mockResolvedValue(true);
    panels[panel]();
    await vi.waitFor(() => expect(onRestartServer).toHaveBeenCalledTimes(1));
  });
});
