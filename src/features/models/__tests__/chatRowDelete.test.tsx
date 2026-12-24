/** Two copies of one repository: the delete item of a row is for the files of that row, never for the other copy. */
import { renderToStaticMarkup } from "react-dom/server";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { DownloadStatus } from "../../../api";
import type { LibraryItem } from "../../../types";
import type { ModelDownloadControlsProps } from "../../../components/models/ModelDownloadControls";
import { downloadActionsFor, resolveModelStatus } from "../../../components/models";
import { buildChatEntries } from "../../../components/models/adapters/chat";
import { makeLibraryItem } from "../../../components/models/__tests__/chatFixtures";
import { ChatModelRow } from "../ChatModelRow";

const drawn = vi.hoisted(() => ({ controls: [] as ModelDownloadControlsProps[] }));
vi.mock("../../../components/models", async (original) => ({
  ...(await original<typeof import("../../../components/models")>()),
  ModelDownloadControls: (props: ModelDownloadControlsProps) => {
    drawn.controls.push(props);
    return null;
  },
}));

const REPO = "acme/Tiny-Chat";
const STUB = "No .gguf, .safetensors, or pytorch weights found in HF cache entry";
const CUT_OFF = "Hugging Face download is incomplete: partial blob files are still present.";
const copy = (root: string, brokenReason: string | null) =>
  makeLibraryItem({
    name: REPO, path: `${root}/models--acme--Tiny-Chat`, sourceKind: "HF cache", sizeGb: 0.2, broken: brokenReason !== null, brokenReason,
  });

function controlsOf(items: LibraryItem[], shown: LibraryItem, downloads: Record<string, DownloadStatus> = {}) {
  const onDeleteModel = vi.fn();
  const onDeleteModelDownload = vi.fn();
  const entry = buildChatEntries([], items, downloads).find((one) => one.localPath === shown.path)!;
  const status = resolveModelStatus(entry, { download: entry.source.download });
  renderToStaticMarkup(
    <ChatModelRow
      row={{ entry, status }}
      search={null}
      expanded={false}
      onToggleExpanded={vi.fn()}
      isFavorite={false}
      fileRevealLabel="Show in Finder"
      onLinkToSharedFolder={vi.fn()}
      onDownloadModel={vi.fn()}
      onCancelModelDownload={vi.fn()}
      onDeleteModelDownload={onDeleteModelDownload}
      onDeleteModel={onDeleteModel}
      onPrepareCatalogConversion={vi.fn()}
      onOpenModelSelector={vi.fn()}
      onOpenFamilyDetails={vi.fn()}
      onOpenExternalUrl={vi.fn()}
      onRevealPath={vi.fn()}
    />,
  );
  // What the delete item in the menu of this row calls.
  const [controls] = drawn.controls;
  const remove = downloadActionsFor(status).some((action) => action.kind === "deleteModel") ? controls.onDeleteModel : controls.onCancel;
  return { state: status.state, remove, onDeleteModel, onDeleteModelDownload };
}

describe("deleting from the row of a copy that is not complete", () => {
  beforeEach(() => {
    drawn.controls.length = 0;
  });

  for (const [what, reason, state] of [["a stub without weights", STUB, "broken"], ["a copy that was cut off", CUT_OFF, "paused"]] as const) {
    for (const [here, there] of [["/cache/hub", "/library"], ["/library", "/cache/hub"]]) {
      it(`deletes the folder of ${what} in ${here}, not the repository, which is complete in ${there}`, () => {
        const broken = copy(here, reason);
        const row = controlsOf([broken, copy(there, null)], broken);
        expect(row.state).toBe(state);
        row.remove?.();
        expect(row.onDeleteModelDownload).not.toHaveBeenCalled();
        expect(row.onDeleteModel.mock.calls).toEqual([[broken]]);
      });
    }
  }

  it("deletes a download the app knows by its repository", () => {
    const partial = copy("/cache/hub", CUT_OFF);
    const known: DownloadStatus = { repo: REPO, state: "cancelled", progress: 0.2, downloadedGb: 0.2, totalGb: 1, error: null };
    const row = controlsOf([partial], partial, { [REPO]: known });
    row.remove?.();
    expect(row.onDeleteModelDownload.mock.calls).toEqual([[REPO]]);
    expect(row.onDeleteModel).not.toHaveBeenCalled();
  });
});
