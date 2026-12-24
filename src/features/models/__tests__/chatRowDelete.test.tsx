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

const asked = vi.hoisted(() => ({ answer: true, messages: [] as string[] }));
vi.mock("../../../utils/appConfirm", async (original) => ({
  ...(await original<typeof import("../../../utils/appConfirm")>()),
  appConfirmAction: (message: string) => {
    asked.messages.push(message);
    return Promise.resolve(asked.answer);
  },
}));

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
    asked.messages.length = 0;
    asked.answer = true;
  });
  const known = (state: DownloadStatus["state"]): Record<string, DownloadStatus> => ({
    [REPO]: { repo: REPO, state, progress: 0.2, downloadedGb: 0.2, totalGb: 1, error: state === "failed" ? "No connection" : null },
  });
  /** What a click on the delete item did once its question was answered. */
  const settled = () => new Promise((resolve) => setTimeout(resolve));

  for (const [here, there] of [["/cache/hub", "/library"], ["/library", "/cache/hub"]]) {
    it(`deletes the folder of a stub in ${here}, not the repository, which is complete in ${there}`, () => {
      const broken = copy(here, STUB);
      const row = controlsOf([broken, copy(there, null)], broken);
      expect(row.state).toBe("broken");
      row.remove?.();
      expect(row.onDeleteModelDownload).not.toHaveBeenCalled();
      expect(row.onDeleteModel.mock.calls).toEqual([[broken]]);
    });

    // Retry on such a copy that fails, is paused or runs: the copies share one download record.
    for (const [what, reason, record, state] of [
      ["a stub whose Retry failed", STUB, "failed", "failed"],
      ["a stub whose Retry was paused", STUB, "cancelled", "paused"],
      ["a stub whose Retry runs", STUB, "downloading", "downloading"],
      ["a copy that was cut off", CUT_OFF, null, "paused"],
      ["a cut-off copy whose Resume failed", CUT_OFF, "failed", "failed"],
    ] as const) {
      it(`${what} in ${here}: asks, names that folder and deletes it, not the complete copy in ${there}`, async () => {
        const broken = copy(here, reason);
        const row = controlsOf([broken, copy(there, null)], broken, record ? known(record) : {});
        expect(row.state).toBe(state);
        row.remove?.();
        await settled();
        expect(asked.messages).toHaveLength(1);
        expect(asked.messages[0]).toContain(broken.path);
        expect(row.onDeleteModelDownload.mock.calls).toEqual([[REPO, broken.path]]);
        expect(row.onDeleteModel).not.toHaveBeenCalled();
      });
    }
  }

  it("deletes nothing when the question is answered with no", async () => {
    asked.answer = false;
    const broken = copy("/cache/hub", STUB);
    const row = controlsOf([broken], broken, known("failed"));
    row.remove?.();
    await settled();
    expect(asked.messages).toHaveLength(1);
    expect(row.onDeleteModelDownload).not.toHaveBeenCalled();
  });

  it("names no folder for a download on the row of a complete copy, or of a folder that is no Hugging Face cache", async () => {
    // The backend then deletes what the download left and keeps a complete copy.
    const complete = copy("/library", null);
    const plain = { ...copy("/library", "MLX directory missing model.safetensors"), path: `/library/${REPO}`, sourceKind: "Directory" };
    for (const [item, state] of [[complete, "cancelled"], [plain, "failed"]] as const) {
      drawn.controls.length = 0;
      const row = controlsOf([item], item, known(state));
      row.remove?.();
      await settled();
      expect(row.onDeleteModelDownload.mock.calls).toEqual([[REPO]]);
    }
  });
});
