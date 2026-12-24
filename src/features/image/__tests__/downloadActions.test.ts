import { beforeEach, describe, expect, it, vi } from "vitest";

const api = vi.hoisted(() => ({ downloadImageModel: vi.fn(), deleteImageDownload: vi.fn(), getImageDownloadStatus: vi.fn() }));
vi.mock("../../../api", () => api);

import type { DownloadStatus } from "../../../api";
import { imageVariantToEntry } from "../../../components/models/adapters/image";
import { makeImageVariant } from "../../../components/models/__tests__/fixtures";
import { resolveModelStatus } from "../../../components/models/modelStatus";
import { deleteImageDownloadById, startImageDownload } from "../downloadActions";

const REPO = "leejet/klein-GGUF";
const row = (bits: 4 | 8) => makeImageVariant({
  id: `${REPO}-q${bits}`, repo: REPO, ggufRepo: REPO, ggufFile: `q${bits}.gguf`, ownFile: `q${bits}.gguf`, availableLocally: false,
  hasLocalData: false,
});
const status = (over: Partial<DownloadStatus>): DownloadStatus =>
  ({ repo: REPO, state: "downloading", progress: 0.5, downloadedGb: 2, totalGb: 4, error: null, ...over });

/** The page's download list, started with ``before``. */
function list(before: Record<string, DownloadStatus> = {}) {
  const page = { map: before, error: null as string | null };
  const deps = {
    setActiveImageDownloads: (next: unknown) => { page.map = typeof next === "function" ? next(page.map) : next as typeof before; },
    setError: (message: string | null) => { page.error = message; },
    refreshImageData: () => undefined,
  };
  const state = (bits: 4 | 8) => resolveModelStatus(imageVariantToEntry(row(bits)), { download: page.map[REPO] }).state;
  return { page, deps, state };
}

beforeEach(() => { api.downloadImageModel.mockReset(); });

describe("two models in one GGUF repo", () => {
  it("asks for the row's own model and shows the download on that row alone, from the first moment", async () => {
    const { page, deps, state } = list({ [REPO]: status({ state: "completed", progress: 1, file: "q8.gguf" }) });
    let answer: (download: DownloadStatus) => void = () => undefined;
    api.downloadImageModel.mockReturnValue(new Promise((resolve) => { answer = resolve; }));
    const started = startImageDownload(REPO, deps, row(4));
    expect(api.downloadImageModel).toHaveBeenCalledWith(REPO, `${REPO}-q4`);
    expect(page.map[REPO]).toMatchObject({ state: "downloading", progress: 0, file: "q4.gguf" }); // not the other's 100 %
    expect([state(4), state(8)]).toEqual(["downloading", "available"]);
    answer(status({ state: "completed", file: "q4.gguf" }));
    await started;
    expect([state(4), state(8)]).toEqual(["installed", "available"]);
  });

  it("keeps the running download of the other file when the backend refuses a second one", async () => {
    const running = status({ file: "q4.gguf" });
    const { page, deps, state } = list({ [REPO]: running });
    api.downloadImageModel.mockRejectedValue(new Error("Another download from this repository is running."));
    await startImageDownload(REPO, deps, row(8));
    expect(page.map[REPO]).toEqual(running);
    expect(page.error).toContain("Another download");
    expect([state(4), state(8)]).toEqual(["downloading", "available"]);
  });

  it("puts a failure on the row that was asked for", async () => {
    const { deps, state } = list();
    api.downloadImageModel.mockRejectedValue(new Error("offline"));
    await startImageDownload(REPO, deps, row(4));
    expect([state(4), state(8)]).toEqual(["failed", "available"]);
  });

  it("deletes the row's own model and keeps the download of the other", async () => {
    const running = status({ file: "q8.gguf" });
    const { page, deps, state } = list({ [REPO]: running });
    api.getImageDownloadStatus.mockResolvedValue([running]);
    await deleteImageDownloadById(REPO, deps, `${REPO}-q4`, true);
    expect(api.deleteImageDownload).toHaveBeenCalledWith(REPO, `${REPO}-q4`, true);
    expect(page.map[REPO]).toEqual(running);
    expect([state(4), state(8)]).toEqual(["available", "downloading"]);
  });
});

describe("a repo that is one download", () => {
  it("shows it on every row that uses it, whatever the row's file is", async () => {
    const base = makeImageVariant({ id: "flux", repo: "bfl/flux", availableLocally: false, hasLocalData: false });
    const gguf = makeImageVariant({ ...base, id: "flux-q8", ggufRepo: "city96/flux-gguf", ggufFile: "q8.gguf", ownFile: null });
    const { page, deps } = list();
    api.downloadImageModel.mockResolvedValue({ ...status({}), repo: "bfl/flux" });
    await startImageDownload("bfl/flux", deps, gguf);
    for (const variant of [base, gguf]) {
      expect(resolveModelStatus(imageVariantToEntry(variant), { download: page.map["bfl/flux"] }).state).toBe("downloading");
    }
  });
});
