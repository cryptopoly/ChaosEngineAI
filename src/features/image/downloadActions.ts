/**
 * Image-download lifecycle handlers.
 *
 * Three small async helpers pulled out of ``useImageState`` so the hook
 * can stay focused on selection/runtime/generation state. Each takes the
 * setters it needs as parameters and runs the API call inside a
 * try/catch, surfacing failures through ``setError``:
 *
 * * ``startImageDownload`` — POST ``/api/images/download``, optimistically
 *   marks the row as pending so the UI button switches to "Downloading..."
 *   before the backend's first status poll lands.
 * * ``cancelImageDownloadById`` — POST cancel; backend returns the new
 *   ``DownloadStatus`` row which we splice into ``activeImageDownloads``.
 * * ``deleteImageDownloadById`` — DELETE the cached weights, then refetch
 *   the download statuses + image data so any catalogue badges flip
 *   from ``"Installed"`` back to ``"Available"``.
 *
 * Extracted from ``src/hooks/useImageState.ts`` as part of the v0.8.0
 * Phase 2c-5 refactor. The hook keeps thin one-liner wrappers that
 * close over the setters so the call-sites stay readable.
 */

import i18next from "i18next";
import {
  cancelImageDownload,
  deleteImageDownload,
  downloadImageModel,
  getImageDownloadStatus,
} from "../../api";
import type { DownloadStatus } from "../../api";
import type { ImageModelVariant } from "../../types";
import {
  buildDownloadStatusMap,
  failedDownloadStatus,
  imageDownloadFile,
  isOtherFile,
  pendingDownloadStatus,
} from "../../utils";

type DownloadMap = Record<string, DownloadStatus>;
type DownloadMapSetter = (
  updater: (prev: DownloadMap) => DownloadMap,
) => void;
type DownloadMapDirectSetter = (next: DownloadMap) => void;
type ErrorSetter = (msg: string | null) => void;

interface DownloadDeps {
  setActiveImageDownloads: DownloadMapSetter & DownloadMapDirectSetter;
  setError: ErrorSetter;
  refreshImageData: () => Promise<void> | void;
}

/** ``model`` is the row asked for: a repo may hold the file of more than one, and only this row's is fetched. While
 * another row's file is on its way the backend refuses, and that download keeps its place in the list. */
export async function startImageDownload(
  repo: string,
  deps: DownloadDeps,
  model?: ImageModelVariant | null,
): Promise<void> {
  const { setActiveImageDownloads, setError, refreshImageData } = deps;
  setError(null);
  const file = model ? imageDownloadFile(model) : null;
  const put = (next: (before: DownloadStatus | undefined) => DownloadStatus) =>
    setActiveImageDownloads((prev) => {
      const before = prev[repo];
      const other = isOtherFile(before, file);
      if (other && before.state === "downloading") return prev;
      return { ...prev, [repo]: { ...next(other ? undefined : before), ...(file ? { file } : {}) } };
    });
  try {
    put((before) => pendingDownloadStatus(repo, before));
    const download = await downloadImageModel(repo, model?.id);
    setActiveImageDownloads((prev) => ({ ...prev, [repo]: download }));
    void refreshImageData();
  } catch (err) {
    setError(err instanceof Error ? err.message : i18next.t("common:actionErrors.download", { defaultValue: "Download failed" }));
    put(() => failedDownloadStatus(repo, String(err)));
  }
}

export async function cancelImageDownloadById(
  repo: string,
  deps: Pick<DownloadDeps, "setActiveImageDownloads" | "setError">,
): Promise<void> {
  const { setActiveImageDownloads, setError } = deps;
  setError(null);
  try {
    const download = await cancelImageDownload(repo);
    setActiveImageDownloads((prev) => ({ ...prev, [repo]: download }));
  } catch (err) {
    setError(err instanceof Error ? err.message : i18next.t("common:actionErrors.downloadPause", { defaultValue: "Could not pause download" }));
  }
}

/** ``modelId`` is the row asked for: of a repo with the files of several, only this row's goes. */
export async function deleteImageDownloadById(
  repo: string,
  deps: DownloadDeps,
  modelId?: string,
  downloadOnly?: boolean,
): Promise<void> {
  const { setActiveImageDownloads, setError, refreshImageData } = deps;
  setError(null);
  try {
    await deleteImageDownload(repo, modelId, downloadOnly);
    const statuses = await getImageDownloadStatus();
    setActiveImageDownloads(buildDownloadStatusMap(statuses));
    await refreshImageData();
  } catch (err) {
    setError(err instanceof Error ? err.message : i18next.t("common:actionErrors.downloadDelete", { defaultValue: "Could not delete download" }));
  }
}
