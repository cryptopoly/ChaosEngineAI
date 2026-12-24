/**
 * Image-domain API endpoints.
 *
 * Catalog / runtime / outputs / progress polling, downloads, preload +
 * unload, generate + cancel + delete-output. All thirteen functions
 * proxy to ``/api/images/*`` on the Python backend; the shared
 * ``apiFetch`` / ``fetchJson`` / ``postJson`` / ``deleteJson`` helpers
 * are imported from the package facade in ``./index``.
 *
 * Re-exported from ``backend_service/api/index.ts`` so existing
 * ``import { generateImage } from "../api"`` paths keep working.
 *
 * Extracted from ``api.ts`` as part of the v0.8.0 refactor.
 */

import i18next from "i18next";
import { apiFetch, deleteJson, fetchJson, postJson } from "./index";
import type { DeleteDownloadResult, DownloadStatus } from "./index";
import type {
  GenerationProgressSnapshot,
  ImageCatalogResponse,
  ImageGenerationPayload,
  ImageGenerationResponse,
  ImageOutputArtifact,
  ImageRuntimeStatus,
  ImageUpscalePayload,
  ImageUpscaleStatus,
} from "../types";

// ---------------------------------------------------------------------------
// Catalog + runtime + outputs
// ---------------------------------------------------------------------------

export async function getImageCatalog(): Promise<ImageCatalogResponse> {
  return await fetchJson<ImageCatalogResponse>("/api/images/catalog", 25000);
}

export async function getImageOutputs(): Promise<ImageOutputArtifact[]> {
  const result = await fetchJson<{ outputs: ImageOutputArtifact[] }>("/api/images/outputs");
  return result.outputs;
}

/** The pictures a saved one was made from that are no longer on disk, as the paths it saved. */
export async function getImageMissingPictures(artifactId: string): Promise<string[]> {
  const result = await fetchJson<{ missingPictures?: string[] }>(`/api/images/outputs/${encodeURIComponent(artifactId)}`);
  return result.missingPictures ?? [];
}

/** The longest side of the picture asked for: a card, or the large view. */
export type ImagePreviewSize = 640 | 2048;

/** A saved picture as an object URL, from its ``previewUrl`` address: the address needs the API token, which an
 * ``<img>`` cannot send. Rejects when the backend has no picture to give. */
export async function fetchImagePreviewBlobUrl(address: string, size: ImagePreviewSize, signal?: AbortSignal): Promise<string> {
  const response = await apiFetch(`${address}?size=${size}`, { method: "GET", signal });
  if (!response.ok) throw new Error(i18next.t("errors:request.noPicture", { defaultValue: "No picture ({status})", status: `${response.status} ${response.statusText}` }));
  return URL.createObjectURL(await response.blob());
}

/** How many heavy jobs have finished since the backend started: an open gallery reads its list again when it moves. */
export async function getFinishedJobCount(): Promise<number> {
  const result = await fetchJson<{ finished: number }>("/api/jobs/finished", 5000);
  return result.finished;
}

export async function getImageRuntime(): Promise<ImageRuntimeStatus> {
  const result = await fetchJson<{ runtime: ImageRuntimeStatus }>("/api/images/runtime");
  return result.runtime;
}

/**
 * Polled by ImageGenerationModal while the bar is visible to override the
 * client-side phase estimates with the runtime's actual phase / step count.
 * Short timeout — if the backend is busy with the generation it can still
 * answer this lightweight read in well under a second.
 */
export async function getImageGenerationProgress(): Promise<GenerationProgressSnapshot> {
  const result = await fetchJson<{ progress: GenerationProgressSnapshot }>(
    "/api/images/progress",
    5000,
  );
  return result.progress;
}

// ---------------------------------------------------------------------------
// Downloads
// ---------------------------------------------------------------------------

/** ``modelId`` says whose file to fetch when a repo holds the file of more than one row. */
export async function downloadImageModel(repo: string, modelId?: string): Promise<DownloadStatus> {
  const result = await postJson<{ download: DownloadStatus }>("/api/images/download", modelId ? { repo, modelId } : { repo });
  return result.download;
}

export async function getImageDownloadStatus(): Promise<DownloadStatus[]> {
  const result = await fetchJson<{ downloads: DownloadStatus[] }>("/api/images/download/status");
  return result.downloads;
}

export async function cancelImageDownload(repo: string): Promise<DownloadStatus> {
  const result = await postJson<{ download: DownloadStatus }>("/api/images/download/cancel", { repo });
  return result.download;
}

/** ``modelId`` says whose file to delete when a repo holds the file of more than one row; without it all of them go.
 * ``downloadOnly`` is for Cancel download and Delete download: a model that was here before the download stays. */
export async function deleteImageDownload(repo: string, modelId?: string, downloadOnly = false): Promise<DeleteDownloadResult> {
  const result = await postJson<{ result: DeleteDownloadResult }>("/api/images/download/delete", { repo, modelId, downloadOnly });
  return result.result;
}

// ---------------------------------------------------------------------------
// Preload / unload / generate
// ---------------------------------------------------------------------------

export async function preloadImageModel(modelId: string): Promise<ImageRuntimeStatus> {
  const result = await postJson<{ runtime: ImageRuntimeStatus }>("/api/images/preload", { modelId }, null);
  return result.runtime;
}

export async function unloadImageModel(modelId?: string): Promise<ImageRuntimeStatus> {
  const result = await postJson<{ runtime: ImageRuntimeStatus }>(
    "/api/images/unload",
    modelId ? { modelId } : undefined,
  );
  return result.runtime;
}

export async function generateImage(payload: ImageGenerationPayload): Promise<ImageGenerationResponse> {
  return await postJson<ImageGenerationResponse>("/api/images/generate", payload, null);
}

export async function getImageUpscaleStatus(): Promise<ImageUpscaleStatus> {
  return await fetchJson<ImageUpscaleStatus>("/api/images/upscale");
}

/** Answers when the larger picture is saved; progress and cancel are the image job's own. */
export async function upscaleImage(payload: ImageUpscalePayload): Promise<ImageGenerationResponse> {
  return await postJson<ImageGenerationResponse>("/api/images/upscale", payload, null);
}

/** Stops the run with this id, waiting or at work, and no other. ``cancelled: false``: there was none to stop. */
export async function cancelImageGeneration(runId: string | null): Promise<{ cancelled: boolean }> {
  return await postJson<{ cancelled: boolean }>("/api/images/cancel", runId ? { runId } : {}, 10000);
}

export async function deleteImageOutput(artifactId: string): Promise<{ deleted: string }> {
  try {
    return await deleteJson<{ deleted: string }>(
      `/api/images/outputs/${encodeURIComponent(artifactId)}`,
    );
  } catch (err) {
    // Another window may have deleted it first: what the list no longer has is gone, as was asked.
    const left = await getImageOutputs().catch(() => null);
    if (!left || left.some((output) => output.artifactId === artifactId)) throw err;
    return { deleted: artifactId };
  }
}
