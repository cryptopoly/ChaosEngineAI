/**
 * Video-domain API endpoints.
 *
 * Mirrors ``./image`` for the video runtime: catalog, three runtime
 * probes (diffusers / mlx-video), progress polling,
 * downloads, preload + unload, generate + cancel, outputs CRUD +
 * blob-URL fetcher for the saved mp4 viewer.
 *
 * Re-exported from ``./index`` so existing
 * ``import { generateVideo } from "../api"`` paths keep working.
 *
 * Extracted from ``api.ts`` as part of the v0.8.0 refactor.
 */

import i18next from "i18next";
import { apiFetch, deleteJson, fetchJson, postJson, readErrorDetail } from "./index";
import { requestFailedText } from "./requestErrors";
import type { DeleteDownloadResult, DownloadStatus } from "./index";
import type {
  GenerationProgressSnapshot,
  VideoCatalogResponse,
  VideoGenerationPayload,
  VideoGenerationResponse,
  VideoOutputArtifact,
  VideoRuntimeStatus,
} from "../types";

// ---------------------------------------------------------------------------
// Catalog + runtime probes
// ---------------------------------------------------------------------------

export async function getVideoCatalog(): Promise<VideoCatalogResponse> {
  return await fetchJson<VideoCatalogResponse>("/api/video/catalog", 25000);
}

export async function getVideoRuntime(): Promise<VideoRuntimeStatus> {
  // 30s rather than the 15s default — the first call of a sidecar's life
  // imports torch and (on Windows/Linux) shells out to nvidia-smi, both of
  // which can take several seconds on cold disks. Backend caches the VRAM
  // total after the first probe so subsequent calls are fast, but the
  // initial one needs the headroom.
  const result = await fetchJson<{ runtime: VideoRuntimeStatus }>("/api/video/runtime", 30000);
  return result.runtime;
}

export async function getMlxVideoRuntime(): Promise<VideoRuntimeStatus> {
  // mlx-video probe (FU-009). Separate from the diffusers video runtime
  // so Apple Silicon users get a dedicated "Install mlx-video" affordance
  // on the Studio without mixing it into the diffusers/torch state. The
  // probe returns activeEngine="mlx-video" with realGenerationAvailable=
  // false on non-Apple platforms — the Studio hides the chip in that
  // case (platform mismatch, not a missing-package state).
  const result = await fetchJson<{ runtime: VideoRuntimeStatus }>("/api/video/mlx-runtime", 30000);
  return result.runtime;
}

/** Mirror of ``getImageGenerationProgress`` for the video runtime. */
export async function getVideoGenerationProgress(): Promise<GenerationProgressSnapshot> {
  const result = await fetchJson<{ progress: GenerationProgressSnapshot }>(
    "/api/video/progress",
    5000,
  );
  return result.progress;
}

// ---------------------------------------------------------------------------
// Downloads
// ---------------------------------------------------------------------------

export async function downloadVideoModel(repo: string, modelId?: string): Promise<DownloadStatus> {
  const result = await postJson<{ download: DownloadStatus }>("/api/video/download", { repo, modelId });
  return result.download;
}

export async function getVideoDownloadStatus(): Promise<DownloadStatus[]> {
  const result = await fetchJson<{ downloads: DownloadStatus[] }>("/api/video/download/status");
  return result.downloads;
}

export async function cancelVideoDownload(repo: string): Promise<DownloadStatus> {
  const result = await postJson<{ download: DownloadStatus }>("/api/video/download/cancel", { repo });
  return result.download;
}

/** ``downloadOnly`` is for Cancel download and Delete download: a model that was here before the download stays. */
export async function deleteVideoDownload(repo: string, downloadOnly = false): Promise<DeleteDownloadResult> {
  const result = await postJson<{ result: DeleteDownloadResult }>("/api/video/download/delete", { repo, downloadOnly });
  return result.result;
}

// ---------------------------------------------------------------------------
// Preload / unload / generate / outputs
// ---------------------------------------------------------------------------

export async function preloadVideoModel(modelId: string): Promise<VideoRuntimeStatus> {
  const result = await postJson<{ runtime: VideoRuntimeStatus }>("/api/video/preload", { modelId }, null);
  return result.runtime;
}

export async function unloadVideoModel(modelId?: string): Promise<VideoRuntimeStatus> {
  const result = await postJson<{ runtime: VideoRuntimeStatus }>(
    "/api/video/unload",
    modelId ? { modelId } : undefined,
  );
  return result.runtime;
}

/** A clip that was refused or failed: the sentence, and which memory refusal it was (`memory_gate.say`), if it was one. */
export class ClipError extends Error {
  constructor(message: string, readonly key: string | null) {
    super(message);
  }
}

export async function generateVideo(payload: VideoGenerationPayload): Promise<VideoGenerationResponse> {
  // No client timeout — video generation legitimately takes minutes on consumer hardware.
  const response = await apiFetch("/api/video/generate", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload),
  });
  if (response.ok) return (await response.json()) as VideoGenerationResponse;
  const answer = (await response.clone().json().catch(() => null)) as { detail?: { say?: { key?: unknown } } } | null;
  const key = answer?.detail?.say?.key;
  throw new ClipError(await readErrorDetail(response, requestFailedText(response.status)), typeof key === "string" ? key : null);
}

/** The size of a picked picture as it is seen, and a small copy of it. Throws the reason when the file cannot be used. */
export async function readClipPicture(path: string): Promise<{ width: number; height: number; previewUrl: string }> {
  return await postJson("/api/video/inputs/picture", { path });
}

/** How long a vocal is (null when that cannot be measured here). Throws the reason when the file cannot be used. */
export async function readVocalSeconds(path: string): Promise<number | null> {
  return (await postJson<{ seconds: number | null }>("/api/video/inputs/vocal", { path }, 130000)).seconds;
}

/** Stops the run with this id, waiting or at work, and no other. ``cancelled: false``: there was none to stop. */
export async function cancelVideoGeneration(runId: string | null): Promise<{ cancelled: boolean }> {
  // 10s timeout — the endpoint just sets a flag and returns, no wait.
  return await postJson<{ cancelled: boolean }>("/api/video/cancel", runId ? { runId } : {}, 10000);
}

export async function getVideoOutputs(): Promise<VideoOutputArtifact[]> {
  const result = await fetchJson<{ outputs: VideoOutputArtifact[] }>("/api/video/outputs");
  return result.outputs;
}

export async function deleteVideoOutput(
  artifactId: string,
): Promise<{ deleted: string; outputs: VideoOutputArtifact[] }> {
  try {
    return await deleteJson<{ deleted: string; outputs: VideoOutputArtifact[] }>(
      `/api/video/outputs/${encodeURIComponent(artifactId)}`,
    );
  } catch (err) {
    // As for pictures: another window may have deleted it first.
    const outputs = await getVideoOutputs().catch(() => null);
    if (!outputs || outputs.some((output) => output.artifactId === artifactId)) throw err;
    return { deleted: artifactId, outputs };
  }
}

/** The start and end pictures and the vocal of a saved clip that are no longer on disk, as the paths it saved. */
export async function getVideoMissingPictures(artifactId: string): Promise<string[]> {
  const result = await fetchJson<{ missingPictures?: string[] }>(`/api/video/outputs/${encodeURIComponent(artifactId)}`);
  return result.missingPictures ?? [];
}

/**
 * Fetch a saved mp4 as a blob URL that an HTML5 <video> element can play.
 *
 * The backend auth middleware only reads the token from the ``Authorization``
 * or ``x-chaosengine-token`` headers, so we can't just point a <video src> at
 * the file endpoint directly. Fetching the bytes ourselves and handing back
 * an object URL keeps auth clean and works even for clips > 25MB. Callers
 * are responsible for calling ``URL.revokeObjectURL`` when the component
 * unmounts.
 */
export async function fetchVideoOutputBlobUrl(artifactId: string, signal?: AbortSignal): Promise<string> {
  const response = await apiFetch(
    `/api/video/outputs/${encodeURIComponent(artifactId)}/file`,
    { method: "GET", signal },
  );
  if (!response.ok) {
    throw new Error(i18next.t("errors:request.videoFailed", { defaultValue: "Failed to load video ({status})", status: `${response.status} ${response.statusText}` }));
  }
  const blob = await response.blob();
  return URL.createObjectURL(blob);
}

/**
 * A saved clip's poster frame (a small JPEG of its first frame) as an object URL. Rejects when the
 * backend has none to give (no ffmpeg, an unreadable clip); the caller then shows the clip itself.
 */
export async function fetchVideoPosterBlobUrl(artifactId: string): Promise<string> {
  const response = await apiFetch(
    `/api/video/outputs/${encodeURIComponent(artifactId)}/poster`,
    { method: "GET" },
  );
  if (!response.ok) {
    throw new Error(i18next.t("errors:request.noPoster", { defaultValue: "No poster frame ({status})", status: `${response.status} ${response.statusText}` }));
  }
  const blob = await response.blob();
  return URL.createObjectURL(blob);
}
