/**
 * Music API client: catalog, runtime, estimate, progress, cancel, preload and unload, generate, the Music
 * Library, the music pack install, settings and weight downloads (`/api/music/*`).
 *
 * Errors keep the backend's plain `detail` sentence as the message (`MusicApiError`), so the Studio can show
 * it as it is. The audio route needs the bearer token, so a track is played through a blob URL
 * (`fetchMusicAudioBlob`), the same way Voice and the Storyboard do.
 */

import i18next from "i18next";
import { apiFetch, readErrorDetail, updateSettings } from "./index";
import { requestFailedText } from "./requestErrors";
import type { DownloadStatus, DeleteDownloadResult } from "./index";
import type {
  MusicCatalogResponse,
  MusicEstimateResponse,
  MusicGeneratePayload,
  MusicGenerateResponse,
  MusicInstallJob,
  MusicLibraryItem,
  MusicLibraryListResponse,
  MusicProgressSnapshot,
  MusicRuntimeStatus,
  MusicSettings,
  MusicSoundPayload,
  MusicWeightCopyInfo,
  MusicWeightCopyStatus,
} from "../types";

export class MusicApiError extends Error {
  readonly status: number;
  /** Set when the 409 says the weight files must be copied (D-100): the Studio then offers Copy now. */
  readonly copy: MusicWeightCopyInfo | null;
  constructor(message: string, status: number, copy: MusicWeightCopyInfo | null = null) {
    super(message);
    this.name = "MusicApiError";
    this.status = status;
    this.copy = copy;
  }
}

async function readCopyInfo(response: Response): Promise<MusicWeightCopyInfo | null> {
  try {
    const detail = (await response.clone().json())?.detail;
    return detail && typeof detail === "object" && detail.needsCopy === true ? (detail as MusicWeightCopyInfo) : null;
  } catch {
    return null;
  }
}

async function request<T>(
  method: "GET" | "POST" | "DELETE",
  path: string,
  body?: object,
  timeoutMs: number | null = 60000,
  signal?: AbortSignal,
): Promise<T> {
  const controller = new AbortController();
  const timer = timeoutMs ? setTimeout(() => controller.abort(), timeoutMs) : null;
  signal?.addEventListener("abort", () => controller.abort(), { once: true });
  try {
    const response = await apiFetch(path, {
      method,
      headers: body ? { "Content-Type": "application/json" } : undefined,
      body: body ? JSON.stringify(body) : undefined,
      signal: controller.signal,
    });
    if (!response.ok) {
      const copy = response.status === 409 ? await readCopyInfo(response) : null;
      throw new MusicApiError(
        await readErrorDetail(response, requestFailedText(response.status)),
        response.status,
        copy,
      );
    }
    return (await response.json()) as T;
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      throw new MusicApiError(i18next.t("errors:request.timeoutOrStopped", { defaultValue: "Request to {path} timed out or was stopped", path }), 0);
    }
    throw err;
  } finally {
    if (timer) clearTimeout(timer);
  }
}

// Catalog, runtime, estimate, progress

export async function getMusicCatalog(): Promise<MusicCatalogResponse> {
  return await request<MusicCatalogResponse>("GET", "/api/music/catalog", undefined, 25000);
}

export async function getMusicRuntime(): Promise<MusicRuntimeStatus> {
  return (await request<{ runtime: MusicRuntimeStatus }>("GET", "/api/music/runtime", undefined, 20000)).runtime;
}

export async function estimateMusicRun(
  modelId: string | null,
  seconds: number,
  variations: 1 | 2 | 4,
  signal?: AbortSignal,
  /** Sound rows: the chosen diffusion steps; left out = the model's default. */
  steps?: number | null,
  /** Price the cold start even when the model is loaded now (other renders run first and take its memory). */
  cold?: boolean,
): Promise<MusicEstimateResponse> {
  const body = {
    modelId, seconds, variations, ...(steps == null ? {} : { steps }), ...(cold ? { cold: true } : {}),
  };
  return await request<MusicEstimateResponse>("POST", "/api/music/estimate", body, 10000, signal);
}

export async function getMusicProgress(): Promise<MusicProgressSnapshot> {
  return (await request<{ progress: MusicProgressSnapshot }>("GET", "/api/music/progress", undefined, 5000)).progress;
}

/** Stops the run with this id, waiting or at work, and no other; without one, whatever the Studio has in flight. */
export async function cancelMusicGeneration(runId?: string): Promise<boolean> {
  return (await request<{ cancelled: boolean }>("POST", "/api/music/cancel", runId ? { runId } : {}, 10000)).cancelled;
}

// Copy now: the weight files a link could not place (D-100)

export async function startMusicWeightCopy(): Promise<MusicWeightCopyStatus> {
  return await request<MusicWeightCopyStatus>("POST", "/api/music/weights/copy", {}, 30000);
}

export async function getMusicWeightCopyStatus(): Promise<MusicWeightCopyStatus> {
  return await request<MusicWeightCopyStatus>("GET", "/api/music/weights/copy/status", undefined, 10000);
}

export async function cancelMusicWeightCopy(): Promise<MusicWeightCopyStatus> {
  return await request<MusicWeightCopyStatus>("POST", "/api/music/weights/copy/cancel", {}, 10000);
}

/** Makes the track(s); resolves when the run is finished, rejects with `detail` otherwise. An hour: ACE Music's first start on a GPU alone can take 20 minutes. */
export async function generateMusic(payload: MusicGeneratePayload): Promise<MusicGenerateResponse> {
  return await request<MusicGenerateResponse>("POST", "/api/music/generate", payload, 60 * 60 * 1000);
}

/** Makes the sound effect(s) of the Sounds mode; resolves when the run is finished. */
export async function generateSound(payload: MusicSoundPayload): Promise<MusicGenerateResponse> {
  return await request<MusicGenerateResponse>("POST", "/api/music/sound/generate", payload, 30 * 60 * 1000);
}

// The sounds pack (Stable Audio Open runs in its own environment)

export async function startSoundInstall(): Promise<MusicInstallJob> {
  return await request<MusicInstallJob>("POST", "/api/music/sound/install", {}, 20000);
}

export async function getSoundInstallStatus(): Promise<MusicInstallJob> {
  return await request<MusicInstallJob>("GET", "/api/music/sound/install/status", undefined, 10000);
}

export async function cancelSoundInstall(): Promise<MusicInstallJob> {
  return await request<MusicInstallJob>("POST", "/api/music/sound/install/cancel", {}, 10000);
}

// ACE Music's pack (its own program and environment)

export async function startAceMusicInstall(): Promise<MusicInstallJob> {
  return await request<MusicInstallJob>("POST", "/api/music/acemusic/install", {}, 20000);
}

export async function getAceMusicInstallStatus(): Promise<MusicInstallJob> {
  return await request<MusicInstallJob>("GET", "/api/music/acemusic/install/status", undefined, 10000);
}

export async function cancelAceMusicInstall(): Promise<MusicInstallJob> {
  return await request<MusicInstallJob>("POST", "/api/music/acemusic/install/cancel", {}, 10000);
}

// Library

export async function getMusicLibrary(query = "", tag = ""): Promise<MusicLibraryListResponse> {
  const params = new URLSearchParams();
  if (query) params.set("q", query);
  if (tag) params.set("tag", tag);
  const suffix = params.toString() ? `?${params}` : "";
  return await request<MusicLibraryListResponse>("GET", `/api/music/library${suffix}`, undefined, 20000);
}

export async function updateMusicLibraryItem(
  id: string,
  patch: { title?: string; tags?: string[] },
): Promise<MusicLibraryItem> {
  return await request<MusicLibraryItem>("POST", `/api/music/library/${encodeURIComponent(id)}`, patch);
}

export async function deleteMusicLibraryItems(ids: string[]): Promise<string[]> {
  return (await request<{ deleted: string[] }>("POST", "/api/music/library/delete", { ids })).deleted;
}

/** Save a finished track the library could not take before; an error (507) when it still cannot. */
export async function saveUnsavedMusicItem(id: string): Promise<MusicLibraryItem> {
  return await request<MusicLibraryItem>("POST", `/api/music/library/unsaved/${encodeURIComponent(id)}/save`);
}

export async function deleteUnsavedMusicItem(id: string): Promise<void> {
  await request<{ deleted: boolean }>("DELETE", `/api/music/library/unsaved/${encodeURIComponent(id)}`);
}

export function musicAudioPath(id: string): string {
  return `/api/music/library/${encodeURIComponent(id)}/audio`;
}

/** A track's audio file as a Blob (the route needs the bearer token, so an `<audio src>` cannot reach it). */
export async function fetchMusicAudioBlob(id: string): Promise<Blob> {
  const response = await apiFetch(musicAudioPath(id));
  if (!response.ok) {
    throw new MusicApiError(await readErrorDetail(response, i18next.t("errors:request.audioFailed", { defaultValue: "Loading audio failed with status {status}", status: String(response.status) })), response.status);
  }
  return await response.blob();
}

// Install and settings

export async function startMusicInstall(): Promise<MusicInstallJob> {
  return await request<MusicInstallJob>("POST", "/api/music/install", {});
}

export async function getMusicInstallStatus(): Promise<MusicInstallJob> {
  return await request<MusicInstallJob>("GET", "/api/music/install/status", undefined, 15000);
}

export async function cancelMusicInstall(): Promise<MusicInstallJob> {
  return await request<MusicInstallJob>("POST", "/api/music/install/cancel", {});
}

export async function saveMusicSettings(patch: { idleUnloadMinutes?: number; outputDirectory?: string }): Promise<MusicSettings> {
  return await request<MusicSettings>("POST", "/api/music/settings", patch);
}

/** The AI-tag switch (D-34) lives in the app settings (`musicEmbedTag`), not in the music settings file. */
export async function saveMusicEmbedTag(on: boolean): Promise<void> {
  await updateSettings({ musicEmbedTag: on });
}

// Weight downloads (the shared downloader, music repos only)

export async function downloadMusicModel(repo: string): Promise<DownloadStatus> {
  return (await request<{ download: DownloadStatus }>("POST", "/api/music/download", { repo })).download;
}

export async function getMusicDownloadStatus(): Promise<DownloadStatus[]> {
  return (await request<{ downloads: DownloadStatus[] }>("GET", "/api/music/download/status")).downloads;
}

export async function cancelMusicDownload(repo: string): Promise<DownloadStatus> {
  return (await request<{ download: DownloadStatus }>("POST", "/api/music/download/cancel", { repo })).download;
}

/** ``downloadOnly`` is for Cancel download and Delete download: a model that was here before the download stays. */
export async function deleteMusicDownload(repo: string, downloadOnly = false): Promise<DeleteDownloadResult> {
  return (await request<{ result: DeleteDownloadResult }>("POST", "/api/music/download/delete", { repo, downloadOnly })).result;
}
