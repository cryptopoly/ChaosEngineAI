import { invoke, isTauri } from "@tauri-apps/api/core";
import { memoryRefusalText } from "../utils/memoryRefusal";
import { friendlyValidationDetail } from "./validationErrors";
import type {
  AppSettings,
  BenchmarkRunPayload,
  BenchmarkRunResponse,
  ChatSession,
  ConvertModelPayload,
  ConvertModelResponse,
  CreateSessionResponse,
  GenerationProgressSnapshot,
  GeneratePayload,
  GenerateResponse,
  ImageCatalogResponse,
  ImageGenerationPayload,
  ImageGenerationResponse,
  ImageOutputArtifact,
  ImageRuntimeStatus,
  VoiceLibraryItem,
  LoadModelPayload,
  ModelFamily,
  PreviewMetrics,
  RuntimeStatus,
  SettingsUpdateResponse,
  TauriBackendInfo,
  UpdateSettingsPayload,
  UpdateSessionPayload,
  VideoCatalogResponse,
  VideoGenerationPayload,
  VideoGenerationResponse,
  VideoOutputArtifact,
  VideoRuntimeStatus,
} from "../types";

const DEFAULT_API_BASE = (import.meta.env.VITE_CHAOSENGINE_API_BASE as string | undefined) ?? "http://127.0.0.1:8876";
const CONFIGURED_API_TOKEN = ((import.meta.env.VITE_CHAOSENGINE_API_TOKEN as string | undefined) ?? "").trim() || null;
let apiBasePromise: Promise<string> | null = null;
let apiTokenPromise: Promise<string | null> | null = null;
let tauriBackendInfoPromise: Promise<TauriBackendInfo | null> | null = null;

function resetBackendRuntimeCache() {
  apiBasePromise = null;
  apiTokenPromise = null;
  tauriBackendInfoPromise = null;
}

export async function getTauriBackendInfo(force = false): Promise<TauriBackendInfo | null> {
  if (!isTauri()) {
    return null;
  }
  if (force) {
    tauriBackendInfoPromise = null;
  }
  if (!tauriBackendInfoPromise) {
    tauriBackendInfoPromise = invoke<TauriBackendInfo>("backend_runtime_info").catch(() => null);
  }
  const info = await tauriBackendInfoPromise;
  // The shell can move the sidecar to another port after its first reply (the
  // preferred one was taken, or it had not read the saved one yet). Keep the
  // cached API base in step so later requests do not keep hitting the old one.
  if (force && info?.apiBase && apiBasePromise && !import.meta.env.VITE_CHAOSENGINE_API_BASE) {
    apiBasePromise = Promise.resolve(info.apiBase);
  }
  return info;
}

export async function resolveApiBase(): Promise<string> {
  if (import.meta.env.VITE_CHAOSENGINE_API_BASE) {
    return DEFAULT_API_BASE;
  }
  if (!apiBasePromise) {
    apiBasePromise = getTauriBackendInfo().then((info) => info?.apiBase ?? DEFAULT_API_BASE);
  }
  return apiBasePromise;
}

async function fetchSessionToken(apiBase: string): Promise<string | null> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 5000);
  try {
    const response = await fetch(`${apiBase}/api/auth/session`, {
      signal: controller.signal,
    });
    if (!response.ok) {
      return null;
    }
    const payload = (await response.json()) as { apiToken?: unknown };
    return typeof payload.apiToken === "string" ? payload.apiToken : null;
  } catch {
    return null;
  } finally {
    clearTimeout(timer);
  }
}

// FU-195: a dev page built with VITE_CHAOSENGINE_API_TOKEN keeps that token after the backend restarts with
// another one, so every request answered 401 until vite was restarted. On a 401 (the forced read) the page
// asks the backend for its session token once; when that differs, it uses it from then on, like the packaged
// app does. The packaged app sets no build-time token and never takes this branch.
let configuredTokenReplaced = false;

export async function resolveApiToken(force = false): Promise<string | null> {
  if (CONFIGURED_API_TOKEN && !configuredTokenReplaced) {
    if (!force) {
      return CONFIGURED_API_TOKEN;
    }
    const fresh = await fetchSessionToken(await resolveApiBase());
    if (!fresh || fresh === CONFIGURED_API_TOKEN) {
      return CONFIGURED_API_TOKEN;
    }
    apiTokenPromise = Promise.resolve(fresh);
    if (!configuredTokenReplaced) {  // several polls can be refused at once: say it once
      configuredTokenReplaced = true;
      console.warn(
        "The backend's API token changed (it restarted), so this page now uses its session token. "
          + "Restart vite with the new VITE_CHAOSENGINE_API_TOKEN to silence this.",
      );
    }
    return fresh;
  }
  if (force) {
    apiTokenPromise = null;
    if (isTauri()) {
      tauriBackendInfoPromise = null;
    }
  }
  if (!apiTokenPromise) {
    const attempt: { self: Promise<string | null> | null } = { self: null };
    attempt.self = (async () => {
      const apiBase = await resolveApiBase();
      if (force) {
        const fresh = await fetchSessionToken(apiBase);
        if (fresh) return fresh;
      }

      const info = await getTauriBackendInfo(force);
      if (info?.apiToken) {
        return info.apiToken;
      }
      const token = await fetchSessionToken(apiBase);
      // Don't cache a negative result. If the token fetch failed (backend
      // still starting, transient network error), leave the cache empty
      // so the next caller can try again. Caching null here poisons every
      // subsequent request until the user quits the app.
      if (token === null && apiTokenPromise === attempt.self) {
        apiTokenPromise = null;
      }
      return token;
    })();
    apiTokenPromise = attempt.self;
  }
  return apiTokenPromise;
}

function withAuthHeaders(headers: HeadersInit | undefined, apiToken: string | null): Headers {
  const merged = new Headers(headers ?? {});
  if (apiToken) {
    merged.set("Authorization", `Bearer ${apiToken}`);
  }
  return merged;
}

export async function readErrorDetail(response: Response, fallback: string): Promise<string> {
  let detail = fallback;
  try {
    const errorBody = await response.json();
    // FU-042: prefer the ``localized`` field from the FastAPI
    // ``localized_detail(...)`` envelope when present.  Envelope shape:
    // ``{detail: {message, localized, locale, errorKey?}}``.  When the
    // backend route hasn't been migrated yet, ``detail`` is still a
    // plain string and the legacy branch below handles it.
    if (
      errorBody?.detail
      && typeof errorBody.detail === "object"
      && !Array.isArray(errorBody.detail)
    ) {
      const env = errorBody.detail as Record<string, unknown>;
      const refused = memoryRefusalText(env.say);
      if (refused) {
        detail = refused;
      } else if (typeof env.localized === "string" && env.localized) {
        detail = env.localized;
      } else if (typeof env.message === "string" && env.message) {
        detail = env.message;
      } else {
        detail = JSON.stringify(errorBody.detail);
      }
    } else if (friendlyValidationDetail(errorBody?.detail)) {
      detail = friendlyValidationDetail(errorBody.detail) as string;
    } else if (errorBody?.detail) {
      detail = typeof errorBody.detail === "string" ? errorBody.detail : JSON.stringify(errorBody.detail);
    } else if (errorBody?.error) {
      detail = typeof errorBody.error === "string" ? errorBody.error : JSON.stringify(errorBody.error);
    } else if (errorBody?.message) {
      detail = typeof errorBody.message === "string" ? errorBody.message : JSON.stringify(errorBody.message);
    }
  } catch {
    try {
      const text = await response.text();
      if (text) {
        detail = text.slice(0, 500);
      }
    } catch {
      // ignore non-JSON/non-text error responses
    }
  }
  return detail;
}

export async function apiFetch(
  path: string,
  init: RequestInit = {},
  options: { includeAuth?: boolean; retryUnauthorized?: boolean } = {},
): Promise<Response> {
  const { includeAuth = true, retryUnauthorized = true } = options;
  const apiBase = await resolveApiBase();
  const apiToken = includeAuth ? await resolveApiToken() : null;
  const response = await fetch(`${apiBase}${path}`, {
    ...init,
    headers: withAuthHeaders(init.headers, apiToken),
  });
  if (includeAuth && retryUnauthorized && response.status === 401) {
    resetBackendRuntimeCache();
    const retryBase = await resolveApiBase();
    // force=true makes resolveApiToken bypass Rust's potentially stale
    // cache and re-read from /api/auth/session directly.
    const retryToken = await resolveApiToken(true);
    return await fetch(`${retryBase}${path}`, {
      ...init,
      headers: withAuthHeaders(init.headers, retryToken),
    });
  }
  return response;
}

export async function fetchJson<T>(
  path: string,
  timeoutMs = 15000,
  options: { includeAuth?: boolean; accept?: string } = {},
): Promise<T> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  const headers = options.accept ? { Accept: options.accept } : undefined;
  try {
    const response = await apiFetch(path, { signal: controller.signal, headers }, options);
    if (!response.ok) {
      const detail = await readErrorDetail(response, `Request failed with status ${response.status}`);
      throw new Error(detail);
    }
    return (await response.json()) as T;
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      throw new Error(`Request to ${path} timed out after ${Math.round(timeoutMs / 1000)}s`);
    }
    throw err;
  } finally {
    clearTimeout(timer);
  }
}

export async function postJson<T>(path: string, body?: object, timeoutMs: number | null = 120000, externalSignal?: AbortSignal): Promise<T> {
  return await sendJson<T>("POST", path, body, timeoutMs, externalSignal);
}

export async function patchJson<T>(path: string, body?: object, timeoutMs: number | null = 120000, externalSignal?: AbortSignal): Promise<T> {
  return await sendJson<T>("PATCH", path, body, timeoutMs, externalSignal);
}

export async function deleteJson<T>(path: string, body?: object, timeoutMs: number | null = 120000, externalSignal?: AbortSignal): Promise<T> {
  return await sendJson<T>("DELETE", path, body, timeoutMs, externalSignal);
}

async function sendJson<T>(method: "POST" | "PATCH" | "DELETE", path: string, body?: object, timeoutMs: number | null = 120000, externalSignal?: AbortSignal): Promise<T> {
  const controller = new AbortController();
  // `timeoutMs: null` (or 0) means no client-side timeout — used for
  // model loads where the backend drives its own long ceiling and we
  // never want the frontend to give up ahead of it.
  const timer =
    timeoutMs && timeoutMs > 0
      ? setTimeout(() => controller.abort(), timeoutMs)
      : null;
  // Chain caller-supplied `externalSignal` into the internal controller
  // so callers can cancel long-running requests (e.g. an in-flight
  // benchmark) without losing the timeout-vs-user-abort distinction.
  if (externalSignal) {
    if (externalSignal.aborted) {
      controller.abort();
    } else {
      externalSignal.addEventListener("abort", () => controller.abort(), { once: true });
    }
  }
  let response: Response;
  try {
    response = await apiFetch(path, {
      method,
      headers: {
        "Content-Type": "application/json",
      },
      body: body ? JSON.stringify(body) : undefined,
      signal: controller.signal,
    });
  } catch (err) {
    if (timer) clearTimeout(timer);
    if (err instanceof DOMException && err.name === "AbortError") {
      if (externalSignal?.aborted) throw new Error("Request cancelled");
      if (timer) throw new Error(`Request to ${path} timed out after ${Math.round((timeoutMs ?? 0) / 1000)}s`);
    }
    throw err;
  }
  if (!response.ok) {
    const detail = await readErrorDetail(response, `Request failed with status ${response.status}`);
    throw new Error(detail);
  }
  if (timer) clearTimeout(timer);
  return (await response.json()) as T;
}

export async function checkBackend(): Promise<boolean> {
  try {
    await fetchJson("/api/health", 15000, { includeAuth: false });
    return true;
  } catch {
    try {
      await fetchJson("/api/auth/session", 5000, { includeAuth: false });
      return true;
    } catch {
      return false;
    }
  }
}

export interface GpuStatus {
  platform: string;
  nvidiaGpuDetected: boolean;
  torchImported: boolean;
  torchCudaAvailable: boolean;
  torchMpsAvailable: boolean;
  cpuFallbackWarning: boolean;
  recommendation: string | null;
}

export async function getGpuStatus(): Promise<GpuStatus> {
  return await fetchJson<GpuStatus>("/api/system/gpu-status", 15000, { includeAuth: false });
}

export async function getSettings(): Promise<AppSettings> {
  const result = await fetchJson<{ settings: AppSettings }>("/api/settings");
  return result.settings;
}

export async function updateSettings(payload: UpdateSettingsPayload): Promise<SettingsUpdateResponse> {
  return await patchJson<SettingsUpdateResponse>("/api/settings", payload);
}













export interface ModelMemoryCheck {
  verdict: "fits" | "tight" | "may_not_fit";
  neededGb: number;
  availableGb: number;
  freeGb: number;
  reclaimableGb: number;
  cacheGb: number;
  archSource: string;
  message: string | null;
  /** Expert layers llama.cpp's --fit will move to system RAM though a smaller count was picked. */
  fitMovesExperts?: number;
}

/** Advisory load-time check: will this chat model fit in the memory that is
 * free or can be freed right now? ``null`` when the check itself fails. */
export async function checkModelMemory(options: {
  weightsGb: number;
  contextTokens: number;
  bits: number;
  fp16Layers: number;
  strategy: string;
  paramsB: number;
  numLayers: number;
  numHeads: number;
  numKvHeads: number;
  hiddenSize: number;
  modelPath?: string | null;
  modelRepo?: string | null;
  speculative?: boolean;
  /** The expert count picked for this model; null or absent is Automatic. */
  moeCpuLayers?: number | null;
  /** Vision on: the GGUF's projector loads on the card too. */
  vision?: boolean;
  /** Fit in memory: with it off, llama.cpp moves nothing to system RAM on its own (default on). */
  fit?: boolean;
}): Promise<ModelMemoryCheck | null> {
  const search = new URLSearchParams({
    weights_gb: String(options.weightsGb),
    context_tokens: String(options.contextTokens),
    bits: String(options.bits),
    fp16_layers: String(options.fp16Layers),
    strategy: options.strategy,
    params_b: String(Math.max(0.5, options.paramsB)),
    num_layers: String(options.numLayers),
    num_heads: String(options.numHeads),
    num_kv_heads: String(options.numKvHeads),
    hidden_size: String(options.hiddenSize),
  });
  if (options.modelPath) search.set("model_path", options.modelPath);
  if (options.modelRepo) search.set("model_repo", options.modelRepo);
  if (options.speculative) search.set("speculative", "true");
  if (options.vision) search.set("vision", "true");
  if (options.fit === false) search.set("fit", "false");
  if (options.moeCpuLayers != null) search.set("moe_cpu_layers", String(options.moeCpuLayers));
  try {
    return await fetchJson<ModelMemoryCheck>(`/api/models/memory-check?${search.toString()}`, 15000);
  } catch {
    return null;
  }
}

export async function getCachePreview(options: {
  bits: number;
  fp16Layers: number;
  numLayers: number;
  numHeads: number;
  numKvHeads?: number;
  hiddenSize: number;
  contextTokens: number;
  paramsB: number;
  strategy?: string;
  /** Local model folder or file; the backend reads its real attention layout. */
  modelPath?: string | null;
  /** Hugging Face repo id; used when the repo is already downloaded. */
  modelRepo?: string | null;
  /** Weights size on disk, for the bandwidth-based speed estimate. */
  weightsGb?: number | null;
  /** Speculative decoding is on: the drafter sidecar the loader adds is counted on the card. */
  speculative?: boolean;
  /** Vision on: the GGUF's projector loads on the card too. */
  vision?: boolean;
}): Promise<PreviewMetrics> {
  const search = new URLSearchParams({
    bits: String(options.bits),
    fp16_layers: String(options.fp16Layers),
    num_layers: String(options.numLayers),
    num_heads: String(options.numHeads),
    hidden_size: String(options.hiddenSize),
    context_tokens: String(options.contextTokens),
    params_b: String(options.paramsB),
  });
  if (options.numKvHeads && options.numKvHeads > 0) {
    search.set("num_kv_heads", String(options.numKvHeads));
  }
  if (options.strategy) {
    search.set("strategy", options.strategy);
  }
  if (options.modelPath) {
    search.set("model_path", options.modelPath);
  }
  if (options.modelRepo) {
    search.set("model_repo", options.modelRepo);
  }
  if (options.weightsGb && options.weightsGb > 0) {
    search.set("weights_gb", String(options.weightsGb));
  }
  if (options.speculative) search.set("speculative", "true");
  if (options.vision) search.set("vision", "true");

  // Before the first workspace answer the model shape is all zeros. The backend refuses that (422), so
  // every launch logged a failed request; the answer is the same fallback, without the round trip.
  const hasShape = options.numLayers >= 1 && options.numHeads >= 1 && options.hiddenSize >= 1;
  try {
    if (!hasShape) throw new Error("no model shape yet");
    return await fetchJson<PreviewMetrics>(`/api/cache/preview?${search.toString()}`);
  } catch {
    return {
      bits: options.bits,
      fp16Layers: options.fp16Layers,
      numLayers: options.numLayers,
      numHeads: options.numHeads,
      numKvHeads: options.numKvHeads ?? options.numHeads,
      hiddenSize: options.hiddenSize,
      contextTokens: options.contextTokens,
      paramsB: options.paramsB,
      baselineCacheGb: 0,
      optimizedCacheGb: 0,
      compressionRatio: 0,
      estimatedTokS: 0,
      speedRatio: 0,
      qualityPercent: 0,
      diskSizeGb: 0,
      archSource: "estimate",
      summary: "Cache preview unavailable \u2014 connect the backend to calculate machine-specific estimates.",
    };
  }
}

































export async function openHtmlChallengeFile(path: string): Promise<void> {
  await postJson<{ opened: string }>("/api/chat/html-challenges/open-file", { path });
}



export async function shutdownServer(): Promise<void> {
  await postJson<{ status: string }>("/api/server/shutdown");
}


export async function stopManagedBackend(): Promise<TauriBackendInfo | null> {
  if (!isTauri()) {
    return null;
  }
  resetBackendRuntimeCache();
  const info = await invoke<TauriBackendInfo>("stop_backend_sidecar").catch(() => null);
  tauriBackendInfoPromise = Promise.resolve(info);
  apiBasePromise = Promise.resolve(info?.apiBase ?? DEFAULT_API_BASE);
  apiTokenPromise = Promise.resolve(info?.apiToken ?? null);
  return info;
}

export async function restartManagedBackend(): Promise<TauriBackendInfo | null> {
  if (!isTauri()) {
    return null;
  }
  resetBackendRuntimeCache();
  const info = await invoke<TauriBackendInfo>("restart_backend_sidecar").catch(() => null);
  tauriBackendInfoPromise = Promise.resolve(info);
  apiBasePromise = Promise.resolve(info?.apiBase ?? DEFAULT_API_BASE);
  apiTokenPromise = Promise.resolve(info?.apiToken ?? null);
  return info;
}

// ---------------------------------------------------------------------------
// Domain re-exports — extracted in v0.8.0 Phase 2 to keep this facade thin.
// ---------------------------------------------------------------------------

export {
  cancelImageDownload,
  cancelImageGeneration,
  getImageUpscaleStatus,
  upscaleImage,
  deleteImageDownload,
  deleteImageOutput,
  downloadImageModel,
  generateImage,
  getImageCatalog,
  getImageDownloadStatus,
  getImageGenerationProgress,
  getImageOutputs,
  fetchImagePreviewBlobUrl,
  getImageMissingPictures,
  getFinishedJobCount,
  getImageRuntime,
  preloadImageModel,
  unloadImageModel,
} from "./image";
export type { ImagePreviewSize } from "./image";

export {
  cancelVideoDownload,
  cancelVideoGeneration,
  deleteVideoDownload,
  deleteVideoOutput,
  downloadVideoModel,
  fetchVideoOutputBlobUrl,
  getVideoMissingPictures,
  fetchVideoPosterBlobUrl,
  generateVideo,
  getMlxVideoRuntime,
  getVideoCatalog,
  getVideoDownloadStatus,
  getVideoGenerationProgress,
  getVideoOutputs,
  getVideoRuntime,
  preloadVideoModel,
  unloadVideoModel,
} from "./video";

export {
  checkTorchUpgradeAvailable,
  checkTurboUpdate,
  fetchGpuBundleInfo,
  getGpuBundleStatus,
  getMtplxInstallStatus,
  getMtplxStatus,
  getEmbeddingModelInstallStatus,
  getRagStatus,
  getLipSyncScoreStatus,
  getLlamaCudaInstallStatus,
  getLlamaCudaStatus,
  getLtx2InstallStatus,
  getLtx2Status,
  getMfluxInstallStatus,
  getMfluxStatus,
  getTensorfoldInstallStatus,
  getTensorfoldStatus,
  getTorchUpgradeStatus,
  getVllmInstallStatus,
  getVllmStatus,
  getVllmWslInstallStatus,
  getWanInstallStatus,
  getWanInventory,
  installCudaTorch,
  installPipPackage,
  installSystemPackage,
  runSystemInstall,
  startSystemInstall,
  getSystemInstallStatus,
  cancelSystemInstall,
  refreshCapabilities,
  startEmbeddingModelInstall,
  startGpuBundleInstall,
  startLipSyncScoreInstall,
  startLlamaCudaInstall,
  startLtx2Install,
  startMfluxInstall,
  startMtplxInstall,
  startTensorfoldInstall,
  getSplashStatus,
  setSplashEnabled,
  startSplashInstall,
  getSplashInstallStatus,
  startTorchUpgrade,
  startVllmInstall,
  startVllmWslInstall,
  startWanInstall,
} from "./setup";
export type {
  CudaTorchInstallAttempt,
  CudaTorchInstallResult,
  EmbeddingInstallJobState,
  GpuBundleAttempt,
  GpuBundleInfo,
  GpuBundleJobState,
  GpuBundlePackage,
  InstallResult,
  SystemInstallJob,
  LipSyncScoreJob,
  LipSyncScoreStatus,
  MtplxAttempt,
  MtplxJobState,
  MtplxStatus,
  RagStatus,
  TensorfoldAttempt,
  TensorfoldExtra,
  Ltx2JobState,
  LlamaCudaJobState,
  LlamaCudaStatus,
  Ltx2Status,
  MfluxJobState,
  MfluxStatus,
  TensorfoldJobState,
  TensorfoldStatus,
  TensorfoldFamilyReport,
  SplashStatus,
  SplashJobState,
  TorchUpgradeAttempt,
  TorchUpgradeAvailability,
  TorchUpgradeJobState,
  TorchUpgradeType,
  TorchUpgradeUnavailableReason,
  TurboUpdateInfo,
  VllmJobState,
  VllmStatus,
  VllmWslAttempt,
  VllmWslJobState,
  WanConvertStatusFields,
  WanInstallAttempt,
  WanInstallJobState,
  WanInventory,
  WanInventoryItem,
} from "./setup";

export {
  fetchDiagnosticsLogTail,
  fetchDiagnosticsSnapshot,
  deleteHfRepo,
  fetchStorageChildren,
  fetchStorageTop,
  getModelMoveStatus,
  getAgentAccess,
  getStorageSettings,
  reextractRuntime,
  updateAgentAccess,
  startModelMove,
  updateHfCachePath,
  updateSharedModelsDir,
} from "./admin";
export type {
  AgentAccess,
  DiagnosticsLogTail,
  DiagnosticsSnapshot,
  ModelMoveJobState,
  ReextractRuntimeResult,
  StorageSettingsSnapshot,
  StorageTopEntry,
  StorageTopResponse,
  UpdateStoragePathResult,
} from "./admin";

export { getWorkspace } from "./workspace";
export {
  addMessageVariant,
  cancelChatGeneration,
  cancelStudioJob,
  createSession,
  decideStudioPlan,
  priceStudioRender,
  delveMessage,
  deleteSession,
  deleteSessionDocument,
  fetchBusyAdvice,
  fetchStudioJob,
  fetchStudioJobMedia,
  fetchStudioTurn,
  forkChatSession,
  generateChat,
  generateChatStream,
  getChat,
  listSessionDocuments,
  searchChats,
  updateSession,
  uploadSessionDocument,
} from "./chat";
export type {
  ChatStreamPhase,
  ReplyFailure,
  SessionDocument,
  StreamCallbacks,
  KeepGoingGrant,
  StudioPlanDecisionBody,
  StudioPrice,
  StudioTurn,
} from "./chat";

export {
  cancelDownload,
  cancelBenchmark,
  getBenchmarkProgress,
  getConversionProgress,
  cancelConversion,
  convertModel,
  deleteModelDownload,
  deleteModelPath,
  downloadModel,
  getDownloadStatus,
  importModel,
  linkToSharedFolder,
  searchHub,
  getHubRepo,
  getHubReadme,
  cancelModelLoad,
  loadModel,
  resolveHfModel,
  scanImportableModels,
  revealModelPath,
  openMediaFile,
  runBenchmark,
  deleteBenchmark,
  stopIdleModelProcesses,
  stopModelProcess,
  unloadModel,
} from "./models";
export type {
  DeleteDownloadResult,
  DownloadStatus,
  ImportableModel,
  ImportScanResult,
  ResolvedHfModel,
} from "./models";

export {
  getVoiceRuntime,
  transcribeAudio,
  synthesizeSpeech,
  getLibrary,
  getLibraryItem,
  updateLibraryItem,
  deleteLibraryItems,
  saveSpeech,
  getLibraryAudio,
  encodeMp3,
  transcribeBlob,
  speakStream,
  speakVoice,
  cancelSpeak,
  getVoices,
  getVoiceModels,
  detectSpeech,
  getVoiceSettings,
  saveVoiceSettings,
  startVoiceInstall,
  getVoiceInstallStatus,
  cancelVoiceInstall,
  stopVoiceWorker,
  deleteSttModel,
  removeVoiceExtra,
  uninstallVoiceRuntime,
  VoiceApiError,
  readVoiceError,
  parseVoiceErrorInfo,
} from "./voice";
export type { TranscribeOptions, TranscribeResult, SpokenSentence, SpeechUse } from "./voice";

export {
  MusicApiError,
  cancelMusicDownload,
  cancelMusicGeneration,
  cancelMusicInstall,
  cancelMusicWeightCopy,
  cancelAceMusicInstall,
  cancelSoundInstall,
  deleteMusicDownload,
  deleteMusicLibraryItems,
  downloadMusicModel,
  estimateMusicRun,
  fetchMusicAudioBlob,
  generateMusic,
  generateSound,
  getMusicCatalog,
  getMusicDownloadStatus,
  getMusicInstallStatus,
  getMusicLibrary,
  getMusicLibraryItem,
  getMusicProgress,
  getMusicRuntime,
  getMusicSettings,
  getMusicWeightCopyStatus,
  getAceMusicInstallStatus,
  getSoundInstallStatus,
  musicAudioPath,
  preloadMusicModel,
  saveMusicEmbedTag,
  saveMusicSettings,
  startMusicInstall,
  startMusicWeightCopy,
  startAceMusicInstall,
  startSoundInstall,
  unloadMusicModel,
  updateMusicLibraryItem,
} from "./music";

export {
  cancelStoryboardBatch,
  cancelStoryboardRender,
  createStoryboardProject,
  deleteStoryboardProject,
  exportStoryboardBundle,
  exportStoryboardCaptions,
  exportStoryboardOtio,
  fetchStoryboardColourFrame,
  fetchStoryboardFileBlobUrl,
  fetchStoryboardFileSize,
  fetchStoryboardSamplePosterUrl,
  getStoryboardSample,
  installStoryboardSample,
  getStoryboardBatch,
  getStoryboardColour,
  getStoryboardGuide,
  getStoryboardPeaks,
  getStoryboardProject,
  generateStoryboardCaptions,
  getStoryboardRender,
  importStoryboardBundle,
  uploadStoryboardPicture,
  uploadStoryboardMedia,
  saveStoryboardVariant,
  getStoryboardProxies,
  estimateStoryboardBatch,
  listStoryboardProjects,
  parseRevisionConflict,
  pauseStoryboardBatch,
  redoStoryboard,
  requestStoryboardCandidates,
  resumeStoryboardBatch,
  runStoryboardOp,
  startStoryboardBatch,
  startStoryboardRender,
  StoryboardApiError,
  StoryboardRevisionConflict,
  storyboardFilePath,
  storyboardOps,
  undoStoryboard,
} from "./storyboard";

export {
  cancelFfmpegDownload,
  chooseFfmpegFile,
  getFfmpegJob,
  getFfmpegStatus,
  removeFfmpegDownload,
  startFfmpegDownload,
} from "./ffmpeg";
export type { FfmpegJob, FfmpegPin, FfmpegStatus } from "./ffmpeg";

export {
  cancelVideoUpscaleJob,
  cancelVideoUpscaleQualityInstall,
  fetchVideoUpscaleFileUrl,
  fetchVideoUpscaleFrameUrl,
  getVideoUpscaleAddonStatus,
  getVideoUpscaleJob,
  getVideoUpscaleModels,
  getVideoUpscaleQualityStatus,
  listVideoUpscaleJobs,
  probeVideoUpscaleInput,
  resumeVideoUpscaleJob,
  startVideoUpscale,
  startVideoUpscaleInstall,
  startVideoUpscaleQualityInstall,
} from "./videoUpscale";
export type {
  VideoUpscaleAddonModel,
  VideoUpscaleAddonStatus,
  VideoUpscaleInstallJob,
  VideoUpscaleInstallPhase,
  VideoUpscaleFrameSide,
  VideoUpscaleJob,
  VideoUpscaleModel,
  VideoUpscaleModels,
  VideoUpscaleProbe,
  VideoUpscaleQualityFit,
  VideoUpscaleQualityModel,
  VideoUpscaleQualityStatus,
  VideoUpscaleRequest,
  VideoUpscaleState,
} from "./videoUpscale";
