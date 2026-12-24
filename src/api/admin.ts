/**
 * Admin / diagnostics / storage API endpoints.
 *
 * Two clusters surfaced in Settings:
 *
 * - **Diagnostics** — structured snapshot dump (OS, hardware, runtime
 *   paths, GPU state, env vars, log tail) for one-click clipboard
 *   sharing in support threads. Plus the runtime re-extraction action.
 * - **Storage** — HF cache path config + the background move job that
 *   relocates ``~/.cache/huggingface`` to a different drive.
 *
 * Re-exported from ``./index`` so existing
 * ``import { fetchDiagnosticsSnapshot } from "../api"`` paths keep
 * working.
 *
 * Extracted from ``api.ts`` as part of the v0.8.0 refactor.
 */

import { fetchJson, postJson } from "./index";
import type { SettingsUpdateResponse } from "../types";

// ---------------------------------------------------------------------------
// Diagnostics snapshot
// ---------------------------------------------------------------------------

export interface DiagnosticsSnapshot {
  generatedAt: number;
  app: {
    appVersion: string;
    workspaceRoot: string;
    /** The home folder as paths name it, for a copy that others read. */
    homeFolders?: string[];
    logCount: number;
    activeRequests: number;
    requestsServed: number;
  };
  os: Record<string, unknown>;
  hardware: {
    cpu: Record<string, unknown>;
    memory: Record<string, number | null | undefined>;
    swap: Record<string, number | null | undefined>;
    disks: Array<Record<string, unknown>>;
    gpu: Record<string, unknown>;
    error?: string;
  };
  python: {
    executable: string;
    version: string | null;
    versionTuple: number[];
    implementation: string;
    prefix: string;
    basePrefix: string;
    platform: string;
    sysPath: string[];
    cwd: string | null;
  };
  runtime: {
    engineName: string | null;
    engineLabel: string | null;
    loadedModel: Record<string, unknown> | null;
    warmPoolCount: number | null;
    llamaServerPath: string | null;
    llamaServerTurboPath: string | null;
    llamaCliPath: string | null;
  };
  gpu: {
    torchFindSpec: boolean;
    diffusersFindSpec: boolean;
    accelerateFindSpec: boolean;
    transformersFindSpec: boolean;
    imageioFindSpec: boolean;
    ffmpegFindSpec: boolean;
    sentencepieceFindSpec: boolean;
    tiktokenFindSpec: boolean;
    protobufFindSpec: boolean;
    ftfyFindSpec: boolean;
    torchSubprocess: Record<string, unknown> | null;
  };
  extras: {
    path: string;
    exists: boolean;
    freeBytes: number | null;
    sizeBytes: number | null;
    topLevelEntries: string[];
    error?: string;
  };
  environment: Record<string, string | null>;
  logs: {
    path: string | null;
    tailLines: string[];
  };
}

export interface ReextractRuntimeResult {
  path: string | null;
  deleted: boolean;
  error: string | null;
}

export async function fetchDiagnosticsSnapshot(): Promise<DiagnosticsSnapshot> {
  // 60s timeout — the snapshot fires a torch-probe subprocess and disk
  // scans, which on a slow NTFS volume can add a few seconds. Plenty of
  // headroom beyond the typical ~500ms.
  return await fetchJson<DiagnosticsSnapshot>("/api/diagnostics/snapshot", 60000);
}

export async function reextractRuntime(): Promise<ReextractRuntimeResult> {
  return await postJson<ReextractRuntimeResult>("/api/diagnostics/reextract-runtime", {}, 30000);
}

export interface StorageTopEntry {
  path: string;
  repoLabel: string;
  sizeBytes: number;
  sizeGb: number | null;
  sourceKind: string;
  lastModified: number;
  expandable?: boolean;
  deletable?: boolean;
  /** Set for a cached Hugging Face repo: deleted through the cache API, not by path. */
  hfRepo?: string | null;
}

export interface StorageTopResponse {
  entries: StorageTopEntry[];
  totalBytes: number;
  totalGb: number | null;
  scannedDirectories: string[];
}

export async function fetchStorageTop(limit = 20): Promise<StorageTopResponse> {
  // FU-055: walks every enabled model dir → can take a few seconds on big
  // HF caches (997 GB across 14 repos on the dev box ≈ 4 s with cycle
  // protection). 30 s timeout is enough headroom for a TB-scale scan.
  return await fetchJson<StorageTopResponse>(
    `/api/diagnostics/storage-top?limit=${encodeURIComponent(limit)}&_=${Date.now()}`,
    30000,
  );
}

export async function deleteHfRepo(repo: string): Promise<{ deleted: string; freedBytes: number }> {
  return await postJson<{ deleted: string; freedBytes: number }>("/api/diagnostics/hf-repo/delete", { repo });
}

export async function fetchStorageChildren(path: string): Promise<StorageTopEntry[]> {
  const res = await fetchJson<{ entries: StorageTopEntry[] }>(
    `/api/diagnostics/storage-children?path=${encodeURIComponent(path)}&_=${Date.now()}`,
    30000,
  );
  return res.entries;
}

// ---------------------------------------------------------------------------
// HF cache storage settings + background model-move job
// ---------------------------------------------------------------------------

export interface ModelMoveJobState {
  id: string;
  phase: "idle" | "preflight" | "copying" | "verifying" | "saving" | "cleanup" | "done" | "cancelled" | "error";
  message: string;
  sourcePath: string | null;
  destinationPath: string | null;
  bytesTotal: number;
  bytesCopied: number;
  percent: number;
  filesTotal: number;
  filesCopied: number;
  currentEntry: string | null;
  error: string | null;
  errorCode: "noSpace" | "changed" | "conflict" | "noLinks" | "other" | null;
  /** The old copies are deleted once the new ones are checked. */
  deleteSource: boolean;
  /** Old copies that were to be deleted and were not: changed since, or in use. */
  leftBehind: string[];
  /** What else the old folder holds. It is not from Hugging Face, so it was neither copied nor deleted. */
  notMoved: string[];
  startedAt: number;
  finishedAt: number;
  done: boolean;
}

export interface StorageSettingsSnapshot {
  configuredPath: string;
  effectivePath: string;
  effectiveHubPath: string;
  defaultPath: string;
  lmstudioDir?: string;
  currentHubSizeBytes: number;
  /** There are models that a move would take along; the folder can hold other files. */
  hasModels: boolean;
  /** Nothing is chosen, or the default folder is. */
  usesDefault: boolean;
  currentFreeBytes: number | null;
  moveJob: ModelMoveJobState;
  /** A model folder was chosen or cleared that only the next start of the backend uses. */
  restartRequired?: boolean;
}

export interface UpdateStoragePathResult {
  configuredPath: string;
  effectivePath: string;
  restartRequired: boolean;
}

export async function getStorageSettings(): Promise<StorageSettingsSnapshot> {
  return await fetchJson<StorageSettingsSnapshot>("/api/settings/storage", 15000);
}

export async function updateHfCachePath(path: string): Promise<UpdateStoragePathResult> {
  return await postJson<UpdateStoragePathResult>(
    "/api/settings/storage",
    { hfCachePath: path },
    20000,
  );
}

export async function updateSharedModelsDir(path: string): Promise<{ lmstudioDir: string }> {
  return await postJson<{ lmstudioDir: string }>("/api/settings/lmstudio-dir", { path }, 20000);
}

export async function startModelMove(
  destinationPath: string,
  deleteSourceAfter: boolean,
): Promise<ModelMoveJobState> {
  // No client-side timeout — the move worker runs in a background thread,
  // the POST itself returns immediately with the initial state. Status is
  // polled via getModelMoveStatus. 30s is plenty for the spawn handshake.
  return await postJson<ModelMoveJobState>(
    "/api/settings/storage/move",
    { destinationPath, deleteSourceAfter },
    30000,
  );
}

export async function getModelMoveStatus(): Promise<ModelMoveJobState> {
  return await fetchJson<ModelMoveJobState>("/api/settings/storage/move/status", 10000);
}

/** Stop a running move; nothing is deleted. */
export async function cancelModelMove(): Promise<{ cancelled: boolean; moveJob: ModelMoveJobState }> {
  return await postJson("/api/settings/storage/move/cancel", {}, 10000);
}

// ---------------------------------------------------------------------------
// Data folder (chats, settings, documents, film projects)
// ---------------------------------------------------------------------------

export interface DataFolderCheck {
  path: string;
  currentPath: string;
  inUse: boolean;
  /** App data the folder holds already; ``isAppData`` is false for another program's files under the same names. */
  existing: { items: string[]; chats: number; isAppData: boolean } | null;
  /** Film projects there that are not the user's current ones. The app will show them beside those. */
  filmProjects: number;
}

export interface DataFolderChange {
  restartRequired: boolean;
  migrationSummary: NonNullable<SettingsUpdateResponse["migrationSummary"]> | null;
}

export type DataNotice =
  | { id: string; kind: "unreadable" | "busy"; file: string; path: string }
  | { id: string; kind: "missingFolder" | "missingModelFolder" | "unfinishedMove" | "oldModels"; path: string }
  | { id: string; kind: "manyChats"; count: number };

export interface StorageNotices {
  /** ``nextPath``: the folder chosen for the next start, when it is another one; ``nextBringsChats`` says whether
   *  chats written until then go along (not when the data already there was chosen). */
  dataFolder: { path: string; isDefault: boolean; nextPath: string | null; nextBringsChats: boolean };
  notices: DataNotice[];
}

/** What choosing this folder ("" for the default one) means, before anything is copied. */
export async function checkDataFolder(path: string): Promise<DataFolderCheck> {
  return await postJson<DataFolderCheck>("/api/settings/storage/data-folder/check", { path }, 60000);
}

/** Copy the user's data to a folder and use it from the next start. ``keep`` says which data wins when it holds some. */
export async function changeDataFolder(path: string, keep: "current" | "existing" | null): Promise<DataFolderChange> {
  // Film projects are copied with their clips, which can take long: no client-side timeout.
  return await postJson<DataFolderChange>("/api/settings/storage/data-folder", { path, keep }, null);
}

export async function getStorageNotices(): Promise<StorageNotices> {
  return await fetchJson<StorageNotices>("/api/settings/storage/notices", 15000);
}

// ---------------------------------------------------------------------------
// Agent access (the MCP bridge switch and token)
// ---------------------------------------------------------------------------

export interface AgentAccess {
  enabled: boolean;
  token: string;
  mcpUrl: string;
  /** Whether other computers can reach this server now (LAN access on, or a web server in front of it). */
  remoteAccess?: boolean;
  /** Command that starts the stdio relay, or null when the CLI script is not installed. */
  stdioCommand: string[] | null;
  /** Scopes of the main token: read, generate, files, download, clone. */
  scopes: string[];
  /** Let callers on other computers use "clone" when the token has it. */
  remoteClone: boolean;
  /** A second token that can only read, or null. */
  readToken: string | null;
}

export interface AgentAccessPatch {
  enabled?: boolean;
  rotateToken?: boolean;
  scopes?: string[];
  remoteClone?: boolean;
  /** true makes (or replaces) the read-only token, false removes it. */
  readToken?: boolean;
}

export async function getAgentAccess(): Promise<AgentAccess> {
  return await fetchJson<AgentAccess>("/api/agent/access");
}

export async function updateAgentAccess(patch: AgentAccessPatch): Promise<AgentAccess> {
  return await postJson<AgentAccess>("/api/agent/access", patch);
}
