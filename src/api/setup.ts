/**
 * Setup / install API endpoints.
 *
 * Covers everything in Settings → Setup that POSTs an install or
 * progress-poll: pip / system packages, CUDA torch install with index
 * walk, GPU bundle background job, LongLive (FU-003) + mlx-video Wan
 * (FU-025) async installs, llama-server-turbo update probe,
 * capability refresh.
 *
 * Re-exported from ``./index`` so existing
 * ``import { startGpuBundleInstall } from "../api"`` paths keep
 * working.
 *
 * Extracted from ``api.ts`` as part of the v0.8.0 refactor.
 */

import { fetchJson, postJson } from "./index";

// ---------------------------------------------------------------------------
// Pip / system package install
// ---------------------------------------------------------------------------

export interface InstallResult {
  ok: boolean;
  output: string;
  capabilities: Record<string, unknown>;
  /** Set when the package installs as a background job (vLLM on Linux, into its own environment). */
  job?: VllmJobState;
}

const INSTALL_JOB_POLL_MS = 1500;

export async function installPipPackage(packageName: string): Promise<InstallResult> {
  const started = await postJson<InstallResult>("/api/setup/install-package", { package: packageName }, 360000);
  return started.job ? await waitForVllmInstall(started.job) : started;
}

/** Follow a running vLLM install to its end. A missed poll is not a failed install, so it is tried again. */
async function waitForVllmInstall(job: VllmJobState): Promise<InstallResult> {
  let current = job;
  while (!current.done) {
    await new Promise((resolve) => setTimeout(resolve, INSTALL_JOB_POLL_MS));
    current = await getVllmInstallStatus().catch(() => current);
  }
  const output = current.attempts.map((attempt) => `[${attempt.package}]\n${attempt.output}`).join("\n\n");
  const ok = current.phase === "done";
  return {
    ok,
    output: ok ? `${output}\n\n${current.message}` : `${current.error ?? current.message}\n\n${output}`,
    capabilities: await refreshCapabilities(),
  };
}

export async function installSystemPackage(packageName: string): Promise<InstallResult> {
  return await postJson<InstallResult>("/api/setup/install-system-package", { package: packageName }, 660000);
}

/** A system-package install (llama.cpp, llama-server-turbo, LongLive) running in the background. */
export interface SystemInstallJob {
  package: string;
  status: "idle" | "running" | "success" | "failed" | "cancelled";
  ok: boolean;
  done: boolean;
  /** The newest ``==>`` line the build script printed. */
  step: string | null;
  /** stdout and stderr merged, newest 4000 lines. */
  output: string;
  lineCount: number;
  startedAt: number | null;
  finishedAt: number | null;
  elapsedSeconds: number;
  returncode: number | null;
}

export async function startSystemInstall(packageName: string): Promise<SystemInstallJob> {
  return await postJson<SystemInstallJob>("/api/setup/system-install/start", { package: packageName }, 30000);
}

export async function getSystemInstallStatus(packageName: string): Promise<SystemInstallJob> {
  return await fetchJson<SystemInstallJob>(
    `/api/setup/system-install/status?package=${encodeURIComponent(packageName)}`,
    10000,
  );
}

export async function cancelSystemInstall(packageName: string): Promise<SystemInstallJob> {
  return await postJson<SystemInstallJob>("/api/setup/system-install/cancel", { package: packageName }, 30000);
}

/**
 * Start a system-package install and poll it until it ends, handing each status to ``onProgress`` (the install
 * terminal shows the output as it comes). No overall time limit: a CUDA build of llama-server-turbo takes well
 * over 10 minutes. A few failed polls in a row (backend restarting) end it as failed.
 */
export async function runSystemInstall(
  packageName: string,
  onProgress: (job: SystemInstallJob) => void,
  { intervalMs = 1000, sleep = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms)), maxPollErrors = 30 } = {},
): Promise<SystemInstallJob> {
  let job = await startSystemInstall(packageName);
  onProgress(job);
  let errors = 0;
  while (!job.done) {
    await sleep(intervalMs);
    try {
      job = await getSystemInstallStatus(packageName);
      errors = 0;
      onProgress(job);
    } catch (err) {
      errors += 1;
      if (errors >= maxPollErrors) throw err;
    }
  }
  return job;
}

// ---------------------------------------------------------------------------
// CUDA torch install
// ---------------------------------------------------------------------------

export interface CudaTorchInstallAttempt {
  indexUrl: string;
  ok: boolean;
  output: string;
}

export interface CudaTorchInstallResult {
  ok: boolean;
  output: string;
  indexUrl: string | null;
  attempts: CudaTorchInstallAttempt[];
  requiresRestart: boolean;
  pythonExecutable: string;
  pythonVersion: string | null;
  noWheelForPython: boolean;
  targetDir?: string;
  capabilities: Record<string, unknown>;
}

export async function installCudaTorch(): Promise<CudaTorchInstallResult> {
  // 15 minute timeout — torch CUDA wheels are ~2.5 GB, and the endpoint
  // walks up to four CUDA indexes before giving up.
  return await postJson<CudaTorchInstallResult>("/api/setup/install-cuda-torch", {}, 900000);
}

// ---------------------------------------------------------------------------
// GPU bundle background install
// ---------------------------------------------------------------------------

export interface GpuBundlePackage {
  label: string;
  spec: string;
}

export interface GpuBundleInfo {
  targetDir: string | null;
  approxDownloadBytes: number;
  requiredFreeBytes: number;
  freeBytes: number | null;
  packages: GpuBundlePackage[];
}

export interface GpuBundleAttempt {
  indexUrl?: string;
  package?: string;
  phase?: string;
  ok: boolean;
  output: string;
}

export interface GpuBundleJobState {
  id: string;
  // Lifecycle: idle (no run yet) -> preflight -> downloading -> verifying -> done | error
  phase: "idle" | "preflight" | "downloading" | "verifying" | "done" | "error";
  message: string;
  packageCurrent: string | null;
  packageIndex: number;
  packageTotal: number;
  percent: number;
  targetDir: string | null;
  indexUrlUsed: string | null;
  pythonVersion: string | null;
  noWheelForPython: boolean;
  cudaVerified: boolean | null;
  requiresRestart: boolean;
  error: string | null;
  startedAt: number;
  finishedAt: number;
  attempts: GpuBundleAttempt[];
  done: boolean;
}

export async function fetchGpuBundleInfo(): Promise<GpuBundleInfo> {
  return await fetchJson<GpuBundleInfo>("/api/setup/gpu-bundle-info", 15000);
}

export async function startGpuBundleInstall(): Promise<GpuBundleJobState> {
  // Returns quickly — the install runs in a backend background thread.
  // Poll ``getGpuBundleStatus`` to follow progress.
  return await postJson<GpuBundleJobState>("/api/setup/install-gpu-bundle", {}, 15000);
}

export async function getGpuBundleStatus(): Promise<GpuBundleJobState> {
  return await fetchJson<GpuBundleJobState>("/api/setup/install-gpu-bundle/status", 10000);
}

// ---------------------------------------------------------------------------
// LongLive async install (FU-003)
// ---------------------------------------------------------------------------
//
// Same job pattern as the GPU bundle. The backend installer takes 10-20
// minutes (pip ~30 packages, optional flash-attn build, ~8 GB of HF
// weights) so we cannot run it through the synchronous
// ``/api/setup/install-system-package`` route.
//
// ``LongLiveJobState`` is shaped as a subset of ``GpuBundleJobState``
// so the same ``InstallLogPanel`` component can render either job.
// LongLive doesn't have a CUDA-index walk or wheel-availability check,
// so the LongLive-specific fields just default to neutral values.

export interface LongLiveAttempt {
  phase?: string;
  package?: string;
  // Always undefined for LongLive — the field exists in the type only
  // so the shared ``InstallLogPanel`` can read it on the discriminated
  // union without a per-job branch. Cheap to carry, expensive to fork
  // the panel just to drop one optional property.
  indexUrl?: string;
  ok: boolean;
  output: string;
}

export interface LongLiveJobState {
  id: string;
  phase: "idle" | "preflight" | "downloading" | "verifying" | "done" | "error";
  message: string;
  packageCurrent: string | null;
  packageIndex: number;
  packageTotal: number;
  percent: number;
  targetDir: string | null;
  error: string | null;
  startedAt: number;
  finishedAt: number;
  attempts: LongLiveAttempt[];
  done: boolean;
}

export async function startLongLiveInstall(): Promise<LongLiveJobState> {
  // Returns quickly — install runs in a backend daemon thread.
  // Poll ``getLongLiveInstallStatus`` to follow progress.
  return await postJson<LongLiveJobState>("/api/setup/install-longlive", {}, 15000);
}

export async function getLongLiveInstallStatus(): Promise<LongLiveJobState> {
  return await fetchJson<LongLiveJobState>("/api/setup/install-longlive/status", 10000);
}

// ---------------------------------------------------------------------------
// FU-056 Phase 8: vLLM-in-WSL install (Windows hosts only)
//
// Same background-job shape as LongLiveJobState so the existing
// InstallLogPanel renders it without modification. The backend
// endpoint is gated on ``sys.platform == 'win32'`` and rejects with
// HTTP 400 on macOS / Linux — callers should gate the UI on
// ``nativeBackends.wsl2Available`` rather than letting the user POST.
// ---------------------------------------------------------------------------

export interface VllmWslAttempt {
  phase: string;
  package: string;
  ok: boolean;
  output: string;
  // Always undefined for vllm-wsl attempts — declared so the shared
  // ``InstallLogPanel`` reads it on the discriminated union without a
  // per-job branch. Same shape carrier the LongLive / MTPLX attempts
  // use.
  indexUrl?: string;
}

export interface VllmWslJobState {
  id: string;
  phase: "idle" | "preflight" | "installing" | "done" | "error";
  message: string;
  packageCurrent: string | null;
  packageIndex: number;
  packageTotal: number;
  percent: number;
  targetDir: string | null;
  error: string | null;
  startedAt: number;
  finishedAt: number;
  attempts: VllmWslAttempt[];
  done: boolean;
}

export async function startVllmWslInstall(): Promise<VllmWslJobState> {
  return await postJson<VllmWslJobState>("/api/setup/install-vllm-wsl", {}, 15000);
}

export async function getVllmWslInstallStatus(): Promise<VllmWslJobState> {
  return await fetchJson<VllmWslJobState>("/api/setup/install-vllm-wsl/status", 10000);
}

// ---------------------------------------------------------------------------
// vLLM on native Linux: its own environment (``~/.chaosengine/vllm-venv``), same job shape as the WSL install
// ---------------------------------------------------------------------------

export type VllmJobState = VllmWslJobState;

export interface VllmStatus {
  supported: boolean;
  reason: string | null;
  installed: boolean;
  version: string | null;
  torchVersion: string | null;
  pinnedVersion: string;
  updateAvailable: boolean;
  venvPath: string;
  /** A vLLM an earlier version of the app put into the shared packages folder. */
  sharedInstall: { version: string; path: string } | null;
}

export async function startVllmInstall(): Promise<VllmJobState> {
  return await postJson<VllmJobState>("/api/setup/install-vllm", {}, 15000);
}

export async function getVllmInstallStatus(): Promise<VllmJobState> {
  return await fetchJson<VllmJobState>("/api/setup/install-vllm/status", 10000);
}

export async function getVllmStatus(): Promise<VllmStatus> {
  return await fetchJson<VllmStatus>("/api/setup/vllm-status", 10000);
}

// ---------------------------------------------------------------------------
// mlx-video Wan install (FU-025) — Apple Silicon only
// ---------------------------------------------------------------------------
//
// Same pattern as LongLive: kick off a background job (download raw HF
// weights → run mlx_video.models.wan_2.convert → verify), poll status,
// render attempts via InstallLogPanel.

export interface WanInstallAttempt {
  phase?: string;
  package?: string;
  /** Always undefined for Wan; carried for the shared InstallLogPanel union. */
  indexUrl?: string;
  ok: boolean;
  output: string;
}

export interface WanInstallJobState {
  id: string;
  phase: "idle" | "preflight" | "downloading" | "converting" | "verifying" | "done" | "error";
  message: string;
  repo: string | null;
  packageCurrent: string | null;
  packageIndex: number;
  packageTotal: number;
  percent: number;
  outputDir: string | null;
  error: string | null;
  startedAt: number;
  finishedAt: number;
  attempts: WanInstallAttempt[];
  done: boolean;
}

export interface WanConvertStatusFields {
  repo: string;
  converted: boolean;
  outputDir: string;
  hasTransformer: boolean;
  hasMoeExperts: boolean;
  hasVae: boolean;
  hasTextEncoder: boolean;
  note: string | null;
}

export interface WanInventoryItem {
  repo: string;
  approxRawSizeGb: number | null;
  converted: boolean;
  status: WanConvertStatusFields;
}

export interface WanInventory {
  items: WanInventoryItem[];
  convertRoot: string;
  rawRoot: string;
}

export async function startWanInstall(
  repo: string,
  options: {
    dtype?: "bfloat16" | "float16" | "float32";
    quantize?: boolean;
    bits?: 4 | 8;
    groupSize?: 32 | 64 | 128;
    cleanupRaw?: boolean;
  } = {},
): Promise<WanInstallJobState> {
  return await postJson<WanInstallJobState>(
    "/api/setup/install-mlx-video-wan",
    {
      repo,
      dtype: options.dtype ?? "bfloat16",
      quantize: options.quantize ?? false,
      bits: options.bits ?? 4,
      groupSize: options.groupSize ?? 64,
      cleanupRaw: options.cleanupRaw ?? false,
    },
    15000,
  );
}

export async function getWanInstallStatus(): Promise<WanInstallJobState> {
  return await fetchJson<WanInstallJobState>(
    "/api/setup/install-mlx-video-wan/status",
    10000,
  );
}

export async function getWanInventory(): Promise<WanInventory> {
  return await fetchJson<WanInventory>(
    "/api/setup/mlx-video-wan/inventory",
    10000,
  );
}

// ---------------------------------------------------------------------------
// MTPLX install (feature/mtplx) — isolated venv + forked mlx
// ---------------------------------------------------------------------------
//
// Same background-job shape as LongLiveJobState so the existing
// InstallLogPanel renders it without modification.

export interface MtplxAttempt {
  phase?: string;
  package?: string;
  indexUrl?: string;
  ok: boolean;
  output: string;
}

// ---------------------------------------------------------------------------
// Torch upgrade (detection + background job)
// ---------------------------------------------------------------------------
//
// Once a user has a CUDA torch installed, this surface offers a path to a
// newer torch wheel without re-running the full 2.5 GB GPU bundle install.
// The detection endpoint is cheap and side-effect-free — safe to call on
// mount of the runtime banner. The upgrade endpoint kicks off a background
// job (same pattern as install-gpu-bundle); the shared ``InstallLogPanel``
// renders the attempts list verbatim.

/** Reasons the detection endpoint may return ``available: false``. */
export type TorchUpgradeUnavailableReason =
  | "no-extras"
  | "apple-silicon"
  | "torch-not-installed"
  | "cpu-wheel"
  | "no-cuda-tag"
  | "index-query-failed"
  | "already-latest";

/** Patch / minor / major bump — drives whether ABI-dependent packages need rebuilding. */
export type TorchUpgradeType = "patch" | "minor" | "major";

export type TorchUpgradeAvailability =
  | {
      available: true;
      current: string;
      latest: string;
      upgradeType: TorchUpgradeType;
      /** Packages already present in extras that will need ``--force-reinstall``
       * after the torch bump (only populated for minor / major upgrades). */
      rebuildPackages: string[];
      indexUrl: string;
    }
  | {
      available: false;
      reason: TorchUpgradeUnavailableReason;
      current?: string;
      latest?: string;
      indexUrl?: string;
    };

export interface TorchUpgradeAttempt {
  phase?: string;
  package?: string;
  /** Always undefined for torch upgrade; present so InstallLogPanel can read the
   * same shape across all install/upgrade jobs without a per-job branch. */
  indexUrl?: string;
  ok: boolean;
  output: string;
}

export interface MtplxJobState {
  id: string;
  phase: "idle" | "preflight" | "creating-venv" | "installing" | "verifying" | "done" | "error";
  message: string;
  packageCurrent: string | null;
  packageIndex: number;
  packageTotal: number;
  percent: number;
  targetDir: string | null;
  error: string | null;
  startedAt: number;
  finishedAt: number;
  attempts: MtplxAttempt[];
  done: boolean;
}

export interface MtplxStatus {
  installed: boolean;
  version: string | null;
  installedAt: string | null;
  venvPath: string | null;
}

export async function getMtplxStatus(): Promise<MtplxStatus> {
  return await fetchJson<MtplxStatus>("/api/setup/mtplx-status", 8000);
}

export async function startMtplxInstall(): Promise<MtplxJobState> {
  return await postJson<MtplxJobState>("/api/setup/install-mtplx", {}, 15000);
}

export async function getMtplxInstallStatus(): Promise<MtplxJobState> {
  return await fetchJson<MtplxJobState>("/api/setup/install-mtplx/status", 10000);
}

// ---------------------------------------------------------------------------
// TensorFold install — isolated venv (pinned mlx / mlx-lm), Apple Silicon only
// ---------------------------------------------------------------------------
//
// Same background-job shape as MtplxJobState, so InstallLogPanel renders it
// unchanged.

export interface TensorfoldAttempt {
  phase?: string;
  package?: string;
  indexUrl?: string;
  ok: boolean;
  output: string;
}

/**
 * Optional pieces the installer can add to the TensorFold venv: ``vision``
 * (image input) and ``grammar`` (structured output, which brings PyTorch).
 */
export type TensorfoldExtra = "vision" | "grammar";

export interface TensorfoldJobState {
  id: string;
  phase: "idle" | "preflight" | "creating-venv" | "installing" | "verifying" | "done" | "error";
  message: string;
  packageCurrent: string | null;
  packageIndex: number;
  packageTotal: number;
  percent: number;
  targetDir: string | null;
  error: string | null;
  startedAt: number;
  finishedAt: number;
  attempts: TensorfoldAttempt[];
  done: boolean;
  /** Extras this run was asked to add. */
  extras?: TensorfoldExtra[];
}

export interface TensorfoldStatus {
  installed: boolean;
  version: string | null;
  installedAt: string | null;
  ref: string | null;
  venvPath: string | null;
  /** Optional extras installed alongside TensorFold. */
  extras?: TensorfoldExtra[];
  /** False off Apple Silicon: the Mac engine cannot run there. */
  supported: boolean;
  /** The native binary only: what its `capabilities --json` serves, joined to the app's rows (B0168). */
  families?: TensorfoldFamilyReport[];
}

/** One family in the native binary's report (`_tensorfold_native.family_report`). */
export interface TensorfoldFamilyReport {
  modelType: string;
  title: string;
  /** The installed binary lists this type. */
  servedHere: boolean;
  /** The app has a row for it. */
  curated: boolean;
  /** The app offers checkpoints of it on this binary. */
  offered: boolean;
  repos: string[];
  /** Served by the older Python install instead. */
  legacy: boolean;
  note: string;
}

export async function getTensorfoldStatus(): Promise<TensorfoldStatus> {
  return await fetchJson<TensorfoldStatus>("/api/setup/tensorfold-status", 8000);
}

/** Install TensorFold, or add ``extras`` to an existing install (nothing already installed is removed). */
export async function startTensorfoldInstall(extras: TensorfoldExtra[] = []): Promise<TensorfoldJobState> {
  return await postJson<TensorfoldJobState>("/api/setup/install-tensorfold", { extras }, 15000);
}

export async function getTensorfoldInstallStatus(): Promise<TensorfoldJobState> {
  return await fetchJson<TensorfoldJobState>("/api/setup/install-tensorfold/status", 10000);
}

// ---- Splash (Mac text engine, D0219) ----

export interface SplashStatus {
  platformSupported: boolean;
  installed: boolean;
  /** Off keeps eligible GGUF loads on llama.cpp. */
  enabled: boolean;
  version: string | null;
  pinnedVersion: string;
  path: string | null;
  families: string[];
}

export interface SplashJobState {
  id: string;
  phase: "idle" | "preflight" | "downloading" | "verifying" | "unpacking" | "checking" | "done" | "error";
  message: string;
  percent: number;
  error: string | null;
  done: boolean;
}

export async function getSplashStatus(): Promise<SplashStatus> {
  return await fetchJson<SplashStatus>("/api/setup/splash-status", 8000);
}

export async function setSplashEnabled(enabled: boolean): Promise<SplashStatus> {
  return await postJson<SplashStatus>("/api/setup/splash-enabled", { enabled }, 8000);
}

export async function startSplashInstall(): Promise<SplashJobState> {
  return await postJson<SplashJobState>("/api/setup/install-splash", {}, 15000);
}

export async function getSplashInstallStatus(): Promise<SplashJobState> {
  return await fetchJson<SplashJobState>("/api/setup/install-splash/status", 10000);
}

// ---- mflux (MLX image engine, its own venv) ----

export interface MfluxJobState {
  id: string;
  phase: "idle" | "preflight" | "creating-venv" | "installing" | "verifying" | "done" | "error";
  message: string;
  packageCurrent: string | null;
  packageIndex: number;
  packageTotal: number;
  percent: number;
  targetDir: string | null;
  error: string | null;
  startedAt: number;
  finishedAt: number;
  attempts: TensorfoldAttempt[];
  done: boolean;
}

export interface MfluxStatus {
  installed: boolean;
  version: string | null;
  installedAt: string | null;
  pinned: string | null;
  venvPath: string | null;
  /** False off Apple Silicon: the MLX engine cannot run there. */
  supported: boolean;
  /** Catalog repos the engine has a command for. */
  repos: string[];
  /** The mflux release this app expects; an older install is ``outdated``. */
  requiredVersion?: string;
  outdated?: boolean;
}

export async function getMfluxStatus(): Promise<MfluxStatus> {
  return await fetchJson<MfluxStatus>("/api/setup/mflux-status", 8000);
}

export async function startMfluxInstall(): Promise<MfluxJobState> {
  return await postJson<MfluxJobState>("/api/setup/install-mflux", {}, 15000);
}

export async function getMfluxInstallStatus(): Promise<MfluxJobState> {
  return await fetchJson<MfluxJobState>("/api/setup/install-mflux/status", 10000);
}

// ---- LTX-2.3 MLX engine (ltx-2-mlx, its own venv) ----

export interface Ltx2JobState {
  id: string;
  phase: "idle" | "preflight" | "creating-venv" | "installing" | "verifying" | "done" | "error";
  message: string;
  packageCurrent: string | null;
  packageIndex: number;
  packageTotal: number;
  percent: number;
  targetDir: string | null;
  error: string | null;
  startedAt: number;
  finishedAt: number;
  attempts: TensorfoldAttempt[];
  done: boolean;
}

export interface Ltx2Status {
  installed: boolean;
  version: string | null;
  installedAt: string | null;
  pinned: string | null;
  venvPath: string | null;
  /** False off Apple Silicon: the MLX engine cannot run there. */
  supported: boolean;
  /** Catalog repos the engine can run. */
  repos: string[];
}

export async function getLtx2Status(): Promise<Ltx2Status> {
  return await fetchJson<Ltx2Status>("/api/setup/ltx2-status", 8000);
}

export async function startLtx2Install(): Promise<Ltx2JobState> {
  return await postJson<Ltx2JobState>("/api/setup/install-ltx2", {}, 15000);
}

export async function getLtx2InstallStatus(): Promise<Ltx2JobState> {
  return await fetchJson<Ltx2JobState>("/api/setup/install-ltx2/status", 10000);
}

// ---- CUDA llama-server (Linux or Windows, x86_64 / ARM64, with an NVIDIA driver) ----

export interface LlamaCudaStatus {
  /** True on Linux or Windows (x86_64 / ARM64) when nvidia-smi answers, even if the driver is too old. */
  supported: boolean;
  /** True when this driver can take the install. */
  canInstall: boolean;
  state: "unsupported" | "no-driver" | "driver-too-old" | "not-installed" | "installed-no-device" | "in-use";
  /** One line the panel can show as is. */
  message: string;
  os: "linux" | "windows" | null;
  arch: "x64" | "arm64" | null;
  driverMajor: number | null;
  /** Newest CUDA version the driver supports, for example "13.5". */
  driverCuda: string | null;
  driverTooOld: boolean;
  /** Every downloaded archive matched its published sha256. */
  verified: boolean;
  cudaVersion: string | null;
  tag: string;
  installed: boolean;
  /** An older CUDA build left from before an app update; it no longer runs until updated. */
  outdatedTag?: string | null;
  installedCuda: string | null;
  path: string | null;
  /** True when GGUF models run on this build now (it lists a CUDA device). */
  inUse: boolean;
  /** CHAOSENGINE_LLAMA_CUDA=0 switches it off. */
  disabled: boolean;
}

export interface LlamaCudaJobState {
  id: string;
  phase: "idle" | "preflight" | "downloading" | "verifying" | "done" | "error";
  message: string;
  packageCurrent: string | null;
  percent: number;
  error: string | null;
  startedAt: number;
  finishedAt: number;
  log: string[];
  done: boolean;
}

export async function getLlamaCudaStatus(): Promise<LlamaCudaStatus> {
  return await fetchJson<LlamaCudaStatus>("/api/setup/llama-cuda-status", 15000);
}

export async function startLlamaCudaInstall(): Promise<LlamaCudaJobState> {
  return await postJson<LlamaCudaJobState>("/api/setup/install-llama-cuda", {}, 15000);
}

export async function getLlamaCudaInstallStatus(): Promise<LlamaCudaJobState> {
  return await fetchJson<LlamaCudaJobState>("/api/setup/install-llama-cuda/status", 10000);
}

export interface TorchUpgradeJobState {
  id: string;
  /** Lifecycle: idle (no run yet) -> preflight -> upgrading -> verifying -> done | error */
  phase: "idle" | "preflight" | "upgrading" | "verifying" | "done" | "error";
  message: string;
  currentVersion: string | null;
  targetVersion: string | null;
  upgradeType: TorchUpgradeType | null;
  indexUrl: string | null;
  rebuildDependents: boolean;
  rebuiltPackages: string[];
  /** True when the upgrade failed and the previous torch was restored from
   * ``.torch-rollback-<version>/``. False on success OR on a restore failure
   * (in which case the rollback dir stays on disk for manual recovery). */
  rolledBack: boolean;
  rollbackPath: string | null;
  cudaVerified: boolean | null;
  requiresRestart: boolean;
  error: string | null;
  startedAt: number;
  finishedAt: number;
  attempts: TorchUpgradeAttempt[];
  done: boolean;
}

export async function checkTorchUpgradeAvailable(): Promise<TorchUpgradeAvailability> {
  // Detection is fast (one pip index query). 30s covers slow proxies; the
  // backend itself caps the pip subprocess at 30s and falls through to
  // ``index-query-failed`` on timeout, so the frontend doesn't have to.
  return await fetchJson<TorchUpgradeAvailability>("/api/setup/torch-upgrade-available", 35000);
}

export async function startTorchUpgrade(
  options: { rebuildDependents?: boolean } = {},
): Promise<TorchUpgradeJobState> {
  // Returns quickly — install runs in a backend daemon thread. Poll
  // ``getTorchUpgradeStatus`` for progress; render via InstallLogPanel.
  return await postJson<TorchUpgradeJobState>(
    "/api/setup/upgrade-torch",
    { rebuildDependents: options.rebuildDependents ?? true },
    15000,
  );
}

export async function getTorchUpgradeStatus(): Promise<TorchUpgradeJobState> {
  return await fetchJson<TorchUpgradeJobState>("/api/setup/upgrade-torch/status", 10000);
}

// ---------------------------------------------------------------------------
// llama-server-turbo update probe + capability refresh
// ---------------------------------------------------------------------------

export interface TurboUpdateInfo {
  installed: boolean;
  installedCommit: string | null;
  remoteCommit: string | null;
  updateAvailable: boolean;
  branch: string | null;
  buildDate: string | null;
}

export async function checkTurboUpdate(): Promise<TurboUpdateInfo> {
  return await fetchJson<TurboUpdateInfo>("/api/setup/turbo-update-check", 20000);
}

export async function refreshCapabilities(): Promise<Record<string, unknown>> {
  const result = await postJson<{ capabilities: Record<string, unknown> }>("/api/setup/refresh-capabilities");
  return result.capabilities;
}

// ---------------------------------------------------------------------------
// Out-of-box RAG: embedding-model install + readiness status (#1)
//
// Semantic retrieval needs an ``llama-embedding`` binary plus an
// embedding GGUF. The model is downloaded on demand into
// ``<dataDir>/embeddings/``; until then retrieval runs on the lexical
// (TF-IDF + BM25) fallback. ``getRagStatus`` reports which mode is live
// so the chat document panel can offer the one-click upgrade.

export interface RagStatus {
  mode: "vector" | "lexical";
  binaryAvailable: boolean;
  binaryPath: string | null;
  modelAvailable: boolean;
  modelPath: string | null;
  installed: boolean;
  recommended: { repo: string; file: string; label: string; sizeLabel: string };
}

export interface EmbeddingInstallJobState {
  id: string;
  phase: "idle" | "downloading" | "verifying" | "done" | "error";
  message: string;
  percent: number;
  targetPath: string | null;
  error: string | null;
  startedAt: number;
  finishedAt: number;
  done: boolean;
}

export async function getRagStatus(): Promise<RagStatus> {
  return await fetchJson<RagStatus>("/api/rag/status", 10000);
}

export async function startEmbeddingModelInstall(): Promise<EmbeddingInstallJobState> {
  // Returns quickly — download runs in a backend daemon thread. Poll
  // ``getEmbeddingModelInstallStatus`` to follow progress.
  return await postJson<EmbeddingInstallJobState>("/api/setup/install-embedding-model", {}, 15000);
}

export async function getEmbeddingModelInstallStatus(): Promise<EmbeddingInstallJobState> {
  return await fetchJson<EmbeddingInstallJobState>("/api/setup/install-embedding-model/status", 10000);
}

// ---------------------------------------------------------------------------
// Sync scoring for lip-sync takes (D-132): MediaPipe, OpenCV and the face model, installed on demand into
// ``~/.chaosengine/addons/lipsync-score``. Without it the takes still run but are not scored (take 1 is kept).

export interface LipSyncScoreJob {
  phase: "idle" | "packages" | "model" | "check" | "done" | "error";
  error: string | null;
  running: boolean;
  done: boolean;
  startedAt: number;
  finishedAt: number;
}

export interface LipSyncScoreStatus {
  installed: boolean;
  packagesInstalled: boolean;
  modelInstalled: boolean;
  folder: string;
  downloadMb: number;
  diskMb: number;
  packages: string[];
  faceModelUrl: string;
  job: LipSyncScoreJob;
}

export async function getLipSyncScoreStatus(): Promise<LipSyncScoreStatus> {
  return await fetchJson<LipSyncScoreStatus>("/api/setup/lipsync-score/status", 10000);
}

export async function startLipSyncScoreInstall(): Promise<LipSyncScoreStatus> {
  return await postJson<LipSyncScoreStatus>("/api/setup/install-lipsync-score", {}, 15000);
}
