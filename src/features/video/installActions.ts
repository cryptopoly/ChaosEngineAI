/**
 * Video runtime install actions.
 *
 * Three async install flows pulled out of ``useVideoState``:
 *
 * * ``handleInstallVideoGpuRuntime`` — kicks off the backend GPU bundle
 *   install daemon and polls its status until ``done`` or 30 min timeout.
 * * ``handleInstallVideoOutputDeps`` — installs imageio + imageio-ffmpeg
 *   (or any caller-supplied package list) via the synchronous
 *   ``/api/setup/install-package`` endpoint.
 * * ``handleInstallMlxVideo`` — synchronous mlx-video pip install.
 *
 * Plus the two ``refresh*Status`` companions that ``useVideoState``
 * uses to refresh the chip-state probes after a config change.
 *
 * Extracted as part of the v0.8.0 Phase 2c-6 refactor.
 */

import {
  getGpuBundleStatus,
  getMlxVideoRuntime,
  getVideoRuntime,
  installPipPackage,
  startGpuBundleInstall,
} from "../../api";
import type {
  GpuBundleJobState,
  InstallResult,
} from "../../api";
import { formatGpuBundleLabel } from "../../hooks/installLabels";
import type { VideoRuntimeStatus } from "../../types";


type MlxVideoStatus = Awaited<ReturnType<typeof getMlxVideoRuntime>>;


/** True while the backend's GPU runtime install job is running. */
export function isGpuBundleActive(job: GpuBundleJobState | null): boolean {
  return job != null && ["preflight", "downloading", "verifying"].includes(job.phase);
}


export async function handleInstallVideoGpuRuntime(
  deps: {
    setVideoBusyLabel: (label: string | null) => void;
    setGpuBundleJob: (job: GpuBundleJobState) => void;
    setVideoRuntimeStatus: (status: VideoRuntimeStatus) => void;
    setError: (msg: string | null) => void;
  },
): Promise<InstallResult> {
  const { setVideoBusyLabel, setGpuBundleJob, setVideoRuntimeStatus, setError } = deps;
  setVideoBusyLabel("Starting GPU bundle install...");
  try {
    let job: GpuBundleJobState;
    try {
      job = await startGpuBundleInstall();
      setGpuBundleJob(job);
    } catch (err) {
      const message = `Failed to start GPU bundle install: ${err instanceof Error ? err.message : String(err)}`;
      setError(message);
      return { ok: false, output: message, capabilities: {} };
    }

    const POLL_MS = 1500;
    const MAX_WAIT_MS = 30 * 60_000;
    const deadline = Date.now() + MAX_WAIT_MS;
    while (!job.done && Date.now() < deadline) {
      setVideoBusyLabel(formatGpuBundleLabel(job));
      await new Promise((resolve) => setTimeout(resolve, POLL_MS));
      try {
        job = await getGpuBundleStatus();
        setGpuBundleJob(job);
      } catch (err) {
        setVideoBusyLabel(
          `Install in progress (status fetch hiccup: ${err instanceof Error ? err.message : "unknown"})`,
        );
      }
    }

    try {
      const runtime = await getVideoRuntime();
      setVideoRuntimeStatus(runtime);
    } catch {
      // Stale status is fine — restart will refresh.
    }

    if (job.phase === "error" || job.error) {
      const rawMessage = job.error || job.message || "GPU bundle install failed.";
      const hint = job.targetDir
        ? ` See the install log below for per-step pip output. Target: ${job.targetDir}`
        : " See the install log below for per-step pip output.";
      const message = rawMessage + hint;
      setError(message);
      return { ok: false, output: message, capabilities: {} };
    }
    if (!job.done) {
      const message = "GPU bundle install did not finish within 30 minutes. See the install log below.";
      setError(message);
      return { ok: false, output: message, capabilities: {} };
    }

    setError(null);
    const output = job.requiresRestart
      ? `${job.message}\n\nRestart the backend to activate GPU acceleration.`
      : job.message;
    return { ok: true, output, capabilities: {} };
  } finally {
    setVideoBusyLabel(null);
  }
}


export async function handleInstallVideoOutputDeps(
  packages: readonly string[] | undefined,
  deps: {
    setVideoBusyLabel: (label: string | null) => void;
    setVideoRuntimeStatus: (status: VideoRuntimeStatus) => void;
    setError: (msg: string | null) => void;
  },
): Promise<InstallResult> {
  const { setVideoBusyLabel, setVideoRuntimeStatus, setError } = deps;
  const targetPackages =
    packages && packages.length > 0 ? Array.from(packages) : ["imageio", "imageio-ffmpeg"];
  const isMp4Only =
    targetPackages.length === 2
    && targetPackages.includes("imageio")
    && targetPackages.includes("imageio-ffmpeg");
  const friendlyLabel = isMp4Only
    ? "Installing mp4 encoder (imageio + imageio-ffmpeg)..."
    : `Installing video runtime packages (${targetPackages.join(", ")})...`;
  setVideoBusyLabel(friendlyLabel);
  const failures: string[] = [];
  let lastOutput = "";
  try {
    for (const pkg of targetPackages) {
      try {
        const result = await installPipPackage(pkg);
        lastOutput = result.output;
        if (!result.ok) {
          failures.push(`${pkg}: ${result.output.slice(0, 200)}`);
        }
      } catch (err) {
        failures.push(`${pkg}: ${err instanceof Error ? err.message : String(err)}`);
      }
    }
    // Re-probe regardless — even a partial install can flip one flag.
    try {
      const runtime = await getVideoRuntime();
      setVideoRuntimeStatus(runtime);
    } catch {
      // keep the pre-install status if the probe itself fails
    }
    if (failures.length > 0) {
      const failureSummary = isMp4Only
        ? "mp4 encoder install failed"
        : "Video runtime package install failed";
      const message = `${failureSummary}:\n${failures.join("\n")}`;
      setError(message);
      return { ok: false, output: message, capabilities: {} };
    }
    setError(null);
    return { ok: true, output: lastOutput, capabilities: {} };
  } finally {
    setVideoBusyLabel(null);
  }
}


export async function refreshMlxVideoStatus(
  setMlxVideoStatus: (status: MlxVideoStatus) => void,
): Promise<void> {
  try {
    const status = await getMlxVideoRuntime();
    setMlxVideoStatus(status);
  } catch {
    // Ignore — a probe failure shows a retry prompt.
  }
}


export async function handleInstallMlxVideo(
  deps: {
    setInstallingMlxVideo: (busy: boolean) => void;
    setMlxVideoStatus: (status: MlxVideoStatus) => void;
    setError: (msg: string | null) => void;
  },
): Promise<InstallResult> {
  const { setInstallingMlxVideo, setMlxVideoStatus, setError } = deps;
  setInstallingMlxVideo(true);
  setError(null);
  try {
    const result = await installPipPackage("mlx-video");
    if (!result.ok) {
      setError(`mlx-video install failed: ${result.output.slice(0, 300)}`);
    }
    await refreshMlxVideoStatus(setMlxVideoStatus);
    return result;
  } catch (err) {
    const message = err instanceof Error ? err.message : "mlx-video install failed.";
    setError(message);
    return { ok: false, output: message, capabilities: {} };
  } finally {
    setInstallingMlxVideo(false);
  }
}
