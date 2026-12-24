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

import i18next from "i18next";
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
import { gpuRestartText, gpuStartLabel, gpuUnreadLabel } from "../../utils/busyLabels";
import { errorText } from "../../utils/errorText";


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
  setVideoBusyLabel(gpuStartLabel());
  try {
    let job: GpuBundleJobState;
    try {
      job = await startGpuBundleInstall();
      setGpuBundleJob(job);
    } catch (err) {
      const message = i18next.t("studio:gpuInstall.start", { defaultValue: "Failed to start GPU bundle install: {reason}", reason: errorText(err) });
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
      } catch {
        setVideoBusyLabel(gpuUnreadLabel());
      }
    }

    try {
      const runtime = await getVideoRuntime();
      setVideoRuntimeStatus(runtime);
    } catch {
      // Stale status is fine — restart will refresh.
    }

    if (job.phase === "error" || job.error) {
      const rawMessage = job.error || job.message || i18next.t("studio:gpuInstall.failed", { defaultValue: "GPU bundle install failed." });
      const hint = i18next.t("studio:gpuInstall.seeLog", { defaultValue: "See the install log below for per-step pip output." });
      const target = job.targetDir
        ? i18next.t("studio:gpuInstall.target", { defaultValue: "Target: {folder}", folder: job.targetDir })
        : "";
      const message = [rawMessage, hint, target].filter(Boolean).join(" ");
      setError(message);
      return { ok: false, output: message, capabilities: {} };
    }
    if (!job.done) {
      const message = i18next.t("studio:gpuInstall.timeout", { defaultValue: "GPU bundle install did not finish within 30 minutes. See the install log below." });
      setError(message);
      return { ok: false, output: message, capabilities: {} };
    }

    setError(null);
    const output = job.requiresRestart
      ? `${job.message}\n\n${gpuRestartText()}`
      : job.message;
    return { ok: true, output, capabilities: {}, requiresRestart: job.requiresRestart };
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
    ? i18next.t("studio:picturePages.busy.mp4", { defaultValue: "Installing the mp4 encoder (imageio, imageio-ffmpeg)…" })
    : i18next.t("studio:picturePages.busy.packages", {
        defaultValue: "Installing video runtime packages ({packages})…", packages: targetPackages.join(", "),
      });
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
      const reason = failures.join("\n");
      const message = isMp4Only
        ? i18next.t("studio:runErrors.mp4Encoder", { defaultValue: "mp4 encoder install failed: {reason}", reason })
        : i18next.t("studio:runErrors.videoPackages", { defaultValue: "Video runtime package install failed: {reason}", reason });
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


function mlxVideoFailed(reason: string): string {
  return i18next.t("studio:runErrors.mlxVideo", { defaultValue: "mlx-video install failed: {reason}", reason });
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
      setError(mlxVideoFailed(result.output.slice(0, 300)));
    }
    await refreshMlxVideoStatus(setMlxVideoStatus);
    return result;
  } catch (err) {
    const message = mlxVideoFailed(errorText(err));
    setError(message);
    return { ok: false, output: message, capabilities: {} };
  } finally {
    setInstallingMlxVideo(false);
  }
}
