/**
 * What the video engine is missing and how the Studio installs it: the mp4 encoder, the tokenizer
 * packages individual pipelines load on demand, and the whole GPU runtime. Split from
 * `useVideoStudioModel`, which reads the result.
 */
import { useState } from "react";
import { KNOWN_INSTALLABLE_VIDEO_DEPS } from "./videoStudioConstants";
import type { VideoStudioTabProps } from "./videoStudioProps";

export function useVideoStudioInstalls(props: VideoStudioTabProps) {
  const { videoRuntimeStatus, gpuBundleJob, onRestartServer, onInstallVideoOutputDeps, onInstallVideoGpuRuntime } = props;
  const [installingOutputDeps, setInstallingOutputDeps] = useState(false);
  const [installingGpuRuntime, setInstallingGpuRuntime] = useState(false);
  const missingDependencies = videoRuntimeStatus.missingDependencies ?? [];
  // imageio + imageio-ffmpeg are the two pip packages diffusers video
  // pipelines need to export mp4s. Everything else we surface as a badge;
  // these two get a dedicated install button because they're the thing that
  // actually blocks "Generate video" from producing an output for ANY model.
  const mp4EncoderMissing = missingDependencies.some(
    (dep) => dep === "imageio" || dep === "imageio-ffmpeg",
  );
  // Hide once the runtime probe confirms torch/diffusers actually loaded —
  // the auto-restart at install completion may already have made the new
  // packages live, in which case ``requiresRestart`` from the install job
  // is stale. Without this check the banner stayed forever and clicking
  // Restart Backend appeared to do nothing because the badge never cleared.
  const gpuBundleRestartRequired =
    gpuBundleJob?.phase === "done"
    && gpuBundleJob.requiresRestart
    && !videoRuntimeStatus.realGenerationAvailable;
  // Tokenizer / text-encoder packages individual pipelines need lazily —
  // tiktoken for LTX-Video, sentencepiece for Wan / HunyuanVideo / CogVideoX
  // / Mochi, plus the protobuf + ftfy support libs. We list them out as a
  // single "Install missing video dependencies" button so the user doesn't
  // get a "tiktoken is required" mid-generate error after waiting on a long
  // model preload.
  const missingTokenizerDeps = missingDependencies.filter(
    (dep) => KNOWN_INSTALLABLE_VIDEO_DEPS.has(dep) && dep !== "imageio" && dep !== "imageio-ffmpeg",
  );
  const otherMissingDependencies = missingDependencies.filter(
    (dep) => !KNOWN_INSTALLABLE_VIDEO_DEPS.has(dep),
  );

  async function handleInstallOutputDeps() {
    if (installingOutputDeps) return;
    setInstallingOutputDeps(true);
    try {
      await onInstallVideoOutputDeps();
    } finally {
      setInstallingOutputDeps(false);
    }
  }

  async function handleInstallTokenizerDeps() {
    if (installingOutputDeps) return;
    if (missingTokenizerDeps.length === 0) return;
    setInstallingOutputDeps(true);
    try {
      await onInstallVideoOutputDeps(missingTokenizerDeps);
    } finally {
      setInstallingOutputDeps(false);
    }
  }

  // One-click install for the full GPU runtime (torch + diffusers + video
  // deps). Triggered when the probe reports the engine as unavailable —
  // i.e. torch or diffusers is missing from the persistent extras dir.
  async function handleInstallGpuRuntime() {
    if (installingGpuRuntime) return;
    setInstallingGpuRuntime(true);
    try {
      const result = await onInstallVideoGpuRuntime();
      if (result.ok && result.output.toLowerCase().includes("restart")) {
        onRestartServer();
      }
    } finally {
      setInstallingGpuRuntime(false);
    }
  }

  return {
    installingOutputDeps,
    installingGpuRuntime,
    mp4EncoderMissing,
    gpuBundleRestartRequired,
    missingTokenizerDeps,
    otherMissingDependencies,
    handleInstallOutputDeps,
    handleInstallTokenizerDeps,
    handleInstallGpuRuntime,
  };
}
