import i18next from "i18next";
import type { GpuBundleJobState } from "../api";


/**
 * Surface-ready label for the current GPU bundle install phase. Both
 * Studios poll the same job and render the same banner. The
 * ImageStudioTab / VideoStudioTab shows what's actually happening right
 * now (downloading torch vs. resolving deps vs. verifying CUDA), not a
 * generic spinner with no context.
 */
export function formatGpuBundleLabel(job: GpuBundleJobState): string {
  const phase = job.phase;
  if (phase === "preflight") return job.message || i18next.t("studio:picturePages.busy.gpuPrepare", { defaultValue: "Preparing the GPU bundle install…" });
  if (phase === "downloading") {
    const total = job.packageTotal || 1;
    const pct = Math.max(0, Math.min(100, Math.round(job.percent)));
    return i18next.t("studio:picturePages.busy.gpuPackage", {
      defaultValue: "Installing the GPU bundle: {name} ({index}/{total}, {percent}%)",
      name: job.packageCurrent || job.message || "…", index: job.packageIndex, total, percent: pct,
    });
  }
  if (phase === "verifying") return i18next.t("studio:picturePages.busy.gpuVerify", { defaultValue: "Checking that CUDA works…" });
  if (phase === "done") return job.message || i18next.t("studio:picturePages.busy.gpuDone", { defaultValue: "GPU bundle installed." });
  if (phase === "error") return job.error || job.message || i18next.t("studio:gpuInstall.failed", { defaultValue: "GPU bundle install failed." });
  return job.message || i18next.t("studio:picturePages.busy.gpuWorking", { defaultValue: "Working…" });
}
