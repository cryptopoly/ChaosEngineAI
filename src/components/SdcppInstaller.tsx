/**
 * The Install button for stable-diffusion.cpp (D0297) with everything around it: the download's size, its progress and
 * Cancel, a plain error with Try again, or why this computer has no ready-made build. Used by the Setup card, and meant
 * for every screen that says this engine is missing.
 */
import type { TFunction } from "i18next";
import { useTranslation } from "react-i18next";

import type { SdcppStatus } from "../api/sdcpp";
import type { UseSdcppInstallReturn } from "../hooks/useSdcppInstall";
import { formatBytes } from "../utils/format";

/** Why there is no ready-made build for this computer. */
function reasonText(status: SdcppStatus, t: TFunction<"common">): string {
  switch (status.reasonCode) {
    case "macTooOld":
      return t("sdcpp.reason.macTooOld", { defaultValue: "The ready-made build needs macOS 26 or newer." });
    case "macIntel":
      return t("sdcpp.reason.macIntel", { defaultValue: "The app installs the ready-made build only on Macs with Apple silicon, and only when the app itself does not run through Rosetta." });
    case "windowsArm":
      return t("sdcpp.reason.windowsArm", { defaultValue: "There is no ready-made build for Windows on ARM." });
    case "linuxArm":
      return t("sdcpp.reason.linuxArm", { defaultValue: "There is no ready-made build for Linux on ARM." });
    case "linuxTooOld":
      return t("sdcpp.reason.linuxTooOld", {
        defaultValue: "The ready-made build needs a newer Linux system: glibc 2.39, as in Ubuntu 24.04, Debian 13 or Fedora 40.",
      });
    case "noVulkanWindows":
      return t("sdcpp.reason.noVulkanWindows", {
        defaultValue: "The ready-made build needs a graphics driver with Vulkan, and none was found. Install or update the driver of your graphics card.",
      });
    case "noVulkanLinux":
      return t("sdcpp.reason.noVulkanLinux", {
        defaultValue: "The ready-made build needs the Vulkan library, and it was not found. It is the package libvulkan1 on Ubuntu and Debian, vulkan-loader on Fedora.",
      });
    default:
      return t("sdcpp.reason.unsupported", { defaultValue: "There is no ready-made build for this computer." });
  }
}

/** What went wrong and what to do about it; the backend's own words go below it as a detail. */
function errorText(code: string | null, t: TFunction<"common">): string {
  switch (code) {
    case "network":
      return t("sdcpp.error.network", { defaultValue: "The download failed. Check your internet connection and try again: it carries on where it stopped." });
    case "checksum":
      return t("sdcpp.error.checksum", { defaultValue: "The downloaded file is not the one this app expects, so it was not used." });
    case "disk":
      return t("sdcpp.error.disk", { defaultValue: "There is not enough free disk space. Free some and try again." });
    case "archive":
      return t("sdcpp.error.archive", { defaultValue: "The download could not be unpacked." });
    case "visualCpp":
      return t("sdcpp.error.visualCpp", { defaultValue: "Windows needs the Microsoft Visual C++ Redistributable (x64) for this. Install it from Microsoft, then try again." });
    case "library":
      return t("sdcpp.error.library", { defaultValue: "Your Linux system lacks a library this needs. Install it, then try again." });
    case "noGpu":
      return t("sdcpp.error.noGpu", { defaultValue: "It started but found no graphics card it can use. Update the graphics driver, then try again." });
    case "start":
      return t("sdcpp.error.start", { defaultValue: "It was downloaded but does not start on this computer." });
    default:
      return t("sdcpp.error.other", { defaultValue: "The install failed." });
  }
}

export function SdcppInstaller({ installer }: { installer: UseSdcppInstallReturn }) {
  const { t } = useTranslation("common");
  const { status, requestError, busy, install, cancel } = installer;
  if (!status) return null;
  const { job } = status;
  const { running } = job;

  if (!running && !status.canInstall) {
    return (
      <p className="muted-text">
        {reasonText(status, t)}{" "}
        {t("sdcpp.buildYourself", { script: status.buildScript, defaultValue: "If you have the app's source code, {script} builds it." })}
      </p>
    );
  }

  const phase = job.cancelling
    ? t("sdcpp.phase.cancelling", { defaultValue: "Cancelling…" })
    : job.phase === "downloading"
      ? t("sdcpp.phase.downloading", {
          done: formatBytes(job.bytesDone), total: formatBytes(job.bytesTotal), defaultValue: "Downloading: {done} of {total}",
        })
      : job.phase === "unpacking"
        ? t("sdcpp.phase.unpacking", { defaultValue: "Unpacking…" })
        : t("sdcpp.phase.checking", { defaultValue: "Checking that it runs on this computer…" });
  const failed = job.phase === "error";
  const size = formatBytes(status.downloadBytes ?? 0);
  // One button for Install and Cancel, and ``aria-disabled`` while it waits: a button that is replaced or ``disabled``
  // loses the keyboard focus.
  const waiting = busy || (running && job.cancelling);
  return (
    <>
      {running ? (
        <div className="video-upscale-install__progress">
          <progress
            max={1}
            value={job.phase === "downloading" ? job.bytesDone / Math.max(1, job.bytesTotal) : undefined}
            aria-label={t("sdcpp.progress", { defaultValue: "Install progress of stable-diffusion.cpp" })}
          />
          <span className="muted-text">{phase}</span>
        </div>
      ) : null}
      {failed ? (
        <div role="alert">
          <p className="error-text">{errorText(job.errorCode, t)}</p>
          {job.error ? <p className="muted-text">{job.error}</p> : null}
        </div>
      ) : null}
      {requestError ? <p className="error-text" role="alert">{requestError}</p> : null}
      {job.phase === "cancelled" ? (
        <p className="muted-text" role="status">
          {t("sdcpp.cancelled", { defaultValue: "The install was cancelled. Installing again carries on where the download stopped." })}
        </p>
      ) : null}
      <div className="button-row">
        <button
          type="button"
          className={running ? "secondary-button" : "primary-button"}
          aria-disabled={waiting || undefined}
          style={waiting ? { opacity: 0.4, cursor: "not-allowed" } : undefined}
          onClick={waiting ? undefined : running ? cancel : install}
        >
          {running
            ? t("sdcpp.cancel", { defaultValue: "Cancel" })
            : failed
              ? t("sdcpp.retry", { size, defaultValue: "Try again ({size})" })
              : status.updateAvailable
                ? t("sdcpp.update", { size, defaultValue: "Update ({size})" })
                : t("sdcpp.install", { size, defaultValue: "Install ({size})" })}
        </button>
      </div>
    </>
  );
}
