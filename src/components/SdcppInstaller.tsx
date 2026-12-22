/**
 * The Install button for stable-diffusion.cpp (D0297) with everything around it: the download's size, its progress and
 * Cancel, a plain error with Try again, or why this computer has no ready-made build. In Settings > Accelerators, and on
 * every screen that says this engine is missing (``EngineMissingNotice``).
 */
import type { TFunction } from "i18next";
import { useTranslation } from "react-i18next";

import type { SdcppStatus } from "../api/sdcpp";
import { useFocusHandOn } from "../hooks/useFocusHandOn";
import type { UseSdcppInstallReturn } from "../hooks/useSdcppInstall";
import { formatBytes } from "../utils/format";
import { sdcppReasonText } from "./studio/engineText";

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

/** Which builds are on the disk and cannot be used, so an engine that seems to be there is not called missing without a word. */
export function SdcppUnusable({ status }: { status: SdcppStatus }) {
  const { t } = useTranslation("common");
  return (
    <>
      {status.brokenOwnBuild ? (
        <p className="muted-text" style={{ margin: "0 0 8px", overflowWrap: "anywhere" }}>
          {t("sdcpp.ownBroken", {
            path: status.brokenOwnBuild,
            defaultValue: "Your own build in {path} does not start on this computer, so the app does not use it. It stays where it is.",
          })}
        </p>
      ) : null}
      {status.unusedBuild ? (
        <p className="muted-text" style={{ margin: "0 0 8px" }}>
          {t("sdcpp.unusedBuild", {
            defaultValue: "A downloaded build is on the disk, but the app cannot use it: it is damaged or does not start on this computer. Install it again, or remove it.",
          })}
        </p>
      ) : null}
    </>
  );
}

/** ``secondary``: the button is not the main one of its place. */
export function SdcppInstaller({ installer, secondary = false }: { installer: UseSdcppInstallReturn; secondary?: boolean }) {
  const { t } = useTranslation("common");
  const handOn = useFocusHandOn();
  const { status, requestError, busy, install, cancel } = installer;
  if (!status) return null;
  const { job } = status;
  const { running } = job;

  if (!running && !status.canInstall) {
    return (
      <p className="muted-text">
        {sdcppReasonText(status.reasonCode)}{" "}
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
  const cancelled = job.phase === "cancelled";
  const ended = failed || cancelled || requestError !== null;
  const size = formatBytes(status.downloadBytes ?? 0);
  // One button for Install and Cancel, and ``aria-disabled`` while it waits: a button that is replaced or ``disabled``
  // loses the keyboard focus.
  const waiting = busy || (running && job.cancelling);
  return (
    <>
      {/* All that a screen reader is told by itself: the start, a failure and a cancel, not each figure. It is there
          before it says something, or that is not heard. The end is the screen's own sentence. */}
      <div role="status" className={ended ? undefined : "sr-only"}>
        {running && !ended ? t("sdcpp.started", { defaultValue: "Installing stable-diffusion.cpp." }) : null}
        {failed ? (
          <>
            <p className="error-text">{errorText(job.errorCode, t)}</p>
            {job.error ? <p className="muted-text">{job.error}</p> : null}
          </>
        ) : null}
        {requestError ? <p className="error-text">{requestError}</p> : null}
        {cancelled ? (
          <p className="muted-text">
            {t("sdcpp.cancelled", { defaultValue: "The install was cancelled. Installing again carries on where the download stopped." })}
          </p>
        ) : null}
      </div>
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
      {!running && status.diskBytes ? (
        <p className="muted-text">
          {t("sdcpp.space", { size, space: formatBytes(status.diskBytes), defaultValue: "Downloads {size} and needs {space} of free disk space." })}
        </p>
      ) : null}
      <div className="button-row">
        <button
          ref={handOn}
          type="button"
          className={running || secondary ? "secondary-button" : "primary-button"}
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
