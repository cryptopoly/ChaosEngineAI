import { useTranslation } from "react-i18next";

import { SdcppInstaller } from "../../components/SdcppInstaller";
import { useSdcppInstall } from "../../hooks/useSdcppInstall";

/**
 * Settings > Accelerators: stable-diffusion.cpp, which the GGUF picture and video models and the image upscaler run on
 * (D0297). Says which copy is in use and offers the ready-made build where it would change something.
 */
export function SdcppPanel({ backendOnline }: { backendOnline: boolean }) {
  const { t } = useTranslation("common");
  const installer = useSdcppInstall(backendOnline);
  const { status, busy, remove, requestError } = installer;

  if (!backendOnline || !status) return null;

  const inUse = (() => {
    switch (status.source) {
      case "installed":
        return status.updateAvailable
          ? t("sdcpp.installedOlder", {
              build: status.installedBuild, pinned: status.pinnedBuild,
              defaultValue: "Installed: build {build}. This version of the app comes with build {pinned}; the installed one is used until you update.",
            })
          : t("sdcpp.installed", { build: status.installedBuild, defaultValue: "Installed: build {build}." });
      case "own":
        return status.ownBuildOutdated !== null
          ? t("sdcpp.ownOutdated", {
              build: status.ownBuildOutdated, path: status.path, pinned: status.pinnedBuild,
              defaultValue: "In use: your own build {build} in {path}. Some models need a newer one. Install build {pinned} and the app uses that instead; yours stays where it is.",
            })
          : t("sdcpp.own", { path: status.path, defaultValue: "In use: your own build in {path}." });
      case "bundled":
        return t("sdcpp.bundled", { path: status.path, defaultValue: "In use: {path}." });
      default:
        return t("sdcpp.notInstalled", { defaultValue: "Not installed. Until it is, those models and the upscaler cannot run." });
    }
  })();
  // An own or bundled copy stays the one that runs, so installing another beside it would change nothing.
  const offer = status.job.running || status.source === null
    || (status.source === "installed" && status.updateAvailable)
    || (status.source === "own" && status.ownBuildOutdated !== null);

  return (
    <section className="accelerators-boost-pack" style={{ marginTop: 18 }}>
      <header className="accelerators-boost-pack-header">
        <h3 style={{ margin: 0, fontSize: "0.98rem", fontWeight: 600 }}>
          {t("sdcpp.title", { defaultValue: "stable-diffusion.cpp" })}
        </h3>
        <p className="muted-text" style={{ margin: "4px 0 0", fontSize: "0.84rem" }}>
          {t("sdcpp.description", {
            defaultValue: "Makes pictures and clips with the GGUF models, such as Qwen-Image 2.1, and upscales pictures. The build comes from the project's own releases on GitHub.",
          })}
        </p>
      </header>
      <div style={{ marginTop: 10, fontSize: "0.84rem" }}>
        <p className="muted-text" style={{ margin: "0 0 8px" }}>{inUse}</p>
        {status.brokenOwnBuild ? (
          <p className="muted-text" style={{ margin: "0 0 8px" }}>
            {t("sdcpp.ownBroken", {
              path: status.brokenOwnBuild,
              defaultValue: "Your own build in {path} does not start on this computer, so the app does not use it. It stays where it is.",
            })}
          </p>
        ) : null}
        {status.unusedBuild ? (
          <p className="muted-text" style={{ margin: "0 0 8px" }}>
            {t("sdcpp.unusedBuild", {
              defaultValue: "A downloaded build is on the disk, but the note of which one to use is missing or damaged, so the app does not use it. Install it again, or remove it.",
            })}
          </p>
        ) : null}
        {offer ? <SdcppInstaller installer={installer} /> : requestError ? <p className="error-text" role="alert">{requestError}</p> : null}
        {status.removable && !status.job.running ? (
          <div className="button-row" style={{ marginTop: 8 }}>
            <button type="button" className="secondary-button" disabled={busy} onClick={remove}>
              {status.installed || status.unusedBuild
                ? t("sdcpp.remove", { defaultValue: "Remove the downloaded build" })
                : t("sdcpp.removePartial", { defaultValue: "Delete the unfinished download" })}
            </button>
          </div>
        ) : null}
      </div>
    </section>
  );
}
