import { useEffect } from "react";
import { useTranslation } from "react-i18next";
import type { UseMfluxInstallReturn } from "../hooks/useMfluxInstall";
import { InstallLogPanel } from "./InstallLogPanel";

interface MfluxEngineBannerProps {
  /** Only models that run on the MLX engine show the banner. */
  modelNeedsMflux: boolean;
  /** The one install job of the app (``useMfluxInstall``): a download on the Models page can have started it. */
  install: UseMfluxInstallReturn;
}

/**
 * Tells the user when the selected image model runs on the mflux MLX engine
 * and that engine is not installed yet, with a one-click install into its own
 * environment. Renders nothing when the model does not need it, the engine is
 * already there, or this machine cannot run it.
 */
export function MfluxEngineBanner({ modelNeedsMflux, install }: MfluxEngineBannerProps) {
  const { t } = useTranslation("studio");
  const { mfluxJob, mfluxStatus, installingMflux, handleInstallMflux, refreshMfluxStatus } = install;

  useEffect(() => {
    if (modelNeedsMflux) void refreshMfluxStatus();
  }, [modelNeedsMflux, refreshMfluxStatus]);

  const outdated = Boolean(mfluxStatus?.installed && mfluxStatus.outdated);
  if (!modelNeedsMflux || !mfluxStatus || !mfluxStatus.supported || (mfluxStatus.installed && !outdated)) return null;

  const failed = mfluxJob?.phase === "error";
  return (
    <div className="callout image-callout">
      <p>
        {outdated
          ? t("image.mflux.outdated", {
              defaultValue:
                "The mflux engine installed here ({installed}) is older than this app expects ({required}), " +
                "so newer models such as FLUX 3 and Qwen-Image-2.1 Turbo will not run. Updating reinstalls " +
                "it in its own environment.",
              installed: mfluxStatus.version ?? "unknown",
              required: mfluxStatus.requiredVersion ?? "",
            })
          : t("image.mflux.notInstalled", {
              defaultValue:
                "This model runs on the mflux MLX engine, which is not installed yet. It installs into its own " +
                "environment (about 1.3 GB) and does not change the app's packages.",
            })}
      </p>
      {failed && mfluxJob?.error ? <p className="error-text">{mfluxJob.error}</p> : null}
      <div className="button-row">
        <button
          className="secondary-button"
          type="button"
          onClick={() => void handleInstallMflux().catch(() => undefined)}
          disabled={installingMflux}
        >
          {installingMflux
            ? t("image.mflux.installing", { defaultValue: "Installing…" })
            : failed
              ? t("image.mflux.retry", { defaultValue: "Retry install" })
              : outdated
                ? t("image.mflux.update", { defaultValue: "Update mflux engine" })
                : t("image.mflux.install", { defaultValue: "Install mflux engine" })}
        </button>
      </div>
      {mfluxJob && mfluxJob.phase !== "idle" && mfluxJob.phase !== "done" ? (
        <InstallLogPanel job={mfluxJob} variant="mflux" />
      ) : null}
    </div>
  );
}
