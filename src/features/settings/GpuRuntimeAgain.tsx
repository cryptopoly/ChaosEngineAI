/**
 * Settings > Diagnostics: "Install GPU runtime again", for a runtime that runs but lacks a package or has a broken one.
 * The Studios offer the same install only while the engine cannot run at all. It is the same background job, so an
 * install started there shows here too.
 */
import { useEffect } from "react";
import { useTranslation } from "react-i18next";
import { fetchJson, getGpuBundleStatus, startGpuBundleInstall } from "../../api";
import { InstallLogPanel } from "../../components/InstallLogPanel";
import { useInstallJob } from "../../hooks/useInstallJob";
import { appConfirmAction } from "../../utils/appConfirm";
import { gbFigure } from "../../utils/format";

interface GpuRuntimeInfo {
  /** Null where the app has no folder to install it in: then the install is not offered. */
  targetDir: string | null;
  approxDownloadBytes: number;
}

const GPU_RUNTIME = {
  start: () => startGpuBundleInstall(),
  readJob: () => getGpuBundleStatus(),
  readStatus: () => fetchJson<GpuRuntimeInfo>("/api/setup/gpu-bundle-info"),
  showFinished: true, // it still needs a restart of the backend, which forgets the job
};

export interface GpuRuntimeAgainProps {
  backendOnline: boolean;
  /** Another install writes to the same folder. */
  otherInstall: boolean;
  /** Tells the other installs when this one runs. */
  onInstalling: (installing: boolean) => void;
  onInstalled: () => Promise<void>;
}

export function GpuRuntimeAgain({ backendOnline, otherInstall, onInstalling, onInstalled }: GpuRuntimeAgainProps) {
  const { t } = useTranslation("diagnostics");
  const { job, status, installing, error, install, refresh } = useInstallJob(GPU_RUNTIME, onInstalled);

  useEffect(() => {
    if (backendOnline) void refresh();
  }, [backendOnline, refresh]);
  useEffect(() => onInstalling(installing), [installing, onInstalling]);

  if (!status?.targetDir) return null;
  const { targetDir, approxDownloadBytes } = status;
  const reason = error ?? (job?.phase === "error" ? job.error : null);
  // A package can fail while the install goes on to its end: then the job's own message says which.
  const failed = [...new Map(job?.attempts.map((tried) => [tried.package ?? tried.phase, tried.ok])).values()].includes(false);

  async function start() {
    const confirmed = await appConfirmAction(
      t("panel.gpuRuntime.confirm", {
        defaultValue:
          "Install the GPU runtime again? This downloads up to about {size} GB and replaces the packages in {folder}. If it stops halfway, pictures and clips may not run until it has been installed again.",
        size: gbFigure(approxDownloadBytes / 1e9),
        folder: targetDir,
      }),
      "reinstall",
    );
    if (confirmed) await install().catch(() => undefined); // `error` has the reason
  }

  return (
    <div className="diagnostics-actions" style={{ marginTop: 18 }}>
      <p className="muted-text" style={{ margin: "0 0 8px" }}>
        {t("panel.gpuRuntime.hint", {
          defaultValue:
            "Installs diffusers and the packages around it again, and PyTorch unless the tested one is already there. Use it when pictures or clips run, but a message says that a package is missing or broken.",
        })}
      </p>
      <div className="button-row">
        <button className="secondary-button" type="button" onClick={() => void start()} disabled={!backendOnline || otherInstall || installing}>
          {installing
            ? t("panel.gpuRuntime.installing", { defaultValue: "Installing GPU runtime..." })
            : t("panel.gpuRuntime.button", { defaultValue: "Install GPU runtime again" })}
        </button>
      </div>
      {reason ? <p className="error-text" role="alert">{reason}</p> : null}
      {job?.phase === "done" ? (
        <p className={failed ? "caution-text" : "muted-text"} role="status" style={{ margin: "8px 0" }}>
          {failed ? job.message : t("panel.gpuRuntime.installed", { defaultValue: "GPU runtime installed. Click Restart backend to use it." })}
        </p>
      ) : null}
      <InstallLogPanel job={job} />
    </div>
  );
}
