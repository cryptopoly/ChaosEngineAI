import { useTranslation } from "react-i18next";

import { InstallLogPanel } from "../../components/InstallLogPanel";
import { useVllmInstall } from "../../hooks/useVllmInstall";

/**
 * Settings > Accelerators on native Linux with an NVIDIA GPU: install vLLM into
 * its own environment, and say what to do with a copy an earlier version of the
 * app put into the shared packages folder (it is only reported, never removed).
 * Windows has the WSL bridge panel instead; on other hosts nothing shows.
 */
export function VllmPanel({ backendOnline }: { backendOnline: boolean }) {
  const { t } = useTranslation("common");
  const { status, job, error, running, install } = useVllmInstall(backendOnline);

  if (!backendOnline || !status?.supported) return null;

  const buttonLabel = running
    ? t("vllmPanel.installing", { defaultValue: "Installing..." })
    : status.updateAvailable
      ? t("vllmPanel.update", { version: status.pinnedVersion, defaultValue: "Update to {version}" })
      : status.installed
        ? t("vllmPanel.reinstall", { defaultValue: "Reinstall" })
        : t("vllmPanel.install", { defaultValue: "Install vLLM" });

  return (
    <section className="accelerators-boost-pack" style={{ marginTop: 18 }}>
      <header className="accelerators-boost-pack-header">
        <h3 style={{ margin: 0, fontSize: "0.98rem", fontWeight: 600 }}>
          {t("vllmPanel.title", { defaultValue: "vLLM (NVIDIA)" })}
        </h3>
        <p className="muted-text" style={{ margin: "4px 0 0", fontSize: "0.84rem" }}>
          {t("vllmPanel.description", {
            defaultValue:
              "Runs safetensors chat models, with DFlash drafts where one exists. It installs into its own environment with its own PyTorch, so it never changes the GPU runtime used for images and video. TriAttention does not run with it.",
          })}
        </p>
      </header>
      <div style={{ display: "flex", alignItems: "center", gap: 12, marginTop: 10 }}>
        <span className="muted-text" style={{ flex: 1, fontSize: "0.84rem" }}>
          {status.installed
            ? t("vllmPanel.installed", {
                version: status.version ?? "",
                path: status.venvPath,
                defaultValue: "vLLM {version} is installed in {path}.",
              })
            : t("vllmPanel.notInstalled", {
                version: status.pinnedVersion,
                path: status.venvPath,
                defaultValue: "Not installed. vLLM {version} goes into {path}; the download is several GB.",
              })}
        </span>
        <button
          type="button"
          className="secondary-button"
          disabled={running}
          onClick={() => void install()}
        >
          {buttonLabel}
        </button>
      </div>
      {status.sharedInstall ? (
        <p className="muted-text" role="note" style={{ margin: "8px 0 0", fontSize: "0.82rem" }}>
          {status.installed
            ? t("vllmPanel.sharedUnused", {
                version: status.sharedInstall.version,
                path: status.sharedInstall.path,
                defaultValue:
                  "An older vLLM {version} is still in the shared packages folder {path}. The app no longer uses it and has not removed anything. It may have replaced the GPU runtime's PyTorch there: click Install GPU runtime again under Settings > Diagnostics to put the tested version back. To free the space, delete the vllm folder and its vllm-*.dist-info folder.",
              })
            : t("vllmPanel.sharedInUse", {
                version: status.sharedInstall.version,
                path: status.sharedInstall.path,
                defaultValue:
                  "vLLM {version} is in the shared packages folder {path}, where it can replace the GPU runtime's PyTorch. Install vLLM here to move it to its own environment; nothing is deleted from the old folder.",
              })}
        </p>
      ) : null}
      {error ? (
        <p className="muted-text" role="alert" style={{ color: "var(--red-2)", margin: "6px 0 0", fontSize: "0.82rem" }}>
          {error}
        </p>
      ) : null}
      <InstallLogPanel job={job} variant="vllm" />
    </section>
  );
}
