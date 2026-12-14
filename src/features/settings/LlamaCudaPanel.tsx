import { useTranslation } from "react-i18next";

import { useLlamaCudaInstall } from "../../hooks/useLlamaCudaInstall";

/**
 * Settings > Accelerators: install the NVIDIA CUDA build of llama-server on
 * Linux (x86_64 and ARM64, e.g. DGX Spark) and Windows. Shown only when the
 * backend sees a supported host with an NVIDIA driver; a driver that is too
 * old shows why instead of an install button. The bundled build stays in use
 * until the CUDA build lists a CUDA device. The chat launch dialog offers the
 * same install (``LlamaCudaNotice``).
 */
export function LlamaCudaPanel({ backendOnline }: { backendOnline: boolean }) {
  const { t } = useTranslation("common");
  const { status, job, error, running, install } = useLlamaCudaInstall(backendOnline);

  if (!backendOnline || !status?.supported) return null;

  const state = status.driverTooOld
    ? t("llamaCuda.driverTooOld", {
        defaultValue: "The NVIDIA driver is too old for the CUDA llama-server. Update the driver, then install again.",
      })
    : status.inUse
    ? t("llamaCuda.inUse", { defaultValue: "In use: GGUF chat models run on CUDA." })
    : status.installed
      ? t("llamaCuda.installedNoDevice", {
          defaultValue: "Installed, but it found no CUDA device. Check the NVIDIA driver (nvidia-smi).",
        })
      : status.outdatedTag
        ? t("llamaCuda.noticeOutdated", {
            old: status.outdatedTag,
            tag: status.tag,
            defaultValue:
              "Your CUDA build ({old}) is older than this version of the app needs ({tag}). Chat models run on the Vulkan build until you update it.",
          })
        : t("llamaCuda.notInstalled", {
          defaultValue: "Not installed. GGUF chat models run on the bundled Vulkan build, which also uses the GPU.",
        });

  return (
    <section className="accelerators-boost-pack" style={{ marginTop: 18 }}>
      <header className="accelerators-boost-pack-header">
        <h3 style={{ margin: 0, fontSize: "0.98rem", fontWeight: 600 }}>
          {t("llamaCuda.title", { defaultValue: "CUDA build for chat models (NVIDIA)" })}
        </h3>
        <p className="muted-text" style={{ margin: "4px 0 0", fontSize: "0.84rem" }}>
          {t("llamaCuda.description", {
            cuda: status.cudaVersion ?? "",
            tag: status.tag,
            defaultValue:
              "Runs GGUF chat models with CUDA {cuda} (llama.cpp {tag}) in place of the bundled Vulkan build: prompts are read faster, replies at about the same speed. The download includes the CUDA runtime.",
          })}
        </p>
      </header>
      <div style={{ display: "flex", alignItems: "center", gap: 12, marginTop: 10 }}>
        <span className="muted-text" style={{ flex: 1, fontSize: "0.84rem" }}>
          {running ? `${job?.message || ""} ${Math.round(job?.percent ?? 0)}%` : state}
        </span>
        {!status.inUse && status.canInstall ? (
          <button type="button" className="secondary-button" disabled={running} onClick={() => void install()}>
            {status.installed
              ? t("llamaCuda.reinstall", { defaultValue: "Reinstall" })
              : status.outdatedTag
                ? t("llamaCuda.noticeUpdate", { defaultValue: "Update CUDA build" })
                : t("llamaCuda.install", { defaultValue: "Install" })}
          </button>
        ) : null}
      </div>
      {job?.done && job.phase === "done" ? (
        <p className="muted-text" style={{ margin: "6px 0 0", fontSize: "0.82rem" }}>{job.message}</p>
      ) : null}
      {error || job?.error ? (
        <p className="muted-text" style={{ color: "rgb(252, 165, 165)", margin: "6px 0 0", fontSize: "0.82rem" }}>
          {error || job?.error}
        </p>
      ) : null}
    </section>
  );
}
