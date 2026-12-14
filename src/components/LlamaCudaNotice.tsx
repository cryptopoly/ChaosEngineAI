import { useState } from "react";
import { useTranslation } from "react-i18next";

import { useLlamaCudaInstall } from "../hooks/useLlamaCudaInstall";

const HIDDEN_KEY = "chaosengine.llamaCudaNoticeHidden";

function hiddenBefore(): boolean {
  try {
    return window.localStorage.getItem(HIDDEN_KEY) === "1";
  } catch {
    return false;
  }
}

/**
 * One line in the chat launch dialog for a GGUF model on an NVIDIA PC without the CUDA llama-server:
 * chat runs on the bundled Vulkan build until it is installed. The install used to sit only under
 * Settings > Diagnostics, apart from the GPU runtime the Image and Video Studios offer, so a PC could
 * have the one and never the other (D0212). Hidden everywhere else, and once hidden here. Measured on an
 * RTX 4090 (b12969): CUDA reads prompts 16 to 23 % faster than Vulkan, replies at the same speed.
 */
export function LlamaCudaNotice() {
  const { t } = useTranslation("common");
  const [hidden, setHidden] = useState(hiddenBefore);
  const { status, job, error, running, install } = useLlamaCudaInstall(!hidden);

  const installedHere = job?.done === true && job.phase === "done";
  const offer = status?.state === "not-installed" && status.canInstall && !status.disabled;
  if (hidden || (!offer && !running && !installedHere && !job?.error)) return null;
  const hide = () => {
    try {
      window.localStorage.setItem(HIDDEN_KEY, "1");
    } catch {
      // Hidden for this dialog only.
    }
    setHidden(true);
  };

  const message = running
    ? `${job?.message || t("llamaCuda.noticeInstalling", { defaultValue: "Installing the CUDA build..." })} ${Math.round(job?.percent ?? 0)}%`
    : installedHere
      ? t("llamaCuda.noticeDone", { defaultValue: "CUDA build installed. The model you load next runs on it." })
      : status?.outdatedTag
        ? t("llamaCuda.noticeOutdated", {
            old: status.outdatedTag,
            tag: status.tag,
            defaultValue:
              "Your CUDA build ({old}) is older than this version of the app needs ({tag}). Chat models run on the Vulkan build until you update it.",
          })
        : t("llamaCuda.notice", {
          defaultValue:
            "Chat models run on the Vulkan build. On this NVIDIA card the CUDA build reads prompts faster; replies run at the same speed.",
        });

  return (
    <div className="llama-cuda-notice" role="status">
      <span className="muted-text">{message}</span>
      {offer && !running ? (
        <>
          <button type="button" className="secondary-button" onClick={() => void install()}>
            {status?.outdatedTag
              ? t("llamaCuda.noticeUpdate", { defaultValue: "Update CUDA build" })
              : t("llamaCuda.noticeInstall", { defaultValue: "Install CUDA build" })}
          </button>
          <button type="button" className="link-button" onClick={hide}>
            {t("llamaCuda.noticeHide", { defaultValue: "Hide" })}
          </button>
        </>
      ) : null}
      {error || job?.error ? <span className="llama-cuda-notice-error">{error || job?.error}</span> : null}
    </div>
  );
}
