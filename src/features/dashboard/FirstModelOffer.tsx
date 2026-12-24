import { useTranslation } from "react-i18next";
import type { DownloadStatus } from "../../api";
import { ModelDownloadProgress } from "../../components/models/ModelDownloadProgress";
import { resolveModelStatus } from "../../components/models/modelStatus";
import { sizeLabel } from "../../utils";
import type { FirstRunPick } from "./chatPick";

export interface FirstModelOfferProps {
  pick: FirstRunPick;
  /** The small model for a quick try, not the one recommended to start with. */
  quickTry?: boolean;
  /** Its download, if one was started: the offer shows how far it is, or why it failed. */
  download?: DownloadStatus | null;
  /** The one primary button of its place. */
  primary?: boolean;
  testId?: string;
  /** Start the download and open its row in Chat Models. */
  onGet: () => void;
  /** Open its row in Chat Models. */
  onOpen: () => void;
  /** Start the failed download again, and stay here. */
  onRetry: () => void;
}

/**
 * One chat model to get first, with its size, whether it fits, and its download: the same button in Start here
 * (Dashboard) and in Chat while there is no chat model (FS-04, FS-05, FS-07).
 */
export function FirstModelOffer({ pick, quickTry = false, download, primary = false, testId, onGet, onOpen, onRetry }: FirstModelOfferProps) {
  const { t } = useTranslation("dashboard");
  const { name } = pick;
  const size = pick.sizeGb ? sizeLabel(pick.sizeGb) : null;
  const running = download?.state === "downloading" || download?.state === "completed";
  const failed = download?.state === "failed";
  const fit = pick.fit === "partly"
    ? t("firstModel.fitPartly", { defaultValue: "Part of it stays in normal memory beside the graphics card, so replies are slower." })
    : pick.fit === "tight"
      ? t("startHere.pickTight", { defaultValue: "Runs on this computer with little memory to spare." })
      : t("startHere.pickFits", { defaultValue: "Fits this computer." });

  let about: string;
  if (quickTry) {
    about = t("firstModel.quickSummary", { defaultValue: "A small model that is soon ready. About {size} to download.", size: size ?? "" });
  } else if (!pick.ranked) {
    about = t("firstModel.suitsSummary", {
      defaultValue: "A chat model that runs well on this computer. About {size} to download.",
      size: size ?? "",
    });
  } else {
    about = size
      ? t("startHere.pickSummary", {
        defaultValue: "The chat model ranked best for this computer. About {size} to download. {fit}",
        size,
        fit,
      })
      : t("startHere.pickSummaryNoSize", { defaultValue: "The chat model ranked best for this computer. {fit}", fit });
  }

  return (
    <div className="first-model-offer" data-testid={testId}>
      <button className={primary ? "primary-button" : "secondary-button"} type="button" onClick={failed ? onRetry : running ? onOpen : onGet}>
        {running
          ? t("startHere.pickDownloading", { defaultValue: "Downloading {name}: see it in Chat models", name })
          : failed
            ? t("firstModel.tryAgain", { defaultValue: "Try again: {name}", name })
            : t("startHere.getPick", { defaultValue: "Get {name}", name })}
      </button>
      <div className="first-model-offer__about">
        <p className="help-text">
          <span className={`badge ${quickTry ? "muted" : "accent"}`}>
            {quickTry
              ? t("firstModel.quickBadge", { defaultValue: "For a quick try" })
              : t("firstModel.badge", { defaultValue: "Recommended to start with" })}
          </span>{" "}
          {about}
        </p>
        {failed ? (
          <p className="error-text" role="alert">
            {t("firstModel.failed", { defaultValue: "The download did not finish. {reason}", reason: (download.error ?? "").replace(/^Error: /, "") })}
          </p>
        ) : download ? (
          <ModelDownloadProgress status={resolveModelStatus({ availableLocally: false, hasLocalData: false }, { download })} />
        ) : null}
      </div>
    </div>
  );
}
