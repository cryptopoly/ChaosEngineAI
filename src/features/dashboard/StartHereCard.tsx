import type { ReactNode } from "react";
import { useTranslation } from "react-i18next";
import type { DownloadStatus } from "../../api";
import { Panel } from "../../components/Panel";
import { FitBadge } from "../../components/models/FitBadge";
import type { ChatPick } from "../../types";
import { number, sizeLabel } from "../../utils";
import { pickSummary } from "./chatPick";
import "./dashboard.css";

export interface StartHereCardProps {
  /** ``Recommendation.bestFit``; without it the card points at Chat Models. */
  pick: ChatPick | null | undefined;
  /** What the card says this computer is ("NVIDIA GPU, 24 GB VRAM"). */
  hardwareLabel: string;
  gpu: boolean;
  download?: DownloadStatus | null;
  onDownload?: (repo: string) => void;
  onOpenChatModels?: () => void;
  onOpenChat?: () => void;
}

/**
 * First run (no chat model on disk): the best fit for this computer and the one next step to a first chat
 * (D-105 E, UX declutter phase 8). Before the download the step is Download; while it runs, its progress; once
 * the model is on disk, Open Chat. "Other recommended models" stays beside it as the way to pick another row.
 */
export function StartHereCard({ pick, hardwareLabel, gpu, download, onDownload, onOpenChatModels, onOpenChat }: StartHereCardProps) {
  const { t } = useTranslation("dashboard");
  const state = download?.state ?? null;
  const onDisk = Boolean(pick) && (state === "completed" || Boolean(pick?.availableLocally));

  let nextStep: ReactNode = null;
  if (pick && onDisk) {
    nextStep = onOpenChat ? (
      <button className="primary-button" type="button" onClick={onOpenChat}>
        {t("startHere.openChat", { defaultValue: "Open Chat" })}
      </button>
    ) : (
      <button className="secondary-button" type="button" disabled>
        {t("startHere.downloaded", { defaultValue: "Downloaded" })}
      </button>
    );
  } else if (pick && state === "downloading") {
    nextStep = (
      <button className="secondary-button" type="button" disabled>
        {t("startHere.downloading", {
          defaultValue: "Downloading, {percent}%",
          percent: number(Math.max(0, Math.min(1, download?.progress ?? 0)) * 100, 0),
        })}
      </button>
    );
  } else if (pick && onDownload) {
    nextStep = (
      <button className="primary-button" type="button" onClick={() => onDownload(pick.repo)}>
        {pick.sizeGb
          ? t("startHere.downloadSize", { defaultValue: "Download ({size})", size: sizeLabel(pick.sizeGb) })
          : t("startHere.download", { defaultValue: "Download" })}
      </button>
    );
  }

  return (
    <Panel
      title={t("startHere.title", { defaultValue: "Start here" })}
      subtitle={
        pick
          ? t("startHere.subtitleBestFit", {
              defaultValue: "No chat model is downloaded yet. This is the one that fits this computer best ({hardware}).",
              hardware: hardwareLabel,
            })
          : t("startHere.subtitleNoPick", {
              defaultValue: "No chat model is downloaded yet ({hardware}).",
              hardware: hardwareLabel,
            })
      }
      className="span-2 start-here-card"
    >
      {pick ? (
        <div className="start-here-pick">
          <div className="start-here-pick__text">
            <span className="badge accent">{t("bestFit.badge", { defaultValue: "Best fit for this computer" })}</span>{" "}
            <strong>{pick.name}</strong> <FitBadge fit={pick.fit} />
            <p className="muted-text">{pickSummary(pick, gpu, t)}</p>
          </div>
          <div className="button-row" data-testid="start-here-next-step">
            {nextStep}
            {onOpenChatModels ? (
              <button className="secondary-button" type="button" onClick={onOpenChatModels}>
                {t("startHere.otherModels", { defaultValue: "Other recommended models" })}
              </button>
            ) : null}
          </div>
          {state === "failed" && download?.error ? <p className="callout error">{download.error}</p> : null}
          <p className="muted-text start-here-then">
            {t("startHere.step2", { defaultValue: "Open Chat and pick the model at the top of the thread." })}
          </p>
        </div>
      ) : (
        <div className="start-here-pick">
          <p className="muted-text">
            {t("startHere.noPick", {
              defaultValue: "No catalogue model fits this computer comfortably. Chat Models lists every model with a fit verdict.",
            })}
          </p>
          {onOpenChatModels ? (
            <div className="button-row" data-testid="start-here-next-step">
              <button className="primary-button" type="button" onClick={onOpenChatModels}>
                {t("startHere.openModels", { defaultValue: "Open Chat Models" })}
              </button>
            </div>
          ) : null}
        </div>
      )}
    </Panel>
  );
}
