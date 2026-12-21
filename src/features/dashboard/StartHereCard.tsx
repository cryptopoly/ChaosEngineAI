import { useTranslation } from "react-i18next";
import type { ModelsArea } from "../../components/models/modelEntry";
import { Panel } from "../../components/Panel";
import { HOME_STUDIO_ENABLED } from "../../constants/features";
import { sizeLabel } from "../../utils";
import type { FirstRunPick } from "./chatPick";
import "./dashboard.css";

export interface StartHereCardProps {
  /** Open one area's Models page. */
  onOpenModels?: (area: ModelsArea) => void;
  /** Music and Audio is offered only with the home studio (`HOME_STUDIO_ENABLED`). */
  musicEnabled?: boolean;
  /** The catalogue's quality-ranked chat pick for this computer (SHELL-16); without one only the links show. */
  pick?: FirstRunPick | null;
  /** The pick is downloading already: the button opens Chat Models, where its progress shows. */
  pickDownloading?: boolean;
  /** Download the pick (the caller then opens Chat Models). */
  onGetPick?: (repo: string) => void;
}

/** The Models pages "Start here" links, in sidebar order. */
export function startHereAreas(musicEnabled: boolean = HOME_STUDIO_ENABLED): ModelsArea[] {
  return musicEnabled ? ["chat", "image", "video", "voice", "music"] : ["chat", "image", "video", "voice"];
}

/**
 * First run (no chat model on disk): every area needs a model before it can make anything. The one primary
 * button gets the chat model the catalogue ranks best for this computer (D0291); each area's Models page is a
 * secondary link.
 */
export function StartHereCard({
  onOpenModels, musicEnabled = HOME_STUDIO_ENABLED, pick = null, pickDownloading = false, onGetPick,
}: StartHereCardProps) {
  const { t } = useTranslation("dashboard");
  const labels: Record<ModelsArea, string> = {
    chat: t("startHere.chatModels", { defaultValue: "Chat models" }),
    image: t("startHere.imageModels", { defaultValue: "Image models" }),
    video: t("startHere.videoModels", { defaultValue: "Video models" }),
    voice: t("startHere.voiceModels", { defaultValue: "Voice models" }),
    music: t("startHere.musicModels", { defaultValue: "Music and audio models" }),
  };
  const offerPick = Boolean(pick && onGetPick && onOpenModels);
  const size = pick?.pick.sizeGb ? sizeLabel(pick.pick.sizeGb) : null;
  const fitLine = pick?.pick.tight
    ? t("startHere.pickTight", { defaultValue: "Runs on this computer with little memory to spare." })
    : t("startHere.pickFits", { defaultValue: "Fits this computer." });

  return (
    <Panel
      title={t("startHere.title", { defaultValue: "Start here" })}
      subtitle={t("startHere.subtitle", {
        defaultValue: "To use Chat, Images, Video, Voice or Music and Audio, first download a model for it from that area's Models page.",
      })}
      className="span-2 start-here-card"
    >
      {offerPick && pick ? (
        <div className="start-here-pick" data-testid="start-here-pick">
          <button
            className="primary-button"
            type="button"
            onClick={() => (pickDownloading ? onOpenModels?.("chat") : onGetPick?.(pick.repo))}
          >
            {pickDownloading
              ? t("startHere.pickDownloading", { defaultValue: "Downloading {name}: see it in Chat models", name: pick.pick.name })
              : t("startHere.getPick", { defaultValue: "Get {name}", name: pick.pick.name })}
          </button>
          <p className="help-text">
            {size
              ? t("startHere.pickSummary", {
                defaultValue: "The chat model ranked best for this computer. About {size} to download. {fit}",
                size,
                fit: fitLine,
              })
              : t("startHere.pickSummaryNoSize", {
                defaultValue: "The chat model ranked best for this computer. {fit}",
                fit: fitLine,
              })}
          </p>
        </div>
      ) : null}
      {onOpenModels ? (
        <div className="button-row" data-testid="start-here-links">
          {startHereAreas(musicEnabled).map((area) => (
            <button key={area} className="secondary-button" type="button" onClick={() => onOpenModels(area)}>
              {labels[area]}
            </button>
          ))}
        </div>
      ) : null}
    </Panel>
  );
}
