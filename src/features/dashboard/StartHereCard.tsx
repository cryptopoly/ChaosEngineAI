import type { ReactNode } from "react";
import { useTranslation } from "react-i18next";
import type { ModelsArea } from "../../components/models/modelEntry";
import { Panel } from "../../components/Panel";
import { HOME_STUDIO_ENABLED } from "../../constants/features";
import "./dashboard.css";

export interface StartHereCardProps {
  /** Open one area's Models page. */
  onOpenModels?: (area: ModelsArea) => void;
  /** Music and Audio is offered only with the home studio (`HOME_STUDIO_ENABLED`), and where it can run. */
  musicEnabled?: boolean;
  /** The one primary button: the first chat model for this computer (SHELL-16). Without it only the links show. */
  firstModel?: ReactNode;
}

/** The Models pages "Start here" links, in sidebar order. */
export function startHereAreas(musicEnabled: boolean = HOME_STUDIO_ENABLED): ModelsArea[] {
  return musicEnabled ? ["chat", "image", "video", "voice", "music"] : ["chat", "image", "video", "voice"];
}

/**
 * First run (no chat model on disk): every area needs a model before it can make anything. The one primary
 * button gets the first chat model for this computer (D0291); each area's Models page is a secondary link.
 */
export function StartHereCard({ onOpenModels, musicEnabled = HOME_STUDIO_ENABLED, firstModel }: StartHereCardProps) {
  const { t } = useTranslation("dashboard");
  const labels: Record<ModelsArea, string> = {
    chat: t("startHere.chatModels", { defaultValue: "Chat models" }),
    image: t("startHere.imageModels", { defaultValue: "Image models" }),
    video: t("startHere.videoModels", { defaultValue: "Video models" }),
    voice: t("startHere.voiceModels", { defaultValue: "Voice models" }),
    music: t("startHere.musicModels", { defaultValue: "Music and audio models" }),
  };
  return (
    <Panel
      title={t("startHere.title", { defaultValue: "Start here" })}
      subtitle={musicEnabled
        ? t("startHere.subtitle", {
          defaultValue: "To use Chat, Images, Video, Voice or Music and Audio, first download a model for it from that area's Models page.",
        })
        : t("firstModel.subtitleNoMusic", {
          defaultValue: "To use Chat, Images, Video or Voice, first download a model for it from that area's Models page.",
        })}
      className="span-2 start-here-card"
    >
      {firstModel}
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
