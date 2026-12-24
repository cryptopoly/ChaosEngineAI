/**
 * The music pack's install notice. The pack runs the ACE-Step models only (ACE Music and the sounds have packs of their
 * own), so it names the model that needs it, and above the list it shows only for a model somebody chose (SND-12).
 */
import { useTranslation } from "react-i18next";
import type { UseMusicState } from "../../hooks/useMusicState";
import type { MusicModelVariant } from "../../types";
import { musicPackGb } from "./musicLogic";
import { PackInstallNotice } from "./PackInstallNotice";

export interface MusicPackBannerProps {
  music: Pick<UseMusicState, "runtime" | "installJob" | "startInstall" | "cancelInstall">;
  /** The model that needs the pack. */
  name: string;
  inCard?: boolean;
}

/** The model the banner above the list is for: one the pack runs that is chosen, downloading or downloaded; while the
 * pack installs or after it failed, any. Null = no banner. */
export function musicPackModel(music: Pick<UseMusicState, "variants" | "selectedModelId" | "downloads" | "installJob">): MusicModelVariant | null {
  const own = music.variants.filter((variant) => variant.kind !== "sound" && variant.pack !== "acemusic");
  const wanted = own.find((variant) => variant.id === music.selectedModelId)
    ?? own.find((variant) => variant.availableLocally || music.downloads[variant.repo]);
  return wanted ?? (music.installJob?.running || music.installJob?.error ? own[0] ?? null : null);
}

export function MusicPackBanner({ music, name, inCard }: MusicPackBannerProps) {
  const { t } = useTranslation("studio");
  return (
    <PackInstallNotice
      pack={music.runtime}
      job={music.installJob}
      title={t("musicPages.packNeeded", { defaultValue: "{name} needs the music pack", name })}
      action={t("musicModels.pack.install", { defaultValue: "Install the music pack" })}
      failedTitle={t("musicModels.pack.failedTitle", { defaultValue: "The music pack could not be installed." })}
      body={t("musicPages.packBody", {
        defaultValue: "It runs the ACE-Step models. About {size} GB, installed once.",
        size: musicPackGb(music.runtime?.lane),
      })}
      inCard={inCard}
      onInstall={() => void music.startInstall()}
      onCancel={() => void music.cancelInstall()}
    />
  );
}
