/**
 * The sounds pack install notice under the Stable Audio rows: the sounds run in a pack of their own (about 1 GB of
 * Python packages), separate from the music pack, so a person who only wants songs never installs it.
 */
import { useTranslation } from "react-i18next";
import type { UseMusicState } from "../../hooks/useMusicState";
import { PackInstallNotice } from "./PackInstallNotice";
import { soundsPackGb } from "./soundsLogic";

export function SoundPackNotice({
  music,
  inCard,
}: {
  music: Pick<UseMusicState, "runtime" | "soundInstallJob" | "startSoundPackInstall" | "cancelSoundPackInstall">;
  inCard?: boolean;
}) {
  const { t } = useTranslation("studio");
  return (
    <PackInstallNotice
      pack={music.runtime?.sound}
      job={music.soundInstallJob}
      title={t("musicModels.sounds.pack.title", { defaultValue: "Install the sounds pack" })}
      failedTitle={t("musicModels.sounds.pack.failedTitle", { defaultValue: "The sounds pack could not be installed." })}
      body={t("musicModels.sounds.pack.body", {
        defaultValue: "Sound effects run in a small pack of their own. About {size} GB, installed once.",
        size: soundsPackGb(music.runtime?.sound?.lane),
      })}
      inCard={inCard}
      onInstall={() => void music.startSoundPackInstall()}
      onCancel={() => void music.cancelSoundPackInstall()}
    />
  );
}
