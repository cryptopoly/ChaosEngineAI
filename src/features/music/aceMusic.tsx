/**
 * The ACE Music rows' own parts: the pack notice, whether a row's pack is installed, and the attribution line. The
 * model's licence asks for the text "ACE Music" linked to its site, in view (not only on hover), on every screen
 * where its music is made or played, so the line is a button that opens the site in the browser.
 */
import { useTranslation } from "react-i18next";
import type { UseMusicState } from "../../hooks/useMusicState";
import type { MusicLicence, MusicModelVariant, MusicRuntimeStatus } from "../../types";
import { PackInstallNotice } from "./PackInstallNotice";

/** The pack's installed size: vLLM and PyTorch on an NVIDIA GPU, MLX on a Mac. */
export const ACE_MUSIC_PACK_GB_CUDA = 9.5;
export const ACE_MUSIC_PACK_GB = 1;

/** The part of the runtime that runs this row: ACE Music's service, or the music worker. */
export function runtimeFor(
  runtime: MusicRuntimeStatus | null | undefined,
  variant: Pick<MusicModelVariant, "pack"> | null | undefined,
): Pick<MusicRuntimeStatus, "installed" | "unavailableReason" | "unavailableCode" | "loadedModel" | "lane"> | null {
  if (!runtime) return null;
  return variant?.pack === "acemusic" ? runtime.acemusic ?? { ...runtime, installed: false, loadedModel: null } : runtime;
}

export function AceMusicPackNotice({
  music,
  inCard,
}: {
  music: Pick<UseMusicState, "runtime" | "aceMusicInstallJob" | "startAceMusicPackInstall" | "cancelAceMusicPackInstall">;
  inCard?: boolean;
}) {
  const { t } = useTranslation("studio");
  const pack = music.runtime?.acemusic;
  return (
    <PackInstallNotice
      pack={pack}
      job={music.aceMusicInstallJob}
      title={t("musicModels.aceMusic.pack.title", { defaultValue: "Install the ACE Music pack" })}
      failedTitle={t("musicModels.aceMusic.pack.failedTitle", { defaultValue: "The ACE Music pack could not be installed." })}
      body={t("musicModels.aceMusic.pack.body", {
        defaultValue: "ACE Music runs in a pack of its own. About {size} GB, installed once.",
        size: pack?.lane === "cuda" ? ACE_MUSIC_PACK_GB_CUDA : ACE_MUSIC_PACK_GB,
      })}
      inCard={inCard}
      onInstall={() => void music.startAceMusicPackInstall()}
      onCancel={() => void music.cancelAceMusicPackInstall()}
    />
  );
}

/** The licence's attribution: a link where the licence names a site, else the plain line. `inline` sits in a line. */
export function LicenceAttribution({
  licence,
  onOpenExternalUrl,
  inline = false,
}: {
  licence: Pick<MusicLicence, "attribution" | "attributionUrl"> | null | undefined;
  onOpenExternalUrl?: (url: string) => void;
  inline?: boolean;
}) {
  if (!licence?.attribution) return null;
  const { attribution, attributionUrl } = licence;
  const content = attributionUrl ? (
    <button type="button" className="link-button" title={attributionUrl} onClick={() => onOpenExternalUrl?.(attributionUrl)}>
      {attribution}
    </button>
  ) : (
    attribution
  );
  return inline ? (
    <span className="muted-text music-studio__attribution">{content}</span>
  ) : (
    <p className="muted-text music-studio__attribution">{content}</p>
  );
}
