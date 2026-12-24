/**
 * The first card of Music and Audio > Models, while nothing to make songs with is installed: the one model to start
 * with and one button that takes its licence, its pack and its files in that order. It names a song model only when the
 * catalogue recommends it or it fits; where none does it says so and names the sound model that runs here (SND-03).
 */
import { useTranslation } from "react-i18next";
import { recommendedFor } from "../../components/studio/adviceText";
import type { UseMusicState } from "../../hooks/useMusicState";
import type { MusicModelVariant } from "../../types";
import { AceMusicPackNotice, runtimeFor } from "./aceMusic";
import { MusicPackBanner } from "./MusicPackBanner";
import { SoundPackNotice } from "./SoundPackNotice";
import { isInstalled, noSongModelFits, songModelFor, type MusicMode } from "./musicLogic";

export type MusicPack = "music" | "acemusic" | "sound";

export function packOf(variant: Pick<MusicModelVariant, "kind" | "pack">): MusicPack {
  return variant.kind === "sound" ? "sound" : variant.pack === "acemusic" ? "acemusic" : "music";
}

/** What the card leads with. `variant` is null when no song model fits and no sound model is recommended either. */
export interface MusicLead {
  variant: MusicModelVariant | null;
  noSong: boolean;
}

type LeadState = Pick<UseMusicState, "variants" | "soundVariants" | "runtime" | "downloads" | "installJob" | "aceMusicInstallJob" | "soundInstallJob">;

/** The pack a row runs in, and its install job. */
function packState(music: LeadState, variant: MusicModelVariant) {
  const which = packOf(variant);
  if (which === "sound") return { pack: music.runtime?.sound, job: music.soundInstallJob };
  return { pack: runtimeFor(music.runtime, variant), job: which === "acemusic" ? music.aceMusicInstallJob : music.installJob };
}

/** The pack still has something to say: it is missing, installing or failed. */
function packOpen({ pack, job }: ReturnType<typeof packState>): boolean {
  return Boolean(pack) && (!pack?.installed || Boolean(job?.running) || Boolean(job?.error));
}

/** The lead for a computer that runs music, or null for no card. `film` is the model the film that opened the page
 * picked; without one there is a card only until a song model is installed. */
export function musicLead(music: LeadState, mode: MusicMode, film: MusicModelVariant | null, needsLicence: (variant: MusicModelVariant) => boolean): MusicLead | null {
  if (!music.runtime || (!film && music.variants.some(isInstalled))) return null;
  const song = film ?? songModelFor(music.variants, mode);
  const noSong = !song && noSongModelFits(music.variants);
  if (!song && !noSong) return null;
  const pick = song ? null : recommendedFor(music.soundVariants ?? [], "sound");
  const variant = song ?? (music.soundVariants ?? []).find((row) => row.id === pick?.id) ?? null;
  // Its files are here or on their way and its pack is ready: the row and the Studio go on from here.
  if (variant && !needsLicence(variant) && !packOpen(packState(music, variant)) && (isInstalled(variant) || music.downloads[variant.repo])) return null;
  if (variant && packState(music, variant).pack?.unavailableReason) return null;
  return { variant, noSong };
}

export interface MusicFirstCardProps {
  music: UseMusicState;
  lead: MusicLead;
  /** The name of the film whose pick this is. */
  film: string | null;
  needsLicence: boolean;
  onAcceptLicence: () => void;
}

export function MusicFirstCard({ music, lead, film, needsLicence, onAcceptLicence }: MusicFirstCardProps) {
  const { t } = useTranslation("studio");
  const { variant } = lead;
  if (!variant) {
    return (
      <div className="callout quiet music-models__first-run">
        <p>{t("musicPages.noSong", { defaultValue: "No song model fits this computer." })}</p>
      </div>
    );
  }
  const facts = { name: variant.name, size: `${variant.sizeGb.toFixed(1)} GB`, licence: variant.licence?.name ?? "" };
  const state = packState(music, variant);
  const which = packOf(variant);
  // The files can come down while the pack installs.
  const canDownload = Boolean(state.pack?.installed || state.job?.running) && !isInstalled(variant) && !music.downloads[variant.repo];

  return (
    <div className="callout quiet music-models__first-run">
      <p>
        {film
          ? t("musicModels.empty.filmPick", { defaultValue: "{film} makes its music with {name} ({size}, {licence}).", film, ...facts })
          : lead.noSong
            ? t("musicPages.noSongSound", {
                defaultValue: "No song model fits this computer. {name} makes sound effects here.",
                name: `${facts.name} (${facts.size}, ${facts.licence})`,
              })
            : variant.fit?.status === "tight"
              ? t("musicPages.firstTight", {
                  defaultValue: "Pick a music model to start. {name} ({size}, {licence}) runs on this computer, with little memory to spare.",
                  ...facts,
                })
              : t("musicModels.empty.firstRun", {
                  defaultValue: "Pick a music model to start. {name} ({size}, {licence}) fits this machine.",
                  ...facts,
                })}
      </p>
      {needsLicence ? (
        <div className="button-row">
          <button type="button" className="primary-button" onClick={onAcceptLicence}>
            {t("licence.action.accept", { defaultValue: "Accept licence" })}
          </button>
        </div>
      ) : (
        <>
          {which === "sound" ? (
            <SoundPackNotice music={music} inCard />
          ) : which === "acemusic" ? (
            <AceMusicPackNotice music={music} inCard />
          ) : (
            <MusicPackBanner music={music} name={variant.name} inCard />
          )}
          {canDownload ? (
            <div className="button-row">
              <button type="button" className="primary-button" onClick={() => void music.startDownload(variant.repo)}>
                {t("musicModels.empty.firstRunAction", { defaultValue: "Download {name}", name: variant.name })}
              </button>
            </div>
          ) : null}
        </>
      )}
    </div>
  );
}
