/**
 * The top of the Music Studio form (D0173), the same for Music and Sounds: the Music | Sounds switch, the model
 * picker and one status line. The line never says ready while the pack, the model or the licence a run needs is
 * missing; it names the missing part instead. Its Details hold the fit verdict and the numbers behind it. The
 * model licence's attribution ("Powered by Stability AI", "ACE Music") stays in view at the end of the line, as the
 * licence asks.
 */
import { useTranslation } from "react-i18next";
import { FitBadge } from "../../components/models";
import { fitLabel, fitTooltip } from "../../components/models/FitBadge";
import { readFit, type Fit } from "../../components/models/fit";
import { ModelAdviceLine } from "../../components/studio/ModelAdvice";
import { adviceOptionLabel, recommendedFirst, recommendedFor } from "../../components/studio/adviceText";
import { StudioStatusLine, type StudioModelState } from "../../components/studio/StudioStatusLine";
import type { AdviceJob } from "../../types";
import type { UseMusicState } from "../../hooks/useMusicState";
import { LicenceAttribution, runtimeFor } from "./aceMusic";
import { isLicenceAccepted } from "./musicLicence";
import { noSongModelFits } from "./musicLogic";
import { soundBlocker, type SoundBlocker } from "./soundsLogic";

const STUDIO_MODES = ["music", "sounds"] as const;

/** The first thing missing before a sound can be made (`soundBlocker`), read from the music state; null = ready. */
export function currentSoundBlocker(music: UseMusicState): SoundBlocker {
  const { runtime, soundVariant } = music;
  const licence = soundVariant?.licence ?? null;
  return soundBlocker({
    catalogLoaded: music.catalogLoaded && Boolean(runtime),
    variant: soundVariant,
    packInstalled: Boolean(runtime?.sound?.installed),
    unavailableReason: runtime?.sound?.unavailableReason ?? null,
    licenceAccepted: soundVariant && licence ? isLicenceAccepted(soundVariant.id, licence.id) : false,
  });
}

/** Music can run: the chosen model's pack, the model itself and a computer that runs it. */
export function musicReady(music: UseMusicState): boolean {
  const { selectedVariant } = music;
  const runtime = runtimeFor(music.runtime, selectedVariant);
  return Boolean(runtime?.installed) && music.hasInstalledModel && !runtime?.unavailableReason && Boolean(selectedVariant?.availableLocally);
}

/** No song model fits this computer and the chosen one is not downloaded: the Studio asks for no pack and no download. */
export function noSongHere(music: Pick<UseMusicState, "variants" | "selectedVariant">): boolean {
  return noSongModelFits(music.variants) && !music.selectedVariant?.availableLocally;
}

function FitDetails({ fit }: { fit: Fit }) {
  const { t } = useTranslation("library");
  return (
    <div className="music-studio__details">
      <FitBadge fit={fit} />
      {fitTooltip(fit, t)
        .split("\n")
        .map((line) => <p key={line} className="muted-text">{line}</p>)}
    </div>
  );
}

export interface MusicStudioHeaderProps {
  music: UseMusicState;
  /** The fit verdict of the run (the estimate's, else the row's). */
  fit?: unknown;
  /** Opens the attribution link of a licence that names a site. */
  onOpenExternalUrl?: (url: string) => void;
  /** Opens Music and Audio > Models, where the recommended model is downloaded when it is not installed. */
  onGetModel?: () => void;
}

export function MusicStudioHeader({ music, fit, onOpenExternalUrl, onGetModel }: MusicStudioHeaderProps) {
  const { t } = useTranslation("studio");
  const { t: tLibrary } = useTranslation("library");
  const { runtime, selectedVariant, installedVariants, soundVariant } = music;
  const studioMode = soundVariant ? music.studioMode : "music";
  const soundsMode = studioMode === "sounds";
  const modeLabels: Record<(typeof STUDIO_MODES)[number], string> = {
    music: t("musicStudio.studioMode.music", { defaultValue: "Music" }),
    sounds: t("musicStudio.studioMode.sounds", { defaultValue: "Sounds" }),
  };

  const variant = soundsMode ? soundVariant : selectedVariant;
  const musicRuntime = runtimeFor(runtime, selectedVariant);
  const variants = soundsMode ? (music.installedSoundVariants ?? []) : installedVariants;
  const verdict = readFit(fit ?? variant?.fit);
  // The advice is for the job in hand: a song or an instrumental in Music, a sound effect (or a loop) in Sounds.
  const jobs: AdviceJob[] = soundsMode ? ["sound", "instrumental"] : [music.studio.form.mode === "song" ? "song" : "instrumental"];
  const tf = t as unknown as (key: string, options: Record<string, unknown>) => string;

  // State and the reason it is not ready, in the order the user fixes things.
  let state: StudioModelState = "notInstalled";
  let label: string | undefined;
  let loading = !music.catalogLoaded || !runtime;
  if (soundsMode) {
    const blocker = currentSoundBlocker(music);
    loading = loading || blocker === "loading";
    if (blocker === null) {
      state = runtime?.sound?.loadedModel && runtime.sound.loadedModel === soundVariant?.engineModel ? "ready" : "loadsOnFirstRun";
    } else if (blocker === "unsupported") {
      label = t("musicStudio.status.unsupported", { defaultValue: "Not available on this computer" });
    } else if (blocker === "licence") {
      label = t("musicStudio.status.licence", { defaultValue: "Licence not accepted yet" });
    } else if (blocker === "textEncoder") {
      label = t("musicStudio.status.textEncoder", { defaultValue: "Text encoder missing" });
    } else if (blocker === "pack") {
      label = t("musicStudio.status.soundsPack", { defaultValue: "Sounds pack not installed" });
    }
  } else if (musicReady(music)) {
    state = musicRuntime?.loadedModel && musicRuntime.loadedModel === selectedVariant?.engineModel ? "ready" : "loadsOnFirstRun";
  } else if (musicRuntime?.unavailableReason) {
    label = t("musicStudio.status.unsupported", { defaultValue: "Not available on this computer" });
  } else if (musicRuntime && !musicRuntime.installed && !noSongHere(music)) {
    label = selectedVariant?.pack === "acemusic"
      ? t("musicStudio.status.aceMusicPack", { defaultValue: "ACE Music pack not installed" })
      : t("musicStudio.status.musicPack", { defaultValue: "Music pack not installed" });
  }

  return (
    <div className="music-studio__model-bar">
      {soundVariant ? (
        <div className="segmented music-studio__studio-modes" role="group" aria-label={t("musicStudio.studioMode.label", { defaultValue: "Music or sound effects" })}>
          {STUDIO_MODES.map((mode) => (
            <button
              key={mode}
              type="button"
              className={`segment${studioMode === mode ? " active" : ""}`}
              aria-pressed={studioMode === mode}
              disabled={music.studio.running || music.sounds.running}
              onClick={() => music.setStudioMode(mode)}
            >
              {modeLabels[mode]}
            </button>
          ))}
        </div>
      ) : null}
      {variants.length > 1 ? (
        <select
          className="text-input music-studio__model-picker"
          aria-label={
            soundsMode
              ? t("musicStudio.sounds.modelPicker", { defaultValue: "Sound model" })
              : t("musicStudio.modelPicker", { defaultValue: "Music model" })
          }
          value={variant?.id ?? ""}
          disabled={soundsMode ? music.sounds.running : music.studio.running}
          onChange={(event) => (soundsMode ? music.setSelectedSoundModelId(event.target.value) : music.setSelectedModelId(event.target.value))}
        >
          {recommendedFirst(variants, jobs).map((option) => (
            <option key={option.id} value={option.id}>
              {adviceOptionLabel(tf, option.name, option, jobs)}
            </option>
          ))}
        </select>
      ) : variant ? (
        <span className="music-studio__model">{variant.name}</span>
      ) : null}
      {variant && !loading ? (
        <ModelAdviceLine
          showPictureInput={false}
          row={variant}
          jobs={jobs}
          suggest={recommendedFor(soundsMode ? music.soundVariants : music.variants, jobs[0])}
          onGet={onGetModel}
        />
      ) : null}
      {variant && !loading ? (
        <StudioStatusLine
          state={state}
          label={label}
          sizeGb={variant.sizeGb}
          facts={[verdict && fitLabel(verdict, tLibrary)]}
          details={verdict ? <FitDetails fit={verdict} /> : undefined}
          action={<LicenceAttribution inline licence={variant.licence} onOpenExternalUrl={onOpenExternalUrl} />}
        />
      ) : (
        <LicenceAttribution licence={variant?.licence} onOpenExternalUrl={onOpenExternalUrl} />
      )}
    </div>
  );
}
