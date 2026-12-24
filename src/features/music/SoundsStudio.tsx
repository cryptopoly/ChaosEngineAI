/**
 * Music Studio > Sounds: describe a sound, pick a length (1 s up to the selected model's maximum: 11 s for Small,
 * 47 s for the full 1.0 model), press Make sound. Laid out like Music (D0173): the form on the left with the
 * description, the length slider, a Loop switch and the cost strip pinned under it with the one action, the
 * latest sound on the right; variations, steps and seed are in Options. Sounds come from Stable Audio Open, a
 * gated model: until the licence is accepted, the model downloaded and the sounds pack installed, the Studio says
 * which step is next in one sentence and opens Music and Audio Models. "Powered by Stability AI" stays in view
 * under the status line, as the licence asks. States: offline, loading, not ready, ready, queued, running, done,
 * error.
 */
import { useEffect, type KeyboardEvent, type ReactNode } from "react";
import { useTranslation } from "react-i18next";
import type { TabRequest } from "../../constants";
import { Disclosure } from "../../components/Disclosure";
import { LiveProgress, type LiveProgressPhase } from "../../components/LiveProgress";
import { RunEstimateStrip } from "../../components/RunEstimateStrip";
import { StudioShell } from "../../components/StudioShell";
import type { UseMusicState } from "../../hooks/useMusicState";
import { useRunFocus } from "../../hooks/useRunFocus";
import type { MusicResult } from "../../types";
import { useSendToStoryboard } from "../storyboard/useSendToStoryboard";
import { characters, isQueued, stripFromEstimate, type TFn } from "./musicLogic";
import { unsupportedText } from "./musicUnsupported";
import { currentSoundBlocker } from "./MusicStudioHeader";
import { MusicRunError, MusicStudioResult } from "./MusicStudioResult";
import { MusicSaveFields } from "./MusicSaveFields";
import {
  SOUND_CAPTION_MAX,
  againSoundForm,
  soundLimits,
  soundStepsOptions,
  soundsPackGb,
  validateSoundForm,
  varySoundForm,
  soundFormFromItem,
  type SoundForm,
  type SoundIssue,
} from "./soundsLogic";
import { CharacterCount } from "./CharacterCount";
import { UnsavedTracks } from "./UnsavedTracks";
import { SOUND_OPTION_DEFAULTS, SoundsOptionsBody, soundOptionsChanged, soundOptionsSummary } from "./SoundsStudioOptions";

export interface SoundsStudioProps {
  music: UseMusicState;
  backendOnline: boolean;
  onTabChange: (request: TabRequest) => void;
  /** The Studio header (title, Music | Sounds switch, links), owned by `MusicStudioTab`. */
  header: ReactNode;
  onRevealPath?: (path: string) => void;
  onPickDirectory?: (current?: string) => Promise<string | null>;
}

const SOUND_PHASE_IDS = ["load", "encode", "compose", "decode", "save"] as const;
const SOUND_PHASE_SECONDS: Record<(typeof SOUND_PHASE_IDS)[number], number> = { load: 20, encode: 1, compose: 3, decode: 2, save: 1 };
/** Rough seconds per phase; the compose step takes as long as the model's run estimate says (minutes for the full model). */
const COMPOSE_MIN_SECONDS = 3;

export function SoundsStudio({ music, backendOnline, onTabChange, header, onRevealPath, onPickDirectory }: SoundsStudioProps) {
  const { t } = useTranslation("studio");
  const { sounds: studio, runtime, soundVariant } = music;
  const { form, run, running, progress, estimate } = studio;
  const storyboard = useSendToStoryboard((tab) => onTabChange(tab));
  const issues = validateSoundForm(form, soundVariant);
  const limits = soundLimits(soundVariant);
  const queued = isQueued(progress);
  const blocker = currentSoundBlocker(music);
  const canMake = blocker === null && issues.length === 0 && !running;
  const strip = stripFromEstimate(estimate, progress?.queue ?? null, running);
  const stepsOptions = soundStepsOptions(soundVariant);

  const focus = useRunFocus(running, run.results[0]?.item.id);
  const { dismissError } = studio;
  const errorKind = run.error?.kind;
  useEffect(() => {
    if (errorKind === "cancelled") {
      const timer = window.setTimeout(dismissError, 6000);
      return () => window.clearTimeout(timer);
    }
  }, [errorKind, dismissError]);

  function make() {
    if (canMake) void studio.generate();
  }

  function onKeyDown(event: KeyboardEvent<HTMLElement>) {
    if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) {
      event.preventDefault();
      make();
    }
  }

  // Before a sound can be made the Studio is one sentence in a panel; once ready it is the split layout.
  const shell = (inner: Omit<Parameters<typeof StudioShell>[0], "studioId" | "header">) => (
    <div className="content-grid music-page">
      <section className="panel panel-scroll span-2 music-studio music-studio--sounds" onKeyDown={onKeyDown}>
        <StudioShell studioId="sounds-studio" header={header} {...inner} />
      </section>
    </div>
  );

  if (!backendOnline) {
    return shell({ inputs: <p className="muted-text">{t("musicStudio.offline", { defaultValue: "Waiting for the backend…" })}</p> });
  }

  if (blocker !== null) {
    const messages: Record<NonNullable<typeof blocker>, string> = {
      offline: t("musicStudio.offline", { defaultValue: "Waiting for the backend…" }),
      loading: t("musicStudio.loading", { defaultValue: "Loading the music models…" }),
      unsupported: unsupportedText(t as unknown as TFn, runtime?.sound?.unavailableReason, runtime?.sound?.unavailableCode),
      licence: soundVariant?.familyId === "stable-audio-3"
        ? t("musicStudio.sounds.needLicenceStableAudio3", {
            defaultValue: "{name} asks you to accept its licence and the Gemma terms of its text encoder first. Open Music and Audio Models to read them.",
            name: soundVariant.name,
          })
        : t("musicStudio.sounds.needLicence", {
            defaultValue: "Sound effects use Stable Audio Open, which asks you to accept its licence first. Open Music and Audio Models to read it.",
          }),
      download: t("musicStudio.sounds.needDownload", {
        defaultValue: "Download {name} from Music and Audio Models (about {size} GB). Accept the licence on Hugging Face first.",
        name: soundVariant?.name ?? "Stable Audio Open Small",
        size: (soundVariant?.sizeGb ?? 2.6).toFixed(1),
      }),
      textEncoder: t("musicStudio.sounds.needTextEncoder", { defaultValue: "The sound model is missing its text encoder. Download it again from Music and Audio Models." }),
      pack: runtime?.sound?.lane === "cuda"
        ? t("musicStudio.sounds.needPackCuda", {
            defaultValue: "Sounds also need a pack with the NVIDIA build of PyTorch (about {size} GB). Install it from Music and Audio Models.",
            size: soundsPackGb("cuda"),
          })
        : t("musicStudio.sounds.needPack", { defaultValue: "Sounds also need a small pack (about 1 GB). Install it from Music and Audio Models." }),
    };
    return shell({
      inputs: (
        <div className="empty-state music-studio__empty">
          <p className="muted-text">{messages[blocker]}</p>
          {blocker !== "loading" && blocker !== "unsupported" ? (
            <button type="button" className="primary-button" onClick={() => onTabChange("music-models")}>
              {t("musicStudio.openModels", { defaultValue: "Open Music and Audio Models" })}
            </button>
          ) : null}
        </div>
      ),
    });
  }

  // i18n-extract: musicStudio.progress.load
  // i18n-extract: musicStudio.progress.encode
  // i18n-extract: musicStudio.progress.compose
  // i18n-extract: musicStudio.progress.decode
  // i18n-extract: musicStudio.progress.save
  const phases: LiveProgressPhase[] = SOUND_PHASE_IDS.map((id) => ({
    id,
    label: t(`musicStudio.progress.${id}`, { defaultValue: id }),
    estimatedSeconds: id === "compose" ? Math.max(COMPOSE_MIN_SECONDS, Math.round(estimate?.estimate.seconds ?? SOUND_PHASE_SECONDS.compose)) : SOUND_PHASE_SECONDS[id],
  }));

  function runFrom(next: SoundForm) {
    studio.replaceForm(next);
    void studio.generate(next);
  }
  const again = (result: MusicResult) => runFrom(againSoundForm({ ...soundFormFromItem(result.item, soundVariant), variations: form.variations }));
  const vary = (result: MusicResult) => runFrom(varySoundForm({ ...soundFormFromItem(result.item, soundVariant), variations: form.variations }, result.seed));

  const inputs = (
    <>
      <label className="music-studio__field">
        <span className="music-studio__label">
          {t("musicStudio.sounds.prompt", { defaultValue: "Describe the sound" })}
          <CharacterCount count={characters(form.caption)} max={SOUND_CAPTION_MAX} />
        </span>
        <textarea
          className="text-input"
          rows={2}
          value={form.caption}
          disabled={running}
          onChange={(event) => studio.setForm({ caption: event.target.value })}
          placeholder={t("musicStudio.sounds.placeholder", { defaultValue: "heavy wooden door creaking open, close microphone" })}
        />
        <small className="muted-text">{t("musicStudio.sounds.english", { defaultValue: "English works best. Effects and loops, not songs or speech." })}</small>
      </label>
      <MusicSaveFields
        title={form.title}
        onTitle={(title) => studio.setForm({ title })}
        folder={runtime?.settings?.outputDirectory}
        onFolder={(path) => void music.setOutputDirectory(path)}
        onPickFolder={onPickDirectory}
        disabled={running}
      />
    </>
  );

  const presets = (
    <div className="preset-row music-studio__length" role="group" aria-label={t("musicStudio.length.label", { defaultValue: "Length" })}>
      <span className="preset-row-label">{t("musicStudio.length.label", { defaultValue: "Length" })}</span>
      <input
        type="range"
        className="music-studio__length-slider"
        aria-label={t("musicStudio.sounds.lengthSlider", { defaultValue: "Length in seconds" })}
        aria-valuetext={t("musicStudio.length.seconds", { defaultValue: "{n} s", n: form.seconds })}
        min={limits.min}
        max={limits.max}
        step={1}
        value={Math.min(limits.max, Math.max(limits.min, Math.round(form.seconds)))}
        disabled={running}
        onChange={(event) => studio.setForm({ seconds: Number(event.target.value) })}
      />
      <output className="music-studio__length-value">{t("musicStudio.length.seconds", { defaultValue: "{n} s", n: form.seconds })}</output>
      <label className="music-studio__loop">
        <input type="checkbox" checked={form.loop} disabled={running} onChange={(event) => studio.setForm({ loop: event.target.checked })} />
        <span>{t("musicStudio.sounds.loop", { defaultValue: "Make it a seamless loop" })}</span>
      </label>
    </div>
  );

  const hint: SoundIssue | undefined = issues[0];
  const hintText: Record<SoundIssue, string> = {
    captionEmpty: t("musicStudio.sounds.issue.captionEmpty", { defaultValue: "Describe the sound to make it." }),
    captionTooLong: t("musicStudio.sounds.issue.captionTooLong", { defaultValue: "The description is longer than {max} characters.", max: SOUND_CAPTION_MAX }),
    secondsRange: t("musicStudio.sounds.issue.secondsRange", { defaultValue: "Length must be {min} to {max} seconds.", min: limits.min, max: limits.max }),
    seedRange: t("musicStudio.issue.seedRange", { defaultValue: "The seed must be a whole number from 0 up." }),
    variations: t("musicStudio.issue.variations", { defaultValue: "Variations must be 1, 2 or 4." }),
    stepsRange: t("musicStudio.sounds.issue.stepsRange", {
      defaultValue: "Steps must be a whole number from {min} to {max}.",
      min: stepsOptions?.min ?? 1,
      max: stepsOptions?.max ?? 1,
    }),
  };

  const estimateNode = (
    <>
      <RunEstimateStrip
        hideUnknown
        seconds={strip.seconds}
        peakGb={strip.peakGb}
        totalGb={strip.totalGb}
        diskMb={strip.diskMb}
        basis={strip.basis}
        scaledFromMeasured={strip.scaledFromMeasured}
        risk={strip.risk}
        queue={strip.queue}
        action={
          <button ref={focus.make} type="button" className="primary-button" disabled={!canMake} onClick={make}>
            {running ? t("musicStudio.sounds.making", { defaultValue: "Making…" }) : t("musicStudio.sounds.make", { defaultValue: "Make sound" })}
          </button>
        }
      />
      {hint && !running ? <p className="muted-text music-studio__hint">{hintText[hint]}</p> : null}
    </>
  );

  const options = (
    <Disclosure
      id="options"
      title={t("disclosure.options", { defaultValue: "Options" })}
      summary={soundOptionsSummary(t as unknown as TFn, form, soundVariant)}
      changed={soundOptionsChanged(form)}
      onReset={() => studio.setForm({ ...SOUND_OPTION_DEFAULTS })}
    >
      <SoundsOptionsBody form={form} variant={soundVariant} onChange={studio.setForm} disabled={running} />
    </Disclosure>
  );

  const error = run.error;
  const headline: Record<NonNullable<typeof error>["kind"], string> = {
    oom: t("musicStudio.sounds.error.memory", { defaultValue: "There is not enough free memory for this sound. Free some memory and try again." }),
    notReady: t("musicStudio.error.notReady", { defaultValue: "The music model is not ready to run." }),
    cancelled: t("musicStudio.error.cancelled", { defaultValue: "Cancelled." }),
    offline: t("musicStudio.error.offline", { defaultValue: "The backend did not answer. Check that it is running, then try again." }),
    invalid: t("musicStudio.sounds.error.invalid", { defaultValue: "The sound could not be started with these settings." }),
    generic: t("musicStudio.sounds.error.generic", { defaultValue: "The sound could not be made." }),
  };

  // The run in flight, or the one that failed, shows above the latest sound.
  const status = running ? (
    <div className="music-studio__running">
      <LiveProgress
        title={t("musicStudio.sounds.running", { defaultValue: "Making your sound" })}
        subtitle={progress?.runLabel ?? undefined}
        phases={phases}
        startedAt={run.startedAt ?? Date.now()}
        accent="audio"
        realProgress={queued && progress ? { ...progress, active: false } : progress}
      />
      {progress?.warning ? (
        <p className="callout warning" role="status">
          {progress.warning === "cpu-fallback"
            ? t("musicStudio.sounds.cpuFallback", {
                defaultValue: "The Apple GPU could not run this model, so it restarted on the CPU. This is much slower: it can take many minutes. You can cancel.",
              })
            : t("musicStudio.sounds.cpuOnly", {
                defaultValue: "This sound is running on the CPU, not a GPU. This is much slower: it can take many minutes. You can cancel.",
              })}
        </p>
      ) : null}
      <div className="button-row">
        <button ref={focus.cancel} type="button" className="secondary-button" disabled={run.cancelling} onClick={() => void studio.cancel()}>
          {run.cancelling ? t("musicStudio.cancelling", { defaultValue: "Cancelling…" }) : t("musicStudio.cancel", { defaultValue: "Cancel" })}
        </button>
      </div>
      {queued ? (
        <p className="muted-text" role="status">
          {t("musicStudio.queued", { defaultValue: "Queued: yours starts after the job ahead of it." })}
        </p>
      ) : null}
    </div>
  ) : error ? (
    <MusicRunError
      error={error}
      headline={headline[error.kind]}
      canRetry={Boolean(run.lastForm)}
      retryDisabled={!canMake}
      onRetry={make}
      onOpenModels={() => onTabChange("music-models")}
    />
  ) : null;

  const results = (
    <MusicStudioResult
      kind="sound"
      results={run.results}
      running={running}
      libraryDir={runtime?.libraryDir ?? null}
      storyboard={storyboard}
      onRevealPath={onRevealPath}
      status={
        <>
          <p className="sr-only" role="status">{focus.ready ? t("musicPages.soundReady", { defaultValue: "Sound ready" }) : ""}</p>
          <UnsavedTracks library={music.library} kind="sound" onSaved={studio.addSaved} />
          {status}
        </>
      }
      emptyText={
        running
          ? t("musicStudio.sounds.emptyRunning", { defaultValue: "Your sound shows here when it is done." })
          : t("musicStudio.sounds.empty", { defaultValue: "No sounds yet. Describe one and press Make sound." })
      }
      onAgain={again}
      onVary={vary}
      onOpenLibrary={() => onTabChange("music-library")}
    />
  );

  return (
    <div className="content-grid music-page music-studio-page">
      <div className="span-2 music-studio music-studio--sounds" onKeyDown={onKeyDown}>
        <StudioShell
          studioId="sounds-studio"
          layout="split"
          header={header}
          inputs={inputs}
          presets={presets}
          estimate={estimateNode}
          options={options}
          results={results}
        />
      </div>
    </div>
  );
}
