/**
 * Music > Studio: describe a track, pick a length, press Make track. The form sits on the left with the cost
 * strip pinned under it and the latest track on the right (D0173): the Music | Sounds switch, the model picker
 * and one status line, the description, the lyrics (songs only), the length and one action. Tempo, key,
 * variations and seed are in Options; the AI tag and the idle unload in Expert, each with Reset (D0175).
 * States: offline, loading, lists not read, no pack or model, ready, queued, running, done, error.
 */
import { useEffect, type KeyboardEvent } from "react";
import { useTranslation } from "react-i18next";
import type { TabRequest } from "../../constants";
import { Disclosure } from "../../components/Disclosure";
import { LiveProgress, type LiveProgressPhase } from "../../components/LiveProgress";
import { PageHeaderActions } from "../../components/PageHeaderActions";
import { RunEstimateStrip } from "../../components/RunEstimateStrip";
import { StudioShell } from "../../components/StudioShell";
import { recommendedFor } from "../../components/studio/adviceText";
import { useBusyAdvice } from "../../hooks/useBusyAdvice";
import type { UseMusicState } from "../../hooks/useMusicState";
import { useRunFocus } from "../../hooks/useRunFocus";
import type { MusicResult } from "../../types";
import { useSendToStoryboard } from "../storyboard/useSendToStoryboard";
import { ACE_MUSIC_PACK_GB, ACE_MUSIC_PACK_GB_CUDA, runtimeFor } from "./aceMusic";
import { findNamedArtist } from "./artistNames";
import {
  CAPTION_MAX,
  LENGTH_PRESETS,
  LYRICS_MAX,
  MUSIC_PHASE_IDS,
  MUSIC_PHASE_SECONDS,
  SECONDS_MAX,
  SECONDS_MIN,
  againForm,
  characters,
  clampSeconds,
  formFromItem,
  isQueued,
  lengthPillLabel,
  lyricsModelAdvice,
  lyricsRoom,
  musicPackGb,
  shorterSeconds,
  songModelFor,
  stripFromEstimate,
  validateForm,
  varyForm,
  type FormIssue,
  type MusicForm,
  type MusicMode,
  type TFn,
} from "./musicLogic";
import { MusicListsFailed, useMusicLists } from "./musicLists";
import { unsupportedText } from "./musicUnsupported";
import { CharacterCount } from "./CharacterCount";
import { UnsavedTracks } from "./UnsavedTracks";
import { MusicStudioHeader, musicReady, noSongHere } from "./MusicStudioHeader";
import {
  MUSIC_EXPERT_DEFAULTS,
  MUSIC_OPTION_DEFAULTS,
  MusicExpertBody,
  MusicOptionsBody,
  expertSummary,
  musicExpertChanged,
  musicOptionsChanged,
  optionsSummary,
} from "./MusicStudioOptions";
import { MusicRunError, MusicStudioResult } from "./MusicStudioResult";
import { MusicSaveFields } from "./MusicSaveFields";
import { SoundsStudio } from "./SoundsStudio";
import "./musicStudio.css";

export interface MusicStudioTabProps {
  music: UseMusicState;
  backendOnline: boolean;
  onTabChange: (request: TabRequest) => void;
  /** Opens the attribution link of a model whose licence asks for one. */
  onOpenExternalUrl?: (url: string) => void;
  /** Shows a finished file in the file manager (the Reveal File button). */
  onRevealPath?: (path: string) => void;
  /** The system folder picker, for "Save to". */
  onPickDirectory?: (current?: string) => Promise<string | null>;
}

const MODES: MusicMode[] = ["song", "instrumental"];

export function MusicStudioTab({ music, backendOnline, onTabChange, onOpenExternalUrl, onRevealPath, onPickDirectory }: MusicStudioTabProps) {
  const { t } = useTranslation("studio");
  const tf = t as unknown as TFn;
  const { studio, runtime, selectedVariant } = music;
  const { form, generation, running, progress, estimate } = studio;
  const storyboard = useSendToStoryboard((tab) => onTabChange(tab));
  const issues = validateForm(form, selectedVariant);
  const artist = findNamedArtist(form.caption);
  const lyricsAdvice = lyricsModelAdvice(form, selectedVariant, music.variants);
  const queued = isQueued(progress);
  const modelRuntime = runtimeFor(runtime, selectedVariant);
  const installed = Boolean(modelRuntime?.installed);
  const ready = musicReady(music);
  const canMake = ready && issues.length === 0 && !running;
  const strip = stripFromEstimate(estimate, progress?.queue ?? null, running);
  const busyAdvice = useBusyAdvice(strip.peakGb);

  const focus = useRunFocus(running, generation.results[0]?.item.id);

  // A track that waits to be saved is in the Library's answer: after a reload the Studio reads it too, once.
  const { loaded: libraryLoaded, refreshLibrary } = music.library;
  useEffect(() => {
    if (backendOnline && !libraryLoaded) void refreshLibrary();
  }, [backendOnline, libraryLoaded, refreshLibrary]);

  // Leaving a finished run's error up while the user edits is noise: it goes with the next edit.
  const { dismissError } = studio;
  const errorKind = generation.error?.kind;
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

  const soundsMode = (music.soundVariant ? music.studioMode : "music") === "sounds";
  const lists = useMusicLists(
    music.catalogLoaded && Boolean(soundsMode ? runtime : modelRuntime),
    backendOnline,
    music.refreshMusicData,
  );
  const header = <MusicStudioHeader music={music} fit={soundsMode ? music.sounds.estimate?.fit : estimate?.fit} onOpenExternalUrl={onOpenExternalUrl} onGetModel={() => onTabChange("music-models")} />;
  // Models and Library sit beside the page title, as on the other Studios.
  const headerActions = (
    <PageHeaderActions>
      <div className="button-row">
        <button type="button" className="secondary-button" onClick={() => onTabChange("music-models")}>
          {t("studioKit.models", { defaultValue: "Models" })}
        </button>
        <button type="button" className="secondary-button" onClick={() => onTabChange("music-library")}>
          {t("musicStudio.library", { defaultValue: "Library" })}
        </button>
      </div>
    </PageHeaderActions>
  );

  if (!backendOnline) {
    return (
      <div className="content-grid music-page">
        {headerActions}
        <section className="panel panel-scroll span-2 music-studio">
          <StudioShell
            studioId="music-studio"
            header={header}
            inputs={<p className="muted-text">{t("musicStudio.offline", { defaultValue: "Waiting for the backend…" })}</p>}
          />
        </section>
      </div>
    );
  }

  if (lists.state === "failed") {
    return (
      <div className="content-grid music-page">
        {headerActions}
        <section className="panel panel-scroll span-2 music-studio">
          <StudioShell
            studioId="music-studio"
            header={header}
            inputs={
              <div className="empty-state music-studio__empty">
                <p className="muted-text"><MusicListsFailed retrying={lists.retrying} onRetry={lists.retry} /></p>
              </div>
            }
          />
        </section>
      </div>
    );
  }

  if (soundsMode) {
    return (
      <>
        {headerActions}
        <SoundsStudio music={music} backendOnline={backendOnline} onTabChange={onTabChange} header={header} onRevealPath={onRevealPath} onPickDirectory={onPickDirectory} />
      </>
    );
  }

  // Not ready: one sentence and one button (nothing to fill in yet).
  if (!ready) {
    let message: string;
    // No pack and no download is asked for where no song model fits (SND-03): the sounds may still run.
    const noSong = !modelRuntime?.unavailableReason && noSongHere(music);
    const soundPick = noSong && runtime ? recommendedFor(music.soundVariants ?? [], "sound") : null;
    if (!music.catalogLoaded || !runtime || !modelRuntime) message = t("musicStudio.loading", { defaultValue: "Loading the music models…" });
    else if (modelRuntime.unavailableReason) message = unsupportedText(tf, modelRuntime.unavailableReason, modelRuntime.unavailableCode);
    else if (soundPick) message = t("musicPages.noSongSound", { defaultValue: "No song model fits this computer. {name} makes sound effects here.", name: soundPick.name });
    else if (noSong) message = t("musicPages.noSong", { defaultValue: "No song model fits this computer." });
    else if (!installed) {
      message = selectedVariant?.pack === "acemusic"
        ? t("musicStudio.aceMusicPackMissing", {
            defaultValue: "The ACE Music pack is not installed yet. Install it from Music and Audio Models (about {size} GB).",
            size: modelRuntime.lane === "cuda" ? ACE_MUSIC_PACK_GB_CUDA : ACE_MUSIC_PACK_GB,
          })
        : runtime.lane === "cuda"
        ? t("musicStudio.packMissingCuda", {
            defaultValue: "The music pack is not installed yet. Install it from Music and Audio Models (about {size} GB, with the NVIDIA build of PyTorch).",
            size: musicPackGb("cuda"),
          })
        : t("musicStudio.packMissing", { defaultValue: "The music pack is not installed yet. Install it from Music and Audio Models (about 1.6 GB)." });
    } else {
      message = t("musicStudio.noModel", { defaultValue: "No music model installed yet." });
    }
    const size = selectedVariant?.sizeGb;
    return (
      <div className="content-grid music-page">
        {headerActions}
        <section className="panel panel-scroll span-2 music-studio">
          <StudioShell
            studioId="music-studio"
            header={header}
            inputs={
              <div className="empty-state music-studio__empty">
                <p className="muted-text">{message}</p>
                {size && installed && !noSong && !modelRuntime?.unavailableReason ? (
                  <p className="muted-text">
                    {t("musicStudio.noModelSize", { defaultValue: "{name} is about {size} GB.", name: selectedVariant.name, size: size.toFixed(1) })}
                  </p>
                ) : null}
                {soundPick ? (
                  <button type="button" className="primary-button" onClick={() => music.setStudioMode("sounds")}>
                    {t("musicPages.toSounds", { defaultValue: "Switch to Sounds" })}
                  </button>
                ) : music.catalogLoaded && runtime ? (
                  <button type="button" className="primary-button" onClick={() => onTabChange("music-models")}>
                    {t("musicStudio.openModels", { defaultValue: "Open Music and Audio Models" })}
                  </button>
                ) : null}
              </div>
            }
          />
        </section>
      </div>
    );
  }

  // i18n-extract: musicStudio.progress.load
  // i18n-extract: musicStudio.progress.encode
  // i18n-extract: musicStudio.progress.compose
  // i18n-extract: musicStudio.progress.decode
  // i18n-extract: musicStudio.progress.save
  const phases: LiveProgressPhase[] = MUSIC_PHASE_IDS.map((id) => ({
    id,
    label: t(`musicStudio.progress.${id}`, { defaultValue: id }),
    estimatedSeconds: MUSIC_PHASE_SECONDS[id],
  }));
  const startedAt = generation.startedAt ?? Date.now();

  function runFrom(next: MusicForm) {
    studio.replaceForm(next);
    void studio.generate(next);
  }
  const again = (result: MusicResult) => runFrom(againForm({ ...formFromItem(result.item, selectedVariant), variations: form.variations }));
  const vary = (result: MusicResult) => runFrom(varyForm({ ...formFromItem(result.item, selectedVariant), variations: form.variations }, result.seed));

  const modeLabels: Record<MusicMode, string> = {
    song: t("musicStudio.mode.song", { defaultValue: "Song" }),
    instrumental: t("musicStudio.mode.instrumental", { defaultValue: "Instrumental" }),
  };

  const inputs = (
    <>
      <div className="segmented music-studio__modes" role="group" aria-label={t("musicStudio.mode.label", { defaultValue: "Kind of track" })}>
        {MODES.map((mode) => (
          <button
            key={mode}
            type="button"
            className={`segment${form.mode === mode ? " active" : ""}`}
            aria-pressed={form.mode === mode}
            disabled={running}
            onClick={() => studio.setForm({ mode })}
          >
            {modeLabels[mode]}
          </button>
        ))}
      </div>

      <label className="music-studio__field">
        <span className="music-studio__label">
          {t("musicStudio.prompt.label", { defaultValue: "Describe the music" })}
          <CharacterCount count={characters(form.caption)} max={CAPTION_MAX} />
        </span>
        <textarea
          className="text-input"
          rows={2}
          value={form.caption}
          disabled={running}
          onChange={(event) => studio.setForm({ caption: event.target.value })}
          placeholder={t("musicStudio.prompt.placeholder", { defaultValue: "warm lo-fi hip hop, vinyl crackle, mellow piano, 85 bpm" })}
        />
      </label>
      <MusicSaveFields
        title={form.title}
        onTitle={(title) => studio.setForm({ title })}
        folder={runtime?.settings?.outputDirectory}
        onFolder={(path) => void music.setOutputDirectory(path)}
        onPickFolder={onPickDirectory}
        disabled={running}
      />
      {artist ? (
        <div className="callout warning music-studio__artist" role="status">
          <p>{t("musicStudio.artistWarning", { defaultValue: "Naming an artist can produce a copy of their style. Describe the sound instead." })}</p>
        </div>
      ) : null}

      {lyricsAdvice ? (
        <div className="callout music-studio__lyrics-advice" role="status">
          <p>
            {lyricsAdvice === "ready"
              ? t("musicStudio.lyricsModelAdviceReady", {
                  defaultValue: "{name} often leaves the lyrics unsung. ACE Music V1 Flash sings them.",
                  name: selectedVariant?.name,
                })
              : t("musicStudio.lyricsModelAdvice", {
                  defaultValue: "{name} often leaves the lyrics unsung. ACE Music V1 Flash sings them: install it, and its pack, from Music and Audio > Models.",
                  name: selectedVariant?.name,
                })}
          </p>
        </div>
      ) : null}
      {form.mode === "song" ? (
        <label className="music-studio__field">
          <span className="music-studio__label">
            {t("musicStudio.lyrics.label", { defaultValue: "Lyrics" })}
            <CharacterCount count={characters(form.lyrics)} max={Math.max(0, lyricsRoom(form, selectedVariant))} />
          </span>
          <textarea
            className="text-input music-studio__lyrics"
            rows={6}
            value={form.lyrics}
            disabled={running}
            onChange={(event) => studio.setForm({ lyrics: event.target.value })}
            placeholder={t("musicStudio.lyrics.placeholder", { defaultValue: "[verse] ... [chorus] ..." })}
          />
          <small className="muted-text">{t("musicStudio.lyrics.rights", { defaultValue: "You are responsible for rights in lyrics you type." })}</small>
        </label>
      ) : null}
    </>
  );

  const presets = (
    <div className="preset-row music-studio__length" role="group" aria-label={t("musicStudio.length.label", { defaultValue: "Length" })}>
      <span className="preset-row-label">{t("musicStudio.length.label", { defaultValue: "Length" })}</span>
      {LENGTH_PRESETS.map((seconds) => (
        <button
          key={seconds}
          type="button"
          className={`preset-pill${!form.customLength && form.seconds === seconds ? " active" : ""}`}
          aria-pressed={!form.customLength && form.seconds === seconds}
          disabled={running}
          onClick={() => studio.setForm({ seconds, customLength: false })}
        >
          <span className="preset-pill-label">{lengthPillLabel(tf, seconds)}</span>
        </button>
      ))}
      <button
        type="button"
        className={`preset-pill${form.customLength ? " active" : ""}`}
        aria-pressed={form.customLength}
        disabled={running}
        onClick={() => studio.setForm({ customLength: true })}
      >
        <span className="preset-pill-label">{t("musicStudio.length.custom", { defaultValue: "Custom" })}</span>
        <span className="preset-pill-sub">{t("musicStudio.length.range", { defaultValue: "{min} to {max} s", min: SECONDS_MIN, max: SECONDS_MAX })}</span>
      </button>
      {form.customLength ? (
        <input
          className="text-input music-studio__seconds"
          type="number"
          inputMode="numeric"
          min={SECONDS_MIN}
          max={SECONDS_MAX}
          aria-label={t("musicStudio.length.customLabel", { defaultValue: "Length in seconds" })}
          disabled={running}
          value={Number.isFinite(form.seconds) ? form.seconds : ""}
          onChange={(event) => studio.setForm({ seconds: event.target.value === "" ? Number.NaN : Math.round(Number(event.target.value)) })}
          onBlur={() => studio.setForm({ seconds: clampSeconds(form.seconds, selectedVariant) })}
        />
      ) : null}
    </div>
  );

  const hint: FormIssue | undefined = issues[0];
  const hintText: Record<FormIssue, string> = {
    captionEmpty: t("musicStudio.issue.captionEmpty", { defaultValue: "Describe the music to make a track." }),
    captionTooLong: t("musicStudio.issue.captionTooLong", { defaultValue: "The description is longer than {max} characters.", max: CAPTION_MAX }),
    lyricsEmpty: t("musicStudio.issue.lyricsEmpty", { defaultValue: "Add lyrics, or switch to Instrumental." }),
    lyricsTooLong: selectedVariant?.textMax
      ? t("musicPages.textTooLong", {
          defaultValue: "{name} reads at most {max} characters in the description and the lyrics together.",
          name: selectedVariant.name,
          max: selectedVariant.textMax,
        })
      : t("musicStudio.issue.lyricsTooLong", { defaultValue: "The lyrics are longer than {max} characters.", max: LYRICS_MAX }),
    secondsRange: t("musicStudio.issue.secondsRange", { defaultValue: "Length must be {min} to {max} seconds.", min: SECONDS_MIN, max: SECONDS_MAX }),
    bpmRange: t("musicStudio.issue.bpmRange", { defaultValue: "BPM must be 30 to 300, or Auto." }),
    seedRange: t("musicStudio.issue.seedRange", { defaultValue: "The seed must be a whole number from 0 up." }),
    variations: t("musicStudio.issue.variations", { defaultValue: "Variations must be 1, 2 or 4." }),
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
        risk={strip.risk}
        queue={strip.queue}
        busy={busyAdvice}
        action={
          <button ref={focus.make} type="button" className="primary-button" disabled={!canMake} onClick={make}>
            {running
              ? t("musicStudio.making", { defaultValue: "Making…" })
              : t("musicStudio.make", { defaultValue: "Make track" })}
          </button>
        }
      />
      {selectedVariant?.pack === "acemusic" && strip.seconds != null && strip.basis === "estimated" && estimate?.estimate.lane === "mlx" ? (
        <p className="muted-text music-studio__hint">
          {t("musicStudio.aceMusicTime", { defaultValue: "The makers of ACE Music timed this on an M5 Max. Other Macs take longer, some more than ten times as long." })}
        </p>
      ) : null}
      {hint && !running ? <p className="muted-text music-studio__hint">{hintText[hint]}</p> : null}
    </>
  );

  const options = (
    <Disclosure
      id="options"
      title={t("disclosure.options", { defaultValue: "Options" })}
      summary={optionsSummary(tf, form)}
      changed={musicOptionsChanged(form)}
      onReset={() => studio.setForm({ ...MUSIC_OPTION_DEFAULTS })}
    >
      <MusicOptionsBody form={form} onChange={studio.setForm} estimateSeconds={estimate?.estimate.seconds ?? null} disabled={running} />
    </Disclosure>
  );

  const expert = (
    <Disclosure
      id="expert"
      title={t("disclosure.expert", { defaultValue: "Expert" })}
      summary={expertSummary(tf, runtime)}
      changed={musicExpertChanged(runtime)}
      onReset={() => {
        if (runtime?.embedTag !== MUSIC_EXPERT_DEFAULTS.embedTag) void music.setEmbedTag(MUSIC_EXPERT_DEFAULTS.embedTag);
        if (runtime?.idleUnloadMinutes !== MUSIC_EXPERT_DEFAULTS.idleUnloadMinutes) void music.setIdleMinutes(MUSIC_EXPERT_DEFAULTS.idleUnloadMinutes);
      }}
    >
      <MusicExpertBody
        runtime={runtime}
        onEmbedTag={(on) => void music.setEmbedTag(on)}
        onIdleMinutes={(minutes) => void music.setIdleMinutes(minutes)}
        disabled={running}
      />
    </Disclosure>
  );

  const error = generation.error;
  // What the model itself needs is more than this computer has: a shorter track needs as much (SND-17).
  const tooLarge = (estimate?.fit ?? selectedVariant?.fit)?.status === "wont-fit";
  const otherSong = songModelFor(music.variants, form.mode);
  const memoryText = !tooLarge
    ? t("musicStudio.error.memory", { defaultValue: "There is not enough free memory for this track. Try a shorter length." })
    : otherSong && otherSong.id !== selectedVariant?.id
      ? otherSong.fit?.status === "tight"
        ? t("musicPages.tooLargeOtherTight", {
            defaultValue: "{name} needs more memory than this computer has for it. {other} runs on this computer, with little memory to spare.",
            name: selectedVariant?.name,
            other: otherSong.name,
          })
        : t("musicPages.tooLargeOther", { defaultValue: "{name} needs more memory than this computer has for it. {other} fits this computer.", name: selectedVariant?.name, other: otherSong.name })
      : t("musicPages.tooLargeNone", { defaultValue: "{name} needs more memory than this computer has for it. No song model fits this computer.", name: selectedVariant?.name });
  const headline: Record<NonNullable<typeof error>["kind"], string> = {
    oom: memoryText,
    notReady: t("musicStudio.error.notReady", { defaultValue: "The music model is not ready to run." }),
    cancelled: t("musicStudio.error.cancelled", { defaultValue: "Cancelled." }),
    offline: t("musicStudio.error.offline", { defaultValue: "The backend did not answer. Check that it is running, then try again." }),
    invalid: t("musicStudio.error.invalid", { defaultValue: "The track could not be started with these settings." }),
    generic: t("musicStudio.error.generic", { defaultValue: "The track could not be made." }),
  };

  // The run in flight, or the one that failed, shows above the latest track.
  const status = running ? (
    <div className="music-studio__running">
      <LiveProgress
        title={t("musicStudio.running", { defaultValue: "Making your track" })}
        subtitle={progress?.runLabel ?? undefined}
        phases={phases}
        startedAt={startedAt}
        accent="audio"
        // Waiting behind another job: the snapshot may be that job's, so show only the queue line and estimates.
        realProgress={queued && progress ? { ...progress, active: false } : progress}
      />
      <div className="button-row">
        <button ref={focus.cancel} type="button" className="secondary-button" disabled={generation.cancelling} onClick={() => void studio.cancel()}>
          {generation.cancelling
            ? t("musicStudio.cancelling", { defaultValue: "Cancelling…" })
            : t("musicStudio.cancel", { defaultValue: "Cancel" })}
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
      canRetry={Boolean(generation.lastForm)}
      retryDisabled={!canMake}
      onRetry={make}
      onOpenModels={() => onTabChange("music-models")}
      extra={
        error.kind === "oom" && tooLarge ? (
          <button type="button" className="secondary-button" onClick={() => onTabChange("music-models")}>
            {t("musicStudio.openModels", { defaultValue: "Open Music and Audio Models" })}
          </button>
        ) : error.kind === "oom" && form.seconds > SECONDS_MIN ? (
          <button
            type="button"
            className="secondary-button"
            onClick={() => {
              studio.setForm({ seconds: shorterSeconds(form.seconds), customLength: false });
              studio.dismissError();
            }}
          >
            {t("musicStudio.error.useShorter", { defaultValue: "Use a shorter length" })}
          </button>
        ) : null
      }
    />
  ) : null;

  const results = (
    <MusicStudioResult
      kind="track"
      results={generation.results}
      running={running}
      libraryDir={runtime?.libraryDir ?? null}
      storyboard={storyboard}
      onRevealPath={onRevealPath}
      status={
        <>
          <p className="sr-only" role="status">{focus.ready ? t("musicPages.trackReady", { defaultValue: "Track ready" }) : ""}</p>
          <UnsavedTracks library={music.library} kind="track" onSaved={studio.addSaved} />
          {status}
        </>
      }
      emptyText={
        running
          ? t("musicStudio.result.emptyRunning", { defaultValue: "Your track shows here when it is done." })
          : t("musicStudio.empty", { defaultValue: "No music yet. Describe a track and press Make track." })
      }
      onAgain={again}
      onVary={vary}
      onOpenLibrary={() => onTabChange("music-library")}
    />
  );

  return (
    <div className="content-grid music-page music-studio-page">
      {headerActions}
      <div className="span-2 music-studio" onKeyDown={onKeyDown}>
        <StudioShell
          studioId="music-studio"
          layout="split"
          header={header}
          inputs={inputs}
          presets={presets}
          estimate={estimateNode}
          options={options}
          expert={expert}
          results={results}
        />
      </div>
    </div>
  );
}
