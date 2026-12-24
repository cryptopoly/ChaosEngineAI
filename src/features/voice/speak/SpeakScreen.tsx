import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { Drawer } from "../../../components/Drawer";
import type { TabId, VoiceEntry } from "../../../types";
import { useVoice } from "../VoiceContext";
import { splitSpeech, type SpeechPart } from "../studio/speech";
import { requestLibraryFilter } from "../libraryVoice";
import { describeVoiceError, type VoiceErrorView } from "../voiceErrorText";
import { useVoiceStore } from "../voiceStore";
import { SpeakResultRow } from "./SpeakResultRow";
import { VoicePicker } from "./VoicePicker";
import { VoiceCanLine, VoiceRow } from "./VoiceRow";
import {
  MAX_REQUEST_CHARS,
  MAX_SPEAK_CHARS,
  canGenerate,
  cloneRequestText,
  cloneTextTooLong,
  defaultLanguage,
  errorTarget,
  ffmpegLimits,
  insertTag,
  installedCloneModels,
  installedDesignModels,
  modelNote,
  recommendedNaturalModel,
  sampleTooShort,
  showInstallCard,
  styleGap,
  styleState,
  voiceAbilities,
  voiceControls,
} from "./speakLogic";
import { LanguageAndExpression, SpeakError, TagChips } from "./SpeakControls";
import { SpeakAdvanced } from "./SpeakAdvanced";
import { SpeakModelLine } from "./SpeakModelLine";
import { SpeakStyle } from "./SpeakStyle";
import { InstallVoiceCard } from "./InstallVoiceCard";
import type { VoiceCatalog } from "./useVoiceCatalog";
import { useVoiceSample } from "./useVoiceSample";
import { speakQueueLineKey, useSpeakQueue } from "./speakQueue";
import { changeSpeakForm, replaceSpeakText, speakForm } from "./speakForm";
import {
  cancelSpeakRun,
  continueSpeak,
  dropFinishedParts,
  partsToGoOn,
  runSeed,
  saveFinishedParts,
  speakClips,
  speakMessage,
  speakRun,
  startSpeak,
} from "./speakRun";

/** Speak: pick a voice, say how it should sound, and make the audio. One screen for every voice. */
export function SpeakScreen({
  catalog,
  voiceId,
  onVoiceChange,
  onTabChange,
  onNewClone,
  textRequest,
}: {
  catalog: VoiceCatalog;
  voiceId: string;
  onVoiceChange: (id: string) => void;
  onTabChange?: (tab: TabId) => void;
  /** Open the new cloned voice form (the Voices tab). */
  onNewClone?: () => void;
  /** Text to put in the box (the Library's Speak again); a new nonce replaces the text again. */
  textRequest?: { text: string; nonce: number } | null;
}) {
  const { t, i18n } = useTranslation("studio");
  const { settings, runtime } = useVoice();
  const textRef = useRef<HTMLTextAreaElement | null>(null);
  const stripRef = useRef<HTMLDivElement | null>(null);
  const resultsRef = useRef<HTMLElement | null>(null);
  const form = useVoiceStore(speakForm);
  const { text, pitch, seed, language, expression, guidance } = form;
  const speed = form.speed ?? settings.speed;
  const run = useVoiceStore(speakRun);
  const running = run?.running ?? false;
  const clips = useVoiceStore(speakClips);
  const { error, notes } = useVoiceStore(speakMessage);
  const setError = (view: VoiceErrorView) => speakMessage.set({ error: view, notes: [] });
  const queueLine = speakQueueLineKey(useSpeakQueue(running), run?.runId ?? null);
  // The picker is a drawer behind "Change voice", so the form and Generate stay above the fold (D-73 S1).
  const [picking, setPicking] = useState(false);
  const [ready, setReady] = useState(false);
  const sample = useVoiceSample(speed);

  // The button that was pressed goes away when a run starts, and Cancel when it ends: the focus moves to what took its
  // place, unless the person has put it somewhere else by then (SND-19). A new clip is brought into view.
  const stage = running ? "running" : run ? "stopped" : "idle";
  const newest = clips[0]?.url;
  const before = useRef({ stage, newest });
  useEffect(() => {
    if (before.current.stage === stage && before.current.newest === newest) return;
    const made = stage !== "running" && newest !== before.current.newest;
    // The clip is there a moment before its run is over: it counts as new until then.
    before.current = { stage, newest: stage === "running" && before.current.stage === "running" ? before.current.newest : newest };
    setReady(made);
    const row = made ? resultsRef.current?.querySelector<HTMLElement>(".voice-studio__result") : null;
    if (document.activeElement === document.body) {
      (row ?? stripRef.current?.querySelector<HTMLElement>("button.voice-speak__next"))?.focus({ preventScroll: true });
    }
    row?.scrollIntoView?.({ block: "nearest", behavior: "smooth" });
  }, [stage, newest]);

  // The strip with Generate covers the end of the page. The page keeps that much free below what has the focus, or Tab
  // would stop on a control nobody can see (M10). Measured: an error or a longer language makes the strip taller.
  useEffect(() => {
    const strip = stripRef.current;
    const page = strip?.closest<HTMLElement>(".workspace-content-frame");
    if (!strip || !page) return;
    const fit = () => page.style.setProperty("scroll-padding-bottom", `${strip.offsetHeight + 8}px`);
    fit();
    const observer = typeof ResizeObserver === "undefined" ? null : new ResizeObserver(fit);
    observer?.observe(strip);
    return () => {
      observer?.disconnect();
      page.style.removeProperty("scroll-padding-bottom");
    };
  }, []);

  useEffect(() => {
    if (textRequest) replaceSpeakText(textRequest.text);
    // Only a new request replaces the text, not every render.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [textRequest?.nonce]);

  const voice: VoiceEntry | null = catalog.voices.find((v) => v.id === voiceId) ?? null;
  const style = form.styles[voiceId] ?? "";
  const setStyle = (value: string) => changeSpeakForm({ styles: { ...form.styles, [voiceId]: value } });
  const cloned = voice?.kind === "clone";
  const designing = voice?.kind === "design";
  const note = modelNote(voice, catalog.models, designing ? form.designModel : form.cloneModel);
  const styleInfo = styleState(voice, catalog.models, note.model);
  const activeStyle = styleInfo.enabled ? style.trim() : "";
  const gap = styleGap(styleInfo, catalog.models, catalog.modelsAvailable);
  // The "Style needs a natural voice" line carries its own download, so the card would only repeat it.
  const installModel =
    showInstallCard(catalog.models, catalog.modelsAvailable) && gap?.kind !== "needsNatural" ? recommendedNaturalModel(catalog.models) : null;
  const cloneChoices = installedCloneModels(voice, catalog.models);
  const designChoices = installedDesignModels(voice, catalog.models);
  const controls = voiceControls(note.model);
  const chosenLanguage = controls.languages.includes(language) ? language : defaultLanguage(controls.languages, i18n.language ?? "en");
  const chosenExpression = expression ?? controls.expression?.default ?? 0.5;
  const chosenGuidance = guidance ?? controls.guidance?.default ?? 0.5;
  const shortSample = sampleTooShort(voice, note.model);
  const steered = cloned && note.model?.family === "voxcpm2";
  // Only the models that take them get the new fields, so every other request body stays as it was.
  const modelFields = {
    ...(controls.languages.length > 0 ? { language: chosenLanguage } : {}),
    ...(controls.expression ? { expression: chosenExpression } : {}),
    ...(controls.guidance ? { guidance: chosenGuidance } : {}),
  };
  const addTag = (tag: string) => {
    const box = textRef.current;
    const start = box?.selectionStart ?? text.length;
    const end = box?.selectionEnd ?? text.length;
    const next = insertTag(text, start, end, tag);
    changeSpeakForm({ text: next.text });
    requestAnimationFrame(() => {
      box?.focus();
      box?.setSelectionRange(next.cursor, next.cursor);
    });
  };
  const parts: SpeechPart[] = cloned ? (text.trim() ? [{ text: cloneRequestText(text), gapAfter: 0 }] : []) : splitSpeech(text);
  const tooLong = cloned && cloneTextTooLong(text);
  // Without ffmpeg the pitch slider (and speed, on voices that need it) is disabled up front, and the request ignores it.
  const limits = ffmpegLimits(voice);
  const requestSpeed = limits.speed ? speed : 1;
  const requestPitch = limits.pitch ? pitch : 0;
  const abilities = voiceAbilities(voice, controls, styleInfo.enabled);
  const canStart = canGenerate(voice, text, activeStyle, note) && !tooLong && !shortSample;

  const generate = () => {
    if (!voice) return;
    void startSpeak({
      parts,
      text,
      voiceName: designing ? activeStyle.slice(0, 120) : voice.name,
      voiceKind: voice.kind,
      body: {
        voice: voice.id,
        style: activeStyle,
        speed: requestSpeed,
        pitch: requestPitch,
        seed: runSeed(seed, voice.kind),
        // A cloned or designed voice runs with the model shown on the model line (the backend would otherwise take
        // its default).
        ...((cloned || designing) && note.model ? { model: note.model.key } : {}),
        ...modelFields,
      },
    });
  };

  // A run that stopped with finished parts: what it goes on with.
  const kept = run && !run.running ? { ...run, ...partsToGoOn(run, text) } : null;

  /** The button on a coded error does what its action says; null when nothing here can do it. */
  const errorHandler = (view: VoiceErrorView): (() => void) | null => {
    switch (errorTarget(view.action)) {
      case "retry":
        return kept ? () => void continueSpeak(text) : generate;
      case "models":
        return onTabChange ? () => onTabChange("voice-models") : null;
      case "settings":
        return onTabChange ? () => onTabChange("settings") : null;
      case "download":
        if (note.model && note.model.supported && !note.model.installed && !note.downloading) {
          const key = note.model.key;
          return () => void catalog.download(key);
        }
        return onTabChange ? () => onTabChange("voice-models") : null;
      case "picker":
        return () => setPicking(true);
      case "clone":
        return onNewClone ?? (() => setPicking(true));
      default:
        return null;
    }
  };

  // The shared Studio split (MEDIA-13): the form on the left with Generate pinned under it, the clips on the right.
  return (
    <div className="span-2 studio-shell studio-shell--split voice-speak-split" data-studio="voice-speak">
      <div className="studio-shell__columns">
        <section className="studio-shell__form" aria-label={t("voice.speak.title", { defaultValue: "Speak" })}>
          <div className="studio-shell__form-body">
            <p className="muted-text voice-speak__intro">
              {t("voice.speak.subtitleLong", { defaultValue: "Turn text into speech. Blank lines start a new paragraph; [pause] adds a pause." })}
            </p>
            <div className="voice-studio voice-speak">
              <textarea
                ref={textRef}
                className="text-input voice-textarea voice-textarea--long"
                value={text}
                maxLength={MAX_SPEAK_CHARS}
                aria-label={t("voice.speak.textLabel", { defaultValue: "Text to speak" })}
                onChange={(e) => changeSpeakForm({ text: e.target.value })}
                placeholder={t("voice.speak.placeholder", { defaultValue: "Type or paste text. Markdown and code are tidied up before speaking." })}
              />
              {form.replaced ? (
                <p className="muted-text voice-speak__hint">
                  {t("voice.speakRun.replaced", { defaultValue: "The text you had here was replaced." })}{" "}
                  <button type="button" className="link-button" onClick={() => changeSpeakForm({ text: form.replaced, replaced: "" })}>
                    {t("voice.speakRun.bringBack", { defaultValue: "Bring it back" })}
                  </button>
                </p>
              ) : null}
              {cloned ? (
                <p className="muted-text voice-speak__hint">
                  {t("voice.speak.cloneLimit", {
                    defaultValue: "A cloned voice speaks up to {max} characters at a time, as one clip saved to your Library.",
                    max: MAX_REQUEST_CHARS.toLocaleString(),
                  })}
                </p>
              ) : null}
              <VoiceRow
                voice={voice}
                model={note.model}
                playing={voice ? sample.isPlaying(voice.id) : false}
                loading={voice ? sample.isLoading(voice.id) : false}
                onSample={() => {
                  if (voice) void sample.play(voice);
                }}
                onChange={() => setPicking(true)}
              />
              <VoiceCanLine abilities={abilities} />
              {catalog.loaded && !catalog.voices.some((v) => v.available && (v.kind === "builtin" || v.kind === "preset")) ? (
                // B0325: Voice setup without the Kokoro quick voices and no natural voice model downloaded.
                <p className="muted-text voice-speak__hint" role="status">
                  {t("voice.speak.noVoiceYet", {
                    defaultValue:
                      "No voice can speak yet: the quick voices were left out of Voice setup and no natural voice model is downloaded. Download a natural voice model, or tick Quick voices under Voice setup > Choose parts (about 330 MB).",
                  })}
                </p>
              ) : null}
              {installModel ? <InstallVoiceCard model={installModel} onDownload={() => void catalog.download(installModel.key)} /> : null}

              {designing && designChoices.length >= 2 ? (
                <label className="voice-settings__field voice-speak__clone-model">
                  <span>{t("voice.speak.designModel", { defaultValue: "Design model" })}</span>
                  <select className="text-input" value={note.model?.key ?? ""} onChange={(e) => changeSpeakForm({ designModel: e.target.value })}>
                    {designChoices.map((m) => (
                      <option key={m.key} value={m.key}>
                        {m.name}
                      </option>
                    ))}
                  </select>
                </label>
              ) : null}

              {cloned && cloneChoices.length >= 2 ? (
                <label className="voice-settings__field voice-speak__clone-model">
                  <span>{t("voice.speak.cloneModel", { defaultValue: "Cloning model" })}</span>
                  <select className="text-input" value={note.model?.key ?? ""} onChange={(e) => changeSpeakForm({ cloneModel: e.target.value })}>
                    {cloneChoices.map((m) => (
                      <option key={m.key} value={m.key}>
                        {m.name}
                      </option>
                    ))}
                  </select>
                </label>
              ) : null}

              <TagChips controls={controls} onInsert={addTag} />

              <SpeakStyle
                enabled={styleInfo.enabled}
                designing={designing}
                steered={steered}
                style={style}
                onStyle={setStyle}
                gap={gap}
                onDownload={(key) => void catalog.download(key)}
                onChoose={() => setPicking(true)}
              />

              <LanguageAndExpression
                controls={controls}
                language={chosenLanguage}
                onLanguage={(value) => changeSpeakForm({ language: value })}
                expression={chosenExpression}
                onExpression={(value) => changeSpeakForm({ expression: value })}
              />

              <div className="voice-studio__row">
                <label className="voice-settings__field">
                  <span>
                    {t("voice.speak.speed", { defaultValue: "Speed" })} ({requestSpeed.toFixed(1)}×)
                  </span>
                  <input
                    type="range"
                    min={0.5}
                    max={2}
                    step={0.1}
                    value={requestSpeed}
                    disabled={!limits.speed}
                    aria-describedby={limits.speed ? undefined : "voice-speak-speed-reason"}
                    onChange={(e) => changeSpeakForm({ speed: parseFloat(e.target.value) })}
                  />
                </label>
              </div>
              {limits.speed ? null : (
                <p id="voice-speak-speed-reason" className="muted-text voice-speak__hint">
                  {t("voice.speak.speedNeedsFfmpeg", { defaultValue: "Speed for this voice needs ffmpeg, which is not installed. Install it under Settings > Accelerators." })}
                </p>
              )}

              <SpeakAdvanced
                pitch={requestPitch}
                pitchEnabled={limits.pitch}
                onPitch={(value) => changeSpeakForm({ pitch: value })}
                seed={seed}
                onSeed={(value) => changeSpeakForm({ seed: value })}
                guidance={{ range: controls.guidance, value: chosenGuidance, changed: guidance !== null && guidance !== controls.guidance?.default }}
                onGuidance={(value) => changeSpeakForm({ guidance: value })}
                onReset={() => changeSpeakForm({ pitch: 0, seed: "", guidance: null })}
              />

              <SpeakModelLine
                voice={voice}
                note={note}
                runtime={runtime}
                onDownload={(key) => void catalog.download(key)}
                onManage={onTabChange ? () => onTabChange("voice-models") : undefined}
              />
            </div>
          </div>
          <div ref={stripRef} className="studio-shell__estimate voice-speak__generate">
            {/* What stops a run, and what the last one said, stay beside the button that is always in view (M10). */}
            {shortSample && note.model ? (
              <p className="voice-error" role="alert">
                {t("voice.speak.sampleTooShort", {
                  defaultValue: "{name} needs a voice sample of at least {min} seconds; this one is {secs}. Pick another cloning model.",
                  name: note.model.name,
                  min: note.model.minReferenceS ?? 0,
                  secs: (voice?.durationS ?? 0).toFixed(1),
                })}
              </p>
            ) : null}
            {tooLong ? (
              <p className="voice-error" role="alert">
                {t("voice.speak.cloneTooLong", {
                  defaultValue: "This is too long for one cloned-voice clip. Shorten it to {max} characters.",
                  max: MAX_REQUEST_CHARS.toLocaleString(),
                })}
              </p>
            ) : null}
            {designing && !style.trim() ? (
              <p className="muted-text voice-speak__hint">
                {t("voice.speak.describeFirst", { defaultValue: "Describe the voice you want before generating." })}
              </p>
            ) : null}
            {error ? <SpeakError error={error} onAction={errorHandler(error)} /> : null}
            {notes.map((line) => (
              <p key={line} className="muted-text voice-speak__hint">
                {line}
              </p>
            ))}
            {kept ? (
              <div className="voice-speak__kept">
                {kept.error ? <SpeakError error={kept.error} onAction={kept.error.action === "retry" ? null : errorHandler(kept.error)} /> : null}
                <p>
                  {t("voice.speakRun.kept", {
                    defaultValue: "{done} of {total} parts are finished and kept. Continue goes on with the same voice and settings.",
                    done: kept.done.length,
                    total: kept.parts.length,
                  })}{" "}
                  {kept.text === text
                    ? null
                    : t("voice.speakRun.oldText", { defaultValue: "A finished part reads differently now, so Continue speaks the text as it was when you started." })}
                </p>
                <div className="button-row">
                  <button type="button" className="primary-button voice-speak__next" onClick={() => void continueSpeak(text)}>
                    {t("voice.speakRun.continue", { defaultValue: "Continue from part {n}", n: Math.min(kept.done.length + 1, kept.parts.length) })}
                  </button>
                  <button type="button" className="secondary-button" onClick={() => void saveFinishedParts()}>
                    {t("voice.speakRun.saveDone", { defaultValue: "Save what is done" })}
                  </button>
                  <button type="button" className="secondary-button" onClick={dropFinishedParts}>
                    {t("voice.speakRun.discard", { defaultValue: "Discard" })}
                  </button>
                </div>
              </div>
            ) : null}
            <p className="sr-only" role="status">
              {ready ? t("voice.speakRun.ready", { defaultValue: "Audio ready" }) : ""}
            </p>
            <div className="button-row">
              {run?.running ? (
                <>
                  <span className="voice-studio__progress" aria-live="polite">
                    {t("voice.speak.progress", {
                      defaultValue: "Part {done} of {total}",
                      done: Math.min(run.done.length + 1, run.plan.parts.length),
                      total: run.plan.parts.length,
                    })}
                  </span>
                  <progress max={run.plan.parts.length} value={run.done.length} />
                  <button type="button" className="secondary-button voice-speak__next" onClick={cancelSpeakRun}>
                    {t("voice.cancel", { defaultValue: "Cancel" })}
                  </button>
                  {queueLine ? (
                    <span className="muted-text" aria-live="polite">
                      {t(`voice.speak.queue.${queueLine}`, { defaultValue: "Waiting for another job to finish. Speech starts right after it." })}
                    </span>
                  ) : null}
                </>
              ) : (
                <button
                  type="button"
                  className={kept ? "secondary-button" : "primary-button voice-speak__next"}
                  disabled={!canStart || parts.length === 0}
                  onClick={generate}
                >
                  {parts.length > 1
                    ? t("voice.speak.generateParts", { defaultValue: "Generate audio ({n} parts)", n: parts.length })
                    : t("voice.speak.generate", { defaultValue: "Generate audio" })}
                </button>
              )}
            </div>
          </div>
        </section>
        <div className="studio-shell__results">
          <section ref={resultsRef} className="studio-result voice-speak__takes" aria-label={t("voice.speak.recent", { defaultValue: "Recent clips" })}>
            {clips.length > 0 ? (
              <>
                <p className="muted-text voice-speak__hint">
                  <strong>{t("voice.speak.recent", { defaultValue: "Recent clips" })}</strong>
                </p>
                {clips.map((clip) => (
                  <SpeakResultRow
                    key={clip.url}
                    output={clip}
                    onTabChange={onTabChange}
                    onError={(err) => setError(describeVoiceError(err))}
                    onUseSeed={seed.trim() === String(clip.seed) ? undefined : (value) => changeSpeakForm({ seed: String(value) })}
                    onOpenLibrary={
                      onTabChange
                        ? () => {
                            requestLibraryFilter("speech");
                            onTabChange("voice-gallery");
                          }
                        : undefined
                    }
                  />
                ))}
              </>
            ) : (
              <div className="empty-state studio-result__empty">
                <p>
                  {running
                    ? t("voice.speak.emptyRunning", { defaultValue: "Your clip shows here when it is done." })
                    : t("voice.speak.emptyTakes", {
                        defaultValue: "Your clips show here. Type some text and press Generate audio; every clip is also saved to the Library.",
                      })}
                </p>
              </div>
            )}
          </section>
        </div>
      </div>
      {picking ? (
        <Drawer
          title={t("voice.picker.drawerTitle", { defaultValue: "Choose a voice" })}
          subtitle={t("voice.picker.drawerHint", { defaultValue: "Click a voice to use it in Speak. The sample button plays a short line." })}
          onClose={() => setPicking(false)}
          className="voice-drawer"
        >
          <VoicePicker
            voices={catalog.voices}
            models={catalog.models}
            selectedId={voiceId}
            onSelect={onVoiceChange}
            onChoose={() => setPicking(false)}
            modelsAvailable={catalog.modelsAvailable}
            isPlaying={sample.isPlaying}
            isLoading={sample.isLoading}
            onSample={(entry) => void sample.play(entry)}
            onNewClone={
              catalog.cloneAllowed && onNewClone
                ? () => {
                    setPicking(false);
                    onNewClone();
                  }
                : undefined
            }
            onGetMore={onTabChange ? () => onTabChange("voice-models") : undefined}
            onAddonInstalled={() => void catalog.refresh()}
          />
        </Drawer>
      ) : null}
    </div>
  );
}
