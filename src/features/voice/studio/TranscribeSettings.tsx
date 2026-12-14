/**
 * Transcribe's settings above the drop zone: the model on a row of its own so its name and language mode are never
 * cut (UX declutter phase 4), the language and Remember as default under it, the first-file download note, and the
 * translate and speaker-label options with the reason when one is not available.
 */
import type { MutableRefObject } from "react";
import { useTranslation } from "react-i18next";
import type { SttModel, VoiceRuntime } from "../../../types";
import { ModelAdviceLine } from "../../../components/studio/ModelAdvice";
import { adviceOptionLabel, recommendedFor } from "../../../components/studio/adviceText";
import { VOICE_LANGUAGES, sttLanguageMode, sttLanguageModeText, voiceLanguageName } from "../voiceLanguages";

const SPEAKER_COUNTS = [0, 2, 3, 4, 5, 6, 8];
const STT_JOBS = ["speech-to-text"] as const;

export interface JobOptions {
  model: string;
  language: string;
  translate: boolean;
  speakers: boolean;
  speakerCount: number;
}

export interface TranscribeSettingsProps {
  runtime: VoiceRuntime;
  options: JobOptions;
  /** The chosen model row, if it is in the list. */
  model: SttModel | undefined;
  canTranslate: boolean;
  findsLanguage: boolean;
  remember: boolean;
  modelSelect: MutableRefObject<HTMLSelectElement | null>;
  languageSelect: MutableRefObject<HTMLSelectElement | null>;
  /** A model or language change (saved as the default too once Remember is ticked). */
  onChange: (patch: Partial<Pick<JobOptions, "model" | "language">>) => void;
  onOptions: (next: JobOptions) => void;
  onRemember: (on: boolean) => void;
  onOpenModels: () => void;
}

export function TranscribeSettings({
  runtime, options, model, canTranslate, findsLanguage, remember, modelSelect, languageSelect, onChange, onOptions, onRemember, onOpenModels,
}: TranscribeSettingsProps) {
  const { t, i18n } = useTranslation("studio");
  const tf = t as unknown as (key: string, options?: Record<string, unknown>) => string;
  const recommended = recommendedFor(runtime.sttModels, "speech-to-text");
  return (
    <>
      <label className="voice-settings__field voice-studio__model-field">
        <span>{t("voice.transcribe.model", { defaultValue: "Model" })}</span>
        <select ref={modelSelect} className="text-input" value={options.model} onChange={(e) => onChange({ model: e.target.value })}>
          {runtime.sttModels.map((m) => (
            <option key={m.id} value={m.id}>
              {t("voice.transcribe.modelOption", {
                defaultValue: "{name}, {language}",
                name: adviceOptionLabel(tf as never, m.name, m, STT_JOBS),
                language: sttLanguageModeText(sttLanguageMode(m.key, options.language), tf),
              })}
            </option>
          ))}
        </select>
      </label>
      {/* The recommended mark with its reason; another model is named with one button to switch to it. */}
      <ModelAdviceLine
        showPictureInput={false}
        row={model ? { id: model.key ?? model.id, advice: model.advice } : null}
        jobs={STT_JOBS}
        // Choosing a model here downloads nothing (the note below says what the first file fetches), so the pick is
        // offered with Switch whether or not it is on disk.
        suggest={recommended ? { ...recommended, installed: true } : null}
        offerInstalled
        onSwitch={(key) => {
          const target = runtime.sttModels.find((m) => m.key === key);
          if (target) onChange({ model: target.id });
        }}
      />
      <div className="voice-studio__row">
        <label className="voice-settings__field">
          <span>{t("voice.transcribe.language", { defaultValue: "Language" })}</span>
          <select
            ref={languageSelect}
            className="text-input"
            value={findsLanguage ? "" : options.language}
            disabled={findsLanguage}
            title={findsLanguage ? t("voice.transcribe.languageFixed", { defaultValue: "This model finds the language itself." }) : undefined}
            onChange={(e) => onChange({ language: e.target.value })}
          >
            {VOICE_LANGUAGES.map(([code, label]) => (
              <option key={code} value={code}>
                {voiceLanguageName(code, label, i18n.language)}
              </option>
            ))}
          </select>
        </label>
        <label
          className="checkbox-label"
          title={t("voice.transcribe.rememberTitle", { defaultValue: "Dictate in Chat and voice calls use this model and language too." })}
        >
          <input type="checkbox" checked={remember} onChange={(e) => onRemember(e.target.checked)} />
          <span>{t("voice.transcribe.remember", { defaultValue: "Remember as default" })}</span>
        </label>
      </div>
      {model && !model.installed ? (
        <p className="muted-text voice-studio__download-note">
          {t("voice.transcribe.downloadsFirst", { defaultValue: "Downloads {gb} GB before the first file.", gb: model.sizeGb })}
        </p>
      ) : null}

      <div className="voice-studio__options">
        <label className="checkbox-label">
          <input
            type="checkbox"
            checked={options.translate && canTranslate}
            disabled={!canTranslate}
            onChange={(e) => onOptions({ ...options, translate: e.target.checked })}
          />
          <span>{t("voice.transcribe.translateWhich", { defaultValue: "Translate to English (Whisper Small or Base)" })}</span>
        </label>
        <label className="checkbox-label">
          <input
            type="checkbox"
            checked={options.speakers && runtime.speakersAvailable}
            disabled={!runtime.speakersAvailable}
            onChange={(e) => onOptions({ ...options, speakers: e.target.checked })}
          />
          <span>{t("voice.transcribe.speakers", { defaultValue: "Label speakers" })}</span>
        </label>
        {options.speakers && runtime.speakersAvailable ? (
          <select
            className="text-input voice-studio__count"
            value={options.speakerCount}
            aria-label={t("voice.transcribe.speakerCount", { defaultValue: "Number of speakers" })}
            onChange={(e) => onOptions({ ...options, speakerCount: Number(e.target.value) })}
          >
            {SPEAKER_COUNTS.map((n) => (
              <option key={n} value={n}>
                {n === 0 ? t("voice.transcribe.speakersAuto", { defaultValue: "Find how many" }) : t("voice.transcribe.speakersN", { defaultValue: "{n} speakers", n })}
              </option>
            ))}
          </select>
        ) : null}
        {model?.needsAligner && runtime.aligner && !runtime.aligner.installed ? (
          <span className="muted-text voice-studio__word-timings">
            {t("voice.transcribe.needsWordTimings", {
              defaultValue: "{name} gives segment times only until the Word timings download ({gb} GB) is in.",
              name: model.name,
              gb: runtime.aligner.sizeGb,
            })}{" "}
            <button type="button" className="link-button" onClick={onOpenModels}>
              {t("voice.studio.openModels", { defaultValue: "Open Voice Models" })}
            </button>
          </span>
        ) : null}
        {!runtime.speakersAvailable ? (
          <span className="muted-text">
            {t("voice.transcribe.speakersNeedUpdate", { defaultValue: "Speaker labels need a voice runtime update." })}{" "}
            <button type="button" className="link-button" onClick={onOpenModels}>
              {t("voice.studio.openModels", { defaultValue: "Open Voice Models" })}
            </button>
          </span>
        ) : null}
      </div>
    </>
  );
}
