/**
 * The line under Speak's options that names the model a voice runs with and what a run costs, or what is missing
 * first: a download (with its button), a download in progress, or why this computer cannot run the model.
 */
import { useTranslation } from "react-i18next";
import type { VoiceEntry, VoiceRuntime } from "../../../types";
import { unsupportedModelText } from "../models/voiceModelsLogic";
import { useCostText } from "./costText";
import { costLabel, type ModelNote } from "./speakLogic";
import { ModelAdviceLine } from "../../../components/studio/ModelAdvice";

const SPEECH_JOBS = ["speech", "voice-clone"] as const;

export interface SpeakModelLineProps {
  voice: VoiceEntry | null;
  note: ModelNote;
  runtime: VoiceRuntime | null;
  onDownload: (key: string) => void;
  onManage?: () => void;
}

export function SpeakModelLine({ voice, note, runtime, onDownload, onManage }: SpeakModelLineProps) {
  const { t } = useTranslation("studio");
  const costs = useCostText();
  const model = note.model;
  return (
    <>
      <p className="muted-text voice-speak__model" aria-live="polite">
        {voice == null
          ? ""
          : model == null && voice.kind === "builtin"
            ? t("voice.speak.modelKokoroCost", { defaultValue: "Runs with Kokoro, {detail}.", detail: costs.detail(costLabel(null)) })
            : model
              ? model.installed
                ? t("voice.speak.modelReadyCost", { defaultValue: "Runs with {name}: {detail}.", name: model.name, detail: costs.detail(costLabel(model)) })
                : note.downloading
                  ? model.download.phase === "watermark"
                    ? t("voice.clone.installingWatermark", { defaultValue: "Installing the watermark component…" })
                    : t("voice.speak.modelDownloading", { defaultValue: "Downloading {name}…", name: model.name })
                  : !model.supported
                    ? `${model.name}: ${unsupportedModelText(model, runtime)}`
                    : `${t("voice.speak.modelNeeds", { defaultValue: "Needs {name} ({gb} GB), not downloaded yet.", name: model.name, gb: model.sizeGb })} ${t("voice.speak.modelNeedsCost", { defaultValue: "Once downloaded: {detail}.", detail: costs.detail(costLabel(model)) })}`
              : (voice.needs ?? "")}{" "}
        {model && model.supported && !model.installed && !note.downloading ? (
          <button type="button" className="secondary-button" onClick={() => onDownload(model.key)}>
            {t("voice.models.download", { defaultValue: "Download" })}
          </button>
        ) : null}
        {voice && onManage ? (
          <>
            {" "}
            <button type="button" className="link-button" onClick={onManage}>
              {t("voice.speak.manageInModels", { defaultValue: "Manage in Models" })}
            </button>
          </>
        ) : null}
      </p>
      {/* The recommended mark with its reason, when the voice runs with the catalogue's pick. */}
      <ModelAdviceLine showPictureInput={false} row={model ? { id: model.key, advice: model.advice } : null} jobs={SPEECH_JOBS} />
    </>
  );
}
