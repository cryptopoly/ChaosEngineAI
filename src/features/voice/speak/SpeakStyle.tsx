/**
 * Speak's style part: the style box and its shortcut chips for a voice that takes a style, the description box for
 * a designed voice, or the one sentence that says why style is not offered (with its download or voice choice).
 */
import { useTranslation } from "react-i18next";
import { StyleGapNote } from "./SpeakControls";
import { STYLE_CHIPS, downloadSizeGb, type StyleGap } from "./speakLogic";

const CHIP_LABELS: Record<string, string> = {
  neutral: "Neutral",
  angry: "Angry",
  sad: "Sad",
  excited: "Excited",
  whisper: "Whisper",
  calm: "Calm",
};

export interface SpeakStyleProps {
  /** The chosen voice and model take a style. */
  enabled: boolean;
  designing: boolean;
  /** A cloned voice on a model that can follow a style at some cost to the likeness. */
  steered: boolean;
  style: string;
  onStyle: (value: string) => void;
  gap: StyleGap | null;
  onDownload: (key: string) => void;
  onChoose: () => void;
}

export function SpeakStyle({ enabled, designing, steered, style, onStyle, gap, onDownload, onChoose }: SpeakStyleProps) {
  const { t } = useTranslation("studio");
  return (
    <div className="voice-speak__style">
      {enabled ? (
        <>
          <label className="voice-settings__field">
            <span>{designing ? t("voice.speak.describe", { defaultValue: "Describe the voice" }) : t("voice.speak.style", { defaultValue: "Style" })}</span>
            <textarea
              className="text-input voice-textarea voice-speak__style-box"
              value={style}
              maxLength={500}
              onChange={(e) => onStyle(e.target.value)}
              placeholder={
                designing
                  ? t("voice.speak.describePlaceholder", { defaultValue: "A warm woman in her thirties, calm and clear, speaking at an easy pace." })
                  : t("voice.speak.stylePlaceholderFree", { defaultValue: "Tone, pace, accent, in your own words. For example: a tired, gentle bedtime voice, slow, slight Irish accent." })
              }
            />
          </label>
          {!designing ? (
            <div className="voice-speak__chips" role="group" aria-label={t("voice.speak.styleChips", { defaultValue: "Style shortcuts" })}>
              {STYLE_CHIPS.map((chip) => (
                <button
                  key={chip.id}
                  type="button"
                  className={`voice-speak__chip${style === chip.instruction && chip.instruction !== "" ? " voice-speak__chip--on" : ""}`}
                  onClick={() => onStyle(chip.instruction)}
                >
                  {t(`voice.speak.chips.${chip.id}`, { defaultValue: CHIP_LABELS[chip.id] })}
                </button>
              ))}
            </div>
          ) : null}
        </>
      ) : gap ? (
        <StyleGapNote gap={gap} onDownload={onDownload} onChoose={onChoose} sizeGb={gap.model ? downloadSizeGb(gap.model) : 0} />
      ) : null}
      {designing ? (
        <p className="muted-text voice-speak__hint">
          {t("voice.speak.describeHint", {
            defaultValue: "Say the age, gender, pitch, tone, accent and pace. The voice changes on every run; set a seed under Advanced to keep it.",
          })}
        </p>
      ) : null}
      {steered ? (
        <p className="muted-text voice-speak__hint">
          {t("voice.speak.steeredNote", {
            defaultValue: "VoxCPM2 can follow a style for a cloned voice; with a style it keeps a little less of the likeness. Leave it empty for the closest match.",
          })}
        </p>
      ) : null}
    </div>
  );
}
