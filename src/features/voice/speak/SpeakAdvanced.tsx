/**
 * Speak's Advanced group (UX declutter phase 4): pitch, seed and, for models that take it, how closely a voice
 * sample is followed. The closed group says what is set and how many values differ from the defaults (no pitch
 * shift, a random seed, the model's guidance), with Reset. Pitch without ffmpeg stays disabled with its reason.
 */
import { useTranslation } from "react-i18next";
import { Disclosure } from "../../../components/Disclosure";
import { summaryLine } from "../../../components/studioSummary";
import { GuidanceSlider } from "./SpeakControls";
import type { VoiceSliderRange } from "../../../types";

export interface SpeakAdvancedProps {
  /** The pitch the request sends (0 while ffmpeg is missing). */
  pitch: number;
  pitchEnabled: boolean;
  onPitch: (value: number) => void;
  seed: string;
  onSeed: (value: string) => void;
  guidance: { range: VoiceSliderRange | null; value: number; changed: boolean };
  onGuidance: (value: number) => void;
  onReset: () => void;
}

export function SpeakAdvanced({ pitch, pitchEnabled, onPitch, seed, onSeed, guidance, onGuidance, onReset }: SpeakAdvancedProps) {
  const { t } = useTranslation("studio");
  const seedSet = seed.trim() !== "";
  const changed = Number(pitch !== 0) + Number(seedSet) + Number(Boolean(guidance.range) && guidance.changed);
  const summary = summaryLine([
    pitch !== 0 ? t("voice.speak.summaryPitch", { defaultValue: "Pitch {n}", n: pitch > 0 ? `+${pitch}` : String(pitch) }) : null,
    seedSet
      ? t("voice.speak.summarySeed", { defaultValue: "Seed {n}", n: seed.trim() })
      : t("voice.speak.summaryRandomSeed", { defaultValue: "Random seed" }),
    guidance.range ? t("voice.speak.summaryGuidance", { defaultValue: "Follow sample {n}", n: guidance.value }) : null,
  ]);
  return (
    <Disclosure id="speak-advanced" title={t("voice.speak.advanced", { defaultValue: "Advanced" })} summary={summary} changed={changed} onReset={onReset}>
      <label className="voice-settings__field">
        <span>
          {t("voice.speak.pitch", { defaultValue: "Pitch" })} ({pitch > 0 ? "+" : ""}
          {pitch})
        </span>
        <input
          type="range"
          min={-12}
          max={12}
          step={1}
          value={pitch}
          disabled={!pitchEnabled}
          aria-describedby={pitchEnabled ? undefined : "voice-speak-pitch-reason"}
          onChange={(e) => onPitch(parseInt(e.target.value, 10))}
        />
      </label>
      {pitchEnabled ? null : (
        <p id="voice-speak-pitch-reason" className="muted-text voice-speak__hint">
          {t("voice.speak.pitchNeedsFfmpeg", { defaultValue: "Pitch needs ffmpeg, which is not installed. Install it under Settings > Accelerators." })}
        </p>
      )}
      <label className="voice-settings__field">
        <span>{t("voice.speak.seed", { defaultValue: "Seed (leave empty for a different take each time)" })}</span>
        <input type="number" className="text-input" min={0} max={2147483647} value={seed} onChange={(e) => onSeed(e.target.value)} />
      </label>
      <GuidanceSlider range={guidance.range} value={guidance.value} onChange={onGuidance} />
    </Disclosure>
  );
}
