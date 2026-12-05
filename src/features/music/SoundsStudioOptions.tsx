/**
 * The Sounds Studio's Options group: variations, steps (on rows that have them) and seed, with the summary of the
 * closed group and how many values differ from the defaults (one variation, the model's steps, a random seed).
 */
import { useTranslation } from "react-i18next";
import { changedCount, summaryLine } from "../../components/studioSummary";
import type { MusicModelVariant } from "../../types";
import { SOUND_VARIATION_CHOICES, effectiveSoundSteps, soundDefaultSteps, soundStepsOptions, type SoundForm } from "./soundsLogic";

type Translate = (key: string, options?: Record<string, unknown>) => string;

/** The group's values at their defaults: what Reset puts back. */
export const SOUND_OPTION_DEFAULTS: Pick<SoundForm, "variations" | "steps" | "seed"> = { variations: 1, steps: null, seed: null };

export function soundOptionsChanged(form: SoundForm): number {
  return changedCount(form, SOUND_OPTION_DEFAULTS, ["variations", "steps", "seed"]);
}

export function soundOptionsSummary(t: Translate, form: SoundForm, variant: MusicModelVariant | null): string {
  const steps = effectiveSoundSteps(form, variant);
  return (
    summaryLine([
      t("musicStudio.options.summaryVariations", { defaultValue: "{n, plural, one {# variation} other {# variations}}", n: form.variations }),
      soundStepsOptions(variant) && steps !== null ? t("musicStudio.options.summarySteps", { defaultValue: "{n} steps", n: steps }) : null,
      form.seed === null
        ? t("musicStudio.options.randomSeed", { defaultValue: "Random seed" })
        : t("musicStudio.options.summarySeed", { defaultValue: "Seed {n}", n: form.seed }),
    ]) ?? ""
  );
}

export interface SoundsOptionsBodyProps {
  form: SoundForm;
  variant: MusicModelVariant | null;
  onChange: (patch: Partial<SoundForm>) => void;
  disabled?: boolean;
}

export function SoundsOptionsBody({ form, variant, onChange, disabled }: SoundsOptionsBodyProps) {
  const { t } = useTranslation("studio");
  const stepsOptions = soundStepsOptions(variant);
  const defaultSteps = soundDefaultSteps(variant);
  const chosenSteps = effectiveSoundSteps(form, variant);
  return (
    <div className="music-options">
      <div className="music-options__group">
        <span className="preset-row-label">{t("musicStudio.options.variations", { defaultValue: "Variations" })}</span>
        <div className="preset-row">
          {SOUND_VARIATION_CHOICES.map((choice) => (
            <button
              key={choice}
              type="button"
              className={`preset-pill${form.variations === choice ? " active" : ""}`}
              aria-pressed={form.variations === choice}
              disabled={disabled}
              onClick={() => onChange({ variations: choice })}
            >
              <span className="preset-pill-label">{choice}</span>
            </button>
          ))}
        </div>
      </div>
      {stepsOptions && defaultSteps !== null ? (
        <div className="music-options__group music-options__steps" role="group" aria-label={t("musicStudio.options.steps", { defaultValue: "Steps" })}>
          <span className="preset-row-label">{t("musicStudio.options.steps", { defaultValue: "Steps" })}</span>
          <div className="preset-row">
            {stepsOptions.presets.map((preset) => (
              <button
                key={preset}
                type="button"
                className={`preset-pill${chosenSteps === preset ? " active" : ""}`}
                aria-pressed={chosenSteps === preset}
                disabled={disabled}
                onClick={() => onChange({ steps: preset === defaultSteps ? null : preset })}
              >
                <span className="preset-pill-label">{preset}</span>
              </button>
            ))}
            <input
              className="text-input music-options__steps-input"
              type="number"
              inputMode="numeric"
              min={stepsOptions.min}
              max={stepsOptions.max}
              step={1}
              disabled={disabled}
              aria-label={t("musicStudio.options.stepsNumber", { defaultValue: "Number of steps" })}
              value={chosenSteps ?? ""}
              onChange={(event) => {
                const text = event.target.value.trim();
                onChange({ steps: text === "" ? null : Math.round(Number(text)) });
              }}
            />
          </div>
          <small className="muted-text">
            {t("musicStudio.options.stepsNote", {
              defaultValue: "Fewer steps are faster but can sound worse. {n} is the model author's setting.",
              n: defaultSteps,
            })}
          </small>
        </div>
      ) : null}
      <label className="music-options__field">
        <span>{t("musicStudio.options.seed", { defaultValue: "Seed" })}</span>
        <input
          className="text-input"
          type="number"
          inputMode="numeric"
          min={0}
          disabled={disabled}
          placeholder={t("musicStudio.options.random", { defaultValue: "Random" })}
          value={form.seed ?? ""}
          onChange={(event) => onChange({ seed: event.target.value.trim() === "" ? null : Math.round(Number(event.target.value)) })}
        />
      </label>
    </div>
  );
}
