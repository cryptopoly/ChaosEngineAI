import { useTranslation } from "react-i18next";

interface TemperatureChipProps {
  /** Default value pulled from launch settings (used when no override is set) */
  defaultValue: number;
  /** Current per-thread override; null/undefined means "use default" */
  override: number | null;
  onChange: (override: number | null) => void;
  disabled?: boolean;
}

const MIN_TEMP = 0;
const MAX_TEMP = 2;
const STEP = 0.05;

/** The per-thread temperature override, as a group inside the composer's Settings (D0177). */
export function TemperatureChip({ defaultValue, override, onChange, disabled }: TemperatureChipProps) {
  const { t } = useTranslation("chat");
  const effective = override ?? defaultValue;
  const isOverridden = override !== null && override !== undefined;

  const fields = (
    <>
      <label className="temp-chip__label">
        <span>{t("tempChip.overrideLabel", { defaultValue: "Override temperature" })}</span>
        <input
          type="range"
          disabled={disabled}
          min={MIN_TEMP}
          max={MAX_TEMP}
          step={STEP}
          value={effective}
          onChange={(event) => onChange(parseFloat(event.target.value))}
        />
      </label>
      <div className="temp-chip__row">
        <input
          type="number"
          className="text-input temp-chip__number"
          disabled={disabled}
          min={MIN_TEMP}
          max={MAX_TEMP}
          step={STEP}
          value={effective}
          onChange={(event) => {
            const n = parseFloat(event.target.value);
            if (Number.isFinite(n)) {
              onChange(Math.min(MAX_TEMP, Math.max(MIN_TEMP, n)));
            }
          }}
        />
        <button
          type="button"
          className="secondary-button temp-chip__reset"
          onClick={() => onChange(null)}
          disabled={disabled || !isOverridden}
        >
          {t("tempChip.reset", { defaultValue: "Reset" })}
        </button>
      </div>
      <p className="temp-chip__hint">
        {t("tempChip.hint", {
          value: defaultValue.toFixed(2),
          defaultValue: `Lower = focused. Higher = creative. Default ${defaultValue.toFixed(2)} from launch settings.`,
        })}
      </p>
    </>
  );
  return <div className="temp-chip__inline">{fields}</div>;
}
