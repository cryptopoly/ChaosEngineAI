import { useState, type ReactNode } from "react";

interface SliderFieldProps {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  /** `minor` ticks hide on a phone, where they would run into their neighbour. */
  ticks?: Array<{ value: number; label: string; minor?: boolean }>;
  formatValue?: (v: number) => string;
  onChange: (value: number) => void;
  /** What the setting does, behind an "i" button beside the label (kept off the page to save room). */
  info?: ReactNode;
  /** The "i" button's tooltip and accessible name. */
  infoTitle?: string;
}

export function SliderField(props: SliderFieldProps) {
  const displayValue = props.formatValue ? props.formatValue(props.value) : String(props.value);
  const [showInfo, setShowInfo] = useState(false);
  return (
    <div className="slider-field">
      <div className="slider-field__header">
        <span className="slider-field__label">
          {props.label}
          {props.info ? (
            <button
              type="button"
              className="cache-strategy-info-btn slider-field__info-btn"
              aria-expanded={showInfo}
              aria-label={props.infoTitle ?? props.label}
              title={props.infoTitle ?? props.label}
              onClick={() => setShowInfo(!showInfo)}
            >
              i
            </button>
          ) : null}
        </span>
        <span className="slider-field__value">{displayValue}</span>
      </div>
      <input
        className="slider-input"
        type="range"
        aria-label={props.label}
        aria-valuetext={displayValue}
        min={props.min}
        max={props.max}
        step={props.step}
        value={props.value}
        onChange={(e) => props.onChange(Number(e.target.value))}
        style={{ ["--slider-pct" as any]: `${((props.value - props.min) / (props.max - props.min)) * 100}%` }}
      />
      {props.ticks ? (
        <div className="slider-ticks">
          {props.ticks.map((tick) => (
            <span
              key={tick.value}
              className={`slider-tick${tick.value === props.value ? " slider-tick--active" : ""}${tick.minor ? " slider-tick--minor" : ""}`}
              style={{ left: `${((tick.value - props.min) / (props.max - props.min)) * 100}%` }}
            >
              {tick.label}
            </span>
          ))}
        </div>
      ) : null}
      {props.info && showInfo ? <div className="cache-strategy-info-panel slider-field__info">{props.info}</div> : null}
    </div>
  );
}
