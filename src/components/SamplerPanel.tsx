import { useTranslation } from "react-i18next";
import type { SamplerOverrides } from "../types";

/**
 * Phase 2.2: advanced sampler panel for per-thread overrides.
 *
 * Renders as the Samplers group inside the composer's Settings (D0177). Each control accepts
 * `null` (= use backend default) and returns `null` again on Reset.
 * The panel does NOT own state — it's a controlled component so the
 * parent (ChatTab) can persist to localStorage on every change.
 */
export interface SamplerPanelProps {
  overrides: SamplerOverrides;
  onChange: (overrides: SamplerOverrides) => void;
  disabled?: boolean;
}

/** How many sampler values are set. An empty JSON schema box is not an override. */
export function samplerOverrideCount(overrides: SamplerOverrides): number {
  return Object.entries(overrides).filter(([key, value]) => {
    if (value == null) return false;
    if (key === "jsonSchemaText" && typeof value === "string" && value.trim() === "") {
      return false;
    }
    return true;
  }).length;
}

interface NumericInputProps {
  label: string;
  /** The backend's parameter name, shown small under the plain name. */
  param: string;
  hint: string;
  value: number | null | undefined;
  min: number;
  max: number;
  step: number;
  defaultLabel: string;
  onChange: (value: number | null) => void;
  disabled?: boolean;
}

function NumericInput({ label, param, hint, value, min, max, step, defaultLabel, onChange, disabled }: NumericInputProps) {
  const { t } = useTranslation("chat");
  const isOverridden = value != null;
  return (
    <div className="sampler-row">
      <div className="sampler-row__label">
        <strong>{label} <code className="sampler-row__param">{param}</code></strong>
        <small>{hint}</small>
      </div>
      <div className="sampler-row__input">
        <input
          aria-label={label}
          type="number"
          className="text-input sampler-row__number"
          min={min}
          max={max}
          step={step}
          value={value ?? ""}
          placeholder={defaultLabel}
          disabled={disabled}
          onChange={(event) => {
            const raw = event.target.value;
            if (raw === "") {
              onChange(null);
              return;
            }
            const parsed = parseFloat(raw);
            if (Number.isFinite(parsed)) onChange(parsed);
          }}
        />
        {isOverridden ? (
          <button
            type="button"
            className="sampler-row__reset"
            onClick={() => onChange(null)}
            disabled={disabled}
            title={t("samplerPanel.useBackendDefault", { defaultValue: "Use backend default" })}
          >
            {t("samplerPanel.reset", { defaultValue: "Reset" })}
          </button>
        ) : null}
      </div>
    </div>
  );
}

export function SamplerPanel({ overrides, onChange, disabled }: SamplerPanelProps) {
  const { t } = useTranslation("chat");
  const schemaText = overrides.jsonSchemaText ?? "";
  const schemaError = (() => {
    if (!schemaText.trim()) return null;
    try {
      const parsed = JSON.parse(schemaText);
      if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
        return t("samplerPanel.schemaNotObject", { defaultValue: "Schema must be a JSON object" });
      }
      return null;
    } catch (err) {
      return err instanceof Error ? err.message : t("samplerPanel.invalidJson", { defaultValue: "Invalid JSON" });
    }
  })();

  const rareSet = [overrides.xtcProbability, overrides.xtcThreshold, overrides.dryMultiplier, overrides.mirostatMode]
    .some((value) => value != null) || schemaText.trim() !== "";

  function patch<K extends keyof SamplerOverrides>(key: K, value: SamplerOverrides[K]) {
    const next = { ...overrides };
    if (value == null) {
      delete next[key];
    } else {
      next[key] = value;
    }
    onChange(next);
  }

  return (
    <div className="sampler-panel__inline">
      <div
        className="sampler-panel__fields"
        role="group"
        aria-label={t("samplerPanel.dialogAriaLabel", { defaultValue: "Sampler overrides" })}
      >
        <NumericInput
          label={t("samplerPanel.names.topP", { defaultValue: "Choice pool" })}
          param="top_p"
          hint={t("samplerPanel.hints.topP", { defaultValue: "Nucleus cutoff (lower = focused)" })}
          value={overrides.topP}
          min={0}
          max={1}
          step={0.01}
          defaultLabel={t("samplerPanel.placeholderDefault", { defaultValue: "default" })}
          disabled={disabled}
          onChange={(v) => patch("topP", v)}
        />
        <NumericInput
          label={t("samplerPanel.names.topK", { defaultValue: "Top choices kept" })}
          param="top_k"
          hint={t("samplerPanel.hints.topK", { defaultValue: "Keep N most-likely tokens (0 = disabled)" })}
          value={overrides.topK}
          min={0}
          max={200}
          step={1}
          defaultLabel={t("samplerPanel.placeholderDefault", { defaultValue: "default" })}
          disabled={disabled}
          onChange={(v) => patch("topK", v == null ? null : Math.round(v))}
        />
        <NumericInput
          label={t("samplerPanel.names.minP", { defaultValue: "Minimum likelihood" })}
          param="min_p"
          hint={t("samplerPanel.hints.minP", { defaultValue: "Minimum probability cutoff" })}
          value={overrides.minP}
          min={0}
          max={1}
          step={0.01}
          defaultLabel={t("samplerPanel.placeholderDefault", { defaultValue: "default" })}
          disabled={disabled}
          onChange={(v) => patch("minP", v)}
        />
        <NumericInput
          label={t("samplerPanel.names.repeatPenalty", { defaultValue: "Repetition penalty" })}
          param="repeat_penalty"
          hint={t("samplerPanel.hints.repeatPenalty", { defaultValue: "1.0 = none; >1 = penalise repeats" })}
          value={overrides.repeatPenalty}
          min={0}
          max={2}
          step={0.01}
          defaultLabel={t("samplerPanel.placeholderDefault", { defaultValue: "default" })}
          disabled={disabled}
          onChange={(v) => patch("repeatPenalty", v)}
        />
        <NumericInput
          label={t("samplerPanel.names.seed", { defaultValue: "Seed" })}
          param="seed"
          hint={t("samplerPanel.hints.seed", { defaultValue: "Deterministic decode (any non-negative int)" })}
          value={overrides.seed}
          min={0}
          max={2 ** 31 - 1}
          step={1}
          defaultLabel={t("samplerPanel.placeholderRandom", { defaultValue: "random" })}
          disabled={disabled}
          onChange={(v) => patch("seed", v == null ? null : Math.round(v))}
        />
        <details className="sampler-panel__more" open={rareSet || undefined}>
          <summary>{t("samplerPanel.more", { defaultValue: "More: variety, anti-repetition, adaptive sampling, JSON schema" })}</summary>
        <NumericInput
          label={t("samplerPanel.names.xtcProbability", { defaultValue: "Variety chance (XTC)" })}
          param="xtc_probability"
          hint={t("samplerPanel.hints.xtcProbability", { defaultValue: "XTC: chance to drop top tokens for variety (0 = off)" })}
          value={overrides.xtcProbability}
          min={0}
          max={1}
          step={0.05}
          defaultLabel={t("samplerPanel.placeholderOff", { defaultValue: "off" })}
          disabled={disabled}
          onChange={(v) => patch("xtcProbability", v)}
        />
        <NumericInput
          label={t("samplerPanel.names.xtcThreshold", { defaultValue: "Variety threshold (XTC)" })}
          param="xtc_threshold"
          hint={t("samplerPanel.hints.xtcThreshold", { defaultValue: "XTC: only fires when the top token prob is at least this" })}
          value={overrides.xtcThreshold}
          min={0}
          max={1}
          step={0.01}
          defaultLabel="0.1"
          disabled={disabled}
          onChange={(v) => patch("xtcThreshold", v)}
        />
        <NumericInput
          label={t("samplerPanel.names.dryMultiplier", { defaultValue: "Anti-repetition (DRY)" })}
          param="dry_multiplier"
          hint={t("samplerPanel.hints.dryMultiplier", { defaultValue: "DRY anti-repetition strength (0 = off; llama.cpp only)" })}
          value={overrides.dryMultiplier}
          min={0}
          max={4}
          step={0.1}
          defaultLabel={t("samplerPanel.placeholderOff", { defaultValue: "off" })}
          disabled={disabled}
          onChange={(v) => patch("dryMultiplier", v)}
        />
        <div className="sampler-row sampler-row--mirostat">
          <div className="sampler-row__label">
            <strong>{t("samplerPanel.names.mirostat", { defaultValue: "Adaptive sampling" })} <code className="sampler-row__param">mirostat</code></strong>
            <small>{t("samplerPanel.mirostatHint", { defaultValue: "Adaptive sampling target entropy" })}</small>
          </div>
          <div className="sampler-row__input">
            <select
              aria-label={t("samplerPanel.names.mirostat", { defaultValue: "Adaptive sampling" })}
              className="text-input sampler-row__select"
              value={overrides.mirostatMode ?? ""}
              disabled={disabled}
              onChange={(event) => {
                const raw = event.target.value;
                if (raw === "") {
                  patch("mirostatMode", null);
                  return;
                }
                const mode = parseInt(raw, 10);
                if (mode === 0 || mode === 1 || mode === 2) {
                  patch("mirostatMode", mode);
                }
              }}
            >
              <option value="">{t("samplerPanel.placeholderDefault", { defaultValue: "default" })}</option>
              <option value="0">{t("samplerPanel.placeholderOff", { defaultValue: "off" })}</option>
              <option value="1">v1</option>
              <option value="2">v2</option>
            </select>
          </div>
        </div>
        {overrides.mirostatMode === 1 || overrides.mirostatMode === 2 ? (
          <>
            <NumericInput
              label={t("samplerPanel.names.mirostatTau", { defaultValue: "Target surprise" })}
          param="mirostat_tau"
              hint={t("samplerPanel.hints.mirostatTau", { defaultValue: "Target entropy" })}
              value={overrides.mirostatTau}
              min={0}
              max={10}
              step={0.1}
              defaultLabel="5.0"
              disabled={disabled}
              onChange={(v) => patch("mirostatTau", v)}
            />
            <NumericInput
              label={t("samplerPanel.names.mirostatEta", { defaultValue: "Adjust speed" })}
          param="mirostat_eta"
              hint={t("samplerPanel.hints.mirostatEta", { defaultValue: "Learning rate" })}
              value={overrides.mirostatEta}
              min={0}
              max={1}
              step={0.01}
              defaultLabel="0.1"
              disabled={disabled}
              onChange={(v) => patch("mirostatEta", v)}
            />
          </>
        ) : null}
        <div className="sampler-row sampler-row--schema">
          <div className="sampler-row__label">
            <strong>{t("samplerPanel.jsonSchema", { defaultValue: "JSON schema" })}</strong>
            <small>{t("samplerPanel.jsonSchemaHint", { defaultValue: "Constrained output (llama.cpp only)" })}</small>
          </div>
          <textarea
            className="text-input sampler-row__schema"
            rows={4}
            value={schemaText}
            placeholder={'{\n  "type": "object",\n  "properties": {...}\n}'}
            disabled={disabled}
            spellCheck={false}
            onChange={(event) => {
              const raw = event.target.value;
              patch("jsonSchemaText", raw === "" ? null : raw);
            }}
          />
          {schemaError ? (
            <small className="sampler-row__error">{schemaError}</small>
          ) : schemaText.trim() ? (
            <small className="sampler-row__ok">{t("samplerPanel.schemaOk", { defaultValue: "Schema parsed; will constrain next response." })}</small>
          ) : null}
        </div>
        </details>
        <p className="sampler-panel__hint">
          {t("samplerPanel.panelHint", {
            defaultValue: "Per-thread overrides. llama.cpp applies all; mlx-lm uses what it supports (top_p / top_k / min_p) and ignores the rest. Empty field = use the backend default.",
          })}
        </p>
      </div>
    </div>
  );
}
