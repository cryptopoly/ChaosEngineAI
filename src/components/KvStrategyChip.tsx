import { useMemo } from "react";
import { useTranslation } from "react-i18next";
import type { SystemStats } from "../types";
import type { KvStrategyOverride } from "../features/chat/kvStrategyOverride";
import { filterTextStrategies } from "./kvStrategyFilter";
import { isMemorySaverStrategy } from "./runtimeSupport";

/**
 * Phase 3.2: per-turn KV strategy for the composer, as the KV cache
 * group inside the composer's Settings (D0177).
 *
 * Lets the user change cache strategy (TurboQuant / Native f16, etc.)
 * and bit width without touching launch settings. The group's summary
 * shows the *effective* strategy (the override or the session default)
 * and its Reset clears the override.
 *
 * The backend reloads the runtime transparently when the requested
 * cacheStrategy / cacheBits don't match the currently-loaded profile.
 * Strategies marked `available: false` are still rendered (greyed)
 * with a tooltip explaining the gap so users know the option exists.
 */
export interface KvStrategyChipProps {
  override: KvStrategyOverride | null;
  defaultStrategy: string;
  defaultBits: number;
  availableStrategies: SystemStats["availableCacheStrategies"];
  /**
   * Phase 3.2 hotfix: the loaded model's engine. Used to filter
   * strategies down to ones the substrate can actually run — e.g.
   * MLX runtime can't use llama.cpp-only RotorQuant / ChaosEngine,
   * and TeaCache is diffusion-only. Pass undefined / null when no
   * model is loaded; the chip then shows all text-domain strategies.
   */
  engine?: string | null;
  onChange: (override: KvStrategyOverride | null) => void;
  disabled?: boolean;
}

function formatBits(bits: number): string {
  if (bits <= 0) return "f16";
  return `${bits}-bit`;
}

function formatLabel(strategy: string, bits: number): string {
  return `${strategy} ${formatBits(bits)}`;
}

/** "native f16", "turboquant 3-bit": the label the chip shows. */
export const kvStrategyLabel = formatLabel;

export function KvStrategyChip({
  override,
  defaultStrategy,
  defaultBits,
  availableStrategies,
  engine,
  onChange,
  disabled,
}: KvStrategyChipProps) {
  const { t } = useTranslation("chat");
  const effectiveStrategy = override?.strategy ?? defaultStrategy;
  const effectiveBits = override?.bits ?? defaultBits;

  // Phase 3.2 hotfix: filter strategies to ones the loaded engine
  // can actually run. Drops TeaCache (diffusion-only) and removes
  // engine-incompatible options so picking them doesn't 500.
  const filteredStrategies = useMemo(
    () => filterTextStrategies(availableStrategies, engine),
    [availableStrategies, engine],
  );

  return (
    <div className="kv-chip__inline">
      <div
        className="kv-chip__fields"
        role="group"
        aria-label={t("kvChip.dialogAriaLabel", { defaultValue: "KV cache strategy" })}
      >
        <div className="kv-chip__heading">
          <strong>{t("kvChip.headingTitle", { defaultValue: "KV cache for next turn" })}</strong>
          <small>{t("kvChip.reloadNote", { defaultValue: "Switching reloads the runtime if needed." })}</small>
        </div>
        {filteredStrategies.map((strategy) => {
          const isActive = strategy.id === effectiveStrategy;
          const range = strategy.bitRange?.length ? strategy.bitRange : [0];
          return (
            <div key={strategy.id} className={`kv-chip__strategy${isActive ? " kv-chip__strategy--active" : ""}`}>
              <div className="kv-chip__strategy-row">
                <span className="kv-chip__strategy-name">
                  {strategy.name}
                  {isMemorySaverStrategy(strategy.id) ? (
                    <small
                      className="kv-chip__strategy-role"
                      title={t("kvChip.memorySaverTitle", {
                        defaultValue: "Shrinks the KV cache so long chats fit in less memory. Generation is slower than Native.",
                      })}
                    >
                      {t("kvChip.memorySaver", { defaultValue: "memory saver" })}
                    </small>
                  ) : null}
                  {!strategy.available ? (
                    <small
                      className="kv-chip__strategy-flag"
                      title={strategy.availabilityReason ?? "Strategy not currently installable"}
                    >
                      unavailable
                    </small>
                  ) : null}
                </span>
              </div>
              <div className="kv-chip__strategy-bits">
                {range.map((bits) => {
                  const label = formatBits(bits);
                  const isSelected = isActive && bits === effectiveBits;
                  return (
                    <button
                      key={`${strategy.id}-${bits}`}
                      type="button"
                      className={`kv-chip__bits-button${isSelected ? " kv-chip__bits-button--active" : ""}`}
                      disabled={!strategy.available || disabled}
                      onClick={() => onChange({ strategy: strategy.id, bits })}
                    >
                      {label}
                    </button>
                  );
                })}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
