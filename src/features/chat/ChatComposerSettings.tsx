import { useTranslation } from "react-i18next";
import { Disclosure } from "../../components/Disclosure";
import { KvStrategyChip } from "../../components/KvStrategyChip";
import { cacheLabel } from "../../components/launchSettingsSummary";
import { SamplerPanel, samplerOverrideCount } from "../../components/SamplerPanel";
import { TemperatureChip } from "../../components/TemperatureChip";
import type { SamplerOverrides, SystemStats } from "../../types";
import { ChatSkillsSwitch } from "./ChatSkillsSwitch";
import { useComposerPopover } from "./composerPopover";
import type { KvStrategyOverride } from "./kvStrategyOverride";
import { useChatSkillsEnabled, useEnabledSkillSummary } from "./skillsChat";

/**
 * D0177: the composer's one Settings button. Its popover holds what used to sit under the message box as separate
 * chips: the Tools and Skills switches and Prompts (their own buttons and panels, unchanged),
 * and Temperature, Samplers and KV cache as closed groups with a summary, a changed mark and Reset. The button
 * says how many values differ from the default.
 */
export interface ChatComposerSettingsProps {
  sessionId: string | null | undefined;
  /** This thread's turn is running: the per-thread values cannot change now. */
  disabled: boolean;
  /** The loaded model takes tools (or its capabilities are unknown). */
  showTools: boolean;
  enableTools: boolean;
  onToggleTools: (enabled: boolean) => void;
  defaultTemperature: number;
  temperatureOverride: number | null;
  onTemperatureOverrideChange: (value: number | null) => void;
  samplerOverrides: SamplerOverrides;
  onSamplerOverridesChange: (overrides: SamplerOverrides) => void;
  kvStrategyOverride: KvStrategyOverride | null;
  onKvStrategyOverrideChange: (override: KvStrategyOverride | null) => void;
  defaultCacheStrategy: string;
  defaultCacheBits: number;
  availableCacheStrategies: SystemStats["availableCacheStrategies"];
  loadedModelEngine?: string | null;
  /** Starts open (unit tests render it once, without a click). */
  defaultOpen?: boolean;
}

/** How many of the values in the Settings popover differ from the default: the number on the button. */
export function chatSettingsChanged(values: {
  enableTools: boolean;
  skillsOn: boolean;
  temperatureOverride: number | null;
  samplerOverrides: SamplerOverrides;
  kvStrategyOverride: KvStrategyOverride | null;
}): number {
  return (
    Number(values.enableTools)
    + Number(values.skillsOn)
    + Number(values.temperatureOverride != null)
    + samplerOverrideCount(values.samplerOverrides)
    + Number(values.kvStrategyOverride != null)
  );
}

export function ChatComposerSettings({
  sessionId,
  disabled,
  showTools,
  enableTools,
  onToggleTools,
  defaultTemperature,
  temperatureOverride,
  onTemperatureOverrideChange,
  samplerOverrides,
  onSamplerOverridesChange,
  kvStrategyOverride,
  onKvStrategyOverrideChange,
  defaultCacheStrategy,
  defaultCacheBits,
  availableCacheStrategies,
  loadedModelEngine,
  defaultOpen = false,
}: ChatComposerSettingsProps) {
  const { t } = useTranslation("chat");
  const popover = useComposerPopover(defaultOpen);
  const skillsSwitch = useChatSkillsEnabled(sessionId);
  const skillCount = useEnabledSkillSummary().count;
  const skillsOn = skillsSwitch && skillCount > 0 && showTools;
  const samplerCount = samplerOverrideCount(samplerOverrides);
  const changed = chatSettingsChanged({
    enableTools: enableTools && showTools,
    skillsOn,
    temperatureOverride,
    samplerOverrides,
    kvStrategyOverride,
  });
  const title = t("composer.settings.title", { defaultValue: "Settings" });
  return (
    <div className="chat-settings" ref={popover.wrapRef}>
      <button
        ref={popover.buttonRef}
        type="button"
        className={`secondary-button chat-settings__button${changed > 0 ? " chat-settings__button--changed" : ""}`}
        aria-haspopup="dialog"
        aria-expanded={popover.open}
        title={t("composer.settings.tooltip", {
          defaultValue: "Temperature, samplers, KV cache, tools and prompts",
        })}
        onClick={() => popover.setOpen((value) => !value)}
      >
        {title}
        {changed > 0 ? (
          <span className="chat-settings__changed">
            {t("composer.settings.changed", { count: changed, defaultValue: "{count, plural, one {# changed} other {# changed}}" })}
          </span>
        ) : null}
      </button>
      {popover.open ? (
        <div
          ref={popover.panelRef}
          className="composer-popover chat-settings__popover"
          style={popover.panelStyle}
          role="dialog"
          aria-label={t("composer.settings.dialogLabel", { defaultValue: "Chat settings" })}
        >
          <div className="chat-settings__switches">
            {showTools ? (
              <button
                className={`secondary-button chat-switch${enableTools ? " chat-switch--on" : ""}`}
                type="button"
                role="switch"
                aria-checked={enableTools}
                onClick={() => onToggleTools(!enableTools)}
                title={
                  enableTools
                    ? t("tools.enabledTooltip", {
                        defaultValue: "Tools enabled (web search, code, calculator, file reader)",
                      })
                    : t("tools.enableTooltip", { defaultValue: "Enable agent tools" })
                }
              >
                <span className="chat-switch__track" aria-hidden="true"><span className="chat-switch__knob" /></span>
                {t("tools.toggleLabel", { defaultValue: "Tools" })}
              </button>
            ) : null}
            {showTools ? <ChatSkillsSwitch sessionId={sessionId} /> : null}
          </div>
          <div className="chat-settings__sections">
            <Disclosure
              id="chat-temperature"
              title={t("composer.settings.temperature", { defaultValue: "Temperature" })}
              summary={(temperatureOverride ?? defaultTemperature).toFixed(2)}
              changed={temperatureOverride != null ? 1 : 0}
              onReset={() => onTemperatureOverrideChange(null)}
              resetLabel={t("composer.settings.resetTemperature", { defaultValue: "Reset temperature to the launch setting" })}
            >
              <TemperatureChip
                defaultValue={defaultTemperature}
                override={temperatureOverride}
                onChange={onTemperatureOverrideChange}
                disabled={disabled}
              />
            </Disclosure>
            <Disclosure
              id="chat-samplers"
              title={t("samplerPanel.label", { defaultValue: "Samplers" })}
              summary={samplerCount > 0 ? undefined : t("composer.settings.samplerDefaults", { defaultValue: "Backend defaults" })}
              changed={samplerCount}
              onReset={() => onSamplerOverridesChange({})}
              resetLabel={t("samplerPanel.resetAllTooltip", { defaultValue: "Reset all to backend defaults" })}
            >
              <SamplerPanel overrides={samplerOverrides} onChange={onSamplerOverridesChange} disabled={disabled} />
            </Disclosure>
            <Disclosure
              id="chat-kv"
              title={t("composer.settings.kvCache", { defaultValue: "KV cache" })}
              // CHAT-17: spelled as in Select Model's launch settings ("Native f16").
              summary={cacheLabel({
                cacheStrategy: kvStrategyOverride?.strategy ?? defaultCacheStrategy,
                cacheBits: kvStrategyOverride?.bits ?? defaultCacheBits,
              }, availableCacheStrategies)}
              changed={kvStrategyOverride != null ? 1 : 0}
              onReset={() => onKvStrategyOverrideChange(null)}
              resetLabel={t("kvChip.revertTooltip", { defaultValue: "Revert to session default" })}
            >
              <KvStrategyChip
                override={kvStrategyOverride}
                defaultStrategy={defaultCacheStrategy}
                defaultBits={defaultCacheBits}
                availableStrategies={availableCacheStrategies}
                engine={loadedModelEngine}
                onChange={onKvStrategyOverrideChange}
                disabled={disabled}
              />
            </Disclosure>
          </div>
        </div>
      ) : null}
    </div>
  );
}
