import { useRef, useState, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { useTranslation } from "react-i18next";
import { Disclosure } from "../../components/Disclosure";
import { KvStrategyChip, kvStrategyLabel } from "../../components/KvStrategyChip";
import { SamplerPanel, samplerOverrideCount } from "../../components/SamplerPanel";
import { TemperatureChip } from "../../components/TemperatureChip";
import type { SamplerOverrides, SystemStats } from "../../types";
import { ChatSkillsSwitch } from "./ChatSkillsSwitch";
import { useBrowserLayoutEffect, useComposerPopover } from "./composerPopover";
import type { KvStrategyOverride } from "./kvStrategyOverride";
import { useChatSkillsEnabled, useEnabledSkillSummary } from "./skillsChat";

/**
 * D0177: the composer's one Settings button. Its popover holds what used to sit under the message box as separate
 * chips: the Tools, Studio and Skills switches, Keep going and Prompts (their own buttons and panels, unchanged),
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
  studioTools: boolean;
  onToggleStudioTools?: (enabled: boolean) => void;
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
  /** D-87: the Prompts button and its panel. */
  promptsControl?: ReactNode;
  /** A system prompt from the Prompts panel is in use. */
  systemPromptActive?: boolean;
  /** Where ChatKeepGoing puts its button and start panel while the popover is open (it stays mounted outside). */
  keepGoingSlotRef?: (element: HTMLElement | null) => void;
  /** Starts open (unit tests render it once, without a click). */
  defaultOpen?: boolean;
}

/** How many of the values in the Settings popover differ from the default: the number on the button. */
export function chatSettingsChanged(values: {
  enableTools: boolean;
  studioTools: boolean;
  skillsOn: boolean;
  temperatureOverride: number | null;
  samplerOverrides: SamplerOverrides;
  kvStrategyOverride: KvStrategyOverride | null;
  systemPromptActive: boolean;
}): number {
  return (
    Number(values.enableTools)
    + Number(values.studioTools)
    + Number(values.skillsOn)
    + Number(values.temperatureOverride != null)
    + samplerOverrideCount(values.samplerOverrides)
    + Number(values.kvStrategyOverride != null)
    + Number(values.systemPromptActive)
  );
}

export function ChatComposerSettings({
  sessionId,
  disabled,
  showTools,
  enableTools,
  onToggleTools,
  studioTools,
  onToggleStudioTools,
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
  promptsControl,
  systemPromptActive = false,
  keepGoingSlotRef,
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
    studioTools: studioTools && showTools && Boolean(onToggleStudioTools),
    skillsOn,
    temperatureOverride,
    samplerOverrides,
    kvStrategyOverride,
    systemPromptActive,
  });
  const title = t("composer.settings.title", { defaultValue: "Settings" });
  // The Prompts panel stays mounted while Settings is closed, so its search text and the template it had open are
  // still there the next time, as when its button sat in the row: it is rendered into an element of its own, and
  // that element is put into the popover while the popover is open.
  const [promptsHost] = useState<HTMLElement | null>(() => {
    if (typeof document === "undefined") return null;
    const host = document.createElement("span");
    host.className = "chat-settings__slot";
    return host;
  });
  const promptsSlot = useRef<HTMLSpanElement>(null);
  useBrowserLayoutEffect(() => {
    if (!promptsHost) return;
    if (popover.open && promptsSlot.current) promptsSlot.current.appendChild(promptsHost);
    else promptsHost.remove();
  }, [popover.open, promptsHost]);

  return (
    <div className="chat-settings" ref={popover.wrapRef}>
      <button
        ref={popover.buttonRef}
        type="button"
        className={`secondary-button chat-settings__button${changed > 0 ? " chat-settings__button--changed" : ""}`}
        aria-haspopup="dialog"
        aria-expanded={popover.open}
        title={t("composer.settings.tooltip", {
          defaultValue: "Temperature, samplers, KV cache, tools, Studio, Keep going and prompts",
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
                className={`secondary-button${enableTools ? " active-toggle" : ""}`}
                type="button"
                onClick={() => onToggleTools(!enableTools)}
                title={
                  enableTools
                    ? t("tools.enabledTooltip", {
                        defaultValue: "Tools enabled (web search, code, calculator, file reader)",
                      })
                    : t("tools.enableTooltip", { defaultValue: "Enable agent tools" })
                }
                style={{
                  background: enableTools ? "#1e3a5f" : undefined,
                  borderColor: enableTools ? "#3b82f6" : undefined,
                  color: enableTools ? "#8fb4ff" : undefined,
                  fontSize: 12,
                  padding: "4px 10px",
                }}
              >
                {enableTools
                  ? t("tools.toggleOn", { defaultValue: "Tools ON" })
                  : t("tools.toggleLabel", { defaultValue: "Tools" })}
              </button>
            ) : null}
            {showTools && onToggleStudioTools ? (
              <button
                className={`secondary-button composer-studio-toggle${studioTools ? " active-toggle" : ""}`}
                type="button"
                role="switch"
                aria-checked={studioTools}
                onClick={() => onToggleStudioTools(!studioTools)}
                title={
                  studioTools
                    ? t("studioChat.switch.onTooltip", {
                        defaultValue: "Studio tools on: the model can plan images, video, speech and music. Nothing renders until you approve the plan.",
                      })
                    : t("studioChat.switch.offTooltip", {
                        defaultValue: "Offer the studio tools (images, video, speech, music, Storyboard) to this model",
                      })
                }
              >
                {studioTools
                  ? t("studioChat.switch.on", { defaultValue: "Studio ON" })
                  : t("studioChat.switch.label", { defaultValue: "Studio" })}
              </button>
            ) : null}
            {showTools ? <ChatSkillsSwitch sessionId={sessionId} /> : null}
            <span className="chat-settings__slot" ref={keepGoingSlotRef} />
            {promptsHost ? <span className="chat-settings__slot" ref={promptsSlot} /> : promptsControl}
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
                inline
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
              <SamplerPanel inline overrides={samplerOverrides} onChange={onSamplerOverridesChange} disabled={disabled} />
            </Disclosure>
            <Disclosure
              id="chat-kv"
              title={t("composer.settings.kvCache", { defaultValue: "KV cache" })}
              summary={kvStrategyLabel(kvStrategyOverride?.strategy ?? defaultCacheStrategy, kvStrategyOverride?.bits ?? defaultCacheBits)}
              changed={kvStrategyOverride != null ? 1 : 0}
              onReset={() => onKvStrategyOverrideChange(null)}
              resetLabel={t("kvChip.revertTooltip", { defaultValue: "Revert to session default" })}
            >
              <KvStrategyChip
                inline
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
      {promptsHost && promptsControl ? createPortal(promptsControl, promptsHost) : null}
    </div>
  );
}
