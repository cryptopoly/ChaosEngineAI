import { useTranslation } from "react-i18next";
import type { ChatThinkingMode } from "../../types";
import type { ReasoningEffortLevel } from "./ChatComposer";

/** The composer's thinking level: Off, Low, Med, High. Extracted from ChatComposer.tsx unchanged. */
export interface ChatComposerThinkingProps {
  thinkingMode: ChatThinkingMode;
  reasoningEffort: ReasoningEffortLevel;
  /** This thread's turn is running. */
  disabled: boolean;
  handleEffortOff: () => void;
  handleEffortChange: (level: ReasoningEffortLevel) => void;
}

export function ChatComposerThinking({ thinkingMode, reasoningEffort, disabled, handleEffortOff, handleEffortChange }: ChatComposerThinkingProps) {
  const { t } = useTranslation("chat");
  return (
    <div
      className="composer-mode-control"
      title={t("thinkingMode.tooltip", {
        defaultValue:
          "Choose how much reasoning the model performs before answering. Off = direct answers; Low / Medium / High = increasing reasoning depth for capable models.",
      })}
    >
      <span className="composer-mode-label">
        {t("thinkingMode.label", { defaultValue: "Thinking" })}
      </span>
      <div
        className="thread-mode-toggle composer-thinking-toggle"
        role="group"
        aria-label={t("thinkingMode.label", { defaultValue: "Thinking mode" })}
      >
        <button
          type="button"
          className={`thread-mode-button${thinkingMode === "off" ? " thread-mode-button--active" : ""}`}
          disabled={disabled}
          onClick={handleEffortOff}
          title={t("thinkingMode.offTooltip", { defaultValue: "No reasoning — model answers directly" })}
        >
          {t("thinkingMode.off", { defaultValue: "Off" })}
        </button>
        <button
          type="button"
          className={`thread-mode-button${thinkingMode === "auto" && reasoningEffort === "low" ? " thread-mode-button--active" : ""}`}
          disabled={disabled}
          onClick={() => handleEffortChange("low")}
          title={t("thinkingMode.lowTooltip", { defaultValue: "Brief reasoning" })}
        >
          {t("thinkingMode.low", { defaultValue: "Low" })}
        </button>
        <button
          type="button"
          className={`thread-mode-button${thinkingMode === "auto" && reasoningEffort === "medium" ? " thread-mode-button--active" : ""}`}
          disabled={disabled}
          onClick={() => handleEffortChange("medium")}
          title={t("thinkingMode.mediumTooltip", { defaultValue: "Default reasoning depth" })}
        >
          {t("thinkingMode.medium", { defaultValue: "Med" })}
        </button>
        <button
          type="button"
          className={`thread-mode-button${thinkingMode === "auto" && reasoningEffort === "high" ? " thread-mode-button--active" : ""}`}
          disabled={disabled}
          onClick={() => handleEffortChange("high")}
          title={t("thinkingMode.highTooltip", { defaultValue: "Extended reasoning" })}
        >
          {t("thinkingMode.high", { defaultValue: "High" })}
        </button>
      </div>
    </div>
  );
}
