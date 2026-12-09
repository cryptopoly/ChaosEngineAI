/**
 * The launch settings' Fit in memory, Fused attention and Vision switches, each with its "i" panel. Only llama.cpp
 * acts on Fit in memory and Vision (shown only for a GGUF with a vision projector beside it); Fused attention
 * reaches llama.cpp and an MLX cache strategy other than Native.
 */
import { useTranslation } from "react-i18next";
import type { LaunchPreferences } from "../types";

interface LaunchMemorySwitchesProps {
  settings: LaunchPreferences;
  onChange: <K extends keyof LaunchPreferences>(key: K, value: LaunchPreferences[K]) => void;
  isGgufBackend: boolean;
  /** The selected GGUF has a vision projector (mmproj) beside it. */
  visionProjector?: boolean;
  expandedInfo: string | null;
  onExpandedInfoChange: (id: string | null) => void;
}

export function LaunchMemorySwitches({ settings, onChange, isGgufBackend, visionProjector, expandedInfo, onExpandedInfoChange: setExpandedInfo }: LaunchMemorySwitchesProps) {
  const { t } = useTranslation("runtime");
  return (
    <>
        {/* Only llama.cpp acts on these two. MLX and vLLM record Fit in memory
            without using it, and Fused attention only reaches an MLX cache
            strategy that is not Native, so showing them elsewhere offered
            switches that did nothing. */}
        {isGgufBackend ? (<>
        <div className="check-row">
          <label className="check-row" style={{ margin: 0 }}>
            <input
              type="checkbox"
              checked={settings.fitModelInMemory}
              onChange={(event) => onChange("fitModelInMemory", event.target.checked)}
            />
            <span>{t("controls.fitInMemory", { defaultValue: "Fit in memory" })}</span>
          </label>
          <button
            type="button"
            className="cache-strategy-info-btn"
            onClick={() => setExpandedInfo(expandedInfo === "fit-memory" ? null : "fit-memory")}
            title={t("fitInMemory.aboutTitle", { defaultValue: "About fit in memory" })}
          >
            i
          </button>
        </div>
        {expandedInfo === "fit-memory" ? (
          <div className="cache-strategy-info-panel" style={{ marginTop: 4 }}>
            <p>
              {t("fitInMemory.body", {
                defaultValue:
                  "Fit in memory asks ChaosEngineAI to choose a runtime/cache profile that keeps the model and KV cache within available memory. Disable it only when you want to force a larger or more aggressive profile and accept possible swapping or load failure.",
              })}
            </p>
          </div>
        ) : null}
        </>) : null}
        {isGgufBackend || settings.cacheStrategy !== "native" ? (<>
        <div className="check-row">
          <label className="check-row" style={{ margin: 0 }}>
            <input
              type="checkbox"
              checked={settings.fusedAttention}
              onChange={(event) => onChange("fusedAttention", event.target.checked)}
            />
            <span>{t("fusedAttention.label", { defaultValue: "Fused attention" })}</span>
          </label>
          <button
            type="button"
            className="cache-strategy-info-btn"
            onClick={() => setExpandedInfo(expandedInfo === "fused-attention" ? null : "fused-attention")}
            title={t("fusedAttention.aboutTitle", { defaultValue: "About fused attention" })}
          >
            i
          </button>
        </div>
        {expandedInfo === "fused-attention" ? (
          <div className="cache-strategy-info-panel" style={{ marginTop: 4 }}>
            <p>
              {t("fusedAttention.body", {
                defaultValue:
                  "Fused attention uses optimized attention kernels when the selected backend supports them. It can improve throughput and reduce overhead, but some model/backend combinations may prefer the standard attention path for compatibility.",
              })}
            </p>
          </div>
        ) : null}
        </>) : null}
        {isGgufBackend && visionProjector ? (<>
        <div className="check-row">
          <label className="check-row" style={{ margin: 0 }}>
            <input
              type="checkbox"
              checked={settings.vision ?? false}
              onChange={(event) => onChange("vision", event.target.checked)}
            />
            <span>{t("vision.label", { defaultValue: "Vision (image input)" })}</span>
          </label>
          <button
            type="button"
            className="cache-strategy-info-btn"
            onClick={() => setExpandedInfo(expandedInfo === "vision" ? null : "vision")}
            title={t("vision.aboutTitle", { defaultValue: "About vision" })}
          >
            i
          </button>
        </div>
        {expandedInfo === "vision" ? (
          <div className="cache-strategy-info-panel" style={{ marginTop: 4 }}>
            <p>
              {t("vision.body", {
                defaultValue:
                  "Loads the model's vision projector so it can read images you attach. Leave it off for text chats: the projector takes GPU memory, so more of a large model may run on the CPU, and replies were 10 to 30 % slower with it loaded.",
              })}
            </p>
          </div>
        ) : null}
        </>) : null}
    </>
  );
}
