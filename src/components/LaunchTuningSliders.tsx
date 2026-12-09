/**
 * The launch settings' slider grid: cache bits, llama.cpp's native KV type, experts in system RAM, FP16 layers,
 * context (capped where TensorFold would not start, with the reason), max tokens and temperature.
 */
import { useTranslation } from "react-i18next";
import type { LaunchPreferences, PreviewMetrics } from "../types";
import { NativeKvTypeField } from "./NativeKvTypeField";
import { MoeOffloadField, moeCpuLayersForLoad } from "./MoeOffloadField";
import { SliderField } from "./SliderField";
import { TENSORFOLD_MARGIN_GB, type tensorfoldContextFit } from "./tensorfoldSupport";
import { contextTicksFor, formatContextK, type CacheStrategyOption } from "./runtimeControlsData";

interface LaunchTuningSlidersProps {
  settings: LaunchPreferences;
  onChange: <K extends keyof LaunchPreferences>(key: K, value: LaunchPreferences[K]) => void;
  selectedStrategy: CacheStrategyOption | undefined;
  isGgufBackend: boolean;
  tensorfoldRuns: boolean;
  showMoeOffload: boolean;
  preview: PreviewMetrics;
  selectedModelRef?: string | null;
  fp16LayersSupported: boolean;
  clampedContext: number;
  contextMin: number;
  contextStep: number;
  sliderMaxContext: number;
  tensorfoldCap: number | null;
  tensorfoldFullWindow: ReturnType<typeof tensorfoldContextFit> | null;
  nativeFit: PreviewMetrics["tensorfoldFit"] | null;
  showTemperature: boolean;
}

export function LaunchTuningSliders({
  settings,
  onChange,
  selectedStrategy,
  isGgufBackend,
  tensorfoldRuns,
  showMoeOffload,
  preview,
  selectedModelRef,
  fp16LayersSupported,
  clampedContext,
  contextMin,
  contextStep,
  sliderMaxContext,
  tensorfoldCap,
  tensorfoldFullWindow,
  nativeFit,
  showTemperature,
}: LaunchTuningSlidersProps) {
  const { t } = useTranslation("runtime");
  const aboutTitle = t("sliders.aboutTitle", { defaultValue: "About this setting" });
  const about = (key: string, defaultValue: string) => <p>{t(key, { defaultValue })}</p>;
  return (
    <div className="slider-grid">
      {selectedStrategy?.bitRange != null ? (
        <SliderField
          label={t("controls.cacheType", { defaultValue: "Cache bits" })}
          value={settings.cacheBits}
          min={selectedStrategy.bitRange[0]} max={selectedStrategy.bitRange[selectedStrategy.bitRange.length - 1]} step={1}
          ticks={selectedStrategy.bitRange.map((v) => ({ value: v, label: String(v) }))}
          formatValue={(v) => `${v}-bit`}
          onChange={(v) => onChange("cacheBits", v)}
          infoTitle={aboutTitle}
          info={about(
            "sliders.cacheBitsInfo",
            "How many bits the compressed cache keeps per value. Fewer bits hold a longer context in the same memory; more bits keep the answers closer to the uncompressed model.",
          )}
        />
      ) : null}
      {isGgufBackend && selectedStrategy?.id === "native" && !tensorfoldRuns ? (
        <NativeKvTypeField cacheBits={settings.cacheBits} onChange={(bits) => onChange("cacheBits", bits)} />
      ) : null}
      {showMoeOffload && isGgufBackend && preview.moeOffload && selectedModelRef ? (
        <MoeOffloadField
          offload={preview.moeOffload}
          modelRef={selectedModelRef}
          value={moeCpuLayersForLoad(settings, selectedModelRef)}
          fitEnabled={settings.fitModelInMemory}
          onChange={(layers) => {
            onChange("moeCpuLayers", layers);
            onChange("moeCpuLayersFor", layers === null ? null : selectedModelRef);
          }}
        />
      ) : null}
      {fp16LayersSupported ? (
        <SliderField
          label={t("sliders.fp16Layers", { defaultValue: "FP16 layers" })}
          value={settings.fp16Layers}
          min={0} max={16} step={1}
          ticks={[{ value: 0, label: "0" }, { value: 4, label: "4" }, { value: 8, label: "8" }, { value: 12, label: "12" }, { value: 16, label: "16" }]}
          onChange={(v) => onChange("fp16Layers", v)}
          infoTitle={aboutTitle}
          info={about(
            "sliders.fp16LayersInfo",
            "The first and last layers matter most for quality, so this many layers at each end keep an uncompressed cache. More layers keep the answers closer to the uncompressed model and use more memory.",
          )}
        />
      ) : null}
      <SliderField
        label={t("sliders.context", { defaultValue: "Context" })}
        value={Math.min(clampedContext, sliderMaxContext)}
        min={contextMin} max={sliderMaxContext} step={contextStep}
        ticks={contextTicksFor(sliderMaxContext)}
        formatValue={(v) => v >= 1_000_000 ? `${(v / 1_048_576).toFixed(1)}M` : v >= 1024 ? `${(v / 1024).toFixed(0)}K` : String(v)}
        onChange={(v) => onChange("contextTokens", Math.min(v, sliderMaxContext))}
        infoTitle={aboutTitle}
        info={about(
          "sliders.contextInfo",
          "How many tokens of the chat the model can see at once: your messages, its replies and any attached files. A longer window needs more memory for the cache and reads long prompts more slowly.",
        )}
      />
      {tensorfoldCap != null && (tensorfoldFullWindow || nativeFit) ? (
        <p className="perf-preview__advice" role="note">
          {tensorfoldFullWindow
            ? t("tensorfold.contextCapped", {
                limitGb: tensorfoldFullWindow.limitGb.toFixed(1),
                weightsGb: tensorfoldFullWindow.weightsGb.toFixed(1),
                marginGb: TENSORFOLD_MARGIN_GB,
                budgetGb: Math.max(0, tensorfoldFullWindow.budgetGb).toFixed(0),
                needGb: tensorfoldFullWindow.needGb.toFixed(0),
                maxContext: formatContextK(tensorfoldCap),
                defaultValue:
                  "TensorFold keeps its own caches. This Mac's GPU limit is {limitGb} GB; the {weightsGb} GB model and a {marginGb} GB margin leave {budgetGb} GB, and the full window would need {needGb} GB. The window is capped at {maxContext} so TensorFold starts.",
              })
            : t("tensorfold.contextCappedVram", {
                needGb: (nativeFit?.needGb ?? 0).toFixed(0),
                freeGb: (nativeFit?.freeGb ?? 0).toFixed(0),
                maxContext: formatContextK(tensorfoldCap),
                defaultValue:
                  "TensorFold needs about {needGb} GB of GPU memory at the full window and the card has {freeGb} GB free. The window is capped at {maxContext} so TensorFold starts.",
              })}
        </p>
      ) : null}
      <SliderField
        label={t("sliders.maxTokens", { defaultValue: "Max tokens" })}
        value={settings.maxTokens}
        min={256} max={32768} step={256}
        ticks={[
          { value: 256, label: "256" },
          { value: 2048, label: "2K", minor: true },
          { value: 4096, label: "4K" },
          { value: 8192, label: "8K" },
          { value: 16384, label: "16K" },
          { value: 32768, label: "32K" },
        ]}
        formatValue={(v) => v >= 1024 ? `${(v / 1024).toFixed(0)}K` : String(v)}
        onChange={(v) => onChange("maxTokens", v)}
        infoTitle={aboutTitle}
        info={about(
          "sliders.maxTokensInfo",
          "The longest reply the model may write before it is stopped. Thinking models count their reasoning too, so give them more room. The reply has to fit in the context window.",
        )}
      />
      {showTemperature ? (
        <SliderField
          label={t("sliders.temperature", { defaultValue: "Temperature" })}
          value={settings.temperature}
          min={0} max={2} step={0.1}
          ticks={[{ value: 0, label: "0" }, { value: 0.5, label: "0.5" }, { value: 1, label: "1.0" }, { value: 1.5, label: "1.5" }, { value: 2, label: "2.0" }]}
          formatValue={(v) => v.toFixed(1)}
          onChange={(v) => onChange("temperature", v)}
          infoTitle={aboutTitle}
          info={about(
            "sliders.temperatureInfo",
            "How freely the model picks its next word. Low values give focused, repeatable answers for code and facts; higher values give more varied writing and, past about 1.2, more mistakes.",
          )}
        />
      ) : null}
    </div>
  );
}
