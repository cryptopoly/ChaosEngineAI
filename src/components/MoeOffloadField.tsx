import { useTranslation } from "react-i18next";
import type { MoeOffloadPreview } from "../types/observability";
import { SliderField } from "./SliderField";

// FU-550: a mixture-of-experts GGUF on a discrete NVIDIA card can keep the experts of its first N layers in system
// RAM (llama.cpp --n-cpu-moe). The slider runs from Automatic (-1) through 0 (every expert on the GPU) to every
// layer. The value applies only to the model it was set for (``moeCpuLayersFor``); the load sends nothing for
// another model, so a count chosen for one model never reaches a different one.
const AUTO = -1;

export function moeCpuLayersForLoad(
  settings: { moeCpuLayers?: number | null; moeCpuLayersFor?: string | null },
  modelRef: string,
): number | null {
  if (settings.moeCpuLayers === null || settings.moeCpuLayers === undefined) return null;
  return settings.moeCpuLayersFor === modelRef ? settings.moeCpuLayers : null;
}

/** GPU and system-RAM GB of the launch with ``layers`` blocks' experts in RAM; null is Automatic, the count the
 * engine picks to fit the card's free memory now. */
export function moeSplitFor(offload: MoeOffloadPreview, layers: number | null): { gpuGb: number; ramGb: number } {
  const byLayer = offload.expertGbByLayer;
  if (layers === null || !byLayer || offload.allGpuGb == null || offload.hostGb == null) {
    return { gpuGb: offload.gpuGb, ramGb: offload.ramGb };
  }
  const moved = byLayer.slice(0, Math.max(0, layers)).reduce((sum, size) => sum + size, 0);
  return { gpuGb: offload.allGpuGb - moved, ramGb: offload.hostGb + moved };
}

/** What a launch holds on a discrete NVIDIA card and in system RAM: the expert split for a mixture of experts, the
 * backend's card figure for any other GGUF; null off a card or when the file cannot be read. */
export function cardSplitFor(
  preview: { memory?: { kind: string } | null; moeOffload?: MoeOffloadPreview | null; cardNeed?: { gpuGb: number; hostGb: number } | null },
  layers: number | null,
): { gpuGb: number; ramGb: number } | null {
  if (preview.memory?.kind !== "vram") return null;
  if (preview.moeOffload) return moeSplitFor(preview.moeOffload, layers);
  return preview.cardNeed ? { gpuGb: preview.cardNeed.gpuGb, ramGb: preview.cardNeed.hostGb } : null;
}

export function MoeOffloadField(props: {
  offload: MoeOffloadPreview;
  modelRef: string;
  value: number | null;
  onChange: (layers: number | null) => void;
  /** Fit in memory (default on): llama.cpp then moves experts a picked count leaves over, so the label says so. */
  fitEnabled?: boolean;
}) {
  const { t } = useTranslation("runtime");
  const { offload } = props;
  const fitEnabled = props.fitEnabled ?? true;
  const total = offload.blocks;
  const current = props.value === null ? AUTO : Math.min(props.value, total);
  const half = Math.round(total / 2);
  // Automatic finds no count when even every expert in system RAM leaves too much on the card; the split it then
  // reported was the all-on-the-GPU one, which read as a plan ("39.4 GB on the GPU") beside "too big for the card".
  const noFit = offload.autoCpuLayers === null && offload.freeGpuGb !== null && offload.gpuGb > offload.freeGpuGb;
  const autoNow = noFit
    ? t("moeOffload.autoNoFit", {
        defaultValue:
          "Automatic now: this does not fit the card even with every expert in system RAM. Lower the context or pick a smaller quantisation.",
      })
    : t("moeOffload.autoNow", {
        gpu: offload.gpuGb.toFixed(1),
        ram: offload.ramGb.toFixed(1),
        defaultValue: "Automatic now: about {gpu} GB on the GPU, {ram} GB in system RAM.",
      });
  const label = (value: number): string => {
    if (value === AUTO) {
      return offload.autoCpuLayers
        ? t("moeOffload.autoWithCount", { count: offload.autoCpuLayers, total, defaultValue: "Automatic (about {count} of {total} layers)" })
        : t("moeOffload.auto", { defaultValue: "Automatic" });
    }
    // A picked count that leaves more on the card than it has free: with Fit in memory on, llama.cpp moves more
    // experts when it loads ("None, all on the GPU" still loaded Qwen4 with 2 of 40 in RAM); with it off the load
    // tries to put it all on the card and may fail. Say so instead of promising the count.
    const needed = offload.autoCpuLayers;
    if (needed != null && needed > value) {
      if (fitEnabled) {
        return value === 0
          ? t("moeOffload.noneMoved", { count: needed, total, defaultValue: "None asked: llama.cpp will move about {count} of {total}" })
          : t("moeOffload.layersMoved", { asked: value, count: needed, total, defaultValue: "{asked} asked: llama.cpp will move about {count} of {total}" });
      }
      return value === 0
        ? t("moeOffload.noneMayFail", { defaultValue: "None, all on the GPU (may not fit now)" })
        : t("moeOffload.layersMayFail", { count: value, total, defaultValue: "{count} of {total} layers (may not fit now)" });
    }
    if (value === 0) return t("moeOffload.none", { defaultValue: "None, all on the GPU" });
    return t("moeOffload.layers", { count: value, total, defaultValue: "{count} of {total} layers" });
  };
  return (
    <div className="moe-offload-field">
      <SliderField
        label={t("moeOffload.label", { defaultValue: "Experts in system RAM" })}
        value={current}
        min={AUTO}
        max={total}
        step={1}
        ticks={[
          { value: AUTO, label: t("moeOffload.autoShort", { defaultValue: "Auto" }) },
          { value: 0, label: "0", minor: true },
          { value: half, label: String(half) },
          { value: total, label: String(total) },
        ]}
        formatValue={label}
        onChange={(value) => props.onChange(value === AUTO ? null : value)}
        infoTitle={t("moeOffload.aboutTitle", { defaultValue: "About experts in system RAM" })}
        info={
          <>
            <p>{autoNow}</p>
            <p>
              {t("moeOffload.explain", {
                defaultValue:
                  "A mixture-of-experts model uses a few experts per token, so their weights can wait in system RAM and run on the CPU while the rest stays on the GPU. More layers in RAM use less GPU memory and reply more slowly.",
              })}
            </p>
            <p>
              {t("moeOffload.body", {
                defaultValue:
                  "Automatic keeps everything on the GPU when it fits. When it does not, and Fit in memory is on, the engine moves experts to system RAM one layer at a time until the model fits; with Fit in memory off, ChaosEngineAI picks the count from the GPU's free memory. Replies get slower the more layers keep their experts in system RAM.",
              })}
            </p>
          </>
        }
      />
    </div>
  );
}
