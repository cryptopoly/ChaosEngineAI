import i18next from "i18next";

export function parseContextK(ctx: string | undefined | null): number {
  if (!ctx) return 0;
  const upper = ctx.toUpperCase();
  if (upper.endsWith("M")) return parseFloat(ctx) * 1000;
  if (upper.endsWith("K")) return parseFloat(ctx);
  return parseFloat(ctx) / 1024;
}

export function estimateArchFromParams(paramsB: number): { numLayers: number; hiddenSize: number; numHeads: number; numKvHeads: number } {
  // Fallback only: the backend sizes the cache from the model's own config or
  // GGUF header whenever the files are on disk. Current models of every size
  // use grouped-query attention with 8 or fewer KV heads; the small buckets
  // follow Qwen3 1.7B / 4B rather than the older multi-head layouts.
  if (paramsB <= 1.5) return { numLayers: 28, hiddenSize: 2048, numHeads: 16, numKvHeads: 8 };
  if (paramsB <= 4) return { numLayers: 36, hiddenSize: 2560, numHeads: 20, numKvHeads: 8 };
  if (paramsB <= 9) return { numLayers: 32, hiddenSize: 4096, numHeads: 32, numKvHeads: 8 };
  if (paramsB <= 16) return { numLayers: 40, hiddenSize: 5120, numHeads: 40, numKvHeads: 8 };
  if (paramsB <= 35) return { numLayers: 60, hiddenSize: 6656, numHeads: 52, numKvHeads: 8 };
  if (paramsB <= 50) return { numLayers: 64, hiddenSize: 7168, numHeads: 56, numKvHeads: 8 };
  return { numLayers: 80, hiddenSize: 8192, numHeads: 64, numKvHeads: 8 };
}

export interface PreviewModelControls {
  paramsB: number;
  numLayers: number;
  hiddenSize: number;
  numHeads: number;
  numKvHeads: number;
  modelPath: string | null;
  modelRepo: string | null;
  /** Size of the model's weights on disk; drives the speed estimate. */
  weightsGb: number | null;
}

/** Preview inputs for one model. The layer / head numbers are the fallback
 * guess; ``modelPath`` / ``modelRepo`` let the backend replace them with the
 * model's real attention layout when its files are on disk. */
export function previewModelControls(
  paramsB: number,
  modelPath?: string | null,
  modelRepo?: string | null,
  weightsGb?: number | null,
): PreviewModelControls {
  return {
    paramsB,
    ...estimateArchFromParams(paramsB),
    modelPath: modelPath ?? null,
    modelRepo: modelRepo ?? null,
    weightsGb: weightsGb && weightsGb > 0 ? weightsGb : null,
  };
}

export function samePreviewModel(current: PreviewModelControls, next: PreviewModelControls): boolean {
  return (
    current.paramsB === next.paramsB
    && current.numLayers === next.numLayers
    && current.numHeads === next.numHeads
    && current.numKvHeads === next.numKvHeads
    && current.hiddenSize === next.hiddenSize
    && current.modelPath === next.modelPath
    && current.modelRepo === next.modelRepo
    && current.weightsGb === next.weightsGb
  );
}

export function estimateParamsBFromDisk(diskGb: number, bitsPerWeight: number): number {
  if (!diskGb || !bitsPerWeight) return 0;
  return (diskGb * 8) / bitsPerWeight;
}

export function detectBitsPerWeight(haystack: string): number {
  const text = haystack.toLowerCase();
  const match = text.match(/(\d)[\s-]?bit|q(\d)/);
  if (match) {
    const bits = Number(match[1] ?? match[2]);
    if (bits >= 2 && bits <= 8) return bits + 0.5;
  }
  if (/bf16|fp16|float16|f16/.test(text)) return 16;
  if (/fp32|float32|f32/.test(text)) return 32;
  return 16;
}

export function compareOptionalNumber(left: number | null | undefined, right: number | null | undefined, dir: 1 | -1) {
  const leftKnown = typeof left === "number" && Number.isFinite(left);
  const rightKnown = typeof right === "number" && Number.isFinite(right);
  if (leftKnown && rightKnown) return dir * ((left as number) - (right as number));
  if (leftKnown && !rightKnown) return -1;
  if (!leftKnown && rightKnown) return 1;
  return 0;
}

export interface CacheFitStatus {
  label: string;
  className: string;
  advice: string | null;
}

/** Card memory llama.cpp's own ``--fit`` leaves free (its ``--fit-target``, 1024 MiB): ``GPU_MARGIN_GB`` in
 * ``backend_service/helpers/moe_offload.py``. */
export const GPU_MARGIN_GB = 1.0;

/** Memory a loaded chat model holds beyond its files (runtime buffers, compute graph), as a share of the weights:
 * ``CHAT_RUNTIME_SHARE`` in ``backend_service/helpers/fit.py``, which the fit badge and the load check add. */
export const CHAT_RUNTIME_SHARE = 0.1;

/** What a load can use on the NVIDIA card now: free memory plus what a loaded chat model gives back, less
 * llama.cpp's margin. Null off a card or when the free memory is not known (the whole-card rule then applies). */
export function usableCardGb(preview: {
  memory?: { kind: string; freeGb: number | null; reclaimableGb?: number | null } | null;
  moeOffload?: { freeGpuGb: number | null } | null;
}): number | null {
  if (preview.memory?.kind !== "vram") return null;
  if (preview.memory.freeGb != null) return preview.memory.freeGb + (preview.memory.reclaimableGb ?? 0) - GPU_MARGIN_GB;
  // The expert preview's free figure already counts what a loaded chat model gives back.
  if (preview.moeOffload?.freeGpuGb != null) return preview.moeOffload.freeGpuGb - GPU_MARGIN_GB;
  return null;
}

/** ``gpuVramGb`` is the binding constraint on chat KV-cache fit when an
 * NVIDIA discrete card is present. llama.cpp puts the KV cache on the GPU
 * with ``-ngl 999`` (the default for offload-capable models), so on a
 * 24 GB 4090 a 60 GB f16 cache fails far before system RAM starts to
 * matter -- it OOMs the GPU first, and CPU spillover via
 * ``--no-kv-offload`` only buys headroom up to system RAM. The pre-VRAM
 * version of this check looked only at ``totalGb`` (system RAM, 64 GB
 * on the user's machine) and reported "may exceed RAM" while completely
 * missing the much tighter VRAM ceiling. Pass null on Apple Silicon
 * (unified memory) and on machines without a discrete GPU.
 *
 * ``cardNeedGb`` is what llama.cpp holds on that card for a GGUF (the backend's ``cardNeed``, or the expert split of
 * a mixture of experts): when given, the launch is judged by it against the card alone. Without it a 30 GB model
 * read "Fits easily" on a 24 GB card in a 64 GB PC, since only the cache was compared with the card.
 *
 * ``usableCardGb`` (``usableCardGb()``) is what the load can use on the card now. When it is known the need is judged
 * against it, by the rule the pre-load memory check uses (``_memory_verdict``): fits easily up to 85 % of it, tight up
 * to all of it, and over it "won't fit in the free memory now". Judged against the whole card instead, 22.4 GB on a
 * 24 GB card read "Tight fit" while the check, with 22.0 GB usable, warned before loading. */
export function getCacheFitStatus(
  optimizedCacheGb: number,
  diskSizeGb: number,
  totalGb: number,
  bits: number,
  gpuVramGb?: number | null,
  cardNeedGb?: number | null,
  usableCardGb?: number | null,
): CacheFitStatus {
  if (gpuVramGb && gpuVramGb > 0 && cardNeedGb != null && usableCardGb != null && cardNeedGb <= gpuVramGb) {
    if (cardNeedGb > usableCardGb) {
      return {
        label: i18next.t("runtime:cacheFit.notFreeNow", { defaultValue: "Won't fit in free memory now" }),
        className: "warning",
        advice: i18next.t("runtime:cacheAdvice.notFreeNow", {
          needGb: cardNeedGb.toFixed(1),
          usableGb: Math.max(0, usableCardGb).toFixed(1),
          marginGb: GPU_MARGIN_GB.toFixed(1),
          defaultValue:
            "This launch needs about {needGb} GB on the card, and {usableGb} GB is usable now (free memory less the {marginGb} GB llama.cpp keeps spare). With Fit in memory on it still loads, with part of the model in system RAM. Lower the context, pick a smaller cache type, turn off speculative decoding, or close programs that use the GPU.",
        }),
      };
    }
    return cardNeedGb <= usableCardGb * 0.85
      ? { label: i18next.t("runtime:cacheFit.fitsEasily", { defaultValue: "Fits easily" }), className: "success", advice: null }
      : { label: i18next.t("runtime:cacheFit.tightFit", { defaultValue: "Tight fit" }), className: "warning", advice: null };
  }
  if (gpuVramGb && gpuVramGb > 0 && cardNeedGb != null) {
    if (cardNeedGb > gpuVramGb) {
      return {
        label: i18next.t("runtime:cacheFit.cardWontFit", { defaultValue: "Too big for the card" }),
        className: "warning",
        advice: i18next.t("runtime:cacheAdvice.cardWontFit", {
          needGb: cardNeedGb.toFixed(1),
          vramGb: gpuVramGb.toFixed(0),
          defaultValue:
            "This launch needs about {needGb} GB on the {vramGb} GB card. Lower the context, pick a compressed cache or a smaller quantisation.",
        }),
      };
    }
    return cardNeedGb / gpuVramGb < 0.85
      ? { label: i18next.t("runtime:cacheFit.fitsEasily", { defaultValue: "Fits easily" }), className: "success", advice: null }
      : { label: i18next.t("runtime:cacheFit.tightFit", { defaultValue: "Tight fit" }), className: "warning", advice: null };
  }
  // Use total system memory because loading a new chat model unloads the old
  // one. Keep a reserve for the OS and other desktop apps.
  const usable = totalGb > 0 ? totalGb * 0.80 : 0;
  if (usable <= 0) {
    return {
      label: i18next.t("runtime:cacheFit.mayNotFit", { defaultValue: "May not fit" }),
      className: "warning",
      advice: null,
    };
  }

  if (diskSizeGb > usable) {
    return {
      label: i18next.t("runtime:cacheFit.modelMayNotFit", { defaultValue: "Model may not fit" }),
      className: "warning",
      advice: i18next.t("runtime:cacheAdvice.modelExceedsRam", {
        defaultValue:
          "Model weights alone exceed estimated usable RAM. Pick a smaller model or a more aggressive quantisation.",
      }),
    };
  }

  // VRAM check fires BEFORE the system-RAM check when a discrete GPU is
  // present. llama.cpp's default for GGUF on CUDA is full GPU offload
  // including the KV cache; spillover to CPU is opt-in (--no-kv-offload),
  // and even then it's bottlenecked by PCIe transfers per token. So if
  // the cache won't fit in VRAM we tell the user the right thing to fix
  // (compressed cache or lower context) rather than waiting for system
  // RAM to also fill up.
  const vramUsable = gpuVramGb && gpuVramGb > 0 ? gpuVramGb * 0.85 : 0;
  if (vramUsable > 0 && optimizedCacheGb > vramUsable) {
    const cacheGbStr = optimizedCacheGb >= 10 ? optimizedCacheGb.toFixed(0) : optimizedCacheGb.toFixed(1);
    const vramGbStr = gpuVramGb && gpuVramGb >= 10 ? gpuVramGb.toFixed(0) : (gpuVramGb ?? 0).toFixed(1);
    const advice = bits <= 0
      ? i18next.t("runtime:cacheAdvice.vramNativeF16", {
        cacheGb: cacheGbStr,
        vramGb: vramGbStr,
        defaultValue: "A full native f16 KV cache at this context is ~{cacheGb} GB, larger than the {vramGb} GB of GPU VRAM available. llama.cpp will spill to system RAM (slow PCIe transfers per token) or fail to allocate. Lower context, drop FP16 layers, or pick the TurboQuant memory saver so the cache fits in VRAM.",
      })
      : i18next.t("runtime:cacheAdvice.vramSelected", {
        cacheGb: cacheGbStr,
        vramGb: vramGbStr,
        defaultValue: "The selected KV cache at this context is ~{cacheGb} GB, larger than the {vramGb} GB of GPU VRAM available. llama.cpp will spill to system RAM (slow PCIe transfers per token) or fail to allocate. Lower context, drop FP16 layers, or pick the TurboQuant memory saver so the cache fits in VRAM.",
      });
    return {
      label: i18next.t("runtime:cacheFit.vramWontFit", { defaultValue: "Cache won't fit GPU" }),
      className: "warning",
      advice,
    };
  }

  const totalNeeded = optimizedCacheGb + diskSizeGb;
  const ratio = totalNeeded / usable;
  if (ratio < 0.7) {
    return {
      label: i18next.t("runtime:cacheFit.fitsEasily", { defaultValue: "Fits easily" }),
      className: "success",
      advice: null,
    };
  }
  if (ratio < 0.95) {
    return {
      label: i18next.t("runtime:cacheFit.tightFit", { defaultValue: "Tight fit" }),
      className: "warning",
      advice: null,
    };
  }

  const advice = bits <= 0
    ? i18next.t("runtime:cacheAdvice.nativeF16TooBig", {
        defaultValue:
          "The model can load, but a full native f16 cache at this context may exceed system RAM as the thread fills. Lower context, or pick a compressed strategy.",
      })
    : i18next.t("runtime:cacheAdvice.compressedTooBig", {
        defaultValue:
          "The model can load, but the selected context cache may exceed system RAM as the thread fills. Lower context or reduce FP16 layers.",
      });
  return {
    label: i18next.t("runtime:cacheFit.contextMayNotFit", { defaultValue: "Full context may not fit" }),
    className: "warning",
    advice,
  };
}
