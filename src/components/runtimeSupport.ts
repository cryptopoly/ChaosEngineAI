import i18next from "i18next";
import type { SystemStats } from "../types";
import { resolveTensorfoldSupport } from "./tensorfoldSupport";

const COMMUNITY_PREFIXES = ["mlx-community/", "lmstudio-community/", "thebloke/", "bartowski/"];
const QUANT_SUFFIXES = /[-_](?:bf16|fp16|f16|\d+bit|q\d(?:_[a-z0-9]+)*|gguf|mlx|instruct)$/i;

// FU-030 (2026-05-10): chaosengine + rotorquant slots dropped. Persisted
// session configs that still reference them coerce to ``turboquant`` via
// the backend's ``registry.resolve_legacy_id`` map; the same coercion is
// mirrored here so frontend filters work correctly when older session
// snapshots are rehydrated. Update both sides if the alias map changes.
export const LEGACY_STRATEGY_ALIASES: Record<string, string> = {
  chaosengine: "turboquant",
  rotorquant: "turboquant",
};

export function canonicalStrategyId(strategyId: string): string {
  return LEGACY_STRATEGY_ALIASES[strategyId] ?? strategyId;
}

/**
 * Cache strategies that exist to shrink the KV cache, not to speed generation
 * up. TurboQuant stores the cache in 1-4 bits so long contexts fit in less
 * memory; measured decode is slower than Native (FU-066). Surfaces that list
 * strategies use this to label it a memory saver instead of implying it is an
 * acceleration option. Legacy ids are coerced first, like everywhere else.
 */
export function isMemorySaverStrategy(strategyId: string | null | undefined): boolean {
  if (!strategyId) return false;
  return canonicalStrategyId(strategyId.toLowerCase()) === "turboquant";
}

export const STRATEGY_ENGINE_SUPPORT: Record<string, string[]> = {
  // TensorFold keeps its own KV caches (exact drafts roll them back), so only
  // the native strategy applies to it.
  native: ["mlx", "gguf", "llama.cpp", "vllm", "tensorfold", "auto"],
  triattention: ["vllm"],
  turboquant: ["mlx", "gguf", "llama.cpp", "vllm", "auto"],
};

export function isStrategyCompatible(strategyId: string, backend: string | null | undefined): boolean {
  if (!backend || backend === "auto") return true;
  const canonical = canonicalStrategyId(strategyId);
  const supported = STRATEGY_ENGINE_SUPPORT[canonical];
  if (!supported) return true;
  return supported.some((candidate) => backend.includes(candidate));
}

/** FU-056 Phase 5: pick the right pip package name for DFlash given
 * the active backend. Two distinct pip packages back the same feature:
 *
 *   - ``dflash-mlx`` — git+url to bstnxbt/dflash-mlx, Apple Silicon
 *     MLX backend.
 *   - ``dflash`` — PyPI ``dflash>=0.1.0``, CUDA / vLLM backend.
 *
 * The previous RuntimeControls install button hard-coded
 * ``"dflash-mlx"``, which silently installed the wrong package on
 * Windows / Linux CUDA boxes running vLLM. This helper picks the
 * right one based on the engine string. Falls back to the MLX
 * package for unknown backends — the install will fail loudly if
 * the host doesn't match, which is better than silent no-ops.
 */
export function dflashPackageFor(backend: string | null | undefined): "dflash-mlx" | "vllm" {
  // FU-091: vLLM >=0.28 serves DFlash natively — "installing DFlash" on
  // CUDA means upgrading vLLM, not the colliding PyPI ``dflash`` package.
  if (backend && backend.toLowerCase().includes("vllm")) return "vllm";
  return "dflash-mlx";
}


export function strategyIncompatReason(strategyId: string, backend: string | null | undefined): string | null {
  if (!backend || backend === "auto" || isStrategyCompatible(strategyId, backend)) return null;
  const engineLabel = backend.includes("gguf") || backend.includes("llama") ? "llama.cpp" : backend;
  const canonical = canonicalStrategyId(strategyId);
  if (canonical === "triattention") {
    return i18next.t("runtime:incompat.triattention", {
      defaultValue: "TriAttention requires the vLLM backend (Linux + CUDA).",
    });
  }
  return i18next.t("runtime:incompat.backend", {
    defaultValue: "Not compatible with the {engine} backend.",
    engine: engineLabel,
  });
}

function normalizeModelSupportKey(value: string): string {
  let normalized = value.trim().replace(/\\/g, "/");
  if (!normalized) return "";
  if (normalized.startsWith("/")) {
    normalized = normalized.split("/").pop() ?? normalized;
  }
  const lowered = normalized.toLowerCase();
  const communityPrefix = COMMUNITY_PREFIXES.find((prefix) => lowered.startsWith(prefix));
  if (communityPrefix) {
    normalized = normalized.slice(communityPrefix.length);
  }
  for (let i = 0; i < 3; i += 1) {
    const stripped = normalized.replace(QUANT_SUFFIXES, "");
    if (stripped === normalized) break;
    normalized = stripped;
  }
  return normalized;
}

export function candidateKeys(values: Array<string | null | undefined>): string[] {
  const out = new Set<string>();
  for (const value of values) {
    if (!value) continue;
    const normalized = normalizeModelSupportKey(value);
    if (!normalized) continue;
    out.add(normalized.toLowerCase());
    const lastSegment = normalized.split("/").pop();
    if (lastSegment) out.add(lastSegment.toLowerCase());
  }
  return [...out];
}

export function resolveDflashSupport({
  dflashInfo,
  selectedBackend,
  modelRef,
  canonicalRepo,
  modelName,
}: {
  dflashInfo?: SystemStats["dflash"];
  selectedBackend?: string | null;
  modelRef?: string | null;
  canonicalRepo?: string | null;
  modelName?: string | null;
}): {
  enabled: boolean;
  reason: string | null;
  matchedModel: string | null;
  modelSupported: boolean | null;
  ddtreeAvailable: boolean;
} {
  const backend = selectedBackend ?? null;
  const isGgufBackend = backend ? (backend.includes("gguf") || backend.includes("llama")) : false;
  const ddtreeAvailable = Boolean(dflashInfo?.ddtreeAvailable);
  const supportedModels = dflashInfo?.supportedModels ?? [];
  const candidates = candidateKeys([canonicalRepo, modelRef, modelName]);
  let matchedModel: string | null = null;

  if (isGgufBackend) {
    return {
      enabled: false,
      reason: i18next.t("runtime:dflash.reason.llamaCpp", { defaultValue: "DFlash is not supported with llama.cpp models. Use an MLX or vLLM model." }),
      matchedModel: null,
      modelSupported: false,
      ddtreeAvailable,
    };
  }

  if (supportedModels.length === 0 || candidates.length === 0) {
    if (!(dflashInfo?.available ?? false)) {
      return {
        enabled: false,
        reason: i18next.t("runtime:dflash.reason.install", { defaultValue: "Install dflash-mlx (Apple Silicon) or dflash (CUDA) to enable." }),
        matchedModel: null,
        modelSupported: null,
        ddtreeAvailable,
      };
    }
    return {
      enabled: true,
      reason: null,
      matchedModel: null,
      modelSupported: null,
      ddtreeAvailable,
    };
  }

  for (const supportedModel of supportedModels) {
    const supportedKeys = candidateKeys([supportedModel]);
    if (supportedKeys.some((key) => candidates.includes(key))) {
      matchedModel = supportedModel;
      break;
    }
  }

  if (!matchedModel) {
    return {
      enabled: false,
      reason: i18next.t("runtime:dflash.reason.noDraft", { defaultValue: "No DFlash draft exists for this model. Supported families: Qwen3/3.5/3.6, LLaMA 3.1, gpt-oss, Kimi." }),
      matchedModel: null,
      modelSupported: false,
      ddtreeAvailable,
    };
  }

  if (!(dflashInfo?.available ?? false)) {
    return {
      enabled: false,
      reason: i18next.t("runtime:dflash.reason.install", { defaultValue: "Install dflash-mlx (Apple Silicon) or dflash (CUDA) to enable." }),
      matchedModel,
      modelSupported: true,
      ddtreeAvailable,
    };
  }

  return {
    enabled: true,
    reason: null,
    matchedModel,
    modelSupported: true,
    ddtreeAvailable,
  };
}

/**
 * FU-074: detect a GGUF model with baked-in MTP heads (e.g.
 * ``ggml-org/Qwen3.6-27B-MTP-GGUF``). These run llama.cpp's native
 * ``--spec-type draft-mtp`` speculative decoding (FU-047) — a separate
 * lane from MLX DFlash / MTPLX. Mirrors the backend ``is_mtp_gguf_repo``
 * heuristic: an MTP-flavoured name on a GGUF repo. The backend does the
 * authoritative GGUF-header tensor probe at load and falls back to
 * standard decode with a runtimeNote when the binary lacks
 * ``--spec-type`` (PR #22673), so showing the toggle never hard-breaks.
 */
export function isGgufBackendId(backend: string | null | undefined): boolean {
  if (!backend) return false;
  const lower = backend.toLowerCase();
  return lower.includes("gguf") || lower.includes("llama");
}

export function isMtpGgufRepo(repo: string | null | undefined): boolean {
  if (!repo) return false;
  const lower = repo.toLowerCase();
  return lower.includes("mtp") && lower.includes("gguf");
}

/** True when the MTPLX venv is installed and the checkpoint is one of the models it serves (baked-in MTP head). */
export function mtplxServesModel(
  mtplxInfo: SystemStats["mtplx"] | undefined,
  refs: Array<string | null | undefined>,
): boolean {
  if (!mtplxInfo?.available || !mtplxInfo.supportedModels?.length) return false;
  const modelKeys = candidateKeys(refs);
  return mtplxInfo.supportedModels.some((ref) => candidateKeys([ref]).some((key) => modelKeys.includes(key)));
}

export function sanitizeSpeculativeSelection({
  dflashInfo,
  tensorfoldInfo,
  mtplxInfo,
  selectedBackend,
  modelRef,
  canonicalRepo,
  modelName,
  speculativeDecoding,
  treeBudget,
}: {
  dflashInfo?: SystemStats["dflash"];
  tensorfoldInfo?: SystemStats["tensorfold"];
  mtplxInfo?: SystemStats["mtplx"];
  selectedBackend?: string | null;
  modelRef?: string | null;
  canonicalRepo?: string | null;
  modelName?: string | null;
  speculativeDecoding: boolean;
  treeBudget: number;
}): {
  speculativeDecoding: boolean;
  treeBudget: number;
  support: ReturnType<typeof resolveDflashSupport>;
} {
  const support = resolveDflashSupport({
    dflashInfo,
    selectedBackend,
    modelRef,
    canonicalRepo,
    modelName,
  });
  // llama.cpp has its own speculative lane (baked-in MTP heads, an
  // mtp- / dflash- / dspark- / eagle3- drafter file beside the GGUF, or the
  // draft-free ngram-mod lookup — FU-089), chosen server-side with a
  // runtime-note fallback. DFlash support is irrelevant there, so keep the
  // user's choice instead of clearing it (it used to be cleared, which
  // silently disabled the FU-074 GGUF MTP toggle). No DDTree on GGUF.
  if (isGgufBackendId(selectedBackend)) {
    return { speculativeDecoding, treeBudget: 0, support };
  }
  // A checkpoint TensorFold serves keeps the user's choice too: the backend
  // routes it to TensorFold (exact drafts from the MTP head / draft model)
  // or falls back to standard decoding, so DFlash support is irrelevant.
  // DDTree is a DFlash feature and never applies there.
  if (resolveTensorfoldSupport(tensorfoldInfo, [canonicalRepo, modelRef])) {
    return { speculativeDecoding, treeBudget: 0, support };
  }
  // MTPLX uses the model's own MTP head, so it needs no DFlash drafter; a
  // checkpoint it serves keeps the user's choice (the MTPLX box was ticked
  // and cleared again on load otherwise).
  if (mtplxServesModel(mtplxInfo, [canonicalRepo, modelRef])) {
    return { speculativeDecoding, treeBudget: 0, support };
  }
  if (!speculativeDecoding || support.enabled) {
    return {
      speculativeDecoding,
      treeBudget: speculativeDecoding ? treeBudget : 0,
      support,
    };
  }
  return {
    speculativeDecoding: false,
    treeBudget: 0,
    support,
  };
}
