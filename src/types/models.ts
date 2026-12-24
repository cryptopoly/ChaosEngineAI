import type { Say } from "../utils/saidText";
import type { ModelAdvicePick } from "./advice";
export type ModelLaunchMode = "direct" | "convert";

export type ModelFitStatus = "fits" | "tight" | "wont-fit" | "unknown";

/** Will this variant run on this machine? Set by the backend on every chat, image and
 * video catalog variant (``backend_service/helpers/fit.py``). ``needGb`` / ``headroomPct``
 * are ``null`` when ``status`` is ``unknown`` (the variant cannot run on this kind of
 * hardware, or the catalog has no size for it); ``headroomPct`` is the share of the
 * usable memory left after the model, negative when it needs more than the machine has.
 * ``basis`` is ``measured`` only for a footprint read from a run. */
export interface ModelFit {
  status: ModelFitStatus;
  needGb: number | null;
  usableGb: number;
  headroomPct: number | null;
  /** English; `readFit` words it by `say` in the app's language. */
  reason: string;
  say?: Say | null;
  basis: "measured" | "estimated";
  /** It needs more than all the memory of this computer: the check before a run refuses it, whatever the person says. */
  overTotal?: boolean;
  /** A picture or clip model beside an NVIDIA card: the card would do, but not the system memory it passes through, which is
   * what ``needGb`` and ``usableGb`` are then about. */
  systemMemory?: boolean;
  /** The model's parts take turns on the NVIDIA card, so ``needGb`` is the largest of them and what it works in. */
  inParts?: boolean;
  /** A picture or clip model on a computer without a graphics card: it runs on the processor, and no time is known for it. */
  onProcessor?: boolean;
  /** A mixture of experts that fits a discrete card with some experts in system RAM (FU-550). */
  offload?: {
    cpuMoeLayers: number | null;
    moeLayers: number | null;
    blocks: number | null;
    gpuGb: number;
    ramGb: number;
    expertGb: number;
  };
}

export interface ModelVariant {
  /** The catalogue's recommendation, when this row is the chat model to lead a film on this computer. */
  advice?: ModelAdvicePick[];
  /** The licence of the weights (D0135): name, link, commercial use, gated. */
  licence?: import("../components/LicenceChip").ModelLicence;
  id: string;
  familyId: string;
  name: string;
  repo: string;
  ggufRepo?: string | null;
  ggufFile?: string | null;
  link: string;
  paramsB: number;
  sizeGb: number;
  format: string;
  quantization: string;
  capabilities: string[];
  note: string;
  contextWindow: string;
  estimatedMemoryGb: number | null;
  estimatedCompressedMemoryGb: number | null;
  availableLocally: boolean;
  launchMode: ModelLaunchMode;
  backend: "mlx" | "llama.cpp" | "vllm" | "tensorfold" | "auto";
  maxContext?: number | null;
  releaseDate?: string | null;
  releaseLabel?: string | null;
  /** The small model a newcomer is offered for a quick try. */
  quickTry?: boolean;
  fit?: ModelFit;
}

export interface ModelFamily {
  id: string;
  name: string;
  provider: string;
  headline: string;
  summary: string;
  description: string;
  updatedLabel: string;
  popularityLabel: string;
  likesLabel: string;
  badges: string[];
  capabilities: string[];
  defaultVariantId: string;
  /** Newest release in the family that fits this machine comfortably; ``null`` when none does. */
  bestFitVariantId?: string | null;
  variants: ModelVariant[];
  readme: string[];
}

export interface LibraryItem {
  name: string;
  path: string;
  format: string;
  sourceKind?: string | null;
  quantization?: string | null;
  backend?: string | null;
  modelType?: string | null;
  sizeGb: number;
  /** Size of the one GGUF that loads when the folder holds several quants. */
  loadSizeGb?: number | null;
  lastModified: string;
  actions: string[];
  directoryId?: string;
  directoryLabel?: string;
  directoryPath?: string;
  maxContext?: number | null;
  /** MLX checkpoint holds MTP weights (MTPLX needs them); null/absent = unknown. */
  mtpHeads?: boolean | null;
  /** GGUF only: a vision projector (mmproj) is on disk, without which llama.cpp reads no images; null/absent = not GGUF. */
  visionProjector?: boolean | null;
  broken?: boolean;
  brokenReason?: string | null;
}

export interface ModelDirectorySetting {
  id: string;
  label: string;
  path: string;
  enabled: boolean;
  source: "default" | "user";
  /** Where the built-in entry really is, once the models were moved. */
  realPath?: string | null;
  exists?: boolean;
  modelCount?: number;
}

export interface LaunchPreferences {
  contextTokens: number;
  maxTokens: number;
  temperature: number;
  cacheBits: number;
  fp16Layers: number;
  fusedAttention: boolean;
  cacheStrategy: string;
  fitModelInMemory: boolean;
  speculativeDecoding: boolean;
  treeBudget: number;
  /** FU-002: TriAttention MLX kv_budget — number of KV positions kept
   * per layer; older positions get scored + evicted by the
   * apply_triattention_mlx compressor. Only consulted when
   * cacheStrategy === "triattention"; ignored otherwise. Default
   * 2048 matches the upstream default + the spike-validated value
   * on Qwen2.5-0.5B (2.6× speedup, identical output). */
  kvBudget: number;
  /** llama.cpp only (FU-550): leading layers whose mixture-of-experts weights stay in system RAM.
   * ``null`` / absent: automatic. Not saved with the launch preferences: it belongs to one model. */
  moeCpuLayers?: number | null;
  /** The model ``moeCpuLayers`` was chosen for; any other model loads with automatic. */
  moeCpuLayersFor?: string | null;
  /** llama.cpp GGUF with a vision projector beside it: load the projector (image input). Off by default: it
   * takes GPU memory and slowed text decode 10 to 30 % on an RTX 4090. Absent means off. */
  vision?: boolean;
}
