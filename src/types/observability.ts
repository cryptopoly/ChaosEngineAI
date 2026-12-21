export interface LogEntry {
  ts: string;
  source: string;
  level: string;
  message: string;
}

export interface ActivityItem {
  time: string;
  /** When it happened, seconds since the epoch (newer backends); shown as "2 min ago". */
  at?: number;
  title: string;
  detail: string;
  /** Optional i18n key under `dashboard` namespace for the title. */
  titleKey?: string;
  /** Optional i18n key under `dashboard` namespace for the detail line. */
  detailKey?: string;
  /** ICU MessageFormat variables for the keyed strings. */
  payload?: Record<string, unknown>;
}

export interface PreviewMetrics {
  bits: number;
  fp16Layers: number;
  numLayers: number;
  numHeads: number;
  numKvHeads: number;
  hiddenSize: number;
  contextTokens: number;
  paramsB: number;
  baselineCacheGb: number;
  optimizedCacheGb: number;
  compressionRatio: number;
  estimatedTokS: number;
  speedRatio: number;
  qualityPercent: number;
  diskSizeGb: number;
  summary: string;
  /** Where the cache size came from: the model's own config / GGUF header,
   * or an estimate from its parameter count. */
  archSource?: "config" | "gguf" | "hub" | "estimate";
  /** "measured": this machine's own past runs of the model; "estimate": from memory bandwidth. */
  speedSource?: "measured" | "estimate";
  bandwidthGbps?: number;
  bandwidthLabel?: string;
  bandwidthKnown?: boolean;
  /** A mixture-of-experts GGUF on a discrete NVIDIA card (FU-550): its layer count and how many layers' experts
   * would stay in system RAM to fit the card's free memory now (``autoCpuLayers``, null when that cannot be read). */
  moeOffload?: MoeOffloadPreview | null;
  /** A GGUF on a discrete NVIDIA card: what llama.cpp holds on the card with every layer there (weights it places
   * on the GPU, cache, compute buffer, CUDA context) and the input embeddings it keeps in system RAM. */
  cardNeed?: { gpuGb: number; hostGb: number } | null;
  /** The ceiling a launch has to fit under here: Mac Metal's working-set limit, an NVIDIA card's VRAM (with the
   * free part), or 80 % of RAM. */
  memory?: MemoryBudget | null;
  /** NVIDIA only: what the TensorFold 1.x binary needs at this window and the largest window that fits now. */
  tensorfoldFit?: TensorfoldNativeFit | null;
  /** The settings a measured speed was taken at (``speedSource`` "measured"); null when the runs were saved before
   * the settings were kept. */
  measuredSettings?: MeasuredSettings | null;
  /** The measured speed was taken at the settings asked about. */
  measuredSettingsMatch?: boolean;
}

export interface MeasuredSettings {
  contextTokens: number;
  /** KV bits: 0 is f16, 8 q8_0, 4 q4_0 (llama.cpp's native cache). */
  cacheBits: number | null;
  speculativeDecoding: boolean;
  /** Vision projector loaded; null when the run predates the setting. */
  vision: boolean | null;
  /** Blocks whose experts stayed in system RAM, when the run knew. */
  moeCpuLayers: number | null;
}

export interface MemoryBudget {
  kind: "metal" | "vram" | "ram";
  limitGb: number;
  totalGb: number;
  freeGb: number | null;
  /** Card memory a loaded chat model holds, which loading another model takes back (NVIDIA only). */
  reclaimableGb?: number | null;
}

export interface TensorfoldNativeFit {
  needGb: number;
  freeGb: number;
  fits: boolean;
  maxContext: number;
}

export interface MoeOffloadPreview {
  blocks: number;
  moeLayers: number;
  expertGb: number;
  autoCpuLayers: number | null;
  gpuGb: number;
  ramGb: number;
  freeGpuGb: number | null;
  /** The card part with every expert on the GPU, what stays in RAM then, and the experts each block moves: the
   * split for any layer count. Absent from older backends. */
  allGpuGb?: number;
  hostGb?: number;
  expertGbByLayer?: number[];
}
