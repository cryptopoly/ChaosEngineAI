import type { SystemStats, Recommendation } from "./types/system";
export type {
  ActiveGeneration,
  TabId,
  SidebarGroupId,
  SidebarMode,
  SystemStats,
  Recommendation,
  ChatPick,
} from "./types/system";

import type {
  LibraryItem,
  ModelFamily,
} from "./types/models";
export type {
  LaunchPreferences,
  LibraryItem,
  ModelDirectorySetting,
  ModelFamily,
  ModelLaunchMode,
  ModelVariant,
} from "./types/models";

import type { AppSettings } from "./types/settings";
export type {
  AppSettings,
  ModelDirectoryChange,
  RemoteProvider,
  SettingsUpdateResponse,
  StrategyInstallLog,
  StrategyInstallLogStep,
  UpdateSettingsPayload,
} from "./types/settings";

import type { ChatSession } from "./types/chat";
export type {
  BusyAdvice,
  ChatMessage,
  ChatMessageVariant,
  ChatPanicSignal,
  ChatReasoningEffort,
  ChatSession,
  ChatStreamPhase,
  ChatThermalWarning,
  ChatThinkingMode,
  CitationInfo,
  CreateSessionResponse,
  GeneratePayload,
  GenerateResponse,
  JobProgress,
  SamplerOverrides,
  SessionDocument,
  StudioJob,
  KeepGoingGpuMode,
  KeepGoingPhase,
  KeepGoingRun,
  KeepGoingState,
  StudioPlan,
  StudioPlanEstimate,
  StudioPlanItem,
  StudioTier,
  TokenLogprob,
  ToolCallInfo,
  ToolRenderAs,
  UpdateSessionPayload,
} from "./types/chat";

import type { RuntimeStatus, ServerStatus } from "./types/server";
export type {
  LoadModelActionResult,
  LoadedModel,
  ModelCapabilities,
  ModelLoadingState,
  NativeBackendStatus,
  OrphanedWorker,
  RuntimeStatus,
  ServerStatus,
  WarmModel,
} from "./types/server";

/**
 * Phase 3.5: per-turn host telemetry snapshot. Captured at stream
 * finalisation so the values reflect the load the turn generated,
 * not idle baseline. Any field can be null when the underlying
 * sampler is unavailable on this OS.
 */
import type {
  BenchmarkResult,
} from "./types/benchmarks";
export type {
  BenchmarkMode,
  BenchmarkResult,
  BenchmarkRunPayload,
  BenchmarkCancelOutcome,
  BenchmarkRunResponse,
  GenerationMetrics,
  PerfTelemetry,
} from "./types/benchmarks";

import type {
  ActivityItem,
  LogEntry,
  PreviewMetrics,
} from "./types/observability";
export type {
  ActivityItem,
  LogEntry,
  MeasuredSettings,
  PreviewMetrics,
} from "./types/observability";

export interface WorkspaceData {
  system: SystemStats;
  recommendation: Recommendation;
  featuredModels: ModelFamily[];
  library: LibraryItem[];
  libraryStatus?: "scanning" | "ready";
  settings: AppSettings;
  chatSessions: ChatSession[];
  /** The chats cannot be written to disk (it may be full): what is new in them is lost when the app closes. */
  chatsNotSaved?: boolean;
  runtime: RuntimeStatus;
  server: ServerStatus;
  benchmarks: BenchmarkResult[];
  logs: LogEntry[];
  activity: ActivityItem[];
  preview: PreviewMetrics;
  quickActions: string[];
}

export interface LoadModelPayload {
  modelRef: string;
  modelName?: string;
  canonicalRepo?: string;
  source?: string;
  backend?: string;
  path?: string;
  cacheBits?: number;
  fp16Layers?: number;
  fusedAttention?: boolean;
  cacheStrategy?: string;
  fitModelInMemory?: boolean;
  contextTokens?: number;
  speculativeDecoding?: boolean;
  /** FU-002: TriAttention MLX kv_budget. Backend defaults to 2048
   * when omitted; only consulted when ``cacheStrategy === "triattention"``. */
  kvBudget?: number;
  /** llama.cpp only (FU-550): leading layers whose mixture-of-experts weights stay in system RAM; null = automatic. */
  moeCpuLayers?: number | null;
  /** llama.cpp only: load the GGUF's vision projector (--mmproj). */
  vision?: boolean;
}

export interface ConvertModelPayload {
  modelRef?: string;
  path?: string;
  hfRepo?: string;
  outputPath?: string;
  quantize?: boolean;
  qBits?: number;
  qGroupSize?: number;
  dtype?: string;
  /** Compare the converted model's perplexity with the source's after converting. */
  measureQuality?: boolean;
}

/** Perplexity of the converted model against the source on the same short sample, or why it was not measured. */
export interface ConversionQuality {
  status: "measured" | "skipped";
  reason?: string | null;
  dataset?: string;
  samples?: number;
  seqLength?: number;
  sourcePerplexity?: number;
  convertedPerplexity?: number;
  /** Above zero: the converted model predicts the text worse than the source. */
  changePercent?: number;
}

export interface ConversionResult {
  sourceRef?: string | null;
  sourcePath?: string | null;
  sourceLabel: string;
  sourceFormat?: string | null;
  sourceSizeGb?: number | null;
  hfRepo: string;
  outputPath: string;
  outputSizeGb?: number | null;
  quantize: boolean;
  qBits: number;
  qGroupSize?: number;
  dtype: string;
  paramsB?: number | null;
  contextWindow?: string | null;
  architecture?: string | null;
  estimatedTokS?: number | null;
  baselineCacheGb?: number | null;
  optimizedCacheGb?: number | null;
  /** Measured: source size over output size on disk. */
  diskRatio?: number | null;
  /** Measured by the converter for a quantized model. */
  bitsPerWeight?: number | null;
  /** Null when the measurement was not asked for. */
  quality?: ConversionQuality | null;
  ggufMetadata?: {
    architecture?: string | null;
    baseModelRepo?: string | null;
    chatTemplate?: string | null;
    contextLength?: number | null;
    name?: string | null;
    quantization?: string | null;
  } | null;
  log: string;
}

export interface ConvertModelResponse {
  conversion: ConversionResult;
  library: LibraryItem[];
  runtime: RuntimeStatus;
}

export interface TauriBackendInfo {
  apiBase: string;
  apiToken?: string | null;
  port: number;
  managedByTauri: boolean;
  processRunning?: boolean;
  started: boolean;
  startupError?: string | null;
  workspaceRoot?: string | null;
  pythonExecutable?: string | null;
  logPath?: string | null;
  launcherMode?: string | null;
  /** B1410: whether the shell starts its sidecar again after it died (absent from older shells). */
  restartState?: "idle" | "scheduled" | "restarting" | "gaveUp";
  /** Exit status and last error lines of the sidecar that died last. */
  restartReason?: string | null;
  /** Deaths within the last minute, counted towards the restart cap. */
  recentExits?: number;
}

export type {
  ImageCacheStrategyId,
  ImageCatalogResponse,
  ImageGenerationPayload,
  ImageGenerationResponse,
  ImageModelFamily,
  ImageModelTask,
  ImageModelVariant,
  ImageOutputArtifact,
  ImageUpscaleInfo,
  ImageUpscalePayload,
  ImageUpscaleStatus,
  ImageQualityPreset,
  ImageRuntimeStatus,
  ImageSamplerId,
} from "./types/image";

export type {
  VideoCacheStrategyId,
  VideoCatalogResponse,
  VideoGenerationPayload,
  VideoGenerationResponse,
  VideoModelFamily,
  VideoModelTask,
  VideoModelVariant,
  VideoOutputArtifact,
  VideoRuntimeStatus,
} from "./types/video";

export type { GenerationProgressSnapshot } from "./types/progress";

export type {
  HubError,
  HubKind,
  HubModel,
  HubQuant,
  HubReadme,
  HubRepoDetail,
  HubSearchResponse,
  HubSideFile,
  HubSort,
} from "./types/hub";

export type {
  VoiceRuntime,
  SttModel,
  SttAligner,
  TtsVoice,
  VoiceSettings,
  VoiceInstallJob,
  VoiceExtra,
  TranscriptSegment,
  TranscriptWord,
  VoiceLibraryItem,
  VoiceLibraryKind,
  VoiceLibraryPatch,
  VoiceLibrarySummary,
  VoiceCapabilities,
  VoiceEntry,
  VoiceEntryKind,
  VoiceChatCost,
  VoiceModelRow,
  VoiceModelControls,
  VoiceSliderRange,
  VoiceFamily,
  SpeakBody,
  SpeakResult,
  VoiceErrorAction,
  VoiceErrorCode,
  VoiceErrorExtra,
  VoiceErrorInfo,
} from "./types/voice";

export type * from "./types/storyboard";

export type * from "./types/advice";
export type * from "./types/music";
