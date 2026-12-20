/**
 * What the Video Studio page takes from the app. Kept apart from the page so its sibling modules
 * (the model and run hooks, the form sections, the result area) can share the type.
 */
import type { CudaTorchInstallResult, DownloadStatus, GpuBundleJobState, InstallResult, LongLiveJobState } from "../../api";
import type { InputImage } from "../../components/InputImagePicker";
import type { TabRequest } from "../../constants/tabRedirects";
import type {
  TauriBackendInfo,
  VideoCacheStrategyId,
  VideoModelFamily,
  VideoModelVariant,
  VideoOutputArtifact,
  VideoRuntimeStatus,
} from "../../types";
import type { ImageOutputArtifact } from "../../types/image";
import type { NativeBackendStatus } from "../../types/server";
import type { SystemStats } from "../../types/system";
import type { LipSyncInput } from "./lipSyncLogic";

export interface VideoStudioTabProps {
  videoCatalog: VideoModelFamily[];
  /** The catalogue has not answered yet: the model list says so instead of "No video models installed yet". */
  catalogLoading?: boolean;
  /** GB held by loaded chat models; the memory estimate counts it. */
  residentChatModelGb?: number;
  /** How many loaded chat models hold it (the memory note words it for one or several). */
  residentChatModelCount?: number;
  /** Filter platform-incompatible variants out of the model dropdown
   * (FU-056 hide-unrecoverable-options policy). Threaded from App.tsx →
   * workspace.system. Optional for test harnesses. */
  hostSystem?: Pick<SystemStats, "platform" | "arch" | "gpuVramTotalGb">;
  selectedVideoModelId: string;
  onSelectedVideoModelIdChange: (id: string) => void;
  selectedVideoVariant: VideoModelVariant | null;
  selectedVideoFamily: VideoModelFamily | null;
  selectedVideoLoaded: boolean;
  selectedVideoWillLoadOnGenerate: boolean;
  videoRuntimeLoadedDifferentModel: boolean;
  loadedVideoVariant: VideoModelVariant | null;
  videoRuntimeStatus: VideoRuntimeStatus;
  tauriBackend: TauriBackendInfo | null;
  /** FU-056 Phase 4: capability snapshot for the runtime banner's
   * "Performance boosters" sub-section. Optional — defaults to
   * undefined when the parent's workspace probe hasn't reported yet. */
  nativeBackends?: NativeBackendStatus;
  busy: boolean;
  busyAction: string | null;
  videoBusy: boolean;
  videoBusyLabel: string | null;
  backendOnline: boolean;
  activeVideoDownloads: Record<string, DownloadStatus>;
  videoPrompt: string;
  onVideoPromptChange: (value: string) => void;
  videoNegativePrompt: string;
  videoStartImage: InputImage | null;
  onVideoStartImageChange: (next: InputImage | null) => void;
  videoEndImage: InputImage | null;
  onVideoEndImageChange: (next: InputImage | null) => void;
  /** FU-372: the vocal for a lip-sync run, on rows with ``lipSync``. */
  videoLipSync?: LipSyncInput;
  onVideoLipSyncChange?: (next: LipSyncInput) => void;
  imageGallery: ImageOutputArtifact[];
  onVideoNegativePromptChange: (value: string) => void;
  videoUseRandomSeed: boolean;
  onVideoUseRandomSeedChange: (value: boolean) => void;
  videoSeedInput: string;
  onVideoSeedInputChange: (value: string) => void;
  videoWidth: number;
  onVideoWidthChange: (value: number) => void;
  videoHeight: number;
  onVideoHeightChange: (value: number) => void;
  videoNumFrames: number;
  onVideoNumFramesChange: (value: number) => void;
  videoFps: number;
  onVideoFpsChange: (value: number) => void;
  videoSteps: number;
  onVideoStepsChange: (value: number) => void;
  videoGuidance: number;
  onVideoGuidanceChange: (value: number) => void;
  videoUseNf4: boolean;
  onVideoUseNf4Change: (value: boolean) => void;
  videoEnableLtxRefiner: boolean;
  onVideoEnableLtxRefinerChange: (value: boolean) => void;
  videoCfgDecay: boolean;
  onVideoCfgDecayChange: (value: boolean) => void;
  /** FU-018: TAESD/TAEHV preview-decode VAE swap. Off by default. */
  videoPreviewVae: boolean;
  onVideoPreviewVaeChange: (value: boolean) => void;
  /** FU-024: opt-in FP8 layerwise casting (CUDA SM 8.9+). */
  videoFp8LayerwiseCasting: boolean;
  onVideoFp8LayerwiseCastingChange: (value: boolean) => void;
  /** FU-015: diffusion cache strategy id ("none" / "fbcache" / "teacache"). */
  videoCacheStrategy: VideoCacheStrategyId;
  onVideoCacheStrategyChange: (value: VideoCacheStrategyId) => void;
  /** Optional caching threshold; null defers to strategy default. */
  videoCacheRelL1Thresh: number | null;
  onVideoCacheRelL1ThreshChange: (value: number | null) => void;
  videoStgScale: number;
  onVideoStgScaleChange: (value: number) => void;
  videoFastPreview: boolean;
  onVideoFastPreviewChange: (value: boolean) => void;
  onActiveTabChange: (tab: TabRequest) => void;
  onPreloadVideoModel: (variant: VideoModelVariant) => void;
  onUnloadVideoModel: (variant?: VideoModelVariant) => void;
  onVideoDownload: (repo: string, modelId?: string) => void;
  onGenerateVideo: () => void;
  onOpenExternalUrl: (url: string) => void;
  onRestartServer: () => void;
  onInstallVideoOutputDeps: (packages?: readonly string[]) => Promise<InstallResult>;
  onInstallVideoGpuRuntime: () => Promise<InstallResult>;
  /** Trigger /api/setup/install-cuda-torch directly from the GPU
   * acceleration warning banner. Lets the user fix the +cpu wheel
   * without navigating away to Settings > Setup. */
  onInstallCudaTorch?: () => void;
  installingCudaTorch?: boolean;
  /** Raw result from the most recent install attempt; drives the
   * collapsible terminal log under the Install button. */
  cudaTorchResult?: CudaTorchInstallResult | null;
  // LongLive (long-form causal video) surface — separate from the main
  // diffusers runtime because LongLive runs via a torchrun subprocess
  // against an isolated venv at ~/.chaosengine/longlive. Null until the
  // user selects a LongLive variant and the status is probed.
  longLiveStatus: VideoRuntimeStatus | null;
  installingLongLive: boolean;
  onRefreshLongLiveStatus: () => void;
  onInstallLongLive: () => Promise<InstallResult>;
  // Live state of the LongLive install job — drives the InstallLogPanel
  // beside the "Install LongLive" button so the user sees per-phase
  // progress (~9 phases over 10-20 minutes) rather than a static spinner.
  longLiveJob: LongLiveJobState | null;
  // mlx-video (Blaizzy) Apple Silicon engine probe (FU-009). Same
  // separation as LongLive — mlx-video runs as an MLX-native subprocess
  // (Wan2.1/2.2/LTX-2) rather than diffusers, so it gets a dedicated
  // chip + install action. Probe returns device="mps" on Apple Silicon
  // and device=null off-platform; chip hides off-platform.
  mlxVideoStatus: VideoRuntimeStatus | null;
  installingMlxVideo: boolean;
  onRefreshMlxVideoStatus: () => void;
  onInstallMlxVideo: () => Promise<InstallResult>;
  // Live state of the GPU bundle install job — drives the InstallLogPanel
  // under the install button so users see per-step pip output.
  gpuBundleJob: GpuBundleJobState | null;
  /** Saved clips, newest first (the Video gallery's list): the result area shows the latest. */
  videoOutputs?: VideoOutputArtifact[];
  /** Shows a saved clip's file in the system file manager (result area menu). */
  onRevealPath?: (path: string) => void;
}
