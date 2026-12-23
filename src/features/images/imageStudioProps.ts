/** What Image Studio is given by the app: the form state from `useImageState`, the catalog and runtime status, and the actions. */
import type { CudaTorchInstallResult, DownloadStatus, GpuBundleJobState, InstallResult } from "../../api";
import type { InputImage } from "../../components/InputImagePicker";
import type { IMAGE_RATIO_PRESETS } from "../../constants";
import type { TabRequest } from "../../constants/tabRedirects";
import type { UseMfluxInstallReturn } from "../../hooks/useMfluxInstall";
import type {
  ImageCacheStrategyId,
  ImageModelFamily,
  ImageModelVariant,
  ImageOutputArtifact,
  ImageQualityPreset,
  ImageSamplerId,
  ImageRuntimeStatus,
  TauriBackendInfo,
} from "../../types";
import type { NativeBackendStatus } from "../../types/server";
import type { SystemStats } from "../../types/system";

export interface ImageStudioTabProps {
  imageCatalog: ImageModelFamily[];
  /** True until the first catalogue and runtime answers arrive: the Studio then says it is checking, not that nothing is installed. */
  modelsChecking?: boolean;
  /** GB held by loaded chat models; the memory estimate counts it. */
  residentChatModelGb?: number;
  /** How many loaded chat models hold it (the memory note words it for one or several). */
  residentChatModelCount?: number;
  selectedImageModelId: string;
  onSelectedImageModelIdChange: (id: string) => void;
  selectedImageVariant: ImageModelVariant | null;
  selectedImageFamily: ImageModelFamily | null;
  selectedImageLoaded: boolean;
  selectedImageWillLoadOnGenerate: boolean;
  imageRuntimeLoadedDifferentModel: boolean;
  loadedImageVariant: ImageModelVariant | null;
  imageRuntimeStatus: ImageRuntimeStatus;
  tauriBackend: TauriBackendInfo | null;
  busy: boolean;
  busyAction: string | null;
  imageBusy: boolean;
  imageBusyLabel: string | null;
  backendOnline: boolean;
  /** FU-056 Phase 3: capability snapshot used by the runtime banner's
   * Performance boosters sub-section to gate Install / Installed pills
   * on the accelerator cards. */
  nativeBackends?: NativeBackendStatus;
  activeImageDownloads: Record<string, DownloadStatus>;
  imagePrompt: string;
  onImagePromptChange: (value: string) => void;
  imageNegativePrompt: string;
  imageReferences: InputImage[];
  onImageReferencesChange: (next: InputImage[]) => void;
  imageReferenceStrength: number;
  onImageReferenceStrengthChange: (next: number) => void;
  onImageNegativePromptChange: (value: string) => void;
  imageQualityPreset: ImageQualityPreset;
  imageRatioId: (typeof IMAGE_RATIO_PRESETS)[number]["id"];
  imageWidth: number;
  onImageWidthChange: (value: number) => void;
  imageHeight: number;
  onImageHeightChange: (value: number) => void;
  imageSteps: number;
  onImageStepsChange: (value: number) => void;
  imageGuidance: number;
  onImageGuidanceChange: (value: number) => void;
  imageBatchSize: number;
  onImageBatchSizeChange: (value: number) => void;
  imageUseRandomSeed: boolean;
  onImageUseRandomSeedChange: (value: boolean) => void;
  imageSeedInput: string;
  onImageSeedInputChange: (value: string) => void;
  imageOutputs: ImageOutputArtifact[];
  recentImageOutputs: ImageOutputArtifact[];
  onActiveTabChange: (tab: TabRequest) => void;
  onOpenImageStudio: (modelId?: string) => void;
  onOpenImageGallery: (modelId?: string) => void;
  /** ``runAnyway``: the person ticked "Run anyway" for these settings. */
  onSubmitImageGeneration: (options?: { runAnyway?: boolean }) => void;
  onApplyImageRatioPreset: (presetId: (typeof IMAGE_RATIO_PRESETS)[number]["id"]) => void;
  onApplyImageQuality: (presetId: ImageQualityPreset) => void;
  imageDraftMode: boolean;
  onImageDraftModeChange: (value: boolean) => void;
  imageSampler: ImageSamplerId;
  onImageSamplerChange: (value: ImageSamplerId) => void;
  /** FU-015: diffusion cache strategy id ("none" / "fbcache" / "teacache"). */
  imageCacheStrategy: ImageCacheStrategyId;
  onImageCacheStrategyChange: (value: ImageCacheStrategyId) => void;
  /** Optional threshold override; null defers to strategy default. */
  imageCacheRelL1Thresh: number | null;
  onImageCacheRelL1ThreshChange: (value: number | null) => void;
  /** FU-021: opt-in CFG decay for flow-match image models. */
  imageCfgDecay: boolean;
  onImageCfgDecayChange: (value: boolean) => void;
  imagePreviewVae: boolean;
  onImagePreviewVaeChange: (value: boolean) => void;
  /** FU-024: opt-in FP8 layerwise casting (CUDA SM 8.9+). */
  imageFp8LayerwiseCasting: boolean;
  onImageFp8LayerwiseCastingChange: (value: boolean) => void;
  /** Hide CUDA-only controls (FP8 layerwise) on Apple Silicon hosts. */
  isAppleSiliconHost: boolean;
  /** Filter platform-incompatible variants out of the model dropdown
   * (per the FU-056 hide-unrecoverable-options policy). Threaded from
   * App.tsx → workspace.system. Optional because some test harnesses
   * mount the component without a full SystemStats. */
  hostSystem?: Pick<SystemStats, "platform" | "arch" | "gpuVramTotalGb">;
  onPreloadImageModel: (variant: ImageModelVariant) => void;
  onUnloadImageModel: (variant?: ImageModelVariant) => void;
  onInstallImageRuntime: () => Promise<InstallResult>;
  /** Trigger /api/setup/install-cuda-torch directly from the GPU
   * acceleration warning. Lets the user fix the +cpu wheel without
   * navigating away to Settings > Setup. */
  onInstallCudaTorch?: () => void;
  installingCudaTorch?: boolean;
  /** Raw result from the most recent install attempt. Drives the
   * collapsible terminal log under the Install button so users can
   * inspect per-attempt pip output for debugging. ``null`` until an
   * install has been kicked off in this session. */
  cudaTorchResult?: CudaTorchInstallResult | null;
  // Live state of the GPU bundle install job — drives the InstallLogPanel
  // under the install button so users see per-step pip output instead of a
  // generic "failed" toast. Null when no install has been kicked off yet
  // in this session.
  gpuBundleJob: GpuBundleJobState | null;
  /** ``modelId`` decides which engine the download brings with it (M11). */
  onImageDownload: (repo: string, modelId?: string) => void;
  /** The mflux engine's install, started here or by a download on the Models page. */
  mfluxInstall: UseMfluxInstallReturn;
  onCancelImageDownload: (repo: string) => void;
  onDeleteImageDownload: (repo: string, modelId?: string) => void;
  onOpenExternalUrl: (url: string) => void;
  onRestartServer: () => void;
  onUseSameImageSettings: (artifact: ImageOutputArtifact, closeModal?: boolean) => void;
  onVaryImageSeed: (artifact: ImageOutputArtifact) => void;
  onRevealPath: (path: string) => void;
  onDeleteImageArtifact: (id: string) => void;
  /** Opens the Upscale dialog on this picture. */
  onUpscaleImage: (artifact: ImageOutputArtifact) => void;
}
