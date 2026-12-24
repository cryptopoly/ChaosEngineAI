import i18next from "i18next";
import { useCallback, useDeferredValue, useEffect, useRef, useState } from "react";
import {
  cancelImageGeneration,
  generateImage,
  getGpuBundleStatus,
  getImageCatalog,
  getImageDownloadStatus,
  getImageOutputs,
  getImageRuntime,
  preloadImageModel,
  startGpuBundleInstall,
  unloadImageModel,
} from "../api";
import type { DownloadStatus, GpuBundleJobState, InstallResult } from "../api";
import {
  cancelImageDownloadById,
  deleteImageDownloadById,
  startImageDownload,
} from "../features/image/downloadActions";
import {
  applyQualityPreset,
  imageRunSteps,
  openGallery,
  openStudio,
  resetGalleryFilters,
  stepsForPickedVariant,
} from "../features/image/studioPresets";
import {
  deleteArtifact,
  hydrateFormFromArtifact,
  useSameImageSettings,
  varyImageSeed,
  withNewOutputs,
} from "../features/image/galleryActions";

import { makerUnusableText } from "../components/studio/engineText";
import { runOutOfSight } from "../components/HiddenRun";
import type { ImageGenerationRunInfo } from "../components/ImageGenerationModal";
import { useImageUpscale } from "./useImageUpscale";
import { useLookAgain } from "./useLookAgain";
import { useMfluxInstall } from "./useMfluxInstall";
import { useOwnError } from "./useOwnError";
import { installSdcpp, useSdcppChanges } from "./useSdcppInstall";
import { usePromptReminder } from "./usePromptReminder";
import { plainRunFailure } from "../utils/runFailure";
import { gpuRestartText, gpuStartLabel, gpuUnreadLabel, loadingModelLabel, trackedFamilyName, unloadingModelLabel } from "../utils/busyLabels";
import { errorText } from "../utils/errorText";
import {
  flattenImageVariants,
  defaultImageVariantFor,
  findImageVariantById,
  imageVariantEngineMissing,
  imageVariantUsable,
  findImageVariantByRepo,
  hasImageNote,
  imageRuntimeKind,
  imageOrientation,
  imageArtifactTimestamp,
  imageRuntimeErrorStatus,
  buildDownloadStatusMap,
  isTransientNetworkError,
} from "../utils";
import type {
  ImageModelFamily,
  ImageModelVariant,
  ImageOutputArtifact,
  ImageQualityPreset,
  ImageCacheStrategyId,
  ImageSamplerId,
  ImageRuntimeStatus,
  TabId,
} from "../types";
import type {
  DiscoverSort,
  ImageGalleryRuntimeFilter,
  ImageGalleryOrientationFilter,
  ImageGallerySort,
  ImageDiscoverTaskFilter,
  ImageDiscoverAccessFilter,
} from "../types/image";
import type { InputImage } from "../components/InputImagePicker";
import { loadFailed, loadStarted, type OutputsLoad } from "../utils/outputsLoad";
import { beginOwnRun, endOwnRun, onWatchedRunEnd } from "../utils/ownRun";
import { useKeptState } from "./useKeptState";

// Human-friendly label for the GPU bundle install progress. Picks the most
// actionable sentence from the job state so the "Installing..." text in
import { formatGpuBundleLabel } from "./installLabels";

export function useImageState(
  backendOnline: boolean,
  setError: (msg: string | null, only?: string) => void,
  setActiveTab: (tab: TabId) => void,
  /** Whether the Nunchaku package is installed: ``null`` until the backend has said (FU-478). */
  nunchakuAvailable: boolean | null = null,
) {
  const [imageCatalog, setImageCatalog] = useState<ImageModelFamily[]>([]);
  // FU-476: false until the first catalogue request has answered (or failed), so Image Models says "Loading"
  // instead of "Check that the backend is running" while the first answer is on its way.
  const [imageCatalogSettled, setImageCatalogSettled] = useState(false);
  const [latestImageDiscoverResults, setLatestImageDiscoverResults] = useState<ImageModelVariant[]>([]);
  const [imageDiscoverTaskFilter, setImageDiscoverTaskFilter] = useState<ImageDiscoverTaskFilter>("all");
  const [imageDiscoverAccessFilter, setImageDiscoverAccessFilter] = useState<ImageDiscoverAccessFilter>("all");
  // Default to "release" (most recently released first) so the newest
  // drops surface at the top of the Discover grid. Users can swap to
  // likes / downloads via the sort dropdown.
  const [imageDiscoverSort, setImageDiscoverSort] = useState<DiscoverSort>("release");
  const [imageDiscoverSearchInput, setImageDiscoverSearchInput] = useState("");
  const [selectedImageModelId, setSelectedImageModelId] = useKeptState("chaosengine.imageForm.v1.modelId", "");
  const [imagePrompt, setImagePrompt] = useKeptState("chaosengine.imageForm.v1.prompt", "");
  const askForPrompt = usePromptReminder(imagePrompt, setError);
  const [imageNegativePrompt, setImageNegativePrompt] = useKeptState("chaosengine.imageForm.v1.negativePrompt", "");
  const [imageReferences, setImageReferences] = useKeptState<InputImage[]>("chaosengine.imageForm.v1.references", []);
  const [imageReferenceStrength, setImageReferenceStrength] = useKeptState("chaosengine.imageForm.v1.referenceStrength", 0.4);
  const [imageQualityPreset, setImageQualityPreset] = useKeptState<ImageQualityPreset>("chaosengine.imageForm.v1.qualityPreset", "balanced");
  const [imageDraftMode, setImageDraftMode] = useKeptState("chaosengine.imageForm.v1.draftMode", false);
  const [imageSampler, setImageSampler] = useKeptState<ImageSamplerId>("chaosengine.imageForm.v1.sampler", "default");
  // FU-015 / FBCache + TeaCache. Default ``"none"`` keeps the stock
  // pipeline so existing users see no behavioural change after the
  // upgrade. ``"fbcache"`` is the cross-platform recommendation
  // (macOS / Windows / Linux); ``"teacache"`` covers FLUX-family
  // pipelines with calibrated rescale tables.
  const [imageCacheStrategy, setImageCacheStrategy] = useKeptState<ImageCacheStrategyId>("chaosengine.imageForm.v1.cacheStrategy", "none");
  // ``null`` defers to the strategy default (FBCache 0.12, TeaCache
  // 0.4). UI exposes this only when a non-"none" strategy is picked.
  const [imageCacheRelL1Thresh, setImageCacheRelL1Thresh] = useKeptState<number | null>("chaosengine.imageForm.v1.cacheRelL1Thresh", null);
  // FU-021: opt-in CFG decay schedule for flow-match models.
  const [imageCfgDecay, setImageCfgDecay] = useKeptState("chaosengine.imageForm.v1.cfgDecay", false);
  // FU-018: opt-in TAESD preview-decode VAE swap. Off by default —
  // image users typically want full fidelity. When on, the engine
  // swaps ``pipeline.vae`` for the matching tiny VAE for the run, so
  // each step decodes in a fraction of the wall-time at the cost of
  // final image fidelity.
  const [imagePreviewVae, setImagePreviewVae] = useKeptState("chaosengine.imageForm.v1.previewVae", false);
  // FU-024 FP8 layerwise casting on CUDA SM 8.9+ (Ada/Hopper/Blackwell).
  // Stored as separate state so the toggle state survives Studio tab
  // navigation. Apple Silicon dev boxes never see the gain — backend
  // gates the apply path on device == "cuda" + capability check.
  const [imageFp8LayerwiseCasting, setImageFp8LayerwiseCasting] = useKeptState("chaosengine.imageForm.v1.fp8LayerwiseCasting", false);
  const [imageWidth, setImageWidth] = useKeptState("chaosengine.imageForm.v1.width", 1024);
  const [imageHeight, setImageHeight] = useKeptState("chaosengine.imageForm.v1.height", 1024);
  const [imageSteps, setImageSteps] = useKeptState("chaosengine.imageForm.v1.steps", 24);
  const [imageGuidance, setImageGuidance] = useKeptState("chaosengine.imageForm.v1.guidance", 6);
  const [imageBatchSize, setImageBatchSize] = useKeptState("chaosengine.imageForm.v1.batchSize", 1);
  const [imageUseRandomSeed, setImageUseRandomSeed] = useKeptState("chaosengine.imageForm.v1.useRandomSeed", true);
  const [imageSeedInput, setImageSeedInput] = useKeptState("chaosengine.imageForm.v1.seedInput", "");
  const [imageOutputs, setImageOutputs] = useState<ImageOutputArtifact[]>([]);
  const [imageOutputsLoad, setImageOutputsLoad] = useState<OutputsLoad>("loading");
  const [imageGallerySearchInput, setImageGallerySearchInput] = useState("");
  const deferredImageGallerySearch = useDeferredValue(imageGallerySearchInput);
  const [imageGalleryModelFilter, setImageGalleryModelFilter] = useState<string>("all");
  const [imageGalleryRuntimeFilter, setImageGalleryRuntimeFilter] = useState<ImageGalleryRuntimeFilter>("all");
  const [imageGalleryOrientationFilter, setImageGalleryOrientationFilter] = useState<ImageGalleryOrientationFilter>("all");
  const [imageGallerySort, setImageGallerySort] = useState<ImageGallerySort>("newest");
  const [imageRuntimeStatus, setImageRuntimeStatus] = useState<ImageRuntimeStatus>({
    activeEngine: "placeholder",
    realGenerationAvailable: false,
    message: i18next.t("studio:runtimeStatus.imageUnread", { defaultValue: "Image runtime not initialised yet." }),
    missingDependencies: [],
  });
  const [imageBusyLabel, setImageBusyLabel] = useState<string | null>(null);
  // Live state from the GPU bundle install job — exposed so ImageStudioTab
  // can render an InstallLogPanel under the install button with per-step
  // pip output. Null until the user clicks Install GPU Runtime; retained
  // (not nulled) after completion so users can still expand the log
  // post-restart to confirm which CUDA index won.
  const [gpuBundleJob, setGpuBundleJob] = useState<GpuBundleJobState | null>(null);
  const [showImageGenerationModal, setShowImageGenerationModal] = useState(false);
  const [imageGenerationStartedAt, setImageGenerationStartedAt] = useState<number | null>(null);
  // With its dialog hidden (M9) the page is in use during a run, and an install or an unload may end the label first.
  const imageBusy = imageBusyLabel !== null || imageGenerationStartedAt !== null;
  const [imageGenerationError, setImageGenerationError] = useState<string | null>(null);
  // Distinguishes a user-requested cancel (409 "cancelled" response) from a
  // real failure. The modal hides the error callout and shows a calmer
  // "Cancelled" state instead of a red error when this is true.
  const [imageGenerationCancelled, setImageGenerationCancelled] = useState(false);
  const [imageGenerationCancelling, setImageGenerationCancelling] = useState(false);
  const [imageGenerationArtifacts, setImageGenerationArtifacts] = useState<ImageOutputArtifact[]>([]);
  const [selectedImageGenerationArtifactId, setSelectedImageGenerationArtifactId] = useState<string | null>(null);
  const [imageGenerationRunInfo, setImageGenerationRunInfo] = useState<ImageGenerationRunInfo | null>(null);
  /** The run in the dialog, a picture or an upscale: the one Cancel stops (IMG-02). */
  const imageRunIdRef = useRef<string | null>(null);
  // The person is on a screen that does not show the hidden run: its failure is said at the top of the page.
  useEffect(() => {
    if (imageGenerationError && runOutOfSight("image")) setError(plainRunFailure(imageGenerationError));
  }, [imageGenerationError]);
  const [activeImageDownloads, setActiveImageDownloads] = useState<Record<string, DownloadStatus>>({});

  // Computed values
  const imageVariants = flattenImageVariants(imageCatalog);
  const selectedImageVariant = findImageVariantById(imageCatalog, selectedImageModelId)
    ?? latestImageDiscoverResults.find((v) => v.id === selectedImageModelId)
    ?? imageVariants[0] ?? null;
  const selectedImageFamily = imageCatalog.find((family) =>
    family.variants.some((variant) => variant.id === selectedImageVariant?.id),
  ) ?? null;
  const loadedImageVariant = findImageVariantByRepo(imageCatalog, imageRuntimeStatus.loadedModelRepo)
    ?? (imageRuntimeStatus.loadedModelRepo ? latestImageDiscoverResults.find((v) => v.repo === imageRuntimeStatus.loadedModelRepo) : null)
    ?? null;
  const selectedImageLoaded =
    !!selectedImageVariant &&
    !!imageRuntimeStatus.loadedModelRepo &&
    imageRuntimeStatus.loadedModelRepo === selectedImageVariant.repo;
  const selectedImageWillLoadOnGenerate =
    !!selectedImageVariant &&
    selectedImageVariant.availableLocally &&
    imageRuntimeStatus.realGenerationAvailable &&
    !selectedImageLoaded;
  const imageRuntimeLoadedDifferentModel =
    !!selectedImageVariant &&
    !!loadedImageVariant &&
    loadedImageVariant.repo !== selectedImageVariant.repo;
  const selectedImageGenerationArtifact =
    imageGenerationArtifacts.find((artifact) => artifact.artifactId === selectedImageGenerationArtifactId) ??
    imageGenerationArtifacts[0] ??
    null;
  const installedCatalogVariants = imageVariants.filter((variant) => variant.availableLocally || variant.hasLocalData);
  const installedLatestVariants = latestImageDiscoverResults.filter((variant) => variant.availableLocally || variant.hasLocalData);
  // Merge, deduplicating by repo
  const seenRepos = new Set(installedCatalogVariants.map((v) => v.repo));
  const installedImageVariants = [
    ...installedCatalogVariants,
    ...installedLatestVariants.filter((v) => !seenRepos.has(v.repo)),
  ];

  // Augment imageCatalog with a synthetic "Latest" family for installed tracked models
  // so they appear in dropdowns (Image Studio, etc.) that iterate imageCatalog families
  const catalogRepoSet = new Set(imageVariants.map((v) => v.repo));
  const latestNotInCatalog = latestImageDiscoverResults.filter((v) => !catalogRepoSet.has(v.repo));
  const imageCatalogWithLatest: ImageModelFamily[] = latestNotInCatalog.length > 0
    ? [
        ...imageCatalog,
        {
          id: "latest-tracked",
          name: trackedFamilyName(),
          provider: "Community",
          headline: "Community and tracked image models",
          summary: "Additional image models tracked by ChaosEngineAI",
          updatedLabel: "Tracked",
          badges: [],
          defaultVariantId: latestNotInCatalog[0]?.id ?? "",
          variants: latestNotInCatalog,
        },
      ]
    : imageCatalog;

  const imageOutputsNewestFirst = [...imageOutputs].sort((left, right) => imageArtifactTimestamp(right) - imageArtifactTimestamp(left));
  // The Studio shows the newest large and the rest as a strip of thumbnails beside the Gallery tile.
  const recentImageOutputs = imageOutputsNewestFirst.slice(0, 6);

  const imageGalleryModelOptions = Array.from(
    new Map(
      imageOutputsNewestFirst.map((artifact) => [
        artifact.modelId,
        { id: artifact.modelId, name: artifact.modelName },
      ]),
    ).values(),
  ).sort((left, right) => left.name.localeCompare(right.name));

  const filteredImageOutputs = [...imageOutputs].filter((artifact) => {
    if (imageGalleryModelFilter !== "all" && artifact.modelId !== imageGalleryModelFilter) return false;
    if (imageGalleryRuntimeFilter === "diffusers" && imageRuntimeKind(artifact.runtimeLabel) !== "real") return false;
    if (imageGalleryRuntimeFilter === "placeholder" && imageRuntimeKind(artifact.runtimeLabel) !== "placeholder") return false;
    if (imageGalleryRuntimeFilter === "warning" && !hasImageNote(artifact.runtimeNote)) return false;
    if (
      imageGalleryOrientationFilter !== "all" &&
      imageOrientation(artifact.width, artifact.height) !== imageGalleryOrientationFilter
    ) return false;
    const query = deferredImageGallerySearch.trim().toLowerCase();
    if (!query) return true;
    const haystack = `${artifact.modelName} ${artifact.prompt} ${artifact.runtimeLabel ?? ""} ${artifact.runtimeNote ?? ""}`.toLowerCase();
    return haystack.includes(query);
  }).sort((left, right) => (
    imageGallerySort === "oldest"
      ? imageArtifactTimestamp(left) - imageArtifactTimestamp(right)
      : imageArtifactTimestamp(right) - imageArtifactTimestamp(left)
  ));

  const imageGalleryRealCount = imageOutputs.filter((artifact) => imageRuntimeKind(artifact.runtimeLabel) === "real").length;
  const imageGalleryPlaceholderCount = imageOutputs.filter((artifact) => imageRuntimeKind(artifact.runtimeLabel) === "placeholder").length;
  const imageGalleryWarningCount = imageOutputs.filter((artifact) => hasImageNote(artifact.runtimeNote)).length;

  // Image catalog selection sync. FU-478: the Studio never opens on a row whose engine is missing (a Nunchaku
  // row with its files on disk but no Nunchaku package): it was "Installed" with Generate live, and refused.
  // A row picked automatically before the backend said is picked again once it has; a row the user picks stays.
  const autoPickedImageIdRef = useRef<string | null>(null);
  useEffect(() => {
    if (!imageCatalog.length) return;
    const variants = flattenImageVariants(imageCatalog);
    const current = variants.find((variant) => variant.id === selectedImageModelId);
    const autoPickedCannotRun =
      current !== undefined
      && autoPickedImageIdRef.current === current.id
      && imageVariantEngineMissing(current, nunchakuAvailable);
    // Check both curated and latest variants so tracked models don't get deselected
    if (current && !autoPickedCannotRun) return;
    if (latestImageDiscoverResults.some((variant) => variant.id === selectedImageModelId)) return;
    const preferred = defaultImageVariantFor(imageCatalog, nunchakuAvailable);
    autoPickedImageIdRef.current = preferred?.id ?? null;
    setSelectedImageModelId(preferred?.id ?? "");
  }, [imageCatalog, selectedImageModelId, latestImageDiscoverResults, nunchakuAvailable]);

  // FU-472: a row starts at its own steps and guidance when it is picked. Reopening a saved
  // image keeps that image's settings (hydrateImageFormFromArtifact sets the skip flag).
  const skipVariantStepsRef = useRef(false);
  const previousHadOwnStepsRef = useRef(false);
  /** The model the form was left with before the page was loaded again: its settings are the person's (IMG-04). */
  const keptModelIdRef = useRef(selectedImageModelId);
  useEffect(() => {
    if (!selectedImageVariant) return;
    const hasOwn = typeof selectedImageVariant.defaultSteps === "number" && selectedImageVariant.defaultSteps > 0;
    const previousHadOwn = previousHadOwnStepsRef.current;
    previousHadOwnStepsRef.current = hasOwn;
    const kept = keptModelIdRef.current === selectedImageVariant.id;
    keptModelIdRef.current = "";
    if (skipVariantStepsRef.current || kept) {
      skipVariantStepsRef.current = false;
      return;
    }
    const next = stepsForPickedVariant(selectedImageVariant, imageQualityPreset, previousHadOwn);
    if (!next) return;
    setImageSteps(next.steps);
    if (next.guidance !== null) setImageGuidance(next.guidance);
    // Only the picked row matters: a catalog refresh or a preset change must not reset the user's steps.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedImageVariant?.id]);

  // Image download polling
  const hasActiveImageDownloads = Object.values(activeImageDownloads).some((download) => download.state === "downloading");
  useEffect(() => {
    if (!hasActiveImageDownloads || !backendOnline) return;
    const interval = window.setInterval(() => {
      void (async () => {
        try {
          const statuses = await getImageDownloadStatus();
          setActiveImageDownloads(buildDownloadStatusMap(statuses));
          if (statuses.some((status) => status.state === "completed")) {
            void refreshImageData();
          }
        } catch {
          // keep the last known state until the next poll
        }
      })();
    }, 2000);
    return () => window.clearInterval(interval);
  }, [hasActiveImageDownloads, backendOnline]);

  // A status that could not be read is asked for again, as in Video Studio: one missed answer is not a missing engine.
  useEffect(() => {
    if (!backendOnline || imageRuntimeStatus.activeEngine !== "unavailable") return;
    const interval = window.setInterval(() => void getImageRuntime().then(setImageRuntimeStatus).catch(() => undefined), 5000);
    return () => window.clearInterval(interval);
  }, [backendOnline, imageRuntimeStatus.activeEngine]);

  /** The outputs alone, for an open gallery (B1463): no catalogue, runtime or download requests. */
  const refreshImageOutputs = useCallback(async () => {
    setImageOutputsLoad(loadStarted);
    try {
      setImageOutputs(await getImageOutputs());
      setImageOutputsLoad("ready");
    } catch {
      // A background read: the gallery keeps what it shows.
      setImageOutputsLoad(loadFailed);
    }
  }, []);
  useEffect(() => onWatchedRunEnd("image", () => void refreshImageOutputs()), [refreshImageOutputs]);

  // Two reads can be under way at once: an answer that was asked for before the one on the screen is out of date.
  const catalogRead = useRef({ asked: 0, shown: 0 });

  const tellReadError = useOwnError(setError);

  async function refreshImageData() {
    const turn = ++catalogRead.current.asked;
    // The outputs show as soon as they arrive: the catalog takes seconds on a cold start, and until it came the
    // gallery said there were no images yet (B1394).
    const outputsRequest = getImageOutputs().then((value) => {
      setImageOutputs(value);
      setImageOutputsLoad("ready");
      return value;
    });
    outputsRequest.catch(() => setImageOutputsLoad(loadFailed));
    const [catalog, outputs, statuses, runtime] = await Promise.allSettled([
      getImageCatalog(),
      outputsRequest,
      getImageDownloadStatus(),
      getImageRuntime(),
    ]);
    const failures = [catalog, outputs, statuses, runtime].filter(
      (result): result is PromiseRejectedResult => result.status === "rejected",
    );

    if (catalog.status === "fulfilled" && turn > catalogRead.current.shown) {
      catalogRead.current.shown = turn;
      setImageCatalog(catalog.value.families);
      setLatestImageDiscoverResults(catalog.value.latest ?? []);
    }
    setImageCatalogSettled(true);
    if (statuses.status === "fulfilled") setActiveImageDownloads(buildDownloadStatusMap(statuses.value));
    if (runtime.status === "fulfilled") {
      setImageRuntimeStatus(runtime.value);
    } else if (failures.length > 0) {
      setImageRuntimeStatus(imageRuntimeErrorStatus(failures[0].reason));
    }

    if (failures.length > 0) {
      const firstError = failures[0].reason;
      // Swallow transient network errors from background refreshes. These
      // fire on startup before the backend has bound its port, and on
      // Windows the race window is several seconds — long enough that the
      // user sees a sticky "Failed to fetch" banner even though the app
      // is working. Real backend errors (HTTP 4xx/5xx with detail) still
      // surface as usual.
      if (!isTransientNetworkError(firstError)) {
        tellReadError(firstError instanceof Error ? firstError.message : i18next.t("studio:runErrors.imageData", { defaultValue: "Could not load image runtime data." }));
      }
    } else {
      tellReadError(null);
    }
  }

  // One install job for the whole app: a download on the Models page starts it, the Studio's banner shows it.
  const mfluxInstall = useMfluxInstall(refreshImageData);
  const { mfluxStatus } = mfluxInstall;
  useLookAgain(Boolean(mfluxStatus?.supported && !mfluxStatus.installed && !mfluxInstall.installingMflux),
    () => Promise.all([mfluxInstall.refreshMfluxStatus(), refreshImageData()]));
  const sdcppChanges = useSdcppChanges();
  useEffect(() => {
    if (!sdcppChanges) return;
    // What was asked for before may still say that it is missing. On a cold start it is better than nothing.
    if (catalogRead.current.shown) catalogRead.current.shown = catalogRead.current.asked;
    void refreshImageData();
  }, [sdcppChanges]);

  function handleImageDownload(repo: string, modelId?: string): Promise<void> {
    // The engine the row runs on comes with its download (M11).
    const variant = modelId ? findImageVariantById(imageCatalog, modelId) : null;
    const gap = variant?.engineMissing;
    if (gap?.engine === "mflux" && !mfluxInstall.installingMflux) {
      mfluxInstall.handleInstallMflux().catch((err) => setError(err instanceof Error ? err.message : String(err)));
    } else if (gap?.engine === "sdcpp" && gap.installable) {
      installSdcpp().catch((err) => setError(err instanceof Error ? err.message : String(err)));
    }
    return startImageDownload(repo, { setActiveImageDownloads, setError, refreshImageData }, variant);
  }

  function handleCancelImageDownload(repo: string): Promise<void> {
    return cancelImageDownloadById(repo, { setActiveImageDownloads, setError });
  }

  function handleDeleteImageDownload(repo: string, modelId?: string, downloadOnly?: boolean): Promise<void> {
    return deleteImageDownloadById(repo, { setActiveImageDownloads, setError, refreshImageData }, modelId, downloadOnly);
  }

  function applyImageQuality(presetId: ImageQualityPreset) {
    applyQualityPreset(presetId, selectedImageVariant, { setImageQualityPreset, setImageSteps, setImageGuidance });
  }

  function openImageStudio(modelId?: string) {
    openStudio(modelId, { setSelectedImageModelId, setActiveTab, setError });
  }

  function openImageGallery(modelId?: string) {
    openGallery(modelId, { setImageGalleryModelFilter, setActiveTab, setError });
  }

  function resetImageGalleryFilters() {
    resetGalleryFilters({
      setImageGallerySearchInput,
      setImageGalleryModelFilter,
      setImageGalleryRuntimeFilter,
      setImageGalleryOrientationFilter,
      setImageGallerySort,
    });
  }

  function hydrateImageFormFromArtifact(artifact: ImageOutputArtifact, randomizeSeed = false) {
    const maker = findImageVariantById(imageCatalog, artifact.modelId)
      ?? latestImageDiscoverResults.find((variant) => variant.id === artifact.modelId);
    return hydrateFormFromArtifact(artifact, randomizeSeed, {
      makerUnusable: imageVariantUsable(maker, nunchakuAvailable) ? null : makerUnusableText("picture", artifact.modelName, maker),
      setSelectedImageModelId: (id) => {
        if (id !== selectedImageVariant?.id) skipVariantStepsRef.current = true;
        setSelectedImageModelId(id);
      },
      setImagePrompt,
      setImageNegativePrompt,
      setImageWidth,
      setImageHeight,
      setImageSteps,
      setImageGuidance,
      setImageBatchSize,
      setImageQualityPreset,
      setImageUseRandomSeed,
      setImageSeedInput,
      openImageStudio,
      imageOutputs,
      setImageReferences,
      setImageReferenceStrength,
      setError,
    });
  }

  /** ``runAnyway``: the person ticked "Run anyway" for these settings; it holds for this one run. */
  async function submitImageGeneration(overrides?: {
    modelId?: string;
    prompt?: string;
    negativePrompt?: string;
    width?: number;
    height?: number;
    steps?: number;
    guidance?: number;
    batchSize?: number;
    qualityPreset?: ImageQualityPreset;
    seed?: number | null;
    referenceImages?: InputImage[];
    imageStrength?: number;
  }, { runAnyway = false }: { runAnyway?: boolean } = {}) {
    const modelId = overrides?.modelId ?? selectedImageModelId;
    const prompt = (overrides?.prompt ?? imagePrompt).trim();
    if (!modelId) { setError(i18next.t("studio:runErrors.imageModelFirst", { defaultValue: "Choose an image model first." })); return; }
    if (!prompt) { askForPrompt(); return; }
    const seed =
      overrides && "seed" in overrides
        ? overrides.seed ?? null
        : imageUseRandomSeed
          ? null
          : (() => {
              const parsed = Number.parseInt(imageSeedInput, 10);
              return Number.isFinite(parsed) ? parsed : null;
            })();

    const selectedVariantForRequest =
      findImageVariantById(imageCatalog, modelId) ??
      (selectedImageVariant?.id === modelId ? selectedImageVariant : null);
    const referenceLimit = selectedVariantForRequest?.maxReferenceImages ?? 0;
    const referencePaths = (overrides?.referenceImages ?? imageReferences).slice(0, referenceLimit).map((image) => image.path);
    const requestNeedsPipelineLoad =
      !!selectedVariantForRequest &&
      selectedVariantForRequest.availableLocally &&
      imageRuntimeStatus.realGenerationAvailable &&
      imageRuntimeStatus.loadedModelRepo !== selectedVariantForRequest.repo;
    const runId = beginOwnRun("image");
    imageRunIdRef.current = runId;
    let answered = true;
    setShowImageGenerationModal(true);
    setImageGenerationStartedAt(Date.now());
    setImageGenerationError(null);
    setImageGenerationCancelled(false);
    setImageGenerationCancelling(false);
    setImageGenerationArtifacts([]);
    setSelectedImageGenerationArtifactId(null);
    setImageGenerationRunInfo({
      modelName: selectedVariantForRequest?.name ?? i18next.t("studio:picturePages.busy.imageModel", { defaultValue: "the image model" }),
      prompt,
      batchSize: overrides?.batchSize ?? imageBatchSize,
      steps: imageRunSteps(selectedVariantForRequest, overrides?.steps ?? imageSteps, imageSampler),
      needsPipelineLoad: requestNeedsPipelineLoad,
      runId,
      // This call's own settings: the form may have changed meanwhile, with the dialog hidden.
      retry: () => void submitImageGeneration(overrides, { runAnyway }),
    });
    if (seed !== null && !imageUseRandomSeed && !overrides) {
      // Not over one typed since: Try again starts with the settings of the run that failed.
      setImageSeedInput((typed) => (typed === imageSeedInput ? String(seed) : typed));
    }
    setError(null);
    setImageBusyLabel(i18next.t("studio:picturePages.busy.image", { defaultValue: "Generating the image…" }));
    try {
      const response = await generateImage({
        modelId,
        prompt,
        negativePrompt: overrides?.negativePrompt ?? imageNegativePrompt,
        width: overrides?.width ?? imageWidth,
        height: overrides?.height ?? imageHeight,
        steps: overrides?.steps ?? imageSteps,
        guidance: overrides?.guidance ?? imageGuidance,
        batchSize: overrides?.batchSize ?? imageBatchSize,
        referenceImagePaths: referencePaths.length > 0 ? referencePaths : undefined,
        imageStrength: referencePaths.length > 0 && referenceLimit === 1 ? overrides?.imageStrength ?? imageReferenceStrength : undefined,
        qualityPreset: overrides?.qualityPreset ?? imageQualityPreset,
        draftMode: imageDraftMode,
        sampler: imageSampler === "default" ? null : imageSampler,
        seed,
        // FU-015 / FU-021: forward cache + CFG-decay knobs. ``"none"``
        // collapses to null so the backend's untouched-pipeline branch
        // hits every existing user with default settings.
        cacheStrategy: imageCacheStrategy === "none" ? null : imageCacheStrategy,
        cacheRelL1Thresh: imageCacheRelL1Thresh,
        cfgDecay: imageCfgDecay,
        previewVae: imagePreviewVae,
        fp8LayerwiseCasting: imageFp8LayerwiseCasting,
        ...(runAnyway ? { runAnyway } : {}),
        runId,
      });
      setImageOutputs((current) => withNewOutputs(response.artifacts, current));
      if (response.runtime) setImageRuntimeStatus(response.runtime);
      setImageGenerationArtifacts(response.artifacts);
      setSelectedImageGenerationArtifactId(response.artifacts[0]?.artifactId ?? null);
      if (response.artifacts.length === 0) {
        setError(i18next.t("studio:runErrors.noPicture", { defaultValue: "Generation completed but returned no image. Check the backend log for this run and try again." }));
      }
    } catch (err) {
      answered = !isTransientNetworkError(err);
      const message = err instanceof Error ? err.message : i18next.t("studio:runErrors.image", { defaultValue: "Image generation failed." });
      // The backend returns HTTPException(409, detail="cancelled") when the
      // user clicks Cancel and the pipeline aborts. Detect that specific
      // shape so the modal transitions to a calm "Cancelled" state rather
      // than a red error callout.
      if (message === "cancelled") {
        setImageGenerationCancelled(true);
        setImageGenerationError(null);
        // Whether a model is still loaded decides the dialog's "still loaded" line (sd.cpp keeps none).
        void getImageRuntime().then(setImageRuntimeStatus).catch(() => undefined);
      } else {
        // The Logs tab became Server > Activity (D-88); a backend sentence already ends in a full stop.
        const detail = i18next.t("studio:runErrors.withActivity", { defaultValue: "{message}. Server > Activity has the backend details.", message: message.replace(/[.\s]+$/, "") });
        // FU-478: the result dialog shows it; the same text in the page banner as well said it twice.
        setImageGenerationError(detail);
      }
    } finally {
      // Without an answer (the page goes, the line is cut) the run may go on: it stays the person's own.
      if (answered) endOwnRun("image", runId);
      setImageBusyLabel(null);
      setImageGenerationStartedAt(null);
      setImageGenerationCancelling(false);
    }
  }

  async function handleCancelImageGeneration() {
    // Idempotent — clicking Cancel twice after an in-flight request is
    // fine; the backend's request_cancel() is a no-op once the flag is
    // already set. We still call it either way so the button always feels
    // responsive even if the modal's busy-state cleanup is slow.
    setImageGenerationCancelling(true);
    try {
      await cancelImageGeneration(imageRunIdRef.current);
    } catch {
      // Transient failure. Leave cancelling=true — the generation promise
      // is still pending and we'd rather the user see the retry path than
      // a second red toast.
    }
  }

  async function handlePreloadImageModel(variant?: ImageModelVariant | null) {
    if (!variant) { setError(i18next.t("studio:runErrors.installedImageModelFirst", { defaultValue: "Choose an installed image model first." })); return; }
    setImageBusyLabel(loadingModelLabel("image", variant.name));
    try {
      const runtime = await preloadImageModel(variant.id);
      setImageRuntimeStatus(runtime);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : i18next.t("studio:runErrors.imagePreload", { defaultValue: "Could not preload the image model." }));
    } finally {
      setImageBusyLabel(null);
    }
  }

  // One-click install for the diffusers image runtime. Kicks off an
  // async ``/api/setup/install-gpu-bundle`` job on the backend (runs in a
  // background thread so the HTTP call returns fast) and then polls the
  // status endpoint at ~1 Hz to surface progress. Writes to a persistent
  // ``~/.chaosengine/extras/site-packages`` tree outside the ephemeral
  // bundled runtime, so updates to ChaosEngineAI itself don't wipe the
  // ~2 GB of CUDA torch that the user just downloaded.
  //
  // Returns an ``InstallResult`` shaped like the old installPipPackage
  // response so the caller UI layer doesn't need to change. The live
  // progress flows through ``imageBusyLabel`` and is picked up by the
  // existing "Installing..." text in ImageStudioTab.
  async function handleInstallImageRuntime(): Promise<InstallResult> {
    setImageBusyLabel(gpuStartLabel());
    try {
      let job: GpuBundleJobState;
      try {
        job = await startGpuBundleInstall();
        setGpuBundleJob(job);
      } catch (err) {
        const message = i18next.t("studio:gpuInstall.start", { defaultValue: "Failed to start GPU bundle install: {reason}", reason: errorText(err) });
        setError(message);
        return { ok: false, output: message, capabilities: {} };
      }

      // Poll until the background job reports done / error. 1.5 s cadence
      // is a compromise: slow enough to not hammer the backend, fast enough
      // that the UI feels live when torch finishes an index attempt.
      const POLL_MS = 1500;
      const MAX_WAIT_MS = 30 * 60_000;
      const deadline = Date.now() + MAX_WAIT_MS;
      while (!job.done && Date.now() < deadline) {
        setImageBusyLabel(formatGpuBundleLabel(job));
        await new Promise((resolve) => setTimeout(resolve, POLL_MS));
        try {
          job = await getGpuBundleStatus();
          setGpuBundleJob(job);  // UI log panel re-renders with latest attempts
        } catch {
          setImageBusyLabel(gpuUnreadLabel());
        }
      }

      // Re-probe the image runtime so the badge flips from placeholder -> diffusers.
      try {
        const runtime = await getImageRuntime();
        setImageRuntimeStatus(runtime);
      } catch {
        // Keep the pre-install status; user will see the stale badge until restart.
      }

      if (job.phase === "error" || job.error) {
        const rawMessage = job.error || job.message || i18next.t("studio:gpuInstall.failed", { defaultValue: "GPU bundle install failed." });
        // Append a hint pointing at the log panel so the toast isn't the
        // only thing the user sees — the real detail is in the expanded
        // attempts list. Also include the target dir so they know where
        // pip was writing (or failing to write) to.
        const hint = i18next.t("studio:gpuInstall.seeLog", { defaultValue: "See the install log below for per-step pip output." });
        const target = job.targetDir
          ? i18next.t("studio:gpuInstall.target", { defaultValue: "Target: {folder}", folder: job.targetDir })
          : "";
        const message = [rawMessage, hint, target].filter(Boolean).join(" ");
        setError(message);
        return { ok: false, output: message, capabilities: {} };
      }
      if (!job.done) {
        const message = i18next.t("studio:gpuInstall.timeout", { defaultValue: "GPU bundle install did not finish within 30 minutes. See the install log below." });
        setError(message);
        return { ok: false, output: message, capabilities: {} };
      }

      setError(null);
      const output = job.requiresRestart
        ? `${job.message}\n\n${gpuRestartText()}`
        : job.message;
      return { ok: true, output, capabilities: {}, requiresRestart: job.requiresRestart };
    } finally {
      setImageBusyLabel(null);
    }
  }

  async function handleUnloadImageModel(variant?: ImageModelVariant | null) {
    setImageBusyLabel(unloadingModelLabel("image", variant?.name ?? loadedImageVariant?.name));
    try {
      const runtime = await unloadImageModel(variant?.id);
      setImageRuntimeStatus(runtime);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : i18next.t("studio:runErrors.imageUnload", { defaultValue: "Could not unload the image model." }));
    } finally {
      setImageBusyLabel(null);
    }
  }

  function handleDeleteImageArtifact(artifactId: string): Promise<void> {
    return deleteArtifact(artifactId, {
      imageGenerationArtifacts,
      // Only a dialog with the run's pictures closes with the last of them, not one hidden with a failure in it.
      showImageGenerationModal: showImageGenerationModal && imageGenerationArtifacts.length > 0,
      imageBusy,
      setImageOutputs,
      setImageGenerationArtifacts,
      setSelectedImageGenerationArtifactId,
      setShowImageGenerationModal,
      setError,
    });
  }

  function handleVaryImageSeed(artifact: ImageOutputArtifact): Promise<void> {
    return varyImageSeed(artifact, {
      imageQualityPreset,
      hydrateFormFromArtifact: hydrateImageFormFromArtifact,
      setShowImageGenerationModal,
      submitImageGeneration,
    });
  }

  const imageUpscale = useImageUpscale({
    activeImageDownloads,
    setError,
    setImageOutputs,
    setImageRuntimeStatus,
    setImageBusyLabel,
    setShowImageGenerationModal,
    setImageGenerationStartedAt,
    setImageGenerationError,
    setImageGenerationCancelled,
    setImageGenerationCancelling,
    setImageGenerationArtifacts,
    setSelectedImageGenerationArtifactId,
    setImageGenerationRunInfo,
    imageRunIdRef,
  });

  function handleUseSameImageSettings(artifact: ImageOutputArtifact, closeModal = false): void {
    useSameImageSettings(artifact, closeModal, {
      hydrateFormFromArtifact: hydrateImageFormFromArtifact,
      setShowImageGenerationModal,
    });
  }

  return {
    imageCatalog,
    imageCatalogSettled,
    imageCatalogWithLatest,
    latestImageDiscoverResults,
    imageDiscoverTaskFilter,
    setImageDiscoverTaskFilter,
    imageDiscoverAccessFilter,
    setImageDiscoverAccessFilter,
    imageDiscoverSort,
    setImageDiscoverSort,
    imageDiscoverSearchInput,
    setImageDiscoverSearchInput,
    selectedImageModelId,
    setSelectedImageModelId,
    imagePrompt,
    setImagePrompt,
    imageNegativePrompt,
    imageReferences,
    setImageReferences,
    imageReferenceStrength,
    setImageReferenceStrength,
    setImageNegativePrompt,
    imageQualityPreset,
    imageDraftMode,
    setImageDraftMode,
    imageSampler,
    setImageSampler,
    imageCacheStrategy,
    setImageCacheStrategy,
    imageCacheRelL1Thresh,
    setImageCacheRelL1Thresh,
    imageCfgDecay,
    setImageCfgDecay,
    imagePreviewVae,
    setImagePreviewVae,
    imageFp8LayerwiseCasting,
    setImageFp8LayerwiseCasting,
    imageWidth,
    setImageWidth,
    imageHeight,
    setImageHeight,
    imageSteps,
    setImageSteps,
    imageGuidance,
    setImageGuidance,
    imageBatchSize,
    setImageBatchSize,
    imageUseRandomSeed,
    setImageUseRandomSeed,
    imageSeedInput,
    setImageSeedInput,
    imageOutputs,
    imageOutputsLoad,
    imageGallerySearchInput,
    setImageGallerySearchInput,
    imageGalleryModelFilter,
    setImageGalleryModelFilter,
    imageGalleryRuntimeFilter,
    setImageGalleryRuntimeFilter,
    imageGalleryOrientationFilter,
    setImageGalleryOrientationFilter,
    imageGallerySort,
    setImageGallerySort,
    imageRuntimeStatus,
    imageBusyLabel,
    imageBusy,
    showImageGenerationModal,
    setShowImageGenerationModal,
    imageGenerationStartedAt,
    imageGenerationError: imageGenerationError && plainRunFailure(imageGenerationError),
    imageGenerationCancelled,
    imageGenerationCancelling,
    imageGenerationArtifacts,
    setSelectedImageGenerationArtifactId,
    imageGenerationRunInfo,
    activeImageDownloads,
    // Computed
    selectedImageVariant,
    selectedImageFamily,
    loadedImageVariant,
    selectedImageLoaded,
    selectedImageWillLoadOnGenerate,
    imageRuntimeLoadedDifferentModel,
    selectedImageGenerationArtifact,
    installedImageVariants,
    imageOutputsNewestFirst,
    recentImageOutputs,
    imageGalleryModelOptions,
    filteredImageOutputs,
    imageGalleryRealCount,
    imageGalleryPlaceholderCount,
    imageGalleryWarningCount,
    // Handlers
    refreshImageData,
    refreshImageOutputs,
    handleImageDownload,
    mfluxInstall,
    handleCancelImageDownload,
    handleDeleteImageDownload,
    applyImageQuality,
    openImageStudio,
    openImageGallery,
    resetImageGalleryFilters,
    submitImageGeneration,
    handleCancelImageGeneration,
    handlePreloadImageModel,
    handleUnloadImageModel,
    handleInstallImageRuntime,
    handleDeleteImageArtifact,
    handleVaryImageSeed,
    handleUseSameImageSettings,
    imageUpscale,
    gpuBundleJob,
  };
}
