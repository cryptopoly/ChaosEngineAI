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
  applyRatioPreset,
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
import { installSdcpp, useSdcppChanges } from "./useSdcppInstall";
import { usePromptReminder } from "./usePromptReminder";
import { plainRunFailure } from "../utils/runFailure";
import { IMAGE_RATIO_PRESETS, IMAGE_QUALITY_PRESETS } from "../constants";
import {
  flattenImageVariants,
  defaultImageVariantFor,
  findImageVariantById,
  imageVariantEngineMissing,
  imageVariantUsable,
  findImageVariantByRepo,
  imageVariantMatchesDiscoverFilters,
  imageDiscoverVariantMatchesQuery,
  imageDiscoverFamilyMatchesQuery,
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
import { compareDiscoverVariants } from "../utils";
import type { InputImage } from "../components/InputImagePicker";
import { loadFailed, loadStarted, type OutputsLoad } from "../utils/outputsLoad";

// Human-friendly label for the GPU bundle install progress. Picks the most
// actionable sentence from the job state so the "Installing..." text in
import { formatGpuBundleLabel } from "./installLabels";

export function useImageState(
  backendOnline: boolean,
  setError: (msg: string | null) => void,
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
  const deferredImageDiscoverSearch = useDeferredValue(imageDiscoverSearchInput);
  const [selectedImageModelId, setSelectedImageModelId] = useState("");
  const [imagePrompt, setImagePrompt] = useState("");
  const askForPrompt = usePromptReminder(imagePrompt, setError);
  const [imageNegativePrompt, setImageNegativePrompt] = useState("");
  const [imageReferences, setImageReferences] = useState<InputImage[]>([]);
  const [imageReferenceStrength, setImageReferenceStrength] = useState(0.4);
  const [imageQualityPreset, setImageQualityPreset] = useState<ImageQualityPreset>("balanced");
  const [imageDraftMode, setImageDraftMode] = useState(false);
  const [imageSampler, setImageSampler] = useState<ImageSamplerId>("default");
  // FU-015 / FBCache + TeaCache. Default ``"none"`` keeps the stock
  // pipeline so existing users see no behavioural change after the
  // upgrade. ``"fbcache"`` is the cross-platform recommendation
  // (macOS / Windows / Linux); ``"teacache"`` covers FLUX-family
  // pipelines with calibrated rescale tables.
  const [imageCacheStrategy, setImageCacheStrategy] =
    useState<ImageCacheStrategyId>("none");
  // ``null`` defers to the strategy default (FBCache 0.12, TeaCache
  // 0.4). UI exposes this only when a non-"none" strategy is picked.
  const [imageCacheRelL1Thresh, setImageCacheRelL1Thresh] =
    useState<number | null>(null);
  // FU-021: opt-in CFG decay schedule for flow-match models.
  const [imageCfgDecay, setImageCfgDecay] = useState(false);
  // FU-018: opt-in TAESD preview-decode VAE swap. Off by default —
  // image users typically want full fidelity. When on, the engine
  // swaps ``pipeline.vae`` for the matching tiny VAE for the run, so
  // each step decodes in a fraction of the wall-time at the cost of
  // final image fidelity.
  const [imagePreviewVae, setImagePreviewVae] = useState(false);
  // FU-024 FP8 layerwise casting on CUDA SM 8.9+ (Ada/Hopper/Blackwell).
  // Stored as separate state so the toggle state survives Studio tab
  // navigation. Apple Silicon dev boxes never see the gain — backend
  // gates the apply path on device == "cuda" + capability check.
  const [imageFp8LayerwiseCasting, setImageFp8LayerwiseCasting] = useState(false);
  const [imageRatioId, setImageRatioId] = useState<(typeof IMAGE_RATIO_PRESETS)[number]["id"]>("square");
  const [imageWidth, setImageWidth] = useState(1024);
  const [imageHeight, setImageHeight] = useState(1024);
  const [imageSteps, setImageSteps] = useState(24);
  const [imageGuidance, setImageGuidance] = useState(6);
  const [imageBatchSize, setImageBatchSize] = useState(1);
  const [imageUseRandomSeed, setImageUseRandomSeed] = useState(true);
  const [imageSeedInput, setImageSeedInput] = useState("");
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
    message: "Image runtime not initialised yet.",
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
  // The person is on a screen that does not show the hidden run: its failure is said at the top of the page.
  useEffect(() => {
    if (imageGenerationError && runOutOfSight("image")) setError(plainRunFailure(imageGenerationError));
  }, [imageGenerationError]);
  const [activeImageDownloads, setActiveImageDownloads] = useState<Record<string, DownloadStatus>>({});

  // Computed values
  const imageVariants = flattenImageVariants(imageCatalog);
  const allImageVariantsIncludingLatest = [...imageVariants, ...latestImageDiscoverResults.filter((v) => !imageVariants.some((iv) => iv.repo === v.repo))];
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
          name: "Latest / Tracked",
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

  const imageDiscoverSearchQuery = deferredImageDiscoverSearch.trim().toLowerCase();

  const filteredImageDiscoverFamilies = imageCatalog
    .map((family) => ({
      ...family,
      variants: family.variants.filter((variant) => {
        if (!imageVariantMatchesDiscoverFilters(variant, imageDiscoverTaskFilter, imageDiscoverAccessFilter)) return false;
        return (
          imageDiscoverFamilyMatchesQuery(family, imageDiscoverSearchQuery) ||
          imageDiscoverVariantMatchesQuery(variant, imageDiscoverSearchQuery)
        );
      }),
    }))
    .filter((family) => family.variants.length > 0);

  // A tracked "latest" entry for a repo the curated catalog already lists
  // (FLUX.2 Dev, FLUX.2 Klein 4B, Z-Image Turbo) would show up twice.
  const curatedImageRepos = new Set(imageVariants.map((variant) => variant.repo.toLowerCase()));
  const filteredLatestImageDiscoverResults = latestImageDiscoverResults.filter((variant) =>
    !curatedImageRepos.has(variant.repo.toLowerCase()) &&
    imageVariantMatchesDiscoverFilters(variant, imageDiscoverTaskFilter, imageDiscoverAccessFilter) &&
    imageDiscoverVariantMatchesQuery(variant, imageDiscoverSearchQuery),
  );

  // Every variant gets its own row, as in Video Discover. Showing only each
  // family's default hid the mflux / sd.cpp / GGUF variants from Discover and
  // reported a family "Not installed" when another of its variants was.
  const combinedImageDiscoverResults: ImageModelVariant[] = [
    ...filteredImageDiscoverFamilies.flatMap((family) =>
      family.variants.map((variant) => ({ ...variant, familyName: variant.familyName ?? family.name })),
    ),
    ...filteredLatestImageDiscoverResults,
  ].sort((a, b) => compareDiscoverVariants(imageDiscoverSort, a, b));

  const imageDiscoverHasActiveFilters =
    imageDiscoverTaskFilter !== "all" ||
    imageDiscoverAccessFilter !== "all" ||
    imageDiscoverSearchQuery.length > 0;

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

  const imageGalleryHasActiveFilters =
    imageGalleryModelFilter !== "all" ||
    imageGalleryRuntimeFilter !== "all" ||
    imageGalleryOrientationFilter !== "all" ||
    imageGallerySort !== "newest" ||
    deferredImageGallerySearch.trim().length > 0;

  const filteredImageOutputs = [...imageOutputs].filter((artifact) => {
    if (imageGalleryModelFilter !== "all" && artifact.modelId !== imageGalleryModelFilter) return false;
    if (imageGalleryRuntimeFilter === "diffusers" && imageRuntimeKind(artifact.runtimeLabel) !== "diffusers") return false;
    if (imageGalleryRuntimeFilter === "placeholder" && imageRuntimeKind(artifact.runtimeLabel) !== "placeholder") return false;
    if (imageGalleryRuntimeFilter === "warning" && !artifact.runtimeNote) return false;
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

  const imageGalleryRealCount = imageOutputs.filter((artifact) => imageRuntimeKind(artifact.runtimeLabel) === "diffusers").length;
  const imageGalleryPlaceholderCount = imageOutputs.filter((artifact) => imageRuntimeKind(artifact.runtimeLabel) === "placeholder").length;
  const imageGalleryWarningCount = imageOutputs.filter((artifact) => Boolean(artifact.runtimeNote)).length;
  const imageGalleryModelCount = imageGalleryModelOptions.length;

  // Image catalog selection sync. FU-478: the Studio never opens on a row whose engine is missing (a Nunchaku
  // row with its files on disk but no Nunchaku package): it was "Installed" with Generate live, and refused.
  // A row picked automatically before the backend said is picked again once it has; a row the user picks stays.
  const autoPickedImageIdRef = useRef<string | null>(null);
  useEffect(() => {
    if (!imageCatalog.length) {
      setSelectedImageModelId("");
      return;
    }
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
  useEffect(() => {
    if (!selectedImageVariant) return;
    const hasOwn = typeof selectedImageVariant.defaultSteps === "number" && selectedImageVariant.defaultSteps > 0;
    const previousHadOwn = previousHadOwnStepsRef.current;
    previousHadOwnStepsRef.current = hasOwn;
    if (skipVariantStepsRef.current) {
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

  // Two reads can be under way at once: an answer that was asked for before the one on the screen is out of date.
  const catalogRead = useRef({ asked: 0, shown: 0 });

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
        setError(firstError instanceof Error ? firstError.message : "Could not load image runtime data.");
      }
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

  function handleDeleteImageDownload(repo: string, modelId?: string): Promise<void> {
    return deleteImageDownloadById(repo, { setActiveImageDownloads, setError, refreshImageData }, modelId);
  }

  function applyImageRatioPreset(presetId: (typeof IMAGE_RATIO_PRESETS)[number]["id"]) {
    applyRatioPreset(presetId, { setImageRatioId, setImageWidth, setImageHeight });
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
      setImageRatioId,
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
    if (!modelId) { setError("Choose an image model first."); return; }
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
    setShowImageGenerationModal(true);
    setImageGenerationStartedAt(Date.now());
    setImageGenerationError(null);
    setImageGenerationCancelled(false);
    setImageGenerationCancelling(false);
    setImageGenerationArtifacts([]);
    setSelectedImageGenerationArtifactId(null);
    setImageGenerationRunInfo({
      modelName: selectedVariantForRequest?.name ?? "Image model",
      prompt,
      batchSize: overrides?.batchSize ?? imageBatchSize,
      steps: imageRunSteps(selectedVariantForRequest, overrides?.steps ?? imageSteps, imageSampler),
      needsPipelineLoad: requestNeedsPipelineLoad,
      // This call's own settings: the form may have changed meanwhile, with the dialog hidden.
      retry: () => void submitImageGeneration(overrides, { runAnyway }),
    });
    if (seed !== null && !imageUseRandomSeed && !overrides) {
      // Not over one typed since: Try again starts with the settings of the run that failed.
      setImageSeedInput((typed) => (typed === imageSeedInput ? String(seed) : typed));
    }
    setError(null);
    setImageBusyLabel(
      requestNeedsPipelineLoad
        ? `Loading ${selectedVariantForRequest?.name ?? "image model"} into memory...`
        : "Generating image...",
    );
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
      });
      setImageOutputs((current) => withNewOutputs(response.artifacts, current));
      if (response.runtime) setImageRuntimeStatus(response.runtime);
      setImageGenerationArtifacts(response.artifacts);
      setSelectedImageGenerationArtifactId(response.artifacts[0]?.artifactId ?? null);
      if (response.artifacts.length === 0) {
        setError("Generation completed but returned no image. Check the backend log for this run and try again.");
      }
    } catch (err) {
      const message = err instanceof Error ? err.message : "Image generation failed.";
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
        const detail = `${message.replace(/[.\s]+$/, "")}. Server > Activity has the backend details.`;
        // FU-478: the result dialog shows it; the same text in the page banner as well said it twice.
        setImageGenerationError(detail);
      }
    } finally {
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
      await cancelImageGeneration();
    } catch {
      // Transient failure. Leave cancelling=true — the generation promise
      // is still pending and we'd rather the user see the retry path than
      // a second red toast.
    }
  }

  async function handlePreloadImageModel(variant?: ImageModelVariant | null) {
    if (!variant) { setError("Choose an installed image model first."); return; }
    setImageBusyLabel(`Loading ${variant.name} into memory...`);
    try {
      const runtime = await preloadImageModel(variant.id);
      setImageRuntimeStatus(runtime);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not preload the image model.");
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
    setImageBusyLabel("Starting GPU bundle install...");
    try {
      let job: GpuBundleJobState;
      try {
        job = await startGpuBundleInstall();
        setGpuBundleJob(job);
      } catch (err) {
        const message = `Failed to start GPU bundle install: ${err instanceof Error ? err.message : String(err)}`;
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
        } catch (err) {
          setImageBusyLabel(
            `Install in progress (status fetch hiccup: ${err instanceof Error ? err.message : "unknown"})`,
          );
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
        const rawMessage = job.error || job.message || "GPU bundle install failed.";
        // Append a hint pointing at the log panel so the toast isn't the
        // only thing the user sees — the real detail is in the expanded
        // attempts list. Also include the target dir so they know where
        // pip was writing (or failing to write) to.
        const hint = job.targetDir
          ? ` See the install log below for per-step pip output. Target: ${job.targetDir}`
          : " See the install log below for per-step pip output.";
        const message = rawMessage + hint;
        setError(message);
        return { ok: false, output: message, capabilities: {} };
      }
      if (!job.done) {
        const message = "GPU bundle install did not finish within 30 minutes. See the install log below.";
        setError(message);
        return { ok: false, output: message, capabilities: {} };
      }

      setError(null);
      const output = job.requiresRestart
        ? `${job.message}\n\nRestart the backend to activate GPU acceleration.`
        : job.message;
      return { ok: true, output, capabilities: {} };
    } finally {
      setImageBusyLabel(null);
    }
  }

  async function handleUnloadImageModel(variant?: ImageModelVariant | null) {
    setImageBusyLabel(`Unloading ${(variant?.name ?? loadedImageVariant?.name ?? "image model")} from memory...`);
    try {
      const runtime = await unloadImageModel(variant?.id);
      setImageRuntimeStatus(runtime);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not unload the image model.");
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
    setImageCatalog,
    latestImageDiscoverResults,
    setLatestImageDiscoverResults,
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
    imageRatioId,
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
    setImageOutputs,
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
    setImageRuntimeStatus,
    imageBusyLabel,
    imageBusy,
    showImageGenerationModal,
    setShowImageGenerationModal,
    imageGenerationStartedAt,
    imageGenerationError: imageGenerationError && plainRunFailure(imageGenerationError),
    imageGenerationCancelled,
    imageGenerationCancelling,
    imageGenerationArtifacts,
    selectedImageGenerationArtifactId,
    setSelectedImageGenerationArtifactId,
    imageGenerationRunInfo,
    activeImageDownloads,
    setActiveImageDownloads,
    // Computed
    imageVariants,
    selectedImageVariant,
    selectedImageFamily,
    loadedImageVariant,
    selectedImageLoaded,
    selectedImageWillLoadOnGenerate,
    imageRuntimeLoadedDifferentModel,
    selectedImageGenerationArtifact,
    installedImageVariants,
    imageDiscoverSearchQuery,
    filteredImageDiscoverFamilies,
    filteredLatestImageDiscoverResults,
    combinedImageDiscoverResults,
    imageDiscoverHasActiveFilters,
    imageOutputsNewestFirst,
    recentImageOutputs,
    imageGalleryModelOptions,
    imageGalleryHasActiveFilters,
    filteredImageOutputs,
    imageGalleryRealCount,
    imageGalleryPlaceholderCount,
    imageGalleryWarningCount,
    imageGalleryModelCount,
    // Handlers
    refreshImageData,
    refreshImageOutputs,
    handleImageDownload,
    mfluxInstall,
    handleCancelImageDownload,
    handleDeleteImageDownload,
    applyImageRatioPreset,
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
