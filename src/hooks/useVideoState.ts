import i18next from "i18next";
import { useCallback, useEffect, useRef, useState } from "react";
import { confirmDeleteOutput } from "../features/image/confirmDelete";
import { readClipFailure, type ClipFailure } from "../features/video/clipFailure";
import { EMPTY_LIP_SYNC, lipSyncPayloadFields, type LipSyncInput } from "../features/video/lipSyncLogic";
import { MLX_VIDEO_SUPPORTED_REPOS } from "../features/video/videoStudioConstants";
import { VIDEO_RUNTIME_UNREAD } from "../features/video/videoStudioStatus";
import { useLookAgain } from "./useLookAgain";
import { useLtx2Install } from "./useLtx2Install";
import { useOwnError } from "./useOwnError";
import { installSdcpp, useSdcppChanges } from "./useSdcppInstall";
import { usePromptReminder } from "./usePromptReminder";
import {
  cancelVideoGeneration,
  deleteVideoOutput,
  generateVideo,
  getGpuBundleStatus,
  getMlxVideoRuntime,
  getVideoCatalog,
  getVideoDownloadStatus,
  getVideoOutputs,
  getVideoRuntime,
} from "../api";
import type {
  DownloadStatus,
  GpuBundleJobState,
  InstallResult,
} from "../api";

import {
  buildVariantAwareDownloadMap,
  handleCancelVideoDownload as handleCancelVideoDownloadAction,
  handleDeleteVideoDownload as handleDeleteVideoDownloadAction,
  handleVideoDownload as handleVideoDownloadAction,
} from "../features/video/downloadActions";
import {
  isGpuBundleActive,
  handleInstallMlxVideo as handleInstallMlxVideoAction,
  handleInstallVideoGpuRuntime as handleInstallVideoGpuRuntimeAction,
  handleInstallVideoOutputDeps as handleInstallVideoOutputDepsAction,
  refreshMlxVideoStatus as refreshMlxVideoStatusAction,
} from "../features/video/installActions";
import {
  handlePreloadVideoModel as handlePreloadVideoModelAction,
  handleUnloadVideoModel as handleUnloadVideoModelAction,
} from "../features/video/modelLifecycle";
import {
  defaultVideoVariantFor,
  findVideoVariantById,
  findVideoVariantByRepo,
  flattenVideoVariants,
  isTransientNetworkError,
  videoDownloadRepos,
  videoRunSteps,
  videoRuntimeErrorStatus,
} from "../utils";
import type {
  TabId,
  VideoCacheStrategyId,
  VideoGenerationPayload,
  VideoModelFamily,
  VideoModelVariant,
  VideoOutputArtifact,
  VideoRuntimeStatus,
} from "../types";
import type { VideoDiscoverTaskFilter } from "../types/video";
import type { DiscoverSort } from "../types/image";
import type { InputImage } from "../components/InputImagePicker";
import { runOutOfSight } from "../components/HiddenRun";
import type { VideoGenerationRunInfo } from "../components/VideoGenerationModal";
import { trackedFamilyName, trackedFamilyTexts } from "../utils/busyLabels";
import { loadFailed, loadStarted, type OutputsLoad } from "../utils/outputsLoad";
import { beginOwnRun, endOwnRun, onWatchedRunEnd } from "../utils/ownRun";
import { useKeptState } from "./useKeptState";
import {
  DEFAULT_VIDEO_FPS,
  DEFAULT_VIDEO_GUIDANCE,
  MAX_VIDEO_SIDE,
  DEFAULT_VIDEO_NEGATIVE_PROMPT,
  DEFAULT_VIDEO_NUM_FRAMES,
  DEFAULT_VIDEO_STEPS,
  MAX_VIDEO_SEED,
  clampNumFrames,
  defaultNegativePrompt,
  defaultNumFramesFor,
  parseRecommendedResolution,
  recommendedGuidanceForRepo,
} from "./videoStateDefaults";

export function useVideoState(
  backendOnline: boolean,
  setError: (msg: string | null, only?: string) => void,
  setActiveTab: (tab: TabId) => void,
  externalGpuBundleActive = false,
) {
  const [videoCatalog,setVideoCatalog] = useState<VideoModelFamily[]>([]);
  // FU-476: false until the first catalogue request has answered (or failed): Video Models says "Loading" meanwhile.
  const [videoCatalogSettled, setVideoCatalogSettled] = useState(false);
  const [latestVideoDiscoverResults, setLatestVideoDiscoverResults] = useState<VideoModelVariant[]>([]);
  const [videoDiscoverTaskFilter, setVideoDiscoverTaskFilter] = useState<VideoDiscoverTaskFilter>("all");
  // Default: most recently released first. Same contract as image.
  const [videoDiscoverSort, setVideoDiscoverSort] = useState<DiscoverSort>("release");
  const [videoDiscoverSearchInput, setVideoDiscoverSearchInput] = useState("");
  const [selectedVideoModelId, setSelectedVideoModelId] = useKeptState("chaosengine.videoForm.v1.modelId", "");
  const [videoPrompt, setVideoPrompt] = useKeptState("chaosengine.videoForm.v1.prompt", "");
  const askForPrompt = usePromptReminder(videoPrompt, setError);
  const [videoNegativePrompt, setVideoNegativePrompt] = useKeptState("chaosengine.videoForm.v1.negativePrompt", DEFAULT_VIDEO_NEGATIVE_PROMPT);
  const [videoStartImage, setVideoStartImage] = useKeptState<InputImage | null>("chaosengine.videoForm.v1.startImage", null);
  const [videoEndImage, setVideoEndImage] = useKeptState<InputImage | null>("chaosengine.videoForm.v1.endImage", null);
  // FU-372: the vocal a lip-sync run follows (rows with ``lipSync``), its start, sung or spoken, and the takes.
  const [videoLipSync, setVideoLipSync] = useKeptState<LipSyncInput>("chaosengine.videoForm.v1.lipSync", EMPTY_LIP_SYNC);
  const [videoSeedInput, setVideoSeedInput] = useKeptState("chaosengine.videoForm.v1.seedInput", "");
  const [videoUseRandomSeed, setVideoUseRandomSeed] = useKeptState("chaosengine.videoForm.v1.useRandomSeed", true);
  // Generation knobs the user can tweak in Studio. Defaults are populated
  // from the selected variant's catalog hint when the model changes (see
  // the reset effect below) but stay user-editable thereafter.
  const [videoWidth, setVideoWidth] = useKeptState<number>("chaosengine.videoForm.v1.width", 832);
  const [videoHeight, setVideoHeight] = useKeptState<number>("chaosengine.videoForm.v1.height", 480);
  const [videoNumFrames, setVideoNumFrames] = useKeptState<number>("chaosengine.videoForm.v1.numFrames", DEFAULT_VIDEO_NUM_FRAMES);
  const [videoFps, setVideoFps] = useKeptState<number>("chaosengine.videoForm.v1.fps", DEFAULT_VIDEO_FPS);
  const [videoSteps, setVideoSteps] = useKeptState<number>("chaosengine.videoForm.v1.steps", DEFAULT_VIDEO_STEPS);
  const [videoGuidance, setVideoGuidance] = useKeptState<number>("chaosengine.videoForm.v1.guidance", DEFAULT_VIDEO_GUIDANCE);
  // bnb NF4 4-bit transformer (CUDA only). Brings Wan 2.1 14B from
  // ~28 GB bf16 to ~7 GB on RTX 4090. Hidden from the UI on Apple
  // Silicon — bitsandbytes has no Metal backend.
  const [videoUseNf4, setVideoUseNf4] = useKeptState<boolean>("chaosengine.videoForm.v1.useNf4", false);
  // LTX-Video two-stage spatial upscale (LTXLatentUpsamplePipeline).
  // Visible only when an LTX variant is selected. Frame budget +50%.
  const [videoEnableLtxRefiner, setVideoEnableLtxRefiner] = useKeptState<boolean>("chaosengine.videoForm.v1.enableLtxRefiner", false);
  // Phase E2: linearly decay guidance_scale across the sampling
  // schedule. Flow-match video models oversaturate at constant high
  // CFG; decaying lets early steps lock semantics and late steps
  // preserve fine detail. Default-on; opt-out for users who prefer
  // constant CFG (matches the diffusers pipeline default behaviour).
  const [videoCfgDecay, setVideoCfgDecay] = useKeptState<boolean>("chaosengine.videoForm.v1.cfgDecay", true);
  // FU-018: TAESD/TAEHV preview-decode VAE swap. Off by default —
  // video users typically want full fidelity. When on, the engine
  // swaps ``pipeline.vae`` for the matching tiny VAE (taew2_2 for
  // Wan, taeltx2_3_wide for LTX, taehv1_5 for HunyuanVideo,
  // taecogvideox / taemochi for the others) for the run.
  const [videoPreviewVae, setVideoPreviewVae] = useKeptState<boolean>("chaosengine.videoForm.v1.previewVae", false);
  // FU-024 FP8 layerwise casting on CUDA SM 8.9+. Mirrors the image-side
  // toggle. No-op on Apple Silicon — backend gates the apply path on
  // device == "cuda" + capability check.
  const [videoFp8LayerwiseCasting, setVideoFp8LayerwiseCasting] = useKeptState<boolean>("chaosengine.videoForm.v1.fp8LayerwiseCasting", false);
  // FU-015 + TeaCache. Cross-platform diffusion cache strategy id —
  // ``"none"`` keeps the stock pipeline (default for upgrade
  // compatibility), ``"fbcache"`` is the broad recommendation,
  // ``"teacache"`` covers FLUX/LTX/Hunyuan/CogVideoX/Mochi via
  // calibrated rescale tables. Hidden for the mlx-video subprocess
  // path (LTX-2) since strategies attach to diffusers pipelines only.
  const [videoCacheStrategy, setVideoCacheStrategy] = useKeptState<VideoCacheStrategyId>("chaosengine.videoForm.v1.cacheStrategy", "none");
  // ``null`` defers to the strategy default (FBCache 0.08 for video,
  // TeaCache 0.4). Threshold slider only surfaces when a non-"none"
  // strategy is selected.
  const [videoCacheRelL1Thresh, setVideoCacheRelL1Thresh] = useKeptState<number | null>("chaosengine.videoForm.v1.cacheRelL1Thresh", null);
  // STG (Spatial-Temporal Guidance) scale — only consumed by the
  // mlx-video LTX-2 path. 1.0 keeps the upstream-recommended perturbed
  // forward pass per step; 0.0 disables it for ~33 % faster dev runs at
  // a mild quality cost. Distilled pipelines and non-LTX runtimes
  // ignore the value, so the slider is hidden for those variants.
  const [videoStgScale, setVideoStgScale] = useKeptState<number>("chaosengine.videoForm.v1.stgScale", 1.0);
  // Fast preview — when on for a variant that exposes
  // ``fastPreviewSiblingId``, the generate request swaps the sibling id
  // in (typically dev → distilled) so the user gets a quick draft of
  // the same prompt/seed without picking the model manually. The toggle
  // is hidden for variants without a sibling mapping.
  const [videoFastPreview, setVideoFastPreview] = useKeptState<boolean>("chaosengine.videoForm.v1.fastPreview", false);
  const [videoRuntimeStatus, setVideoRuntimeStatus] = useState<VideoRuntimeStatus>({
    activeEngine: VIDEO_RUNTIME_UNREAD,
    realGenerationAvailable: false,
    message: i18next.t("studio:runtimeStatus.videoUnread", { defaultValue: "Video runtime not initialised yet." }),
    missingDependencies: [],
  });
  // mlx-video probe (FU-009). Populated
  // when the Studio mounts on Apple Silicon so the chip can render
  // alongside diffusers/torch state without forcing every host to pay
  // the probe cost. ``null`` means "not yet probed"; an actual status
  // with ``activeEngine == "mlx-video"`` is what unlocks the chip.
  const [mlxVideoStatus, setMlxVideoStatus] = useState<VideoRuntimeStatus | null>(null);
  const [installingMlxVideo, setInstallingMlxVideo] = useState(false);
  const [videoBusyLabel, setVideoBusyLabel] = useState<string | null>(null);
  // Live GPU bundle install job state — mirrors useImageState. Exposed so
  // VideoStudioTab can render an InstallLogPanel under the install button.
  // Either Studio clicking Install GPU Runtime updates the SAME backend
  // job; the other tab's hook doesn't auto-pick-up without its own poll,
  // which is acceptable — installs are infrequent and the side that
  // didn't start it can just reopen the Studio to see the updated state.
  const [gpuBundleJob, setGpuBundleJob] = useState<GpuBundleJobState | null>(null);
  const [activeVideoDownloads, setActiveVideoDownloads] = useState<Record<string, DownloadStatus>>({});
  const [videoOutputs, setVideoOutputs] = useState<VideoOutputArtifact[]>([]);
  const [videoOutputsLoad, setVideoOutputsLoad] = useState<OutputsLoad>("loading");
  // Modal state — mirrors useImageState's image-generation modal lifecycle.
  // Opening the modal as soon as ``handleVideoGenerate`` runs lets the user
  // watch the real-time progress bar instead of staring at the studio form
  // wondering whether anything is happening for 60-300s.
  const [showVideoGenerationModal, setShowVideoGenerationModal] = useState(false);
  const [videoGenerationStartedAt, setVideoGenerationStartedAt] = useState<number | null>(null);
  // With its dialog hidden (M9) the page is in use during a run, and an install or an unload may end the label first.
  const videoBusy = videoBusyLabel !== null || videoGenerationStartedAt !== null;
  const [videoGenerationError, setVideoGenerationError] = useState<ClipFailure | null>(null);
  // Mirrors useImageState — 409 "cancelled" response sets cancelled=true
  // so the modal shows a calm "Cancelled" state. ``cancelling`` shows while
  // the cancel request is in flight, before the generation promise resolves.
  const [videoGenerationCancelled, setVideoGenerationCancelled] = useState(false);
  const [videoGenerationCancelling, setVideoGenerationCancelling] = useState(false);
  const [videoGenerationArtifact, setVideoGenerationArtifact] = useState<VideoOutputArtifact | null>(null);
  const [videoGenerationRunInfo, setVideoGenerationRunInfo] = useState<VideoGenerationRunInfo | null>(null);
  /** The run in the dialog: the one Cancel stops (IMG-02). */
  const videoRunIdRef = useRef<string | null>(null);

  // ── Computed values ─────────────────────────────────────────
  const videoVariants = flattenVideoVariants(videoCatalog);
  const selectedVideoVariant =
    findVideoVariantById(videoCatalog, selectedVideoModelId)
    ?? latestVideoDiscoverResults.find((variant) => variant.id === selectedVideoModelId)
    ?? videoVariants[0]
    ?? null;
  const selectedVideoFamily =
    videoCatalog.find((family) =>
      family.variants.some((variant) => variant.id === selectedVideoVariant?.id),
    ) ?? null;
  const loadedVideoVariant =
    findVideoVariantByRepo(videoCatalog, videoRuntimeStatus.loadedModelRepo)
    ?? (videoRuntimeStatus.loadedModelRepo
      ? latestVideoDiscoverResults.find((variant) => variant.repo === videoRuntimeStatus.loadedModelRepo)
      : null)
    ?? null;
  const selectedVideoLoaded =
    !!selectedVideoVariant
    && !!videoRuntimeStatus.loadedModelRepo
    && videoRuntimeStatus.loadedModelRepo === selectedVideoVariant.repo;
  const videoRuntimeLoadedDifferentModel =
    !!selectedVideoVariant
    && !!loadedVideoVariant
    && loadedVideoVariant.repo !== selectedVideoVariant.repo;

  const installedCatalogVariants = videoVariants.filter(
    (variant) => variant.availableLocally || variant.hasLocalData,
  );
  const installedLatestVariants = latestVideoDiscoverResults.filter(
    (variant) => variant.availableLocally || variant.hasLocalData,
  );
  const seenRepos = new Set(installedCatalogVariants.map((variant) => variant.repo));
  const installedVideoVariants = [
    ...installedCatalogVariants,
    ...installedLatestVariants.filter((variant) => !seenRepos.has(variant.repo)),
  ];

  // Augmented catalog for dropdowns that need to see tracked-but-uncurated entries
  const catalogRepoSet = new Set(videoVariants.map((variant) => variant.repo));
  const latestNotInCatalog = latestVideoDiscoverResults.filter(
    (variant) => !catalogRepoSet.has(variant.repo),
  );
  const videoCatalogWithLatest: VideoModelFamily[] = latestNotInCatalog.length > 0
    ? [
        ...videoCatalog,
        {
          id: "latest-tracked",
          name: trackedFamilyName(),
          ...trackedFamilyTexts("video"),
          badges: [],
          defaultVariantId: latestNotInCatalog[0]?.id ?? "",
          variants: latestNotInCatalog,
        },
      ]
    : videoCatalog;

  const knownVideoDownloadVariants = flattenVideoVariants(videoCatalogWithLatest);

  function buildVariantAwareDownloadMapLocal(
    statuses: DownloadStatus[],
    previous: Record<string, DownloadStatus>,
  ): Record<string, DownloadStatus> {
    return buildVariantAwareDownloadMap(statuses, previous, knownVideoDownloadVariants);
  }

  // ── Selection sync ──────────────────────────────────────────
  useEffect(() => {
    if (!videoCatalog.length) return;
    const variants = flattenVideoVariants(videoCatalog);
    if (variants.some((variant) => variant.id === selectedVideoModelId)) return;
    if (latestVideoDiscoverResults.some((variant) => variant.id === selectedVideoModelId)) return;
    setSelectedVideoModelId(defaultVideoVariantFor(videoCatalog)?.id ?? "");
  }, [videoCatalog, selectedVideoModelId, latestVideoDiscoverResults]);

  // ── Reset generation knobs when the model changes ───────────
  // We pull the *resolution* hint and the clip length from the variant
  // catalog (e.g. "832x480", 4.0 s), so the first clip is the one the
  // header's "{n}s clip" chip names (FU-475). The pre-flight memory check
  // warns when that clip is too heavy for the machine.
  /** The model the form was left with before the page was loaded again: its settings are the person's (IMG-04). */
  const keptModelIdRef = useRef(selectedVideoModelId);
  useEffect(() => {
    if (!selectedVideoVariant) return;
    const kept = keptModelIdRef.current === selectedVideoVariant.id;
    keptModelIdRef.current = "";
    if (kept) return;
    const [w, h] = parseRecommendedResolution(
      selectedVideoVariant.recommendedResolution,
      832,
      480,
    );
    setVideoWidth(w);
    setVideoHeight(h);
    setVideoNumFrames(defaultNumFramesFor(selectedVideoVariant.defaultDurationSeconds, DEFAULT_VIDEO_FPS, selectedVideoVariant));
    setVideoFps(DEFAULT_VIDEO_FPS);
    // Every catalogue row names the steps and the guidance its makers ask for.
    setVideoSteps(selectedVideoVariant.defaultSteps ?? DEFAULT_VIDEO_STEPS);
    setVideoGuidance(selectedVideoVariant.cfgOverride ?? recommendedGuidanceForRepo(selectedVideoVariant.repo));
    setVideoNegativePrompt(defaultNegativePrompt(selectedVideoVariant));
    // Intentionally only depend on the variant ID so we don't clobber the
    // user's edits when unrelated catalog fields refresh.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedVideoVariant?.id]);

  // ── Retry on model change when the runtime is stuck ─────────
  // If the runtime status is ``unavailable`` (usually because a previous
  // fetch rejected with a transport error after a sidecar crash) and the
  // user switches to a different model, re-probe the backend. This gives
  // the user a natural way to say "try again with a smaller model" — they
  // pick LTX in the dropdown and we immediately refetch the runtime state
  // so the Generate button wakes up if the backend is actually fine now.
  // Guarded on ``backendOnline`` so we don't retry while the sidecar is
  // still down (the recovery effect above handles that case).
  useEffect(() => {
    if (!selectedVideoVariant) return;
    if (!backendOnline) return;
    if (videoRuntimeStatus.activeEngine !== "unavailable") return;
    void refreshVideoData();
    // Key on the variant id so we only fire when the user actually changes
    // selection, not on every re-render while the runtime is still unavailable.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedVideoVariant?.id]);

  // ── Poll while the runtime cannot be read ───────────────────
  // ``unavailable`` is what a failed or timed-out status request leaves here. Ask again
  // every few seconds, as its message says, until the engine reports any other state.
  useEffect(() => {
    if (!backendOnline) return;
    if (videoRuntimeStatus.activeEngine !== "unavailable") return;
    const interval = window.setInterval(() => {
      void refreshVideoData();
    }, 5000);
    return () => window.clearInterval(interval);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [backendOnline, videoRuntimeStatus.activeEngine]);

  // ── Download polling ────────────────────────────────────────
  const hasActiveVideoDownloads = Object.values(activeVideoDownloads).some(
    (download) => download.state === "downloading",
  );
  useEffect(() => {
    if (!hasActiveVideoDownloads || !backendOnline) return;
    const interval = window.setInterval(() => {
      void (async () => {
        try {
          const statuses = await getVideoDownloadStatus();
          setActiveVideoDownloads((prev) => buildVariantAwareDownloadMapLocal(statuses, prev));
          if (statuses.some((status) => status.state === "completed")) {
            void refreshVideoData();
          }
        } catch {
          // keep the last known state until the next poll
        }
      })();
    }, 2000);
    return () => window.clearInterval(interval);
  }, [hasActiveVideoDownloads, backendOnline]);

  // ── Backend recovery ────────────────────────────────────────
  // When the Python sidecar dies (e.g. Wan 2.1 OOMs MPS on a 64 GB Mac →
  // Metal asserts → sidecar process is killed), every in-flight fetch
  // rejects with WebKit's ``TypeError: Load failed`` and the runtime status
  // ends up frozen as ``activeEngine: "unavailable"``. Tauri's managed
  // sidecar restarts shortly after, which flips ``backendOnline`` back to
  // true — but we never re-probe the video runtime, so the Studio stays
  // stuck with "ENGINE: UNAVAILABLE" / "Fallback active" badges and the
  // Generate button disabled even after the user picks a smaller model
  // (e.g. LTX-Video) that would have run fine.
  //
  // Fix: whenever ``backendOnline`` comes back to true, fire a one-shot
  // ``refreshVideoData()`` so the runtime status reflects the fresh
  // sidecar's actual capabilities. Not the first time it is true: the
  // initial data-load effect in ``App.tsx`` reads all of it then (PF-12).
  const wasOnlineRef = useRef(false);
  useEffect(() => {
    if (!backendOnline) return;
    if (wasOnlineRef.current) void refreshVideoData();
    wasOnlineRef.current = true;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [backendOnline]);

  // Follow the GPU runtime install only while one runs (started here or from the Image Studio). The status that
  // reports it done, failed or forgotten (a restarted backend answers idle) ends the polling.
  const gpuBundleInstallRunning = isGpuBundleActive(gpuBundleJob) || externalGpuBundleActive;
  useEffect(() => {
    if (!backendOnline || !gpuBundleInstallRunning) return;
    const interval = window.setInterval(() => {
      void getGpuBundleStatus()
        .then((next) => setGpuBundleJob((previous) => (
          next.phase !== "idle" || next.done || isGpuBundleActive(previous) ? next : previous
        )))
        .catch(() => undefined);
    }, 3000);
    return () => window.clearInterval(interval);
  }, [backendOnline, gpuBundleInstallRunning]);

  // ── Data fetching ───────────────────────────────────────────
  /** The outputs alone, for an open gallery (B1463): no catalogue, runtime or download requests. */
  const refreshVideoOutputs = useCallback(async () => {
    setVideoOutputsLoad(loadStarted);
    try {
      setVideoOutputs(await getVideoOutputs());
      setVideoOutputsLoad("ready");
    } catch {
      // A background read: the gallery keeps what it shows.
      setVideoOutputsLoad(loadFailed);
    }
  }, []);
  useEffect(() => onWatchedRunEnd("video", () => void refreshVideoOutputs()), [refreshVideoOutputs]);

  // Two reads can be under way at once: an answer that was asked for before the one on the screen is out of date.
  const catalogRead = useRef({ asked: 0, shown: 0 });

  const tellReadError = useOwnError(setError);

  async function refreshVideoData() {
    const turn = ++catalogRead.current.asked;
    // The outputs show as soon as they arrive, not after the slower catalog (B1394, as in the image gallery).
    const outputsRequest = getVideoOutputs().then((value) => {
      setVideoOutputs(value);
      setVideoOutputsLoad("ready");
      return value;
    });
    outputsRequest.catch(() => setVideoOutputsLoad(loadFailed));
    const [catalog, statuses, runtime, outputs, mlxVideo, gpuBundle] = await Promise.allSettled([
      getVideoCatalog(),
      getVideoDownloadStatus(),
      getVideoRuntime(),
      outputsRequest,
      // mlx-video probe is self-gating on the backend (returns
      // realGenerationAvailable=false with "Apple Silicon only" message
      // off-platform). Bundling it in the Promise.allSettled keeps the
      // Studio's chip render in sync with the diffusers status without a
      // second round-trip. Failure here is silently swallowed below.
      getMlxVideoRuntime(),
      getGpuBundleStatus(),
    ]);
    const failures = [catalog, statuses, runtime, outputs].filter(
      (result): result is PromiseRejectedResult => result.status === "rejected",
    );

    if (catalog.status === "fulfilled" && turn > catalogRead.current.shown) {
      catalogRead.current.shown = turn;
      setVideoCatalog(catalog.value.families);
      setLatestVideoDiscoverResults(catalog.value.latest ?? []);
    }
    setVideoCatalogSettled(true);
    if (statuses.status === "fulfilled") {
      setActiveVideoDownloads((prev) => buildVariantAwareDownloadMapLocal(statuses.value, prev));
    }
    if (runtime.status === "fulfilled") {
      setVideoRuntimeStatus(runtime.value);
    } else if (failures.length > 0) {
      setVideoRuntimeStatus(videoRuntimeErrorStatus(failures[0].reason));
    }
    if (mlxVideo.status === "fulfilled") {
      setMlxVideoStatus(mlxVideo.value);
    }
    if (gpuBundle.status === "fulfilled" && (gpuBundle.value.phase !== "idle" || gpuBundle.value.done)) {
      setGpuBundleJob(gpuBundle.value);
    }
    // mlxVideo failure intentionally not added to ``failures`` — the chip
    // is non-blocking; Studio falls back to hiding it when status is null.

    if (failures.length > 0) {
      const firstError = failures[0].reason;
      // See useImageState.refreshImageData — swallow transient network
      // errors from background refreshes so a cold-start race doesn't
      // leave a sticky "Failed to fetch" banner on the Chat tab.
      if (!isTransientNetworkError(firstError)) {
        tellReadError(firstError instanceof Error ? firstError.message : i18next.t("studio:runErrors.videoData", { defaultValue: "Could not load video runtime data." }));
      }
    } else {
      tellReadError(null);
    }
  }

  // ── Download handlers ───────────────────────────────────────
  // One install job for the whole app: a download on the Models page starts it, the Studio's banner shows it.
  const ltx2Install = useLtx2Install(refreshVideoData);
  const { ltx2Status } = ltx2Install;
  useLookAgain(Boolean(ltx2Status?.supported && !ltx2Status.installed && !ltx2Install.installingLtx2),
    () => Promise.all([ltx2Install.refreshLtx2Status(), refreshVideoData()]));
  const sdcppChanges = useSdcppChanges();
  useEffect(() => {
    if (!sdcppChanges) return;
    // What was asked for before may still say that it is missing. On a cold start it is better than nothing.
    if (catalogRead.current.shown) catalogRead.current.shown = catalogRead.current.asked;
    void refreshVideoData();
  }, [sdcppChanges]);

  async function handleVideoDownload(repo: string, modelId?: string) {
    // The engine the row runs on comes with its download (M11).
    const gap = modelId ? findVideoVariantById(videoCatalog, modelId)?.engineMissing : null;
    if (gap?.engine === "ltx2-mlx" && !ltx2Install.installingLtx2) {
      ltx2Install.handleInstallLtx2().catch((err) => setError(err instanceof Error ? err.message : String(err)));
    } else if (gap?.engine === "mlx-video" && !installingMlxVideo) {
      void handleInstallMlxVideo();
    } else if (gap?.engine === "sdcpp" && gap.installable) {
      installSdcpp().catch((err) => setError(err instanceof Error ? err.message : String(err)));
    }
    return handleVideoDownloadAction(repo, modelId, {
      setActiveVideoDownloads,
      setError,
      refreshVideoData,
    });
  }

  async function handleCancelVideoDownload(repo: string) {
    return handleCancelVideoDownloadAction(repo, {
      setActiveVideoDownloads,
      setError,
    });
  }

  async function handleDeleteVideoDownload(repo: string, downloadOnly?: boolean) {
    return handleDeleteVideoDownloadAction(repo, {
      setActiveVideoDownloads,
      setError,
      refreshVideoData,
    }, downloadOnly);
  }

  // ── Runtime handlers ────────────────────────────────────────
  async function handlePreloadVideoModel(variant?: VideoModelVariant | null) {
    return handlePreloadVideoModelAction(variant, {
      setVideoBusyLabel,
      setVideoRuntimeStatus,
      setError,
    });
  }

  async function handleUnloadVideoModel(variant?: VideoModelVariant | null) {
    return handleUnloadVideoModelAction(variant, {
      setVideoBusyLabel,
      setVideoRuntimeStatus,
      setError,
      loadedVideoVariant,
    });
  }

  // ── Generation handlers ─────────────────────────────────────
  /** ``runAnyway``: the person ticked "Run anyway" for these settings. */
  async function handleVideoGenerate({ runAnyway = false }: { runAnyway?: boolean } = {}) {
    if (!selectedVideoVariant) {
      setError(i18next.t("studio:videoStudio.disabled.noModel", { defaultValue: "Choose a video model first." }));
      return;
    }
    if (!selectedVideoVariant.availableLocally) {
      const missingRepos = videoDownloadRepos(selectedVideoVariant).join(" + ");
      setError(i18next.t("studio:runErrors.videoFilesFirst", { defaultValue: "{name} is not installed locally yet. Download required files first: {repos}.", name: selectedVideoVariant.name, repos: missingRepos }));
      return;
    }
    // The page keeps a finished install that the restarted backend no longer knows. An engine that runs needs no restart.
    if (gpuBundleJob?.phase === "done" && gpuBundleJob.requiresRestart && !videoRuntimeStatus.realGenerationAvailable) {
      setError(i18next.t("studio:videoStudio.disabled.restartRequired", { defaultValue: "Restart the backend to activate the newly installed GPU runtime before generating." }));
      return;
    }
    // These engines are programs of their own: a clip on them needs none of the GPU runtime's packages.
    const ownEngine = selectedVideoVariant.engine === "sdcpp"
      || selectedVideoVariant.runtime?.toLowerCase().includes("ltx-2-mlx")
      || (MLX_VIDEO_SUPPORTED_REPOS.has(selectedVideoVariant.repo) && mlxVideoStatus?.realGenerationAvailable);
    if (!videoRuntimeStatus.realGenerationAvailable && !ownEngine) {
      setError(videoRuntimeStatus.message || i18next.t("studio:videoStudio.disabled.runtimeNotReady", { defaultValue: "Video runtime is not ready." }));
      return;
    }
    const trimmedPrompt = videoPrompt.trim();
    if (!trimmedPrompt) {
      askForPrompt();
      return;
    }
    const parsedSeed = videoUseRandomSeed ? null : Number(videoSeedInput);
    if (
      parsedSeed !== null
      && (!Number.isFinite(parsedSeed) || parsedSeed < 0 || parsedSeed > MAX_VIDEO_SEED)
    ) {
      setError(i18next.t("studio:runErrors.seed", { defaultValue: "Seed must be a non-negative integer." }));
      return;
    }

    // The Studio controls drive every per-run knob. We snap ``numFrames`` to
    // one the model takes here as a defensive measure — the input field
    // already does this when it is left but a stale value (e.g. 50 from
    // before the snap landed) would otherwise reach the backend and trip its
    // rounding warning. We also guard against ``NaN`` on every numeric field because
    // the Studio inputs now use ``NaN`` to represent "user is mid-edit / field
    // is empty" — any NaN that reaches here must be replaced with a default
    // so the backend doesn't see ``null`` in the JSON payload.
    const safeNumFrames = clampNumFrames(videoNumFrames, selectedVideoVariant);
    const safeSteps = Number.isFinite(videoSteps)
      ? Math.max(1, Math.min(100, Math.round(videoSteps)))
      : DEFAULT_VIDEO_STEPS;
    const safeFps = Number.isFinite(videoFps)
      ? Math.max(1, Math.min(60, Math.round(videoFps)))
      : DEFAULT_VIDEO_FPS;
    const safeGuidance = Number.isFinite(videoGuidance)
      ? Math.max(1, Math.min(20, videoGuidance))
      : DEFAULT_VIDEO_GUIDANCE;
    const safeWidth = Number.isFinite(videoWidth)
      ? Math.max(256, Math.min(MAX_VIDEO_SIDE, Math.round(videoWidth)))
      : 832;
    const safeHeight = Number.isFinite(videoHeight)
      ? Math.max(256, Math.min(MAX_VIDEO_SIDE, Math.round(videoHeight)))
      : 480;

    // Fast-preview swap: if the user toggled Fast preview on a variant
    // that declares a ``fastPreviewSiblingId`` (typically the LTX-2 dev
    // → distilled pair), submit the sibling id while keeping every
    // other knob intact. The artifact card still attributes the result
    // to whatever the backend reports rendered, so the user can see
    // "distilled" surfaced even though they picked dev.
    const fastPreviewTarget =
      videoFastPreview && selectedVideoVariant.fastPreviewSiblingId
        ? selectedVideoVariant.fastPreviewSiblingId
        : selectedVideoVariant.id;

    const payload: VideoGenerationPayload = {
      modelId: fastPreviewTarget,
      prompt: trimmedPrompt,
      negativePrompt: videoNegativePrompt.trim() || undefined,
      startImagePath: selectedVideoVariant.acceptsImageInput && videoStartImage ? videoStartImage.path : undefined,
      endImagePath:
        selectedVideoVariant.acceptsEndImage && videoEndImage ? videoEndImage.path : undefined,
      width: safeWidth,
      height: safeHeight,
      numFrames: safeNumFrames,
      fps: safeFps,
      steps: safeSteps,
      guidance: safeGuidance,
      seed: parsedSeed,
      useNf4: videoUseNf4,
      enableLtxRefiner: videoEnableLtxRefiner,
      cfgDecay: videoCfgDecay,
      stgScale: videoStgScale,
      previewVae: videoPreviewVae,
      fp8LayerwiseCasting: videoFp8LayerwiseCasting,
      // FU-015: forward the cache knob. ``"none"`` collapses to null
      // so the backend skips the strategy lookup entirely.
      cacheStrategy: videoCacheStrategy === "none" ? null : videoCacheStrategy,
      cacheRelL1Thresh: videoCacheRelL1Thresh,
      ...(runAnyway ? { runAnyway } : {}),
    };
    Object.assign(payload, lipSyncPayloadFields(Boolean(selectedVideoVariant.lipSync), videoLipSync));
    const runId = beginOwnRun("video");
    videoRunIdRef.current = runId;
    let answered = true;

    // The pipeline is "loaded" when the runtime reports the same repo as
    // currently selected. Anything else means we're paying the load cost on
    // this generation, which the modal needs to know to show the right phases.
    const willLoadPipeline =
      videoRuntimeStatus.realGenerationAvailable
      && videoRuntimeStatus.loadedModelRepo !== selectedVideoVariant.repo;

    setShowVideoGenerationModal(true);
    setVideoGenerationStartedAt(Date.now());
    setVideoGenerationError(null);
    setVideoGenerationCancelled(false);
    setVideoGenerationCancelling(false);
    setVideoGenerationArtifact(null);
    setVideoGenerationRunInfo({
      modelName: selectedVideoVariant.name,
      prompt: trimmedPrompt,
      numFrames: safeNumFrames,
      fps: safeFps,
      steps: videoRunSteps(findVideoVariantById(videoCatalog, fastPreviewTarget) ?? selectedVideoVariant, safeSteps),
      needsPipelineLoad: willLoadPipeline,
      runId,
      // This call's own settings: the form may have changed meanwhile, with the dialog hidden.
      retry: () => void handleVideoGenerate({ runAnyway }),
      runAnyway: () => void handleVideoGenerate({ runAnyway: true }),
    });
    setVideoBusyLabel(i18next.t("studio:picturePages.busy.clip", {
      defaultValue: "Generating a clip of {frames} frames with {name}…", frames: safeNumFrames, name: selectedVideoVariant.name,
    }));
    setError(null);
    try {
      const response = await generateVideo({ ...payload, runId });
      // The answer carries the whole list, so the gallery's was read now even if an earlier read failed.
      setVideoOutputs(response.outputs);
      setVideoOutputsLoad("ready");
      if (response.runtime) setVideoRuntimeStatus(response.runtime);
      setVideoGenerationArtifact(response.artifact);
    } catch (err) {
      answered = !isTransientNetworkError(err);
      // Backend returns 409 detail="cancelled" for user-cancelled runs; keep
      // the modal visually calm in that case (no red error callout).
      if (err instanceof Error && err.message === "cancelled") {
        setVideoGenerationCancelled(true);
        setVideoGenerationError(null);
        // Whether a model is still loaded decides the dialog's "still loaded" line (sd.cpp keeps none).
        void getVideoRuntime().then(setVideoRuntimeStatus).catch(() => undefined);
      } else {
        const failure = readClipFailure(err, runAnyway);
        // The Logs tab became Server > Activity (D-88); a backend sentence already ends in a full stop.
        const detail = i18next.t("studio:runErrors.withActivity", { defaultValue: "{message}. Server > Activity has the backend details.", message: failure.text.replace(/[.\s]+$/, "") });
        // The dialog, or its place on the page while it is hidden, says it; on another screen the top of the page does.
        if (runOutOfSight("video")) setError(detail);
        setVideoGenerationError({ ...failure, text: detail });
        // Resync catalog + runtime in the background. A sidecar crash (e.g. the
        // Wan 2.1 MPS assertion) can leave ``videoRuntimeStatus`` stale, which
        // has been observed to leave the Studio's Generate button in a mystery
        // disabled state after the user dismisses the failure modal. Refreshing
        // restores a known-good view of what the backend actually reports now.
        void refreshVideoData();
      }
    } finally {
      // Without an answer (the page goes, the line is cut) the run may go on: it stays the person's own.
      if (answered) endOwnRun("video", runId);
      setVideoBusyLabel(null);
      setVideoGenerationStartedAt(null);
      setVideoGenerationCancelling(false);
    }
  }

  async function handleCancelVideoGeneration() {
    // See useImageState.handleCancelImageGeneration for rationale.
    setVideoGenerationCancelling(true);
    try {
      await cancelVideoGeneration(videoRunIdRef.current);
    } catch {
      // noop — the modal will surface completion state once the generation
      // promise resolves, either with artifacts or the cancelled error.
    }
  }

  // ── Dependency install ──────────────────────────────────────
  //
  // Diffusers can render frames without imageio, but exporting them as an mp4
  // needs both the `imageio` Python package and its `imageio-ffmpeg` plugin.
  // Individual video pipelines also need pipeline-specific tokenizer packages
  // (tiktoken for LTX-Video, sentencepiece for Wan/HunyuanVideo/CogVideoX).
  // The Video Studio calls this when it detects any are missing so the user
  // can unstick things without dropping to a terminal.
  //
  // ``packages`` defaults to the mp4 pair for backwards compatibility with
  // the original "Install mp4 encoder" button; the Studio passes an explicit
  // list (sourced from the runtime's missingDependencies) for the generic
  // "Install missing video dependencies" path.
  // Full GPU bundle install (torch + diffusers + video deps in one shot).
  // Called from VideoStudioTab's primary "Install GPU support" banner when
  // the probe reports the runtime engine as unavailable (i.e. torch or
  // diffusers missing). Uses the same async backend job as the Image
  // Studio's install — installing once covers both tabs.
  async function handleInstallVideoGpuRuntime(): Promise<InstallResult> {
    return handleInstallVideoGpuRuntimeAction({
      setVideoBusyLabel,
      setGpuBundleJob,
      setVideoRuntimeStatus,
      setError,
    });
  }

  async function handleInstallVideoOutputDeps(
    packages?: readonly string[],
  ): Promise<InstallResult> {
    return handleInstallVideoOutputDepsAction(packages, {
      setVideoBusyLabel,
      setVideoRuntimeStatus,
      setError,
    });
  }

  async function handleDeleteVideoOutput(artifactId: string) {
    if (!(await confirmDeleteOutput("clip"))) return;
    setError(null);
    try {
      const { outputs } = await deleteVideoOutput(artifactId);
      setVideoOutputs(outputs);
      setVideoOutputsLoad("ready");
      // If the user just deleted the clip currently rendered in the modal,
      // clear it. If the modal has nothing left to show and isn't busy,
      // close it so we don't leave an empty shell on screen.
      if (videoGenerationArtifact?.artifactId === artifactId) {
        setVideoGenerationArtifact((current) => (current?.artifactId === artifactId ? null : current));
        if (showVideoGenerationModal && !videoBusy) {
          setShowVideoGenerationModal(false);
        }
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : i18next.t("studio:runErrors.videoDelete", { defaultValue: "Could not delete video output." }));
    }
  }

  // ── Navigation helpers ──────────────────────────────────────
  function openVideoStudio(modelId?: string) {
    if (modelId) setSelectedVideoModelId(modelId);
    setActiveTab("video-studio");
    setError(null);
  }

  return {
    videoCatalog,
    videoCatalogSettled,
    videoCatalogWithLatest,
    latestVideoDiscoverResults,
    videoDiscoverTaskFilter,
    setVideoDiscoverTaskFilter,
    videoDiscoverSort,
    setVideoDiscoverSort,
    videoDiscoverSearchInput,
    setVideoDiscoverSearchInput,
    selectedVideoModelId,
    setSelectedVideoModelId,
    videoPrompt,
    setVideoPrompt,
    videoNegativePrompt,
    videoStartImage,
    setVideoStartImage,
    videoEndImage,
    setVideoEndImage,
    videoLipSync,
    setVideoLipSync,
    setVideoNegativePrompt,
    videoSeedInput,
    setVideoSeedInput,
    videoUseRandomSeed,
    setVideoUseRandomSeed,
    videoWidth,
    setVideoWidth,
    videoHeight,
    setVideoHeight,
    videoNumFrames,
    setVideoNumFrames,
    videoFps,
    setVideoFps,
    videoSteps,
    setVideoSteps,
    videoGuidance,
    setVideoGuidance,
    videoUseNf4,
    setVideoUseNf4,
    videoEnableLtxRefiner,
    setVideoEnableLtxRefiner,
    videoCfgDecay,
    videoCacheStrategy,
    setVideoCacheStrategy,
    videoCacheRelL1Thresh,
    setVideoCacheRelL1Thresh,
    setVideoCfgDecay,
    videoPreviewVae,
    setVideoPreviewVae,
    videoFp8LayerwiseCasting,
    setVideoFp8LayerwiseCasting,
    videoStgScale,
    setVideoStgScale,
    videoFastPreview,
    setVideoFastPreview,
    videoRuntimeStatus,
    videoBusyLabel,
    videoBusy,
    showVideoGenerationModal,
    setShowVideoGenerationModal,
    videoGenerationStartedAt,
    videoGenerationError,
    videoGenerationCancelled,
    videoGenerationCancelling,
    videoGenerationArtifact,
    videoGenerationRunInfo,
    activeVideoDownloads,
    videoOutputs,
    videoOutputsLoad,
    // Computed
    selectedVideoVariant,
    selectedVideoFamily,
    loadedVideoVariant,
    selectedVideoLoaded,
    videoRuntimeLoadedDifferentModel,
    installedVideoVariants,
    // Handlers
    refreshVideoData,
    refreshVideoOutputs,
    handleVideoDownload,
    handleCancelVideoDownload,
    handleDeleteVideoDownload,
    handlePreloadVideoModel,
    handleUnloadVideoModel,
    handleVideoGenerate,
    handleCancelVideoGeneration,
    handleDeleteVideoOutput,
    handleInstallVideoOutputDeps,
    handleInstallVideoGpuRuntime,
    mlxVideoStatus,
    installingMlxVideo,
    refreshMlxVideoStatus,
    handleInstallMlxVideo,
    ltx2Install,
    openVideoStudio,
    gpuBundleJob,
  };

  async function refreshMlxVideoStatus(): Promise<void> {
    return refreshMlxVideoStatusAction(setMlxVideoStatus);
  }

  async function handleInstallMlxVideo(): Promise<InstallResult> {
    const result = await handleInstallMlxVideoAction({
      setInstallingMlxVideo,
      setMlxVideoStatus,
      setError,
    });
    // The catalogue marks the rows whose engine is missing: read it again.
    if (result.ok) void refreshVideoData();
    return result;
  }
}
