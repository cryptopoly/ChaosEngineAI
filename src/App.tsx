import { useCallback, useEffect, useMemo, useRef, useState, type CSSProperties } from "react";
import { useTranslation } from "react-i18next";
import {
  checkBackend,
  cancelConversion,
  convertModel,
  getTauriBackendInfo,
  getVoiceRuntime,
  saveVoiceSettings,
  resolveApiToken,
  updateSession,
  updateSettings as updateSettingsApi,
} from "./api";
import { FirstLaunchLocaleBanner } from "./components/FirstLaunchLocaleBanner";
import { emptyLaunchPreferences } from "./defaults";
import { TermsGate } from "./features/terms/TermsOfUse";
import { TERMS_VERSION } from "./features/terms/termsLogic";
import { changeLocale, normaliseLocale, SUPPORTED_LOCALES, type SupportedLocale } from "./i18n";
import {
  performConvertModel,
  pickConversionOutputDir,
  prepareCatalogConversion as prepareCatalogConversionAction,
  prepareLibraryConversion as prepareLibraryConversionAction,
} from "./features/app/conversionActions";
import { performDeleteModel, performUnloadModel } from "./features/app/modelActions";
import { threadPatchFromOption, threadPatchFromVariant } from "./features/app/variantPayloads";
import { } from "./components/LaunchModal";
import { } from "./components/runtimeSupport";
import { } from "./components/ImageGenerationModal";
import { } from "./components/VideoGenerationModal";
import { Sidebar } from "./components/Sidebar";
import { StartupProgressPanel } from "./components/StartupProgressPanel";
import { SubtabBar } from "./components/SubtabBar";
import { ErrorBoundary } from "./components/ErrorBoundary";
import { tabViewFor } from "./app/tabViews";
import { deriveModelSelections } from "./app/modelSelections";
import { WorkspaceHeader } from "./app/WorkspaceHeader";
import { StatusBanners } from "./app/StatusBanners";
import { EngineStoppedBanner } from "./features/chat/EngineStoppedBanner";
import { requestSettingsSection } from "./features/settings/settingsSection";
import { backendOfflineKind, shellReportsBackendDown } from "./app/backendOffline";
import { LaunchModalHost, GenerationModals } from "./app/AppModals";
import { FamilyDetailModal } from "./app/FamilyDetailModal";
import { DataDirRestartModal } from "./app/DataDirRestartModal";
import type { AppTabContext, LoadModelPayload } from "./app/context";
import { buildLibraryChatOptions } from "./app/libraryChatOptions";
import { performLoadModel } from "./app/loadModelAction";
import { useEndLoad } from "./app/useEndLoad";
import {
  normalizePreselectedKey,
  performConfirmLaunch,
  sanitizeSpeculativeForSystem,
  type SpeculativeParams,
} from "./app/launchActions";

import type { OpenRequest as VoiceOpenRequest } from "./features/voice/VoiceStudioTab";
import { VoiceProvider, type VoiceContextValue } from "./features/voice/VoiceContext";
import type {
  ChatSession,
  LibraryItem,
  LoadModelActionResult,
  ModelVariant,
  SidebarGroupId,
  TabId,
  VoiceRuntime,
} from "./types";
import type { ChatModelOption } from "./types/chat";
import { modelsAreaForTab, resolveTabRequest, tabs, visibleTabRequest } from "./constants";
import type { TabRequest } from "./constants";
import { HOME_STUDIO_ENABLED } from "./constants/features";
import { useLeadWaiting } from "./features/storyboard/lead/useLeadWaiting";
import { applyStoryboardNavigation, readReopenProjects, writeLastAppTab } from "./features/storyboard/projectRoute";
import { writeServerView } from "./features/server/serverView";
import type { ModelAvailabilityFilter, ModelsArea } from "./components/models/modelEntry";
import {
  firstDirectVariant,
  findVariantById,
  findVariantForReference,
  findLibraryItemForVariant,
  findCatalogVariantForLibraryItem,
  libraryItemBackend,
  inferHfRepoFromLocalPath,
  isChatLibraryItem,
  settingsDraftFromWorkspace,
  estimateParamsBFromDisk,
  previewModelControls,
  samePreviewModel,
  detectBitsPerWeight,
  isUnsavedEmptySession,
  isAppleSiliconHost,
} from "./utils";
import {
  useWorkspace,
  useModels,
  useChat,
  useImageState,
  useVideoState,
  useMusicState,
  useBenchmarks,
  useSettings,
  useSidebarPrefs,
  useUiScale,
  useThemeSync,
  useGpuStatus,
  useCudaTorchInstall,
  useDetailsWindowResize,
  useFileActions,
} from "./hooks";
import { useMtplxInstall } from "./hooks/useMtplxInstall";
import { isGpuBundleActive } from "./features/video/installActions";
import { useTensorfoldInstall } from "./hooks/useTensorfoldInstall";
import type { TensorfoldLaunchControls } from "./components/tensorfoldSupport";
import { pollWhileVisible } from "./utils/pollWhileVisible";
import { newStickyScroll, stickToBottom, updateStickyScroll, type StickyScroll } from "./utils/stickyScroll";

export default function App() {
  // FU-042: i18n hook — used for the workspace header tab label /
  // caption resolution and the first-launch locale banner.  Other
  // tab-level surfaces use their own ``useTranslation`` call to keep
  // this top-level component's dependency surface tight.
  const { t: tCommon } = useTranslation("common");
  // ── Workspace (core state) ─────────────────────────────────
  const ws = useWorkspace();
  const {
    workspace, setWorkspace,
    loading, loadingElapsedSeconds, backendOnline, setBackendOnline,
    tauriBackend, setTauriBackend,
    error, setError,
    busyAction, setBusyAction, busy,
    rebuildingLlama, rebuildOutput, setRebuildOutput,
    handleRebuildLlamaCpp,
    refreshWorkspace,
  } = ws;

  // A reload while in Projects comes back there (the open project and tab come from its own route); every
  // other tab starts on the dashboard as before.
  const [activeTab, setActiveTabState] = useState<TabId>(() => (HOME_STUDIO_ENABLED && readReopenProjects() ? "storyboard" : "dashboard"));
  useEffect(() => writeLastAppTab(activeTab), [activeTab]);
  // Availability filter of each area's Models page (FU-129). Lives here so
  // it survives tab switches and so a navigation can preset it.
  const [modelsAvailability, setModelsAvailability] = useState<Record<ModelsArea, ModelAvailabilityFilter>>({
    chat: "all",
    image: "all",
    video: "all",
    music: "all",
    voice: "all",
  });
  const setAreaAvailability = useCallback((area: ModelsArea, value: ModelAvailabilityFilter) => {
    setModelsAvailability((previous) => (previous[area] === value ? previous : { ...previous, [area]: value }));
  }, []);
  const sidebarPrefs = useSidebarPrefs();
  // Read through a ref so the tab setter keeps one identity; the effect moves off a tab the switch just hid.
  const showExperimentalRef = useRef(sidebarPrefs.showExperimentalTabs);
  showExperimentalRef.current = sidebarPrefs.showExperimentalTabs;
  useEffect(() => {
    setActiveTabState((current) => visibleTabRequest(current, sidebarPrefs.showExperimentalTabs));
  }, [sidebarPrefs.showExperimentalTabs]);
  // The one tab setter every caller gets. Old Discover / My Models ids
  // redirect to the area's Models page with a preset filter
  // (``constants/tabRedirects.ts``).
  const setActiveTab = useCallback((request: TabRequest) => {
    const navigation = resolveTabRequest(request);
    if (!navigation) return;
    // A tab behind "Show experimental tabs" opens the Dashboard while the switch is off.
    navigation.tab = visibleTabRequest(navigation.tab, showExperimentalRef.current);
    const area = modelsAreaForTab(navigation.tab);
    if (area && navigation.modelsPreset) setAreaAvailability(area, navigation.modelsPreset);
    if (navigation.storyboard) applyStoryboardNavigation(navigation.storyboard);
    if (navigation.serverView) writeServerView(navigation.serverView);
    setActiveTabState(navigation.tab);
  }, [setAreaAvailability]);
  const [apiToken, setApiToken] = useState<string | null>(null);
  const [voiceRuntime, setVoiceRuntime] = useState<VoiceRuntime | null>(null);
  const [voiceOpenRequest, setVoiceOpenRequest] = useState<VoiceOpenRequest | null>(null);
  const uiScalePrefs = useUiScale();
  const gpuStatus = useGpuStatus(backendOnline);
  const { i18n: i18nInstance } = useTranslation();

  // FU-042: hydrate the persisted locale from settings as soon as
  // ``getWorkspace`` resolves.  Boot-time ``initI18n`` only had the
  // navigator default; the saved ``settings.locale`` overrides it here
  // so the UI flips to the user's chosen language on cold start.
  useEffect(() => {
    if (loading) return;
    const persisted = ws.workspace.settings?.locale;
    if (!persisted || persisted === "system") return;
    const normalised = normaliseLocale(persisted) as SupportedLocale;
    if (!SUPPORTED_LOCALES.includes(normalised)) return;
    if (i18nInstance.language === normalised) return;
    void changeLocale(normalised);
  }, [loading, ws.workspace.settings?.locale, i18nInstance]);

  // Stronger control borders: on unless the saved setting is false (the default applies before settings load).
  const strongBorders = ws.workspace.settings?.strongControlBorders;
  useEffect(() => {
    if (strongBorders === false) document.documentElement.dataset.strongBorders = "off";
    else delete document.documentElement.dataset.strongBorders;
  }, [strongBorders]);

  // Colour theme (D0269): the page already carries the choice kept in this browser; the saved one is adopted here.
  useThemeSync(ws.workspace.settings?.theme);

  // ── Settings / Server / Preview ────────────────────────────
  const imgState = useImageState(
    backendOnline,
    setError,
    setActiveTab,
    workspace.runtime?.nativeBackends ? workspace.runtime.nativeBackends.nunchakuAvailable === true : null,
  );
  const videoState = useVideoState(backendOnline, setError, setActiveTab, isGpuBundleActive(imgState.gpuBundleJob));
  // Music reads its catalog, runtime and library only while the area is switched on.
  const musicState = useMusicState(backendOnline && HOME_STUDIO_ENABLED, setError, setActiveTab);
  const leadsWaiting = useLeadWaiting(backendOnline && HOME_STUDIO_ENABLED);
  // Music and Voice open on their studio once there is something to make with (a model, the voice pack).
  const voicePackInstalled = Boolean(voiceRuntime?.installed);
  const readyGroups = useMemo<ReadonlySet<SidebarGroupId>>(() => {
    const ready = new Set<SidebarGroupId>(musicState.readyGroups);
    if (voicePackInstalled) ready.add("voice");
    return ready;
  }, [musicState.readyGroups, voicePackInstalled]);
  const {
    mtplxJob,
    installingMtplx,
    handleInstallMtplx,
    refreshMtplxStatus,
  } = useMtplxInstall(async () => {
    await refreshWorkspace();
  });
  // TensorFold engine install. A finished install re-reads the workspace so
  // the launch settings see ``system.tensorfold.available`` at once.
  const {
    tensorfoldJob,
    installingTensorfold,
    handleInstallTensorfold,
    refreshTensorfoldStatus,
  } = useTensorfoldInstall(async () => {
    await refreshWorkspace();
  });

  const {
    installingCudaTorch,
    cudaTorchResult,
    cudaTorchRawResult,
    handleInstallCudaTorch,
  } = useCudaTorchInstall({
    onAfterInstall: async () => {
      // Both Studios subscribe to their own runtime probes via
      // useImageState / useVideoState; re-running them refreshes the
      // ``torchInstallWarning`` banner so it self-clears (or updates
      // with a new failure mode) without a backend restart.
      try {
        await imgState.refreshImageData();
      } catch {
        /* refresh is best-effort */
      }
      try {
        await videoState.refreshVideoData();
      } catch {
        /* refresh is best-effort */
      }
    },
  });
  const settings = useSettings(
    workspace, setWorkspace,
    backendOnline, setBackendOnline,
    tauriBackend, setTauriBackend,
    setError, setBusyAction,
    "", // activeChatId placeholder — will be patched below
    async (preferredChatId?: string) => { await refreshWorkspace(preferredChatId); },
    imgState.refreshImageData,
  );
  const {
    settingsDraft, setSettingsDraft,
    launchSettings, setLaunchSettings,
    preview, setPreview,
    previewControls, setPreviewControls,
    dataDirRestartPrompt, setDataDirRestartPrompt,
    conversionDraft, setConversionDraft,
    setLastConversion,
    serverModelKey, setServerModelKey,
    updateConversionDraft,
  } = settings;

  // ── Models (search, downloads) ─────────────────────────────
  const models = useModels(
    backendOnline,
    "", // activeChatId placeholder — patched below
    workspace.featuredModels,
    setError,
    async (preferredChatId?: string) => { await refreshWorkspace(preferredChatId); },
  );
  const {
    searchInput,
    searchResults,
    selectedFamilyId,
    selectedVariantId,
  } = models;

  // ── Derived model values ───────────────────────────────────
  const defaultChatVariant = firstDirectVariant(workspace.featuredModels);
  const activeFamilies = searchResults;
  const selectedFamily = activeFamilies.find((family) => family.id === selectedFamilyId) ?? activeFamilies[0] ?? null;
  const selectedVariant = findVariantById(activeFamilies, selectedVariantId) ?? (selectedFamily ? findVariantById([selectedFamily], selectedVariantId) : null);

  // ── Library state ──────────────────────────────────────────
  const chatLibrary = useMemo(() => workspace.library.filter(isChatLibraryItem), [workspace.library]);
  // Model the cache preview follows on the Chat Models page when it does
  // not show only the catalog (R18): the newest local model that matches
  // the page's search, as the old My Models tab did.
  const chatModelsLibraryVariant = useMemo(() => {
    const query = searchInput.trim().toLowerCase();
    const newest = chatLibrary
      .filter((item) => `${item.name} ${item.path} ${item.format} ${item.directoryLabel ?? ""}`.toLowerCase().includes(query))
      .sort((left, right) => {
        if (left.lastModified !== right.lastModified) return right.lastModified.localeCompare(left.lastModified);
        return right.sizeGb - left.sizeGb;
      })[0];
    return newest ? findCatalogVariantForLibraryItem(workspace.featuredModels, newest) : null;
  }, [chatLibrary, searchInput, workspace.featuredModels]);

  // ── Chat model options ─────────────────────────────────────
  const libraryChatOptions: ChatModelOption[] = buildLibraryChatOptions(chatLibrary, workspace.featuredModels, workspace.system);

  const threadModelOptions = libraryChatOptions;

  // ── Cache labels (needed early by useChat) ──────────────────
  const currentCacheLabel = launchSettings.cacheStrategy === "native"
    ? "Native f16"
    : `${launchSettings.cacheStrategy} ${launchSettings.cacheBits}-bit ${launchSettings.fp16Layers}+${launchSettings.fp16Layers}`;
  const launchCacheLabel = currentCacheLabel;
  const loadedModelCacheLabel = workspace.runtime.loadedModel
    ? workspace.runtime.loadedModel.cacheStrategy === "native"
      ? "Native f16"
      : `${workspace.runtime.loadedModel.cacheStrategy} ${workspace.runtime.loadedModel.cacheBits}-bit ${workspace.runtime.loadedModel.fp16Layers}+${workspace.runtime.loadedModel.fp16Layers}`
    : launchCacheLabel;

  const tensorfoldControls: TensorfoldLaunchControls = {
    info: workspace.system.tensorfold,
    onInstall: (extras) => void handleInstallTensorfold(extras),
    installing: installingTensorfold,
    job: tensorfoldJob,
  };

  function sanitizeSpeculativeForModel(params: SpeculativeParams) {
    return sanitizeSpeculativeForSystem(workspace.system, params);
  }

  // ── Load model handler (stays in App — cross-domain) ───────
  const [loadingModelName, setLoadingModelName] = useState<string | null>(null);
  async function handleLoadModel(payload: LoadModelPayload): Promise<LoadModelActionResult> {
    return performLoadModel(payload, {
      setError,
      setBusyAction,
      setLoadingModelName,
      setWorkspace,
      setActiveTab,
      launchSettings,
      sanitizeSpeculativeForModel,
    });
  }
  const [endingLoad, endLoad] = useEndLoad(loadingModelName !== null || workspace.server.loading !== null);

  // ── Chat ───────────────────────────────────────────────────
  const chat = useChat(
    workspace, setWorkspace,
    backendOnline, setBackendOnline,
    setError,
    launchSettings,
    setActiveTab,
    handleLoadModel,
    defaultChatVariant,
    threadModelOptions,
    currentCacheLabel,
    loadedModelCacheLabel,
    async (preferredChatId?: string) => { await refreshWorkspace(preferredChatId); },
    endLoad,
  );
  const {
    activeChatId, setActiveChatId,
    setThreadTitleDraft,
    chatBusySessionId,
    chatScrollRef,
    activeChat,
    sessionModelPayload,
    persistSessionChanges,
  } = chat;

  // ── Benchmarks ─────────────────────────────────────────────
  const benchmarks = useBenchmarks(
    workspace, setWorkspace,
    launchSettings,
    activeTab,
    setError, setBusyAction,
  );
  const {
    benchmarkDraft, setBenchmarkDraft,
    benchmarkModelKey, setBenchmarkModelKey,
    selectedBenchmark, compareBenchmark,
  } = benchmarks;

  // ── Remaining cross-domain state ───────────────────────────
  const [showConversionPicker, setShowConversionPicker] = useState(false);
  const [showConversionModal, setShowConversionModal] = useState(false);
  const [conversionError, setConversionError] = useState<string | null>(null);
  const [conversionStartedAt, setConversionStartedAt] = useState<number | null>(null);
  const [showRemoteTest, setShowRemoteTest] = useState(false);
  const [testModelId, setTestModelId] = useState<string | null>(null);

  // Launch modal
  const [pendingLaunch, setPendingLaunch] = useState<{ action: "chat" | "server" | "thread"; preselectedKey?: string } | null>(null);
  const [launchModelSearch, setLaunchModelSearch] = useState("");

  // The launch preview carries how much memory the loaded model gives back, so it is stale once that model changes.
  const loadedModelRef = workspace.runtime.loadedModel?.ref ?? null;
  const warmModelCount = workspace.runtime.warmModels?.length ?? 0;
  useEffect(() => {
    setPreviewControls((current) => ({ ...current }));
  }, [loadedModelRef, warmModelCount, setPreviewControls]);

  // ── Initial load side-effects (runs after useWorkspace resolves) ──
  // Sync initial payload into all hooks on first successful load
  useEffect(() => {
    if (loading) return;
    setPreview(workspace.preview);
    // The saved preferences omit fields the backend does not keep (speculative decoding, tree and KV budgets);
    // without the defaults under them those controls start undefined.
    setLaunchSettings({ ...emptyLaunchPreferences, ...workspace.settings.launchPreferences });
    setSettingsDraft(settingsDraftFromWorkspace(workspace.settings));
    setPreviewControls({
      bits: workspace.settings.launchPreferences.cacheBits,
      fp16Layers: workspace.settings.launchPreferences.fp16Layers,
      numLayers: workspace.preview.numLayers,
      numHeads: workspace.preview.numHeads,
      numKvHeads: workspace.preview.numKvHeads,
      hiddenSize: workspace.preview.hiddenSize,
      contextTokens: workspace.settings.launchPreferences.contextTokens,
      paramsB: workspace.preview.paramsB,
      strategy: workspace.settings.launchPreferences.cacheStrategy,
      modelPath: null,
      modelRepo: null,
      weightsGb: null,
      speculative: workspace.settings.launchPreferences.speculativeDecoding ?? emptyLaunchPreferences.speculativeDecoding,
      vision: workspace.settings.launchPreferences.vision ?? false,
    });
    setActiveChatId(workspace.chatSessions[0]?.id ?? "");
    setThreadTitleDraft(workspace.chatSessions[0]?.title ?? "");
    void imgState.refreshImageData();
    void videoState.refreshVideoData();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [loading]);

  // Backend polling
  const isModelLoading = workspace.server.loading !== null;
  const apiBaseOverride = Boolean(import.meta.env.VITE_CHAOSENGINE_API_BASE);
  const backendRestartComing = backendOfflineKind(tauriBackend, apiBaseOverride) === "restarting";
  useEffect(() => {
    // While the shell starts a dead backend again (B1410), look every second so the window follows it at once.
    const pollInterval = !backendOnline ? (backendRestartComing ? 1000 : 2500) : isModelLoading ? 2000 : 5000;
    // Rests while the window is hidden and looks at once when it shows again (D0277).
    return pollWhileVisible(() => {
      if ((busy || chatBusySessionId !== null) && !isModelLoading) return;
      void (async () => {
        // The shell knows at once when its sidecar died and whether it is being started again; then the
        // backend itself is not asked (on Windows a refused request takes about 2 s to fail).
        const shell = apiBaseOverride ? null : await getTauriBackendInfo(true);
        const online = shellReportsBackendDown(shell) ? false : await checkBackend();
        if (shell) setTauriBackend((current) => (JSON.stringify(current) === JSON.stringify(shell) ? current : shell));
        setBackendOnline(online);
        if (online) void refreshWorkspace(activeChatId || undefined, true);
      })();
    }, pollInterval);
  }, [activeChatId, apiBaseOverride, backendOnline, backendRestartComing, busy, isModelLoading, chatBusySessionId, refreshWorkspace, setBackendOnline, setTauriBackend]);

  // ── Cross-domain derived state ─────────────────────────────
  const nativeBackends = workspace.runtime.nativeBackends;
  // FU-056 follow-up: derive once, thread to surfaces that gate
  // Apple-Silicon-only affordances (MTPLX in launch settings, MLX-LM
  // install panels, mlx-video install rows). Reads platform/arch from
  // the system probe — falls to ``false`` on early paint before the
  // probe lands, which is the safe default (don't flash MLX UI).
  const isAppleSilicon = isAppleSiliconHost(workspace.system);
  const previewSavings = Math.max(0, preview.baselineCacheGb - preview.optimizedCacheGb);
  const conversionReady = Boolean(nativeBackends?.converterAvailable ?? workspace.system.mlxLmAvailable);
  const enabledDirectoryCount = (workspace.settings?.modelDirectories ?? []).filter((directory) => directory.enabled).length;
  const fileRevealLabel =
    workspace.system.platform === "Darwin" ? tCommon("fileReveal.finder", { defaultValue: "Show in Finder" }) :
    workspace.system.platform === "Windows" ? tCommon("fileReveal.explorer", { defaultValue: "Show in Explorer" }) : tCommon("fileReveal.files", { defaultValue: "Show in Files" });

  const {
    activeThreadOption,
    loadedModelOption,
    selectedServerOption,
    convertibleLibrary,
    conversionSource,
    conversionVariant,
    benchmarkOption,
  } = deriveModelSelections({
    workspace, chatLibrary, threadModelOptions, libraryChatOptions, activeChat,
    serverModelKey, benchmarkModelKey, benchmarkDraft, conversionDraft,
  });
  const serverOptionKeySignature = threadModelOptions.map((option) => option.key).join("|");
  const previewVariant =
    activeTab === "server"
      ? findVariantForReference(workspace.featuredModels, selectedServerOption?.modelRef ?? workspace.runtime.loadedModel?.ref, selectedServerOption?.model ?? workspace.runtime.loadedModel?.name) ??
        findVariantForReference(workspace.featuredModels, activeChat?.modelRef, activeChat?.model) ?? defaultChatVariant
      : activeTab === "chat-models" && modelsAvailability.chat !== "available"
        ? chatModelsLibraryVariant ?? findVariantForReference(workspace.featuredModels, activeChat?.modelRef, activeChat?.model) ?? defaultChatVariant
      : activeTab === "chat"
        ? findVariantForReference(workspace.featuredModels, activeChat?.modelRef, activeChat?.model) ??
          findVariantForReference(workspace.featuredModels, selectedServerOption?.modelRef ?? workspace.runtime.loadedModel?.ref, selectedServerOption?.model ?? workspace.runtime.loadedModel?.name) ?? defaultChatVariant
        : selectedVariant ?? findVariantForReference(workspace.featuredModels, activeChat?.modelRef, activeChat?.model) ?? defaultChatVariant;

  const bindingSettingsDirty =
    settingsDraft.preferredServerPort !== (workspace.settings?.preferredServerPort ?? 8876) ||
    settingsDraft.allowRemoteConnections !== (workspace.settings?.allowRemoteConnections ?? false);

  // ── Cross-domain effects ───────────────────────────────────

  useEffect(() => {
    let cancelled = false;
    if (!backendOnline) {
      setApiToken(null);
      return;
    }
    void resolveApiToken()
      .then((token) => {
        if (!cancelled) {
          setApiToken(token);
        }
      })
      .catch(() => {
        if (!cancelled) {
          setApiToken(null);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [backendOnline, tauriBackend?.apiBase, tauriBackend?.apiToken, workspace.server.port]);

  // Voice runtime — one-shot fetch when backend comes online.
  // Not polled aggressively; user can navigate to Voice Studio to refresh.
  const refreshVoiceRuntime = useCallback(() => {
    if (!backendOnline) return;
    void getVoiceRuntime()
      .then((rt) => setVoiceRuntime(rt))
      .catch(() => {});
  }, [backendOnline]);

  useEffect(() => {
    if (!backendOnline) {
      setVoiceRuntime(null);
      return;
    }
    refreshVoiceRuntime();
  }, [backendOnline, refreshVoiceRuntime]);

  const voiceContext = useMemo<VoiceContextValue>(
    () => ({
      runtime: voiceRuntime,
      platform: workspace.system.platform,
      refresh: refreshVoiceRuntime,
      saveSettings: async (patch) => {
        const settings = await saveVoiceSettings(patch);
        setVoiceRuntime((current) => (current ? { ...current, settings } : current));
      },
      openVoiceModels: () => void setActiveTab("voice-models"),
      openVoices: () => {
        setVoiceOpenRequest({ mode: "speak", nonce: Date.now() });
        void setActiveTab("voice-studio");
      },
    }),
    [voiceRuntime, workspace.system.platform, refreshVoiceRuntime, setActiveTab, setVoiceOpenRequest],
  );

  // Benchmark page: sync benchmarkDraft sliders -> previewControls
  useEffect(() => {
    if (activeTab !== "benchmarks") return;
    setPreviewControls((current) => {
      if (
        current.bits === benchmarkDraft.cacheBits &&
        current.fp16Layers === benchmarkDraft.fp16Layers &&
        current.contextTokens === benchmarkDraft.contextTokens &&
        current.strategy === benchmarkDraft.cacheStrategy
      ) return current;
      return {
        ...current,
        bits: benchmarkDraft.cacheBits,
        fp16Layers: benchmarkDraft.fp16Layers,
        contextTokens: benchmarkDraft.contextTokens,
        strategy: benchmarkDraft.cacheStrategy,
      };
    });
  }, [activeTab, benchmarkDraft.cacheBits, benchmarkDraft.fp16Layers, benchmarkDraft.contextTokens, benchmarkDraft.cacheStrategy, setPreviewControls]);

  // Sync previewVariant -> previewControls.paramsB + architecture
  // estimate. Bug surfaced 2026-05-05: this effect previously only
  // pushed paramsB and left numLayers / numHeads / numKvHeads /
  // hiddenSize at 0, which collapsed the Native f16 cache estimate
  // to ~0 bytes (kv_elements = num_layers * num_kv_heads * head_dim *
  // ctx — anything * 0 = 0) and made "Fits Easily" fire on models
  // that absolutely don't fit. Also pushed paramsB=0 cases through.
  const previewVariantPath = previewVariant ? findLibraryItemForVariant(chatLibrary, previewVariant)?.path ?? null : null;
  useEffect(() => {
    // While the launch modal is open it owns the preview (effect below);
    // closing it re-runs this so the tab's own model comes back.
    if (pendingLaunch || !previewVariant?.paramsB) return;
    const next = previewModelControls(
      previewVariant.paramsB, previewVariantPath, previewVariant.repo, previewVariant.sizeGb,
    );
    setPreviewControls((current) => (samePreviewModel(current, next) ? current : { ...current, ...next }));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pendingLaunch === null, previewVariant?.paramsB, previewVariant?.repo, previewVariant?.sizeGb, previewVariantPath, setPreviewControls]);

  // Sync serverModelKey when options change
  useEffect(() => {
    if (!threadModelOptions.length) { setServerModelKey(""); return; }
    setServerModelKey((current) => {
      if (threadModelOptions.some((option) => option.key === current)) return current;
      return loadedModelOption?.key ?? activeThreadOption?.key ?? threadModelOptions[0].key;
    });
  }, [activeThreadOption?.key, loadedModelOption?.key, serverOptionKeySignature, setServerModelKey]);

  // Sync benchmarkModelKey when options change
  useEffect(() => {
    if (!threadModelOptions.length) { setBenchmarkModelKey(""); return; }
    setBenchmarkModelKey((current) => {
      if (threadModelOptions.some((option) => option.key === current)) return current;
      const firstHealthy = chatLibrary.find((item) => !item.broken);
      if (firstHealthy) return `library:${firstHealthy.path}`;
      if (chatLibrary.length > 0) return `library:${chatLibrary[0].path}`;
      return activeThreadOption?.key ?? loadedModelOption?.key ?? threadModelOptions[0].key;
    });
  }, [activeThreadOption?.key, chatLibrary, loadedModelOption?.key, serverOptionKeySignature, setBenchmarkModelKey]);

  // Sync benchmarkDraft model fields
  useEffect(() => {
    if (!benchmarkOption) return;
    setBenchmarkDraft((current) => {
      if (current.modelRef === benchmarkOption.modelRef && current.source === benchmarkOption.source && current.backend === benchmarkOption.backend) return current;
      return { ...current, modelRef: benchmarkOption.modelRef, modelName: benchmarkOption.model, source: benchmarkOption.source, backend: benchmarkOption.backend, path: benchmarkOption.path ?? undefined };
    });
  }, [benchmarkOption?.key, setBenchmarkDraft]);

  // Auto-scroll chat: follow the stream until the user scrolls up (see
  // utils/stickyScroll). A new chat or a new message turns the follow on.
  const chatSticky = useRef<StickyScroll>(newStickyScroll());
  const lastMessageLength = activeChat?.messages[activeChat.messages.length - 1]?.text?.length ?? 0;
  useEffect(() => {
    if (activeTab !== "chat") return;
    const el = chatScrollRef.current;
    if (!el) return;
    const onScroll = () => { updateStickyScroll(el, chatSticky.current); };
    el.addEventListener("scroll", onScroll, { passive: true });
    return () => el.removeEventListener("scroll", onScroll);
  }, [activeTab, activeChat?.id, chatScrollRef]);
  useEffect(() => {
    chatSticky.current.stuck = true;
  }, [activeChat?.id, activeChat?.messages.length]);
  useEffect(() => {
    if (activeTab !== "chat") return;
    const handle = requestAnimationFrame(() => {
      const el = chatScrollRef.current;
      if (!el || !chatSticky.current.stuck) return;
      stickToBottom(el, chatSticky.current);
    });
    return () => cancelAnimationFrame(handle);
  }, [activeTab, activeChat?.id, activeChat?.messages.length, lastMessageLength, chatScrollRef]);
  // Tool calls, plan cards, job cards and media grow the thread without changing the reply text, so the
  // effect above missed them and the newest card sat below the fold. Follow any growth while the follow is on.
  useEffect(() => {
    if (activeTab !== "chat") return;
    const el = chatScrollRef.current;
    if (!el || typeof MutationObserver === "undefined") return;
    let handle = 0;
    const follow = () => {
      cancelAnimationFrame(handle);
      handle = requestAnimationFrame(() => {
        if (chatSticky.current.stuck) stickToBottom(el, chatSticky.current);
      });
    };
    const observer = new MutationObserver(follow);
    observer.observe(el, { childList: true, subtree: true, characterData: true });
    el.addEventListener("loadedmetadata", follow, true);
    el.addEventListener("load", follow, true);
    return () => {
      observer.disconnect();
      el.removeEventListener("loadedmetadata", follow, true);
      el.removeEventListener("load", follow, true);
      cancelAnimationFrame(handle);
    };
  }, [activeTab, activeChat?.id, chatScrollRef]);

  // Re-anchor previewControls when benchmark/conversion model changes
  useEffect(() => {
    let label = "", sizeGb = 0, paramsB = 0;
    let modelPath: string | null = null;
    let modelRepo: string | null = null;
    if (activeTab === "benchmarks" && benchmarkOption) {
      label = `${benchmarkOption.label} ${benchmarkOption.format ?? ""} ${benchmarkOption.quantization ?? ""}`;
      sizeGb = benchmarkOption.sizeGb ?? 0;
      paramsB = benchmarkOption.paramsB ?? 0;
      modelPath = benchmarkOption.path ?? null;
      modelRepo = benchmarkOption.canonicalRepo ?? null;
    } else if (activeTab === "conversion" && conversionSource) {
      label = `${conversionSource.name} ${conversionSource.format ?? ""}`;
      sizeGb = conversionSource.sizeGb ?? 0;
      paramsB = conversionVariant?.paramsB ?? 0;
      modelPath = conversionSource.path;
      modelRepo = conversionVariant?.repo ?? null;
    } else {
      return;
    }
    if (!paramsB && sizeGb) paramsB = estimateParamsBFromDisk(sizeGb, detectBitsPerWeight(label));
    if (!paramsB) return;
    const next = previewModelControls(paramsB, modelPath, modelRepo, sizeGb);
    setPreviewControls((current) => (samePreviewModel(current, next) ? current : { ...current, ...next }));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeTab, benchmarkOption?.key, conversionSource?.path, conversionVariant?.id]);

  // Launch modal: re-anchor preview to the model the modal has selected.
  // Mirrors LaunchModal's own option list and default (the first option when
  // nothing is preselected); Discover's Chat / Server buttons preselect a
  // ``catalog:`` key that only exists in the full option list.
  const launchModalOpen = pendingLaunch !== null;
  // The launch settings show the TensorFold and MTPLX installs. One that was running before this window opened is
  // read once, the first time the settings can be on screen (not at start, where nobody sees it).
  const launchSettingsReachable = launchModalOpen || activeTab === "benchmarks" || activeTab === "chat-compare"
    || activeTab === "html-challenge";
  const engineInstallsRead = useRef(false);
  useEffect(() => {
    if (!backendOnline) engineInstallsRead.current = false; // asked again once the backend is back
    if (!launchSettingsReachable || !backendOnline || engineInstallsRead.current) return;
    engineInstallsRead.current = true;
    void refreshTensorfoldStatus();
    if (isAppleSilicon) void refreshMtplxStatus();
  }, [launchSettingsReachable, backendOnline, isAppleSilicon, refreshTensorfoldStatus, refreshMtplxStatus]);
  useEffect(() => {
    if (!pendingLaunch) return;
    const key = pendingLaunch.preselectedKey;
    const preselectedIsCatalog = key?.startsWith("catalog:") ?? false;
    const options = preselectedIsCatalog || libraryChatOptions.length === 0 ? threadModelOptions : libraryChatOptions;
    const opt = key
      ? options.find((o) => o.key === key) ?? threadModelOptions.find((o) => o.key === key)
      : options[0];
    if (!opt) return;
    let paramsB = opt.paramsB ?? 0;
    if (!paramsB && opt.sizeGb) {
      const bpw = detectBitsPerWeight(`${opt.label} ${opt.format ?? ""} ${opt.quantization ?? ""}`);
      paramsB = estimateParamsBFromDisk(opt.sizeGb, bpw);
    }
    if (!paramsB) return;
    const repo = opt.canonicalRepo ?? (opt.modelRef.includes("/") ? opt.modelRef : null);
    const next = previewModelControls(paramsB, opt.path ?? null, repo, opt.sizeGb);
    setPreviewControls((current) => (samePreviewModel(current, next) ? current : { ...current, ...next }));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [launchModalOpen, pendingLaunch?.preselectedKey, libraryChatOptions, threadModelOptions]);

  // ── Cross-domain handlers ──────────────────────────────────

  async function handleLoadLibraryItem(item: LibraryItem, nextTab: TabId) {
    const canonicalRepo = inferHfRepoFromLocalPath(item.path);
    await handleLoadModel({
      modelRef: item.name,
      modelName: item.name,
      canonicalRepo,
      source: "library",
      backend: libraryItemBackend(item),
      path: item.path,
      nextTab,
    });
  }

  async function handleUnloadModel(ref?: string) {
    return performUnloadModel(ref, {
      setBusyAction,
      setError,
      setWorkspace,
      refreshWorkspace,
      activeChatId,
    });
  }

  async function handleUnloadWarmModel(ref: string) {
    await handleUnloadModel(ref);
  }

  function handleSelectServerModel(nextKey: string) {
    setServerModelKey(nextKey);
  }

  async function handleLoadServerModel() {
    if (!selectedServerOption) { setError("Choose a model for the server before loading it."); return; }
    await handleLoadModel({
      modelRef: selectedServerOption.modelRef,
      modelName: selectedServerOption.model,
      canonicalRepo: selectedServerOption.canonicalRepo,
      source: selectedServerOption.source,
      backend: selectedServerOption.backend,
      path: selectedServerOption.path ?? undefined,
      nextTab: "server",
    });
  }

  const { handleRevealPath, handleOpenFilePath, handleOpenExternalUrl } = useFileActions(backendOnline, setError);

  async function handleDeleteModel(item: LibraryItem) {
    return performDeleteModel(item, {
      setBusyAction,
      setError,
      setWorkspace,
      refreshWorkspace,
      activeChatId,
    });
  }

  function prepareCatalogConversion(model: ModelVariant) {
    return prepareCatalogConversionAction(model, {
      convertibleLibrary,
      setConversionDraft,
      setLastConversion,
      setActiveTab,
    });
  }

  function prepareLibraryConversion(item: LibraryItem, resolvedPath?: string) {
    return prepareLibraryConversionAction(item, resolvedPath, {
      setConversionDraft,
      setLastConversion,
      setActiveTab,
    });
  }

  async function handleConvertModel() {
    return performConvertModel({
      conversionDraft,
      setError,
      setBusyAction,
      setConversionStartedAt,
      setConversionError,
      setShowConversionModal,
      setLastConversion,
      setWorkspace,
      refreshWorkspace,
      activeChatId,
    });
  }

  async function handleCancelConversion() {
    try {
      await cancelConversion();
    } catch (cancelError) {
      setError(cancelError instanceof Error ? cancelError.message : "Could not cancel the conversion.");
    }
  }

  async function handlePickConversionOutputDir() {
    return pickConversionOutputDir({
      conversionSource,
      setError,
      updateConversionDraft,
    });
  }

  function threadPatchFromVariantLocal(variant: ModelVariant) {
    return threadPatchFromVariant(variant, {
      chatLibrary,
      launchSettings,
      launchCacheLabel,
      sanitizeSpeculativeForModel,
    });
  }

  async function handleApplyVariantToActiveThread(variant: ModelVariant) {
    if (!activeChat) return;
    await persistSessionChanges(activeChat.id, threadPatchFromVariantLocal(variant));
    setActiveTab("chat");
  }

  async function handleStartThreadWithVariant(variant: ModelVariant) {
    startThread(threadPatchFromVariantLocal(variant));
  }

  /** New thread for a local model that is not a catalogue row (Chat in a new thread on the Models page). */
  async function handleStartThreadWithOption(option: ChatModelOption) {
    startThread(threadPatchFromOption(option, { launchSettings, launchCacheLabel, sanitizeSpeculativeForModel }));
  }

  function startThread(patch: ReturnType<typeof threadPatchFromVariantLocal>) {
    const localSession: ChatSession = {
      id: `draft-${Date.now()}`,
      title: "New chat",
      pinned: false,
      messages: [],
      ...patch,
    };
    setWorkspace((current) => ({
      ...current,
      chatSessions: [
        localSession,
        ...current.chatSessions.filter((session) => !isUnsavedEmptySession(session)),
      ],
    }));
    setActiveChatId(localSession.id);
    setThreadTitleDraft(localSession.title);
    setActiveTab("chat");
  }

  function openModelSelector(action: "chat" | "server" | "thread", preselectedKey?: string) {
    setLaunchModelSearch("");
    const normalizedKey = normalizePreselectedKey(preselectedKey, {
      featuredModels: workspace.featuredModels,
      chatLibrary,
      threadModelOptions,
      loadedModelOption,
    });
    setPendingLaunch({ action, preselectedKey: normalizedKey });
  }

  async function confirmLaunch(selectedKey: string) {
    return performConfirmLaunch(selectedKey, {
      pendingLaunch,
      threadModelOptions,
      launchSettings,
      previewControls,
      featuredModels: workspace.featuredModels,
      activeChat,
      setPendingLaunch,
      setError,
      setActiveTab,
      handleStartThreadWithVariant,
      handleStartThreadWithOption,
      handleLoadModel,
      persistSessionChanges,
      sanitizeSpeculativeForModel,
    });
  }

  function copyText(text: string) {
    // SHELL-12: a failed copy says so instead of failing silently.
    navigator.clipboard.writeText(text).catch(() => {
      setError(tCommon("actions.copyFailed", { defaultValue: "Could not copy" }));
    });
  }

  const { handleDetailsToggle } = useDetailsWindowResize();

  // ── Tab context ────────────────────────────────────────────
  const ctx: AppTabContext = {
    workspace, backendOnline, tauriBackend, busy, busyAction, loadingModelName, endingLoad, endLoad, setError, refreshWorkspace, setActiveTab,
    imgState, videoState, musicState, models, chat, benchmarks, settings, sidebarPrefs, uiScalePrefs,
    mtplxJob, installingMtplx, handleInstallMtplx, tensorfoldControls,
    installingCudaTorch, cudaTorchRawResult, handleInstallCudaTorch,
    chatLibrary, libraryChatOptions, threadModelOptions, activeThreadOption, selectedServerOption,
    benchmarkOption, convertibleLibrary, conversionSource, conversionVariant,
    modelsAvailability, setAreaAvailability, nativeBackends, isAppleSilicon, enabledDirectoryCount,
    fileRevealLabel, conversionReady, launchCacheLabel, loadedModelCacheLabel,
    handleRevealPath, handleOpenFilePath, handleOpenExternalUrl, handleLoadModel, handleUnloadModel,
    handleUnloadWarmModel, handleDeleteModel, prepareCatalogConversion, prepareLibraryConversion,
    handleConvertModel, handleCancelConversion, handlePickConversionOutputDir, openModelSelector, handleDetailsToggle, copyText,
    conversionStartedAt, conversionError, showConversionPicker, setShowConversionPicker,
    showConversionModal, setShowConversionModal,
    apiToken, showRemoteTest, setShowRemoteTest, testModelId, setTestModelId,
    voiceRuntime, voiceOpenRequest, setVoiceOpenRequest, refreshVoiceRuntime,
  };

  // ── First-run terms of use ─────────────────────────────────
  const [termsBusy, setTermsBusy] = useState(false);
  const [termsError, setTermsError] = useState<string | null>(null);
  const acceptTerms = async () => {
    setTermsBusy(true);
    setTermsError(null);
    try {
      const saved = await updateSettingsApi({ termsAcceptedVersion: TERMS_VERSION });
      setWorkspace((current) => ({
        ...current,
        settings: {
          ...current.settings,
          termsAcceptedVersion: saved.settings.termsAcceptedVersion,
          termsAcceptedAt: saved.settings.termsAcceptedAt,
        },
      }));
    } catch (err) {
      setTermsError(err instanceof Error ? err.message : String(err));
    } finally {
      setTermsBusy(false);
    }
  };
  const quitApp = async () => {
    // Desktop build only; the web / dev build keeps the screen.
    try {
      const { exit } = await import("@tauri-apps/plugin-process");
      await exit(0);
    } catch {
      // Not running inside the desktop shell.
    }
  };

  // ── Tab content ────────────────────────────────────────────
  const ActiveView = tabViewFor(activeTab);
  const content = <ActiveView ctx={ctx} />;

  return (
    <div
      className="app-shell"
      style={{ "--ui-scale": uiScalePrefs.uiScale } as CSSProperties}
    >
      {/* The first Tab stop: past the sidebar, header and sub-tabs straight to the page (about 14 stops before). */}
      <a className="skip-link" href="#main-content">
        {tCommon("app.skipToContent", { defaultValue: "Skip to content" })}
      </a>
      {!loading ? (
        <TermsGate
          settings={workspace.settings}
          onAgree={() => void acceptTerms()}
          onQuit={() => void quitApp()}
          busy={termsBusy}
          error={termsError}
        />
      ) : null}
      <FirstLaunchLocaleBanner
        persistedLocale={workspace.settings?.locale}
        onPersistLocale={(locale) => {
          // Fire-and-forget — we don't await because the banner already
          // mutates the live i18n state via ``changeLocale`` and sets the
          // localStorage dismissal flag.  This PATCH only ensures the
          // choice survives a cold restart; a network failure here is
          // self-healing (the banner just re-appears next launch).
          void updateSettingsApi({ locale });
        }}
      />
      <Sidebar
        activeTab={activeTab}
        onTabChange={(tabId) => { setActiveTab(tabId); setError(null); }}
        platform={workspace.system.platform}
        appVersion={workspace.system.appVersion}
        backendOnline={backendOnline}
        engineLabel={workspace.runtime.engineLabel}
        loadedModelName={workspace.runtime.loadedModel?.name ?? null}
        activeGenerations={workspace.system.activeGenerations}
        mode={sidebarPrefs.mode}
        collapsedGroups={sidebarPrefs.collapsedGroups}
        keepAllOpen={sidebarPrefs.keepAllOpen}
        showExperimentalTabs={sidebarPrefs.showExperimentalTabs}
        leadsWaiting={leadsWaiting}
        onToggleGroupCollapsed={sidebarPrefs.toggleGroupCollapsed}
        lastChildByGroup={sidebarPrefs.lastChildByGroup}
        onRememberLastChild={sidebarPrefs.rememberLastChild}
        readyGroups={readyGroups}
        onOpenStatus={() => {
          if (!backendOnline) requestSettingsSection("diagnostics");
          setActiveTab(backendOnline ? "server" : "settings");
          setError(null);
        }}
      />


      <main className="workspace">
        <WorkspaceHeader activeTab={activeTab} onOpenTab={setActiveTab} />

        <StatusBanners
          gpuStatus={gpuStatus}
          cudaTorchResult={cudaTorchResult}
          installingCudaTorch={installingCudaTorch}
          handleInstallCudaTorch={handleInstallCudaTorch}
          error={error}
          onDismissError={() => setError(null)}
          rebuildingLlama={rebuildingLlama}
          handleRebuildLlamaCpp={handleRebuildLlamaCpp}
          rebuildOutput={rebuildOutput}
          setRebuildOutput={setRebuildOutput}
          backendOffline={!loading && !backendOnline}
          backendInfo={tauriBackend}
          onRestartBackend={() => void settings.handleRestartServer()}
          restartBusy={busy}
          engineStopped={chat.stoppedModel ? (
            <EngineStoppedBanner
              modelName={chat.stoppedModel.name}
              busy={busy}
              onLoadAgain={() => void chat.handleLoadStoppedModel()}
              onDismiss={chat.dismissStoppedModel}
            />
          ) : null}
        />

        {sidebarPrefs.mode === "tabs" ? (
          <SubtabBar
            activeTab={activeTab}
            onTabChange={(tabId) => { setActiveTab(tabId); setError(null); }}
            platform={workspace.system.platform}
            onRememberLastChild={sidebarPrefs.rememberLastChild}
            showExperimentalTabs={sidebarPrefs.showExperimentalTabs}
          />
        ) : null}

        <div className="workspace-content-frame" id="main-content" tabIndex={-1}>
          {loading ? (
            <StartupProgressPanel
              elapsedSeconds={loadingElapsedSeconds}
              backendOnline={backendOnline}
              tauriBackend={tauriBackend}
            />
          ) : (
            // FU-037: per-tab ErrorBoundary so an uncaught render error
            // in one tab no longer blanks the whole workspace. ``key``
            // is the active tab id so switching tabs unmounts the
            // boundary and gives the user a clean recovery path.
            <ErrorBoundary key={activeTab} scope={tabs.find((tab) => tab.id === activeTab)?.label ?? activeTab}>
              <VoiceProvider value={voiceContext}>{content}</VoiceProvider>
            </ErrorBoundary>
          )}
        </div>
      </main>
      <LaunchModalHost
        ctx={ctx}
        pendingLaunch={pendingLaunch}
        launchModelSearch={launchModelSearch}
        setPendingLaunch={setPendingLaunch}
        setLaunchModelSearch={setLaunchModelSearch}
        confirmLaunch={confirmLaunch}
      />
      <GenerationModals ctx={ctx} />
      <FamilyDetailModal ctx={ctx} />
      <DataDirRestartModal
        dataDirRestartPrompt={dataDirRestartPrompt}
        setDataDirRestartPrompt={setDataDirRestartPrompt}
        setBusyAction={setBusyAction}
        setBackendOnline={setBackendOnline}
        setError={setError}
        refreshWorkspace={refreshWorkspace}
        activeChatId={activeChatId}
      />
    </div>
  );
}
