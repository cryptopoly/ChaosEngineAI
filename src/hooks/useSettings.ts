import { isTauri } from "@tauri-apps/api/core";
import i18next from "i18next";
import { useEffect, useRef, useState } from "react";
import {
  getCachePreview,
  getTauriBackendInfo,
  restartManagedBackend,
  shutdownServer,
  stopManagedBackend,
  updateSettings,
  installPipPackage,
  runSystemInstall,
} from "../api";
import type { SystemInstallJob } from "../api";
import { emptyWorkspace, emptyLaunchPreferences, emptyPreview } from "../defaults";
import {
  settingsDraftFromWorkspace,
  syncStoppedBackend,
} from "../utils";
import { isKnownNonMacHost } from "../utils/platform";
import { planStrategyInstall } from "../constants/installRequests";
import { mergeSavedSettings, revertSettings } from "../features/settings/settingsPatch";
import { changedLaunchSettings } from "../components/launchSettingsSummary";
import type {
  ConversionResult,
  LaunchPreferences,
  ModelDirectoryChange,
  ModelDirectorySetting,
  PreviewMetrics,
  SettingsUpdateResponse,
  StrategyInstallLog,
  TauriBackendInfo,
  UpdateSettingsPayload,
  WorkspaceData,
} from "../types";
import type { DataDirRestartPrompt, SettingsDraft } from "../types/chat";

const stopFailed = () => i18next.t("common:actionErrors.serverStop", { defaultValue: "Failed to stop the API service." });
const restartFailed = () => i18next.t("common:actionErrors.serverRestart", { defaultValue: "Failed to restart the API service." });

export function useSettings(
  workspace: WorkspaceData,
  setWorkspace: React.Dispatch<React.SetStateAction<WorkspaceData>>,
  setBackendOnline: (online: boolean) => void,
  tauriBackend: TauriBackendInfo | null,
  setTauriBackend: (info: TauriBackendInfo | null) => void,
  setError: (msg: string | null) => void,
  setBusyAction: (action: string | null) => void,
  activeChatId: string,
  refreshWorkspace: (preferredChatId?: string) => Promise<unknown>,
  refreshImageData: () => Promise<void>,
) {
  const [settingsDraft, setSettingsDraft] = useState<SettingsDraft>(settingsDraftFromWorkspace(emptyWorkspace.settings));
  const [launchSettings, setLaunchSettings] = useState<LaunchPreferences>(emptyLaunchPreferences);
  const [preview, setPreview] = useState<PreviewMetrics>(emptyPreview);
  const [previewControls, setPreviewControls] = useState({
    bits: emptyLaunchPreferences.cacheBits,
    fp16Layers: emptyLaunchPreferences.fp16Layers,
    numLayers: emptyPreview.numLayers,
    numHeads: emptyPreview.numHeads,
    numKvHeads: emptyPreview.numKvHeads,
    hiddenSize: emptyPreview.hiddenSize,
    contextTokens: emptyLaunchPreferences.contextTokens,
    paramsB: emptyPreview.paramsB,
    strategy: emptyLaunchPreferences.cacheStrategy,
    modelPath: null as string | null,
    modelRepo: null as string | null,
    weightsGb: null as number | null,
    speculative: emptyLaunchPreferences.speculativeDecoding,
    vision: emptyLaunchPreferences.vision ?? false,
  });
  const [dataDirRestartPrompt, setDataDirRestartPrompt] = useState<DataDirRestartPrompt | null>(null);
  const [newDirectoryLabel, setNewDirectoryLabel] = useState("");
  const [newDirectoryPath, setNewDirectoryPath] = useState("");
  const [conversionDraft, setConversionDraft] = useState({
    modelRef: "",
    path: "",
    hfRepo: "",
    outputPath: "",
    quantize: true,
    qBits: 4,
    qGroupSize: 64,
    dtype: "float16",
    // Compare the converted model with the source after converting (perplexity on a short sample).
    measureQuality: true,
  });
  const [lastConversion, setLastConversion] = useState<ConversionResult | null>(null);
  const [serverModelKey, setServerModelKey] = useState("");
  const [installingPackage, setInstallingPackage] = useState<string | null>(null);
  const [installLogs, setInstallLogs] = useState<Record<string, StrategyInstallLog>>({});

  function installLabelFor(strategyId: string): string {
    const labels: Record<string, string> = {
      rotorquant: "RotorQuant",
      turboquant: "TurboQuant",
      triattention: "TriAttention",
      "dflash-mlx": "DFlash",
      dflash: "DFlash",
      chaosengine: "ChaosEngine",
    };
    return labels[strategyId] ?? strategyId;
  }

  function beginInstallLog(strategyId: string) {
    setInstallLogs((current) => ({
      ...current,
      [strategyId]: {
        strategyId,
        label: installLabelFor(strategyId),
        status: "running",
        startedAt: new Date().toLocaleString(),
        finishedAt: null,
        steps: [],
      },
    }));
  }

  function addInstallLogStep(strategyId: string, stepId: string, label: string, command: string) {
    setInstallLogs((current) => {
      const existing = current[strategyId] ?? {
        strategyId,
        label: installLabelFor(strategyId),
        status: "running" as const,
        startedAt: new Date().toLocaleString(),
        finishedAt: null,
        steps: [],
      };
      return {
        ...current,
        [strategyId]: {
          ...existing,
          status: "running",
          finishedAt: null,
          steps: [
            ...existing.steps,
            { id: stepId, label, command, status: "running", output: "" },
          ],
        },
      };
    });
  }

  function finishInstallLogStep(strategyId: string, stepId: string, status: "success" | "failed", output: string) {
    setInstallLogs((current) => {
      const existing = current[strategyId];
      if (!existing) return current;
      return {
        ...current,
        [strategyId]: {
          ...existing,
          steps: existing.steps.map((step) =>
            step.id === stepId ? { ...step, status, output } : step,
          ),
        },
      };
    });
  }

  /** A running step's output so far, with the elapsed time and the script's current step. */
  function updateInstallLogStep(strategyId: string, stepId: string, job: SystemInstallJob) {
    setInstallLogs((current) => {
      const existing = current[strategyId];
      if (!existing) return current;
      return {
        ...current,
        [strategyId]: {
          ...existing,
          steps: existing.steps.map((step) =>
            step.id === stepId
              ? { ...step, output: job.output, progress: { elapsedSeconds: job.elapsedSeconds, step: job.step } }
              : step,
          ),
        },
      };
    });
  }

  function finishInstallLog(strategyId: string, status: "success" | "failed") {
    setInstallLogs((current) => {
      const existing = current[strategyId];
      if (!existing) return current;
      return {
        ...current,
        [strategyId]: {
          ...existing,
          status,
          finishedAt: new Date().toLocaleString(),
        },
      };
    });
  }

  // Cache preview calculation
  useEffect(() => {
    const timeout = window.setTimeout(() => {
      void (async () => {
        const nextPreview = await getCachePreview(previewControls);
        setPreview(nextPreview);
      })();
    }, 220);
    return () => window.clearTimeout(timeout);
  }, [previewControls]);

  // Sync previewControls from launchSettings
  useEffect(() => {
    setPreviewControls((current) => {
      if (
        current.bits === launchSettings.cacheBits &&
        current.fp16Layers === launchSettings.fp16Layers &&
        current.contextTokens === launchSettings.contextTokens &&
        current.strategy === launchSettings.cacheStrategy &&
        current.speculative === launchSettings.speculativeDecoding &&
        current.vision === (launchSettings.vision ?? false)
      ) return current;
      return {
        ...current,
        bits: launchSettings.cacheBits,
        fp16Layers: launchSettings.fp16Layers,
        contextTokens: launchSettings.contextTokens,
        strategy: launchSettings.cacheStrategy,
        speculative: launchSettings.speculativeDecoding,
        vision: launchSettings.vision ?? false,
      };
    });
  }, [launchSettings.contextTokens, launchSettings.fp16Layers, launchSettings.cacheBits, launchSettings.cacheStrategy, launchSettings.speculativeDecoding, launchSettings.vision]);

  // The list of model folders is as the backend has it, with what another window changed, except while a change of
  // this one is on its way.
  const directoryChangesRef = useRef(0);
  useEffect(() => {
    const modelDirectories = workspace.settings?.modelDirectories;
    if (!modelDirectories || directoryChangesRef.current > 0) return;
    setSettingsDraft((current) => ({ ...current, modelDirectories }));
  }, [workspace.settings?.modelDirectories]);

  // The context the person chose, while a model that cannot take it holds it lower.
  const wantedContext = useRef<number | null>(null);
  function updateLaunchSetting<K extends keyof LaunchPreferences>(key: K, value: LaunchPreferences[K], heldFrom?: number) {
    if (key === "contextTokens") wantedContext.current = heldFrom === undefined ? null : wantedContext.current ?? heldFrom;
    setLaunchSettings((current) => ({ ...current, [key]: value }));
  }

  function updateConversionDraft<K extends keyof typeof conversionDraft>(key: K, value: (typeof conversionDraft)[K]) {
    setConversionDraft((current) => ({ ...current, [key]: value }));
  }

  // The last saved settings, for putting a refused change back (read when a save fails, not when it starts).
  const savedSettingsRef = useRef(workspace.settings);
  savedSettingsRef.current = workspace.settings;
  // Saves run one after another, so a later change never lands before an earlier one.
  const saveChainRef = useRef<Promise<unknown>>(Promise.resolve());

  /**
   * Save some settings now (SHELL-5, D0291: Settings save each change at once). Only the fields sent are taken
   * from the answer, so a field being typed in meanwhile is kept. Throws the refusal for the caller to show beside
   * the change; ``revert`` puts a refused list or folder change back to its saved value.
   */
  function saveSettingsPatch(patch: UpdateSettingsPayload, options: { revert?: boolean } = {}): Promise<SettingsUpdateResponse> {
    const run = async () => {
      try {
        const response = await updateSettings(patch);
        const saved = settingsDraftFromWorkspace(response.settings);
        setSettingsDraft((current) => mergeSavedSettings(current, saved, patch));
        setWorkspace((current) => ({ ...current, settings: response.settings }));
        // A changed model folder list changes the library.
        if (patch.modelDirectoryChange !== undefined) await refreshWorkspace(activeChatId || undefined);
        return response;
      } catch (err) {
        if (options.revert) {
          const saved = settingsDraftFromWorkspace(savedSettingsRef.current);
          setSettingsDraft((current) => revertSettings(current, saved, patch));
        }
        throw err;
      }
    };
    const next = saveChainRef.current.then(run, run);
    saveChainRef.current = next.catch(() => undefined);
    return next;
  }

  /** Sends one change of the list of model folders; ``shown`` is the list as it looks meanwhile. */
  async function changeModelDirectories(modelDirectoryChange: ModelDirectoryChange, shown?: ModelDirectorySetting[]) {
    directoryChangesRef.current += 1;
    if (shown) setSettingsDraft((current) => ({ ...current, modelDirectories: shown }));
    try {
      return await saveSettingsPatch({ modelDirectoryChange }, { revert: true });
    } finally {
      directoryChangesRef.current -= 1;
    }
  }

  /** For a load from Select model: the answer saves what its settings change in the saved ones, once it succeeded. */
  function launchSettingsKeeper(): () => Promise<void> {
    const used = { ...launchSettings, contextTokens: wantedContext.current ?? launchSettings.contextTokens };
    const changed = changedLaunchSettings(used, savedSettingsRef.current.launchPreferences);
    return async () => {
      if (!changed) return;
      try {
        await saveSettingsPatch({ launchPreferences: { ...savedSettingsRef.current.launchPreferences, ...changed } });
      } catch {
        setError(i18next.t("common:settingsTab.saveFailed", { defaultValue: "Failed to save settings." }));
      }
    };
  }

  function handleAddDirectory(): Promise<SettingsUpdateResponse> | undefined {
    const path = newDirectoryPath.trim();
    if (!path) {
      setError(i18next.t("common:actionErrors.folderPathFirst", { defaultValue: "Enter a directory path before adding it." }));
      return undefined;
    }
    // Both separators, so a typed Windows path is labelled by its last folder (as Browse does), not the whole path.
    const fallbackLabel = path.split(/[\\/]/).filter(Boolean).pop() || i18next.t("common:settingsTab.modelDirectories.customName", { defaultValue: "Custom directory" });
    return changeModelDirectories({ action: "add", label: newDirectoryLabel.trim() || fallbackLabel, path }).then((answer) => {
      // Only now, so that a refused path can be corrected; what was typed meanwhile stays.
      setNewDirectoryLabel((current) => (current === newDirectoryLabel ? "" : current));
      setNewDirectoryPath((current) => (current === newDirectoryPath ? "" : current));
      return answer;
    });
  }

  function handleToggleDirectory(directoryId: string) {
    const enabled = !settingsDraft.modelDirectories.find((directory) => directory.id === directoryId)?.enabled;
    return changeModelDirectories(
      { action: "update", id: directoryId, enabled },
      settingsDraft.modelDirectories.map((directory) => (directory.id === directoryId ? { ...directory, enabled } : directory)),
    );
  }

  function handleRemoveDirectory(directoryId: string) {
    return changeModelDirectories(
      { action: "remove", id: directoryId },
      settingsDraft.modelDirectories.filter((directory) => directory.id !== directoryId),
    );
  }

  function handleUpdateDirectoryPath(directoryId: string, nextPath: string) {
    return changeModelDirectories(
      { action: "update", id: directoryId, path: nextPath },
      settingsDraft.modelDirectories.map((directory) =>
        directory.id === directoryId ? { ...directory, path: nextPath, realPath: null } : directory,
      ),
    );
  }

  async function pickDirectory(currentPath?: string): Promise<string | null> {
    try {
      const { open } = await import("@tauri-apps/plugin-dialog");
      let defaultPath = currentPath?.trim() || undefined;
      if (!defaultPath) {
        try {
          const { homeDir } = await import("@tauri-apps/api/path");
          defaultPath = await homeDir();
        } catch { /* picker will open at its default */ }
      }
      const selected = await open({
        directory: true,
        multiple: false,
        title: i18next.t("common:settingsTab.pickModelDirectoryTitle", { defaultValue: "Select model directory" }),
        defaultPath,
      });
      return typeof selected === "string" && selected ? selected : null;
    } catch (err) {
      console.error("Folder picker failed", err);
      return null;
    }
  }

  /** The native folder picker; the chosen folder, or ``null`` when cancelled. Settings > Storage saves it. */
  async function pickFolder(): Promise<string | null> {
    try {
      const { invoke: tauriInvoke } = await import("@tauri-apps/api/core");
      return (await tauriInvoke<string | null>("pick_directory")) || null;
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : i18next.t("common:settingsTab.directoryPickerFailed", { defaultValue: "Could not open the directory picker." }),
      );
      return null;
    }
  }

  async function handleSaveSettings() {
    setBusyAction("Saving settings...");
    try {
      const prevSettings = workspace.settings ?? { preferredServerPort: 8876, allowRemoteConnections: false };
      const response = await updateSettings({
        preferredServerPort: settingsDraft.preferredServerPort,
        allowRemoteConnections: settingsDraft.allowRemoteConnections,
        requireApiAuth: settingsDraft.requireApiAuth,
        launchPreferences: launchSettings,
        remoteProviders: (settingsDraft.remoteProviders ?? []).map((p) => ({
          id: p.id,
          label: p.label,
          apiBase: p.apiBase,
          apiKey: p.apiKey ?? "",
          model: p.model,
        })),
        ...(settingsDraft.huggingFaceToken
          ? { huggingFaceToken: settingsDraft.huggingFaceToken }
          : {}),
        ...(settingsDraft.dataDirectory !== (workspace.settings?.dataDirectory ?? "")
          ? { dataDirectory: settingsDraft.dataDirectory }
          : {}),
        // Always send the per-modality overrides — empty string is a valid
        // "use the default" signal that the backend persists explicitly.
        ...(settingsDraft.imageOutputsDirectory !== (workspace.settings?.imageOutputsDirectory ?? "")
          ? { imageOutputsDirectory: settingsDraft.imageOutputsDirectory }
          : {}),
        ...(settingsDraft.videoOutputsDirectory !== (workspace.settings?.videoOutputsDirectory ?? "")
          ? { videoOutputsDirectory: settingsDraft.videoOutputsDirectory }
          : {}),
        // FU-042 — locale + clock-format always go on the wire, since
        // ``"system"`` is itself a meaningful persisted value and we
        // can't distinguish "no change" from "user explicitly picked
        // system" without a diff against the previous settings.
        ...(settingsDraft.locale !== (workspace.settings?.locale ?? "system")
          ? { locale: settingsDraft.locale }
          : {}),
        ...(settingsDraft.clockFormat !== (workspace.settings?.clockFormat ?? "system")
          ? { clockFormat: settingsDraft.clockFormat }
          : {}),
      });
      const settings = response.settings;
      // A save that went through clears the error an earlier refused save left on screen.
      setError(null);
      setSettingsDraft(settingsDraftFromWorkspace(settings));
      setLaunchSettings({ ...emptyLaunchPreferences, ...settings.launchPreferences });
      await refreshWorkspace(activeChatId || undefined);
      if (response.restartRequired) {
        setDataDirRestartPrompt({ migration: response.migrationSummary ?? null });
      }
      const restartRequired =
        settings.preferredServerPort !== prevSettings.preferredServerPort ||
        settings.allowRemoteConnections !== prevSettings.allowRemoteConnections;
      if (restartRequired && tauriBackend?.managedByTauri) {
        setBusyAction("Restarting server to apply changes...");
        const runtimeInfo = await restartManagedBackend();
        if (runtimeInfo) {
          setTauriBackend(runtimeInfo);
          if (runtimeInfo.started) {
            await refreshWorkspace(activeChatId || undefined);
            await refreshImageData();
            setError(null);
            setTauriBackend((await getTauriBackendInfo(true)) ?? runtimeInfo);
            setBackendOnline(true);
          }
        }
      }
    } catch (actionError) {
      setError(
        actionError instanceof Error
          ? actionError.message
          : i18next.t("common:settingsTab.saveFailed", { defaultValue: "Failed to save settings." }),
      );
    } finally {
      setBusyAction(null);
    }
  }

  async function handleStopServer() {
    setBusyAction("Stopping server...");
    try {
      // Prefer the Tauri command path whenever we're in the desktop shell,
      // NOT just when ``tauriBackend.managedByTauri`` is true. That flag is
      // ``false`` by default (in ``BackendRuntimeInfo::default()``) and only
      // flips to ``true`` after the Rust ``bootstrap()`` thread finishes.
      // If the user clicks Stop/Restart before the initial runtime_info
      // fetch returns with the updated state (or hits the backend during a
      // probe crash that blanks the cached state), the old logic fell into
      // the "web fallback" branch which just POSTs /api/server/shutdown and
      // then polls for a respawn that never happens. Using ``isTauri()``
      // lets Rust handle both managed and attached cases correctly.
      if (isTauri()) {
        const runtimeInfo = await stopManagedBackend();
        if (!runtimeInfo) throw new Error(stopFailed());
        setTauriBackend(runtimeInfo);
        setBackendOnline(false);
        setWorkspace((current) => syncStoppedBackend(current, runtimeInfo));
      } else {
        try { await shutdownServer(); } catch { /* Expected */ }
        setBackendOnline(false);
        setWorkspace((current) => syncStoppedBackend(current, null));
      }
    } catch (actionError) {
      setError(actionError instanceof Error ? actionError.message : stopFailed());
    } finally {
      setBusyAction(null);
    }
  }

  async function handleRestartServer() {
    setBusyAction("Restarting server...");
    try {
      // See handleStopServer: use isTauri() so a stale or not-yet-populated
      // managedByTauri flag doesn't trap us in the web-fallback path where
      // nothing re-spawns the Python sidecar.
      if (isTauri()) {
        const runtimeInfo = await restartManagedBackend();
        if (!runtimeInfo) throw new Error(restartFailed());
        setTauriBackend(runtimeInfo);
        // The Rust side already waits BACKEND_START_TIMEOUT (12 s) for the
        // port to respond, but on slow machines the backend may still be
        // finishing FastAPI init.  Retry a few times before giving up.
        let online = runtimeInfo.started;
        if (!online) {
          const { checkBackend } = await import("../api");
          for (let i = 0; i < 5; i++) {
            await new Promise((r) => setTimeout(r, 2000));
            online = await checkBackend();
            if (online) break;
          }
        }
        if (!online) {
          throw new Error(runtimeInfo.startupError ?? i18next.t("common:actionErrors.serverNotBack", { defaultValue: "The API service did not come back online." }));
        }
        await refreshWorkspace(activeChatId || undefined);
        await refreshImageData();
        setError(null);
        setTauriBackend((await getTauriBackendInfo(true)) ?? runtimeInfo);
        setBackendOnline(true);
      } else {
        try { await shutdownServer(); } catch { /* Expected */ }
        setBackendOnline(false);
        const { checkBackend } = await import("../api");
        let came_back = false;
        for (let i = 0; i < 15; i++) {
          await new Promise((r) => setTimeout(r, 2000));
          const online = await checkBackend();
          if (online) { came_back = true; break; }
        }
        if (came_back) {
          await refreshWorkspace(activeChatId || undefined);
          await refreshImageData();
          setError(null);
          setBackendOnline(true);
        } else {
          setError(i18next.t("common:actionErrors.serverStopped", { defaultValue: "Server was stopped. Please restart it manually, then it will reconnect." }));
        }
      }
    } catch (actionError) {
      setError(actionError instanceof Error ? actionError.message : restartFailed());
    } finally {
      setBusyAction(null);
    }
  }

  async function handleInstallPackage(request: string) {
    // "Update available" on the TurboQuant card rebuilds llama-server-turbo from the fork's newest commit.
    const { strategyId, buildTurbo } = planStrategyInstall(request, Boolean(workspace?.system?.llamaServerTurboPath));
    // Strategies that need the turbo binary (llama-server-turbo) for GGUF.
    const needsTurboBinary = strategyId === "turboquant";

    const pipPackageMap: Record<string, string> = {
      turboquant: "turboquant-mlx",
      triattention: "triattention",
      "dflash-mlx": "dflash-mlx",
      dflash: "dflash",
      // What ``dflashPackageFor`` asks for on a vLLM model: DFlash is part of vLLM.
      vllm: "vllm",
    };
    const pipCommandMap: Record<string, string> = {
      turboquant: "./.venv/bin/python3 -m pip install turboquant-mlx-full",
      triattention: "./.venv/bin/python3 -m pip install 'triattention @ git+https://github.com/WeianMao/triattention.git'",
      "dflash-mlx": "./.venv/bin/python3 -m pip install 'dflash-mlx @ git+https://github.com/bstnxbt/dflash-mlx.git@f825ffb268e50d531e8b6524413b0847334a14dd'",
      dflash: "./.venv/bin/python3 -m pip install dflash",
      vllm: "vLLM -> ~/.chaosengine/vllm-venv",
    };
    const pipName = pipPackageMap[strategyId];
    if (!pipName) {
      beginInstallLog(strategyId);
      const message = i18next.t("common:actionErrors.noInstaller", { defaultValue: "No installer is configured for {name}.", name: strategyId });
      addInstallLogStep(strategyId, "manual", i18next.t("runtime:installTerminal.step.noInstaller", { defaultValue: "No installer configured" }), strategyId);
      finishInstallLogStep(strategyId, "manual", "failed", message);
      finishInstallLog(strategyId, "failed");
      setError(message);
      return;
    }
    beginInstallLog(strategyId);
    setInstallingPackage(strategyId);
    setError(null);
    try {
      // If this strategy needs llama-server-turbo and it's not installed (or an update was asked for),
      // build it first (clones + compiles the TurboQuant fork).
      if (needsTurboBinary) {
        if (buildTurbo) {
          addInstallLogStep(strategyId, "llama-server-turbo", i18next.t("runtime:installTerminal.step.buildTurbo", { defaultValue: "Build llama-server-turbo" }), "./scripts/build-llama-turbo.sh");
          // Runs in the background and streams: a CUDA build takes well over 10 minutes.
          const turboResult = await runSystemInstall("llama-server-turbo", (job) =>
            updateInstallLogStep(strategyId, "llama-server-turbo", job));
          finishInstallLogStep(
            strategyId,
            "llama-server-turbo",
            turboResult.ok ? "success" : "failed",
            turboResult.output,
          );
          if (!turboResult.ok) {
            finishInstallLog(strategyId, "failed");
            // Cancel in the install terminal is the user's own stop, not an error to show.
            if (turboResult.status !== "cancelled") {
              setError(i18next.t("common:actionErrors.turboBuild", { defaultValue: "llama-server-turbo build failed: {reason}", reason: turboResult.output.slice(0, 300) }));
            }
            return;
          }
        }
      }

      // turboquant-mlx-full runs on MLX only: on Windows and Linux TurboQuant is the turbo binary alone (D0167).
      if (needsTurboBinary && isKnownNonMacHost(workspace?.system)) {
        await refreshWorkspace(activeChatId || undefined);
        finishInstallLog(strategyId, "success");
        return;
      }

      addInstallLogStep(strategyId, "pip", i18next.t("runtime:installTerminal.step.installPython", { defaultValue: "Install Python package" }), pipCommandMap[strategyId] ?? `./.venv/bin/python3 -m pip install ${pipName}`);
      const result = await installPipPackage(pipName);
      finishInstallLogStep(strategyId, "pip", result.ok ? "success" : "failed", result.output);
      if (result.ok) {
        await refreshWorkspace(activeChatId || undefined);
        finishInstallLog(strategyId, "success");
      } else {
        finishInstallLog(strategyId, "failed");
        setError(i18next.t("setup:messages.failed", { defaultValue: "Install failed: {reason}", reason: result.output.slice(0, 300) }));
      }
    } catch (err) {
      const message = err instanceof Error ? err.message : i18next.t("common:acceleratorCard.installFailed", { defaultValue: "Install failed" });
      addInstallLogStep(strategyId, "request", i18next.t("runtime:installTerminal.step.requestFailed", { defaultValue: "Install request failed" }), i18next.t("runtime:installTerminal.step.request", { defaultValue: "ChaosEngineAI install request" }));
      finishInstallLogStep(strategyId, "request", "failed", message);
      finishInstallLog(strategyId, "failed");
      setError(message);
    } finally {
      setInstallingPackage(null);
    }
  }

  return {
    settingsDraft,
    setSettingsDraft,
    launchSettings,
    setLaunchSettings,
    preview,
    setPreview,
    previewControls,
    setPreviewControls,
    dataDirRestartPrompt,
    setDataDirRestartPrompt,
    newDirectoryLabel,
    setNewDirectoryLabel,
    newDirectoryPath,
    setNewDirectoryPath,
    conversionDraft,
    setConversionDraft,
    lastConversion,
    setLastConversion,
    serverModelKey,
    setServerModelKey,
    installingPackage,
    installLogs,
    updateLaunchSetting,
    updateConversionDraft,
    handleAddDirectory,
    handleToggleDirectory,
    handleRemoveDirectory,
    handleUpdateDirectoryPath,
    pickDirectory,
    pickFolder,
    handleSaveSettings,
    saveSettingsPatch,
    launchSettingsKeeper,
    handleStopServer,
    handleRestartServer,
    handleInstallPackage,
  };
}
