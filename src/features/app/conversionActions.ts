/**
 * Model conversion flow handlers used by the App composition root.
 *
 * Pulls four handlers (prepareCatalogConversion, prepareLibraryConversion,
 * performConvertModel, pickConversionOutputDir) out of App.tsx so the
 * root file stays focused on top-level state wiring + render.
 *
 * Extracted as part of the v0.8.0 Phase 2c-10 refactor.
 */

import type { Dispatch, SetStateAction } from "react";
import i18next from "i18next";

import { convertModel as convertModelApi, getConversionStatus } from "../../api";
import { followProgress } from "../../hooks/useGenerationProgress";
import {
  findLibraryItemForVariant,
  libraryItemFormat,
  syncRuntime,
} from "../../utils";
import type {
  ConversionResult,
  LibraryItem,
  ModelVariant,
  TabId,
  WorkspaceData,
} from "../../types";


type ConversionDraft = {
  modelRef: string;
  path: string;
  hfRepo: string;
  outputPath: string;
  quantize: boolean;
  qBits: number;
  qGroupSize: number;
  dtype: string;
  /** Compare the converted model with the source after converting. */
  measureQuality: boolean;
};

type SetLastConversion = Dispatch<SetStateAction<ConversionResult | null>>;


export function prepareCatalogConversion(
  model: ModelVariant,
  deps: {
    convertibleLibrary: LibraryItem[];
    setConversionDraft: (draft: ConversionDraft) => void;
    setLastConversion: SetLastConversion;
    setActiveTab: (tab: TabId) => void;
  },
): void {
  const matchingItem = findLibraryItemForVariant(deps.convertibleLibrary, model);
  if (matchingItem) {
    prepareLibraryConversion(matchingItem, undefined, {
      setConversionDraft: deps.setConversionDraft,
      setLastConversion: deps.setLastConversion,
      setActiveTab: deps.setActiveTab,
    });
    return;
  }
  deps.setActiveTab("conversion");
  deps.setLastConversion(null);
}


export function prepareLibraryConversion(
  item: LibraryItem,
  resolvedPath: string | undefined,
  deps: {
    setConversionDraft: (draft: ConversionDraft) => void;
    setLastConversion: SetLastConversion;
    setActiveTab: (tab: TabId) => void;
  },
): void {
  const isGguf = libraryItemFormat(item).toUpperCase() === "GGUF";
  deps.setConversionDraft({
    modelRef: item.name,
    path: resolvedPath ?? item.path,
    hfRepo: isGguf ? "" : item.name,
    outputPath: "",
    quantize: true,
    qBits: 4,
    qGroupSize: 64,
    dtype: "float16",
    measureQuality: true,
  });
  deps.setLastConversion(null);
  deps.setActiveTab("conversion");
}


export async function performConvertModel(deps: {
  conversionDraft: ConversionDraft;
  setError: (msg: string | null) => void;
  setBusyAction: (label: string | null) => void;
  setConversionStartedAt: (value: number | null) => void;
  setConversionError: (msg: string | null) => void;
  setShowConversionModal: (visible: boolean) => void;
  setLastConversion: SetLastConversion;
  setWorkspace: (updater: (current: WorkspaceData) => WorkspaceData) => void;
  refreshWorkspace: (preferredChatId?: string) => Promise<unknown>;
  activeChatId: string;
}): Promise<void> {
  const {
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
  } = deps;
  const modelRef = conversionDraft.modelRef.trim();
  const path = conversionDraft.path.trim();
  const hfRepo = conversionDraft.hfRepo.trim();
  const outputPath = conversionDraft.outputPath.trim();
  if (!modelRef && !path) {
    setError(i18next.t("common:actionErrors.conversionSourceFirst", { defaultValue: "Enter a model reference or a local path before starting the conversion." }));
    return;
  }
  setBusyAction("Converting model...");
  setConversionStartedAt(Date.now());
  setConversionError(null);
  setShowConversionModal(true);
  try {
    const response = await convertModelApi({
      modelRef: modelRef || undefined,
      path: path || undefined,
      hfRepo: hfRepo || undefined,
      outputPath: outputPath || undefined,
      quantize: conversionDraft.quantize,
      qBits: conversionDraft.qBits,
      qGroupSize: conversionDraft.qGroupSize,
      dtype: conversionDraft.dtype,
      measureQuality: conversionDraft.measureQuality,
    });
    setLastConversion(response.conversion);
    setWorkspace((current) =>
      syncRuntime({ ...current, library: response.library }, response.runtime),
    );
    await refreshWorkspace(activeChatId || undefined);
  } catch (actionError) {
    const message = actionError instanceof Error ? actionError.message : i18next.t("common:actionErrors.conversion", { defaultValue: "Failed to convert model." });
    setError(message);
    setConversionError(message);
  } finally {
    setBusyAction(null);
    setConversionStartedAt(null);
  }
}


/**
 * Shows the conversion that runs although this window did not start it: after a reload, or from another window (MS-15).
 * Its dialog comes back with Cancel, and then with the result. Answers when there is nothing (more) to follow.
 */
export async function followRunningConversion(deps: {
  /** Also the result of one that has ended. */
  showFinished: boolean;
  conversionDraft: ConversionDraft;
  setConversionDraft: (draft: ConversionDraft) => void;
  setError: (msg: string | null) => void;
  setConversionStartedAt: (value: number | null) => void;
  setConversionError: (msg: string | null) => void;
  setShowConversionModal: (visible: boolean) => void;
  setLastConversion: SetLastConversion;
  refreshWorkspace: (preferredChatId?: string) => Promise<unknown>;
  activeChatId: string;
}): Promise<void> {
  const status = await getConversionStatus().catch(() => null);
  if (!status?.job) return;
  const { request, conversion, error } = status.job;
  if (conversion || error) {
    // It ended while no window waited for it. A source picked meanwhile keeps its own figures.
    if (conversion && deps.showFinished && !deps.conversionDraft.path) deps.setLastConversion(conversion);
    return;
  }
  deps.setConversionDraft({
    modelRef: request.modelRef ?? "",
    path: request.path ?? "",
    hfRepo: request.hfRepo ?? "",
    outputPath: request.outputPath ?? "",
    quantize: request.quantize ?? true,
    qBits: request.qBits ?? 4,
    qGroupSize: request.qGroupSize ?? 64,
    dtype: request.dtype ?? "float16",
    measureQuality: request.measureQuality ?? false,
  });
  deps.setLastConversion(null);
  deps.setConversionError(null);
  deps.setConversionStartedAt(Date.now() - status.progress.elapsedSeconds * 1000);
  deps.setShowConversionModal(true);
  await new Promise<void>((resolve) => {
    const stop = followProgress({
      read: getConversionStatus,
      intervalMs: 1000,
      restWhileHidden: false,
      onSnapshot: ({ job }) => {
        if (job && !job.conversion && !job.error) return;
        stop();
        if (job?.conversion) deps.setLastConversion(job.conversion);
        else if (job?.error) {
          deps.setError(job.error);
          deps.setConversionError(job.error);
        } else deps.setShowConversionModal(false); // the backend was restarted: nobody knows how it ended
        deps.setConversionStartedAt(null);
        resolve();
      },
    });
  });
  await deps.refreshWorkspace(deps.activeChatId || undefined);
}


export async function pickConversionOutputDir(deps: {
  conversionSource: { name?: string } | null;
  setError: (msg: string | null) => void;
  updateConversionDraft: (field: "outputPath", value: string) => void;
}): Promise<void> {
  const { conversionSource, setError, updateConversionDraft } = deps;
  try {
    const { invoke: tauriInvoke } = await import("@tauri-apps/api/core");
    const picked = await tauriInvoke<string | null>("pick_directory");
    if (picked) {
      const suggested = conversionSource?.name
        ? `${picked.replace(/\/$/, "")}/${conversionSource.name.replace(/[^\w.-]/g, "-")}-mlx`
        : picked;
      updateConversionDraft("outputPath", suggested);
    }
  } catch (err) {
    setError(err instanceof Error ? err.message : i18next.t("common:settingsTab.directoryPickerFailed", { defaultValue: "Could not open the directory picker." }));
  }
}
