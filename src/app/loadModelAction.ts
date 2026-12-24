import i18next from "i18next";
import { getWorkspace, loadModel } from "../api";
import type { LaunchPreferences, LoadModelActionResult, WorkspaceData } from "../types";
import type { TabRequest } from "../constants";
import { isRequestTimeout } from "../api/requestErrors";
import { syncRuntime } from "../utils";
import type { LoadModelPayload } from "./context";
import { moeCpuLayersForLoad } from "../components/MoeOffloadField";

type Dispatch<T> = (value: T | ((current: T) => T)) => void;

export interface LoadModelDeps {
  setError: (msg: string | null) => void;
  setBusyAction: (label: string | null) => void;
  /** The model a load started in this window is for. The workspace says which only when it is read again. */
  setLoadingModelName: Dispatch<string | null>;
  setWorkspace: Dispatch<WorkspaceData>;
  setActiveTab: (request: TabRequest) => void;
  launchSettings: LaunchPreferences;
  sanitizeSpeculativeForModel: (params: {
    backend: string;
    modelRef: string;
    canonicalRepo?: string | null;
    modelName: string;
    speculativeDecoding: boolean;
    treeBudget: number;
  }) => { speculativeDecoding: boolean; treeBudget: number };
}

/** The chats in it are rows without their messages: this window's own stay. */
const keepChats = (ws: WorkspaceData) => (current: WorkspaceData) => ({ ...ws, chatSessions: current.chatSessions });

/** Load a model into the runtime; polls the workspace when the request times out. */
export async function performLoadModel(
  payload: LoadModelPayload,
  deps: LoadModelDeps,
): Promise<LoadModelActionResult> {
  const {
    setError, setBusyAction, setLoadingModelName, setWorkspace, setActiveTab,
    launchSettings, sanitizeSpeculativeForModel,
  } = deps;
  setError(null);
  setBusyAction(payload.busyLabel ?? "Loading model...");
  const loadingName = payload.modelName ?? payload.modelRef;
  setLoadingModelName(loadingName);
  const loadFailed = (reason: string) =>
    i18next.t("common:actionErrors.modelLoad", { defaultValue: "Failed to load {name}: {reason}", name: loadingName, reason });
  try {
    const sanitizedSpeculative = sanitizeSpeculativeForModel({
      backend: payload.backend ?? "auto",
      modelRef: payload.modelRef,
      canonicalRepo: payload.canonicalRepo ?? undefined,
      modelName: payload.modelName ?? payload.modelRef,
      speculativeDecoding: payload.speculativeDecoding ?? launchSettings.speculativeDecoding,
      treeBudget: payload.treeBudget ?? launchSettings.treeBudget,
    });
    const loadPayload = {
      modelRef: payload.modelRef,
      modelName: payload.modelName,
      canonicalRepo: payload.canonicalRepo ?? undefined,
      source: payload.source ?? "catalog",
      backend: payload.backend ?? "auto",
      path: payload.path,
      cacheBits: payload.cacheBits ?? launchSettings.cacheBits,
      fp16Layers: payload.fp16Layers ?? launchSettings.fp16Layers,
      fusedAttention: payload.fusedAttention ?? launchSettings.fusedAttention,
      cacheStrategy: payload.cacheStrategy ?? launchSettings.cacheStrategy,
      fitModelInMemory: payload.fitModelInMemory ?? launchSettings.fitModelInMemory,
      contextTokens: payload.contextTokens ?? launchSettings.contextTokens,
      speculativeDecoding: sanitizedSpeculative.speculativeDecoding,
      treeBudget: sanitizedSpeculative.treeBudget,
      kvBudget: payload.kvBudget ?? launchSettings.kvBudget,
      moeCpuLayers: moeCpuLayersForLoad(launchSettings, payload.modelRef),
      vision: payload.vision ?? launchSettings.vision ?? false,
    };

    let loadSucceeded = false;
    let loadErrorMessage: string | null = null;
    let loadedRuntime: LoadModelActionResult["runtime"];
    try {
      const runtime = await loadModel(loadPayload);
      setWorkspace((current) => syncRuntime(current, runtime));
      loadSucceeded = true;
      loadedRuntime = runtime;
    } catch (loadErr) {
      loadErrorMessage = loadErr instanceof Error ? loadErr.message : String(loadErr);
      // If the error is a definitive failure (server returned 500, backend
      // unavailable, etc.), show it immediately — don't poll for 15 minutes.
      // Only poll when the error looks like a timeout (the load may still be
      // progressing in the background).
      const isTimeout = isRequestTimeout(loadErr) || /timed?\s*out|timeout|abort/i.test(loadErrorMessage);
      if (isTimeout) {
        for (let attempt = 0; attempt < 450; attempt++) {
          await new Promise((r) => setTimeout(r, 2000));
          try {
            const ws = await getWorkspace();
            if (ws.runtime.loadedModel?.ref === payload.modelRef || ws.runtime.loadedModel?.runtimeTarget === payload.path) {
              setWorkspace(keepChats(ws));
              loadSucceeded = true;
              loadErrorMessage = null;
              loadedRuntime = ws.runtime;
              break;
            }
            if (ws.server.loading) { setWorkspace(keepChats(ws)); continue; }
            break;
          } catch { /* backend unreachable */ }
        }
        if (loadSucceeded) {
          // Let the shared success path below refresh the workspace and tab state.
        }
      }
    }

    if (loadSucceeded) {
      // Not waited for: reading it all takes seconds, and the model is ready for the message that waits for it. The
      // reply to that message may end before this is read, so the chats stay as they are here.
      void getWorkspace()
        .then((ws) => setWorkspace(keepChats(ws)))
        .catch(() => undefined);
      if (payload.nextTab) setActiveTab(payload.nextTab);
      return { ok: true, runtime: loadedRuntime };
    } else {
      const detail = loadErrorMessage || i18next.t("common:actionErrors.modelLoadNoReason", { defaultValue: "The model could not be loaded. Check the server logs for details." });
      // Cancel load, or another model loaded instead, here or in another window: that is what was asked for, not an error.
      if (!/^(Model load cancelled|A newer load request replaced)/.test(detail)) setError(loadFailed(detail));
      return { ok: false, error: detail };
    }
  } catch (actionError) {
    const detail = actionError instanceof Error ? actionError.message : i18next.t("common:actionErrors.unknown", { defaultValue: "Unknown error" });
    console.error("[handleLoadModel] Load failed for", payload.modelRef, "—", detail, actionError);
    setError(loadFailed(detail));
    return { ok: false, error: detail };
  } finally {
    setBusyAction(null);
    // Another model picked meanwhile is loading now: its name stays.
    setLoadingModelName((now) => (now === loadingName ? null : now));
  }
}
