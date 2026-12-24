/**
 * B1662: the last fixed English texts. What recognised an error by its words tells it by its name now, and the values
 * that are compared stay English and are translated where they are shown.
 */
import i18next from "i18next";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { afterAll, afterEach, beforeAll, describe, expect, it, vi } from "vitest";

const { loadModel, getWorkspace, runBenchmark } = vi.hoisted(() => ({ loadModel: vi.fn(), getWorkspace: vi.fn(), runBenchmark: vi.fn() }));
vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));
vi.mock("../api", async (original) => ({ ...(await original<object>()), loadModel, getWorkspace, runBenchmark }));

// The model details are shown open, where the busy line is.
vi.mock("../features/chat/composerPopover", () => ({
  useComposerPopover: () => ({ open: true, setOpen: vi.fn(), close: vi.fn(), wrapRef: { current: null }, buttonRef: { current: null }, panelRef: { current: null }, panelStyle: {} }),
}));

import { RequestCancelledError, RequestTimeoutError, requestCancelledText, requestFailedText, requestTimeoutText } from "../api/requestErrors";
import { request as storyboardRequest } from "../api/storyboard";
import { performLoadModel } from "../app/loadModelAction";
import { emptyLaunchPreferences, emptyWorkspace } from "../defaults";
import { ChatModelControl } from "../features/chat/ChatModelControl";
import { modeCoveredByWarning, resolvedSpeculativeMode, runtimeOutcomeWarning, runtimeValueText } from "../features/chat/runtimeDetails";
import { SLASH_COMMANDS } from "../features/chat/slashCommands";
import { useBenchmarks } from "../hooks/useBenchmarks";
import { renderHook, stubPage } from "../hooks/__tests__/renderHook";
import { imageVariantToEntry } from "../components/models/adapters/image";
import { videoVariantToEntry } from "../components/models/adapters/video";
import type { GenerationMetrics, ImageModelVariant, LibraryItem, ModelVariant, VideoModelVariant } from "../types";
import { busyText } from "../utils/busyLabels";
import { findLibraryItemForVariant, libraryItemFormat } from "../utils/library";
import { isTransientNetworkError } from "../utils/runtime";
import { videoRuntimeErrorStatus } from "../utils/videos";

beforeAll(async () => {
  i18next.addResourceBundle("xx", "errors", { request: { timeout: "ZZ {path} {seconds}", cancelled: "ZZ halt", failed: "ZZ {status}" } }, true, true);
  i18next.addResourceBundle("xx", "common", { busyLine: { loadingModel: "ZZ load" } }, true, true);
  i18next.addResourceBundle("xx", "chat", {
    slashCommands: { clear: "ZZ clear" },
    runtimeValue: { noDraft: "ZZ no draft", off: "ZZ off" },
    runtimeWarning: { noDraft: "ZZ {requested}" },
  }, true, true);
  i18next.addResourceBundle("xx", "library", { size: { download: "ZZ {size} pull", unknown: "ZZ none" } }, true, true);
  await i18next.changeLanguage("xx");
});
afterAll(() => i18next.changeLanguage("en"));
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

const timeout = () => new RequestTimeoutError(requestTimeoutText("/api/models/load", 30_000));

describe("errors of requests in another language", () => {
  it("say their words in it, and keep the number a reader looks for", () => {
    expect(requestTimeoutText("/api/x", 30_000)).toBe("ZZ /api/x 30");
    expect(requestFailedText(409)).toContain("409");
  });

  it("a timeout is still a passing fault, and still a slow video runtime", () => {
    expect(isTransientNetworkError(timeout())).toBe(true);
    expect(videoRuntimeErrorStatus(timeout()).message).toContain("timed out after 30 seconds");
    expect(isTransientNetworkError(new Error("Request to /api/x timed out after 5s"))).toBe(true);
    expect(isTransientNetworkError(new Error("ZZ"))).toBe(false);
  });

  it("a storyboard request that timed out is a passing fault too", async () => {
    // Only the request itself is never answered: what `apiFetch` asks first (the token) is.
    vi.stubGlobal("fetch", vi.fn((url: string, init?: RequestInit) => String(url).includes("/api/storyboard/")
      ? new Promise((_resolve, reject) => init?.signal?.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError"))))
      : Promise.resolve(new Response("{}", { headers: { "Content-Type": "application/json" } }))));
    const failed = storyboardRequest("GET", "/api/storyboard/x", undefined, 50).catch((error: unknown) => error);
    const error = await failed as Error;
    expect(error.message).toBe("ZZ /api/storyboard/x 0");
    expect(isTransientNetworkError(error)).toBe(true);
  });

  it("a model load that timed out is waited for, not reported", async () => {
    vi.useFakeTimers();
    loadModel.mockRejectedValue(timeout());
    getWorkspace.mockResolvedValue({ ...emptyWorkspace, runtime: { ...emptyWorkspace.runtime, loadedModel: { ref: "org/tide" } } });
    const setError = vi.fn();
    const done = performLoadModel({ modelRef: "org/tide", modelName: "Tide" }, {
      setError, setBusyAction: vi.fn(), setLoadingModelName: vi.fn(), setWorkspace: vi.fn(), setActiveTab: vi.fn(),
      launchSettings: emptyLaunchPreferences, sanitizeSpeculativeForModel: () => ({ speculativeDecoding: false, treeBudget: 0 }),
    });
    await vi.advanceTimersByTimeAsync(3000);
    await expect(done).resolves.toMatchObject({ ok: true });
    expect(setError.mock.calls).toEqual([[null]]);
  });

  it("a benchmark wait that was cancelled is not an error", async () => {
    stubPage();
    runBenchmark.mockRejectedValue(new RequestCancelledError(requestCancelledText()));
    const setError = vi.fn();
    const hook = await renderHook(() => useBenchmarks(emptyWorkspace, vi.fn(), emptyLaunchPreferences, setError, vi.fn()));
    const { act } = await import("react-dom/test-utils");
    await act(() => hook.now.handleRunBenchmark({ model: "Tide", modelRef: "org/tide", source: "library", backend: "auto" } as never));
    expect(hook.now.benchmarkCancelOutcome).toEqual({ confirmed: false, modelUnloaded: false });
    expect(setError).not.toHaveBeenCalled();
    await hook.close();
  });
});

describe("values that are compared, in another language", () => {
  it("the busy line is shown translated, and its value is left for those who compare it", () => {
    expect(busyText("Loading model...")).toBe("ZZ load");
    expect(busyText("Unloading model…")).toBe("Unloading model…");
    const html = renderToStaticMarkup(createElement(ChatModelControl, {
      activeChat: undefined, activeThreadOptionKey: undefined, loadedModelRef: undefined, serverLoading: null,
      modelBusyLabel: "Loading model...", busy: true, warmModels: [], oneTurnOverride: null,
      onOneTurnOverrideChange: vi.fn(), onOpenModelSelector: vi.fn(), onLoadModel: vi.fn(), onUnloadModel: vi.fn(),
    }));
    expect(html).toContain("ZZ load");
    expect(html).not.toContain("Loading model...");
  });

  it("a requested speculative mode that did not run is warned of once", () => {
    const metrics = { speculativeDecoding: false, requestedSpeculativeDecoding: true, runtimeNote: "no compatible draft model found" } as unknown as GenerationMetrics;
    const mode = resolvedSpeculativeMode(metrics);
    const warning = runtimeOutcomeWarning(metrics);
    expect(warning).toBe("ZZ DFlash");
    expect(modeCoveredByWarning(mode, warning)).toBe(true);
    expect(runtimeValueText(mode)).toBe("ZZ no draft");
    expect(runtimeValueText("Off")).toBe("ZZ off");
  });

  it("a model row shows the size alone, whatever the word beside it is", () => {
    const row = { id: "a", repo: "org/a", name: "A", sizeGb: 5.8, taskSupport: [], styleTags: [] };
    for (const entry of [imageVariantToEntry(row as unknown as ImageModelVariant), videoVariantToEntry(row as unknown as VideoModelVariant)]) {
      expect([entry.sizeLabel, entry.sizeTitle]).toEqual(["5.8 GB", "ZZ 5.8 GB pull"]);
    }
  });

  it("a library item of no known format still belongs to the row of its repository's model", () => {
    const item = { name: "Qwen3.5-4B", path: "/models/Qwen3.5-4B", format: "", sizeGb: 2 } as unknown as LibraryItem;
    const variant = { id: "v", name: "Qwen3.5 4B", repo: "org/Qwen3.5-4B-GGUF", format: "GGUF", quantization: "Q4_K_M" } as unknown as ModelVariant;
    expect(libraryItemFormat(item)).toBe("ZZ none");
    expect(findLibraryItemForVariant([item], variant)).toBe(item);
  });

  it("a slash command's line follows the language", () => {
    expect(SLASH_COMMANDS[0].description).toBe("ZZ clear");
  });
});
