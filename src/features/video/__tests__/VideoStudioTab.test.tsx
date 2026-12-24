import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { VideoModelVariant, VideoRuntimeStatus } from "../../../types";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));
const startSdcppInstall = vi.hoisted(() => vi.fn());
vi.mock("../../../api/sdcpp", () => ({ startSdcppInstall }));

import { CUDA_PC, MAC, makeVideoFamily, makeVideoVariant } from "../../../components/models/__tests__/videoFixtures";
import { LTX2_MISSING, SDCPP_INSTALLABLE, SDCPP_MISSING, SDCPP_STATUS } from "../../../components/models/__tests__/fixtures";
import { VideoStudioTab, type VideoStudioTabProps } from "../VideoStudioTab";
import { videoMenuItems } from "../videoMenu";
import { capacityLine, deviceLabel } from "../videoCapacity";
import { VIDEO_RUNTIME_UNREAD } from "../videoStudioStatus";
import { DEFAULT_VIDEO_NEGATIVE_PROMPT } from "../../../hooks/videoStateDefaults";
import { installSdcpp } from "../../../hooks/useSdcppInstall";
import { videoRuntimeErrorStatus } from "../../../utils";

const noop = () => undefined;
const NO_INSTALL = { ltx2Job: null, ltx2Status: null, installingLtx2: false, handleInstallLtx2: async () => undefined, refreshLtx2Status: async () => undefined };

function runtime(extra: Partial<VideoRuntimeStatus> = {}): VideoRuntimeStatus {
  return {
    activeEngine: "diffusers",
    realGenerationAvailable: true,
    message: "ready",
    device: "cuda",
    expectedDevice: "cuda",
    missingDependencies: [],
    deviceMemoryGb: 24,
    ...extra,
  };
}

function props(overrides: Partial<VideoStudioTabProps> = {}, variant?: Partial<VideoModelVariant>): VideoStudioTabProps {
  const selected = makeVideoVariant({ availableLocally: true, hasLocalData: true, ...variant });
  const family = makeVideoFamily({}, [selected]);
  return {
    videoCatalog: [family],
    hostSystem: CUDA_PC,
    selectedVideoModelId: selected.id,
    onSelectedVideoModelIdChange: noop,
    selectedVideoVariant: selected,
    selectedVideoFamily: family,
    selectedVideoLoaded: false,
    videoRuntimeLoadedDifferentModel: false,
    loadedVideoVariant: null,
    videoRuntimeStatus: runtime(),
    busy: false,
    busyAction: null,
    videoBusy: false,
    videoBusyLabel: null,
    backendOnline: true,
    activeVideoDownloads: {},
    videoPrompt: "A lighthouse at dusk",
    onVideoPromptChange: noop,
    videoNegativePrompt: "blurry",
    videoStartImage: null,
    onVideoStartImageChange: noop,
    videoEndImage: null,
    onVideoEndImageChange: noop,
    imageGallery: [],
    onVideoNegativePromptChange: noop,
    videoUseRandomSeed: true,
    onVideoUseRandomSeedChange: noop,
    videoSeedInput: "",
    onVideoSeedInputChange: noop,
    videoWidth: 832,
    onVideoWidthChange: noop,
    videoHeight: 480,
    onVideoHeightChange: noop,
    videoNumFrames: 33,
    onVideoNumFramesChange: noop,
    videoFps: 16,
    onVideoFpsChange: noop,
    videoSteps: 30,
    onVideoStepsChange: noop,
    videoGuidance: 5,
    onVideoGuidanceChange: noop,
    videoUseNf4: false,
    onVideoUseNf4Change: noop,
    videoEnableLtxRefiner: false,
    onVideoEnableLtxRefinerChange: noop,
    videoCfgDecay: true,
    onVideoCfgDecayChange: noop,
    ltx2Install: NO_INSTALL,
    videoPreviewVae: false,
    onVideoPreviewVaeChange: noop,
    videoFp8LayerwiseCasting: false,
    onVideoFp8LayerwiseCastingChange: noop,
    videoCacheStrategy: "none",
    onVideoCacheStrategyChange: noop,
    videoCacheRelL1Thresh: null,
    onVideoCacheRelL1ThreshChange: noop,
    videoStgScale: 1,
    onVideoStgScaleChange: noop,
    videoFastPreview: false,
    onVideoFastPreviewChange: noop,
    onActiveTabChange: noop,
    onPreloadVideoModel: noop,
    onUnloadVideoModel: noop,
    onVideoDownload: noop,
    onGenerateVideo: noop,
    onOpenExternalUrl: noop,
    onRestartServer: noop,
    onInstallVideoOutputDeps: vi.fn(async () => ({ ok: true, output: "", capabilities: {} })) as VideoStudioTabProps["onInstallVideoOutputDeps"],
    onInstallVideoGpuRuntime: vi.fn(async () => ({ ok: true, output: "", capabilities: {} })) as VideoStudioTabProps["onInstallVideoGpuRuntime"],
    mlxVideoStatus: null,
    installingMlxVideo: false,
    onRefreshMlxVideoStatus: noop,
    onInstallMlxVideo: vi.fn(async () => ({ ok: true, output: "", capabilities: {} })) as VideoStudioTabProps["onInstallMlxVideo"],
    gpuBundleJob: null,
    ...overrides,
  };
}

const render = (overrides: Partial<VideoStudioTabProps> = {}, variant?: Partial<VideoModelVariant>) =>
  renderToStaticMarkup(<VideoStudioTab {...props(overrides, variant)} />);

/** The markup of the disabled attribute on the Generate video button. */
function generateButton(html: string): string {
  const match = html.match(/<button[^>]*>Generate video<\/button>/);
  expect(match, "Generate video button").not.toBeNull();
  return match![0];
}

describe("Video Studio busy and loading feedback", () => {
  it("shows the busy label as a status next to the estimate while a model loads or unloads", () => {
    const html = render({ videoBusy: true, videoBusyLabel: "Loading Wan 2.1…" });
    expect(html).toMatch(/<p class="busy-indicator" role="status"><span class="busy-dot"><\/span>Loading Wan 2.1…<\/p>/);
    expect(render({ videoBusy: true, videoBusyLabel: "Unloading…" })).toContain("Unloading…");
    expect(render()).not.toContain("busy-indicator");
  });

  it("says on the status line that an installed model loads on the first run, and Ready once it is in memory", () => {
    expect(render()).toContain("Installed, loads on first run");
    const loaded = render({ selectedVideoLoaded: true });
    expect(loaded).toContain("Ready");
    expect(loaded).not.toContain("loads on first run");
  });

  it("keeps the device and capacity facts as the memory item's tooltip", () => {
    const html = render();
    expect(html).toMatch(/run-estimate__item--memory[^>]*title="GPU · 24 GB total · model ≈ [^"]+, this run peak ≈ [^"]+"/);
    const apple = render({ hostSystem: MAC, videoRuntimeStatus: runtime({ device: "mps", expectedDevice: "mps", deviceMemoryGb: 64 }) });
    expect(apple).toContain("Apple Silicon · 64 GB total");
    // The guess comes from the webview's own platform, so pin it to a Mac for this assertion.
    vi.stubGlobal("navigator", { platform: "MacIntel", userAgent: "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)" });
    try {
      const guess = render({ hostSystem: MAC, videoRuntimeStatus: runtime({ device: null, expectedDevice: null, deviceMemoryGb: null }) });
      expect(guess).toContain("Apple Silicon (detected)");
      expect(guess).toContain("default — restart backend for real detection");
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("before a model loads, sizes the run for the backend's expected device, not the webview's platform", () => {
    vi.stubGlobal("navigator", { platform: "MacIntel", userAgent: "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)" });
    try {
      const html = render({ videoRuntimeStatus: runtime({ device: null, expectedDevice: "cuda", deviceMemoryGb: 24 }) });
      expect(html).toMatch(/title="GPU[^"]* · 24 GB total/);
      expect(html).not.toContain("Apple Silicon");
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("announces only the estimate figures, not the Generate button", () => {
    const html = render({ videoBusy: true, videoBusyLabel: "Generating 3/30" });
    expect(html).toMatch(/<div class="run-estimate__items" aria-live="polite">/);
    expect(html).not.toMatch(/<div class="run-estimate run-estimate--\w+" aria-live/);
  });
});

describe("Video Studio install buttons", () => {
  const missing = runtime({ realGenerationAvailable: true, missingDependencies: ["imageio", "tiktoken"] });
  const noRuntime = runtime({ realGenerationAvailable: false, missingDependencies: ["torch", "imageio", "tiktoken"] });
  const job = (phase: string, requiresRestart = false) =>
    ({ phase, requiresRestart, done: phase === "done", attempts: [] }) as unknown as VideoStudioTabProps["gpuBundleJob"];

  it("offers the separate installs when the GPU runtime is there and no install is under way", () => {
    const html = render({ videoRuntimeStatus: missing });
    expect(html).toContain("Install mp4 encoder");
    expect(html).toContain("Install tokenizers (1)");
  });

  it("offers no GPU runtime before the first status is read (M14)", () => {
    const missing = { realGenerationAvailable: false, missingDependencies: [] };
    expect(render({ videoRuntimeStatus: runtime({ ...missing, activeEngine: VIDEO_RUNTIME_UNREAD }) })).not.toContain("Install GPU runtime");
    expect(render({ videoRuntimeStatus: runtime(missing) })).toContain("Install GPU runtime");
  });

  it("offers a restart and the reason, no install, when the status could not be read", () => {
    const videoRuntimeStatus = videoRuntimeErrorStatus(new Error("The status could not be read."));
    const html = render({ videoRuntimeStatus });
    expect(html).not.toContain("Install GPU runtime");
    expect(html).not.toContain("Video engine not installed");
    expect(html).toContain("Runtime unavailable");
    expect(html).toMatch(/image-runtime-actions"><p class="muted-text">The status could not be read\.</);
    expect(html).toContain("Restart backend</button>");
  });

  it("offers only Install GPU runtime when it is missing, since it brings those packages too", () => {
    for (const gpuBundleJob of [null, job("error")]) {
      const html = render({ videoRuntimeStatus: noRuntime, gpuBundleJob });
      expect(html).toContain("Install GPU runtime");
      expect(html).not.toContain("Install mp4 encoder");
      expect(html).not.toContain("Install tokenizers");
    }
  });

  it("hides them while the GPU runtime installs and until the restart that loads it", () => {
    for (const [status, gpuBundleJob] of [
      [missing, job("preflight")], [missing, job("downloading")], [missing, job("verifying")], [noRuntime, job("done", true)],
    ] as const) {
      const html = render({ videoRuntimeStatus: status, gpuBundleJob });
      expect(html).not.toContain("Install mp4 encoder");
      expect(html).not.toContain("Install tokenizers");
    }
    expect(render({ videoRuntimeStatus: missing, gpuBundleJob: job("error") })).toContain("Install mp4 encoder");
  });
});

describe("Video Studio more actions", () => {
  const t = (_key: string, options: Record<string, unknown>) =>
    String(options.defaultValue).replace(/\{(\w+)\}/g, (_m, name) => String(options[name]));
  const variant = makeVideoVariant({ availableLocally: true });
  const other = makeVideoVariant({ id: "other/video", name: "Other video" });
  const actions = { openLink: vi.fn(), preload: vi.fn(), unload: vi.fn() };
  const base = { selected: variant, loadedVariant: null, isDownloaded: true, selectedLoaded: false, videoBusy: false, realGenerationAvailable: true };

  it("is in the header, closed", () => {
    expect(render()).toContain('aria-label="More actions"');
  });

  it("offers the model card and Load into memory for an installed model that is not loaded", () => {
    const items = videoMenuItems(t, base, actions);
    expect(items.map((item) => item.id)).toEqual(["model-card", "load"]);
    expect(items[1].label).toBe("Load into memory");
    expect(items[1].disabled).toBe(false);
    items[1].onSelect();
    expect(actions.preload).toHaveBeenCalledWith(variant);
  });

  it("offers Unload for the loaded model and Unload {name} for another loaded one", () => {
    expect(videoMenuItems(t, { ...base, selectedLoaded: true }, actions).map((item) => item.id)).toEqual(["model-card", "unload"]);
    const named = videoMenuItems(t, { ...base, loadedVariant: other }, actions);
    expect(named.map((item) => item.id)).toEqual(["model-card", "load", "unload-named"]);
    expect(named[2].label).toBe("Unload Other video");
  });

  it("disables load and unload while busy, and Load while the engine is not ready", () => {
    expect(videoMenuItems(t, { ...base, videoBusy: true, selectedLoaded: true }, actions).find((item) => item.id === "unload")?.disabled).toBe(true);
    expect(videoMenuItems(t, { ...base, realGenerationAvailable: false }, actions).find((item) => item.id === "load")?.disabled).toBe(true);
  });

  it("has no Load for a model that is not downloaded, and no items without a model", () => {
    // An engine that reads the model in each clip's own run has nothing to load before it.
    expect(videoMenuItems(t, { ...base, selected: { ...base.selected!, canPreload: false } }, actions).map((item) => item.id)).toEqual(["model-card"]);
    expect(videoMenuItems(t, { ...base, isDownloaded: false }, actions).map((item) => item.id)).toEqual(["model-card"]);
    expect(videoMenuItems(t, { ...base, selected: null }, actions)).toEqual([]);
  });
});

describe("Video Studio shapes", () => {
  const pills = (html: string) =>
    [...html.matchAll(/<button type="button" class="preset-pill[^"]*" aria-pressed="[a-z]+" title="([^"]*)"[^>]*><span class="preset-pill-label">([^<]+)</g)].map((m) => [m[2], m[1]]).filter(([label]) => label.includes(":"));

  it("offers 4:5 beside the three common shapes and says what a shape is for in its tooltip", () => {
    const shown = pills(render({ videoWidth: 512, videoHeight: 512 }));
    expect(shown.map(([label]) => label)).toEqual(["16:9", "9:16", "1:1", "4:5"]);
    expect(shown[3][1]).toBe("Portrait post · 512 x 640");
    expect(shown[1][1]).toBe("Stories and short videos · 512 x 896");
  });

  it("shows every shape at once when 3:4 is in use", () => {
    const shown = pills(render({ videoWidth: 512, videoHeight: 704 }));
    expect(shown.map(([label]) => label)).toEqual(["16:9", "9:16", "1:1", "4:5", "3:4", "4:3", "21:9"]);
    expect(shown[4][1]).toBe("Portrait post, taller · 512 x 704");
  });
});

describe("Video Studio better options (M13)", () => {
  it("are one quiet line that opens, with nothing in amber above the form", () => {
    const best = {
      job: "clip-from-words", pick: "best", id: "ltx", name: "LTX-2.5", reason: "The best one.", thin: false, tight: false, installed: false, sizeGb: 20, gated: false,
      seconds: 60, licence: null,
    } as const;
    const wan = makeVideoVariant({ id: "wan", availableLocally: true, hasLocalData: true });
    const ltx = makeVideoVariant({ id: "ltx", name: "LTX-2.5", advice: [best, { ...best, job: "clip-from-picture" }] });
    const html = render({ videoCatalog: [makeVideoFamily({}, [wan, ltx])] }, { id: "wan", pictureInput: { use: "none", count: 0, endFrame: false, soundGuide: false } });
    expect(html).toMatch(/<details class="model-advice model-advice--quiet"><summary[^>]*>Better options: 1</);
    expect(html).not.toContain("model-advice__pictures--none");
    expect(html.indexOf("model-advice--quiet")).toBeGreaterThan(html.indexOf('role="status">Installed'));
  });
});

describe("Video Studio danger gate", () => {
  it("on the processor it says that the run will be slow, with no time", () => {
    const fit = { status: "tight" as const, needGb: 30, usableGb: 48, headroomPct: 37, reason: "", basis: "estimated" as const, onProcessor: true };
    const html = render({}, { fit, estimatedGenerationSeconds: null });
    expect(html).toContain("Slow without a graphics card; the time is not known");
    expect(html).not.toMatch(/About \d+ (s|min)/);
  });

  it("offers no tick box for a model larger than all the memory: the backend refuses it whatever the person says", () => {
    const fit = { status: "wont-fit" as const, needGb: 90, usableGb: 48, headroomPct: -88, reason: "", basis: "estimated" as const };
    expect(render({}, { fit })).toContain("Run anyway");
    const html = render({}, { fit: { ...fit, overTotal: true } });
    expect(html).not.toContain("Run anyway");
    expect(html).not.toContain("Likely to crash");
    expect(generateButton(html)).toContain("disabled");
    expect(html).toContain("This model needs about 90 GB, more than all the memory of this computer, so it cannot run here. Choose a smaller model.");
  });

  it("offers no engine for such a model, and says the memory first: the engine would not help it (E)", () => {
    const fit = { status: "wont-fit" as const, needGb: 90, usableGb: 48, headroomPct: -88, reason: "", basis: "estimated" as const };
    for (const gap of [LTX2_MISSING, SDCPP_INSTALLABLE]) {
      const fits = render({}, { fit, engineMissing: gap });
      expect(fits, gap.engine).toContain("Generate disabled: This model runs on");
      const html = render({}, { fit: { ...fit, overTotal: true }, engineMissing: gap });
      expect(html, gap.engine).toContain("Generate disabled: This model needs about 90 GB, more than all the memory of this computer");
      expect(html, gap.engine).not.toContain('class="callout warning engine-missing"');
      expect(html, gap.engine).not.toMatch(/<button[^>]*>Install/);
    }
  });

  // 4K x 161 frames on a 24 GB card is past the safe envelope for any model
  const heavy = { videoWidth: 3840, videoHeight: 2160, videoNumFrames: 161 };

  it("keeps Generate off at danger level until the box is ticked, and says why", () => {
    const html = render(heavy);
    expect(html).toContain("Run anyway");
    expect(generateButton(html)).toContain("disabled");
    expect(html).toContain("This configuration is likely to crash the backend.");
  });

  it("leaves Generate on for a safe run and shows no tick box", () => {
    const html = render();
    expect(html).not.toContain("Run anyway");
    expect(generateButton(html)).not.toContain("disabled");
  });
});

describe("Video Studio fixed-schedule models", () => {
  it("hides steps and guidance for a distilled model that runs its own schedule", () => {
    const html = render({}, { fixedSampler: true, runtime: "diffusers LTX2Pipeline" });
    expect(html).not.toContain("Guidance");
    expect(html).not.toContain("CFG decay");
  });

  it("keeps them for a model whose steps and guidance apply", () => {
    const html = render({}, { fixedSampler: false, runtime: "diffusers LTX2Pipeline" });
    expect(html).toContain("Guidance");
  });
});

describe("Video Studio quality presets follow the model (M4)", () => {
  const presets = (html: string) =>
    [...html.matchAll(/preset-pill (active)?"><span class="preset-pill-label">([^<]+)<\/span><span class="preset-pill-sub">(\d+ steps)</g)]
      .map(([, on, label, steps]) => `${label} ${steps}${on ? " *" : ""}`);
  const wan = { defaultSteps: 50, cfgOverride: 5, stepPresets: { fast: 20, balanced: 50, quality: 75 } };

  it("offers the model's own count, a quicker and a slower one", () => {
    expect(presets(render({ videoSteps: 50 }, wan).replace(/preset-pill"/g, 'preset-pill "'))).toEqual(["Draft 20 steps", "Standard 50 steps *", "High 75 steps"]);
  });

  it("shows one preset where all would run the same count, and none where the engine sets it", () => {
    const causvid = { defaultSteps: 4, cfgOverride: 1, stepPresets: { fast: 4, balanced: 4, quality: 4 } };
    expect(presets(render({ videoSteps: 4 }, causvid))).toEqual(["Standard 4 steps *"]);
    const distilled = render({ videoSteps: 8 }, { ...causvid, defaultSteps: 8, fixedSteps: true });
    expect(presets(distilled)).toEqual([]);
    expect(distilled).not.toContain("How strongly the model follows your prompt");
  });

  it("prices the quick sibling when Fast preview is on", () => {
    const estimate = (fast: boolean) => {
      const ref = { width: 832, height: 480, frames: 33, fixed: 0 };
      const dev = makeVideoVariant({
        id: "dev", availableLocally: true, defaultSteps: 40, fastPreviewSiblingId: "quick",
        estimatedGenerationSeconds: 400, estimateRef: { ...ref, steps: 40 },
      });
      const quick = makeVideoVariant({
        id: "quick", availableLocally: true, defaultSteps: 8, fixedSteps: true,
        estimatedGenerationSeconds: 80, estimateRef: { ...ref, steps: 8 },
      });
      const family = makeVideoFamily({}, [dev, quick]);
      const html = render({
        videoCatalog: [family], selectedVideoFamily: family, selectedVideoVariant: dev, selectedVideoModelId: "dev",
        videoSteps: 40, videoFps: 24, videoFastPreview: fast,
      });
      return html.slice(html.indexOf('class="studio-shell__estimate"')).match(/~?[\d.]+ (?:min|s)\b/)?.[0];
    };
    expect([estimate(false), estimate(true)]).toEqual(["6 min", "1 min"]);
  });
});

describe("Video Studio start and end image pickers", () => {
  it("shows no picture picker for a model without image input", () => {
    const html = render({}, { acceptsImageInput: false, acceptsEndImage: false });
    expect(html).not.toContain("Start image");
    expect(html).not.toContain("End image (optional)");
  });

  it("shows only the start picker for a model that follows the first frame (Wan 2.2 TI2V 5B)", () => {
    const html = render({}, { acceptsImageInput: true, acceptsEndImage: false });
    expect(html).toContain("Start image");
    expect(html).not.toContain("End image (optional)");
  });

  it("shows both pickers for a model that takes a first and a last frame (LTX-2)", () => {
    const html = render({}, { acceptsImageInput: true, acceptsEndImage: true });
    expect(html).toContain("Start image");
    expect(html).toContain("End image (optional)");
  });
});

describe("Video Studio controls moved into Options and Expert", () => {
  it("gives each number box and the cache list a name of its own, beside its slider's (M22)", () => {
    const html = render();
    for (const name of ["Steps", "Guidance"]) {
      expect(html, name).toMatch(new RegExp(`<input[^>]*type="number"[^>]*aria-label="${name}"|<input[^>]*aria-label="${name}"[^>]*type="number"`));
    }
    expect(html).toMatch(/<select[^>]*aria-label="[^"]+"/);
  });

  it("still has every control, each under a disclosure", () => {
    const html = render({ videoUseRandomSeed: false, videoSeedInput: "7" }, { acceptsImageInput: true });
    for (const label of [
      "More options",
      "Expert",
      "Negative prompt",
      "Width",
      "Height",
      "Frames",
      "FPS",
      "Steps",
      "Guidance",
      "Random seed",
      "Diffusion cache",
      "CFG decay",
      "Preview VAE",
      "FP8 layerwise (CUDA Ada+)",
      "4-bit (NF4)",
    ]) {
      expect(html, label).toContain(label);
    }
    expect(html).toContain('id="disclosure-options"');
    expect(html).toContain('id="disclosure-expert"');
  });
});

describe("capacity line", () => {
  const t = (_key: string, options: Record<string, unknown>) =>
    String(options.defaultValue).replace(/\{(\w+)\}/g, (_m, name) => String(options[name]));
  const facts = { device: "cuda", activeEngine: "diffusers", effectiveDevice: "cuda" as const, deviceMemoryGb: 24, memoryReported: true, modelFootprintGb: 8.4, estimatedPeakGb: 12.2 };

  it("names the device the backend reported, and tags a guess as detected", () => {
    expect(deviceLabel(t, facts)).toBe("GPU");
    expect(deviceLabel(t, { ...facts, device: "mps", effectiveDevice: "mps" })).toBe("Apple Silicon");
    expect(deviceLabel(t, { ...facts, device: "vulkan", effectiveDevice: "vulkan" })).toBe("Vulkan graphics");
    expect(deviceLabel(t, { ...facts, device: "mlx", activeEngine: "mlx-video" })).toBe("Apple Silicon (MLX)");
    expect(deviceLabel(t, { ...facts, device: null })).toBe("GPU (detected)");
    expect(deviceLabel(t, { ...facts, device: null, effectiveDevice: "cpu" })).toBe("CPU (detected)");
    expect(deviceLabel(t, { ...facts, device: null, effectiveDevice: "mps" })).toBe("Apple Silicon (detected)");
  });

  it("reads device, memory, model and run peak, and marks a default memory figure", () => {
    expect(capacityLine(t, facts)).toBe("GPU · 24 GB total · model ≈ 8.4 GB, this run peak ≈ 12 GB");
    expect(capacityLine(t, { ...facts, modelFootprintGb: 0 })).toBe("GPU · 24 GB total · this run peak ≈ 12 GB");
    expect(capacityLine(t, { ...facts, memoryReported: false })).toContain("~24 GB (default — restart backend for real detection) total");
  });
});

describe("Video Studio lip-sync gate", () => {
  const lipSync = { secondsPerShot: 118, estimateRef: { width: 768, height: 512, frames: 121 }, minSeconds: 3, maxSeconds: 8 };
  const vocal = { videoLipSync: { audioPath: "C:/vocal.wav", start: 0, singing: false, takes: null }, onVideoLipSyncChange: noop };
  const still = { videoStartImage: { path: "C:/still.png" } as unknown as VideoStudioTabProps["videoStartImage"] };
  // 97 frames at 24 fps = 4 s, inside the 3 to 8 s window.
  const fourSeconds = { videoNumFrames: 97, videoFps: 24 };

  it("holds Generate until a start image is added, instead of a request-field error after Generate", () => {
    const html = render({ ...vocal, ...fourSeconds }, { lipSync });
    expect(generateButton(html)).toContain("disabled");
    expect(html).toContain("Generate disabled: Lip sync starts from a start image: add one above.");
  });

  it("holds Generate for a clip outside 3 to 8 s, and lets a good one through", () => {
    const short = render({ ...vocal, ...still, videoNumFrames: 33, videoFps: 16 }, { lipSync });
    expect(generateButton(short)).toContain("disabled");
    expect(short).toContain("Lip sync needs a clip of 3 to 8 s.");
    expect(generateButton(render({ ...vocal, ...still, ...fourSeconds }, { lipSync }))).not.toContain("disabled");
  });
});

describe("Video Studio model list when nothing is listed", () => {
  it("says the list is loading, not that no model is installed, until the catalogue answers", () => {
    const html = render({ videoCatalog: [], catalogLoading: true });
    expect(html).toContain("Loading the video models…");
    expect(html).not.toContain("No video model");
  });

  it("gives the same reason on Generate while the list loads", () => {
    expect(render({ videoCatalog: [], selectedVideoVariant: null, catalogLoading: true })).toContain("Generate disabled: Loading the video models…");
  });

  it("does not claim nothing is installed when the catalogue could not be listed", () => {
    const html = render({ videoCatalog: [] });
    expect(html).toContain("Generate disabled: The list of video models could not be read.");
    expect(html).not.toContain("No video model");
  });
});

describe("Video Studio on the split shell (D0173 to D0175)", () => {
  it("has one status line, with the engine chips out of the page", () => {
    const html = render();
    expect(html.match(/class="studio-status studio-status--/g) ?? []).toHaveLength(1);
    expect(html).toContain("studio-shell--split");
    expect(html).not.toContain("Real engine ready");
  });

  it("keeps an install the engine needs on the page, not behind Details", () => {
    const html = render({ videoRuntimeStatus: runtime({ realGenerationAvailable: false, missingDependencies: ["torch", "diffusers"] }) });
    expect(html).toContain("Install GPU runtime");
    expect(html).toContain("Video engine not installed");
    expect(html).toContain("studio-status--notInstalled");
    expect(html).not.toContain("loads on first run");
  });

  it("never says ready or loads on first run while the engine cannot run the model", () => {
    const line = (html: string) => html.match(/<span class="studio-status__text"[^>]*>([^<]*)</)?.[1] ?? "";
    expect(line(render())).toContain("Installed, loads on first run");
    // A card whose torch build would run on the processor.
    const cpu = line(render({ videoRuntimeStatus: runtime({ torchInstallWarning: "Install CUDA torch to use the GPU." }) }));
    expect(cpu).toContain("GPU acceleration not active");
    expect(cpu).not.toContain("loads on first run");
    // A device the engine cannot use at all, even with the model in memory.
    const none = line(render({ selectedVideoLoaded: true, videoRuntimeStatus: runtime({ realGenerationAvailable: false, message: "No supported device." }) }));
    expect(none).toContain("Video engine not installed");
    expect(none).not.toContain("Ready");
  });

  it("keeps Generate off and says what is missing while the model's engine is not there (M1, M11)", () => {
    for (const gap of [LTX2_MISSING, SDCPP_MISSING]) {
      const html = render({}, { engineMissing: gap });
      expect(generateButton(html), gap.engine).toContain("disabled");
      expect(html, gap.engine).toContain(`Generate disabled: This model runs on ${gap.installable ? "the " : ""}${gap.name}`);
      expect(html, gap.engine).toContain(`${gap.name} engine not installed`);
      // A model still to download: only one whose engine can be had offers it.
      const missing = render({}, { availableLocally: false, hasLocalData: true, engineMissing: gap });
      const button = missing.match(/<button[^>]*>Download model<\/button>/)?.[0] ?? "";
      expect(button.includes("disabled"), gap.engine).toBe(!gap.installable);
    }
  });

  it("a model on stable-diffusion.cpp needs no PyTorch: it is ready once that program is there (D0297)", () => {
    const noTorch = { videoRuntimeStatus: runtime({ realGenerationAvailable: false, device: null, deviceMemoryGb: 128, expectedDevice: "cpu", message: "PyTorch is not installed.", missingDependencies: ["torch", "imageio", "tiktoken"] }) };
    const ready = render(noTorch, { engine: "sdcpp", engineDevice: "vulkan" });
    expect(generateButton(ready)).not.toContain("disabled");
    expect(ready).not.toContain("Clips need the video engine");
    expect(ready).toContain("Vulkan graphics · 128 GB total");
    expect(ready).toContain("Install mp4 encoder"); // its clips are written with it too
    expect(ready).not.toContain("Install tokenizers");
    // An AMD or Intel card: its own memory is not known, so there is no total and nothing says that it fits.
    const amd = render({ videoRuntimeStatus: { ...noTorch.videoRuntimeStatus, deviceMemoryGb: null } }, { engine: "sdcpp", engineDevice: "vulkan" });
    expect(amd).toContain("The app cannot read how much memory your graphics card has, so this may not fit.");
    expect(amd).not.toMatch(/of 8 GB|8 GB total|run-estimate__item--safe|restart backend/);
    // Another model still says what is missing.
    expect(generateButton(render(noTorch))).toContain("disabled");
    const gap = render(noTorch, { engine: "sdcpp", engineDevice: "vulkan", engineMissing: SDCPP_INSTALLABLE });
    expect(gap).toContain("stable-diffusion.cpp engine not installed");
  });

  it("installed while the page is open: the status line and Generate say that the app is checking it (D0297)", async () => {
    startSdcppInstall.mockResolvedValueOnce({ ...SDCPP_STATUS, source: "installed", path: "/sd-cli", installed: true });
    await installSdcpp();
    const html = render({}, { engine: "sdcpp", engineMissing: SDCPP_INSTALLABLE });
    startSdcppInstall.mockResolvedValueOnce(SDCPP_STATUS); // for the other tests nothing is installed
    await installSdcpp();
    expect(html).toMatch(/<span class="studio-status__text"[^>]*>[^<]*stable-diffusion\.cpp engine not ready yet/);
    expect(html).toContain("Generate disabled: The stable-diffusion.cpp engine is installed. The app is checking it now…");
    expect(generateButton(html)).toContain("disabled");
    expect(html).not.toContain("not installed");
  });

  it("offers a Download on the status line for a model that is not on disk", () => {
    const html = render({}, { availableLocally: false, hasLocalData: true });
    expect(html).toContain("Download model");
  });

  it("leaves out sizes this computer cannot run and says so once", () => {
    const small = render({ hostSystem: { ...CUDA_PC, gpuVramTotalGb: 8 }, videoRuntimeStatus: runtime({ deviceMemoryGb: 8 }) }, { sizeGb: 6, runtimeFootprintGb: 7 });
    expect(small).not.toContain("2160p");
    expect(small.match(/data-testid="video-fit-note"/g) ?? []).toHaveLength(1);
  });

  it("shows the closed groups' summaries, and a changed mark with Reset only when something differs", () => {
    const plain = render({ videoFps: 24, videoNegativePrompt: DEFAULT_VIDEO_NEGATIVE_PROMPT });
    expect(plain).toContain("24 fps");
    expect(plain).toContain("Random seed");
    expect(plain).toContain("Model defaults");
    expect(plain).not.toContain("Reset");
    const changed = render({ videoFps: 30, videoUseRandomSeed: false, videoSeedInput: "7", videoPreviewVae: true, videoNegativePrompt: DEFAULT_VIDEO_NEGATIVE_PROMPT });
    expect(changed).toContain("30 fps");
    expect(changed).toContain("Seed 7");
    expect(changed).toContain("Preview VAE On");
    expect(changed.match(/>Reset</g) ?? []).toHaveLength(2);
  });

  it("opens More options by itself when a vocal is attached", () => {
    const lipSync = { engine: "x", basis: "untested" as const, minSeconds: 3, maxSeconds: 8 };
    const vocal = { audioPath: "C:/v.wav", start: 0, singing: false, takes: null };
    const html = render(
      { videoLipSync: vocal as VideoStudioTabProps["videoLipSync"], onVideoLipSyncChange: noop, videoStartImage: { path: "C:/s.png", name: "s.png" } },
      { acceptsImageInput: true, lipSync: lipSync as VideoModelVariant["lipSync"] },
    );
    expect(html).toMatch(/<details[^>]*id="disclosure-options"[^>]* open=""/);
    expect(render()).not.toMatch(/<details[^>]*id="disclosure-options"[^>]* open=""/);
    expect(html).toContain("Vocal attached");
  });

  it("hides the 4-bit switch for a row that is already 4-bit", () => {
    expect(render()).toContain("4-bit (NF4)");
    expect(render({}, { repo: "someone/Model-bnb-nf4", name: "Model 4-bit" })).not.toContain("4-bit (NF4)");
  });

  it("shows the latest saved clip's caption and actions, or says where clips will show", () => {
    expect(render()).toContain("Your clips show here. Write a prompt and press Generate video.");
    const clip = {
      artifactId: "c1", modelId: "m", modelName: "Wan 2.1", prompt: "A red kite", width: 832, height: 480, numFrames: 33, fps: 16,
      steps: 30, guidance: 5, seed: 1, createdAt: "2026-12-01T00:00:00Z", durationSeconds: 61, clipDurationSeconds: 2, videoPath: "C:/c1.mp4",
    } as unknown as NonNullable<VideoStudioTabProps["videoOutputs"]>[number];
    const html = render({ videoOutputs: [clip] });
    expect(html).toContain("A red kite");
    expect(html).toContain("Use settings");
    expect(html).toContain("Upscale this");
    // Before the list of models is there, the clip's model would be said not to be installed (VID-07).
    const useSettings = (over: Partial<VideoStudioTabProps>) => render({ videoOutputs: [clip], ...over }).match(/<button[^>]*>Use settings</)![0];
    expect(useSettings({ catalogLoading: true })).toContain("disabled");
    expect(useSettings({ catalogLoading: false })).not.toContain("disabled");
  });
});

describe("Video Studio pictures and the chosen model", () => {
  const picture = { path: "/pictures/end.png", name: "end.png" };

  it("says that an end picture is left out by a model that cannot end on one", () => {
    const startOnly = render({ videoEndImage: picture }, { acceptsImageInput: true, acceptsEndImage: false });
    expect(startOnly).toContain("cannot end a clip on a picture, so your end picture is left out.");
    expect(startOnly).toContain("Remove the end picture");
    expect(render({ videoEndImage: picture }, { acceptsImageInput: false, acceptsEndImage: false })).toContain("your end picture is left out");
    expect(render({ videoEndImage: picture }, { acceptsImageInput: true, acceptsEndImage: true })).not.toContain("end picture is left out");
    expect(render({ videoEndImage: null }, { acceptsImageInput: true, acceptsEndImage: false })).not.toContain("end picture is left out");
  });
});

describe("Video Studio with no video model installed (MEDIA-25)", () => {
  const nothingInstalled = (): Partial<VideoStudioTabProps> => {
    const row = makeVideoVariant({ availableLocally: false, hasLocalData: false });
    return { videoCatalog: [makeVideoFamily({}, [row])], selectedVideoVariant: row, selectedVideoModelId: row.id };
  };

  it("shows the empty-state card and no live form under it", () => {
    const html = render(nothingInstalled());
    expect(html).toContain("Your first video model: ");
    expect(html).toContain(">Download model</button>");
    expect(html).not.toContain("Generate video");
    expect(html).not.toContain("More options");
  });

  it("explains no engine of a model nobody chose: the card names the model and what its download brings (FS-20)", () => {
    const row = makeVideoVariant({ name: "LTX Clip", availableLocally: false, hasLocalData: false, sizeGb: 28.5, runtime: "ltx-2-mlx (MLX native)", engineMissing: LTX2_MISSING });
    const html = render({ videoCatalog: [makeVideoFamily({}, [row])], selectedVideoVariant: row, selectedVideoModelId: row.id });
    expect(html).toContain("Your first video model: LTX Clip · 29.5 GB");
    expect(html).toContain("The download also installs its LTX-2.3 MLX engine (about 1 GB).");
    expect(html).not.toContain("This model runs on");
    expect(html).not.toMatch(/>Install[^<]*<\/button>/);
  });

  it("keeps the form while the catalogue is still loading", () => {
    expect(render({ ...nothingInstalled(), catalogLoading: true })).toContain("Generate video");
  });
});

describe("Video Studio model options", () => {
  it("label the picker Model and do not repeat the family after a name that starts with it", async () => {
    const { familySuffix } = await import("../VideoStudioModelBar");
    expect(familySuffix("LTX-2.3 · distilled 4-bit (diffusers)", "LTX-2.3 (diffusers)")).toBe("");
    expect(familySuffix("Turbo 4-bit", "Wan 2.2")).toBe(" — Wan 2.2");
    expect(render()).toMatch(/<label class="video-studio__picker">Model<select/);
  });
});

describe("Video Studio says what is set (VID-17, VID-23)", () => {
  const RESOLUTION = /aria-label="Resolution".*?<\/div>/s;

  it("marks a resolution only when its size is the one that is set, and names any other size", () => {
    const standard = render({ videoWidth: 896, videoHeight: 512 }).match(RESOLUTION)?.[0] ?? "";
    expect(standard).toMatch(/aria-pressed="true"[^>]*><span class="preset-pill-label">SD</);
    expect(standard).not.toContain("clip-size");
    const own = render({ videoWidth: 768, videoHeight: 512 }).match(RESOLUTION)?.[0] ?? "";
    expect(own).not.toContain('aria-pressed="true"');
    expect(own).toContain('data-testid="clip-size">768 × 512</span>');
  });

  it("calls a graphics card's memory by its name, and the memory of a Mac just memory", () => {
    expect(render()).toMatch(/Peak [\d.]+ GB of 24 GB graphics memory/);
    const mac = render({ hostSystem: MAC, videoRuntimeStatus: runtime({ device: "mps", expectedDevice: "mps", deviceMemoryGb: 64 }) });
    expect(mac).toMatch(/Peak [\d.]+ GB of 64 GB/);
    expect(mac).not.toContain("graphics memory");
  });

  it("asks for no negative prompt where the model runs without guidance", () => {
    expect(render()).toContain("Negative prompt");
    expect(render({}, { fixedSteps: true })).not.toContain("Negative prompt");
  });
});
