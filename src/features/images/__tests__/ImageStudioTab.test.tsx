import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { ImageModelVariant, ImageRuntimeStatus } from "../../../types";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));
const startSdcppInstall = vi.hoisted(() => vi.fn());
vi.mock("../../../api/sdcpp", () => ({ startSdcppInstall }));

import { makeImageFamily, makeImageVariant, MFLUX_MISSING, SDCPP_INSTALLABLE, SDCPP_MISSING, SDCPP_STATUS } from "../../../components/models/__tests__/fixtures";
import { imageMenuItems } from "../imageMenu";
import { ImageStudioSafetyCallout } from "../ImageStudioSafetyCallout";
import { ImageStudioTab, type ImageStudioTabProps } from "../ImageStudioTab";
import { assessImageGenerationSafety } from "../../../utils/images";
import { imageRuntimeErrorStatus } from "../../../utils";
import { installSdcpp } from "../../../hooks/useSdcppInstall";

const noop = () => undefined;
const NO_INSTALL = { mfluxJob: null, mfluxStatus: null, installingMflux: false, handleInstallMflux: async () => undefined, refreshMfluxStatus: async () => undefined };
const CUDA_PC = { platform: "Windows", arch: "x86_64", gpuVramTotalGb: 24 };

function runtime(extra: Partial<ImageRuntimeStatus> = {}): ImageRuntimeStatus {
  return {
    activeEngine: "diffusers",
    realGenerationAvailable: true,
    message: "ready",
    device: "cuda",
    expectedDevice: "cuda",
    missingDependencies: [],
    deviceMemoryGb: 24,
    ...extra,
  } as ImageRuntimeStatus;
}

function props(overrides: Partial<ImageStudioTabProps> = {}, variant?: Partial<ImageModelVariant>): ImageStudioTabProps {
  const selected = makeImageVariant({ availableLocally: true, ...variant });
  const family = makeImageFamily({}, [selected]);
  return {
    imageCatalog: [family],
    selectedImageModelId: selected.id,
    onSelectedImageModelIdChange: noop,
    onUpscaleImage: noop,
    selectedImageVariant: selected,
    selectedImageFamily: family,
    selectedImageLoaded: false,
    selectedImageWillLoadOnGenerate: false,
    imageRuntimeLoadedDifferentModel: false,
    loadedImageVariant: null,
    imageRuntimeStatus: runtime(),
    busy: false,
    busyAction: null,
    imageBusy: false,
    imageBusyLabel: null,
    backendOnline: true,
    activeImageDownloads: {},
    imagePrompt: "A lighthouse",
    onImagePromptChange: noop,
    imageNegativePrompt: "",
    imageReferences: [],
    onImageReferencesChange: noop,
    imageReferenceStrength: 0.6,
    onImageReferenceStrengthChange: noop,
    onImageNegativePromptChange: noop,
    imageQualityPreset: "balanced",
    imageWidth: 1024,
    onImageWidthChange: noop,
    imageHeight: 1024,
    onImageHeightChange: noop,
    imageSteps: 24,
    onImageStepsChange: noop,
    imageGuidance: 5,
    onImageGuidanceChange: noop,
    imageBatchSize: 1,
    onImageBatchSizeChange: noop,
    imageUseRandomSeed: true,
    onImageUseRandomSeedChange: noop,
    imageSeedInput: "",
    onImageSeedInputChange: noop,
    imageOutputs: [],
    recentImageOutputs: [],
    mfluxInstall: NO_INSTALL,
    onActiveTabChange: noop,
    onOpenImageGallery: noop,
    onSubmitImageGeneration: noop,
    onApplyImageQuality: noop,
    imageDraftMode: false,
    onImageDraftModeChange: noop,
    imageSampler: "default" as ImageStudioTabProps["imageSampler"],
    onImageSamplerChange: noop,
    imageCacheStrategy: "none",
    onImageCacheStrategyChange: noop,
    imageCacheRelL1Thresh: null,
    onImageCacheRelL1ThreshChange: noop,
    imageCfgDecay: true,
    onImageCfgDecayChange: noop,
    imagePreviewVae: false,
    onImagePreviewVaeChange: noop,
    imageFp8LayerwiseCasting: false,
    onImageFp8LayerwiseCastingChange: noop,
    isAppleSiliconHost: false,
    hostSystem: CUDA_PC,
    onPreloadImageModel: noop,
    onUnloadImageModel: noop,
    onInstallImageRuntime: vi.fn(async () => ({ ok: true, output: "", capabilities: {} })) as ImageStudioTabProps["onInstallImageRuntime"],
    gpuBundleJob: null,
    onImageDownload: noop,
    onCancelImageDownload: noop,
    onDeleteImageDownload: noop,
    onOpenExternalUrl: noop,
    onRestartServer: noop,
    onUseSameImageSettings: noop,
    onVaryImageSeed: noop,
    onRevealPath: noop,
    onDeleteImageArtifact: noop,
    ...overrides,
  };
}

const render = (overrides: Partial<ImageStudioTabProps> = {}, variant?: Partial<ImageModelVariant>) =>
  renderToStaticMarkup(<ImageStudioTab {...props(overrides, variant)} />);

function generateButton(html: string): string {
  const match = html.match(/<button[^>]*>Generate image<\/button>/);
  expect(match, "Generate button").not.toBeNull();
  return match![0];
}

describe("Image Studio loading feedback", () => {
  it("shows the busy label as a status right by the run estimate", () => {
    const html = render({ imageBusy: true, imageBusyLabel: "Loading FLUX…" });
    expect(html).toMatch(/<p class="busy-indicator" role="status"><span class="busy-dot"><\/span>Loading FLUX…<\/p>/);
    // in the pinned footer of the form column, after the cost strip
    expect(html.indexOf("Loading FLUX…")).toBeGreaterThan(html.indexOf('class="studio-shell__estimate"'));
    expect(html.indexOf("Loading FLUX…")).toBeLessThan(html.indexOf('class="studio-shell__results"'));
  });

  it("says on the one status line that the model loads on the first run, with its size", () => {
    const html = render({ selectedImageWillLoadOnGenerate: true });
    expect(html).toMatch(/role="status">Installed, loads on first run · [\d.]+ GB</);
    expect(html).toContain(">Details</button>");
    // the old runtime block and its chips are behind Details now
    expect(html).not.toContain("Current Runtime");
    expect(html).not.toContain("Real local generation available");
  });

  it("says Ready for a loaded model", () => {
    expect(render({ selectedImageLoaded: true })).toMatch(/role="status">Ready · /);
  });

  it("keeps the engine banner in view when it has something to act on", () => {
    const html = render({ imageRuntimeStatus: runtime({ realGenerationAvailable: false, message: "Install the GPU image runtime packages." }) });
    expect(html).toContain("Install GPU runtime");
  });

  it("offers a restart and the reason, no install, when the engine's status could not be read", () => {
    const html = render({ imageRuntimeStatus: imageRuntimeErrorStatus(new Error("The status could not be read.")) });
    expect(html).not.toContain("Install GPU runtime");
    expect(html).toMatch(/image-runtime-actions"><p class="muted-text">The status could not be read\.</);
    expect(html).toContain("Restart backend</button>");
  });
});

describe("Image Studio danger gate", () => {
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
    expect(render({}, { fit, engineMissing: SDCPP_INSTALLABLE })).toContain('class="callout warning engine-missing"');
    for (const gap of [MFLUX_MISSING, SDCPP_INSTALLABLE]) {
      const html = render({}, { fit: { ...fit, overTotal: true }, engine: gap.engine as "mflux" | "sdcpp", engineMissing: gap });
      expect(html, gap.engine).toContain("Generate disabled: This model needs about 90 GB, more than all the memory of this computer");
      expect(html, gap.engine).not.toContain('class="callout warning engine-missing"');
      expect(html, gap.engine).not.toMatch(/<button[^>]*>Install/);
    }
  });

  it("keeps Generate off at danger level until the box is ticked", () => {
    const html = render({ imageWidth: 8192, imageHeight: 8192, hostSystem: CUDA_PC, imageRuntimeStatus: runtime({ deviceMemoryGb: 8 }) });
    expect(html).toContain("Run anyway");
    expect(generateButton(html)).toContain("disabled");
    expect(html).toContain("Model ≈");
  });

  it("leaves Generate on for a safe run", () => {
    const html = render();
    expect(html).not.toContain("Run anyway");
    expect(generateButton(html)).not.toContain("disabled");
  });
});

describe("Image Studio without a real model or runtime (D0166)", () => {
  it("while the first model downloads, the form is there and Generate says why it is off", () => {
    const row = { availableLocally: false, name: "FLUX.1 Schnell" };
    const repo = makeImageVariant().repo;
    const html = render({ activeImageDownloads: { [repo]: { repo, state: "downloading", progress: 0.4, downloadedGb: 4, totalGb: 10, error: null } } as ImageStudioTabProps["activeImageDownloads"] }, row);
    expect(html).toContain("FLUX.1 Schnell is downloading. You can write your prompt meanwhile.");
    expect(html).not.toContain("first-model");
    expect(generateButton(html)).toContain("disabled");
    expect(html).toContain("Generate disabled: FLUX.1 Schnell is not installed locally yet. Download it from Images &gt; Models.");
  });

  it("says that the list could not be read, not that nothing is installed (IMG-16)", () => {
    const failed = { imageCatalog: [], selectedImageVariant: null, selectedImageFamily: null, onReloadModels: noop };
    const html = render(failed);
    expect(html).toContain("The list of image models could not be read.");
    expect(html).toContain(">Try again</button>");
    expect(html).not.toMatch(/No image model|Open Image Models/);
    expect(render({ ...failed, modelsChecking: true })).toContain("Checking models…");
  });

  it("keeps Generate off with the runtime's reason when no image runtime can run", () => {
    const html = render({
      imageRuntimeStatus: runtime({ activeEngine: "placeholder", realGenerationAvailable: false, message: "Install the GPU image runtime packages." }),
    });
    expect(generateButton(html)).toContain("disabled");
    expect(html).toContain("Generate disabled: Install the GPU image runtime packages.");
  });

  it("does not hold an mflux or sd.cpp model to the diffusers runtime", () => {
    for (const engine of ["mflux", "sdcpp"] as const) {
      const html = render({ imageRuntimeStatus: runtime({ realGenerationAvailable: false, message: "No diffusers." }) }, { engine });
      expect(html, engine).not.toContain("Generate disabled");
      expect(generateButton(html), engine).not.toContain("No diffusers.");
    }
  });
});

describe("the length of a prompt (IMG-21)", () => {
  const note = (length: number) => render({ imagePrompt: "a".repeat(length) }).match(/data-testid="prompt-length">(.*?)<\/p>/)?.[1] ?? null;

  it("shows from 3,500 characters on, and says when it is too long", () => {
    expect(note(3499)).toBeNull();
    expect(note(3612)).toBe("3,612 of 4,000 characters.");
    expect(note(4000)).toBe("4,000 of 4,000 characters.");
    expect(note(4001)).toContain('<strong role="alert">The prompt is too long: shorten it to generate.</strong>');
  });
});

describe("Image Studio while the model's engine is missing (M1, M11)", () => {
  const line = (html: string) => html.match(/<span class="studio-status__text"[^>]*>([^<]*)</)?.[1] ?? "";

  it("keeps Generate off and says what is missing, for an engine it can install and one it cannot", () => {
    for (const gap of [MFLUX_MISSING, SDCPP_MISSING]) {
      const html = render({}, { engine: gap.engine as "mflux" | "sdcpp", engineMissing: gap });
      expect(generateButton(html), gap.engine).toContain("disabled");
      expect(html, gap.engine).toContain(`Generate disabled: This model runs on ${gap.installable ? "the " : ""}${gap.name}`);
      expect(line(html), gap.engine).toContain(`${gap.name} engine not installed`);
      expect(html).not.toMatch(/reinstall/i);
    }
    // Only the one without an install banner of its own gets the notice (where D0297's button would go).
    expect(render({}, { engineMissing: SDCPP_MISSING })).toContain('class="callout warning engine-missing"');
    expect(render({}, { engineMissing: MFLUX_MISSING })).not.toContain("engine-missing");
  });

  it("installed while the page is open: Generate stays off until the model list is read again, and says that", async () => {
    startSdcppInstall.mockResolvedValueOnce({ ...SDCPP_STATUS, source: "installed", path: "/sd-cli", installed: true });
    await installSdcpp();
    const html = render({}, { engine: "sdcpp", engineMissing: SDCPP_INSTALLABLE });
    startSdcppInstall.mockResolvedValueOnce(SDCPP_STATUS); // for the other tests nothing is installed
    await installSdcpp();
    const CHECKING = "The stable-diffusion.cpp engine is installed. The app is checking it now…";
    expect(html).toContain(`Generate disabled: ${CHECKING}`);
    expect(generateButton(html)).toContain(`title="${CHECKING}"`);
    expect(generateButton(html)).toContain("disabled");
    expect(html).not.toContain("not installed");
  });

});

describe("Image Studio with no model installed (IMG-17, FS-15)", () => {
  const buttons = (html: string) => [...html.matchAll(/<button[^>]*>([^<]+)<\/button>/g)].map((match) => match[1]).filter((text) => text !== "Models" && text !== "Gallery" && text !== "Open Gallery");
  const absent = (over: Partial<ImageModelVariant> = {}, props: Partial<ImageStudioTabProps> = {}) =>
    render(props, { availableLocally: false, hasLocalData: false, name: "Klein", sizeGb: 8, ...over });
  const fit = (status: "fits" | "tight" | "wont-fit", needGb: number, usableGb: number) =>
    ({ status, needGb, usableGb, headroomPct: null, reason: "", basis: "estimated" as const });

  it("shows one card: the model by name, the total with its engine, one download, and no form", () => {
    const html = absent({ engine: "mflux", runtime: "mflux (MLX)", engineMissing: MFLUX_MISSING, advice: [{ job: "pictures", pick: "best", licence: { name: "Klein Licence", commercial: "no" } }] as unknown as ImageModelVariant["advice"] });
    expect(html).toContain("Your first image model: Klein · 9.3 GB");
    expect(html).toContain("Recommended for this computer. The download also installs its mflux engine (about 1.3 GB). Klein Licence: no commercial use.");
    expect(buttons(html)).toEqual(["Download model", "Other models"]);
    expect(html).not.toMatch(/No models installed|Generate|Aspect ratio|More options|engine-missing/);
    expect(html).toContain("Your pictures show here once an image model is installed.");
  });

  it("offers no download of a model that cannot run here, and says why", () => {
    const large = absent({ fit: fit("wont-fit", 18, 8) });
    expect(buttons(large)).toEqual(["Open Image Models"]);
    expect(large).toContain("No picture model here fits this computer well. Klein asks for the least memory of those you can use here: about 18 GB, and a model can use about 8 GB on this computer.");
    const blocked = absent({ engineMissing: SDCPP_MISSING });
    expect(buttons(blocked)).toEqual(["Open Image Models"]);
    expect(blocked).toContain("No image model yet");
  });

  it("offers one that only just fits, with what to do first (FS-13)", () => {
    for (const row of [fit("wont-fit", 8.9, 9.6), fit("tight", 8.9, 9.7)]) {
      const html = absent({ fit: row });
      expect(buttons(html), row.status).toEqual(["Download model", "Other models"]);
      expect(html, row.status).toContain("It runs here with little memory to spare: close large apps first.");
      expect(html, row.status).not.toMatch(/fits this computer well|crash/);
    }
  });

  it("names the runtime that comes after the model", () => {
    const noRuntime = { imageRuntimeStatus: runtime({ realGenerationAvailable: false, message: "Install the GPU image runtime packages." }) };
    expect(absent({}, noRuntime)).toContain("It also needs the GPU runtime: this page offers to install that next.");
    expect(absent({ engine: "sdcpp", engineMissing: SDCPP_INSTALLABLE }, noRuntime)).not.toContain("GPU runtime");
  });
});

describe("Image Studio controls moved into Options and Expert", () => {
  it("still has the controls, each under a disclosure", () => {
    const html = render({ imageUseRandomSeed: false, imageSeedInput: "7" });
    for (const label of ["More options", "Expert", "Negative prompt", "Width", "Height", "Steps", "Guidance"]) {
      expect(html, label).toContain(label);
    }
    expect(html).toContain('id="disclosure-options"');
    expect(html).toContain('id="disclosure-expert"');
  });
});

describe("Image Studio more actions", () => {
  const t = (_key: string, options: Record<string, unknown>) =>
    String(options.defaultValue).replace(/\{(\w+)\}/g, (_m, name) => String(options[name]));
  const variant = makeImageVariant({ availableLocally: true });
  const other = makeImageVariant({ id: "other/model", name: "Other model" });
  const actions = { openLink: vi.fn(), preload: vi.fn(), unload: vi.fn() };
  const base = { selected: variant, loadedVariant: null, selectedLoaded: false, realGenerationAvailable: true, menuDisabled: false };

  it("offers the model card and Preload for an installed model that is not loaded", () => {
    const items = imageMenuItems(t, base, actions);
    expect(items.map((item) => item.id)).toEqual(["model-card", "load"]);
    expect(items[1].disabled).toBe(false);
  });

  it("offers Unload for the loaded model and Unload {name} for another loaded one", () => {
    expect(imageMenuItems(t, { ...base, selectedLoaded: true }, actions).map((item) => item.id)).toEqual(["model-card", "unload"]);
    const named = imageMenuItems(t, { ...base, loadedVariant: other }, actions);
    expect(named.map((item) => item.id)).toEqual(["model-card", "load", "unload-named"]);
    expect(named[2].label).toBe("Unload Other model");
  });

  it("disables load and unload while busy, and hides them without a working runtime", () => {
    const busy = imageMenuItems(t, { ...base, menuDisabled: true }, actions);
    expect(busy.find((item) => item.id === "load")?.disabled).toBe(true);
    expect(imageMenuItems(t, { ...base, realGenerationAvailable: false }, actions).map((item) => item.id)).toEqual(["model-card"]);
    expect(imageMenuItems(t, { ...base, selected: null }, actions)).toEqual([]);
  });
});

describe("Image Studio layout (D0173)", () => {
  it("puts the form, then the pinned cost strip with Generate, then the result", () => {
    const html = render();
    expect(html).toContain('class="studio-shell studio-shell--split" data-studio="image"');
    const order = ["studio-shell__form-body", 'id="disclosure-expert"', 'class="studio-shell__estimate"', "Generate image", 'class="studio-shell__results"'];
    const at = order.map((mark) => html.indexOf(mark));
    expect(at.every((index) => index >= 0), String(at)).toBe(true);
    expect([...at].sort((a, b) => a - b)).toEqual(at);
  });

  it("the memory warning names no total for a graphics card whose memory cannot be read", () => {
    const warning = (deviceMemoryGb: number | null) => {
      const imageSafety = assessImageGenerationSafety({ width: 1536, height: 1536, engine: "sdcpp", device: "vulkan", deviceMemoryGb, runtimeFootprintGb: 14.5 });
      expect(imageSafety.riskLevel).not.toBe("safe");
      return renderToStaticMarkup(<ImageStudioSafetyCallout imageSafety={imageSafety} imageBusy={false} onApplySafe={noop} onBrowseSmaller={noop} />);
    };
    expect(warning(16)).toMatch(/Model ≈ 1\d GB · this run peak ≈ \d+ GB of ~16 GB total\./);
    expect(warning(null)).toContain("callout");
    expect(warning(null)).not.toContain("this run peak");
  });

  it("leaves an unknown disk figure out of the cost strip", () => {
    expect(render()).not.toContain("not estimated");
  });

  it("shows the newest image large with two buttons, the rest in the menu, and the way to the Gallery", () => {
    const artifact = {
      artifactId: "a1", modelId: "m", modelName: "FLUX.1 Schnell", prompt: "A lighthouse", width: 1024, height: 1024,
      steps: 4, guidance: 1, seed: 7, durationSeconds: 6.8, previewUrl: "data:image/png;base64,AA==", createdAt: "2026-12-05T10:00:00Z",
    } as unknown as ImageStudioTabProps["recentImageOutputs"][number];
    const html = render({ recentImageOutputs: [artifact], imageOutputs: [artifact] });
    expect(html).toContain("A lighthouse · FLUX.1 Schnell · 1024 x 1024 · 4 steps");
    expect(html.match(/class="studio-result__actions">(.*?)<div class="action-menu"/)?.[1].match(/<button/g)).toHaveLength(2);
    expect(html).toContain("Use same settings");
    expect(html).toContain("Vary seed");
    expect(html).toContain("Open Gallery");
  });
});

describe("Image Studio sizes (D0174)", () => {
  const sizeIds = (html: string) => [...html.matchAll(/data-size="([\d.]+)"/g)].map((match) => match[1]);

  it("offers six common shapes with the rest behind More, and says what a shape is for", () => {
    const html = render();
    for (const shape of ["1:1", "3:2", "2:3", "4:5", "16:9", "9:16"]) expect(html, shape).toContain(`>${shape}</button>`);
    expect(html).toMatch(/title="Portrait post · \d+ x \d+"[^>]*>4:5<\/button>/);
    expect(html).toMatch(/title="\d+ x \d+"[^>]*>3:2<\/button>/);
    for (const shape of ["4:3", "3:4", "21:9"]) expect(html, shape).not.toContain(`>${shape}</button>`);
    expect(html).toMatch(/aria-expanded="false">More<\/button>/);
  });

  it("shows a rare shape that is in use", () => {
    expect(render({ imageWidth: 1152, imageHeight: 896 })).toContain(">4:3</button>");
  });

  it("does not offer a size above the model's limit, and says so once", () => {
    const html = render({}, { maxSide: 1536 });
    expect(sizeIds(html)).toEqual(["0.5", "1", "2"]);
    expect(html.match(/Larger sizes are above this model/g)).toHaveLength(1);
  });

  it("moves sizes this computer has no memory for under More options, with one line saying so", () => {
    const html = render({ imageRuntimeStatus: runtime({ deviceMemoryGb: 8 }) }, { sizeGb: 6 });
    const firstRow = sizeIds(html.slice(0, html.indexOf('id="disclosure-options"')));
    const underMore = sizeIds(html.slice(html.indexOf('data-group="larger-sizes"')));
    expect(firstRow.length).toBeGreaterThan(0);
    expect(underMore.length).toBeGreaterThan(0);
    expect([...firstRow, ...underMore].sort()).toEqual(["0.5", "1", "2", "4", "8"]);
    expect(html.match(/Larger sizes need more memory than this computer has/g)).toHaveLength(1);
  });

  it("keeps the normal sizes on the first row when the model alone is over the memory", () => {
    const html = render(
      { imageWidth: 2816, imageHeight: 2816, imageRuntimeStatus: runtime({ deviceMemoryGb: 8 }) },
      { sizeGb: 9, runtimeFootprintGb: 9, runtimeFootprintCudaGb: 9 },
    );
    expect(sizeIds(html.slice(0, html.indexOf('id="disclosure-options"')))).toEqual(["0.5", "1", "2", "4", "8"]);
    expect(html).not.toContain('data-group="larger-sizes"');
    expect(html).not.toContain("Larger sizes need more memory");
  });

  it("puts the Random seed tick box beside its label", () => {
    expect(render({})).toMatch(/<label class="check-row[^"]*"><input type="checkbox"[^>]*\/?><span>Random seed<\/span><\/label>/);
  });
});

describe("Image Studio closed groups (D0175)", () => {
  it("shows a summary and no changed mark at the defaults", () => {
    const html = render({ imageSteps: 24, imageGuidance: 6, imageCfgDecay: false });
    expect(html).toContain("Random seed");
    expect(html).toContain("Model defaults");
    expect(html).not.toContain("disclosure__changed");
    expect(html).not.toContain("disclosure__reset");
  });

  it("counts what was changed in each group and offers Reset", () => {
    const html = render({
      imageBatchSize: 2, imageUseRandomSeed: false, imageSeedInput: "7", imageNegativePrompt: "blurry",
      imageSteps: 30, imageGuidance: 6, imageCfgDecay: false,
    });
    expect(html).toContain('<span class="disclosure__changed">3 changed</span>');
    expect(html).toContain('<span class="disclosure__changed">1 changed</span>');
    expect(html).toContain("Reset More options to the model");
    expect(html).toContain("Reset Expert to the model");
  });

  it("takes a distilled model's own steps as its default", () => {
    const html = render({ imageSteps: 4, imageGuidance: 6, imageCfgDecay: false }, { defaultSteps: 4, stepPresets: { fast: 4, balanced: 4, quality: 4 } });
    expect(html).not.toContain("disclosure__changed");
  });

  it("shows steps and guidance once, with the recommendation as one line", () => {
    const html = render({ imageSteps: 24, imageGuidance: 6 }, {
      recommendedSettings: {
        hardwareBucket: "cuda-24", basis: "estimated", settings: { steps: 28, guidance: 4 }, reasons: {},
      } as unknown as ImageModelVariant["recommendedSettings"],
    });
    expect(html).toContain("Recommended for this computer: Steps 28 · Guidance 4");
    expect(html).toContain("Apply recommended");
    expect(html.match(/type="number" min="1" max="100"/g)).toHaveLength(1);
    expect(html).not.toContain("Recommended for this machine");
  });
});

describe("Image Studio quality presets follow the model (M4)", () => {
  const dev = { defaultSteps: 50, cfgOverride: 3.5, stepPresets: { fast: 25, balanced: 50, quality: 75 } };
  const presets = (html: string) =>
    [...html.matchAll(/aria-pressed="(true|false)" title="[^"]*?· (\d+ steps)">([^<]+)</g)].map(([, on, steps, label]) => `${label} ${steps}${on === "true" ? " *" : ""}`);
  const runs = (html: string) => html.match(/data-testid="image-run-steps">([^<]*)</)?.[1];

  it("says how many steps each one runs, and marks the one in use", () => {
    const html = render({ imageSteps: 50, imageGuidance: 3.5 }, dev);
    expect(presets(html)).toEqual(["Fast 25 steps", "Balanced 50 steps *", "High quality 75 steps"]);
    expect(runs(html)).toBe("50 steps");
    expect(presets(render({ imageSteps: 31, imageGuidance: 3.5 }, dev)).filter((line) => line.endsWith("*"))).toEqual([]);
  });

  it("shows one preset where two would run the same count", () => {
    const klein = { defaultSteps: 8, cfgOverride: 1, stepPresets: { fast: 8, balanced: 8, quality: 16 } };
    expect(presets(render({ imageSteps: 8 }, klein))).toEqual(["Balanced 8 steps *", "High quality 16 steps"]);
  });

  it("offers no step count where the engine sets it itself", () => {
    const iris = { engine: "mflux", defaultSteps: 4, cfgOverride: 1, fixedSteps: true, acceptsGuidance: false, stepPresets: { fast: 4, balanced: 4, quality: 4 } };
    const html = render({ imageSteps: 4 }, iris);
    expect(runs(html)).toBe("4 steps");
    expect(html).not.toMatch(/type="number" min="1" max="100"/);
  });

  it("shows the ten steps of an Align Your Steps sampler, whatever the field said", () => {
    const sdxl = { repo: "stabilityai/stable-diffusion-xl-base-1.0", defaultSteps: 40, cfgOverride: 5, stepPresets: { fast: 20, balanced: 40, quality: 60 } };
    const html = render({ imageSteps: 40, imageSampler: "ays_dpmpp_2m_sdxl" }, sdxl);
    expect(runs(html)).toBe("10 steps");
    expect(html).toMatch(/max="100"[^>]*disabled=""[^>]*value="10"/);
  });
});

describe("Image Studio time estimate with Preview on (M20)", () => {
  const seconds = (html: string) => html.match(/About [^<]*/)?.[0];
  const row = { estimatedGenerationSeconds: 400, estimateRef: { width: 1024, height: 1024, frames: 1, steps: 20 } };

  it("is the smaller run's, not the full size's", () => {
    const full = render({ imageSteps: 20 }, row);
    const preview = render({ imageSteps: 20, imageDraftMode: true }, row);
    expect(seconds(full)).toBeTruthy();
    expect(seconds(preview)).not.toBe(seconds(full));
    expect(seconds(preview)).toBe(seconds(render({ imageSteps: 20, imageWidth: 512, imageHeight: 512 }, row)));
    // A model with a smallest side runs at that side, Preview or not.
    expect(seconds(render({ imageSteps: 20, imageDraftMode: true }, { ...row, minSide: 1024 }))).toBe(seconds(full));
  });
});

describe("Image Studio pictures and the chosen model", () => {
  const pictures = [0, 1].map((n) => ({ path: `/pictures/ada-${n}.png`, name: `ada-${n}.png` }));

  it("says that only the first picture is used when a one-picture model has more", () => {
    const html = render({ imageReferences: pictures }, { maxReferenceImages: 1, pictureInput: { use: "redraw", count: 1, endFrame: false, soundGuide: false } });
    expect(html).toContain("Only the first picture is used: this model takes one.");
    expect(render({ imageReferences: pictures.slice(0, 1) }, { maxReferenceImages: 1 })).not.toContain("Only the first picture");
    expect(render({ imageReferences: pictures }, { maxReferenceImages: 4 })).not.toContain("Only the first");
  });
});
