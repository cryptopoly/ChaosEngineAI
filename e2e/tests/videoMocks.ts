import type { Page, Route } from "@playwright/test";

/**
 * Mocks for specs that open Video Studio with models on disk, a ready engine and saved clips. The catalogue is the
 * backend's own, with the named rows marked as downloaded; nothing is loaded, downloaded or rendered.
 */

/** A one-second 320 x 192 VP9 clip (700 bytes), so the result area has something to play. */
const CLIP_WEBM = Buffer.from(
  "GkXfo59ChoEBQveBAULygQRC84EIQoKEd2VibUKHgQJChYECGFOAZwEAAAAAAAKMEU2bdLpNu4tTq4QVSalmU6yBoU27i1OrhBZUrmtTrIHWTb"
  + "uMU6uEElTDZ1OsggEzTbuMU6uEHFO7a1OsggJ27AEAAAAAAABZAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
  + "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAVSalmsCrXsYMPQkBNgIxMYXZmNjMuMS4xMDJXQYxMYXZmNjMuMS"
  + "4xMDJEiYhAj0AAAAAAABZUrmvYrgEAAAAAAABP14EBc8WIuC6NfYZXAgWcgQAitZyDdW5kiIEAhoVWX1ZQOYOBASPjg4QO5rKA4JGwggFAuoHA"
  + "moECVbCEVbmBAVXugQDsAQAAAAAAAAIAABJUw2f+c3OfY8CAZ8iZRaOHRU5DT0RFUkSHjExhdmY2My4xLjEwMnNz2WPAi2PFiLgujX2GVwIFZ8"
  + "ikRaOHRU5DT0RFUkSHl0xhdmM2My4xLjEwMiBsaWJ2cHgtdnA5Z8ihRaOIRFVSQVRJT05Eh5MwMDowMDowMS4wMDAwMDAwMDAAH0O2dUC654EA"
  + "o+yBAACAgkmDQgAT8Av2CDgkHBkiAADgYfDeq+j8djGETW60AAAlzf/SddobnH/8/H/ZO4h85QkX6CkonHEeusJ15NqJPYVS6l4ZBpzc8OFRf9"
  + "77V5UjRXgExonfiBJPaQk5lM3i3LOKLEUVgwCjloEA+gCGAECSHBBbgAADIAAAWjUXrhCjloEB9ACGAECSHBBagAADIAAAWjUXrhCjl4EC7gCG"
  + "AECSHBBbgAADIAAAWja7wb40HFO7a5G7j7OBALeK94EB8YIBtvCBAw==",
  "base64",
);

export const LTX_PC = "OzzyGT/LTX-2.3-Distilled-bnb-nf4";
export const WAN_SMALL = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers";
export const WAN_22 = "Wan-AI/Wan2.2-TI2V-5B-Diffusers";
export const LTX_MAC = "dgrauet/ltx-2.3-mlx-q4";

/** What the backend says of the small Wan row on an NVIDIA card of this size (it runs offloaded on 16 GB). The one
 * served is for the computer the backend of the test runs on. */
const WAN_SMALL_FIT: Record<number, { status: string; needGb: number; inParts?: boolean }> = {
  12: { status: "wont-fit", needGb: 16.7 },
  16: { status: "tight", needGb: 12.5, inParts: true },
  24: { status: "fits", needGb: 16.7 },
};

export function clip(i: number, extra: Record<string, unknown> = {}) {
  return {
    artifactId: `studio-clip-${i}`,
    modelId: LTX_PC,
    modelName: "LTX-2.3 · distilled 4-bit (diffusers)",
    prompt: ["A beam sweeps over the sea at night", "A red kite over a windy beach", "Rain on a tin roof, slow push in", "A fox crosses a snowy field"][(i - 1) % 4],
    width: 768,
    height: 512,
    numFrames: 97,
    fps: 24,
    steps: 8,
    guidance: 1,
    seed: 1000 + i,
    createdAt: new Date(Date.UTC(2026, 11, 1, 12, 0, 0) - i * 3_600_000).toISOString(),
    durationSeconds: 61,
    clipDurationSeconds: 4,
    videoPath: `C:/clips/studio-clip-${i}.mp4`,
    hasAudio: true,
    projectId: null,
    projectName: null,
    ...extra,
  };
}

export interface VideoWorld {
  /** "pc": Windows with a 24 GB NVIDIA card. "mac": Apple Silicon with 64 GB. */
  host?: "pc" | "mac";
  /** Variant ids marked as downloaded. */
  installed?: string[];
  /** Saved clips, newest first. */
  clips?: number;
  /** The repo the engine has in memory, when one is loaded. */
  loadedRepo?: string | null;
  /** PC only: the video card's memory in GB (24 when left out). */
  vramGb?: number;
  /** Overrides for single clips by position (0 is the newest), e.g. the model that made one. */
  clipOverrides?: Record<number, Record<string, unknown>>;
  /** Mac only: whether the LTX-2.3 MLX engine is installed. */
  ltx2Installed?: boolean;
}

/** The LTX-2.3 MLX row a backend serves only on a Mac, built from the PC row the catalogue does carry. */
function macLtxRow(template: Record<string, unknown>, installed: boolean) {
  return {
    ...template,
    id: LTX_MAC,
    familyId: "ltx-2",
    name: "LTX-2.3 · distilled q4 (ltx-2-mlx)",
    provider: "Lightricks · dgrauet",
    repo: LTX_MAC,
    link: `https://huggingface.co/${LTX_MAC}`,
    runtime: "ltx-2-mlx (MLX native)",
    cudaOnly: false,
    sizeGb: 28.5,
    runtimeFootprintGb: 20,
    estimatedGenerationSeconds: 155,
    estimateRef: { width: 768, height: 512, frames: 97, steps: 8, fixed: 0.1, quad: 1000000000, ignoresSteps: true },
    lipSync: { engine: "ltx-2-mlx a2v --distilled", basis: "untested", minSeconds: 3, maxSeconds: 8 },
    slowOn: [],
    fit: { status: "fits", needGb: 20, usableGb: 48, headroomPct: 58, reason: "About 20 GB while it runs", basis: "measured" },
    availableLocally: installed,
    hasLocalData: installed,
  };
}

/**
 * The CUDA-only LTX-2.3 diffusers row a backend serves only off a Mac (``cudaOnly`` rows are dropped on Apple
 * Silicon), built from an LTX-2.3 row the Mac catalogue does carry, with the PC row's facts from
 * backend_service/catalog/video_models.py and size_limits.py. Lets the "pc" world run against a backend on a Mac.
 */
function pcLtxRow(template: Record<string, unknown>, installed: boolean) {
  return {
    ...template,
    id: LTX_PC,
    familyId: "ltx-2-diffusers",
    name: "LTX-2.3 · distilled 4-bit (diffusers)",
    provider: "Lightricks · OzzyGT (conversion)",
    repo: LTX_PC,
    link: `https://huggingface.co/${LTX_PC}`,
    runtime: "diffusers LTX2Pipeline",
    styleTags: ["general", "fast", "motion", "audio", "quantized"],
    cudaOnly: true,
    fixedSampler: true, // the backend says so for every distilled LTX row
    sizeGb: 31,
    runtimeFootprintGb: 22.5,
    runtimeFootprintCudaGb: undefined,
    loadMemoryGb: 26,
    footprintBasis: "measured",
    footprintMeasuredOn: "cuda",
    clipMemoryGb: undefined,
    downloadFiles: undefined,
    downloadCompanions: undefined,
    estimatedGenerationSeconds: 70,
    estimateRef: { width: 768, height: 512, frames: 97, steps: 8, ignoresSteps: true },
    slowOn: [{ platform: "cpu-only", basis: "expected", reason: "no-gpu-cpu" }],
    maxSide: 1280,
    maxPixels: 1280 * 720,
    nativeSide: 768,
    engineMissing: null, // diffusers, whatever the Mac row it is built from lacks on the backend's own computer
    fit: { status: "tight", needGb: 22.5, usableGb: 24, headroomPct: 6, reason: "Peak memory 22.5 GB (measured)", basis: "measured", inParts: true },
    availableLocally: installed,
    hasLocalData: installed,
    localStatusReason: null,
  };
}

/** The backend's mark on the LTX-2.3 MLX rows while their engine is not installed. */
const LTX_ENGINE_GAP = { engine: "ltx2-mlx", name: "LTX-2.3 MLX", installable: true, downloadGb: 1, message: "" };

export async function mockVideoStudio(page: Page, world: VideoWorld = {}): Promise<{ fileRequests: Set<string>; fileRequestLog: string[] }> {
  const host = world.host ?? "pc";
  const installed = new Set(world.installed ?? [LTX_PC, WAN_SMALL]);
  const clips = Array.from({ length: world.clips ?? 3 }, (_, i) => clip(i + 1, world.clipOverrides?.[i]));
  const fileRequests = new Set<string>();
  const fileRequestLog: string[] = [];

  await page.route("**/api/workspace", async (route: Route) => {
    const response = await route.fetch();
    const body = await response.json();
    body.system = host === "mac"
      ? { ...body.system, platform: "Darwin", arch: "arm64", gpuVramTotalGb: null, totalMemoryGb: 64 }
      : { ...body.system, platform: "Windows", arch: "x86_64", gpuVramTotalGb: world.vramGb ?? 24 };
    await route.fulfill({ response, json: body });
  });
  await page.route("**/api/video/catalog", async (route: Route) => {
    const response = await route.fetch();
    const body = await response.json();
    let template: Record<string, unknown> | null = null;
    for (const family of body.families) {
      for (const variant of family.variants) {
        if (variant.id === LTX_PC) template = variant;
        if (installed.has(variant.id)) {
          variant.availableLocally = true;
          variant.hasLocalData = true;
          variant.localStatusReason = null;
        }
        const onCard = host === "pc" && variant.id === WAN_SMALL ? WAN_SMALL_FIT[world.vramGb ?? 24] : null;
        if (onCard) variant.fit = { ...variant.fit, ...onCard, usableGb: world.vramGb ?? 24 };
      }
    }
    // A backend with an NVIDIA card sends its own row, sized for that card and what is free on it: pin it to the same one.
    if (host === "pc" && template) Object.assign(template, pcLtxRow(template, installed.has(LTX_PC)));
    if (host === "pc" && !template) {
      // A backend on a Mac: no CUDA-only rows, and MLX rows a PC never gets.
      const ltxMlx = body.families
        .flatMap((family: { variants: Record<string, unknown>[] }) => family.variants)
        .find((variant: Record<string, unknown>) => variant.id === LTX_MAC);
      body.families = body.families
        .map((family: { variants: Record<string, unknown>[] }) => ({
          ...family,
          variants: family.variants.filter((variant) => !String(variant.runtime ?? "").includes("(MLX native)")),
        }))
        .filter((family: { variants: unknown[] }) => family.variants.length > 0);
      if (ltxMlx) {
        body.families.unshift({
          id: "ltx-2-diffusers",
          name: "LTX-2.3 (diffusers)",
          provider: "Lightricks",
          headline: "LTX-2.3 on NVIDIA",
          summary: "LTX-2.3 on diffusers for NVIDIA GPUs",
          updatedLabel: "Diffusers · NVIDIA",
          badges: [],
          defaultVariantId: LTX_PC,
          variants: [pcLtxRow(ltxMlx, installed.has(LTX_PC))],
        });
      }
    }
    if (host === "mac" && template) {
      body.families = body.families.filter((family: { id: string }) => family.id !== "ltx-2-diffusers");
      body.families.unshift({
        id: "ltx-2",
        name: "LTX-2",
        provider: "Lightricks",
        headline: "LTX-2 on MLX",
        summary: "LTX-2 on Apple Silicon",
        updatedLabel: "",
        badges: [],
        defaultVariantId: LTX_MAC,
        variants: [macLtxRow(template, installed.has(LTX_MAC))],
      });
    }
    for (const variant of body.families.flatMap((family: { variants: Record<string, unknown>[] }) => family.variants)) {
      if (variant.id === LTX_MAC) variant.engineMissing = world.ltx2Installed === false ? LTX_ENGINE_GAP : null;
    }
    await route.fulfill({ response, json: body });
  });
  const runtime = host === "mac"
    ? {
        activeEngine: "diffusers",
        realGenerationAvailable: true,
        device: null,
        expectedDevice: "mps",
        deviceMemoryGb: 64,
        missingDependencies: [],
        loadedModelRepo: world.loadedRepo ?? null,
        message: "Real local video generation is available. Video Studio runs downloaded video models on the diffusers runtime.",
      }
    : {
        activeEngine: "diffusers",
        realGenerationAvailable: true,
        device: world.loadedRepo ? "cuda" : null,
        expectedDevice: "cuda",
        deviceMemoryGb: world.vramGb ?? 24,
        missingDependencies: [],
        loadedModelRepo: world.loadedRepo ?? null,
        message: "Real local video generation is available. Video Studio runs downloaded video models on the diffusers runtime.",
      };
  await page.route("**/api/video/runtime", (route: Route) => route.fulfill({ json: { runtime } }));
  await page.route("**/api/video/mlx-runtime", (route: Route) =>
    route.fulfill({
      json: {
        runtime: host === "mac"
          ? { activeEngine: "mlx-video", realGenerationAvailable: true, device: "mps", expectedDevice: "mps", deviceMemoryGb: 64, missingDependencies: [], message: "mlx-video is ready." }
          : { activeEngine: "mlx-video", realGenerationAvailable: false, device: null, expectedDevice: null, missingDependencies: [], message: "mlx-video runs on Apple Silicon only." },
      },
    }),
  );
  await page.route("**/api/setup/ltx2-status", (route: Route) =>
    route.fulfill({ json: { supported: host === "mac", installed: host === "mac" && world.ltx2Installed !== false, version: null, installedAt: null, pinned: null, venvPath: null, repos: [LTX_MAC] } }),
  );
  await page.route("**/api/video/outputs", (route: Route) => route.fulfill({ json: { outputs: clips } }));
  await page.route("**/api/video/outputs/*/file", (route: Route) => {
    const id = /outputs\/([^/]+)\/file/.exec(route.request().url())![1];
    fileRequests.add(id);
    fileRequestLog.push(id);
    return route.fulfill({ status: 200, contentType: "video/webm", body: CLIP_WEBM });
  });
  return { fileRequests, fileRequestLog };
}
