import type { Page, Route } from "@playwright/test";

/**
 * Mocks for specs that open a Models page, a gallery or a library with things on disk: catalogue rows marked as
 * downloaded, chat models in the library, saved images, clips, tracks and voice items. The catalogues are the
 * backend's own; nothing is downloaded, loaded or made.
 */

/** A one-second 320 x 192 VP9 clip (700 bytes). */
export const CLIP_WEBM = Buffer.from(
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

const HUES = [205, 28, 140, 330, 265, 55, 180, 0];

/** A small drawn picture, so a card has something to show without a file. */
export function picture(index: number, width = 320, height = 320): string {
  const hue = HUES[index % HUES.length];
  const svg =
    `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}">`
    + `<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="hsl(${hue},60%,42%)"/>`
    + `<stop offset="1" stop-color="hsl(${(hue + 60) % 360},55%,18%)"/></linearGradient></defs>`
    + `<rect width="100%" height="100%" fill="url(#g)"/><circle cx="${width * 0.7}" cy="${height * 0.3}" r="${height * 0.12}" fill="hsl(${hue},80%,82%)"/>`
    + `<path d="M0 ${height * 0.8} L${width * 0.4} ${height * 0.5} L${width} ${height * 0.85} L${width} ${height} L0 ${height}Z" fill="hsl(${hue},40%,10%)"/></svg>`;
  return `data:image/svg+xml;base64,${Buffer.from(svg).toString("base64")}`;
}

export type Host = "pc" | "mac";

export interface ProjectRef {
  id: string;
  name: string;
}

const CHAT_LIBRARY = [
  { name: "Qwen3.6-35B-A3B-Q4_K_M", file: "Qwen3.6-35B-A3B-Q4_K_M.gguf", format: "GGUF", quantization: "Q4_K_M", backend: "llama.cpp", sizeGb: 21.4 },
  { name: "gemma-4-12b-it-Q4_K_M", file: "gemma-4-12b-it-Q4_K_M.gguf", format: "GGUF", quantization: "Q4_K_M", backend: "llama.cpp", sizeGb: 7.3 },
  { name: "Mistral-Small-3.2-24B-Q5_K_M", file: "Mistral-Small-3.2-24B-Q5_K_M.gguf", format: "GGUF", quantization: "Q5_K_M", backend: "llama.cpp", sizeGb: 16.8 },
];

/** The host the page believes it runs on and, when asked, three chat models on disk. */
export async function mockWorkspace(page: Page, world: { host?: Host; chatModels?: boolean } = {}): Promise<void> {
  await page.route("**/api/workspace", async (route: Route) => {
    const response = await route.fetch();
    const body = await response.json();
    body.system = world.host === "mac"
      ? { ...body.system, platform: "Darwin", arch: "arm64", gpuVramTotalGb: null, totalMemoryGb: 64 }
      : { ...body.system, platform: "Windows", arch: "AMD64", gpuVramTotalGb: 24 };
    if (world.chatModels) {
      body.library = CHAT_LIBRARY.map((item) => ({
        name: item.name,
        path: `C:/Models/${item.file}`,
        format: item.format,
        quantization: item.quantization,
        backend: item.backend,
        sizeGb: item.sizeGb,
        lastModified: "2026-11-30 10:00:00",
        actions: [],
        directoryId: "default",
        directoryLabel: "Models",
        directoryPath: "C:/Models",
        maxContext: 32768,
      }));
    }
    await route.fulfill({ response, json: body });
  });
}

/** Marks the first `count` rows of a catalogue answer as downloaded (rows a host filter would hide are skipped). */
async function markInstalled(page: Page, url: string, count: number, skip: (variant: Record<string, unknown>) => boolean): Promise<void> {
  await page.route(url, async (route: Route) => {
    const response = await route.fetch();
    const body = await response.json();
    let left = count;
    for (const family of body.families ?? []) {
      for (const variant of family.variants ?? []) {
        if (left <= 0 || skip(variant)) continue;
        Object.assign(variant, { availableLocally: true, hasLocalData: true, localStatusReason: null });
        left -= 1;
      }
    }
    await route.fulfill({ response, json: body });
  });
}

export async function mockImageModels(page: Page, installed = 3): Promise<void> {
  await markInstalled(page, "**/api/images/catalog", installed, (variant) => variant.engine === "mflux" || Boolean(variant.gated));
}

export async function mockVideoModels(page: Page, installed = 2): Promise<void> {
  await markInstalled(page, "**/api/video/catalog", installed, (variant) => Boolean(variant.gated));
}

/** The music lane the runtime answer names: "cuda" on the PC, "mlx" on a Mac. */
export async function mockMusicLane(page: Page, host: Host): Promise<void> {
  await page.route("**/api/music/runtime", async (route: Route) => {
    const response = await route.fetch();
    const body = await response.json();
    body.runtime = { ...body.runtime, lane: host === "mac" ? "mlx" : "cuda", unavailableReason: null, unavailableCode: null };
    if (body.runtime.sound) body.runtime.sound = { ...body.runtime.sound, lane: host === "mac" ? "mps" : "cuda", unavailableReason: null, unavailableCode: null };
    await route.fulfill({ response, json: body });
  });
}

const IMAGE_PROMPTS = [
  "A lighthouse on dark rocks at dusk",
  "A red kite over a windy beach",
  "A very long title that a person typed without thinking about how much room a card has, with a second clause",
  "A fox crosses a snowy field",
  "Rain on a tin roof, close up",
  "A paper boat in a gutter",
];

export function image(index: number, project: ProjectRef | null = null) {
  const wide = index % 3 === 1;
  return {
    artifactId: `img-${index}`,
    modelId: "black-forest-labs/FLUX.2-klein-4B",
    modelName: index % 4 === 3 ? "Qwen-Image-2.1 Turbo" : "FLUX.2 Klein 4B",
    prompt: IMAGE_PROMPTS[index % IMAGE_PROMPTS.length],
    width: wide ? 1344 : 1024,
    height: wide ? 768 : 1024,
    steps: 4,
    guidance: 1,
    seed: 100 + index,
    createdAt: new Date(Date.UTC(2026, 11, 4, 9, 30 - index)).toISOString(),
    durationSeconds: 6.8,
    previewUrl: picture(index, wide ? 448 : 320, wide ? 256 : 320),
    imagePath: `C:/images/img-${index}.png`,
    runtimeLabel: "diffusers",
    projectId: project?.id ?? null,
    projectName: project?.name ?? null,
  };
}

export async function mockImageGallery(page: Page, outputs: ReturnType<typeof image>[]): Promise<void> {
  await page.route("**/api/images/outputs", (route: Route) => route.fulfill({ json: { outputs } }));
}

export function clip(index: number, project: ProjectRef | null = null) {
  return {
    artifactId: `clip-${index}`,
    modelId: "OzzyGT/LTX-2.3-Distilled-bnb-nf4",
    modelName: "LTX-2.3 · distilled 4-bit (diffusers)",
    prompt: ["A beam sweeps over the sea at night", "A red kite over a windy beach", "Rain on a tin roof, slow push in", "A fox crosses a snowy field"][index % 4],
    width: 768,
    height: 512,
    numFrames: 97,
    fps: 24,
    steps: 8,
    guidance: 1,
    seed: 1000 + index,
    createdAt: new Date(Date.UTC(2026, 11, 4, 10, 30 - index)).toISOString(),
    durationSeconds: 61.3,
    clipDurationSeconds: 4,
    videoPath: `C:/clips/clip-${index}.mp4`,
    hasAudio: index % 2 === 0,
    runtimeLabel: "diffusers",
    projectId: project?.id ?? null,
    projectName: project?.name ?? null,
  };
}

export interface VideoGalleryRequests {
  /** Clip ids whose whole file was asked for, in order. */
  files: string[];
  /** Clip ids whose poster frame was asked for, in order. */
  posters: string[];
}

/** Saved clips with a file route and a poster route; `posters: false` answers 404 as a backend without ffmpeg would. */
export async function mockVideoGallery(page: Page, outputs: ReturnType<typeof clip>[], options: { posters?: boolean } = {}): Promise<VideoGalleryRequests> {
  const seen: VideoGalleryRequests = { files: [], posters: [] };
  await page.route("**/api/video/outputs", (route: Route) => route.fulfill({ json: { outputs } }));
  await page.route("**/api/video/outputs/*/file", (route: Route) => {
    seen.files.push(/outputs\/([^/]+)\/file/.exec(route.request().url())![1]);
    return route.fulfill({ status: 200, contentType: "video/webm", body: CLIP_WEBM });
  });
  await page.route("**/api/video/outputs/*/poster", (route: Route) => {
    const id = /outputs\/([^/]+)\/poster/.exec(route.request().url())![1];
    seen.posters.push(id);
    if (options.posters === false) return route.fulfill({ status: 404, json: { detail: "no poster" } });
    const index = Number(id.replace(/\D+/g, "")) || 0;
    const svg = Buffer.from(picture(index, 384, 256).split(",")[1], "base64");
    return route.fulfill({ status: 200, contentType: "image/svg+xml", body: svg });
  });
  return seen;
}

export function track(index: number, kind: "track" | "sound", project: ProjectRef | null = null) {
  const at = Date.UTC(2026, 11, 4, 8, 30 - index) / 1000;
  return {
    id: `m-${index}`,
    kind,
    title: kind === "sound" ? `Glass breaking on a stone floor ${index}` : index === 3 ? "A very long title that a person typed without thinking about how much room a card has" : `Harbour lights ${index}`,
    caption: "warm analog synths, slow tempo, female vocal, rain on a tin roof",
    lyrics: "",
    tags: index % 2 === 0 ? ["demo"] : [],
    createdAt: at,
    updatedAt: at,
    audio: "wav",
    modelName: kind === "sound" ? "Stable Audio 3 Small SFX" : "ACE-Step 1.5 XL turbo (large)",
    seed: 1000 + index,
    durationS: kind === "sound" ? 5 : 180,
    sizeBytes: 42_000_000,
    projectId: project?.id ?? null,
    projectName: project?.name ?? null,
  };
}

export async function mockMusicLibrary(page: Page, items: ReturnType<typeof track>[]): Promise<void> {
  await page.route(/\/api\/music\/library(\?.*)?$/, (route: Route) =>
    route.fulfill({ json: { items, count: items.length, diskBytes: items.length * 42_000_000 } }),
  );
}

export function voiceItem(index: number, kind: "speech" | "transcript", project: ProjectRef | null = null) {
  const at = Date.UTC(2026, 11, 4, 7, 30 - index) / 1000;
  return {
    id: `v-${index}`,
    kind,
    title: kind === "speech" ? `Narration take ${index}` : `Interview notes ${index}`,
    preview: kind === "speech" ? "The harbour was quiet that morning, and the lamps were still lit." : "So the first thing we noticed was the sound of the rain on the roof.",
    createdAt: at,
    updatedAt: at,
    audio: kind === "speech" ? ".wav" : null,
    voice: kind === "speech" ? "af_heart" : null,
    speakers: {},
    speakerCount: kind === "transcript" ? 2 : 0,
    durationS: kind === "speech" ? 6 : 95,
    projectId: project?.id ?? null,
    projectName: project?.name ?? null,
  };
}

export async function mockVoiceLibrary(page: Page, items: ReturnType<typeof voiceItem>[]): Promise<void> {
  await page.route(/\/api\/voice\/library(\?.*)?$/, (route: Route) => route.fulfill({ json: { items } }));
}
