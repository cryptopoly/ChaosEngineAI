import { deflateSync } from "node:zlib";
import type { Page, Route } from "@playwright/test";
import { silentWavBase64 } from "./voiceMocks";

// Mocked routes for the Music and Sounds Studio and the Upscale page (UX declutter phase 4). The music catalogue is
// the backend's own with every row marked installed; the runtime, estimates, runs and the upscale add-on, its rows
// and jobs are answered here. Nothing is installed, downloaded or run.

export type Host = "pc" | "mac";

/** The workspace answer says Windows with a 24 GB NVIDIA card, or an Apple Silicon Mac with 64 GB. */
export async function mockHost(page: Page, host: Host): Promise<void> {
  await page.route("**/api/workspace", async (route: Route) => {
    const response = await route.fetch();
    const body = await response.json();
    body.system = host === "mac"
      ? { ...body.system, platform: "Darwin", arch: "arm64", gpuVramTotalGb: null, totalMemoryGb: 64 }
      : { ...body.system, platform: "Windows", arch: "x86_64", gpuVramTotalGb: 24 };
    await route.fulfill({ response, json: body });
  });
}

const WAV = Buffer.from(silentWavBase64(2), "base64");

export function track(i: number, kind: "track" | "sound", over: Record<string, unknown> = {}) {
  return {
    id: `${kind}-${i}`, kind, title: kind === "sound" ? `Door creaking open ${i}` : `Harbour lights ${i}`,
    caption: kind === "sound" ? "heavy wooden door creaking open" : "warm lo-fi piano, vinyl crackle, 85 bpm",
    lyrics: "", tags: [], createdAt: 1_790_000_000 + i, updatedAt: 1_790_000_000 + i, audio: "flac",
    model: kind === "sound" ? "stabilityai/stable-audio-open-small" : "ACE-Step/Ace-Step1.5",
    modelName: kind === "sound" ? "Stable Audio Open Small" : "ACE-Step 1.5 turbo", seed: 8140 + i,
    durationS: kind === "sound" ? 5 : 60, jobSeconds: kind === "sound" ? 4 : 16, sizeBytes: kind === "sound" ? 900_000 : 6_200_000,
    loop: false, ...over,
  };
}

export interface MusicWorld {
  host?: Host;
  /** The music pack and every music row look installed (default true). */
  musicReady?: boolean;
  /** The sounds pack and every sound row look installed (default true). */
  soundsReady?: boolean;
}

/** Music and Sounds past their install gates; Make track and Make sound answer at once with finished items. */
export async function mockMusic(page: Page, world: MusicWorld = {}): Promise<{ runs: number }> {
  const host = world.host ?? "pc";
  const musicReady = world.musicReady !== false;
  const soundsReady = world.soundsReady !== false;
  const seen = { runs: 0 };
  await page.route("**/api/busy-advice*", (route: Route) =>
    route.fulfill({ json: { advice: { level: "ok", message: "", jobs: [], combinedPeakGb: 10, totalGb: 64, availableGb: 40, footprintGb: 10 } } }),
  );
  await page.route("**/api/music/catalog", async (route: Route) => {
    const response = await route.fetch();
    const body = await response.json();
    for (const family of body.families) {
      const ready = family.kind === "sound" ? soundsReady : musicReady;
      if (!ready) continue;
      for (const variant of family.variants) {
        Object.assign(variant, { availableLocally: true, weightsSource: "checkpoints", packInstalled: true, ready: true, textEncoderReady: true, licenceAccepted: true });
      }
    }
    await route.fulfill({ response, json: body });
  });
  await page.route("**/api/music/runtime", async (route: Route) => {
    const response = await route.fetch();
    const body = await response.json();
    Object.assign(body.runtime, { installed: musicReady, unavailableReason: null, unavailableCode: null, lane: host === "mac" ? "mlx" : "cuda" });
    body.runtime.sound = { ...body.runtime.sound, installed: soundsReady, unavailableReason: null, lane: host === "mac" ? "mps" : "cuda" };
    // ACE Music V1 Flash (the recommended song model) runs from its own pack: past its gate as well.
    body.runtime.acemusic = { ...(body.runtime.acemusic ?? body.runtime.sound), installed: musicReady, unavailableReason: null, unavailableCode: null, loadedModel: null };
    await route.fulfill({ response, json: body });
  });
  await page.route("**/api/music/estimate", (route: Route) =>
    route.fulfill({
      json: {
        estimate: { model: "ACE-Step/Ace-Step1.5", seconds: 16, coldStartSeconds: 20, warm: false, peakGb: 8.6, idleGb: 5, writesMb: 12, modelDiskGb: 10, basis: "measured" },
        fit: null, totalGb: host === "mac" ? 64 : 24, queue: { running: null, waiting: [] },
      },
    }),
  );
  await page.route("**/api/music/library/*/audio*", (route: Route) => route.fulfill({ status: 200, contentType: "audio/wav", body: WAV }));
  await page.route("**/api/music/generate", (route: Route) => {
    seen.runs += 1;
    const variations = Number((route.request().postDataJSON() as { variations?: number }).variations ?? 1);
    const items = Array.from({ length: variations }, (_, i) => track(seen.runs * 10 + i, "track"));
    return route.fulfill({ json: { items, seed: items[0].seed, jobId: `job-${seen.runs}`, model: "ACE-Step/Ace-Step1.5", seconds: 16 } });
  });
  await page.route("**/api/music/sound/generate", (route: Route) => {
    seen.runs += 1;
    const variations = Number((route.request().postDataJSON() as { variations?: number }).variations ?? 1);
    const items = Array.from({ length: variations }, (_, i) => track(seen.runs * 10 + i, "sound"));
    return route.fulfill({ json: { items, seed: items[0].seed, jobId: `job-${seen.runs}`, model: "stabilityai/stable-audio-open-small", seconds: 4 } });
  });
  return seen;
}

// ---------------------------------------------------------------------------------------------------------------
// Upscale
// ---------------------------------------------------------------------------------------------------------------

/** A solid-colour PNG, for the before and after frames of a finished job. */
export function solidPng(width: number, height: number, rgb: [number, number, number]): Buffer {
  const crcTable = Array.from({ length: 256 }, (_, n) => {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    return c >>> 0;
  });
  const crc = (buf: Buffer) => {
    let c = 0xffffffff;
    for (const byte of buf) c = crcTable[(c ^ byte) & 0xff] ^ (c >>> 8);
    return (c ^ 0xffffffff) >>> 0;
  };
  const chunk = (type: string, data: Buffer) => {
    const head = Buffer.alloc(8);
    head.writeUInt32BE(data.length, 0);
    head.write(type, 4);
    const tail = Buffer.alloc(4);
    tail.writeUInt32BE(crc(Buffer.concat([head.subarray(4), data])), 0);
    return Buffer.concat([head, data, tail]);
  };
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr.writeUInt8(8, 8);
  ihdr.writeUInt8(2, 9);
  const row = Buffer.concat([Buffer.from([0]), Buffer.concat(Array.from({ length: width }, () => Buffer.from(rgb)))]);
  const raw = Buffer.concat(Array.from({ length: height }, () => row));
  return Buffer.concat([Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]), chunk("IHDR", ihdr), chunk("IDAT", deflateSync(raw)), chunk("IEND", Buffer.alloc(0))]);
}

const LICENCE = { id: "bsd-3-clause", name: "BSD-3-Clause", commercial: "yes", gated: false, summary: "Free to use." };

function fastRow(id: string, label: string, name: string, isDefault: boolean, over: Record<string, unknown> = {}) {
  return {
    id, name, label, author: "xinntao", scale: 4, default: isDefault, licence: LICENCE, licenceNote: "BSD-3-Clause (xinntao/Real-ESRGAN).",
    sizeBytes: 5_000_000, installed: true,
    speedNote: isDefault
      ? "Estimate: 20 to 40 frames a second from 480p on an RTX 4090 (not measured here)."
      : "Estimate: 1 to 3 frames a second from 480p to 720p on an RTX 4090 (not measured here).",
    notes: isDefault ? "" : "Strongest clean-up of heavy compression; can look waxy and flickers on fine texture.",
    fit: { status: "fits", needGb: isDefault ? 2 : 7, usableGb: 22.8, headroomPct: 80, reason: "Fits", basis: "estimated" },
    ...over,
  };
}

const QUALITY_ROW = {
  ...fastRow("flashvsr-plus-turbo", "Quality", "FlashVSR+ Turbo", false),
  author: "OpenImagingLab",
  licence: { id: "apache-2.0", name: "Apache-2.0", commercial: "yes", gated: false, summary: "Free to use." },
  licenceNote: "Apache-2.0.",
  tier: "quality",
  minCardGb: 12,
  sizeTiers: [{ width: 1280, height: 1024, gpuGb: 10 }, { width: 1920, height: 1088, gpuGb: 12 }, { width: 2560, height: 1440, gpuGb: 20 }],
  maxOutputWidth: 2560,
  maxOutputHeight: 1440,
  fit: { status: "fits", needGb: 10, usableGb: 22.8, headroomPct: 50, reason: "Fits", basis: "measured" },
};

export function upscaleJob(i: number, over: Record<string, unknown> = {}) {
  return {
    id: `job-${i}`, state: "done", input: `C:/clips/tape-${i}.mp4`, output: `C:/videos/upscaled/tape-${i}-1440x1152.mp4`,
    modelId: "realesr-general-x4v3", width: 1440, height: 1152, framesDone: 2400, framesTotal: 2400, fraction: 1,
    framesPerSecond: null, segment: 4, segments: 4, resumedSegments: 0, error: null, notes: [], startedAt: 1_790_000_000 + i,
    finishedAt: 1_790_000_100 + i, resumable: false, ...over,
  };
}

export interface UpscaleWorld {
  /** The add-on and both fast rows look installed (default true). */
  installed?: boolean;
  /** "offered": an NVIDIA card where the quality tier runs (installed or not, see `qualityInstalled`); "smallCard": a
   * card under its floor; "none": a computer it can never run on (a Mac). Default "offered". */
  quality?: "offered" | "smallCard" | "none";
  qualityInstalled?: boolean;
  jobs?: Array<Record<string, unknown>>;
}

/** The Upscale page: the add-on status, the rows, the quality tier, the probe of any path, the jobs and their frames. */
export async function mockUpscale(page: Page, world: UpscaleWorld = {}): Promise<{ starts: Array<Record<string, unknown>> }> {
  const installed = world.installed !== false;
  const quality = world.quality ?? "offered";
  const jobs = world.jobs ?? [];
  const seen = { starts: [] as Array<Record<string, unknown>> };
  const job = { phase: "idle", error: null, running: false, models: [], done: false, startedAt: 0, finishedAt: 0 };
  await page.route("**/api/setup/video-upscale/status", (route: Route) =>
    route.fulfill({
      json: {
        installed, needsGpuRuntime: false, packagesInstalled: installed, folder: "C:/x/video-upscale", diskMb: installed ? 72 : 0,
        packages: ["spandrel==0.4.2", "einops==0.8.2"],
        models: [
          { id: "realesr-general-x4v3", name: "Real-ESRGAN general x4v3", label: "Fast", installed, downloadMb: 4.9, pinned: true, sha256Seen: null },
          { id: "realesrgan-x4plus", name: "Real-ESRGAN x4plus", label: "Fast, stronger clean-up", installed, downloadMb: 67, pinned: true, sha256Seen: null },
        ],
        job,
      },
    }),
  );
  const qualityFit = quality === "smallCard"
    ? { offered: false, code: "smallCard", reason: "Too small", cardGb: 8, maxOutput: null }
    : { offered: true, code: null, reason: "", cardGb: 24, maxOutput: [2560, 1440] };
  await page.route("**/api/video/upscale/models", (route: Route) =>
    route.fulfill({
      json: {
        models: [
          fastRow("realesr-general-x4v3", "Fast", "Real-ESRGAN general x4v3", true, { installed }),
          fastRow("realesrgan-x4plus", "Fast, stronger clean-up", "Real-ESRGAN x4plus", false, { installed }),
        ],
        addonInstalled: installed,
        deinterlaceAvailable: true,
        qualityModels: quality === "none" ? [] : [{ ...QUALITY_ROW, installed: Boolean(world.qualityInstalled), qualityFit }],
      },
    }),
  );
  await page.route("**/api/setup/video-upscale-quality/status", (route: Route) =>
    route.fulfill({
      json: {
        available: quality !== "none", unavailableReason: quality === "none" ? "NVIDIA only" : null, installed: Boolean(world.qualityInstalled),
        folder: "C:/x/video-upscale-quality", diskMb: 0, downloadGb: 11, weightsGb: 7, minFreeGb: 20,
        job: { phase: "idle", phaseIndex: 0, phaseTotal: 6, error: null, running: false, done: false, bytesDone: 0, bytesTotal: 0, log: [], startedAt: 0, finishedAt: 0 },
      },
    }),
  );
  await page.route("**/api/video/upscale/probe", (route: Route) => {
    const inputPath = (route.request().postDataJSON() as { inputPath: string }).inputPath;
    return route.fulfill({ json: { inputPath, width: 720, height: 576, fps: 25, durationSeconds: 96, frames: 2400, hasAudio: true, interlaced: false } });
  });
  await page.route("**/api/video/upscale/jobs", (route: Route) => route.fulfill({ json: { jobs } }));
  await page.route(/\/api\/video\/upscale\/jobs\/[^/]+\/frame/, (route: Route) => {
    const output = route.request().url().includes("which=output");
    return route.fulfill({ status: 200, contentType: "image/png", body: solidPng(output ? 160 : 90, output ? 128 : 72, output ? [70, 110, 160] : [60, 70, 90]) });
  });
  await page.route(/\/api\/video\/upscale\/jobs\/[^/]+$/, (route: Route) => {
    const id = decodeURIComponent(route.request().url().split("/").pop() ?? "");
    const found = jobs.find((item) => item.id === id);
    return found ? route.fulfill({ json: found }) : route.fulfill({ status: 404, json: { detail: "Not found" } });
  });
  await page.route("**/api/video/upscale", (route: Route) => {
    const body = route.request().postDataJSON() as Record<string, unknown>;
    seen.starts.push(body);
    return route.fulfill({ json: upscaleJob(99, { state: "running", input: body.inputPath, framesDone: 120, fraction: 0.05, framesPerSecond: 20 }) });
  });
  return seen;
}
