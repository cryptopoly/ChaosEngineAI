import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { VideoUpscaleAddonModel, VideoUpscaleModel, VideoUpscaleQualityModel, VideoUpscaleQualityStatus } from "../../../api/videoUpscale";
import type { UseMfluxInstallReturn } from "../../../hooks/useMfluxInstall";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import { UpscaleTiles } from "../UpscaleTiles";
import {
  qualityInstallPercent,
  qualityNeedGb,
  qualityRow,
  qualitySizeBlock,
  showQualityInstall,
} from "../upscaleLogic";

const noop = () => undefined;

function row(extra: Partial<VideoUpscaleQualityModel> = {}, fit: Partial<VideoUpscaleQualityModel["qualityFit"]> = {}): VideoUpscaleQualityModel {
  return {
    id: "flashvsr-plus-turbo", name: "FlashVSR+ Turbo", label: "Quality", author: "OpenImagingLab", scale: 4, default: false,
    licence: { id: "apache-2.0", name: "Apache 2.0", commercial: "yes", gated: false, summary: "Free to use." },
    licenceNote: "Apache-2.0", sizeBytes: 7016472997, installed: false, tier: "quality", minCardGb: 12,
    sizeTiers: [{ width: 1280, height: 1024, gpuGb: 10 }, { width: 1920, height: 1088, gpuGb: 12 }, { width: 2560, height: 1440, gpuGb: 20 }],
    maxOutputWidth: 2560, maxOutputHeight: 1440,
    qualityFit: { offered: true, code: null, reason: "", cardGb: 24, maxOutput: [2560, 1440], ...fit },
    ...extra,
  };
}

function status(extra: Partial<VideoUpscaleQualityStatus> = {}, job: Partial<VideoUpscaleQualityStatus["job"]> = {}): VideoUpscaleQualityStatus {
  return {
    available: true, unavailableReason: null, installed: false, folder: "C:/x", diskMb: 0, downloadGb: 10.4, weightsGb: 7,
    minFreeGb: 20,
    job: { phase: "idle", phaseIndex: 0, phaseTotal: 6, error: null, running: false, done: false, bytesDone: 0, bytesTotal: 0,
      log: [], startedAt: 0, finishedAt: 0, ...job },
    ...extra,
  };
}

describe("quality tier rules", () => {
  it("hides the tier where it cannot run", () => {
    expect(qualityRow([row()], status({ available: false }))).toBeNull();
    expect(qualityRow([], status())).toBeNull();
    expect(qualityRow(undefined, null)).toBeNull();
    expect(qualityRow([row()], status())?.id).toBe("flashvsr-plus-turbo");
  });

  it("blocks 4K, and sizes above what this card allows", () => {
    expect(qualitySizeBlock({ width: 3840, height: 2160 }, row())).toBe("qualityTooBig");
    expect(qualitySizeBlock({ width: 2560, height: 1440 }, row())).toBeNull();
    expect(qualitySizeBlock({ width: 1440, height: 2560 }, row())).toBeNull();
    const small = row({}, { cardGb: 16, maxOutput: [1920, 1088] });
    expect(qualitySizeBlock({ width: 2560, height: 1440 }, small)).toBe("qualityNeedsMore");
    expect(qualitySizeBlock({ width: 1920, height: 1080 }, small)).toBeNull();
    expect(qualitySizeBlock(null, small)).toBeNull();
  });

  it("names the memory a size needs", () => {
    expect(qualityNeedGb({ width: 1280, height: 960 }, row())).toBe(10);
    expect(qualityNeedGb({ width: 1920, height: 1080 }, row())).toBe(12);
    expect(qualityNeedGb({ width: 2560, height: 1440 }, row())).toBe(20);
    expect(qualityNeedGb({ width: 3840, height: 2160 }, row())).toBeNull();
  });

  it("counts the install by phase and by the weights' bytes", () => {
    expect(qualityInstallPercent({ phase: "idle", phaseIndex: 0, phaseTotal: 6, bytesDone: 0, bytesTotal: 0 })).toBe(0);
    expect(qualityInstallPercent({ phase: "packages", phaseIndex: 3, phaseTotal: 6, bytesDone: 0, bytesTotal: 0 })).toBe(33);
    expect(qualityInstallPercent({ phase: "weights", phaseIndex: 5, phaseTotal: 6, bytesDone: 50, bytesTotal: 100 })).toBe(75);
    expect(qualityInstallPercent({ phase: "done", phaseIndex: 0, phaseTotal: 6, bytesDone: 0, bytesTotal: 0 })).toBe(100);
  });

  it("shows the install card until it is in, and while it runs or failed", () => {
    expect(showQualityInstall(status())).toBe(true);
    expect(showQualityInstall(status({ installed: true }))).toBe(false);
    expect(showQualityInstall(status({ installed: true }, { phase: "error", error: "x" }))).toBe(true);
    expect(showQualityInstall(status({ available: false }))).toBe(false);
  });
});

const fastRows: VideoUpscaleModel[] = [
  {
    id: "realesr-general-x4v3", name: "Real-ESRGAN general x4v3", label: "Fast", author: "xinntao", scale: 4, default: true,
    licence: { id: "bsd-3-clause", name: "BSD-3-Clause", commercial: "yes", gated: false, summary: "Free to use." },
    licenceNote: "BSD-3-Clause", sizeBytes: 4885111, installed: true,
    fit: { status: "fits", needGb: 2, usableGb: 22, headroomPct: 90, reason: "2 GB", basis: "estimated" },
  },
  {
    id: "realesrgan-x4plus", name: "Real-ESRGAN x4plus", label: "Fast, stronger clean-up", author: "xinntao", scale: 4, default: false,
    licence: { id: "bsd-3-clause", name: "BSD-3-Clause", commercial: "yes", gated: false, summary: "Free to use." },
    licenceNote: "BSD-3-Clause", sizeBytes: 67000000, installed: true,
    fit: { status: "fits", needGb: 7, usableGb: 22, headroomPct: 60, reason: "7 GB", basis: "estimated" },
  },
];

describe("the upscaler tiles", () => {
  const render = (props: Partial<Parameters<typeof UpscaleTiles>[0]> = {}) =>
    renderToStaticMarkup(
      <UpscaleTiles models={fastRows} modelId="realesr-general-x4v3" tier="fast" quality={row()} qualityStatus={status()}
        qualityRequestError={null} missing={[]} installRunning={false} onFast={noop} onQuality={noop} onDownloadMissing={noop}
        onInstallQuality={noop} onCancelQualityInstall={noop} {...props} />,
    );
  const radios = (html: string) => html.match(/role="radio"/g)?.length ?? 0;

  it("asks one question: a tile per fast row and Quality, Fast chosen, without the install card until Quality is", () => {
    const html = render();
    expect(html).toContain('aria-label="Upscaler"');
    expect(radios(html)).toBe(3);
    expect(html).toContain("<strong>Fast</strong>");
    expect(html).toContain("<strong>Fast, stronger clean-up</strong>");
    expect(html).toContain("FlashVSR+ Turbo");
    expect(html.match(/aria-checked="true"/g)).toHaveLength(1);
    expect(html.indexOf('aria-checked="true"')).toBeLessThan(html.indexOf("<strong>Fast</strong>"));
    expect(html).not.toContain("Install the quality upscaler");
    expect(html).not.toContain("invents detail");
  });

  it("warns that it invents detail and points family tapes at the fast tier", () => {
    const html = render({ tier: "quality" });
    expect(html).toContain("This upscaler invents detail");
    expect(html).toContain("family tapes");
    expect(html).toContain("timecode");
    expect(html).toContain("recent NVIDIA card");
    expect(html).toContain("On this 24 GB card it makes up to 2560 × 1440. 4K is not offered.");
    expect(html).toContain("Install the quality upscaler (about 10 GB)");
    expect(html).toContain("Model licence: Apache 2.0.");
    expect(html.match(/aria-checked="true"/g)).toHaveLength(1);
    expect(html.lastIndexOf('aria-checked="true"')).toBeGreaterThan(html.indexOf("Fast, stronger clean-up"));
  });

  it("shows the step and a Cancel button while installing", () => {
    const html = render({ tier: "quality", qualityStatus: status({}, { phase: "weights", phaseIndex: 5, running: true, bytesDone: 1, bytesTotal: 2 }) });
    expect(html).toContain("Step 5 of 6: Downloading and checking the model (7 GB)…");
    expect(html).toContain("Cancel the install");
    expect(html).not.toContain("Install the quality upscaler (about");
  });

  it("offers no Quality tile on a small card and says why", () => {
    const html = render({ quality: row({}, { offered: false, code: "smallCard", cardGb: 8, maxOutput: null }) });
    expect(html).toContain("needs a graphics card with at least 12 GB, and this one has 8 GB");
    expect(radios(html)).toBe(2);
    expect(html).not.toContain("Sharper, with new detail");
  });

  it("offers only the fast rows where the quality tier is not listed (a Mac)", () => {
    const html = render({ quality: null, qualityStatus: null });
    expect(radios(html)).toBe(2);
    expect(html).not.toContain("Quality");
  });

  it("offers no tile for a fast row that will not fit, and names it in a note", () => {
    const tooBig = [fastRows[0], { ...fastRows[1], fit: { ...fastRows[1].fit!, status: "wont-fit" as const } }];
    const html = render({ models: tooBig });
    expect(radios(html)).toBe(2);
    expect(html).not.toContain("<strong>Fast, stronger clean-up</strong>");
    expect(html).toContain("Fast, stronger clean-up is not offered: it needs more graphics memory than this computer has.");
  });

  it("keeps a fast row not downloaded as a disabled tile, with one download for the missing rows", () => {
    const html = render({ models: [fastRows[0], { ...fastRows[1], installed: false }], missing: ["realesrgan-x4plus"] });
    expect(html).toMatch(/aria-checked="false"[^>]*disabled=""[^>]*>(?:(?!<\/button>)[\s\S])*Not downloaded yet/);
    expect(html).toContain("Download the missing models");
    expect(render({ missing: ["realesrgan-x4plus"], installRunning: true })).not.toContain("Download the missing models");
  });

  it("offers the mflux engine where a model that runs on it is not downloaded yet, and the download once it is there", () => {
    const optional = [{ id: "seedvr2-3b-mlx", label: "SeedVR2 3B", downloadMb: 3400 }] as unknown as VideoUpscaleAddonModel[];
    const mflux = {
      mfluxJob: null, installingMflux: false, handleInstallMflux: async () => {}, refreshMfluxStatus: async () => {},
      mfluxStatus: { supported: true, installed: false } as UseMfluxInstallReturn["mfluxStatus"],
    };
    const without = render({ optionalDownloads: optional, mfluxReady: false, mflux });
    expect(without).toContain("<strong>Best quality (slow, Mac)</strong>");
    expect(without).toContain("Install mflux engine</button>");
    expect(without).not.toContain("Download Best quality");
    const ready = render({ optionalDownloads: optional, mfluxReady: true, mflux });
    expect(ready).toContain("Download Best quality (slow, Mac) (3.4 GB)");
    expect(ready).not.toContain("Install mflux engine");
  });

  it("shows no install card once installed", () => {
    const html = render({ tier: "quality", qualityStatus: status({ installed: true }) });
    expect(html).not.toContain("Install the quality upscaler");
    expect(html).toContain("invents detail");
  });

  it("shows a failed install's reason and a retry", () => {
    const html = render({ tier: "quality", qualityStatus: status({}, { phase: "error", error: "Only 3.0 GB free" }) });
    expect(html).toContain("The install failed: Only 3.0 GB free");
    expect(html).toContain("Try the install again");
  });
});
