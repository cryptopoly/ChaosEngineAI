import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import { SDCPP_INSTALLABLE, SDCPP_MISSING } from "../../../components/models/__tests__/fixtures";
import { ImageOutputCard } from "../../../components/ImageOutputCard";
import type { ImageUpscale } from "../../../hooks/useImageUpscale";
import type { ImageOutputArtifact, ImageUpscaleStatus } from "../../../types";
import { canUpscale, tooLargeFor, upscaledSize, upscaleSourceOf } from "../../image/upscaleLogic";
import { ImageUpscaleDialog } from "../ImageUpscaleDialog";
import { ImageStudioResults } from "../ImageStudioResults";

const noop = () => undefined;

const artifact = {
  artifactId: "img-1", modelId: "m", modelName: "M", prompt: "a fox", width: 1024, height: 768, steps: 8, guidance: 1,
  seed: 1, createdAt: "", durationSeconds: 1, previewUrl: "data:,", imagePath: "C:\\Pictures\\fox.png",
} as ImageOutputArtifact;

const status: ImageUpscaleStatus = {
  model: { id: "k", name: "Kandinsky ImageSR 2.0", provider: "Kandinsky Lab", repo: "kandinskylab/x", link: "https://example.test", scales: [2, 4], sizeGb: 4.4 },
  installed: true,
  engineAvailable: true,
  maxOutputPixels: 67_108_864,
  maxOutputSide: 16_384,
};

describe("image upscale logic", () => {
  it("offers a saved file, not a placeholder drawing", () => {
    expect(canUpscale(artifact)).toBe(true);
    expect(canUpscale({ imagePath: "/a/b.svg" })).toBe(false);
    expect(canUpscale({ imagePath: null })).toBe(false);
  });

  it("knows the size and the limit when the source size is known", () => {
    const source = upscaleSourceOf(artifact);
    expect(source.name).toBe("fox.png");
    expect(upscaledSize(source, 4)).toEqual({ width: 4096, height: 3072 });
    expect(upscaledSize({ path: "/x.png", name: "x.png" }, 2)).toBeNull();
    expect(tooLargeFor({ ...source, width: 4096, height: 4096 }, 4, status)).toBe(true);
    expect(tooLargeFor({ ...source, width: 2048, height: 2048 }, 4, status)).toBe(false);
    expect(tooLargeFor({ ...source, width: 5000, height: 100 }, 4, status)).toBe(true);
    expect(tooLargeFor({ path: "/x.png", name: "x.png" }, 4, status)).toBe(false);
  });
});

describe("ImageUpscaleDialog", () => {
  function html(over: Partial<ImageUpscale> = {}): string {
    const upscale = {
      open: true, source: upscaleSourceOf(artifact), setSource: noop, status, statusError: null, download: undefined,
      openUpscale: noop, closeUpscale: noop, startUpscale: async () => undefined, ...over,
    } as unknown as ImageUpscale;
    return renderToStaticMarkup(
      <ImageUpscaleDialog upscale={upscale} gallery={[artifact]} imageBusy={false} onDownload={noop}
        onCancelDownload={noop} onOpenExternalUrl={noop} />,
    );
  }
  const startDisabled = (markup: string) => /<button[^>]*disabled=""[^>]*>Upscale<\/button>/.test(markup);

  it("shows nothing while closed", () => {
    expect(html({ open: false })).toBe("");
  });

  it("is ready with a picture, the model and an engine, and says the size it will make", () => {
    const markup = html();
    expect(markup).toContain("2048 x 1536");
    expect(startDisabled(markup)).toBe(false);
  });

  it("offers the download first", () => {
    const markup = html({ status: { ...status, installed: false } });
    expect(markup).toContain("4.4 GB");
    expect(markup).toContain(">Download</button>");
    expect(startDisabled(markup)).toBe(true);
  });

  it("waits for a picture when opened without one", () => {
    expect(startDisabled(html({ source: null }))).toBe(true);
  });

  it("says that the engine is not installed yet where the app can install it, without the raw reason", () => {
    const markup = html({ status: { ...status, engineAvailable: false, engineReason: "No sd binary.", engineMissing: SDCPP_INSTALLABLE } });
    expect(markup).toContain("Upscaling runs on the stable-diffusion.cpp engine, which is not installed yet.");
    expect(markup).not.toContain("No sd binary.");
    expect(startDisabled(markup)).toBe(true);
  });

  it("says why there is no engine in plain words, the raw reason under Details, and offers no download", () => {
    const markup = html({ status: { ...status, installed: false, engineAvailable: false, engineReason: "No sd binary.", engineMissing: SDCPP_MISSING } });
    expect(markup).toContain("Upscaling runs on stable-diffusion.cpp, which the app cannot install on this computer. The ready-made build needs macOS 26 or newer.");
    expect(markup).not.toMatch(/reinstall/i);
    expect(markup).toContain("No sd binary.");
    expect(markup).not.toContain(">Download</button>");
    expect(startDisabled(markup)).toBe(true);
  });

  it("blocks a size over the limit", () => {
    const markup = html({ source: { ...upscaleSourceOf(artifact), width: 8192, height: 8192 } });
    expect(markup).toContain("67 megapixels");
    expect(startDisabled(markup)).toBe(true);
  });
});

describe("an upscaled picture in the Gallery", () => {
  const card = (over: Partial<ImageOutputArtifact>) =>
    renderToStaticMarkup(
      <ImageOutputCard artifact={{ ...artifact, ...over }} imageCatalog={[]} imageBusy={false} onOpenExternalUrl={noop}
        onUseSameSettings={noop} onVarySeed={noop} onRevealPath={noop} onDelete={noop} onNavigateSettings={noop} />,
    );

  it("says what it was made from and offers no settings to reuse", () => {
    const markup = card({ upscale: { scale: 2, sourceWidth: 512, sourceHeight: 384, sourceName: "fox.png" } });
    expect(markup).toContain("Upscaled 2x from 512 x 384");
    expect(markup).not.toContain("Vary seed");
    expect(card({})).toContain("Vary seed");
  });
});

describe("Image Studio result: Upscale this (MEDIA-16)", () => {
  const result = (over: Partial<ImageOutputArtifact>) =>
    renderToStaticMarkup(
      <ImageStudioResults recentImageOutputs={[{ ...artifact, ...over }]} imageCatalog={[]} imageBusy={false}
        onUseSameImageSettings={noop} onVaryImageSeed={noop} onOpenExternalUrl={noop} onRevealPath={noop}
        onDeleteImageArtifact={noop} onUpscaleImage={noop} onOpenImageGallery={noop} onOpenSettings={noop} />,
    );

  it("is a button beside the result for a saved file, and not offered for a placeholder drawing", () => {
    expect(result({})).toMatch(/<button[^>]*class="secondary-button"[^>]*>Upscale this<\/button>/);
    expect(result({ imagePath: null })).not.toContain("Upscale this");
  });
});
