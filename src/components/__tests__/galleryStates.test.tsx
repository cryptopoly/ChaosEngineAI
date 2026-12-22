import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import { ImageGalleryTab, type ImageGalleryTabProps } from "../../features/images/ImageGalleryTab";
import { installedMaker } from "../../features/video/reuseClip";
import { VideoGalleryTab, type VideoGalleryTabProps } from "../../features/video/VideoGalleryTab";
import type { ImageOutputArtifact, VideoModelFamily, VideoOutputArtifact } from "../../types";

const noop = () => undefined;
const picture = {
  artifactId: "img-1", modelId: "m", modelName: "M", prompt: "a pier", width: 512, height: 512, steps: 4, guidance: 1, seed: 1,
  createdAt: "", durationSeconds: 1, previewUrl: "/api/images/outputs/img-1/preview", imagePath: "/out/img-1.png",
} as ImageOutputArtifact;
const clip = {
  artifactId: "c1", modelId: "wan", modelName: "Wan 2.1", prompt: "a kite", width: 832, height: 480, numFrames: 33, fps: 16, steps: 30,
  guidance: 5, seed: 1, createdAt: "", durationSeconds: 40, clipDurationSeconds: 2, videoPath: "/out/c1.mp4",
} as VideoOutputArtifact;
const catalog = (availableLocally: boolean, engineMissing: unknown = null) =>
  [{ id: "f", variants: [{ id: "wan", availableLocally, engineMissing }] }] as unknown as VideoModelFamily[];

const images = (over: Partial<ImageGalleryTabProps>) =>
  renderToStaticMarkup(
    <ImageGalleryTab
      {...({ imageOutputs: [], filteredImageOutputs: over.imageOutputs ?? [], imageCatalog: [], imageGalleryModelOptions: [], imageGalleryModelFilter: "all",
        imageGalleryRuntimeFilter: "all", imageGalleryOrientationFilter: "all", imageGallerySort: "newest", imageGallerySearchInput: "",
        onActiveTabChange: noop, onReloadImageOutputs: noop } as unknown as ImageGalleryTabProps)}
      {...over}
    />,
  );
const videos = (over: Partial<VideoGalleryTabProps>) =>
  renderToStaticMarkup(
    <VideoGalleryTab videoOutputs={[]} videoBusy={false} onActiveTabChange={noop} onOpenVideoStudio={noop} onRevealPath={noop}
      onDeleteVideoArtifact={noop} onReloadVideoOutputs={noop} {...over} />,
  );

describe("a gallery that is loading, failed or empty says which (M8)", () => {
  it("images", () => {
    const loading = images({ imageOutputsLoad: "loading" });
    expect(loading).toContain("Loading your saved images...");
    expect(loading).not.toContain("No images yet");
    const failed = images({ imageOutputsLoad: "failed" });
    expect(failed).toContain("Your saved images could not be loaded.");
    expect(failed).toContain("Try again");
    expect(failed).not.toContain("No images yet");
    const empty = images({ imageOutputsLoad: "ready" });
    expect(empty).toContain("No images yet");
    expect(empty).not.toContain("Try again");
  });

  it("a picture or clip just made shows, and the warning stays until a list was read", () => {
    for (const html of [images({ imageOutputsLoad: "failed", imageOutputs: [picture] }), videos({ videoOutputsLoad: "failed", videoOutputs: [clip] })]) {
      expect(html).toMatch(/a pier|a kite/);
      expect(html).toMatch(/Your saved (images|clips) could not be loaded\./);
      expect(html).toContain("Try again");
      expect(html, "one made is not all there are").not.toMatch(/1 of 1 saved|1 saved clip/);
    }
    const again = images({ imageOutputsLoad: "loading", imageOutputs: [picture] });
    expect(again).toContain("Loading your saved images...");
    expect(again).toContain("a pier");
    expect(images({ imageOutputsLoad: "ready", imageOutputs: [picture] })).not.toContain("Try again");
  });

  it("clips", () => {
    expect(videos({ videoOutputsLoad: "loading" })).toContain("Loading your saved clips...");
    const failed = videos({ videoOutputsLoad: "failed" });
    expect(failed).toContain("Your saved clips could not be loaded.");
    expect(failed).toContain("Try again");
    expect(failed).not.toContain("No video outputs yet");
    expect(videos({ videoOutputsLoad: "ready" })).toContain("No video outputs yet");
  });
});

describe("a clip's settings from the Video Gallery (M12)", () => {
  it("is the card's first button, in the Image Gallery's words, once the models are known", () => {
    const html = videos({ videoOutputs: [clip], videoCatalog: catalog(true) });
    expect(html).toContain("Use same settings");
    expect(html.indexOf("Use same settings")).toBeLessThan(html.indexOf("Expand"));
    expect(videos({ videoOutputs: [clip], videoCatalog: [] })).not.toContain("Use same settings");
  });

  it("finds the model only when it is installed and its engine is here", () => {
    expect(installedMaker(catalog(true), clip)?.id).toBe("wan");
    expect(installedMaker(catalog(false), clip)).toBeNull();
    expect(installedMaker([], clip)).toBeNull();
    expect(installedMaker(catalog(true, { engine: "ltx2-mlx", name: "LTX-2.3 MLX", installable: true }), clip)).toBeNull();
  });
});
