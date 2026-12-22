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
const catalog = (availableLocally: boolean) => [{ id: "f", variants: [{ id: "wan", availableLocally }] }] as unknown as VideoModelFamily[];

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
    // A picture just made shows even when the older ones could not be read.
    expect(images({ imageOutputsLoad: "failed", imageOutputs: [picture] })).toContain("a pier");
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

  it("finds the model only when it is installed", () => {
    expect(installedMaker(catalog(true), clip)?.id).toBe("wan");
    expect(installedMaker(catalog(false), clip)).toBeNull();
    expect(installedMaker([], clip)).toBeNull();
  });
});
