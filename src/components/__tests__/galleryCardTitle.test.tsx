import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import { ImageOutputCard } from "../ImageOutputCard";
import { VideoGalleryCard } from "../../features/video/VideoGalleryCard";
import type { ImageModelFamily, ImageOutputArtifact, VideoOutputArtifact } from "../../types";

const noop = () => undefined;
const title = (html: string) => html.match(/<div class="media-library-card__title"><strong>(.*?)<\/strong>/)?.[1] ?? "";
const meta = (html: string) => html.match(/class="muted-text media-library-card__meta">(.*?)<\/span>/)?.[1] ?? "";

const picture = {
  artifactId: "img-1", modelId: "m", modelName: "FLUX.1 Schnell", prompt: "A lighthouse on dark rocks at dusk", width: 1024,
  height: 1024, steps: 4, guidance: 1, seed: 1, createdAt: "", durationSeconds: 1, previewUrl: "data:,", imagePath: null,
  runtimeLabel: "diffusers",
} as unknown as ImageOutputArtifact;

const clip = {
  artifactId: "c1", modelId: "m", modelName: "Wan 2.1", prompt: "A red kite over the sea", width: 832, height: 480, numFrames: 33,
  fps: 16, steps: 30, guidance: 5, seed: 1, createdAt: "", durationSeconds: 40, clipDurationSeconds: 2, runtimeLabel: "diffusers",
  videoPath: null, hasAudio: false,
} as unknown as VideoOutputArtifact;

const imageCard = (over: Partial<ImageOutputArtifact> = {}, imageCatalog: ImageModelFamily[] = []) =>
  renderToStaticMarkup(
    <ImageOutputCard artifact={{ ...picture, ...over }} imageCatalog={imageCatalog} imageBusy={false} onOpenExternalUrl={noop}
      onUseSameSettings={noop} onVarySeed={noop} onRevealPath={noop} onDelete={noop} onNavigateSettings={noop} />,
  );

const videoCard = (over: Partial<VideoOutputArtifact> = {}) =>
  renderToStaticMarkup(
    <VideoGalleryCard artifact={{ ...clip, ...over }} videoBusy={false} expanded={false} autoPlay={false} locale="en"
      onToggleExpanded={noop} onRevealPath={noop} onDelete={noop} />,
  );

describe("gallery cards name the guidance only when there was one", () => {
  it("a picture made with guidance, without, and by a model that takes none", () => {
    expect(imageCard({ guidance: 3.5 })).toContain("CFG 3.5");
    expect(imageCard({ guidance: 1 })).not.toContain("CFG");
    const takesNone = [{ variants: [{ id: "m", name: "M", acceptsGuidance: false }] }] as unknown as ImageModelFamily[];
    expect(imageCard({ guidance: 6 }, takesNone)).not.toContain("CFG");
  });

  it("a clip made with guidance and without", () => {
    expect(videoCard()).toContain("CFG 5");
    expect(videoCard({ guidance: 1 })).not.toContain("CFG");
  });
});

describe("gallery cards are titled by the prompt (MEDIA-23)", () => {
  it("a picture: the prompt is the title, the model and engine are in the meta line, no engine chip", () => {
    const html = imageCard();
    expect(title(html)).toBe('<span class="gallery-card__prompt-title" title="A lighthouse on dark rocks at dusk">A lighthouse on dark rocks at dusk</span>');
    expect(meta(html)).toMatch(/^FLUX\.1 Schnell · diffusers/);
    expect(html).not.toContain('<span class="badge subtle">diffusers</span>');
    expect(html).not.toContain("media-library-card__preview");
  });

  it("a picture with no prompt keeps the model as its title", () => {
    const html = imageCard({ prompt: "" });
    expect(title(html)).toBe("FLUX.1 Schnell");
    expect(meta(html)).toMatch(/^diffusers/);
  });

  it("a clip: the prompt is the title, the model in the meta line", () => {
    const html = videoCard();
    expect(title(html)).toContain(">A red kite over the sea</span>");
    expect(meta(html)).toMatch(/^Wan 2\.1 · diffusers/);
    expect(html).not.toContain('<span class="badge subtle">diffusers</span>');
  });
});
