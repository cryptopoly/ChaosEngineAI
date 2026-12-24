import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { ImageOutputArtifact } from "../../types/image";
import type { ClipFailure } from "../../features/video/clipFailure";
import type { VideoOutputArtifact } from "../../types/video";
import { ImageGenerationModal, type ImageGenerationModalProps } from "../ImageGenerationModal";
import { VideoGenerationModal, type VideoGenerationModalProps } from "../VideoGenerationModal";

const made = { artifactId: "a", modelId: "m", modelName: "Model", prompt: "a lighthouse", width: 768, height: 512, steps: 8, seed: 1, durationSeconds: 5, previewUrl: "/api/images/outputs/a/preview" };

const image = (guidance: number, over: Partial<ImageGenerationModalProps> = {}) => {
  const artifact = { ...made, guidance } as unknown as ImageOutputArtifact;
  return renderToStaticMarkup(
    <ImageGenerationModal
      showImageGenerationModal
      imageBusy={false}
      imageGenerationStartedAt={null}
      imageGenerationError={null}
      imageGenerationCancelled={false}
      imageGenerationCancelling={false}
      imageGenerationArtifacts={[artifact]}
      selectedImageGenerationArtifact={artifact}
      imageGenerationRunInfo={null}
      imageCatalog={[]}
      imageSteps={8}
      selectedImageVariant={null}
      onShowImageGenerationModalChange={vi.fn()}
      onSelectedImageGenerationArtifactIdChange={vi.fn()}
      onActiveTabChange={vi.fn()}
      onUseSameSettings={vi.fn()}
      onVarySeed={vi.fn()}
      onOpenExternalUrl={vi.fn()}
      onRevealPath={vi.fn()}
      onDeleteArtifact={vi.fn()}
      onCancelGeneration={vi.fn()}
      {...over}
    />,
  );
};

const video = (guidance: number, over: Partial<VideoGenerationModalProps> = {}) =>
  renderToStaticMarkup(
    <VideoGenerationModal
      showVideoGenerationModal
      videoBusy={false}
      videoGenerationStartedAt={null}
      videoGenerationError={null}
      videoGenerationCancelled={false}
      videoGenerationCancelling={false}
      videoGenerationArtifact={{ ...made, guidance, numFrames: 97, fps: 24, clipDurationSeconds: 4 } as unknown as VideoOutputArtifact}
      videoGenerationRunInfo={null}
      selectedVideoVariant={null}
      onShowVideoGenerationModalChange={vi.fn()}
      onActiveTabChange={vi.fn()}
      onRevealPath={vi.fn()}
      onDeleteArtifact={vi.fn()}
      onCancelGeneration={vi.fn()}
      {...over}
    />,
  );

describe("the finished run says what ran (M19)", () => {
  it.each([["image", image], ["video", video]])("%s: no guidance where the model takes none", (_kind, render) => {
    expect(render(3.5)).toContain("CFG 3.5");
    for (const ignored of [0, 1]) {
      expect(render(ignored)).toContain("8 steps");
      expect(render(ignored)).not.toContain("CFG");
    }
  });
});

const buttons = (html: string) => [...html.matchAll(/<button[^>]*>([^<]*)<\/button>/g)].map((match) => match[1]);
const RUN = { modelName: "Model", prompt: "a lighthouse", batchSize: 1, numFrames: 97, fps: 24, steps: 8, needsPipelineLoad: false };
const running = {
  image: () => image(1, { imageBusy: true, imageGenerationStartedAt: 1 }),
  video: () => video(1, { videoBusy: true, videoGenerationStartedAt: 1 }),
};
const REFUSED: ClipFailure = { text: "Not enough memory.", raw: null, canRunAnyway: false, hint: false };
const failed = {
  image: (retry?: () => void, busy = false) => image(1, { imageBusy: busy, imageGenerationError: "Not enough memory.", imageGenerationRunInfo: { ...RUN, retry } }),
  video: (retry?: () => void, busy = false, why: Partial<ClipFailure> = {}) =>
    video(1, { videoBusy: busy, videoGenerationError: { ...REFUSED, ...why }, videoGenerationRunInfo: { ...RUN, retry, runAnyway: vi.fn() } }),
};

describe.each(["image", "video"] as const)("the dialog of a running or failed %s", (kind) => {
  it("can be put away while the run goes on (M9)", () => {
    expect(buttons(running[kind]())).toEqual(["Hide", "Cancel generation"]);
  });

  it("says a failure once, as an alert, with Try again where the run can be started anew (M17)", () => {
    const html = failed[kind](vi.fn());
    expect(html.match(/generation failed/g)).toHaveLength(1);
    expect(html).toContain('role="alert"');
    expect(buttons(html)).toEqual(["Try again", "Close"]);
    expect(buttons(failed[kind]())).toEqual(["Close"]); // an upscale
  });

  it("is not running because an install or an unload is, and starts nothing beside it", () => {
    const html = failed[kind](vi.fn(), true);
    expect(buttons(html)).toEqual(["Try again", "Close"]);
    expect(html).toMatch(/<button[^>]*disabled[^>]*>Try again</);
  });
});

describe("the dialog of a clip that was refused or broke off", () => {
  const HINT = "Adjust the prompt, resolution, or frame count";

  it("offers Run anyway beside Try again only where a yes lifts the refusal (VID-09, D0308)", () => {
    const html = failed.video(vi.fn(), false, { canRunAnyway: true });
    expect(buttons(html)).toEqual(["Try again", "Run anyway", "Close"]);
    expect(html).toContain("The memory figure is an estimate.");
    expect(html).not.toContain(HINT);
    expect(buttons(failed.video(vi.fn()))).toEqual(["Try again", "Close"]);
  });

  it("says the sentence first and keeps the engine's words behind Technical details (VID-12)", () => {
    const html = failed.video(vi.fn(), false, { text: "The engine stopped.", raw: "Traceback line 1", hint: true });
    expect(html.indexOf("The engine stopped.")).toBeLessThan(html.indexOf("Technical details"));
    expect(html).toMatch(/<details(?![^>]*\bopen\b)[^>]*><summary>Technical details<\/summary><pre>Traceback line 1<\/pre>/);
    expect(html).toContain(HINT);
  });
});
