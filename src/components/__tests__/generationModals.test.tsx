import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { ImageOutputArtifact } from "../../types/image";
import type { VideoOutputArtifact } from "../../types/video";
import { ImageGenerationModal } from "../ImageGenerationModal";
import { VideoGenerationModal } from "../VideoGenerationModal";

const made = { artifactId: "a", modelId: "m", modelName: "Model", prompt: "a lighthouse", width: 768, height: 512, steps: 8, seed: 1, durationSeconds: 5, previewUrl: "/api/images/outputs/a/preview" };

const image = (guidance: number) => {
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
    />,
  );
};

const video = (guidance: number) =>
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
