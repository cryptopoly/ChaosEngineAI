import { describe, expect, it } from "vitest";
import imageSource from "../useImageState.ts?raw";
import videoSource from "../useVideoState.ts?raw";

// B1394: the catalog takes seconds on a cold start (3.5 s measured on a fresh data folder) and the galleries said
// there was nothing yet until it came, because the outputs were applied only after every request had settled.
describe("gallery outputs on a cold start", () => {
  it("applies the image outputs as soon as they arrive, not after the catalog", () => {
    expect(imageSource).toContain("const outputsRequest = getImageOutputs().then((value) => {\n      setImageOutputs(value);");
    expect(imageSource).not.toContain('if (outputs.status === "fulfilled") setImageOutputs(outputs.value);');
  });

  it("applies the video outputs as soon as they arrive, not after the catalog", () => {
    expect(videoSource).toContain("const outputsRequest = getVideoOutputs().then((value) => {\n      setVideoOutputs(value);");
    expect(videoSource).not.toMatch(/if \(outputs\.status === "fulfilled"\) \{\s*setVideoOutputs\(outputs\.value\);/);
  });
});
