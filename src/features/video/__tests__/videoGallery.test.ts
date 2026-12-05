import { describe, expect, it } from "vitest";
import type { VideoOutputArtifact } from "../../../types";
import { searchAndSortClips } from "../VideoGalleryTab";

function clip(overrides: Partial<VideoOutputArtifact> & { artifactId: string }): VideoOutputArtifact {
  return {
    modelId: "wan",
    modelName: "Wan 2.1",
    prompt: "a fox in snow",
    width: 832,
    height: 480,
    numFrames: 33,
    fps: 16,
    steps: 20,
    guidance: 5,
    seed: 1,
    createdAt: "2026-12-01T10:00:00Z",
    durationSeconds: 60,
    clipDurationSeconds: 2,
    ...overrides,
  } as VideoOutputArtifact;
}

describe("searchAndSortClips", () => {
  const clips = [
    clip({ artifactId: "old", createdAt: "2026-11-01T10:00:00Z", prompt: "a red kite" }),
    clip({ artifactId: "new", createdAt: "2026-12-02T10:00:00Z", runtimeLabel: "GGUF lane" }),
    clip({ artifactId: "mid", createdAt: "2026-11-20T10:00:00Z", modelName: "LTX-2.3", projectName: "Trailer" }),
  ];
  const ids = (query: string, sort: "newest" | "oldest" = "newest") => searchAndSortClips(clips, query, sort).map((item) => item.artifactId);

  it("sorts newest first by default and oldest first when asked", () => {
    expect(ids("")).toEqual(["new", "mid", "old"]);
    expect(ids("", "oldest")).toEqual(["old", "mid", "new"]);
  });

  it("looks for every word in the prompt, the model, the runtime and the project", () => {
    expect(ids("KITE")).toEqual(["old"]);
    expect(ids("ltx trailer")).toEqual(["mid"]);
    expect(ids("gguf")).toEqual(["new"]);
    expect(ids("fox kite")).toEqual([]);
  });

  it("leaves the list it was given untouched", () => {
    searchAndSortClips(clips, "", "oldest");
    expect(clips.map((item) => item.artifactId)).toEqual(["old", "new", "mid"]);
  });
});
