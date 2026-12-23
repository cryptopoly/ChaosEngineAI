import { describe, expect, it } from "vitest";
import { plainRunFailure } from "../runFailure";

describe("why a run failed, in plain words (M17)", () => {
  it("leaves out the names of Python's exceptions, also in the middle and more than one", () => {
    expect(plainRunFailure("RuntimeError: The model needs more memory.")).toBe("The model needs more memory.");
    expect(plainRunFailure("Video generation failed for Wan 2.2: RuntimeError: Invalid buffer size: 12 GB"))
      .toBe("Video generation failed for Wan 2.2: Invalid buffer size: 12 GB");
    expect(plainRunFailure("Failed to load Wan (OSError: file is missing)")).toBe("Failed to load Wan (file is missing)");
    expect(plainRunFailure("RuntimeError: torch.cuda.OutOfMemoryError: CUDA out of memory")).toBe("CUDA out of memory");
  });

  it("keeps everything else, and never leaves an empty reason", () => {
    for (const same of ["No model is installed.", "GET https://example.org: timed out", "An Error: the word alone stays", "RuntimeError: "]) {
      expect(plainRunFailure(same)).toBe(same);
    }
  });
});
