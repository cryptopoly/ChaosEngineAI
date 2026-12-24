import { describe, expect, it } from "vitest";
import type { StoryboardFailure, StoryboardFailureCode } from "../../../types";
import { failureSentence } from "../failureText";
import type { TFn } from "../qualityText";

const t: TFn = (_key, options) =>
  String(options.defaultValue).replace(/\{(\w+)\}/g, (_m, name: string) => String(options[name] ?? ""));

const failure = (code: string, action: string, extra: Partial<StoryboardFailure> = {}) =>
  ({ shotId: "s_1", kind: "still", code, message: "backend sentence", action, error: "raw", ...extra }) as StoryboardFailure;

/** Every code of `backend_service/storyboard/failure.py`. */
const FAILURE_CODES: readonly StoryboardFailureCode[] = [
  "out-of-memory", "model-missing", "engine-missing", "model-too-large", "needs-nvidia", "lipsync-model", "download-blocked", "video-tools-missing", "size-over-cap",
  "references-unsupported", "no-prompt", "disk-full", "cancelled", "unknown",
];

describe("failure sentences", () => {
  it("has its own plain sentence for every code the backend sends", () => {
    for (const code of FAILURE_CODES) {
      const text = failureSentence(t, failure(code, "retry"));
      expect(text.length).toBeGreaterThan(10);
      expect(text).not.toContain("backend sentence");
      expect(text).not.toMatch(/\{\w+\}/);
    }
  });

  it("says what happened, not 'edit the prompts'", () => {
    expect(failureSentence(t, failure("out-of-memory", "smaller-size"))).toBe(
      "There was not enough free memory to make this shot at this size.",
    );
    expect(failureSentence(t, failure("disk-full", "free-disk"))).toContain("Free some space");
    expect(failureSentence(t, null)).toBe("The shot did not render.");
    for (const code of FAILURE_CODES) expect(failureSentence(t, failure(code, "retry"))).not.toContain("edit the prompts");
  });

  it("uses the backend's sentence for a code this app does not know", () => {
    expect(failureSentence(t, failure("new-code" as StoryboardFailureCode, "retry"))).toBe("backend sentence");
    expect(failureSentence(t, failure("new-code" as StoryboardFailureCode, "retry", { message: "" }))).toBe("The shot did not render.");
  });
});
