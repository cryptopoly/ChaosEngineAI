import { describe, expect, it } from "vitest";
import { StoryboardApiError } from "../../../../api/storyboard";
import { i18n } from "../../../../i18n";
import { captionsErrorText } from "../captionsError";

const t = i18n.getFixedT("en", "studio");

describe("captions that could not be made from the voice (SF-04)", () => {
  it("names the missing voice runtime and where to install it", () => {
    expect(captionsErrorText(t, new StoryboardApiError("No module named voice", 503, "runtime_missing"))).toContain("which is not installed. Install it under Voice > Models");
  });

  it("keeps the backend's own sentence for everything else", () => {
    expect(captionsErrorText(t, new StoryboardApiError("There is no voice in this film.", 400))).toBe("There is no voice in this film.");
    expect(captionsErrorText(t, new StoryboardApiError("Something else.", 503, "unknown"))).toBe("Something else.");
    expect(captionsErrorText(t, "gone")).toBe("gone");
  });
});
