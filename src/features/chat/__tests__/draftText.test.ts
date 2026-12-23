import { describe, expect, it, vi } from "vitest";
import { DraftText } from "../draftText";

describe("DraftText (PF-7)", () => {
  it("takes a text or a change of it, and tells its followers only when it is another", () => {
    const draft = new DraftText();
    const follow = vi.fn();
    const stop = draft.subscribe(follow);
    draft.set("Half a");
    draft.set((typed) => `${typed} thought`);
    draft.set("Half a thought");
    expect(draft.get()).toBe("Half a thought");
    expect(follow).toHaveBeenCalledTimes(2);
    stop();
    draft.set("");
    expect(follow).toHaveBeenCalledTimes(2);
    expect(draft.get()).toBe("");
  });
});
