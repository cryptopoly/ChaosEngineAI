import { describe, expect, it } from "vitest";
import { middleTruncate } from "../middleTruncate";

describe("middleTruncate", () => {
  it("keeps a short text as it is", () => {
    expect(middleTruncate("/a/b", 10)).toBe("/a/b");
  });

  it("cuts a long one in the middle to the length asked for", () => {
    const cut = middleTruncate("/Users/someone/Movies/ChaosEngineAI/upscaled", 20);
    expect(cut).toHaveLength(20);
    expect(cut.startsWith("/Users/som")).toBe(true);
    expect(cut.endsWith("upscaled")).toBe(true);
    expect(cut).toContain("…");
  });
});
