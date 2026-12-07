import { describe, expect, it } from "vitest";
import { splashFamilyFor } from "../SplashLaunchControl";

describe("splashFamilyFor()", () => {
  it("names the family of a served GGUF and skips drafts and other models", () => {
    expect(splashFamilyFor("lmstudio-community/Qwen4-35B-A3B-GGUF")).toBe("Qwen4-35B-A3B");
    expect(splashFamilyFor(null, "unsloth/Qwen3.8-27B-GGUF")).toBe("Qwen3.8-27B");
    expect(splashFamilyFor("RadixArk/Qwen4-35B-A3B-Dflash2")).toBeNull();
    expect(splashFamilyFor("Qwen/Qwen3-8B-GGUF")).toBeNull();
  });
});
