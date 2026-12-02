import { describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import { modelStillLoaded } from "../AppModals";

describe("the 'model is still loaded' line after a cancel", () => {
  const variant = { repo: "black-forest-labs/FLUX.2-klein", ggufRepo: "leejet/FLUX.2-klein-GGUF" };

  it("is shown only when the runtime still holds the picked model", () => {
    expect(modelStillLoaded("black-forest-labs/FLUX.2-klein", variant)).toBe(true);
    expect(modelStillLoaded("leejet/FLUX.2-klein-GGUF", variant)).toBe(true);
  });

  it("is not shown after an sd.cpp run (nothing stays loaded) or when another model is loaded", () => {
    expect(modelStillLoaded(null, variant)).toBe(false);
    expect(modelStillLoaded(undefined, variant)).toBe(false);
    expect(modelStillLoaded("Qwen/Qwen-Image", variant)).toBe(false);
    expect(modelStillLoaded("black-forest-labs/FLUX.2-klein", null)).toBe(false);
  });
});
