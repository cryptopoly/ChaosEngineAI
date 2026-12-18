import { afterEach, describe, expect, it, vi } from "vitest";

const tauri = vi.hoisted(() => ({ on: false, request: vi.fn(async () => undefined) }));
vi.mock("@tauri-apps/api/core", () => ({ isTauri: () => tauri.on }));
vi.mock("@tauri-apps/api/window", () => ({
  UserAttentionType: { Critical: 1, Informational: 2 },
  getCurrentWindow: () => ({ requestUserAttention: tauri.request }),
}));

import { askAttention } from "../attention";

describe("askAttention (B1583)", () => {
  afterEach(() => {
    tauri.on = false;
    tauri.request.mockClear();
    vi.unstubAllGlobals();
  });

  it("does nothing in a browser", async () => {
    expect(await askAttention()).toBe(false);
    expect(tauri.request).not.toHaveBeenCalled();
  });

  it("does nothing while the window has focus", async () => {
    tauri.on = true;
    vi.stubGlobal("document", { hasFocus: () => true });
    expect(await askAttention()).toBe(false);
    expect(tauri.request).not.toHaveBeenCalled();
  });

  it("bounces the Dock icon once when the app is in the background", async () => {
    tauri.on = true;
    vi.stubGlobal("document", { hasFocus: () => false });
    expect(await askAttention()).toBe(true);
    expect(tauri.request).toHaveBeenCalledWith(2);
  });

  it("never throws when the shell refuses", async () => {
    tauri.on = true;
    vi.stubGlobal("document", { hasFocus: () => false });
    tauri.request.mockRejectedValueOnce(new Error("not allowed"));
    expect(await askAttention()).toBe(false);
  });
});
