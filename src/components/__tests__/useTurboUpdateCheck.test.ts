import { renderToStaticMarkup } from "react-dom/server";
import { createElement } from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";

const { checkTurboUpdate } = vi.hoisted(() => ({ checkTurboUpdate: vi.fn() }));
vi.mock("../../api", () => ({ checkTurboUpdate }));

import { probeTurboUpdate, resetTurboUpdateCheck } from "../useTurboUpdateCheck";
import { CacheStrategyCards } from "../CacheStrategyCards";

const info = (updateAvailable: boolean) => ({
  installed: true, installedCommit: "a", remoteCommit: "b", updateAvailable, branch: null, buildDate: null,
});

describe("llama-server-turbo update probe (B1362)", () => {
  beforeEach(() => {
    resetTurboUpdateCheck();
    checkTurboUpdate.mockReset();
  });

  it("asks the backend once and shares the answer", async () => {
    checkTurboUpdate.mockResolvedValue(info(true));
    expect(await probeTurboUpdate()).toBe(true);
    expect(await probeTurboUpdate()).toBe(true);
    expect(checkTurboUpdate).toHaveBeenCalledTimes(1);
  });

  it("asks again after a reset (an install finished)", async () => {
    checkTurboUpdate.mockResolvedValueOnce(info(true)).mockResolvedValueOnce(info(false));
    expect(await probeTurboUpdate()).toBe(true);
    resetTurboUpdateCheck();
    expect(await probeTurboUpdate()).toBe(false);
  });

  it("reads a failed ask as no update and forgets it", async () => {
    checkTurboUpdate.mockRejectedValueOnce(new Error("offline")).mockResolvedValueOnce(info(true));
    expect(await probeTurboUpdate()).toBe(false);
    expect(await probeTurboUpdate()).toBe(true);
  });
});

describe("TurboQuant card's Update available button (B1362)", () => {
  const turbo = {
    id: "turboquant", name: "TurboQuant", available: true, bitRange: [1, 4] as [number, number], defaultBits: 3,
    supportsFp16Layers: false, requiredLlamaBinary: "turbo" as const,
  };
  const render = (turboUpdateAvailable: boolean) =>
    renderToStaticMarkup(
      createElement(CacheStrategyCards, {
        strategies: [turbo], selectedId: "native", specActive: false, tensorfoldRuns: false, selectedBackend: "gguf",
        isGgufBackend: true, turboInstalled: true, turboUpdateAvailable, isStrategyRuntimeAvailable: () => true,
        onSelect: () => undefined, onInstallPackage: () => undefined, expandedInfo: "turboquant",
        onExpandedInfoChange: () => undefined,
      }),
    );

  it("appears only when the probe found an update", () => {
    expect(render(true)).toContain("Update available");
    expect(render(false)).not.toContain("Update available");
  });
});
