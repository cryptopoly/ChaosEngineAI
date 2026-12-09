import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { CacheStrategyCards } from "../CacheStrategyCards";
import type { CacheStrategyOption } from "../runtimeControlsData";

const turbo = (turboCpuOnly: boolean): CacheStrategyOption => ({
  id: "turboquant", name: "TurboQuant", available: true, bitRange: [2, 3, 4], defaultBits: 3,
  supportsFp16Layers: false, requiredLlamaBinary: "turbo", turboCpuOnly,
});

function render(strategy: CacheStrategyOption, expanded: boolean) {
  return renderToStaticMarkup(
    <CacheStrategyCards strategies={[strategy]} selectedId="native" specActive={false} tensorfoldRuns={false}
      selectedBackend="gguf" isGgufBackend turboInstalled isStrategyRuntimeAvailable={() => true}
      onSelect={() => undefined} onInstallPackage={() => undefined} expandedInfo={expanded ? "turboquant" : null}
      onExpandedInfoChange={() => undefined} />,
  );
}

describe("the TurboQuant card", () => {
  it("says CPU-only build, not Ready, for a turbo binary that lists no GPU on an NVIDIA machine", () => {
    const html = render(turbo(true), false);
    expect(html).toContain("CPU-only build");
    expect(html).not.toContain(">Ready<");
    expect(html).toContain("cache-strategy-badge--warning");
  });

  it("offers Rebuild with CUDA in its panel", () => {
    expect(render(turbo(true), true)).toContain("Rebuild with CUDA");
    expect(render(turbo(false), true)).not.toContain("Rebuild with CUDA");
  });

  it("says Ready for a CUDA build", () => {
    const html = render(turbo(false), false);
    expect(html).toContain(">Ready<");
    expect(html).not.toContain("CPU-only build");
  });
});
