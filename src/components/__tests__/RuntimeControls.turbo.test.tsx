import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import { emptyLaunchPreferences, emptyPreview } from "../../defaults";
import { RuntimeControls } from "../RuntimeControls";

const strategies = [
  { id: "native", name: "Native f16", available: true, bitRange: null, defaultBits: null, supportsFp16Layers: false },
  {
    id: "turboquant", name: "TurboQuant", available: true, bitRange: [1, 4], defaultBits: 3,
    supportsFp16Layers: false, requiredLlamaBinary: "turbo",
  },
];

const render = (turboInstalled: boolean) =>
  renderToStaticMarkup(
    <RuntimeControls
      settings={emptyLaunchPreferences}
      onChange={() => undefined}
      preview={emptyPreview}
      availableMemoryGb={32}
      totalMemoryGb={64}
      availableCacheStrategies={strategies}
      onInstallPackage={() => undefined}
      selectedBackend="gguf"
      turboInstalled={turboInstalled}
    />,
  );

describe("TurboQuant card without llama-server-turbo (D0167)", () => {
  it("stays visible, so its Install now can build the binary", () => {
    const html = render(false);
    expect(html).toContain("TurboQuant");
    expect(html).toContain("No turbo binary");
  });

  it("reads Ready once the binary is there", () => {
    const html = render(true);
    expect(html).toContain("TurboQuant");
    expect(html).not.toContain("No turbo binary");
  });
});
