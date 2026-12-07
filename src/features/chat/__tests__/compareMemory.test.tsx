import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({
  invoke: vi.fn(),
  isTauri: vi.fn(() => false),
}));

import { ModelLaunchModal } from "../../../components/ModelLaunchModal";
import { emptyLaunchPreferences, emptyPreview } from "../../../defaults";
import type { ChatModelOption } from "../../../types/chat";
import { buildComparePayload } from "../CompareView";

const option: ChatModelOption = {
  key: "library:bonsai", label: "Bonsai-27B-GGUF", detail: "GGUF", group: "Local library", model: "Bonsai-27B",
  modelRef: "prism-ml/Bonsai-27B-gguf", source: "library", path: "E:/AI Models/Bonsai-27B.gguf", backend: "mock",
  sizeGb: 3.5,
};

describe("Compare memory (D0215)", () => {
  it("sends a slot's experts in system RAM only with the model they were chosen for", () => {
    const chosen = { ...emptyLaunchPreferences, moeCpuLayers: 12, moeCpuLayersFor: option.modelRef };
    expect(buildComparePayload(option, chosen).launch.moeCpuLayers).toBe(12);
    const other = { ...chosen, moeCpuLayersFor: "someone/else" };
    expect(buildComparePayload(option, other).launch.moeCpuLayers).toBeNull();
  });

  it("shows the pick note in place of the busy advice in a pick dialog", () => {
    const html = renderToStaticMarkup(
      <ModelLaunchModal
        open
        confirmLabel="Use for Model A"
        selectedKey={option.key}
        search=""
        options={[option]}
        settings={emptyLaunchPreferences}
        preview={emptyPreview}
        availableMemoryGb={40}
        totalMemoryGb={64}
        availableCacheStrategies={undefined}
        installingPackage={null}
        onSelectedKeyChange={() => undefined}
        onSearchChange={() => undefined}
        onSettingChange={() => undefined}
        onConfirm={() => undefined}
        onClose={() => undefined}
        onInstallPackage={() => undefined}
        pickOnlyNote="Nothing loads now."
      />,
    );
    expect(html).toContain("Nothing loads now.");
    expect(html).not.toContain("Load anyway");
    expect(html).toContain("Use for Model A");
  });
});
