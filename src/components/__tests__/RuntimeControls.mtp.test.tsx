import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import { emptyLaunchPreferences, emptyPreview } from "../../defaults";
import modelLaunchModal from "../ModelLaunchModal.tsx?raw";
import { RuntimeControls } from "../RuntimeControls";

const render = (repo: string, mtpHeads?: boolean | null) =>
  renderToStaticMarkup(
    <RuntimeControls
      settings={emptyLaunchPreferences}
      onChange={() => undefined}
      preview={emptyPreview}
      availableMemoryGb={32}
      totalMemoryGb={64}
      selectedBackend="gguf"
      selectedModelRef={repo}
      selectedMtpHeads={mtpHeads}
    />,
  );

describe("the launch panel's GGUF MTP label", () => {
  it("is not shown for a file without such heads, whatever its name says", () => {
    const html = render("someone/Model-MTP-GGUF", false);
    expect(html).not.toContain("GGUF MTP");
    expect(html).toContain("Speculative decoding"); // the switch stays, under its general name
  });

  it("is shown when the file has them, and by the name while the file has not been read", () => {
    for (const known of [true, null, undefined]) expect(render("someone/Model-MTP-GGUF", known)).toContain("GGUF MTP");
    expect(render("someone/Model-GGUF", null)).not.toContain("GGUF MTP");
    expect(render("someone/Model-GGUF", true)).toContain("GGUF MTP"); // heads in the file, not in its name
  });

  it("gets the answer from the selected model in the launch dialog", () => {
    expect(modelLaunchModal).toContain("selectedMtpHeads={selectedOption?.mtpHeads}");
  });
});
