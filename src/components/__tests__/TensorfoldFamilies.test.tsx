import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import type { TensorfoldFamilyReport } from "../../api";
import { TensorfoldFamilies, familyState } from "../TensorfoldFamilies";

function family(over: Partial<TensorfoldFamilyReport>): TensorfoldFamilyReport {
  return { modelType: "qwen3_5", title: "Qwen3.5", servedHere: true, curated: true, offered: false, repos: [], legacy: false, note: "", ...over };
}

describe("TensorFold family report (B0177)", () => {
  it("says why each family is listed", () => {
    expect(familyState(family({ offered: true, repos: ["a/b"] }))).toBe("offered");
    expect(familyState(family({ legacy: true }))).toBe("legacy");
    expect(familyState(family({}))).toBe("notOffered");
    expect(familyState(family({ servedHere: false }))).toBe("notServed");
  });

  it("lists the families with their reason and note", () => {
    const html = renderToStaticMarkup(
      <TensorfoldFamilies
        initial={[
          family({ offered: true, repos: ["org/a", "org/b"] }),
          family({ modelType: "inkling2", title: "Inkling 2", note: "No checkpoint fits a Mac yet." }),
        ]}
      />,
    );
    expect(html).toContain("Model families it serves");
    expect(html).toContain("offered, 2 checkpoints");
    expect(html).toContain("Inkling 2");
    expect(html).toContain("served by this TensorFold, not offered yet");
    expect(html).toContain("No checkpoint fits a Mac yet.");
  });
});
